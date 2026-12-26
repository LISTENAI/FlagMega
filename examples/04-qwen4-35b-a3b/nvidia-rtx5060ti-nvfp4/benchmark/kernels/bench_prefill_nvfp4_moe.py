#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Audit grouped NVFP4 against batch-one kernels using a verified Qwen4 expert bank."""

import argparse
import hashlib
import json
import shlex
import subprocess
import sys
from pathlib import Path

import torch
import triton

from flagmega.abi.programs.routed_experts import grouped_workspace_shapes
from flagmega.artifacts import verify_artifact
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120 import prefill_nvfp4_moe as kernels
from flagmega.codegen.triton.renderers.moe.routed_grouped import grouped_phases
from flagmega.ir import verify_buffer_plan
from flagmega.runtime.backends.triton.kernels.portable.routed_experts import (
    gather_mapped_experts,
    routed_combine,
    routed_project_nvfp4,
)
from flagmega.runtime.memory.source_rdata import load_expert_bank

PARITY_TOKENS = (2, 17, 32, 128, 1024, 2048)
TIMING_TOKENS = (32, 128, 1024, 2048)


def make_inputs(t, layout, layer, rng, device, *, mixed):
    resident = tuple(layout.resident_experts(layer))
    cold = tuple(sorted(set(range(layout.num_experts)) - set(resident)))
    choices = tuple(range(layout.num_experts)) if mixed else resident
    ids = torch.tensor(choices)[torch.rand((t, len(choices)), generator=rng).topk(layout.top_k)[1]]
    if mixed:
        ids[:, :2] = torch.tensor([resident[0], cold[0]])
        # Keep every route unique while forcing the two memory tiers into every token.
        allowed = torch.tensor([x for x in choices if x not in (resident[0], cold[0])])
        ids[:, 2:] = allowed[torch.rand((t, len(allowed)), generator=rng).topk(layout.top_k - 2)[1]]
    scores = torch.randn((t, layout.top_k), generator=rng).softmax(-1)
    hidden = torch.randn((t, layout.hidden_dim), generator=rng)
    return {"ids": ids.to(device=device, dtype=torch.int32), "scores": scores.to(device), "hidden": hidden.to(device)}


def grouped_runner(case, roots, layout, layer, device, scratch=None, *, output=None):
    t, top_k = case["ids"].shape
    sizes = grouped_workspace_shapes(t, top_k, layout.num_experts, layout.hidden_dim, layout.intermediate_dim)
    if scratch is None:
        scratch = {
            key: torch.empty(shape, dtype=getattr(torch, dtype), device=device)
            for key, (dtype, shape) in sizes.items()
        }
    else:
        for key, (_, shape) in sizes.items():
            assert scratch[key].shape == shape
    if output is None:
        output = torch.empty_like(case["hidden"])
    buffers = case | roots | scratch | {"active": t, "result": output}
    launches = [
        (entry, getattr(kernels, entry)[grid], tuple(buffers.get(arg, arg) for arg in args), constants)
        for grid, entry, args, constants, _ in grouped_phases(
            t, top_k, layout.num_experts, layout.hidden_dim, layout.intermediate_dim, layer,
        )
    ]

    def run():
        for entry, kernel, args, constants in launches:
            try:
                warps = constants.get("WARPS_M", 1) * constants.get("WARPS_N", 4)
                kernel(*args, **constants, num_warps=warps, enable_fp_fusion=False)
            except RuntimeError as error:
                raise RuntimeError(f"Grouped NVFP4 phase {entry} ({constants}) failed") from error
        return output

    return run, scratch


def decode_workspace(layout, device):
    hidden, intermediate, top_k = layout.hidden_dim, layout.intermediate_dim, layout.top_k
    return (
        torch.empty(top_k * layout.slot_bytes, dtype=torch.uint8, device=device),
        torch.empty((2, top_k, intermediate), dtype=torch.float32, device=device),
        torch.empty((top_k, hidden), dtype=torch.float32, device=device),
    )


def decode_runner(case, roots, layout, layer, device, *, scratch=None, output=None):
    hidden, intermediate, top_k = layout.hidden_dim, layout.intermediate_dim, layout.top_k
    if scratch is None:
        scratch = decode_workspace(layout, device)
    stage, activation, parts = scratch
    if output is None:
        output = torch.empty_like(case["hidden"])
    resident, cold, desc, offsets = (roots[key] for key in (
        "resident_base", "cold_mapped_base", "layer_desc", "expert_offsets",
    ))
    common = dict(LAYER=layer, NUM_EXPERTS=layout.num_experts, STAGE_SLOT_BYTES=layout.slot_bytes,
                  num_warps=4, enable_fp_fusion=False)
    projection = dict(common, TOP_K=top_k, VECTORIZED=True, NATIVE_UNPACK=True)
    tiles = triton.cdiv(layout.expert_bytes, 16384)

    def run():
        for x, ids, scores, out in zip(case["hidden"], case["ids"], case["scores"], output, strict=True):
            gather_mapped_experts[(tiles, top_k, 1)](
                cold, desc, offsets, ids, stage, **common, COPY_TILE_BYTES=16384)
            routed_project_nvfp4[(intermediate // 4, top_k, 2)](
                resident, stage, desc, offsets, ids, x, activation, **projection, GATE_UP=True,
                ROWS=intermediate, WIDTH=hidden, TILE_WIDTH=hidden, TILE_ROWS=4, BLOCK_K=512)
            routed_project_nvfp4[(hidden // 8, top_k, 1)](
                resident, stage, desc, offsets, ids, activation, parts, **projection, GATE_UP=False,
                ROWS=hidden, WIDTH=intermediate, TILE_WIDTH=intermediate, TILE_ROWS=8, BLOCK_K=128)
            routed_combine[(triton.cdiv(hidden, 128),)](
                parts, scores, out, TOP_K=top_k, HIDDEN_DIM=hidden, num_warps=4, enable_fp_fusion=False)
        return output

    return run


def parity_report(args, roots, layout, rng):
    reports = []
    for mixed in (False, True):
        for t in PARITY_TOKENS:
            case = make_inputs(t, layout, 0, rng, args.device, mixed=mixed)
            candidate, _ = grouped_runner(case, roots, layout, 0, args.device)
            baseline = decode_runner(case, roots, layout, 0, args.device)
            reference, result = baseline(), candidate()
            finite = bool(torch.isfinite(reference).all() & torch.isfinite(result).all())
            equal = torch.isclose(reference, result, rtol=0, atol=0)
            error = (reference - result).abs()
            ref_flat = reference.flatten()
            output_flat = result.flatten()
            cosine = float(torch.nn.functional.cosine_similarity(ref_flat, output_flat, dim=0))
            rel_l2 = float(torch.linalg.vector_norm(error) / torch.linalg.vector_norm(reference))
            entry = {
                "tokens": t, "residency": "mixed" if mixed else "resident", "finite": finite, "exact": finite and bool(equal.all()),
                "mismatches": int((~equal).sum()),
                "max_abs_error": float(error.max()) if finite else None,
                "rmse": float(error.square().mean().sqrt()) if finite else None,
                "cosine": cosine if finite else None,
                "rel_l2": rel_l2 if finite else None,
                "pass": (finite and cosine >= 0.995 and rel_l2 <= 0.03
                         and bool(torch.isclose(result, reference, rtol=args.rtol, atol=args.atol).all())),
            }
            print(json.dumps(entry), flush=True)
            reports.append(entry)
    return reports


def measure(args, roots, layout, rng):
    runs = []
    for t in TIMING_TOKENS:
        scratch = None
        grouped, decode = [], []
        decode_scratch = None if args.skip_decode_timing else decode_workspace(layout, args.device)
        output = torch.empty((t, layout.hidden_dim), dtype=torch.float32, device=args.device)
        for layer in range(layout.num_layers):
            case = make_inputs(t, layout, layer, rng, args.device, mixed=False)
            runner, scratch = grouped_runner(case, roots, layout, layer, args.device, scratch, output=output)
            grouped.append(runner)
            if decode_scratch is not None:
                decode.append(decode_runner(case, roots, layout, layer, args.device,
                                            scratch=decode_scratch, output=output))
        implementations = {"grouped": grouped}
        if decode:
            implementations["decode_token_scan"] = decode
        for label, launches in implementations.items():
            for launch in launches:
                launch()
            torch.cuda.synchronize(args.device)
            timings = []
            for _ in range(args.runs):
                start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                start.record()
                for launch in launches:
                    launch()
                stop.record()
                stop.synchronize()
                timings.append(start.elapsed_time(stop))
            entry = {"tokens": t, "implementation": label, "runs_ms": timings}
            print(json.dumps(entry), flush=True)
            runs.append(entry)
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", required=True, type=Path, help="SM120 artifact with the 40-layer NVFP4 bank")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--runs-json", type=Path)
    parser.add_argument("--skip-decode-timing", action="store_true",
                        help="Time grouped prefill only. Decode-one parity is still checked.")
    parser.add_argument("--atol", type=float, default=0, help="Absolute numerical gate tolerance (default exact)")
    parser.add_argument("--rtol", type=float, default=0, help="Relative numerical gate tolerance (default exact)")
    args = parser.parse_args()
    if args.runs < 2 or args.atol < 0 or args.rtol < 0:
        parser.error("Use at least two runs and nonnegative tolerances.")
    torch.cuda.set_device(args.device)
    if torch.cuda.get_device_capability(args.device) != (12, 0):
        parser.error("This benchmark requires NVIDIA SM120.")
    artifact = args.artifact.resolve()
    manifest, module = verify_artifact(artifact)
    bank = verify_buffer_plan(module).expert_bank
    layout = None if bank is None else bank.nvfp4
    if (manifest["target"] != "nvidia-sm120" or layout is None
            or (layout.num_layers, layout.num_experts, layout.top_k, layout.hidden_dim, layout.intermediate_dim)
            != (40, 256, 8, 2048, 512)
            or any(len(layout.resident_experts(layer)) < layout.top_k for layer in range(layout.num_layers))
            or not bank.cold_bytes):
        parser.error("Use a mixed-residency 40-layer Qwen4 SM120 NVFP4 bank.")

    def git_rev(directory):
        return subprocess.check_output(["git", "-C", str(directory), "rev-parse", "HEAD"], text=True).strip()

    gpu_uuid = str(torch.cuda.get_device_properties(args.device).uuid)
    if not gpu_uuid.startswith("GPU-"):
        gpu_uuid = f"GPU-{gpu_uuid}"
    report = {
        "command": shlex.join([sys.executable, *sys.argv]), "unit": "ms", "prompt_len": 1024,
        "artifact": str(artifact), "target": manifest["target"], "device": args.device,
        "artifact_sha256": hashlib.sha256((artifact / "artifact.json").read_bytes()).hexdigest(),
        "gpu": torch.cuda.get_device_name(args.device), "torch": torch.__version__,
        "gpu_driver_and_clocks": subprocess.check_output(
            ["nvidia-smi", "-i", gpu_uuid,
             "--query-gpu=driver_version,clocks.sm,clocks.mem", "--format=csv,noheader"], text=True,
        ).strip(),
        "flagtree_revision": git_rev(Path(triton.__file__).resolve().parent),
        "flagmega_revision": git_rev(Path(__file__).resolve().parent),
        "baseline": "SM120 NVFP4 SIMT batch-one mapped gather, gate/up, down, and ordered combine",
        "boundary": "CUDA events around 40 resident-only MoE operator invocations; inputs and workspace prepared",
        "seed": 471, "atol": args.atol, "rtol": args.rtol, "runs": [],
    }
    roots, mapping = load_expert_bank(artifact, manifest["expert_bank"], bank, device=args.device)
    rng = torch.Generator().manual_seed(report["seed"])
    try:
        report["parity"] = parity_report(args, roots, layout, rng)
        passed = all(case["pass"] for case in report["parity"])
        report["numerics"] = "pass" if passed else "fail"
        if passed:
            report["timings"] = measure(args, roots, layout, rng)
            report["runs"] = next(entry["runs_ms"] for entry in report["timings"]
                                  if entry["tokens"] == 1024 and entry["implementation"] == "grouped")
        torch.cuda.synchronize(args.device)
    finally:
        if mapping is not None:
            mapping.close()
    if args.runs_json:
        args.runs_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0 if report["runs"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
