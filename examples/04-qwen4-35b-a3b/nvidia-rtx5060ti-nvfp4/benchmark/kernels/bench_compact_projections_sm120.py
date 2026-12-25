#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Sweep isolated resident compact NVFP4 projections on 40 real expert banks."""

import argparse
import itertools
import json
import random
import statistics
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.experimental.tle import language as tle

from bench_verify_nvfp4_moe_m8 import N_EXPERTS, N_LAYERS, SEED, SLOT_BYTES, provenance
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120 import verify_nvfp4_moe_m8 as kernels
from flagmega.ir import load_module, verify_buffer_plan
from flagmega.runtime.memory.source_rdata import load_expert_bank

TOKENS = 8
CAPACITY = 16
BASELINES = {
    "gate": ("paired", 32, 512, 3, 4, 288, 168, None),
    "down": ("down", 64, 512, 1, 2, 216, None, None),
}


@triton.jit
def _trial_projection(
    Resident, Layers, ExpertOffsets, Offsets, Tokens, Routes, Experts, Groups, Counts, ColdDest,
    Codes, Scales, Globals, Output, Scores, Layer, COLD: tl.constexpr, GATE_UP: tl.constexpr,
    BN: tl.constexpr, BK: tl.constexpr, WARPS_N: tl.constexpr, STAGES: tl.constexpr = 1,
    FUSED_GATE: tl.constexpr = False, PAIRED_GATE: tl.constexpr = False, ROUTE_CAP: tl.constexpr = 64,
    SEPARATE_GATE: tl.constexpr = False, OUTER_STAGES: tl.constexpr = None, CONCAT_GATE: tl.constexpr = False,
):
    """Project compact route tiles and combine weighted down outputs."""
    N: tl.constexpr = 512 if GATE_UP else 2048
    K: tl.constexpr = 2048 if GATE_UP else 512
    NT: tl.constexpr = N // BN
    TIER: tl.constexpr = 1 if COLD else 0
    bits: tl.constexpr = 6 if ROUTE_CAP == 64 else 7
    if tl.load(Counts + TIER) > 0:
        num_tiles = tl.load(Groups + 4 * ROUTE_CAP + TIER)
        layer = Layers + 18 * Layer
        for tile in tl.range(tl.program_id(0), num_tiles * NT, tl.num_programs(0), num_stages=OUTER_STAGES):
            packed = tl.load(Groups + (2 + TIER) * ROUTE_CAP + tile // NT)
            rank = packed >> bits
            group = tl.load(Groups + ROUTE_CAP * TIER + rank)
            end = tl.load(Offsets + group + 1)
            row = (packed & (ROUTE_CAP - 1)) + tl.arange(0, 16)
            live = row < end
            token = tl.load(Tokens + row, live, 0)
            source = token if GATE_UP else row
            if COLD:
                bank = tl.load(ColdDest + rank).to(tl.pointer_type(tl.uint8))
            else:
                expert = tl.load(Experts + rank)
                offset = tl.load(ExpertOffsets + 2 * (Layer * 256 + expert))
                bank = Resident + tl.load(layer + 2) + offset
            bank = tl.multiple_of(bank, 128)
            n = (tile % NT) * BN + tl.arange(0, BN)
            weight = bank + tl.multiple_of(tl.load(layer + (6 if GATE_UP else 14)), 128)
            wscale = kernels._compact_global_scale(weight, N, K)
            amax = tl.load(Globals + source, live, 0)
            if GATE_UP:
                up = bank + tl.multiple_of(tl.load(layer + 10), 128)
                uscale = kernels._compact_global_scale(up, N, K)
                if PAIRED_GATE:
                    # Give gate and up adjacent columns of one native FP4 MMA.
                    col = tl.arange(0, 2 * BN)
                    combined_n = (tile % NT) * BN + col % BN
                    combined_weight = tl.where(col < BN, weight, up)
                    acc = tl.zeros((16, 2 * BN), tl.float32)
                    for k in tl.range(K // BK, num_stages=STAGES):
                        a, sa, kk, gg = kernels._compact_load_activation(Codes, Scales, source, live, k, K, BK)
                        if CONCAT_GATE:
                            index = n[:, None] * (K // 2) + kk[None, :]
                            scale_index = N * (K // 2) + n[:, None] * (K // 16) + gg[None, :]
                            gw = tl.load(weight + index, eviction_policy="evict_first")
                            uw = tl.load(up + index, eviction_policy="evict_first")
                            gs = tl.load(weight + scale_index, eviction_policy="evict_first")
                            us = tl.load(up + scale_index, eviction_policy="evict_first")
                            w = tl.join(gw, uw).permute(2, 0, 1).reshape(2 * BN, BK // 2)
                            sw = tl.join(gs, us).permute(2, 0, 1).reshape(2 * BN, BK // 16)
                        else:
                            w = tl.load(combined_weight[:, None] + combined_n[:, None] * (K // 2) + kk[None, :],
                                        eviction_policy="evict_first")
                            sw = tl.load(combined_weight[:, None] + N * (K // 2) +
                                         combined_n[:, None] * (K // 16) + gg[None, :],
                                         eviction_policy="evict_first")
                        acc = tl.dot_scaled(a, sa, "e2m1", tl.trans(w),
                                            sw.to(tl.float8e4nv, bitcast=True), "e2m1", acc)
                    gate_result, up_result = tl.split(acc.reshape(16, 2, BN).permute(0, 2, 1))
                    result = kernels._compact_swiglu(gate_result, up_result, amax, wscale, uscale)
                    tl.store(Output + row[:, None] * N + n[None, :], result, live[:, None])
                elif SEPARATE_GATE:
                    gate_result, up_result = kernels._compact_gate_up(
                        weight, up, Codes, Scales, source, live, n, N, K, BN, BK, STAGES,
                    )
                    result = kernels._compact_swiglu(gate_result, up_result, amax, wscale, uscale)
                    tl.store(Output + row[:, None] * N + n[None, :], result, live[:, None])
                elif FUSED_GATE:
                    # Keep the 64-column route tile on one CTA while bounding
                    # the live weight fragments to 32 columns per projection.
                    for sub in tl.range(2, loop_unroll_factor=1):
                        sub_n = (tile % NT) * BN + sub * (BN // 2) + tl.arange(0, BN // 2)
                        gate_result, up_result = kernels._compact_gate_up(
                            weight, up, Codes, Scales, source, live, sub_n, N, K, BN // 2, BK, STAGES,
                        )
                        result = kernels._compact_swiglu(gate_result, up_result, amax, wscale, uscale)
                        tl.store(Output + row[:, None] * N + sub_n[None, :], result, live[:, None])
                else:
                    gate_result = kernels._compact_dot(weight, Codes, Scales, source, live, n, N, K, BN, BK, STAGES)
                    up_result = kernels._compact_dot(up, Codes, Scales, source, live, n, N, K, BN, BK, STAGES)
                    result = kernels._compact_swiglu(gate_result, up_result, amax, wscale, uscale)
                    layout: tl.constexpr = tle.gpu.MmaEncoding([2, 0], [1, WARPS_N], [16, 8])
                    out = tle.gpu.set_layout(Output + row[:, None] * N + n[None, :], layout)
                    tl.store(out, result, live[:, None])
            else:
                result = kernels._compact_dot(weight, Codes, Scales, source, live, n, N, K, BN, BK, STAGES)
                route = tl.load(Routes + row, live, 0)
                score = tl.load(Scores + token * 8 + route, live, 0.0)
                result *= (amax * wscale * score)[:, None]
                tl.store(Output + (token * 8 + route)[:, None] * N + n[None, :], result, live[:, None])



@triton.jit(do_not_specialize=["Layer"])
def _packed_projection(
    Resident, Layers, ExpertOffsets, Workspace, Scores, Layer, OFFSETS: tl.constexpr,
    GATE: tl.constexpr, PAIRED: tl.constexpr, SEPARATE: tl.constexpr, CONCAT: tl.constexpr,
    BN: tl.constexpr, BK: tl.constexpr, STAGES: tl.constexpr, WARPS: tl.constexpr, OUTER: tl.constexpr,
):
    _trial_projection(
        Resident, Layers, ExpertOffsets,
        (Workspace + OFFSETS[0]).to(tl.pointer_type(tl.int32)),
        (Workspace + OFFSETS[1]).to(tl.pointer_type(tl.int32)),
        (Workspace + OFFSETS[2]).to(tl.pointer_type(tl.int32)),
        (Workspace + OFFSETS[3]).to(tl.pointer_type(tl.int32)),
        (Workspace + OFFSETS[4]).to(tl.pointer_type(tl.int32)),
        (Workspace + OFFSETS[5]).to(tl.pointer_type(tl.int32)),
        (Workspace + OFFSETS[6]).to(tl.pointer_type(tl.int64)),
        Workspace + OFFSETS[7], Workspace + OFFSETS[8],
        (Workspace + OFFSETS[9]).to(tl.pointer_type(tl.float32)),
        (Workspace + OFFSETS[10]).to(tl.pointer_type(tl.float32)),
        Scores, Layer, COLD=False, GATE_UP=GATE, PAIRED_GATE=PAIRED, SEPARATE_GATE=SEPARATE,
        CONCAT_GATE=CONCAT, BN=BN, BK=BK, STAGES=STAGES, WARPS_N=WARPS, OUTER_STAGES=OUTER, ROUTE_CAP=128,
    )


def prepare(roots, device, packed):
    rng = torch.Generator().manual_seed(SEED)
    offset_rows = roots["expert_offsets"].reshape(N_LAYERS, N_EXPERTS, 2).cpu().tolist()
    scores = torch.randn((N_LAYERS, TOKENS, 8), generator=rng).softmax(-1).to(device)
    hidden = torch.randn((N_LAYERS, TOKENS, 2048), generator=rng).to(device)
    stage = torch.empty(kernels.COMPACT_STAGE_SLOTS * SLOT_BYTES, dtype=torch.uint8, device=device)
    layers = []
    counts = []
    from flagmega.abi.programs.routed_experts import compact_grouped_workspace_shapes

    shapes = compact_grouped_workspace_shapes(SLOT_BYTES, CAPACITY)
    for layer, offsets in enumerate(offset_rows):
        count = 24 + layer % 5
        resident = torch.tensor([expert for expert, (offset, _) in enumerate(offsets) if offset >= 0])
        selected = resident[torch.randperm(len(resident), generator=rng)[:count]].to(torch.int32)
        if len(selected) != count:
            raise ValueError(f"Layer {layer} lacks {count} resident experts.")
        ids = selected[torch.arange(TOKENS * 8) % count].reshape(TOKENS, 8).to(device)
        if packed:
            offsets = {}
            size = 0
            for name, (dtype, shape) in shapes.items():
                if name == "compact_stage":
                    continue
                size = triton.cdiv(size, 256) * 256
                nbytes = torch.empty((), dtype=getattr(torch, dtype)).element_size() * int(torch.Size(shape).numel())
                offsets[name] = slice(size, size + nbytes)
                size += nbytes
            arena = torch.empty(size, dtype=torch.uint8, device=device)
            scratch = {name: arena[sl].view(getattr(torch, shapes[name][0])).reshape(shapes[name][1])
                       for name, sl in offsets.items()}
        else:
            arena = None
            scratch = {name: torch.empty(shape, dtype=getattr(torch, dtype), device=device)
                       for name, (dtype, shape) in shapes.items() if name != "compact_stage"}
        route = tuple(scratch[name] for name in (
            "offsets", "sorted_tokens", "sorted_routes", "experts", "groups", "counts", "cold_rows", "cold_dest",
        ))
        roots_args = tuple(roots[name] for name in ("resident_base", "layer_desc", "expert_offsets"))
        kernels.route_compact_plan_m8[(1,)](
            ids, *roots_args[1:], stage, *route, layer, roots["cold_mapped_base"], TOKENS,
            NUM_LAYERS=N_LAYERS, SLOT_BYTES=SLOT_BYTES, STAGE_SLOTS=kernels.COMPACT_STAGE_SLOTS,
            PROJECT_TILES=True, ROUTE_CAP=CAPACITY * 8, num_warps=4, enable_fp_fusion=False,
        )
        hidden_q = tuple(scratch[f"hidden_{name}"] for name in ("codes", "scales", "globals"))
        route_q = tuple(scratch[f"route_{name}"] for name in ("codes", "scales", "globals"))
        kernels.quantize_rows[(TOKENS,)](
            hidden[layer], *hidden_q, WIDTH=2048, PLANES=1, num_warps=4, enable_fp_fusion=False,
        )
        project = (*roots_args, *route[:6], route[-1])
        act = scratch["activated"]
        downstream = (act, *route_q, route[-2], route[5])
        layers.append((
            (arena, *project, *hidden_q, act, scores[layer], layer),
            (arena, *project, *route_q, scratch["parts"], scores[layer], layer),
            downstream,
        ))
        counts.append(route[5])
    expected = [[24 + layer % 5, 0, 0] for layer in range(N_LAYERS)]
    if torch.stack(counts).cpu().tolist() != expected:
        raise RuntimeError("Unexpected routing counts.")
    return layers, expected


def launch(config, arguments):
    mode, bn, bk, stages, warps, grid, maxnreg, outer = config
    arena, *pointers = arguments
    if arena is not None:
        offsets = tuple(value.data_ptr() - arena.data_ptr() for value in pointers[3:-2])
        return _packed_projection[(grid,)](
            *pointers[:3], arena, *pointers[-2:], offsets, mode != "down", mode in ("paired", "concat"),
            mode == "separate", mode == "concat", bn, bk, stages, warps, outer,
            num_warps=warps, num_stages=stages, maxnreg=maxnreg, enable_fp_fusion=False,
        )
    return _trial_projection[(grid,)](
        *pointers, COLD=False, GATE_UP=mode != "down", BN=bn, BK=bk, STAGES=stages, WARPS_N=warps,
        PAIRED_GATE=mode == "paired", SEPARATE_GATE=mode == "separate", OUTER_STAGES=outer,
        ROUTE_CAP=CAPACITY * 8, num_warps=warps, num_stages=stages, maxnreg=maxnreg, enable_fp_fusion=False,
    )


def measure(graph, samples):
    for _ in range(3):
        graph.replay()
    runs = []
    for _ in range(3):
        events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                  for _ in range(samples)]
        for start, end in events:
            start.record()
            graph.replay()
            end.record()
        events[-1][1].synchronize()
        runs.append([start.elapsed_time(end) for start, end in events])
    return runs


def evaluate(config, arguments, reference, samples):
    row = {"config": config}
    try:
        for args in arguments:
            args[-3].fill_(float("nan"))
        compiled = [launch(config, args) for args in arguments]
        variants = {kernel.hash: kernel for kernel in compiled}
        row["resources"] = [
            dict(registers=k.n_regs, shared_bytes=k.metadata.shared,
                 stack_bytes=k.metadata.ptxas_stack_frame_bytes,
                 spill_store_bytes=k.metadata.ptxas_spill_store_bytes,
                 spill_load_bytes=k.metadata.ptxas_spill_load_bytes,
                 cp_async="cp.async" in k.asm["ptx"], native_mma="kind::mxf4nvf4" in k.asm["ptx"])
            for k in variants.values()
        ]
        row["exact"] = all(torch.equal(args[-3][:TOKENS * 8].view(torch.int32), ref)
                           for args, ref in zip(arguments, reference, strict=True))
        row["eligible"] = row["exact"] and all(
            r["native_mma"] and not (r["stack_bytes"] or r["spill_store_bytes"] or r["spill_load_bytes"])
            for r in row["resources"]
        )
        if row["eligible"] or config in BASELINES.values():
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for args in arguments:
                    launch(config, args)
            row["samples_ms"] = measure(graph, samples)
            row["runs_ms"] = [statistics.median(run) for run in row["samples_ms"]]
            row["median_ms"] = statistics.median(row["runs_ms"])
    except (triton.CompilationError, RuntimeError) as error:
        row["error"] = str(error)
    print(json.dumps({key: value for key, value in row.items() if key != "samples_ms"}), flush=True)
    return row


def sweep(phase, layers, samples, follow_up):
    gate = phase == "gate"
    arguments = [layer[0 if gate else 1] for layer in layers]
    baseline = BASELINES[phase]
    for args in arguments:
        args[-3].fill_(float("nan"))
        launch(baseline, args)
    reference = [args[-3][:TOKENS * 8].view(torch.int32).clone() for args in arguments]
    if not all(bool(torch.isfinite(ref.view(torch.float32)).all()) for ref in reference):
        raise RuntimeError(f"{phase} baseline contains unwritten or non-finite outputs.")
    if follow_up:
        configs = [tuple(row["config"]) for row in follow_up["confirmed"]]
        if gate:
            configs.extend(itertools.product(
                ("concat",), (32, 64), (256,), (2, 3), (4,), (72, 108, 144, 216), (None, 128, 168), (None,),
            ))
    else:
        configs = list(itertools.product(
            ("paired", "separate") if gate else ("down",), (32, 64), (256,), (2, 3),
            (4,) if gate else (2, 4), (72, 108, 144, 216), (None, 128, 168) if gate else (None, 96, 112, 128),
            (1,) if gate else (1, 2),
        ))
    random.Random(SEED).shuffle(configs)
    baseline_row = evaluate(baseline, arguments, reference, samples)
    rows = [evaluate(config, arguments, reference, samples) for config in configs]
    shortlist = sorted((row for row in rows if row.get("eligible")), key=lambda row: row["median_ms"])[:5]
    # Remeasure the fastest candidates next to the baseline with longer batches.
    confirmed = [evaluate(row["config"], arguments, reference, samples * 4) for row in shortlist]
    baseline_end = evaluate(baseline, arguments, reference, samples * 4)
    winner = min(confirmed, key=lambda row: row["median_ms"]) if confirmed else None
    if winner is not None and not all(
        run < ref for run, ref in zip(winner["runs_ms"], baseline_end["runs_ms"], strict=True)
    ):
        winner = None
    return {"baseline": baseline_row, "candidates": rows, "confirmed": confirmed,
            "baseline_end": baseline_end, "winner": winner}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True, help="Previously verified two-bucket artifact")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument("--packed-follow-up", type=Path, help="Check finalists and concatenated loads in a packed workspace")
    args = parser.parse_args()
    artifact = args.artifact.resolve()
    device = torch.device("cuda:0")
    if args.samples < 1 or torch.cuda.get_device_capability(device) != (12, 0):
        parser.error("Use a positive sample count and an NVIDIA SM120 device.")
    module = load_module(artifact / "buckets/small_t/ir/final.py")
    bank = verify_buffer_plan(module).expert_bank
    manifest = json.loads((artifact / "artifact.json").read_bytes())
    if manifest["target"] != "nvidia-sm120" or bank.nvfp4.slot_bytes != SLOT_BYTES:
        parser.error("Use the SM120 Qwen4-35B-A3B NVFP4 artifact.")
    roots, mapping = load_expert_bank(
        artifact, manifest["expert_bank"], bank, device=device, dynamic_cache=True, dynamic_slots=64,
    )
    stream = torch.cuda.Stream(device)
    try:
        with torch.cuda.stream(stream):
            prior = json.loads(args.packed_follow_up.read_bytes()) if args.packed_follow_up else {}
            layers, counts = prepare(roots, device, bool(prior))
            report = provenance(args, artifact, Path(__file__).resolve().parents[5], device)
            report.update({
                "boundary": "CUDA events around one graph replay of 40 isolated resident projection launches",
                "reference": "Wave H-1 paired gate and two-warp down",
                "workload": "Eight tokens with 24–28 resident experts per layer, real NVFP4 expert banks",
                "resident_cold_copy_counts": counts,
            })
            report.pop("numerics")
            report["gate"] = sweep("gate", layers, args.samples, prior.get("gate"))
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            for layer in layers:
                launch(BASELINES["gate"], layer[0])
                kernels.quantize_activated_m8[(2 * TOKENS,)](
                    *layer[2], TOKENS, num_warps=4, enable_fp_fusion=False,
                )
            report["down"] = sweep("down", layers, args.samples, prior.get("down"))
            args.output.write_text(json.dumps(report, indent=2) + "\n")
    finally:
        torch.cuda.synchronize(device)
        if mapping is not None:
            mapping.close()


if __name__ == "__main__":
    main()
