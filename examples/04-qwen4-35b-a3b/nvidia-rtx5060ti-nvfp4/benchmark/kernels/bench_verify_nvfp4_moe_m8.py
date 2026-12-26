#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Benchmark compact T=8 routed MoE on a verified 40-layer SM120 NVFP4 bank."""

import argparse
import hashlib
import itertools
import json
import os
import shlex
import statistics
import subprocess
import sys
from pathlib import Path

import torch
import triton

from flagmega.artifacts import verify_artifact
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120 import verify_nvfp4_moe_m8 as kernels
from flagmega.ir import verify_buffer_plan
from flagmega.runtime.memory.expert_cache import CACHE_HEADER, MAX_SLOTS, SLOT_COUNT
from flagmega.runtime.memory.source_rdata import load_expert_bank

N_LAYERS = 40
N_EXPERTS = 256
TOP_K = 8
SLOT_BYTES = 1_773_568
SEED = 471
CASES = {
    "conv_resident": (20, (0, 0)),
    "conv": (20, (0, 1)),
    "struct": (28, (1, 2)),
}


def prepare_inputs(expert_offsets, device):
    offset_rows = expert_offsets.reshape(N_LAYERS, N_EXPERTS, 2).cpu().tolist()
    resident_ids = [[i for i, (res, _) in enumerate(row) if res >= 0] for row in offset_rows]
    cold_ids = [[i for i, (res, cold) in enumerate(row) if res < 0 and cold >= 0] for row in offset_rows]
    rng = torch.Generator().manual_seed(SEED)
    hidden = torch.randn((N_LAYERS, 8, 2048), generator=rng).to(device)
    scores = torch.randn((N_LAYERS, 8, TOP_K), generator=rng).softmax(-1).to(device)
    cases = {}
    for name, (active, misses) in CASES.items():
        routes = []
        for layer in range(N_LAYERS):
            resident = resident_ids[layer]
            cold = cold_ids[layer]
            num_cold = misses[layer % len(misses)]
            num_resident = active - num_cold
            if len(cold) < num_cold or len(resident) < num_resident:
                raise ValueError(f"Layer {layer} lacks the resident or mapped experts required by {name}.")
            selected = [resident[i] for i in torch.randperm(len(resident), generator=rng)[:num_resident]]
            selected += [cold[i] for i in torch.randperm(len(cold), generator=rng)[:num_cold]]
            # A cyclic walk covers the active set and keeps the eight routes per token distinct.
            shuffled = torch.tensor(selected, dtype=torch.int32)[torch.randperm(active, generator=rng)]
            routes.append(shuffled[torch.arange(64) % active].reshape(8, TOP_K))
        cases[name] = torch.stack(routes).to(device)
    return hidden, scores, cases


def cache_reset(roots, routes, workspace, expected):
    """Dry-run routing to find exactly which original resident bytes must be restored."""
    route, stage, *_ = workspace
    roots_table = roots["expert_offsets"]
    descriptors = roots["layer_desc"]
    resident = roots["resident_base"]
    prefix = 2 * N_LAYERS * N_EXPERTS
    size = prefix + 1 + N_LAYERS * (CACHE_HEADER + MAX_SLOTS + TOP_K)
    table = roots_table.as_strided((size,), (1,))
    initial = table.clone()
    metadata = initial[prefix + 1:].reshape(N_LAYERS, -1)
    if not bool((metadata[:, SLOT_COUNT] == 24).all()):
        raise ValueError("Expected the runtime cache to provide 24 ranked slots per layer.")
    counts = torch.empty((N_LAYERS, 2), dtype=torch.int32, device=resident.device)
    for layer in range(N_LAYERS):
        kernels.route_compact_plan_m8[(1, 1, 1)](
            routes[layer], descriptors, roots_table, stage, *route, layer, roots["cold_mapped_base"],
            NUM_LAYERS=N_LAYERS, SLOT_BYTES=SLOT_BYTES, STAGE_SLOTS=kernels.COMPACT_STAGE_SLOTS, num_warps=4,
        )
        counts[layer].copy_(route[5][:2])
    active, misses = expected
    expected_counts = [[active - misses[layer % len(misses)], misses[layer % len(misses)]]
                       for layer in range(N_LAYERS)]
    if counts.cpu().tolist() != expected_counts:
        raise RuntimeError("Compact route counts differed from the requested benchmark workload.")

    before = initial[:prefix:2].reshape(N_LAYERS, N_EXPERTS).cpu()
    after = table[:prefix:2].reshape(N_LAYERS, N_EXPERTS).cpu()
    bases = descriptors[:, 2].cpu().tolist()
    addresses = [bases[layer] + int(before[layer, expert])
                 for layer, expert in ((before >= 0) & (after < 0)).nonzero().tolist()]
    slots = [resident[address:address + SLOT_BYTES] for address in addresses]
    original = [slot.clone() for slot in slots]
    table.copy_(initial)

    def reset():
        for slot, source in zip(slots, original, strict=True):
            slot.copy_(source)
        table.copy_(initial)

    return reset, expected_counts


def kernel_resources(compiled):
    unique = {kernel.hash: kernel for kernel in compiled}
    if any(
        kernel.name == "grouped_project_compact_m8" and "kind::mxf4nvf4" not in kernel.asm["ptx"]
        for kernel in unique.values()
    ):
        raise RuntimeError("Compact projection did not lower to native FP4 MMA.")
    resources = [
        {
            "kernel": kernel.name,
            "registers": kernel.n_regs,
            "shared_bytes": kernel.metadata.shared,
            "stack_bytes": kernel.metadata.ptxas_stack_frame_bytes,
            "spill_store_bytes": kernel.metadata.ptxas_spill_store_bytes,
            "spill_load_bytes": kernel.metadata.ptxas_spill_load_bytes,
        }
        for kernel in unique.values()
    ]
    if any(row["stack_bytes"] or row["spill_store_bytes"] or row["spill_load_bytes"] for row in resources):
        raise RuntimeError("Triton kernel uses a stack frame or spills: " + json.dumps(resources))
    return resources


def measure_case(roots, hidden, scores, routes, workspace, expected, samples, config):
    device = hidden.device
    reset, counts = cache_reset(roots, routes, workspace, expected)
    compute = torch.cuda.Stream(device=device)
    gather = torch.cuda.Stream(device=device)

    def launch(audit=None):
        for layer in range(N_LAYERS):
            kernels.launch_compact_m8(
                hidden[layer], routes[layer], scores[layer], roots, layer, N_LAYERS, SLOT_BYTES, workspace, gather,
                config=config, audit=audit,
            )

    caller = torch.cuda.current_stream(device)
    compute.wait_stream(caller)
    compiled = []
    with torch.cuda.stream(compute):
        launch(compiled)
        reset()
    caller.wait_stream(compute)
    torch.cuda.synchronize(device)
    resources = kernel_resources(compiled)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=compute):
        launch()

    # Restore cache occupancy before every replay, outside the event interval.
    with torch.cuda.stream(compute):
        for _ in range(3):
            reset()
            graph.replay()

        medians = []
        all_samples = []
        for _ in range(5):
            events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                      for _ in range(samples)]
            for start, end in events:
                reset()
                start.record()
                graph.replay()
                end.record()
            events[-1][1].synchronize()
            times = [start.elapsed_time(end) for start, end in events]
            all_samples.append(times)
            medians.append(float(statistics.median(times)))
        reset()
    caller.wait_stream(compute)
    return {
        "medians_ms": medians, "samples_ms": all_samples, "resident_and_cold_counts": counts,
        "kernel_resources": resources,
    }


def sweep_resident(roots, hidden, scores, routes, workspace, samples):
    gather = torch.cuda.Stream(device=hidden.device)

    def output_for(config):
        return kernels.launch_compact_m8(
            hidden[0], routes[0], scores[0], roots, 0, N_LAYERS, SLOT_BYTES, workspace, gather, config=config,
        )

    reference = output_for(kernels.DEFAULT_CONFIG).clone()

    def evaluate(config):
        row = {"config": config}
        try:
            value = output_for(config)
            cosine = float(torch.nn.functional.cosine_similarity(value.flatten(), reference.flatten(), dim=0))
            error = float((value - reference).abs().max())
            if not (cosine >= 0.9999 and error <= 0.02):
                raise RuntimeError(f"Candidate diverged from the reference configuration, cosine={cosine}, error={error}")
            row["timing"] = measure_case(
                roots, hidden, scores, routes, workspace, CASES["conv_resident"], samples, config,
            )
            row["median_ms"] = statistics.median(row["timing"]["medians_ms"])
        except (triton.CompilationError, RuntimeError) as error:
            row["error"] = str(error)
        print(json.dumps({key: value for key, value in row.items() if key != "timing"}), flush=True)
        return row

    rows = [evaluate(config) for config in itertools.product((108, 144), (64, 128), (256, 512), (2, 4), (1,))]
    ranked = sorted((row for row in rows if "median_ms" in row), key=lambda row: row["median_ms"])
    if not ranked:
        return {"winner": None, "candidates": rows}
    winner = ranked[0]["config"]
    rows.append(evaluate((*winner[:4], 2)))
    return {"winner": winner, "candidates": rows}


def provenance(args, artifact, repo, device):
    def revision(directory):
        return subprocess.check_output(["git", "-C", str(directory), "rev-parse", "HEAD"], text=True).strip()

    uuid = str(torch.cuda.get_device_properties(device).uuid)
    if not uuid.startswith("GPU-"):
        uuid = f"GPU-{uuid}"
    telemetry = subprocess.check_output([
        "nvidia-smi", "-i", uuid, "--query-gpu=driver_version,clocks.sm,clocks.mem", "--format=csv,noheader,nounits",
    ], text=True).strip()
    driver, sm_clock, mem_clock = (field.strip() for field in telemetry.split(","))
    return {
        "unit": "ms",
        "command": shlex.join([sys.executable, *sys.argv]),
        "environment": {
            "target": "nvidia-sm120", "device": str(device), "gpu_uuid": uuid, "gpu": torch.cuda.get_device_name(device),
            "driver": driver, "initial_sm_clock_mhz": int(sm_clock), "initial_memory_clock_mhz": int(mem_clock),
            "pytorch": str(torch.__version__), "cuda_build": torch.version.cuda, "triton": triton.__version__,
            "flagmega_revision": revision(repo), "flagtree_revision": revision(Path(triton.__file__).resolve().parent),
            "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"), "pythonpath": os.getenv("PYTHONPATH"),
        },
        "artifact": str(artifact),
        "artifact_sha256": hashlib.sha256((artifact / "artifact.json").read_bytes()).hexdigest(),
        "boundary": "CUDA events around one graph replay of 40 routed MoE layers, including mapped gather and "
                    "weighted scatter. Cache reset, shared expert, and other model operators are outside the interval.",
        "reference": "prefill_nvfp4_moe PLANES=1, numerical parity only",
        "workload": "Synthetic T=8 route lists and hidden states on the verified artifact's weights",
        "seed": SEED,
        "samples_per_run": args.samples,
        "numerics": "pass",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--samples", type=int, default=9, help="Graph replay samples per run")
    parser.add_argument("--runs-json", type=Path)
    parser.add_argument("--sweep-json", type=Path, help="Sweep resident launch options and write the tuning measurements")
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive.")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    if torch.cuda.get_device_capability(device) != (12, 0):
        parser.error("Use an NVIDIA SM120 device.")

    repo = Path(__file__).resolve().parents[5]
    test = "tests/codegen/triton/test_routed_modelopt_nvfp4_compact_m8.py"
    code = """
import pytest
import sys
import torch
torch.cuda.set_device(sys.argv[1])
raise SystemExit(pytest.main(sys.argv[2:]))
"""
    subprocess.run([sys.executable, "-c", code, str(device), test, "-m", "gpu", "-v"], cwd=repo, check=True)

    artifact = args.artifact.resolve()
    manifest, module = verify_artifact(artifact)
    bank = verify_buffer_plan(module).expert_bank
    layout = bank.nvfp4 if bank is not None else None
    if (manifest["target"] != "nvidia-sm120" or layout is None or not bank.cold_bytes
            or (layout.num_layers, layout.num_experts, layout.top_k, layout.hidden_dim,
                layout.intermediate_dim, layout.slot_bytes) != (N_LAYERS, N_EXPERTS, TOP_K, 2048, 512, SLOT_BYTES)):
        parser.error("Use a 40-layer SM120 artifact with the mixed-residency NVFP4 bank.")
    report = provenance(args, artifact, repo, device)
    roots, mapping = load_expert_bank(
        artifact, manifest["expert_bank"], bank, device=device, dynamic_cache=True, dynamic_slots=24,
    )
    try:
        hidden, scores, cases = prepare_inputs(roots["expert_offsets"], device)
        workspace = kernels.make_workspace(device, SLOT_BYTES)
        if args.sweep_json:
            sweep = sweep_resident(roots, hidden, scores, cases["conv_resident"], workspace, args.samples)
            args.sweep_json.write_text(json.dumps(report | sweep, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            return 0 if sweep["winner"] is not None else 1
        timings = {
            name: measure_case(roots, hidden, scores, ids, workspace, CASES[name], args.samples, kernels.DEFAULT_CONFIG)
            for name, ids in cases.items()
        }
    finally:
        torch.cuda.synchronize(device)
        if mapping is not None:
            mapping.close()
    report["config"] = kernels.DEFAULT_CONFIG
    report["runs"] = timings["conv"]["medians_ms"]
    report["conv_resident_runs_ms"] = timings["conv_resident"]["medians_ms"]
    report["struct_runs_ms"] = timings["struct"]["medians_ms"]
    report["timings"] = timings
    result = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.runs_json:
        args.runs_json.write_text(result, encoding="utf-8")
    print(result, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
