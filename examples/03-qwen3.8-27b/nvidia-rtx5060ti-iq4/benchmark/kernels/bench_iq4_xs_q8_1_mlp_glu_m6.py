#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors; SPDX-License-Identifier: Apache-2.0
"""Gate and time SM120 multi-row IQ4_XS SwiGLU with cold rotating weights."""

import argparse
from itertools import product
import json
from pathlib import Path
import statistics
import sys

import torch
import triton

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from bench_iq4_xs_q8_1_mlp_glu import (
    K, LAYERS, LUT, N, PAYLOAD, ROW_BYTES, SLOTS, _fill_input, command, comparison,
    dp4a_single_row, environment, kernel_stats, packed_weight, q8_prepare, swiglu,
    time_graph, unpack_iq4, unpack_q8, write_json,
)
from flagmega.runtime.backends.triton.kernels.nvidia.sm120.iq4_xs_q8_1.glu_wpr import iq4_q8_glu_wpr, iq4_q8_glu_wpr_m, q8_prepare_w8
from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1.glu_wpr import GLU_CONFIG, GLU_MULTIROW_CONFIG

BOUNDARY = (
    "64-layer multi-row T=6 MLP SwiGLU total GPU kernel time per verify step "
    "(64x [Q8_1 prepare K=5120, M=6 + IQ4_XS gate+up 17408x5120, M=6 + SiLU*mul -> fp32], "
    ">=128MB cold-DRAM rotating weights, CUDA events)"
)
# warps, pipeline, output rows per warp, eviction, register cap, min CTAs, LD256, Q staging
INITIAL_CONFIG = (4, False, 1, True, None, 1, False, 0)


def boundary(rows):
    return BOUNDARY.replace("T=6", f"T={rows}").replace("M=6", f"M={rows}")


def default_config(rows):
    if rows == 1:
        return (*GLU_CONFIG[:5], int(GLU_CONFIG[5].split("=")[1]), False, 0)
    return GLU_MULTIROW_CONFIG


def launch_prepare(x, q):
    rows, k = x.shape
    return q8_prepare_w8[(triton.cdiv(rows * (k // 32), 8),)](
        x, q, k, rows, num_warps=8, num_stages=1, enable_fp_fusion=False,
        enable_static_shared=False, maxnreg=80, ptx_options="--minnctapersm=1")


def launch_glu(q, gate, up, out, config):
    warps, pipeline, rpw, evict, maxnreg, min_ctas, ld256, stage = config
    rows, n = out.shape
    k = q.numel() // (36 * rows) * 32
    grid = (triton.cdiv(n, warps * rpw),)
    options = dict(num_warps=warps, num_stages=1, maxnreg=maxnreg,
                   ptx_options=f"--minnctapersm={min_ctas}", enable_fp_fusion=False,
                   enable_static_shared=bool(stage))
    if rows == 1:
        return iq4_q8_glu_wpr[grid](q, gate, up, out, n, k, warps, pipeline, rpw, evict, **options)
    return iq4_q8_glu_wpr_m[grid](
        q, gate, up, out, n, k, rows, warps, pipeline, rpw, evict, ld256, stage, **options)


def workload(rows):
    seed = 0xa36758d7

    def next_seed():
        nonlocal seed
        seed = (seed + 0x9e3779b9) & 0xffffffff
        return seed

    gate = [packed_weight(N, K, next_seed()) for _ in range(SLOTS)]
    up = [packed_weight(N, K, next_seed()) for _ in range(SLOTS)]
    x = torch.empty((LAYERS, rows, K), dtype=torch.float32, device="cuda")
    for activation in x.unbind():
        _fill_input[(triton.cdiv(rows * K, 256),)](activation, next_seed(), rows * K)
    return x, tuple(zip(gate, up))


def reference_outputs(x, weights, activations):
    rows = x.shape[1]
    lut = torch.tensor(LUT, dtype=torch.float32, device=x.device)
    results = [x.new_empty((LAYERS, rows, N)) for _ in activations]
    for slot, (gate, up) in enumerate(weights):
        inputs = torch.cat([act[slot::SLOTS].reshape(-1, K) for act in activations]).T.contiguous()
        for start in range(0, N, 512):
            end = min(start + 512, N)
            gate_dot = unpack_iq4(gate[start:end], K, lut) @ inputs
            up_dot = unpack_iq4(up[start:end], K, lut) @ inputs
            y = swiglu(gate_dot, up_dot).T
            for result, part in zip(results, y.chunk(len(results), dim=0)):
                result[slot::SLOTS, :, start:end] = part.reshape(-1, rows, end - start)
    return results


def candidate_outputs(x, weights, config, q_ref=None, old_y=None):
    rows = x.shape[1]
    q = torch.empty((rows, K // 32, 36), dtype=torch.uint8, device=x.device)
    y = torch.empty((LAYERS, rows, N), device=x.device, dtype=x.dtype)
    q_expected = torch.empty_like(q) if q_ref is not None else None
    parity = []
    for i, (act, out) in enumerate(zip(x.unbind(), y.unbind())):
        gate, up = weights[i % SLOTS]
        prepare = launch_prepare(act, q)
        if q_ref is not None:
            for m in range(rows):
                q8_prepare[(K // 128,)](act[m], q_expected[m], K)
                q_ref[i, m].copy_(unpack_q8(q_expected[m]))
                if old_y is not None:
                    dp4a_single_row[(N,)](q_expected[m], gate, up, old_y[i, m], old_y[i, m], N, K, 1)
            parity.append((q == q_expected).reshape(rows, -1).all(dim=1))
        glu = launch_glu(q, gate, up, out, config)
    if parity:
        matches = torch.stack(parity)
        assert matches.all(), f"Q8_1 bytes differ at layer and row {(~matches).nonzero().tolist()}"
    return y, {"prepare": kernel_stats(prepare), "glu": kernel_stats(glu)}


def resources_pass(stats, config):
    zero = ("n_spills", "ptxas_spill_store_bytes", "ptxas_spill_load_bytes", "ttgir_convert_layout_count")
    for entry, resources in stats.items():
        required = zero
        if entry == "prepare" or config[-1] == 0:
            required += ("shared_bytes", "ptx_bar_sync_count")
        if any(resources[key] != 0 for key in required):
            return False
    return True


def gate(x, weights, config):
    old = x.new_empty((LAYERS, x.shape[1], N))
    q32, qbf = torch.empty_like(x), torch.empty_like(x)
    y32, stats32 = candidate_outputs(x, weights, config, q32, old)
    ybf, statsbf = candidate_outputs(x.bfloat16(), weights, config, qbf)
    ref32, refbf, unquantized = reference_outputs(x, weights, (q32, qbf, x))
    f32 = dict(min_cosine=0.99999, max_rel_err=1e-5)
    bf16 = dict(min_cosine=0.999, max_rel_err=0.01)
    checks = {
        key: comparison(actual.flatten(0, 1), expected.flatten(0, 1), **tolerance)
        for key, actual, expected, tolerance in (
            ("fp32_dp4a_single_row", y32, old, f32),
            ("fp32_dequantized_q8_1", y32, ref32, f32),
            ("bf16_dequantized_q8_1", ybf, refbf, bf16),
            ("bf16_unquantized_fp32", ybf, unquantized, bf16),
        )
    }
    stats = {"fp32": stats32, "bf16": statsbf}
    print(json.dumps({"numerics": checks, **stats}), flush=True)
    assert all(item["pass"] for item in checks.values()), "SwiGLU numerical gate failed"
    assert all(resources_pass(s, config) for s in stats.values()), "Kernel resource gate failed"
    return checks, stats, (y32, ybf)


def capture_graph(x, weights, config):
    rows = x.shape[1]
    q = torch.empty((rows, K // 32, 36), dtype=torch.uint8, device=x.device)
    y = x.new_empty((LAYERS, rows, N))
    activations, outputs = x.unbind(), y.unbind()

    def launches():
        for i, (act, out) in enumerate(zip(activations, outputs)):
            launch_prepare(act, q)
            launch_glu(q, *weights[i % SLOTS], out, config)

    launches()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launches()
    return graph, q, y


def sweep(x, weights, expected, path, env, runs, configs=None):
    records = []
    xbf = x.bfloat16()

    def try_config(config):
        if any(tuple(record["config"]) == config for record in records):
            return
        record = {"config": config}
        try:
            # Screen the exact workload specialization before the full output check.
            q = torch.empty((x.shape[1], K // 32, 36), dtype=torch.uint8, device=x.device)
            y = x.new_empty((x.shape[1], N))
            launch_prepare(x[0], q)
            record["glu_screen"] = kernel_stats(launch_glu(q, *weights[0], y, config))
            if not resources_pass({"glu": record["glu_screen"]}, config):
                record["status"] = "resource_gate_failed"
            else:
                y32, stats32 = candidate_outputs(x, weights, config)
                ybf, statsbf = candidate_outputs(xbf, weights, config)
                record.update(fp32=stats32, bf16=statsbf)
                assert all(resources_pass(s, config) for s in (stats32, statsbf)), "Resource gate failed"
                for got, ref in zip((y32, ybf), expected):
                    torch.testing.assert_close(got, ref, rtol=0, atol=0)
                graph, q, y = capture_graph(x, weights, config)
                record["runs_ms"] = []
                for sample in time_graph(graph, runs):
                    record["runs_ms"].append(sample)
                record["status"] = "qualified"
        except (RuntimeError, AssertionError, triton.CompilationError) as error:
            record.update(status="failed", error=str(error))
        print(json.dumps(record), flush=True)
        records.append(record)
        if path is not None:
            write_json(path, {"command": command(), "environment": env, "boundary": boundary(x.shape[1]),
                              "sweep": records})

    if configs is not None:
        for config in configs:
            try_config(config)
        return

    # Screen geometry and data movement first, then apply the ptxas tuning
    # knobs to the fastest representative of each warp count and schedule.
    for stage, rpw, warps, pipeline, ld256 in product((0, 1, 2, 3), (1, 2), (4, 8),
                                                     (False, True), (False, True)):
        try_config((warps, pipeline, rpw, True, None, 1, ld256, stage))
    for warps, stage, rpw in product((4, 8), (0, 1, 2, 3), (1, 2)):
        group = [r for r in records if r["status"] == "qualified"
                 and (r["config"][0], r["config"][7], r["config"][2]) == (warps, stage, rpw)]
        if group:
            best = min(group, key=lambda r: statistics.median(r["runs_ms"]))["config"]
            for evict, maxnreg, min_ctas in product((True, False), (64, 80, 96, 128, None), (1,)):
                try_config((*best[:3], evict, maxnreg, min_ctas, *best[6:]))
    qualified = sorted((r for r in records if r["status"] == "qualified"),
                       key=lambda r: statistics.median(r["runs_ms"]))
    assert qualified, "No candidate passed the numerical and resource gates"
    for record in qualified[:6]:
        best = record["config"]
        for min_ctas in (2, 3, 4, 6):
            try_config((*best[:5], min_ctas, *best[6:]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, choices=range(1, 7), default=6)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--runs-json", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--sweep", action="store_true")
    mode.add_argument("--gate-only", action="store_true")
    args = parser.parse_args()
    if args.runs < (1 if args.sweep or args.gate_only else 2):
        parser.error("At least two official runs are required")
    if args.sweep and args.rows == 1:
        parser.error("The multi-row sweep requires --rows 2..6")
    env = environment()
    torch.set_float32_matmul_precision("highest")
    x, weights = workload(args.rows)
    config = INITIAL_CONFIG if args.sweep else default_config(args.rows)
    checks, stats, outputs = gate(x, weights, config)
    result = {
        "command": command(), "kernel": "iq4_q8_mlp_glu_m6", "boundary": boundary(args.rows),
        "unit": "ms", "metric": "latency_ms", "direction": "lower",
        "numerics": "pass", "numerical_checks": checks, "configuration": config,
        "byte_exact_q8_rows_per_dtype": LAYERS * args.rows,
        "kernel_stats": stats, "graph_kernel_count": LAYERS * 2,
        "environment": env, "logical_bytes_per_step": PAYLOAD,
        "rotated_weight_bytes": SLOTS * 2 * N * ROW_BYTES, "timed_dtype": "float32",
    }
    if args.gate_only:
        if args.runs_json is not None:
            write_json(args.runs_json, result)
        return
    if args.sweep:
        sweep(x, weights, outputs, args.runs_json, env, args.runs)
        return
    graph, q, y = capture_graph(x, weights, config)
    samples = result["runs"] = []
    for sample in time_graph(graph, args.runs):
        samples.append(sample)
        print(f"Run {len(samples)}: {sample!r} ms", flush=True)
        if args.runs_json is not None:
            write_json(args.runs_json, result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
