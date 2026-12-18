#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors; SPDX-License-Identifier: Apache-2.0
"""Gated SM120 benchmark for a 64-layer decode-step SwiGLU, using CUDA events."""

import argparse
from itertools import product
import json
import math
import os
from pathlib import Path
import shlex
import statistics
import subprocess
import sys
import tempfile

import torch
import triton
import triton.language as tl

from flagmega.runtime.backends.triton.kernels.nvidia.sm120.iq4_xs_q8_1.glu_wpr import iq4_q8_glu_wpr, q8_prepare_w8
from flagmega.runtime.backends.triton.kernels.nvidia.sm120.iq4_xs_q8_1.common import dp4a_single_row, q8_prepare

N, K, LAYERS, SLOTS = 17408, 5120, 64, 3
ROW_BYTES = K // 256 * 136
PAYLOAD = LAYERS * 2 * N * ROW_BYTES
BOUNDARY = (
    "64-layer batch-1 MLP SwiGLU total GPU kernel time per decode step "
    "(64x [Q8_1 prepare K=5120 + IQ4_XS gate+up 17408x5120 + SiLU*mul -> bf16/f32], "
    ">=128MB cold-DRAM rotating weights, CUDA events)"
)
LUT = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]


@triton.jit
def _mix(x):
    x = (x ^ (x >> 16)) * 0x7feb352d
    x = (x ^ (x >> 15)) * 0x846ca68b
    return x ^ (x >> 16)


@triton.jit
def _fill_iq4(Dst, Seed, Blocks: tl.constexpr):
    # Match fill_iq4 in sota_per_op_bench.py, including the packed byte order.
    i = tl.program_id(0) * 128 + tl.arange(0, 128)
    word = tl.arange(0, 32)
    bits = _mix(i.to(tl.uint32) ^ Seed.to(tl.uint32))
    noise = (bits >> 8).to(tl.float32) * (2.0 / 16777216.0) - 1.0
    scale = tl.fma(0.5, noise, 1.5) * 1e-5
    header = scale.to(tl.float16).to(tl.uint16, bitcast=True).to(tl.uint32) | (bits & 0xffff0000)
    ptr = Dst.to(tl.pointer_type(tl.uint32)) + 34 * i
    tl.store(ptr, header, i < Blocks)
    tl.store(ptr + 1, bits, i < Blocks)
    codes = _mix(bits[:, None] + word[None, :].to(tl.uint32) * 0x9e3779b9)
    tl.store(ptr[:, None] + 2 + word[None, :], codes, i[:, None] < Blocks)


@triton.jit
def _fill_input(X, Seed, Width: tl.constexpr):
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    bits = _mix(i.to(tl.uint32) ^ Seed.to(tl.uint32))
    x = (bits >> 8).to(tl.float32) * (1.0 / 16777216.0) - 0.5
    tl.store(X + i, x, i < Width)


def packed_weight(n, k, seed):
    w = torch.empty((n, k // 256 * 136), dtype=torch.uint8, device="cuda")
    blocks = n * (k // 256)
    _fill_iq4[(triton.cdiv(blocks, 128),)](w, seed, blocks)
    return w


def workload():
    seed = 0xa36758d7

    def next_seed():
        nonlocal seed
        seed = (seed + 0x9e3779b9) & 0xffffffff
        return seed

    gate = [packed_weight(N, K, next_seed()) for _ in range(SLOTS)]
    up = [packed_weight(N, K, next_seed()) for _ in range(SLOTS)]
    x = torch.empty((LAYERS, K), dtype=torch.float32, device="cuda")
    for row in x.unbind():
        _fill_input[(triton.cdiv(K, 256),)](row, next_seed(), K)
    return x, tuple(zip(gate, up))


def default_config():
    from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1.glu_wpr import GLU_CONFIG, PREPARE_WARPS

    return (*GLU_CONFIG, PREPARE_WARPS)


def launch_prepare(x, q, warps):
    k = x.numel()
    kernel = q8_prepare_w8 if warps == 8 else q8_prepare
    return kernel[(triton.cdiv(k // 32, warps),)](
        x, q, k, num_warps=warps, num_stages=1, enable_fp_fusion=False,
        enable_static_shared=False, maxnreg=80, ptx_options="--minnctapersm=1")


def launch_glu(q, gate, up, out, config):
    warps, pipeline, rows, evict, maxnreg, ptx = config[:6]
    n, k = out.numel(), q.numel() // 36 * 32
    return iq4_q8_glu_wpr[(triton.cdiv(n, warps * rows),)](
        q, gate, up, out, n, k, warps, pipeline, rows, evict,
        num_warps=warps, num_stages=1, maxnreg=maxnreg, ptx_options=ptx,
        enable_fp_fusion=False, enable_static_shared=False)


def kernel_stats(kernel):
    metadata = kernel.metadata
    return {
        "n_regs": kernel.n_regs, "n_spills": kernel.n_spills,
        "ptxas_spill_store_bytes": metadata.ptxas_spill_store_bytes,
        "ptxas_spill_load_bytes": metadata.ptxas_spill_load_bytes,
        "shared_bytes": metadata.shared + getattr(metadata, "static_shared", 0),
        "ttgir_convert_layout_count": kernel.asm["ttgir"].count("ttg.convert_layout"),
        "ptx_bar_sync_count": kernel.asm["ptx"].count("bar.sync"),
    }


def clean_stats(stats):
    return all(value == 0 for key, value in stats.items() if key != "n_regs")


def unpack_iq4(w, k, lut):
    blocks = w.reshape(-1, k // 256, 136)
    delta = blocks[..., :2].contiguous().view(torch.float16).float()
    h = blocks[..., 2:4].contiguous().view(torch.uint16).to(torch.int32)
    low = blocks[..., 4:8].to(torch.int32).repeat_interleave(2, dim=-1)
    g = torch.arange(8, device=w.device, dtype=torch.int32)
    scales = (((low >> (4 * (g % 2))) & 15) | (((h >> (2 * g)) & 3) << 4)) - 32
    codes = blocks[..., 8:].reshape(*blocks.shape[:2], 8, 16)
    values = torch.cat((codes & 15, codes >> 4), dim=-1)
    return (lut[values.long()] * (delta * scales)[..., None]).reshape(-1, k)


def unpack_q8(q):
    groups = q.reshape(-1, 36)
    scale = groups[:, :2].contiguous().view(torch.float16).float()
    return (groups[:, 4:].view(torch.int8).float() * scale).reshape(-1)


def swiglu(gate, up):
    return (gate / (1 + (-gate).exp())) * up


def comparison(actual, expected, *, min_cosine, max_rel_err):
    a, b = actual.double(), expected.double()
    assert torch.isfinite(a).all() and torch.isfinite(b).all(), "Non-finite GLU output"
    assert a.ne(0).any(dim=1).all() and b.ne(0).any(dim=1).all(), "All-zero GLU layer"
    cos = torch.nn.functional.cosine_similarity(a, b, dim=1)
    rel = (a - b).abs().amax(dim=1) / b.abs().amax(dim=1)
    result = {
        "layers": len(a), "min_cosine": cos.min().item(), "min_cosine_layer": cos.argmin().item(),
        "max_rel_err": rel.max().item(), "max_rel_err_layer": rel.argmax().item(),
    }
    result["pass"] = result["min_cosine"] > min_cosine and result["max_rel_err"] <= max_rel_err
    return result


def reference_outputs(x, weights, activations):
    lut = torch.tensor(LUT, dtype=torch.float32, device=x.device)
    results = [x.new_empty((LAYERS, N)) for _ in activations]
    batched = torch.cat(activations, dim=0).T.contiguous()
    for slot, (gate, up) in enumerate(weights):
        layers = torch.arange(slot, LAYERS, SLOTS, device=x.device)
        cols = torch.cat([layers + i * LAYERS for i in range(len(results))])
        inputs = batched[:, cols].contiguous()
        for start in range(0, N, 512):
            end = min(start + 512, N)
            gate_dot = unpack_iq4(gate[start:end], K, lut) @ inputs
            up_dot = unpack_iq4(up[start:end], K, lut) @ inputs
            y = swiglu(gate_dot, up_dot).T
            for result, part in zip(results, y.split(len(layers))):
                result[layers, start:end] = part
    return results


def candidate_outputs(x, weights, config, q_ref=None, old_y=None):
    q = torch.empty(K // 32 * 36, dtype=torch.uint8, device=x.device)
    y = torch.empty((LAYERS, N), device=x.device, dtype=x.dtype)
    q_expected = torch.empty_like(q)
    parity = torch.ones(LAYERS, dtype=torch.bool, device=x.device)
    for i, (act, out) in enumerate(zip(x.unbind(), y.unbind())):
        gate, up = weights[i % SLOTS]
        if q_ref is not None:
            q8_prepare[(triton.cdiv(K // 32, 4),)](act, q_expected, K)
            q_ref[i].copy_(unpack_q8(q_expected))
            if old_y is not None:
                dp4a_single_row[(N,)](q_expected, gate, up, old_y[i], old_y[i], N, K, 1)
        prepare = launch_prepare(act, q, config[-1])
        if q_ref is not None:
            parity[i].copy_((q == q_expected).all())
        glu = launch_glu(q, gate, up, out, config)
    if q_ref is not None:
        assert parity.all(), f"Q8_1 bytes differ at layers {(~parity).nonzero().flatten().tolist()}"
    return y, {"prepare": kernel_stats(prepare), "glu": kernel_stats(glu)}


def gate(x, weights, config):
    old = x.new_empty((LAYERS, N))
    q32, qbf = torch.empty_like(x), torch.empty_like(x)
    xbf = x.bfloat16()
    y32, stats32 = candidate_outputs(x, weights, config, q32, old)
    ybf, statsbf = candidate_outputs(xbf, weights, config, qbf)
    ref32, refbf, unquantized = reference_outputs(x, weights, (q32, qbf, x))
    f32 = dict(min_cosine=0.99999, max_rel_err=1e-4)
    bf16 = dict(min_cosine=0.999, max_rel_err=0.01)
    checks = {
        "fp32_dp4a_single_row": comparison(y32, old, **f32),
        "fp32_dequantized_q8_1": comparison(y32, ref32, **f32),
        "bf16_dequantized_q8_1": comparison(ybf, refbf, **bf16),
        "bf16_fp32_input_q8_1": comparison(ybf, ref32, **bf16),
        "bf16_unquantized_fp32": comparison(ybf, unquantized, **bf16),
    }
    print(json.dumps({"numerics": checks, "fp32": stats32, "bf16": statsbf}), flush=True)
    assert all(item["pass"] for item in checks.values()), "SwiGLU numerical gate failed"
    assert all(clean_stats(s) for s in (*stats32.values(), *statsbf.values())), "Kernel resource gate failed"
    return checks, stats32, (y32, ybf)


def capture_graph(x, weights, config):
    q = torch.empty(K // 32 * 36, dtype=torch.uint8, device=x.device)
    y = x.new_empty((LAYERS, N))
    activations, outputs = x.unbind(), y.unbind()
    # Prime the exact pointer-alignment specializations before capture.
    for i, (act, out) in enumerate(zip(activations, outputs)):
        launch_prepare(act, q, config[-1])
        launch_glu(q, *weights[i % SLOTS], out, config)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for i, (act, out) in enumerate(zip(activations, outputs)):
            launch_prepare(act, q, config[-1])
            launch_glu(q, *weights[i % SLOTS], out, config)
    return graph, q, y


def time_graph(graph, runs):
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for _ in range(runs):
        # SOTA flushes L2 separately only for the LM head. For GLU the three
        # rotating weight pairs supply the cold working set on every replay.
        for _ in range(3):
            graph.replay()
        start.record()
        graph.replay()
        stop.record()
        stop.synchronize()
        sample = start.elapsed_time(stop)
        assert math.isfinite(sample) and sample > 0, f"Invalid CUDA event time {sample}"
        yield sample


def sweep(x, weights, expected, path, env):
    # Screen register caps, then repeat the tuning with an explicit minimum
    # CTA target on the best schedule for each warp count.
    configs = [(*c, "--minnctapersm=1") for c in
               product((4, 8), (False, True), (1, 2), (True, False), (40, 48, 56, 64, None))]
    records = []
    xbf = x.bfloat16()

    def try_config(base):
        config = (*base, 8)
        record = {"config": config}
        y32, stats32 = candidate_outputs(x, weights, config)
        ybf, statsbf = candidate_outputs(xbf, weights, config)
        record["fp32"] = stats32
        record["bf16"] = statsbf
        if all(clean_stats(s) for s in (*stats32.values(), *statsbf.values())):
            for got, ref in zip((y32, ybf), expected):
                torch.testing.assert_close(got, ref, rtol=0, atol=0)
            timings = {}
            for prep in (8, 4):
                graph, q, out = capture_graph(x, weights, (*base, prep))
                timings[prep] = list(time_graph(graph, 1))
            record["runs_ms_by_prepare_warps"] = timings
        else:
            record["status"] = "resource_gate_failed"
        print(json.dumps(record), flush=True)
        records.append(record)
        write_json(path, {"command": command(), "environment": env, "boundary": BOUNDARY, "sweep": records})

    for base in configs:
        try_config(base)
    for warps in (4, 8):
        qualified = [r for r in records if r["config"][0] == warps and "runs_ms_by_prepare_warps" in r]
        if qualified:
            best = min(qualified, key=lambda r: min(r["runs_ms_by_prepare_warps"].values()))
            for ctas in (2, 4, 6):
                try_config((*best["config"][:5], f"--minnctapersm={ctas}"))


def command():
    return shlex.join([sys.executable, *sys.argv])


def environment():
    lease = os.environ["CUDA_VISIBLE_DEVICES"]
    assert torch.cuda.device_count() == 1 and "," not in lease, "Expected one leased GPU"
    assert torch.cuda.get_device_capability() == (12, 0), "Expected SM120"
    gpu, driver = subprocess.check_output(
        ["nvidia-smi", "-i", lease, "--query-gpu=name,driver_version", "--format=csv,noheader"],
        text=True).strip().split(", ")
    assert gpu == "NVIDIA GeForce RTX 5060 Ti"
    flagtree = Path(triton.__file__).resolve().parents[2]
    ptxas = triton.knobs.nvidia.ptxas_blackwell
    return {
        "gpu": gpu, "driver": driver, "torch": torch.__version__,
        "flagtree": subprocess.check_output(["git", "-C", str(flagtree), "rev-parse", "HEAD"],
                                           text=True).strip(),
        "triton": triton.__version__, "flagtree_source": str(flagtree),
        "flagtree_build": "prebuilt in-tree libtriton.so from the local FlagTree checkout; Triton JIT with ptxas",
        "ptxas_path": ptxas.path, "ptxas_version": ptxas.version,
        "flagtree_dirty": bool(subprocess.check_output(
            ["git", "-C", str(flagtree), "status", "--porcelain", "-uno"], text=True).strip()),
        "cuda_visible_devices": lease,
        "flagmega": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    }


def write_json(path, value):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as output:
        json.dump(value, output, indent=2, allow_nan=False)
        output.write("\n")
    Path(output.name).replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--runs-json", type=Path, required=True)
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--gate-only", action="store_true")
    args = parser.parse_args()
    if args.runs < 2 and not (args.sweep or args.gate_only):
        parser.error("At least two official runs are required")
    env = environment()
    torch.set_float32_matmul_precision("highest")
    x, weights = workload()
    config = default_config()
    checks, stats, outputs = gate(x, weights, config)
    if args.gate_only:
        write_json(args.runs_json, {"command": command(), "numerics": checks, "kernel_stats": stats})
        return
    if args.sweep:
        sweep(x, weights, outputs, args.runs_json, env)
        return
    graph, q, y = capture_graph(x, weights, config)
    samples = []
    result = {
        "command": command(), "kernel": "iq4_q8_mlp_glu", "boundary": BOUNDARY,
        "metric": "latency_ms", "unit": "ms", "direction": "lower", "runs": samples,
        "numerics": "pass", "numerical_checks": checks, "configuration": config,
        "kernel_stats": {**stats["glu"], "prepare": stats["prepare"], "graph_kernel_count": LAYERS * 2},
        "environment": env, "logical_bytes_per_step": PAYLOAD,
        "rotated_weight_bytes": SLOTS * 2 * N * ROW_BYTES, "timed_dtype": "float32",
    }
    for sample in time_graph(graph, args.runs):
        print(f"Run {len(samples) + 1}: {sample!r} ms", flush=True)
        samples.append(sample)
        median = statistics.median(samples)
        bandwidth = PAYLOAD / median / 1e6
        result.update(median_ms=median, effective_GB_s=bandwidth,
                      pct_of_peak_448GBs=100 * bandwidth / 448)
        write_json(args.runs_json, result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
