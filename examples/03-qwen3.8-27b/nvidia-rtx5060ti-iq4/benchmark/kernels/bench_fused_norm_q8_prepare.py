# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare g001 and g002 over one decode step's norm/Q8 launches."""

import argparse
import itertools
import json
import os
from pathlib import Path
import random
import shlex
import statistics
import subprocess
import sys

import torch
import triton
import triton.language as tl

from flagmega.runtime.backends.triton.kernels.nvidia.sm120.iq4_xs_q8_1.glu_wpr import q8_prepare_w8
from flagmega.runtime.backends.triton.kernels.nvidia.sm120.norm_q8 import add_norm_stats_sm120_fast, add_rms_norm_q8_sm120, norm_apply_q8_sm120

D = 5120
EPS = 9.999999974752427e-07
LAYERS = 64
A_GEOMETRIES = tuple(itertools.product((8, 16), (True, False)))
C_GEOMETRIES = ((8, 4), (8, 8), (16, 2), (16, 4), (16, 8))
COMPILE_OPTIONS = dict(enable_fp_fusion=False, ptx_options="--minnctapersm=1")


@triton.jit
def _g001_add_norm_stats(src, addend, out, stats, D: tl.constexpr):
    ss = tl.zeros((128,), tl.float32)
    for start in tl.range(0, D, 128):
        off = start + tl.arange(0, 128)
        value = (tl.load(src + off) + tl.load(addend + off)).to(tl.bfloat16)
        tl.store(out + off, value)
        wide = value.to(tl.float32)
        ss += wide * wide
    tl.store(stats, tl.sum(ss, 0))


@triton.jit
def _g001_norm_apply(x, stats, gamma, bias, out, D: tl.constexpr, EPS: tl.constexpr):
    for start in tl.range(0, D, 1024):
        off = start + tl.arange(0, 1024)
        ss = tl.load(stats)
        inv_rms = tl.rsqrt(tl.maximum(ss / float(D), 0.0) + EPS)
        norm = tl.load(x + off).to(tl.float32) * inv_rms
        tl.store(out + off, (norm * tl.load(gamma + off) + tl.load(bias + off)).to(tl.bfloat16))


def _a(src, addend, gamma, out, q8, geometry):
    warps, keep = geometry
    return add_rms_norm_q8_sm120[(1, 1, 1)](
        src, addend, gamma, out, q8, D, EPS, warps, keep, num_warps=warps, **COMPILE_OPTIONS)


def _b(x, stats, gamma, q8, out, dual):
    return norm_apply_q8_sm120[(20, 1, 1)](
        x, stats, gamma, q8, out, D, EPS, dual, num_warps=8, **COMPILE_OPTIONS)


def _c(src, addend, out, stats, geometry):
    warps, vec = geometry
    return add_norm_stats_sm120_fast[(1, 1, 1)](
        src, addend, out, stats, D, warps * 32 * vec, vec, warps, num_warps=warps, **COMPILE_OPTIONS)


def _g001_stats(src, addend, out, stats):
    _g001_add_norm_stats[(1, 1, 1)](src, addend, out, stats, D, num_warps=4, **COMPILE_OPTIONS)


def _g001_norm_q8(x, stats, gamma, bias, out, q8):
    _g001_norm_apply[(1, 1, 1)](x, stats, gamma, bias, out, D, EPS, num_warps=4, **COMPILE_OPTIONS)
    q8_prepare_w8[(20, 1, 1)](out, q8, D, num_warps=8, maxnreg=80, num_stages=1, **COMPILE_OPTIONS)


def _resources(compiled):
    return dict(n_regs=compiled.n_regs, n_spills=compiled.n_spills,
                convert_layout=compiled.asm["ttgir"].count("ttg.convert_layout"))


def _bf16():
    return torch.empty((1, D), device="cuda", dtype=torch.bfloat16)


def _q8():
    return torch.empty((1, D // 32, 36), device="cuda", dtype=torch.uint8)


def _stats():
    return torch.empty((1, 1, 1), device="cuda", dtype=torch.float32)


def _inputs(layers):
    generator = torch.Generator(device="cuda").manual_seed(5920)
    data = torch.randn((layers + 1, 5, 1, D), device="cuda", generator=generator)
    return data[:, :3].bfloat16(), data[:, 3:] + 1.0, torch.zeros_like(data[0, 0])


def _bf16_equal(actual, expected):
    return torch.equal(actual.view(torch.int16), expected.view(torch.int16))


def _dequantize(packed):
    scale = packed[..., :2].contiguous().view(torch.float16).float()
    codes = packed[..., 4:].view(torch.int8).float()
    return (scale * codes).flatten(), codes


def numerical_gates(a_geometries=A_GEOMETRIES, c_geometries=C_GEOMETRIES, *, layers=LAYERS):
    values, weights, bias = _inputs(layers)
    a_health, c_health, b_health = {}, {}, {}
    max_diff, min_cosine, max_stats_error = 0, 1.0, 0.0
    for layer in range(layers + 1):
        x, src, addend = values[layer]
        gamma, post_gamma = weights[layer]
        expected_res, expected_stats = _bf16(), _stats()
        _g001_stats(src, addend, expected_res, expected_stats)
        expected_bf16, expected_q8 = _bf16(), _q8()
        _g001_norm_q8(x, expected_stats, gamma, bias, expected_bf16, expected_q8)
        dual = layer < layers and layer % 4 != 3
        bf16, q8 = _bf16(), _q8()
        b_health[dual] = _resources(_b(x, expected_stats, gamma, q8, bf16, dual))
        assert torch.equal(q8, expected_q8), f"B Q8 bytes differ on layer {layer}"
        assert not dual or _bf16_equal(bf16, expected_bf16), f"B BF16 bits differ on layer {layer}"
        if layer == layers:
            break

        _g001_norm_q8(expected_res, expected_stats, post_gamma, bias, expected_bf16, expected_q8)
        reference, reference_codes = _dequantize(expected_q8)
        for geometry in a_geometries:
            # Exercise both permitted exact aliases.
            first, second = src.clone(), addend.clone()
            residual = first if layer % 2 else second
            a_health[geometry] = _resources(_a(first, second, post_gamma, residual, q8, geometry))
            assert _bf16_equal(residual, expected_res), f"A residual differs on layer {layer}, {geometry}"
            value, codes = _dequantize(q8)
            difference = int((codes - reference_codes).abs().max())
            cosine = float(torch.nn.functional.cosine_similarity(value.double(), reference.double(), dim=0))
            max_diff, min_cosine = max(max_diff, difference), min(min_cosine, cosine)
            assert difference <= 1 and cosine > 0.99999, (layer, geometry, difference, cosine)
        for geometry in c_geometries:
            residual, stats = addend.clone(), _stats()
            c_health[geometry] = _resources(_c(src, residual, residual, stats, geometry))
            assert _bf16_equal(residual, expected_res), f"C residual differs on layer {layer}, {geometry}"
            error = float(((stats - expected_stats).abs() / expected_stats).max())
            max_stats_error = max(max_stats_error, error)
            assert error <= 1e-5, (layer, geometry, error)

    assert all(not v["n_spills"] and not v["convert_layout"] for v in b_health.values()), b_health
    evidence = dict(layers=layers, final_norm=True, max_a_code_diff=max_diff, min_a_cosine=min_cosine,
                    max_c_stats_relative_error=max_stats_error)
    print(json.dumps(dict(numerics="pass", **evidence)), flush=True)
    return a_health, b_health, c_health, evidence


def _graph(a_geometry=None, c_geometry=None):
    values, weights, bias = _inputs(LAYERS)
    hidden = values[0, 0]
    stats = hidden.float().square().sum().reshape(1, 1, 1)
    buffers = []
    steps = 0

    def suite():
        nonlocal hidden, stats, steps
        for layer in range(LAYERS + 1):
            gamma, post_gamma = weights[layer]
            q8, norm = _q8(), _bf16()
            buffers.extend((q8, norm))
            if a_geometry is None:
                _g001_norm_q8(hidden, stats, gamma, bias, norm, q8)
                steps += 2
            else:
                _b(hidden, stats, gamma, q8, norm, layer < LAYERS and layer % 4 != 3)
                steps += 1
            if layer == LAYERS:
                break
            _, attention, mlp = values[layer]
            residual = hidden if layer else _bf16()
            q8, norm, post_stats = _q8(), _bf16(), _stats()
            buffers.extend((residual, q8, norm, post_stats))
            if a_geometry is None:
                _g001_stats(attention, hidden, residual, post_stats)
                _g001_norm_q8(residual, post_stats, post_gamma, bias, norm, q8)
                steps += 3
            else:
                _a(attention, hidden, post_gamma, residual, q8, a_geometry)
                steps += 1
            hidden, stats = _bf16(), _stats()
            buffers.extend((hidden, stats))
            if c_geometry is None:
                _g001_stats(mlp, residual, hidden, stats)
            else:
                _c(mlp, residual, hidden, stats, c_geometry)
            steps += 1

    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        suite()
    assert steps == (386 if a_geometry is None else 193)
    # The graph owns captured allocations. Keep externally allocated inputs alive.
    return graph, (values, weights, bias, buffers)


def _time(graph_and_inputs, runs, repeats):
    graph, _ = graph_and_inputs
    for _ in range(10):
        graph.replay()
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(runs)]
    for start, end in events:
        start.record()
        for _ in range(repeats):
            graph.replay()
        end.record()
    torch.cuda.synchronize()
    return [start.elapsed_time(end) / repeats for start, end in events]


def _write(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--runs-json", type=Path, required=True)
    args = parser.parse_args()
    if args.runs < 2:
        parser.error("--runs requires at least two measurements")
    if torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError("Requires an SM120 CUDA device")
    def command(*argv):
        return subprocess.check_output(argv, text=True).strip()

    device = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    gpu, driver = command("nvidia-smi", "-i", device, "--query-gpu=name,driver_version",
                          "--format=csv,noheader").split(", ", 1)
    flagtree = Path(triton.__file__).resolve().parents[2]
    environment = dict(gpu=gpu, driver=driver, torch=torch.__version__,
                       flagtree=command("git", "-C", str(flagtree), "rev-parse", "HEAD"))
    result = dict(command=shlex.join([sys.executable, *sys.argv]), unit="ms", environment=environment,
                  runs=[], baseline_runs=[], sweep=[], repeats_per_run=100)
    _write(args.runs_json, result)

    a_health, b_health, c_health, result["numerical_evidence"] = numerical_gates()
    result["resources"] = {"A": [dict(warps=w, keep_in_regs=k, **v) for (w, k), v in a_health.items()],
                           "B": [dict(dual_output=k, **v) for k, v in b_health.items()],
                           "C": [dict(warps=w, vec=k, **v) for (w, k), v in c_health.items()]}
    for family, resources in result["resources"].items():
        print(f"{family} resources {resources}", flush=True)
    _write(args.runs_json, result)

    def eligible(resources):
        return resources["n_spills"] == resources["convert_layout"] == 0

    candidates = []
    for a, c in itertools.product(A_GEOMETRIES, C_GEOMETRIES):
        if eligible(a_health[a]) and eligible(c_health[c]):
            record = dict(a=a, c=c, runs=[])
            candidates.append((_graph(a, c), record))
            result["sweep"].append(record)
    if not candidates:
        raise RuntimeError("No spill- and layout-conversion-free A/C pair")

    # Interleave contenders to distribute clock and temperature drift.
    order = list(range(len(candidates)))
    rng = random.Random(5120)
    for _ in range(args.runs):
        rng.shuffle(order)
        for index in order:
            graph, record = candidates[index]
            record["runs"].extend(_time(graph, 1, result["repeats_per_run"]))
            _write(args.runs_json, result)
    for record in result["sweep"]:
        print(json.dumps(record), flush=True)
    fused, winner = min(candidates, key=lambda pair: statistics.median(pair[1]["runs"]))

    baseline = _graph()
    pair = [(baseline, "baseline_runs"), (fused, "runs")]
    for index in range(args.runs):
        for graph, key in pair if index % 2 == 0 else reversed(pair):
            result[key].extend(_time(graph, 1, result["repeats_per_run"]))
            _write(args.runs_json, result)
    result["selected"] = {"a": winner["a"], "c": winner["c"]}
    _write(args.runs_json, result)
    print(json.dumps({k: v for k, v in result.items() if k != "sweep"}), flush=True)


if __name__ == "__main__":
    main()
