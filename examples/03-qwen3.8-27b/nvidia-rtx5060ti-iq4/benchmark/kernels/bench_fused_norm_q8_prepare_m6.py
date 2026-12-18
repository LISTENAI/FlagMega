# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Gate and time the SM120 norm and Q8_1 launches in a 64-layer verify step."""

import argparse
from itertools import product
import json
import os
from pathlib import Path
import random
import shlex
from statistics import median
import subprocess
import sys

import torch
import triton
import triton.language as tl

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from bench_fused_norm_q8_prepare import (
    COMPILE_OPTIONS, D, EPS, LAYERS, _bf16_equal, _g001_add_norm_stats,
    _g001_norm_apply, _g001_norm_q8, _g001_stats, _time, _write,
)
from flagmega.runtime.backends.triton.kernels.nvidia.sm120.iq4_xs_q8_1.glu_wpr import q8_prepare_w8
from flagmega.runtime.backends.triton.kernels.nvidia.sm120.norm_q8 import add_norm_stats_sm120_fast, add_rms_norm_q8_sm120, norm_apply_q8_sm120, norm_apply_sm120_fast, norm_stats_sm120_fast
from flagmega.codegen.triton.candidates.norm.platforms.nvidia.sm120.norm_q8 import norm_geometry

BOUNDARY = (
    "64-layer + final_norm multi-row T={rows} residual-add + RMSNorm + Q8_1 quantization total "
    "GPU kernel time per verify step (64x [2x (residual add + RMSNorm D=5120 + Q8_1 prepare K=5120)] "
    "+ 1x [final RMSNorm D=5120 + Q8_1 prepare K=5120] at M={rows}, CUDA events)"
)
FAMILIES = {"A": "add_rms_norm_q8", "B": "norm_apply_q8", "C": "add_norm_stats",
            "stats": "norm_stats", "apply": "norm_apply"}
REPEATS = 100


def default_geometry(rows):
    return {key: norm_geometry(family, rows) for key, family in FAMILIES.items()}


def _geometries():
    stages = (1, 3)
    return {
        "A": [dict(num_warps=w, keep_in_regs=k, num_stages=s)
              for w, k, s in product((8, 16, 32), (True, False), stages)],
        "B": [dict(num_warps=w, groups_per_warp=g, col_share=shared, num_stages=s)
              for shared, pairs in ((False, product((4, 8), (1, 2, 4))),
                                    (True, ((2, 1), (4, 1), (8, 1), (4, 2))))
              for w, g in pairs for s in stages if D % (w * 32 * g) == 0],
        "C": [dict(num_warps=w, vec=v, tile=w * 32 * v, num_stages=s)
              for w, v in ((8, 4), (8, 8), (16, 2), (16, 4), (16, 8), (32, 4), (32, 8))
              for s in stages],
    }


def _activation(rows):
    return torch.empty((rows, D), device="cuda", dtype=torch.bfloat16)


def _q8(rows):
    return torch.empty((rows, D // 32, 36), device="cuda", dtype=torch.uint8)


def _stats(rows):
    return torch.empty((1, rows, 1), device="cuda", dtype=torch.float32)


def _inputs(rows, layers):
    rng = torch.Generator(device="cuda").manual_seed(5920)
    values = torch.randn((layers + 1, 3, rows, D), generator=rng, device="cuda", dtype=torch.bfloat16)
    values[:, 0, :, 0] = -0.0
    weights = torch.rand((layers + 1, 2, D), generator=rng, device="cuda") * 0.8 + 0.2
    return values, weights


def _launch(family, geometry, rows, *args, dual=False):
    w = geometry["num_warps"]
    options = dict(num_warps=w, num_stages=geometry["num_stages"], **COMPILE_OPTIONS)
    row_grid = (rows, 1, 1)
    if family == "A":
        return add_rms_norm_q8_sm120[row_grid](*args, D, EPS, w, geometry["keep_in_regs"], **options)
    if family == "B":
        groups, shared = geometry["groups_per_warp"], geometry["col_share"]
        grid = (D // (w * 32 * groups), 1 if shared else rows, 1)
        return norm_apply_q8_sm120[grid](*args, D, EPS, dual, w, rows, groups, shared, **options)
    tile, vec = geometry["tile"], geometry["vec"]
    if family == "C":
        return add_norm_stats_sm120_fast[row_grid](*args, D, tile, vec, w, **options)
    if family == "stats":
        return norm_stats_sm120_fast[row_grid](*args, D, tile, vec, w, **options)
    return norm_apply_sm120_fast[(triton.cdiv(D, tile), rows, 1)](*args, D, EPS, vec, w, **options)


def _resources(compiled):
    return dict(n_regs=compiled.n_regs, n_spills=compiled.n_spills,
                ttgir_convert_layout_count=compiled.asm["ttgir"].count("ttg.convert_layout"))


def _eligible(resources):
    return all(resource["n_spills"] == resource["ttgir_convert_layout_count"] == 0
               for resource in resources.values())


def _dequantize(packed):
    scales = packed[..., :2].contiguous().view(torch.float16).double()
    codes = packed[..., 4:].view(torch.int8)
    return (codes * scales).flatten(1), codes


def numerical_gate(rows, geometries, *, layers=LAYERS):
    """Check each row and each layer against the original row-wise kernels."""
    values, weights = _inputs(rows, layers)
    zero = torch.zeros(D, device="cuda")
    zero_bf16 = torch.zeros_like(values[0, 0])
    bias = (weights[0, 0] - 0.6) * 0.125
    residual, ref_bf16, bf16 = (_activation(rows) for _ in range(3))
    ref_stats, stats = _stats(rows), _stats(rows)
    ref_q8, q8 = _q8(rows), _q8(rows)
    evidence = dict(rows=rows, layers=layers, max_a_code_diff=0, min_a_cosine=1.0,
                    min_a_fp32_cosine=1.0, max_c_stats_relative_error=0.0,
                    max_standalone_stats_relative_error=0.0)
    resources = {}

    def launch(key, *args, dual=False):
        compiled = _launch(key, geometries[key], rows, *args, dual=dual)
        name = f"B.dual={dual}" if key == "B" else key
        health = _resources(compiled)
        assert _eligible({name: health}), (rows, name, geometries[key], health)
        resources[name] = health

    for layer, ((value, source, addend), (gamma, post_gamma)) in enumerate(zip(values, weights, strict=True)):
        if "B" in geometries or "apply" in geometries or "stats" in geometries:
            for row in range(rows):
                _g001_stats(value[row], zero_bf16[row], residual[row], ref_stats[:, row])
                _g001_norm_q8(value[row], ref_stats[:, row], gamma, zero, ref_bf16[row], ref_q8[row])
        if "B" in geometries:
            launch("B", value, ref_stats, gamma, q8, bf16)
            assert torch.equal(q8, ref_q8), ("B single", rows, layer)
            launch("B", value, ref_stats, gamma, q8, bf16, dual=True)
            assert torch.equal(q8, ref_q8) and _bf16_equal(bf16, ref_bf16), ("B dual", rows, layer)
            inplace = value.clone()
            launch("B", inplace, ref_stats, gamma, q8, inplace, dual=True)
            assert torch.equal(q8, ref_q8) and _bf16_equal(inplace, ref_bf16), ("B alias", rows, layer)
        if "stats" in geometries:
            launch("stats", value, stats)
            error = float(((stats - ref_stats).abs() / ref_stats).max())
            assert error <= 1e-5, ("stats", rows, layer, error)
            evidence["max_standalone_stats_relative_error"] = max(evidence["max_standalone_stats_relative_error"], error)
        if "apply" in geometries:
            for row in range(rows):
                _g001_norm_q8(value[row], ref_stats[:, row], gamma, bias, ref_bf16[row], ref_q8[row])
            inplace = value.clone()
            launch("apply", inplace, ref_stats, gamma, bias, inplace)
            assert _bf16_equal(inplace, ref_bf16), ("apply", rows, layer)
        if layer == layers or not ({"A", "C"} & geometries.keys()):
            continue
        for row in range(rows):
            _g001_stats(source[row], addend[row], residual[row], ref_stats[:, row])
        if "A" in geometries:
            for row in range(rows):
                _g001_norm_q8(residual[row], ref_stats[:, row], post_gamma, zero, ref_bf16[row], ref_q8[row])
            expected, ref_codes = _dequantize(ref_q8)
            wide = residual.float()
            rms = torch.rsqrt(wide.square().mean(dim=1, keepdim=True) + EPS)
            assert bool(torch.all(torch.isfinite(rms) & (rms > 0)))
            reference = (wide * rms * post_gamma).double()
            for alias in (0, 1):
                args = (source.clone(), addend.clone())
                out = args[alias]
                launch("A", *args, post_gamma, out, q8)
                assert _bf16_equal(out, residual), ("A residual", rows, layer, alias)
                actual, codes = _dequantize(q8)
                assert bool(torch.all(torch.isfinite(actual).all(dim=1) & (actual.norm(dim=1) > 0)))
                diff = int((codes.short() - ref_codes.short()).abs().amax(dim=1).max())
                cos = float(torch.nn.functional.cosine_similarity(actual, expected, dim=1).min())
                fp32_cos = float(torch.nn.functional.cosine_similarity(actual, reference, dim=1).min())
                assert diff <= 1 and cos > 0.99999 and fp32_cos >= 0.999, (rows, layer, alias, diff, cos, fp32_cos)
                evidence["max_a_code_diff"] = max(evidence["max_a_code_diff"], diff)
                evidence["min_a_cosine"] = min(evidence["min_a_cosine"], cos)
                evidence["min_a_fp32_cosine"] = min(evidence["min_a_fp32_cosine"], fp32_cos)
        if "C" in geometries:
            inplace = addend.clone()
            launch("C", source, inplace, inplace, stats)
            assert _bf16_equal(inplace, residual), ("C residual", rows, layer)
            error = float(((stats - ref_stats).abs() / ref_stats).max())
            assert error <= 1e-5, ("C stats", rows, layer, error)
            evidence["max_c_stats_relative_error"] = max(evidence["max_c_stats_relative_error"], error)
    return dict(numerics="pass", resources=resources, **evidence)


def _screen_resources(family, geometry, rows):
    x, addend, out = (_activation(rows) for _ in range(3))
    gamma = torch.empty(D, device="cuda")
    q8, stats = _q8(rows), _stats(rows)
    if family == "B":
        return {f"B.dual={dual}": _resources(_launch(family, geometry, rows, x, stats, gamma, q8, out, dual=dual))
                for dual in (False, True)}
    args = (x, addend, gamma, out, q8) if family == "A" else (x, addend, out, stats)
    return {family: _resources(_launch(family, geometry, rows, *args))}


@triton.jit
def _reference_stats(SRC, ADDEND, OUT, STATS, WIDTH: tl.constexpr):
    row = tl.program_id(0)
    _g001_add_norm_stats(SRC + row * WIDTH, ADDEND + row * WIDTH,
                        OUT + row * WIDTH, STATS + row, WIDTH)


@triton.jit
def _reference_norm(X, STATS, GAMMA, BIAS, OUT, WIDTH: tl.constexpr, EPSILON: tl.constexpr):
    row = tl.program_id(0)
    _g001_norm_apply(X + row * WIDTH, STATS + row, GAMMA, BIAS, OUT + row * WIDTH, WIDTH, EPSILON)


def _graph(rows, geometries, *, reference=False, launch=_launch):
    values, weights = _inputs(rows, LAYERS)
    hidden = values[0, 0]
    stats = hidden.float().square().sum(dim=1).reshape(1, rows, 1)
    family_args = []
    for layer in range(LAYERS + 1):
        gamma, post_gamma = weights[layer]
        dual = layer == LAYERS or layer % 4 != 3
        if "B" in geometries:
            family_args.append(("B", (hidden, stats, gamma, _q8(rows), _activation(rows)), dual))
        if layer == LAYERS:
            break
        initial, attention, mlp = values[layer]
        residual = _activation(rows)
        if "A" in geometries:
            family_args.append(("A", (attention, hidden, post_gamma, residual, _q8(rows)), False))
        else:
            residual = initial
        hidden = _activation(rows)
        stats = _stats(rows)
        if "C" in geometries:
            family_args.append(("C", (mlp, residual, hidden, stats), False))
        else:
            hidden = values[layer + 1, 0]
            stats = hidden.float().square().sum(dim=1).reshape(1, rows, 1)

    expected = sum(LAYERS + (family == "B") for family in geometries)
    assert len(family_args) == expected
    if len(geometries) == 3:
        assert expected == 193

    bias = torch.zeros(D, device="cuda") if reference else None
    post_norms = [(_activation(rows), _stats(rows)) for _ in range(LAYERS)] if reference else []

    def ref_stats(x, addend, out, ss):
        _reference_stats[(rows, 1, 1)](x, addend, out, ss, D, num_warps=4, **COMPILE_OPTIONS)

    def ref_norm_q8(x, ss, gamma, out, q8):
        _reference_norm[(rows, 1, 1)](x, ss, gamma, bias, out, D, EPS, num_warps=4, **COMPILE_OPTIONS)
        q8_prepare_w8[(rows * D // 256, 1, 1)](out, q8, D, rows, num_warps=8, maxnreg=80,
                                                num_stages=1, **COMPILE_OPTIONS)

    def suite():
        count = 0
        post = iter(post_norms)
        for family, args, dual in family_args:
            if not reference:
                launch(family, geometries[family], rows, *args, dual=dual)
                count += 1
            elif family == "B":
                x, ss, gamma, q8, out = args
                ref_norm_q8(x, ss, gamma, out, q8)
                count += 2
            elif family == "A":
                x, addend, gamma, residual, q8 = args
                out, ss = next(post)
                ref_stats(x, addend, residual, ss)
                ref_norm_q8(residual, ss, gamma, out, q8)
                count += 3
            else:
                x, addend, out, ss = args
                ref_stats(x, addend, out, ss)
                count += 1
        assert count == (386 if reference else expected)

    suite()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        suite()
    return graph, (family_args, bias, post_norms)


def _interleave(candidates, runs, save):
    order = list(range(len(candidates)))
    rng = random.Random(D)
    for _ in range(runs):
        rng.shuffle(order)
        for index in order:
            graph, record = candidates[index]
            record["runs"].extend(_time(graph, 1, REPEATS))
            save()


def _sweep(rows, runs, result, save):
    screened = result["sweep"] = {family: [] for family in ("A", "B", "C")}
    top = {}
    # Finish numerical and resource screening for every geometry before timing.
    for family, candidates in _geometries().items():
        for geometry in candidates:
            record = dict(geometry=geometry, runs=[])
            screened[family].append(record)
            try:
                record["resources"] = _screen_resources(family, geometry, rows)
                if _eligible(record["resources"]):
                    record["gate"] = numerical_gate(rows, {family: geometry})
                else:
                    record["rejected"] = "spills or layout conversions"
            except Exception as exc:
                record["rejected"] = f"{type(exc).__name__}: {exc}"
            save()
            print(json.dumps(dict(family=family, **record)), flush=True)
    for family, records in screened.items():
        contenders = [(_graph(rows, {family: record["geometry"]}), record)
                      for record in records if record.get("gate")]
        if not contenders:
            raise RuntimeError(f"No eligible candidate for {family}")
        _interleave(contenders, runs, save)
        top[family] = sorted((record for _, record in contenders), key=lambda r: median(r["runs"]))[:2]
    result["head_to_head"] = [
        dict(geometry={family: record["geometry"] for family, record in zip(top, records, strict=True)}, runs=[])
        for records in product(*top.values())
    ]
    contenders = [(_graph(rows, record["geometry"]), record) for record in result["head_to_head"]]
    _interleave(contenders, runs, save)
    return min(result["head_to_head"], key=lambda r: median(r["runs"]))


def _environment():
    device = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    gpu, driver = subprocess.check_output(
        ["nvidia-smi", "-i", device, "--query-gpu=name,driver_version", "--format=csv,noheader"],
        text=True).strip().split(", ", 1)
    checkout = Path(triton.__file__).resolve().parents[2]
    revision = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    return dict(gpu=gpu, driver=driver, torch=torch.__version__, flagtree=revision)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, choices=range(1, 7), default=6)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--runs-json", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--sweep", action="store_true")
    mode.add_argument("--gate-only", action="store_true")
    args = parser.parse_args()
    if args.runs < 2:
        parser.error("--runs requires at least two measurements")
    if torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError("Requires an SM120 CUDA device")
    result = dict(command=shlex.join([sys.executable, *sys.argv]), unit="ms", environment=_environment(),
                  rows=args.rows, boundary=BOUNDARY.format(rows=args.rows), repeats_per_run=REPEATS,
                  runs=[], gates=[])

    def save():
        _write(args.runs_json, result)

    save()
    try:
        for rows in range(1, 7):
            gate = numerical_gate(rows, default_geometry(rows))
            result["gates"].append(gate)
            print(json.dumps(gate), flush=True)
            save()
        if args.sweep:
            winner = _sweep(args.rows, args.runs, result, save)
            result.update(selected=winner["geometry"], runs=winner["runs"])
        elif not args.gate_only:
            geometry = default_geometry(args.rows)
            result["selected"] = {family: geometry[family] for family in ("A", "B", "C")}
            graph = _graph(args.rows, result["selected"])
            for _ in range(args.runs):
                result["runs"].extend(_time(graph, 1, REPEATS))
                save()
    except Exception as exc:
        result["failure"] = f"{type(exc).__name__}: {exc}"
        save()
        raise
    save()
    print(json.dumps({key: value for key, value in result.items() if key not in ("sweep", "head_to_head")}))


if __name__ == "__main__":
    main()
