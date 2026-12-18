#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Check exact split-plane quantization and time the decode epilogue kernels."""

import argparse
from functools import partial
import json
from pathlib import Path
import shlex
import subprocess
import sys

import torch
import triton
import triton.language as tl
from triton.experimental.tle.language import gpu

from flagmega.runtime.backends.triton.kernels.nvidia.sm90.gdn_whole_head_phased import whole_head_sm90_norm_v5
from flagmega.runtime.backends.triton.kernels.nvidia.common.fp32_router_logits import (
    router_four_rows_k256, router_row_k256,
)
from flagmega.runtime.backends.triton.kernels.portable.ggml_dequant import q8_1_quantize
from flagmega.runtime.backends.triton.kernels.portable.residual_inject import gated_residual_inject
from flagmega.runtime.backends.triton.kernels.portable.hc_collapse_q8 import collapse_q8


@triton.jit
def hc_reference(norm, up, mixed, TILE: tl.constexpr):
    col = tl.program_id(0) * TILE + tl.arange(0, TILE)
    value = tl.full((TILE,), 0.0, tl.float32)
    for stream in tl.static_range(4):
        x = tl.load(norm + stream * 2048 + col)
        u = tl.load(up + stream * 2048 + col)
        value += x * (1.0 / (1.0 + tl.exp(-u)))
    tl.store(mixed + col, value * 0.5)


@triton.jit
def hc_fused(norm, up, mixed, packed, TILE: tl.constexpr, WARPS: tl.constexpr):
    collapse_q8(norm, up, mixed, packed, 0, tl.program_id(0) * TILE, 2048, 4, 0.5, TILE, WARPS)


@triton.jit
def q8_reference(value, result, WIDTH: tl.constexpr):
    layout: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [4, 1], [1, 0])
    groups: tl.constexpr = gpu.SlicedEncoding(1, layout)
    lanes: tl.constexpr = gpu.SlicedEncoding(0, layout)
    group = 4 * tl.program_id(0) + gpu.set_layout(tl.arange(0, 4), groups)
    lane = gpu.set_layout(tl.arange(0, 32), lanes)
    offset = group[:, None] * 32 + lane[None, :]
    data = tl.load(value + offset)
    codes, scales = q8_1_quantize(tl.reshape(data, (128,)), 128, False)
    tl.store(result + offset, codes.to(tl.int8).to(tl.uint8))
    tl.store((result + WIDTH).to(tl.pointer_type(tl.float32)) + group, scales)


@triton.jit
def norm_kernel(core, z, gamma, output, Q8: tl.constexpr):
    whole_head_sm90_norm_v5(core, z, gamma, output, tl.program_id(0), 1e-6, 32, 1, ".cs", ".cs", Q8_1=Q8)


@triton.jit
def combine_reference(parts, scores, routed):
    col = tl.program_id(0) * 256 + tl.arange(0, 256)
    value = tl.load(parts + col) * tl.load(scores)
    for rank in tl.static_range(1, 8):
        value = value + tl.load(parts + rank * 2048 + col) * tl.load(scores + rank)
    tl.store(routed + col, value)


@triton.jit
def inject_reference(streams, logit, down, routed, injection, output, ROUND: tl.constexpr):
    col = tl.program_id(0) * 256 + tl.arange(0, 256)
    d = col % 2048
    gate = tl.load(injection + col // 2048)
    residual = tl.load(routed + d) + tl.load(down + d) * tl.sigmoid(tl.load(logit))
    result = tl.load(streams + col) + gate * residual
    if ROUND:
        result = result.to(tl.bfloat16).to(tl.float32)
    tl.store(output + col, result)


def captured_runs(launch, runs):
    graph = torch.cuda.CUDAGraph()
    repeats = 128
    with torch.cuda.graph(graph):
        for _ in range(repeats):
            launch()
    graph.replay()
    values = []
    for _ in range(runs):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        values.append(start.elapsed_time(end) / repeats)
    return values


def compiler_checks(compiled):
    return {
        "convert_layout": compiled.asm["ttgir"].count("ttg.convert_layout"),
        "spills": compiled.n_spills,
        "registers": compiled.n_regs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=6)
    parser.add_argument("--runs-json", type=Path, required=True)
    args = parser.parse_args()
    if args.runs < 2 or torch.cuda.get_device_capability() != (12, 0):
        parser.error("Use an SM120 GPU and at least two runs.")
    torch.manual_seed(27)

    def rand(width):
        return torch.randn(width, device="cuda") * 0.5

    def packed(width):
        return torch.empty(width // 32 * 36, device="cuda", dtype=torch.uint8)

    stream, up, core, z, gamma = (rand(width) for width in (8192, 8192, 4096, 4096, 128))
    stream.view(4, 2048)[:, :32].zero_()
    core[:32].zero_()
    mixed, mixed_ref = torch.empty_like(stream[:2048]), torch.empty_like(stream[:2048])
    norm_ref = torch.empty_like(core)
    hc_q8, hc_q8_ref = packed(2048), packed(2048)
    norm_q8, norm_q8_ref = packed(4096), packed(4096)
    ba_weight = rand(64 * 2048).view(64, 2048).bfloat16()
    ba, ba_ref = torch.empty(64, device="cuda"), torch.empty(64, device="cuda")
    weight = rand(2048).bfloat16()
    gate_logit = torch.empty(1, device="cuda")
    residual, down, routed, injection, parts, scores = (rand(width) for width in (8192, 2048, 2048, 4, 16384, 8))
    scores = scores.softmax(dim=0)
    injection = (injection * 0.25).sigmoid() * 2.0
    output, output_ref = torch.empty_like(residual), torch.empty_like(residual)

    def reference(round_output):
        hc_reference[(8,)](stream, up, mixed_ref, 256, num_warps=4)
        q8_reference[(16,)](mixed_ref, hc_q8_ref, 2048, num_warps=4)
        norm_kernel[(32,)](core, z, gamma, norm_ref, False, num_warps=1)
        q8_reference[(32,)](norm_ref, norm_q8_ref, 4096, num_warps=4)
        router_four_rows_k256[(8,)](mixed_ref, ba_weight[:32], ba_ref[:32], 2048, num_warps=4)
        router_four_rows_k256[(8,)](mixed_ref, ba_weight[32:], ba_ref[32:], 2048, num_warps=4)
        router_row_k256[(1,)](mixed_ref, weight, gate_logit, 2048, 256, num_warps=4)
        combine_reference[(8,)](parts, scores, routed, enable_fp_fusion=False)
        inject_reference[(32,)](residual, gate_logit, down, routed, injection, output_ref, round_output,
                               enable_fp_fusion=False)

    def hc(tile, warps, regs):
        return hc_fused[(2048 // tile,)](stream, up, mixed, hc_q8, tile, warps, num_warps=warps, maxnreg=regs)

    def norm(regs):
        return norm_kernel[(32,)](core, z, gamma, norm_q8, True, num_warps=1, maxnreg=regs)

    def gates():
        return router_four_rows_k256[(16,)](mixed, ba_weight, ba, 2048, num_warps=4)

    def inject(ctas, warps, round_output):
        chunk = 8192 // ctas
        return gated_residual_inject[(ctas,)](
            residual, mixed, weight, down, parts, injection, output,
            2048, 2048, 8192, chunk, warps, 2048, min(512, chunk), 0, False, 0.25, 2.0,
            True, True, round_output, route_scores=scores, ROUTES=8, num_warps=warps,
        )

    reference(False)
    qualifiers = []
    parity = {}

    def checked(name, options, launch, actual, expected, *, exact=False):
        check = compiler_checks(launch())
        if exact:
            error = 0 if torch.equal(actual, expected) else int((actual != expected).sum().item())
        else:
            error = (actual - expected).abs().max().item()
        parity[name] = max(parity.get(name, 0), error)
        qualifiers.append(({"kernel": name, **options, **check, "max_abs_diff": error}, launch))
        if (exact and error) or not exact and not error <= 1e-5:
            raise RuntimeError(f"{name} parity failed for {options}: {error}.")
        return check

    for tile, warps in ((128, 4), (256, 4), (256, 8), (512, 4), (512, 8)):
        for regs in (None, 32, 64):
            checked("collapse", {"tile": tile, "warps": warps, "maxnreg": regs},
                    partial(hc, tile, warps, regs), hc_q8, hc_q8_ref, exact=True)
            error = (mixed - mixed_ref).abs().max().item()
            parity["mixed"] = max(parity.get("mixed", 0), error)
            if not error <= 1e-5:
                raise RuntimeError(f"Collapse FP32 parity failed: {error}.")
    for regs in (None, 32, 64):
        checked("norm", {"warps": 1, "maxnreg": regs}, partial(norm, regs), norm_q8, norm_q8_ref, exact=True)
    checked("projection", {"warps": 4}, gates, ba, ba_ref)
    checked("gate_inject_fp32", {"ctas": 32, "warps": 16}, partial(inject, 32, 16, False), output, output_ref)
    reference(True)
    for ctas in (8, 16, 32):
        for warps in (4, 8, 16):
            checked("gate_inject", {"ctas": ctas, "warps": warps}, partial(inject, ctas, warps, True), output, output_ref)
    print(json.dumps({"parity": parity, "geometry": [report for report, _ in qualifiers]}), flush=True)

    sweep = []
    for report, launch in qualifiers:
        if report["spills"] == 0 and report["convert_layout"] == 0:
            report["runs_ms"] = captured_runs(launch, 2)
        sweep.append(report)
    args.runs_json.with_name("geometry.json").write_text(json.dumps(sweep, indent=2) + "\n")
    selected = [report for report in sweep if (
        report["kernel"] == "collapse" and (report["tile"], report["warps"], report["maxnreg"]) == (256, 4, None)
        or report["kernel"] == "norm" and report["maxnreg"] is None
        or report["kernel"] == "projection"
        or report["kernel"] == "gate_inject" and (report["ctas"], report["warps"]) == (32, 16)
    )]
    if any("runs_ms" not in report for report in selected):
        raise RuntimeError(f"A production geometry has spills or layout conversions: {selected}.")

    def fused():
        hc(256, 4, None)
        norm(None)
        gates()
        inject(32, 16, True)

    bin_path = Path(sys.executable)
    gpu_name, driver = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
        text=True,
    ).splitlines()[0].split(", ")
    tree = Path(triton.__file__).resolve().parents[2]
    report = {
        "command": shlex.join([str(bin_path), *sys.argv]),
        "runs": captured_runs(fused, args.runs),
        "baseline_runs": captured_runs(partial(reference, True), args.runs),
        "unit": "ms",
        "parity": parity,
        "environment": {
            "gpu": gpu_name, "driver": driver, "torch": torch.__version__,
            "flagtree": subprocess.check_output(["git", "-C", str(tree), "rev-parse", "HEAD"], text=True).strip(),
        },
    }
    args.runs_json.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
