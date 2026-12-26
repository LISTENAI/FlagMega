#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Replay real-shape SM120 verify projections and head screening in CUDA Graphs."""

import argparse
import json
import os
from itertools import product
from pathlib import Path
from statistics import median

import torch
import triton
import triton.language as tl

from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120 import verify_dense_m8 as m8


class Weights:
    def __init__(self, artifact):
        assets = artifact / "assets"
        entries = json.loads((assets / "rdata.index.json").read_text())["entries"]
        self.entries = {item["key"]: item for item in entries}
        image = assets / "rdata.bin"
        self.storage = torch.from_file(str(image), size=image.stat().st_size, dtype=torch.uint8)

    def load(self, key, rows=None):
        item = self.entries[key]
        offset = item["offset"]
        value = self.storage[offset:offset + item["nbytes"]].view(getattr(torch, item["dtype"]))
        return value.reshape(item["shape"])[:rows].cuda()


def layer_weights(weights, key, layers=None, rows=None):
    keys = [name for name in weights.entries if name.endswith(key)]
    if layers is not None:
        keys = keys[:layers]
    return [weights.load(name, rows) for name in keys]


def time_replay(launch, count=24):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        launch()
    for _ in range(4):
        graph.replay()
    runs = []
    for _ in range(3):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(count):
            graph.replay()
        end.record()
        end.synchronize()
        runs.append(start.elapsed_time(end) / count)
    return runs


def sweep(configs, baseline, bind, outputs):
    reference = bind(baseline)
    reference()
    expected = [tensor.view(torch.uint8).clone() for tensor in outputs]
    for config in configs:
        launch = bind(config)
        try:
            kernels = launch()
            spills = max(kernel.n_spills for kernel in kernels)
            exact = all(torch.equal(tensor.view(torch.uint8), target)
                        for tensor, target in zip(outputs, expected, strict=True))
            row = dict(config=config, spills=spills, exact=exact)
            if not spills and exact:
                samples = time_replay(launch)
                row.update(runs_ms=samples, median_ms=median(samples))
        except (triton.CompilationError, triton.OutOfResources) as error:
            row = dict(config=config, error=str(error))
        print(json.dumps(row), flush=True)
        yield row


def q6(weights, width, shortlist=None, key=".linear_attn.in_proj_qkvz.weight.q6_k", layers=28,
       split=False, vector=False):
    matrix = layer_weights(weights, key, layers, width)
    assert len(matrix) == layers
    k = matrix[0].shape[1] * 256 // 210
    operands = []
    for weight in matrix:
        x = torch.randn((8, k), device="cuda")
        codes = torch.empty((2, 8, k // 4), device="cuda", dtype=torch.int32)
        scales = torch.empty((2, 8, k // 32), device="cuda", dtype=torch.float16)
        result = torch.empty((8, width), device="cuda")
        m8.q6_k_q8_1_prepare_m8[(k // 128, 1)](x, codes, scales, k, tokens=8, GROUPS=2)
        operands.append((codes, scales, weight, result))

    outputs = [op[-1] for op in operands]
    if split:
        limits = (0, width * 2 // 3, width)
        ranges = tuple(zip(limits[:-1], limits[1:], strict=True))
        outputs = [tuple(torch.empty((8, end - start), device="cuda") for start, end in ranges)
                   for _ in operands]

    def bind(config):
        tile, warps, unroll, eviction, cache, maxnreg, preload = config[:7]
        vector_loads = len(config) == 8 and config[7]

        def launch():
            return [m8.q6_k_dp4a_m8[(triton.cdiv(width, tile),)](
                codes, scales, weight, None if split else out, k, width, False, tile,
                out if split else (), ranges if split else (), WARPS=warps, tokens=8, GROUPS=2,
                UNROLL=unroll, EVICTION=eviction, CACHE=cache, PRELOAD=preload, VECTOR=vector_loads,
                num_warps=warps, maxnreg=maxnreg,
            ) for (codes, scales, weight, _), out in zip(operands, outputs, strict=True)]

        return launch

    baseline = (8, 4, 2, "evict_first", "", None, False)
    if shortlist is None:
        configurations = [
            (tile, warps, unroll, eviction, cache, maximum, False)
            for (tile, warps, unroll, (eviction, cache), maximum) in product(
                (4, 8), (2, 4, 8), (1, 2, 4),
                (("evict_first", ""), ("", ""), ("", ".cs"), ("", ".cg")),
                (None, 64, 80, 96, 128),
            ) if warps <= tile
        ]
    else:
        configurations = [(*config, True) for config in shortlist] if vector else shortlist
    flat_outputs = [item for group in outputs for item in group] if split else outputs
    rows = list(sweep(dict.fromkeys([baseline, *configurations]), baseline, bind, flat_outputs))
    if shortlist is None:
        ranked = sorted((row for row in rows if "median_ms" in row), key=lambda row: row["median_ms"])
        preload_configs = [(*row["config"][:-1], True) for row in ranked[:15]]
        rows.extend(sweep(preload_configs, baseline, bind, flat_outputs))
    return rows


def head(weights):
    n, k = 248320, 2048
    packed = weights.load("lm_head.weight.codes")
    scales = weights.load("lm_head.weight.scales")
    planes = m8.head_plane_views(packed)
    activation = Path(os.environ["TMPDIR"]) / "real_conv_head_input.pt"
    data = torch.load(activation, map_location="cuda", weights_only=True)
    x = data["head_input"].contiguous()
    scratch = m8.head_m8_workspace(x, n)
    m8.prep_x_q8_m8[(k // 128,)](
        x, scratch.codes, scratch.stats, scratch.screened_count, k, 8, num_warps=8, enable_fp_fusion=False,
    )
    best = torch.empty((8, 576), device="cuda", dtype=torch.int32)

    def bind(config):
        ctas, tile, prefetch, warps = config

        def launch():
            return [m8.screen4_dp4a_m8[(ctas,)](
                scratch.codes, scratch.stats, *planes[:3], scales, scratch.screened_upper, best,
                n, k, ctas, tile, prefetch, WARPS=warps, num_warps=warps,
            )]

        return launch

    baseline = (288, 8, True, 8)
    configs = product((144, 216, 288, 360, 432, 576), (4, 8, 16), (True, False), (4, 8))
    return list(sweep(dict.fromkeys([baseline, *configs]), baseline, bind, [scratch.screened_upper]))


@triton.jit
def router(x, w, y, N: tl.constexpr, BN: tl.constexpr, BM: tl.constexpr, STAGES: tl.constexpr,
           UNROLL: tl.constexpr):
    tile_m = tl.program_id(0) // tl.cdiv(N, BN)
    tile_n = tl.program_id(0) % tl.cdiv(N, BN)
    row = tl.arange(0, 16)
    m = tile_m * BM + row
    col = tl.arange(0, max(16, BN))
    n = tile_n * BN + col
    lk = tl.arange(0, 64)
    acc = tl.zeros((16, max(16, BN)), tl.float32)
    for block in tl.range(32, num_stages=STAGES, loop_unroll_factor=UNROLL):
        k = block * 64 + lk
        a = tl.load(x + m[:, None] * 2048 + k[None, :], (m[:, None] < 8) & (row[:, None] < BM), 0.)
        hi = a.to(tl.bfloat16)
        weight = tl.load(w + n[None, :] * 2048 + k[:, None], col[None, :] < BN, 0.)
        acc = tl.dot(hi, weight, acc, out_dtype=tl.float32)
        lo = (a - hi.to(tl.float32)).to(tl.bfloat16)
        acc = tl.dot(lo, weight, acc, out_dtype=tl.float32)
    tl.store(y + m[:, None] * N + n[None, :], acc,
             (m[:, None] < 8) & (row[:, None] < BM) & (col[None, :] < BN))


def projection(weights, n, *, extra=False):
    if n == 256:
        matrix = [weights.load(f"w_model_language_model_layers_{layer}_mlp_gate_weight") for layer in range(40)]
    else:
        matrix = layer_weights(weights, ".linear_attn.in_proj_ba.weight", 28)
    assert len(matrix) == (40 if n == 256 else 28) and all(w.shape == (n, 2048) for w in matrix)
    operands = [(torch.randn((8, 2048), device="cuda"), w, torch.empty((8, n), device="cuda")) for w in matrix]

    def bind(config):
        tile_n, tile_m, warps, stages, unroll = config
        grid = triton.cdiv(n, tile_n) * triton.cdiv(8, tile_m)
        return lambda: [router[(grid,)](*args, n, tile_n, tile_m, stages, unroll,
                                       num_warps=warps) for args in operands]

    baseline = (32, 16, 4, 3, 2)
    configs = (
        product((4, 8, 16, 32), (8, 16), (1,), (2, 3, 4, 5), (2, 4, 8))
        if extra else product((4, 8, 16, 32), (8, 16), (2, 4), (1, 3), (1, 2, 4))
    )
    return list(sweep(dict.fromkeys([baseline, *configs]), baseline, bind, [op[-1] for op in operands]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--part", choices=("head", "q6", "router", "confirm", "all"), default="all")
    args = parser.parse_args()
    torch.manual_seed(5060)
    weights = Weights(args.artifact)
    report = {"device": torch.cuda.get_device_name(), "torch": torch.__version__, "triton": triton.__version__,
              "boundary": "CUDA events around repeated replay of kernel-only CUDA Graph, 8 active tokens"}
    if args.part == "confirm":
        from bench_verify_dense_head_m8 import _full_head_argmax

        n = 248320
        k = 2048
        planes = m8.head_plane_views(weights.load("lm_head.weight.codes"))
        scales = weights.load("lm_head.weight.scales")
        data = torch.load(Path(os.environ["TMPDIR"]) / "real_conv_head_input.pt",
                          map_location="cuda", weights_only=True)
        x, seeds = data["head_input"].contiguous(), data["seeds"].contiguous()
        expected = _full_head_argmax(x, planes, scales)
        report["full_head"] = []
        configs = ((288, 8, True, 8), (216, 8, False, 4), (432, 8, False, 4),
                   (288, 8, False, 4), (288, 8, True, 8))
        for ctas, tile, prefetch, warps in configs:
            m8._HEAD_SCREEN_CTAS = ctas
            m8._HEAD_SCREEN_TILE_N = tile
            m8._HEAD_SCREEN_PREFETCH = prefetch
            m8._HEAD_SCREEN_WARPS = warps
            scratch = m8.head_m8_workspace(x, n)
            assert x.shape[1] == k

            def launch(scratch=scratch):
                return m8.launch_screened_head_m8(x, planes, scales, seeds, scratch)

            result = m8.launch_screened_head_m8(x, planes, scales, seeds, scratch, check_spills=True)
            assert torch.equal(result.long(), expected.long())
            runs = time_replay(launch, count=60)
            report["full_head"].append(dict(
                config=(ctas, tile, prefetch, warps), runs_ms=runs, median_ms=median(runs), exact=True, spills=0,
            ))
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        prior = json.loads(args.output.with_name("microbench.json").read_text())
        candidates = sorted((row for row in prior["q6_6144"] if "median_ms" in row),
                            key=lambda row: row["median_ms"])
        finalists = [tuple(row["config"]) for row in candidates[:8]]
        print("Vectorized QKVZ 6144", flush=True)
        report["vector_q6_6144"] = q6(weights, 6144, finalists, vector=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        for name, n, key, layers, split in (
            ("q6_qkvz", 12288, ".linear_attn.in_proj_qkvz.weight.q6_k", 28, True),
            ("q6_qsa_qkv", 9216, ".self_attn.qkv_proj.weight.q6_k", 10, True),
            ("q6_gdn_out", 2048, ".linear_attn.out_proj.weight.q6_k", 28, False),
            ("q6_qsa_out", 2048, ".self_attn.o_proj.weight.q6_k", 10, False),
        ):
            print(f"confirm {name}", flush=True)
            report[name] = q6(weights, n, finalists, key, layers, split)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
        for n in (256, 64):
            print(f"single-warp projection {n}", flush=True)
            report[f"projection_{n}"] = projection(weights, n, extra=True)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
    if args.part in ("head", "all"):
        report["head"] = head(weights)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    if args.part in ("router", "all"):
        for n in (256, 64):
            print(f"projection {n}", flush=True)
            report[f"projection_{n}"] = projection(weights, n)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
    if args.part in ("q6", "all"):
        print("QKVZ 6144", flush=True)
        rows = report["q6_6144"] = q6(weights, 6144)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        best = sorted((row for row in rows if "median_ms" in row), key=lambda row: row["median_ms"])
        finalists = [tuple(row["config"]) for row in best[:12]]
        for name, n, key, layers, split in (
            ("q6_qkvz", 12288, ".linear_attn.in_proj_qkvz.weight.q6_k", 28, True),
            ("q6_gdn_out", 2048, ".linear_attn.out_proj.weight.q6_k", 28, False),
            ("q6_qsa_out", 2048, ".self_attn.o_proj.weight.q6_k", 10, False),
        ):
            print(name, flush=True)
            report[name] = q6(weights, n, finalists, key, layers, split)
            args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
