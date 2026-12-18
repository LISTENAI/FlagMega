# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Gate and time batched SM120 vocabulary projection with a cold weight buffer."""
import argparse
from dataclasses import asdict, replace
from itertools import product
import json
from pathlib import Path
import shlex
from statistics import median
import sys
import traceback

import torch
import triton
from triton.compiler.errors import CompilationError
from triton.runtime.errors import PTXASError

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from bench_iq4_xs_q8_1_lm_head import (
    FLUSH_BYTES, K, N, _capture, _environment, _fill_input, _fill_weights,
    _independent_reference, _resources, _times, _write,
)
from flagmega.runtime.backends.triton.kernels.nvidia.sm120.iq4_xs_q8_1 import lm_head as kernels
from flagmega.runtime.backends.triton.kernels.nvidia.sm120.iq4_xs_q8_1.glu_wpr import q8_prepare_w8
from flagmega.runtime.backends.triton.kernels.nvidia.sm120.iq4_xs_q8_1.common import dp4a_single_row, q8_prepare
from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1.lm_head import MULTIROW_CONFIG, MultirowConfig

BOUNDARY = (
    "multi-row T=6 vocab LM-head IQ4_XS projection GPU kernel time per verify step "
    "(1x [Q8_1 prepare K=5120, M=6 + IQ4_XS 248320x5120, M=6 -> fp32], "
    "cold-DRAM 675.4MB weight buffer + 64 MB L2 flush outside the timed window, CUDA events)"
)
PREPARE_OPTIONS = dict(num_warps=8, num_stages=1, maxnreg=80, enable_fp_fusion=False,
                       enable_static_shared=False, ptx_options="--minnctapersm=1")


def emit(**fields):
    print(json.dumps(fields, allow_nan=False), flush=True)


def resource_gate(kernel, config=None):
    resources = _resources(kernel)
    resources["dynamic_shared"] = resources["shared"]
    resources["static_shared"] = kernel.metadata.static_shared
    resources["shared"] += resources["static_shared"]
    resources["ttgir_convert_layout_count"] = resources.pop("convert_layout")
    resources["ptx_bar_sync_count"] = kernel.asm["ptx"].count("bar.sync")
    limit = config.shared_bytes if config is not None else 0
    if (resources["shared"] != limit or resources["ptx_bar_sync_count"] > (2 if limit else 0)
            or any(resources[key] for key in (
                "n_spills", "ptxas_spill_store_bytes", "ptxas_spill_load_bytes",
                "ttgir_convert_layout_count",
            ))):
        raise ValueError(f"Kernel resource gate failed: {resources}")
    return resources


def buffers(rows):
    x = torch.empty((rows, K), dtype=torch.float32, device="cuda")
    weight = torch.empty((N, K // 256 * 136), dtype=torch.uint8, device="cuda")
    output = torch.empty((rows, N), dtype=torch.float32, device="cuda")
    blocks = N * (K // 256)
    seed, step = 0xa36758d7, 0x9e3779b9
    _fill_weights[(triton.cdiv(blocks, 32),)](
        weight, blocks, (seed + step) & 0xffffffff, 32, enable_fp_fusion=False,
    )
    _fill_input[(1,)](x, rows * K, triton.next_power_of_2(rows * K), (seed + 2 * step) & 0xffffffff)
    return x, weight, output


def prepare(x, q):
    rows = x.shape[0]
    return q8_prepare_w8[(triton.cdiv(rows * (K // 32), 8),)](
        x, q, K, ROWS=rows, **PREPARE_OPTIONS,
    )


def project(config, q, weight, output):
    entry = getattr(kernels, config.jit_entry)
    return entry[(config.grid or triton.cdiv(N, config.tile),)](
        q, weight, weight, output, output, N, K, 0, ROWS=q.shape[0],
        **config.constexprs(), **config.options(),
    )


def references(x, weight, row_counts):
    result = {}
    for rows, dtype in product(row_counts, (torch.float32, torch.bfloat16)):
        values = x[:rows].to(dtype)
        q = torch.empty((rows, K // 32, 36), dtype=torch.uint8, device="cuda")
        expected_q = torch.empty_like(q)
        stats = resource_gate(prepare(values, q))
        q8_prepare[(K // 128,)](
            values, expected_q, K, ROWS=rows, num_warps=4, enable_fp_fusion=False,
            enable_static_shared=False,
        )
        if not torch.equal(q, expected_q):
            raise ValueError(f"Q8 prepare differs for {rows=} and {dtype=}")
        emit(gate="q8_bytes", rows=rows, dtype=str(dtype), resources=stats)
        baseline = torch.empty((rows, N), dtype=torch.float32, device="cuda")
        # One frozen single-token launch per row keeps the reference identical
        # across token buckets and independent of the candidate's weight reuse.
        for i in range(rows):
            dp4a_single_row[(N,)](
                expected_q[i], weight, weight, baseline[i], baseline[i], N, K, 0,
                num_warps=4, num_stages=1, enable_fp_fusion=False, enable_static_shared=True,
            )
        q8_ref, sota_ref = zip(*(
            _independent_reference(values[i], weight, expected_q[i]) for i in range(rows)
        ), strict=True)
        result[rows, dtype] = (q, baseline, torch.stack(q8_ref), torch.stack(sota_ref))
    return result


def parity(actual, reference, cosine_min, relative_max, label):
    a, b = actual.double(), reference.double()
    cosine = torch.nn.functional.cosine_similarity(a, b, dim=1).tolist()
    relative = ((a - b).abs().amax(dim=1) / b.abs().amax(dim=1)).tolist()
    if not all(c > cosine_min and e <= relative_max for c, e in zip(cosine, relative, strict=True)):
        raise ValueError(f"{label} numerical gate failed: {cosine=}, {relative=}")
    return dict(cosine=cosine, max_rel_err=relative)


def projection_gate(config, weight, output, refs, rows):
    for dtype in (torch.float32, torch.bfloat16):
        q, baseline, q8_ref, sota_ref = refs[rows, dtype]
        stats = resource_gate(project(config, q, weight, output), config)
        if not torch.isfinite(output).all().item() or not (output.norm(dim=1) > 0).all().item():
            raise ValueError("Expected finite logits with positive norm for every row")
        top1 = output.argmax(dim=1)
        if not torch.equal(top1, baseline.argmax(dim=1)):
            raise ValueError(f"Top-1 differs from dp4a_single_row: {top1.tolist()}")
        subset = torch.cat((output[:, :2048], output[:, -2048:]), dim=1)
        limit = 1e-4 if config.factor_dw else 1e-5
        emit(gate="projection", rows=rows, dtype=str(dtype), resources=stats, top1=top1.tolist(),
             dp4a=parity(output, baseline, 0.999999, limit, "dp4a_single_row"),
             dequant_q8=parity(subset, q8_ref, 0.999999, limit, "dequantized Q8"),
             dequant_sota=parity(subset, sota_ref, 0.999, 0.01, "SOTA"))
    return stats


def geometry():
    for warps, rpw, cache in product((4, 8), (1, 2, 4), range(4)):
        yield MultirowConfig(warps=warps, rows_per_warp=rpw, cache_mode=cache)
    for warps, split, load, cache, factor in product((4, 8), (1, 2), (0, 1), range(4), (False, True)):
        yield MultirowConfig(family="mma", warps=warps, k_split=split, load_mode=load,
                             cache_mode=cache, factor_dw=factor)


def tune(seed):
    for grid, stream in product((0, 864, 1728), (False, True)):
        yield replace(seed, grid=grid, stream_store=stream)
    for registers in (40, 48, 56, 64, 80, 96, 128, None) if seed.family == "dp4a" else (40, 48, 56, 64, 80, None):
        yield replace(seed, registers=registers)
    for min_ctas in (1, 2, 3, 4, 6):
        yield replace(seed, min_ctas=min_ctas)


def sweep(measure):
    records = []
    seen = set()

    def run(config):
        if config in seen:
            return
        seen.add(config)
        try:
            records.append((median(measure(config)), config))
        except (CompilationError, PTXASError, ValueError) as error:
            emit(rejected=asdict(config), error="".join(traceback.format_exception(error)))

    def best(family):
        return min((record for record in records if record[1].family == family),
                   default=None, key=lambda record: record[0])

    for config in geometry():
        run(config)
    for family in ("dp4a", "mma"):
        winner = best(family)
        if winner is None:
            emit(family=family, error="No qualifying geometry")
            continue
        for config in tune(winner[1]):
            run(config)
        ms, config = best(family)
        emit(family=family, winner=asdict(config), median_ms=ms)
    if not records:
        raise RuntimeError("No sweep configuration passed both gates")
    ms, config = min(records, key=lambda record: record[0])
    emit(overall_winner=asdict(config), median_ms=ms)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, choices=range(1, 7), default=6)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--runs-json", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--sweep", action="store_true")
    mode.add_argument("--gate-only", action="store_true")
    args = parser.parse_args()
    if args.runs < 2:
        parser.error("--runs must be at least 2")
    if args.rows != 6 and not args.gate_only:
        parser.error("The timing boundary is defined for --rows 6")
    if args.runs_json and (args.sweep or args.gate_only):
        parser.error("--runs-json is for official timings")
    command = shlex.join([sys.executable, *sys.argv])
    env = _environment()
    if env["gpu"] != "NVIDIA GeForce RTX 5060 Ti" or torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError("This benchmark requires a GeForce RTX 5060 Ti (SM120)")
    emit(command=command, environment=env, boundary=BOUNDARY)
    rows = args.rows
    with torch.cuda.stream(torch.cuda.Stream()):
        x, weight, output = buffers(rows)
        # M=6 qualifies prepare on every supported bucket before any event timing.
        refs = references(x, weight, range(1, 7) if rows == 6 else (rows,))
        if args.gate_only:
            projection_gate(MULTIROW_CONFIG, weight, output, refs, rows)
            return

        q = refs[rows, torch.float32][0]
        eviction = torch.zeros(FLUSH_BYTES // 4, dtype=torch.uint32, device="cuda")

        def measure(config):
            emit(config=asdict(config))
            resources = projection_gate(config, weight, output, refs, rows)

            def launch():
                prepare(x, q)
                project(config, q, weight, output)

            runs = _times(_capture(launch), eviction, args.runs)
            emit(config=asdict(config), resources=resources, runs=runs, median_ms=median(runs))
            return runs

        if args.sweep:
            sweep(measure)
            emit(prepare_ms=_times(_capture(lambda: prepare(x, q)), eviction, args.runs))
        else:
            runs = measure(MULTIROW_CONFIG)
            if args.runs_json:
                _write(args.runs_json, dict(command=command, runs=runs, unit="ms",
                                            metric="latency_ms", direction="lower",
                                            boundary=BOUNDARY, environment=env))


if __name__ == "__main__":
    main()
