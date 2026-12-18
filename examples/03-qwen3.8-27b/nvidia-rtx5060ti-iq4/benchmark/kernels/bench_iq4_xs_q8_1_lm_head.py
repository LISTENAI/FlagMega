# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Standalone SM120 LM-head gate and cold-DRAM CUDA graph benchmark."""
import argparse
from dataclasses import asdict, dataclass
from itertools import product
import json
import math
import os
from pathlib import Path
import shlex
from statistics import median
import subprocess
import sys

import torch
import triton
import triton.language as tl

from flagmega.runtime.backends.triton.kernels.nvidia.sm120.iq4_xs_q8_1.common import dp4a_m1, q8_prepare
from flagmega.runtime.backends.triton.kernels.nvidia.sm120.iq4_xs_q8_1.lm_head import iq4_q8_lm_head_warp_row
from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1 import lm_head as renderer
from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1.projection import implementation_parameters

N, K = 248320, 5120
FLUSH_BYTES = 64_000_000
PAYLOAD_BYTES = N * (K // 256) * 136 + N * 4 + K * 2
BOUNDARY = (
    "batch-1 vocab LM-head IQ4_XS GEMV GPU kernel time per decode step "
    "(1x [Q8_1 prepare K=5120 + IQ4_XS GEMV 248320x5120 -> fp32], "
    "cold-DRAM 675.4MB weight buffer, CUDA events)"
)
PTX_OPTIONS = "--minnctapersm=1"


@dataclass(frozen=True)
class Config:
    warps: int = 4
    rows: int = 1
    batch: int = 1
    grid: int = 0
    registers: int = 64
    cache: str = ""
    stream_store: int = 0
    loop_mode: int = 0
    min_ctas: int = 1

    def launch(self, q8, weight, output):
        ctas = self.grid or triton.cdiv(N, self.warps * self.rows)
        options = renderer.compile_options(self.warps, self.registers)
        options["ptx_options"] = f"--minnctapersm={self.min_ctas}"
        return iq4_q8_lm_head_warp_row[(ctas,)](
            q8, weight, weight, output, output, N, K, 0,
            NUM_WARPS=self.warps, ROWS_PER_WARP=self.rows,
            LOAD_BATCH=self.batch, GRID_CTAS=self.grid, CACHE_MOD=self.cache,
            STREAM_STORE=self.stream_store, LOOP_MODE=self.loop_mode, **options,
        )


def configured_single():
    return Config(
        *renderer.DEFAULT_CONFIG,
        stream_store=renderer.DEFAULT_STREAM_STORE,
        loop_mode=renderer.DEFAULT_LOOP_MODE,
        min_ctas=int(renderer.PTX_OPTIONS.removeprefix("--minnctapersm=")),
    )


@triton.jit
def _mix(x):
    x = (x ^ (x >> 16)) * 0x7feb352d
    x = (x ^ (x >> 15)) * 0x846ca68b
    return x ^ (x >> 16)


@triton.jit
def _noise(bits):
    return (bits >> 8).to(tl.float32) * (2.0 / 16777216.0) - 1.0


@triton.jit
def _fill_input(X, K: tl.constexpr, WIDTH: tl.constexpr, SEED: tl.constexpr):
    i = tl.arange(0, WIDTH)
    tl.store(X + i, _noise(_mix(i.to(tl.uint32) ^ SEED)) * 0.5, i < K)


@triton.jit
def _fill_weights(W, BLOCKS: tl.constexpr, SEED: tl.constexpr, B: tl.constexpr):
    block = tl.program_id(0) * B + tl.arange(0, B)
    bits = _mix(block.to(tl.uint32) ^ SEED)
    scale = ((1.5 + 0.5 * _noise(bits)) * 1.0e-5).to(tl.float16)
    header = scale.to(tl.uint16, bitcast=True).to(tl.uint32) | (bits & 0xffff0000)
    words = W.to(tl.pointer_type(tl.uint32)) + block * 34
    tl.store(words, header, block < BLOCKS)
    tl.store(words + 1, bits, block < BLOCKS)
    j = tl.arange(0, 32).to(tl.uint32)
    codes = _mix(bits[:, None] + j[None, :] * 0x9e3779b9)
    tl.store(words[:, None] + 2 + j[None, :], codes, block[:, None] < BLOCKS)


@triton.jit
def _flush_l2(Buffer, SIZE: tl.constexpr, B: tl.constexpr):
    i = 4 * (tl.program_id(0) * B + tl.arange(0, B))
    a = tl.load(Buffer + i, i < SIZE, 0)
    b = tl.load(Buffer + i + 1, i < SIZE, 0)
    c = tl.load(Buffer + i + 2, i < SIZE, 0)
    d = tl.load(Buffer + i + 3, i < SIZE, 0)
    tl.store(Buffer + i, a + 1, i < SIZE)
    tl.store(Buffer + i + 1, b + a, i < SIZE)
    tl.store(Buffer + i + 2, c + b, i < SIZE)
    tl.store(Buffer + i + 3, d + c, i < SIZE)


def _inputs():
    x = torch.empty((1, K), dtype=torch.bfloat16, device="cuda")
    weight = torch.empty((N, (K // 256) * 136), dtype=torch.uint8, device="cuda")
    q8 = torch.empty((1, K // 32, 36), dtype=torch.uint8, device="cuda")
    output = torch.empty((1, N), dtype=torch.float32, device="cuda")
    blocks = N * (K // 256)
    # sota_per_op_bench allocates the LM-head weight first and the input second.
    seed = 0xa36758d7
    step = 0x9e3779b9
    _fill_weights[(triton.cdiv(blocks, 32),)](
        weight, blocks, (seed + step) & 0xffffffff, 32, enable_fp_fusion=False,
    )
    _fill_input[(1,)](x, K, triton.next_power_of_2(K), (seed + 2 * step) & 0xffffffff)
    return x, weight, q8, output


def _independent_reference(x, weight, q8):
    selected = torch.cat((weight[:2048], weight[-2048:])).view(-1, K // 256, 136)
    dw = selected[..., :2].contiguous().view(torch.float16).float()
    hi = selected[..., 2:4].to(torch.int32)
    hi = hi[..., 0] | (hi[..., 1] << 8)
    group = torch.arange(8, device=weight.device)
    lo = selected[..., 4:8].to(torch.int32)[..., group // 2]
    scale = ((lo >> (4 * (group % 2))) & 15) | (((hi[..., None] >> (2 * group)) & 3) << 4)
    codes = selected[..., 8:].reshape(-1, K // 256, 8, 16)
    indices = torch.cat((codes & 15, codes >> 4), dim=-1).long()
    lut = torch.tensor(
        [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
        dtype=torch.float32, device=weight.device,
    )
    dense = (lut[indices] * ((scale - 32) * dw)[..., None]).reshape(-1, K)
    dx = q8[..., :2].contiguous().view(torch.float16).float()
    dequant_x = (q8[..., 4:].view(torch.int8).float() * dx).flatten()
    # Elementwise FP32 products and sums avoid TF32 and use a distinct reduction.
    return (dense * dequant_x).sum(1), (dense * x.float()).sum(1)


def _parity(actual, reference, cosine_min, relative_max, label):
    a = actual.flatten().double()
    b = reference.flatten().double()
    cosine = (torch.dot(a, b) / (a.norm() * b.norm())).item()
    relative = ((a - b).abs().max() / b.abs().max()).item()
    print(json.dumps(dict(gate=label, cosine=cosine, max_rel_err=relative)), flush=True)
    if not (cosine > cosine_min and relative <= relative_max):
        raise ValueError(f"{label} numerical gate failed")


def _validate_output(output, baseline, references):
    if not (torch.isfinite(output).all().item() and output.norm().item() > 0):
        raise ValueError("Expected finite logits with positive norm")
    _parity(output, baseline, 0.999999, 1e-5, "dp4a_m1")
    top1 = output.argmax().item()
    if top1 != baseline.argmax().item():
        raise ValueError("Top-1 differs from dp4a_m1")
    print(json.dumps(dict(gate="top1", argmax=top1)), flush=True)
    sample = torch.cat((output[0, :2048], output[0, -2048:]))
    _parity(sample, references[0], 0.999999, 1e-5, "independent_q8")
    _parity(sample, references[1], 0.999, 0.01, "independent_bf16")


def _resources(compiled):
    return dict(
        n_regs=compiled.n_regs, n_spills=compiled.n_spills, shared=compiled.metadata.shared,
        ptxas_spill_store_bytes=compiled.metadata.ptxas_spill_store_bytes,
        ptxas_spill_load_bytes=compiled.metadata.ptxas_spill_load_bytes,
        convert_layout=compiled.asm["ttgir"].count("ttg.convert_layout"),
    )


def _capture(fn):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        fn()
    return graph


def _times(graph, eviction, count):
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    runs = []
    for _ in range(count):
        for _ in range(3):
            graph.replay()
        _flush_l2[(triton.cdiv(eviction.numel(), 4 * 256),)](eviction, eviction.numel(), 256)
        start.record()
        graph.replay()
        stop.record()
        stop.synchronize()
        ms = start.elapsed_time(stop)
        if not math.isfinite(ms) or ms <= 0:
            raise ValueError(f"Invalid CUDA-event sample: {ms}")
        runs.append(ms)
        print(json.dumps(dict(sample_ms=ms)), flush=True)
    return runs


def _sweep_configs():
    for warps, rows, batch, registers, grid, cache in product(
        (4, 8), (1, 2, 4, 8), (1, 2), (40, 48, 56, 64), (0, 432, 864, 1728, 3880), ("", ".cg"),
    ):
        if rows % batch == 0:
            yield Config(warps, rows, batch, grid, registers, cache)


def _check_and_time(config, launch, output, baseline, references, eviction, count):
    print(json.dumps(dict(config=asdict(config))), flush=True)
    compiled = launch()
    resources = _resources(compiled)
    print(json.dumps(dict(resources=resources)), flush=True)
    if any(value for key, value in resources.items() if key != "n_regs"):
        raise ValueError(f"Kernel resources failed the gate: {resources}")
    _validate_output(output, baseline, references)
    runs = _times(_capture(launch), eviction, count)
    return dict(config=asdict(config), resources=resources, runs=runs, median_ms=median(runs),
                effective_GB_s=PAYLOAD_BYTES / (median(runs) * 1e6))


def _environment():
    gpu_id = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    device = subprocess.check_output(
        ["nvidia-smi", f"--id={gpu_id}", "--query-gpu=name,driver_version",
         "--format=csv,noheader"], text=True,
    )
    gpu, driver = (part.strip() for part in device.strip().split(","))
    flagtree = subprocess.check_output(
        ["git", "-C", str(Path(triton.__file__).resolve().parent),
         "rev-parse", "HEAD"], text=True,
    ).strip()
    return dict(gpu=gpu, driver=driver, torch=torch.__version__, flagtree=flagtree,
                cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"))


def _write(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--job-dir", type=Path, required=True)
    parser.add_argument("--sweep", action="store_true")
    args = parser.parse_args()
    if args.runs < 2:
        parser.error("--runs must be at least 2")
    if torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError("This benchmark requires SM120")
    command = shlex.join([sys.executable, *sys.argv])
    env = _environment()
    print(json.dumps(dict(command=command, environment=env)), flush=True)

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        x, weight, q8, output = _inputs()
        baseline = torch.empty_like(output)
        eviction = torch.zeros(FLUSH_BYTES // 4, dtype=torch.uint32, device="cuda")

        def prepare():
            q8_prepare[(K // 128,)](
                x, q8, K, ROWS=1, num_warps=4, num_stages=3, maxnreg=80,
                enable_fp_fusion=False, enable_static_shared=False, ptx_options=PTX_OPTIONS,
            )

        def baseline_launch():
            prepare()
            dp4a_m1[(N,)](
                q8, weight, weight, baseline, baseline, N, K, 0,
                **{key: baseline_params[key] for key in (
                    "num_warps", "num_ctas", "num_stages", "maxnreg", "enable_fp_fusion",
                    "enable_static_shared", "ptx_options",
                )},
            )

        def candidate(config):
            prepare()
            return config.launch(q8, weight, output)

        baseline_params = implementation_parameters("iq4_q8_projection")
        baseline_launch()
        references = _independent_reference(x, weight, q8)
        if args.sweep:
            from triton.compiler.errors import CompilationError
            from triton.runtime.errors import PTXASError

            best = None
            for config in _sweep_configs():
                try:
                    record = _check_and_time(
                        config, lambda: candidate(config), output, baseline, references,
                        eviction, args.runs,
                    )
                except (CompilationError, PTXASError, ValueError) as error:
                    print(json.dumps(dict(rejected=asdict(config), error=str(error))), flush=True)
                    continue
                print(json.dumps(record), flush=True)
                if best is None or record["median_ms"] < best["median_ms"]:
                    best = record
            if best is None:
                raise RuntimeError("No sweep configuration passed the gates")
            print(json.dumps(dict(baseline_ms=_times(_capture(baseline_launch), eviction, 1),
                                  prepare_ms=_times(_capture(prepare), eviction, 1),
                                  winner=best)), flush=True)
        else:
            config = configured_single()
            record = _check_and_time(
                config, lambda: candidate(config),
                output, baseline, references, eviction, args.runs,
            )
            print(json.dumps(record), flush=True)
            _write(args.job_dir / "runs.json", dict(
                command=command, runs=record["runs"], unit="ms", metric="latency_ms",
                direction="lower", boundary=BOUNDARY, environment=env,
            ))


if __name__ == "__main__":
    main()
