#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Check and time one SM120 pair of K32 hc8 projections."""

import argparse
import importlib.util
import json
from pathlib import Path
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory

import torch
from triton.testing import do_bench_cudagraph

from flagmega.ir.ops.nn.quantized.pack_int8_weight import quantize_int8_blocks


TEMPLATE = (Path(__file__).resolve().parents[5] / "src/flagmega/codegen/triton/kernels/quantized/block_fp8"
            / "simt.py.jinja")
SHAPES = ((260, 8192), (8192, 256))
DEFAULT_CONFIGS = ((4, 4, 80, 2), (16, 2, None, 1))
WRAPPER = """
@triton.jit
def hc8(source, codes, scales, result, N: tl.constexpr, K: tl.constexpr, TILE: tl.constexpr,
        WARPS: tl.constexpr, UNROLL: tl.constexpr):
    rows = tl.program_id(0) * TILE + tl.arange(0, TILE)
    dots = _flagmega_weight_only_int8_dot(
        source, codes, scales, rows * K, rows * (K // 32), rows < N, K, TILE, 32, 128,
        1, 1, 1, WARPS, True, True, True, True, True, K_UNROLL=UNROLL,
    )
    tl.store(result + rows, dots, rows < N)
"""


def load_kernel(directory):
    template = TEMPLATE.read_text()
    start = "@triton.jit\ndef _flagmega_weight_only_int8_dot("
    helper = start + template.split(start, 1)[1].split("{% endif %}", 1)[0]
    path = Path(directory) / "hc8_projection.py"
    path.write_text("import triton\nimport triton.language as tl\nimport triton.experimental.tle as tle\n"
                    + helper + WRAPPER)
    spec = importlib.util.spec_from_file_location("hc8_projection", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.hc8


def operands(n, k, generator):
    source = torch.randn(k, generator=generator, device="cuda")
    weights = (torch.randn((n, k), generator=generator, device="cuda") / k**0.5).to(torch.bfloat16)
    codes, scales = quantize_int8_blocks(weights.float().reshape(n, k // 32, 32), torch.float16, "hc8")
    scales = scales.squeeze(-1)
    expected = ((codes.float() * scales.float()[:, :, None]).reshape(n, k) * source).sum(dim=1)
    return source, codes.reshape(n, k), scales, torch.empty_like(expected), expected


def launch(kernel, data, config):
    source, codes, scales, result, _ = data
    n, k = codes.shape
    tile, warps, cap, unroll = config
    options = {} if cap is None else {"maxnreg": cap}
    return kernel[(-(-n // tile),)](source, codes, scales, result, n, k, tile, warps, unroll,
                                    num_warps=warps, enable_fp_fusion=False, **options)


def check(kernel, data, config):
    compiled = launch(kernel, data, config)
    error = (data[-2] - data[-1]).abs().max().item()
    conversions = compiled.asm["ttgir"].count("ttg.convert_layout")
    print(json.dumps({"shape": list(data[1].shape), "tile": config[0], "warps": config[1],
                      "maxnreg": config[2], "unroll": config[3], "max_abs_diff": error,
                      "registers": compiled.n_regs, "spills": compiled.n_spills,
                      "convert_layout_count": conversions}), flush=True)
    return error <= 1e-5 and compiled.n_spills == 0 and conversions == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=6)
    parser.add_argument("--runs-json", type=Path)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--sweep", action="store_true", help="Check additional launch geometries without timing.")
    args = parser.parse_args()
    if torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError("The hc8 benchmark requires SM120.")
    generator = torch.Generator(device="cuda").manual_seed(42)
    matrices = [operands(n, k, generator) for n, k in SHAPES]
    with TemporaryDirectory(prefix="hc8-benchmark-") as directory:
        kernel = load_kernel(directory)
        if args.sweep:
            for data, configs in zip(matrices, (
                ((1, 4, None, 1), (2, 1, None, 1), (4, 4, 64, 1), (4, 4, 72, 2), (4, 8, 80, 2)),
                ((4, 1, None, 1), (8, 2, 64, 1), (16, 2, 72, 1), (32, 4, 80, 1)),
            ), strict=True):
                for config in configs:
                    check(kernel, data, config)
        passed = [check(kernel, data, config) for data, config in zip(matrices, DEFAULT_CONFIGS, strict=True)]
        if not all(passed):
            raise RuntimeError("The selected hc8 geometries failed the numerical or static gate.")
        if args.check_only:
            return

        def pair():
            for data, config in zip(matrices, DEFAULT_CONFIGS, strict=True):
                launch(kernel, data, config)

        runs = []
        for i in range(args.runs):
            runs.append(do_bench_cudagraph(pair, rep=40))
            print(json.dumps({"run": i + 1, "ms": runs[-1]}), flush=True)
    import triton

    gpu, driver = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader",
         "-i", f"GPU-{torch.cuda.get_device_properties(0).uuid}"],
        text=True,
    ).strip().split(", ")
    flagtree = subprocess.check_output(
        ["git", "-C", str(Path(triton.__file__).resolve().parents[2]), "rev-parse", "HEAD"], text=True,
    ).strip()
    result = {"command": shlex.join([sys.executable, *sys.argv]), "runs": runs, "unit": "ms",
              "environment": {"gpu": gpu, "driver": driver, "torch": str(torch.__version__), "flagtree": flagtree}}
    if args.runs_json:
        args.runs_json.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
