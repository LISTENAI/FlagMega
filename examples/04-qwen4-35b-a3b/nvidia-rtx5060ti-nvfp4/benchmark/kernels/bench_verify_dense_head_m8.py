#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Gate and time standalone Qwen4 M=8 verify kernels on SM120."""

import argparse
import json
import os
import shlex
import subprocess
import sys
from functools import partial
from pathlib import Path
from statistics import median

import torch
import triton

from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120 import verify_dense_m8 as m8
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.int8_head import exact_rows_dp4a_planes

TARGET = "nvidia-sm120"
RUNS = 5
REAL_ACTIVATIONS = Path(os.environ.get("TMPDIR", "/tmp")) / "real_conv_head_input.pt"
REAL_ARTIFACT = Path(__file__).resolve().parents[2] / "artifacts" / "g001-dflash2-v2"
TAP_LAYERS = (20, 24, 28, 32, 36)
LIMIT_MS = {"q6_k": 3.20, "hc8": 1.05, "head": 0.55, "head_no_seeds": 0.55, "total": 4.70,
            "real_head": 0.85, "real_head_no_seeds": 0.85}


def _make_q6(device, generator):
    calls = []
    inputs = {k: torch.randn((8, k), device=device, generator=generator) for k in (512, 2048, 4096)}
    for layer in range(40):
        qkv = 9216 if (layer + 1) % 4 == 0 else 12288
        shapes = ((qkv, 2048, False), (2048, 4096, False), (1024, 2048, True), (2048, 512, False))
        for physical_n, k, paired in shapes:
            n = physical_n // 2 if paired else physical_n
            weight = torch.randint(256, (physical_n, k // 256, 210), device=device, dtype=torch.uint8,
                                   generator=generator)
            # Keep every GGML delta finite and leave the quantized payload random.
            weight[..., 209] &= 0x83
            weight[..., 209] |= 0x10
            codes = torch.empty((k // 128, 2, 32, 4), dtype=torch.int32, device=device)
            scales = torch.empty((k // 32, 8), dtype=torch.float16, device=device)
            out = torch.empty((8, n), device=device)
            calls.append(partial(
                m8.launch_q6_k_m8, inputs[k], weight, codes, scales, out, paired, check_spills=True,
            ))
    return calls


def _hc8_site(streams, residual, gates, affine, updated, norm, down, down_scales, up, up_scales,
              codes, scales, partials, head, injection, mixed, taps, tap_idx):
    prep = m8.hc8_inject_norm_q8_m8[(4, 8)](
        streams, residual, gates, affine, updated, norm, codes, scales, num_warps=8, enable_fp_fusion=False,
    )
    down_kernel = m8.hc8_down_inject_m8[(65, 4)](codes, scales, down, down_scales, partials)
    up_kernel = m8.hc8_up_collapse_m8[(64,)](
        partials, up, up_scales, norm, head, injection, mixed, taps, tap_idx, num_warps=8,
    )
    return prep, down_kernel, up_kernel


def _make_hc8(device, generator):
    taps = torch.empty((8, len(TAP_LAYERS), 2048), device=device, dtype=torch.bfloat16)
    calls = []
    streams = torch.randn((8, 4, 2048), device=device, generator=generator)
    residual = torch.randn((8, 2048), device=device, generator=generator)
    gates = torch.rand((8, 4), device=device, generator=generator)
    updated = torch.empty_like(streams)
    norm = torch.empty_like(streams)
    codes = torch.empty((64, 2, 32, 4), device=device, dtype=torch.int32)
    scales = torch.empty((256, 8), device=device)
    partials = torch.empty((4, 8, 260), device=device)
    head = torch.empty((8, 256), device=device)
    injection = torch.empty((8, 4), device=device)
    mixed = torch.empty((8, 2048), device=device)
    for site in range(81):
        affine = torch.randn((4, 2048), device=device, generator=generator).bfloat16()
        down = torch.randint(256, (260, 8192), device=device, dtype=torch.uint8, generator=generator)
        up = torch.randint(256, (8192, 256), device=device, dtype=torch.uint8, generator=generator)
        down_scales = (torch.rand((260, 256), device=device, generator=generator) / 1024).half()
        up_scales = (torch.rand((8192, 8), device=device, generator=generator) / 256).half()
        layer = site // 2
        tap_idx = TAP_LAYERS.index(layer) if site % 2 == 0 and layer in TAP_LAYERS else -1
        calls.append(partial(
            _hc8_site, streams, residual if site else None, gates, affine, updated, norm, down, down_scales, up, up_scales,
            codes, scales, partials, head, injection, mixed, taps, tap_idx,
        ))
    return calls


def _head_inputs(device, generator, path, random_head):
    n, k = 248320, 2048
    if path is not None:
        data = torch.load(path, weights_only=True, map_location=device)
        x, packed, scales, seeds = (data[key].contiguous() for key in ("x", "packed", "scales", "seeds"))
        if (x.shape != (8, k) or x.dtype != torch.float32 or packed.shape != (n, k)
                or packed.dtype != torch.uint8 or scales.shape != (n, k // 32) or scales.dtype != torch.float16
                or seeds.ndim != 2 or seeds.shape[0] != 8 or seeds.dtype != torch.int32):
            raise ValueError("head input must contain FP32 x, packed UINT8 planes, FP16 scales and INT32 seeds")
        if torch.any(scales < 0):
            raise ValueError("head scales must be nonnegative")
        return x, packed, scales, seeds
    x = torch.rand((8, k), device=device, generator=generator)
    packed = torch.randint(256, (n, k), device=device, dtype=torch.uint8, generator=generator)
    scales = ((torch.rand((n, k // 32), device=device, generator=generator) + 1) / 256).half()
    seeds = torch.randint(n, (8, 256), device=device, dtype=torch.int32, generator=generator)
    if not random_head:
        row = n // 2
        hi2, b5, b4, mid2, lo2 = m8.head_plane_views(packed)
        hi2.view(n, -1)[row].fill_(0x55555555)
        for plane in (b5, b4, mid2, lo2):
            plane.view(n, -1)[row].fill_(-1)
        scales[row].fill_(1 / 128)
        seeds[:, 0] = row
    return x, packed, scales, seeds


def _real_head_inputs(device, activation_path, artifact):
    data = torch.load(activation_path, weights_only=True, map_location=device)
    assets = artifact / "assets"
    entries = {entry["key"]: entry for entry in json.loads((assets / "rdata.index.json").read_text())["entries"]}
    path = assets / "rdata.bin"
    storage = torch.from_file(str(path), size=path.stat().st_size, dtype=torch.uint8)
    weights = []
    for name, dtype in (("codes", torch.uint8), ("scales", torch.float16)):
        entry = entries[f"lm_head.weight.{name}"]
        start = entry["offset"]
        weights.append(storage[start:start + entry["nbytes"]].view(dtype).reshape(entry["shape"]).to(device))
    return data["head_input"].contiguous(), *weights, data["seeds"].contiguous(), data["result"]


def _head_cases(x, packed, scales, seeds, expected, prefix, upper_dtype):
    planes = m8.head_plane_views(packed)
    scratch = m8.head_m8_workspace(x, scales.shape[0])
    if upper_dtype:
        scratch = scratch._replace(screened_upper=torch.empty_like(
            scratch.screened_upper, dtype=getattr(torch, upper_dtype),
        ))
    heads = {
        prefix: partial(m8.launch_screened_head_m8, x, planes, scales, seeds, scratch),
        f"{prefix}_no_seeds": partial(m8.launch_screened_head_m8, x, planes, scales, torch.full_like(seeds, -1), scratch),
    }
    survivors = {}
    for name, head in heads.items():
        got = head(check_spills=True)
        torch.testing.assert_close(got.long(), expected.long(), rtol=0, atol=0)
        survivors[name] = {"pass1": scratch.screened_count.tolist(), "pass2": scratch.final_count.tolist()}
    return heads, survivors, str(scratch.screened_upper.dtype)


def _full_head_argmax(x, planes, scales):
    n = scales.shape[0]
    logits = torch.empty((8, n), device=x.device)
    rows = torch.arange(n, device=x.device, dtype=torch.int32)
    count = torch.tensor(n, device=x.device, dtype=torch.int32)
    ctas = 512
    for t in range(8):
        exact_rows_dp4a_planes[(ctas,)](
            x[t], *planes, scales, logits[t], logits[t], rows, count, n, 4, 4, "exact", ctas,
        )
    return logits.argmax(1)


def _capture(calls, device):
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        for launch in calls:
            result = launch()
            if isinstance(result, tuple):
                m8.require_spill_free(*result)
            elif isinstance(result, triton.compiler.CompiledKernel):
                m8.require_spill_free(result)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for launch in calls:
            launch()
    return graph


def _time_graph(graph, replays):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(replays):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / replays


def _git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--real-activations", type=Path, help="Saved activations, seed rows and exact argmax")
    parser.add_argument("--real-artifact", type=Path, help="Artifact containing the packed head in assets/rdata.bin")
    parser.add_argument("--runs-json", type=Path, required=True)
    input_group = parser.add_mutually_exclusive_group()
    input_group.add_argument("--head-input", type=Path, help="Optional real packed head, verify activations and seed rows")
    input_group.add_argument("--random-head", action="store_true", help="Use synthetic weights without a planted winner")
    parser.add_argument("--replays", type=int, default=12, help="CUDA graph replays averaged per run")
    parser.add_argument("--skip-tests", action="store_true", help="Skip the separate verify kernel pytest run")
    parser.add_argument("--head-only", action="store_true", help="Time only the two head seed cases")
    parser.add_argument("--upper-dtype", choices=("float16", "float32"), help="Override the coarse bound storage")
    args = parser.parse_args()
    if args.replays < 1:
        parser.error("--replays must be positive")
    device = torch.device(args.device)
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(device) != (12, 0):
        parser.error("requires CUDA SM120")

    repo = Path(_git(Path(__file__).resolve().parent, "rev-parse", "--show-toplevel"))
    if not args.head_only and not args.skip_tests:
        test = repo / "tests/codegen/triton/test_sm120_verify_dense_head_m8.py"
        subprocess.run([sys.executable, "-m", "pytest", str(test), "-v"], cwd=repo, check=True)
    generator = torch.Generator(device=device).manual_seed(4321)
    x, packed, scales, seeds = _head_inputs(device, generator, args.head_input, args.random_head)
    planes = m8.head_plane_views(packed)
    expected = _full_head_argmax(x, planes, scales)
    if seeds.shape[1] == 0:
        seeds = expected[:, None].int()
    else:
        seeds[:, 0] = expected.int()
    heads, survivors, upper_dtype = _head_cases(x, packed, scales, seeds, expected, "head", args.upper_dtype)
    real_activations = args.real_activations or REAL_ACTIVATIONS
    real_artifact = args.real_artifact or REAL_ARTIFACT
    use_real = (args.real_activations is not None or args.real_artifact is not None
                or (real_activations.is_file() and (real_artifact / "assets/rdata.bin").is_file()))
    if use_real:
        real = _real_head_inputs(device, real_activations, real_artifact)
        real_heads, real_survivors, _ = _head_cases(*real, "real_head", args.upper_dtype)
        heads.update(real_heads)
        survivors.update(real_survivors)

    calls = {name: [head] for name, head in heads.items()}
    if not args.head_only:
        q6 = _make_q6(device, generator)
        hc8 = _make_hc8(device, generator)
        calls.update(q6_k=q6, hc8=hc8, total=[*q6, *hc8, heads["head"]])
    graphs = {name: _capture(group, device) for name, group in calls.items()}
    timings = {name: [] for name in graphs}
    for _ in range(RUNS):
        for name, graph in graphs.items():
            timings[name].append(_time_graph(graph, args.replays))

    props = torch.cuda.get_device_properties(device)
    flagtree_root = Path(triton.__file__).resolve().parents[2]
    gpu_id = str(props.uuid)
    if not gpu_id.startswith("GPU-"):
        gpu_id = f"GPU-{gpu_id}"
    driver = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader", "-i", gpu_id], text=True,
    ).strip()
    medians = {name: median(values) for name, values in timings.items()}
    fixture = "synthetic head without a planted winner" if args.random_head else "synthetic head with an aligned winner"
    result = {
        "command": shlex.join([sys.executable, *sys.argv]),
        "target": TARGET,
        "gpu": props.name,
        "gpu_memory_bytes": props.total_memory,
        "driver": driver,
        "torch": str(torch.__version__),
        "triton": triton.__version__,
        "triton_path": triton.__file__,
        "flagtree": _git(flagtree_root, "rev-parse", "HEAD"),
        "flagtree_dirty": bool(_git(flagtree_root, "status", "--porcelain")),
        "flagmega": _git(repo, "rev-parse", "HEAD"),
        "numerics": "pass",
        "register_spills": 0,
        "timing_baseline": None,
        "reference": "Unscreened exact FP32 head" if args.head_only else
        "Eight M=1 Q6_K projections, FP32 HC8 reference and unscreened exact FP32 head",
        "input": str(args.head_input) if args.head_input else fixture,
        "boundary": "CUDA graph replay of one 248320x2048 head" if args.head_only else
        "CUDA graph replay over 160 Q6_K projections, 81 HC8 sites and one 248320x2048 head",
        "real_input": str(real_activations) if use_real else None,
        "real_artifact": str(real_artifact) if use_real else None,
        "real_boundary": "CUDA graph replay of one 248320x2048 head" if use_real else None,
        "upper_dtype": upper_dtype,
        "replays_per_run": args.replays,
        "head_survivors_per_token": survivors,
        "unit": "ms",
        "runs": timings["head_no_seeds" if args.head_only else "total"],
        "times_ms": timings,
        "target_ms": LIMIT_MS,
        "medians_ms": medians,
        "real_survivor_gate": {
            name: sum(counts["pass1"]) <= 17000 and sum(counts["pass2"]) <= 150
            for name, counts in survivors.items() if name.startswith("real_")
        },
        "meets_target": {
            name: (medians[name] <= LIMIT_MS[name] if name in heads else all(ms <= LIMIT_MS[name] for ms in values))
            for name, values in timings.items()
        },
    }
    args.runs_json.parent.mkdir(parents=True, exist_ok=True)
    args.runs_json.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
