# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compile, verify, and time the six SM120 Qwen4 native Q6_K projections."""

import argparse
import json
import math
import os
import shlex
import statistics
import subprocess
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import torch
import triton

from flagmega import ir
from flagmega.ir.formats.quantized import decode_native_rows
from flagmega.ir.ops.nn.quantized.pack_q6_k_weight import PackQ6KWeight
from flagmega.runtime import load

TARGET = "nvidia-sm120"
CANDIDATE = "tir.block_fp8.sm120_q6_k_mma"
SHAPES = (
    ("gdn_in_proj_qkvz", 12288, 2048, False, 30),
    ("gdn_out_proj", 2048, 4096, False, 30),
    ("qsa_qkv_proj", 9216, 2048, False, 10),
    ("qsa_o_proj", 2048, 4096, False, 10),
    ("shared_gate_up_proj", 1024, 2048, True, 40),
    ("shared_down_proj", 2048, 512, False, 40),
)
PARITY_TOKENS = (2, 17, 32, 128, 1024, 2048)
TIMING_TOKENS = (32, 128, 1024, 2048)


def cli(*args):
    command = [sys.executable, "-m", "flagmega", *map(str, args), "--json"]
    result = subprocess.run(command, check=False, capture_output=True, text=True)
    if result.returncode:
        print(shlex.join(command), result.stdout, result.stderr, sep="\n", file=sys.stderr)
        raise SystemExit(result.returncode)
    print(shlex.join(command), result.stdout.strip(), sep="\n", flush=True)


def build_projection(directory, name, n, k, paired):
    tokens = ir.DimVar("tokens", 2, 2048)

    class Projection(ir.Module):
        def forward(self):
            x = self.input("activation", ir.tensor_type("float32", (tokens, k)))
            w = self.input("packed_weight", ir.tensor_type("uint8", (n, k // 256 * 210)))
            s = self.input("scale", ir.tensor_type("float32", (n, k // 256)))
            y = ir.F.math.block_scaled_matmul(
                x, w, s, weight_encoding="Q6_K", activation_quantization="ggml_q8_1",
                weight_block_n=1, weight_block_k=256, paired_swiglu=paired, name=name,
            )
            self.function("main", (x, w, s), (y,))

    module = Projection(dialect="high_level", stage="imported", entry="main").build()
    checkpoint = directory / (name + ".py")
    artifact = directory / name
    ir.emit_module(module, checkpoint)
    cli("verify", checkpoint, "--expect-stage", "imported", "--expect-dialect", "high_level")
    cli("resume", "--input", checkpoint, "--target", TARGET, "--output", artifact, "--emit-executable")
    cli("verify", artifact / "ir/final.py", "--expect-stage", "bufferized_tir", "--expect-dialect", "bufferized_tir")
    cli("artifact", "verify", artifact)
    manifest = (artifact / "artifact.json").read_text()
    if CANDIDATE not in manifest:
        raise RuntimeError(f"{artifact} did not select {CANDIDATE}")
    return artifact


def validate_projection(runtime, n, k, paired, generator):
    weights = torch.randn((n, k), generator=generator, device="cuda", dtype=torch.bfloat16) / math.sqrt(k)
    packed = PackQ6KWeight.evaluate(SimpleNamespace(attrs={}), (weights,), SimpleNamespace(torch=torch))
    decoded = decode_native_rows(packed, "Q6_K")
    scale = torch.ones((n, k // 256), device="cuda")
    measurements = {}
    for tokens in PARITY_TOKENS:
        activation = torch.randn((tokens, k), generator=generator, device="cuda")
        output = runtime.create_outputs(activation, packed, scale)
        if tokens == PARITY_TOKENS[0]:
            runtime.prepare(activation, packed, scale, output=output)
        runtime.run_into(output, activation, packed, scale)
        reference = activation @ decoded.T
        if paired:
            gate, up = reference.chunk(2, dim=-1)
            reference = torch.nn.functional.silu(gate) * up
        difference = output - reference
        actual_norm = float(torch.linalg.vector_norm(output))
        reference_norm = float(torch.linalg.vector_norm(reference))
        error_norm = float(torch.linalg.vector_norm(difference))
        # The norm identity avoids a long FP32 reduction of near-equal dot products.
        cosine = (actual_norm**2 + reference_norm**2 - error_norm**2) / (2 * actual_norm * reference_norm)
        errors = {
            "max_abs_err": float(difference.abs().max()),
            "rel_l2": error_norm / reference_norm,
            "cosine": cosine,
        }
        if (not torch.isfinite(output).all() or cosine < 0.9999
                or errors["rel_l2"] >= 0.008 or errors["max_abs_err"] >= 0.1):
            raise RuntimeError(f"Parity gate failed at T={tokens}: {errors}")
        measurements[tokens] = {
            "errors": errors, "inputs": (activation, packed, scale), "output": output,
        }
    resource = runtime.resource_report
    if any(phase["spill_bytes"] for phase in resource):
        raise RuntimeError(f"Resource gate failed: {resource}")
    return measurements, resource


def time_projection(runtime, sample, *, runs, repeats):
    inputs, output = sample["inputs"], sample["output"]
    for _ in range(10):
        runtime.run_into(output, *inputs)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(repeats):
            runtime.run_into(output, *inputs)
    graph.replay()
    latencies = []
    for _ in range(runs):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        latencies.append(start.elapsed_time(end) / repeats)
    return latencies


def revision(directory):
    return subprocess.check_output(["git", "-C", str(directory), "rev-parse", "HEAD"], text=True).strip()


def environment():
    props = torch.cuda.get_device_properties(0)
    gpu = subprocess.check_output(
        ["nvidia-smi", f"--id=GPU-{props.uuid}", "--query-gpu=driver_version,clocks.sm,clocks.mem,power.limit",
         "--format=csv,noheader"],
        text=True,
    ).strip()
    return {
        "gpu": props.name, "sm_count": props.multi_processor_count, "target": TARGET,
        "driver_clocks_and_power": gpu, "pytorch": str(torch.__version__), "cuda": torch.version.cuda,
        "triton": triton.__version__, "flagtree_revision": revision(Path(triton.__file__).resolve().parents[2]),
        "flagtree_module": triton.__file__,
        "flagtree_checkout_dirty": bool(subprocess.check_output(
            ["git", "-C", str(Path(triton.__file__).resolve().parents[2]), "status", "--porcelain"], text=True,
        ).strip()), "flagmega_base_revision": revision(Path(__file__).resolve().parent),
        "triton_cache_dir": os.environ.get("TRITON_CACHE_DIR"), "pythonpath": os.environ.get("PYTHONPATH"),
        "seed": 621,
    }


def benchmark(directory, job_dir, runs, repeats):
    hardware = environment()
    if torch.cuda.get_device_capability() != (12, 0) or "RTX 5060 Ti" not in hardware["gpu"]:
        raise RuntimeError("This benchmark requires the RTX 5060 Ti (SM120).")
    torch.set_float32_matmul_precision("highest")
    generator = torch.Generator(device="cuda").manual_seed(621)
    weighted = {tokens: [0.0] * runs for tokens in TIMING_TOKENS}
    projections = {}
    verified = {}
    with ExitStack() as stack:
        for name, n, k, paired, _ in SHAPES:
            artifact = build_projection(directory, name, n, k, paired)
            runtime = load(artifact, device="cuda:0")
            stack.callback(runtime.close)
            samples, resource = validate_projection(runtime, n, k, paired, generator)
            verified[name] = runtime, samples
            projections[name] = {
                "parity": {tokens: sample["errors"] for tokens, sample in samples.items()},
                "resources": resource, "latency": {},
            }
        for tokens in TIMING_TOKENS:
            for name, n, k, paired, layers in SHAPES:
                runtime, samples = verified[name]
                raw = time_projection(runtime, samples[tokens], runs=runs, repeats=repeats)
                median = statistics.median(raw)
                output_columns = n // (2 if paired else 1)
                logical_bytes = n * (k // 256 * 210) + tokens * (k + output_columns) * 4
                projections[name]["latency"][tokens] = {
                    "runs_ms": raw, "median_ms": median,
                    "tflops": 2 * tokens * n * k / (median * 1e9),
                    "effective_gb_s": logical_bytes / (median * 1e6),
                }
                weighted[tokens] = [total + layers * ms for total, ms in zip(weighted[tokens], raw, strict=True)]
    hardware.update(
        timing_boundary="CUDA events around repeated graph launches of one verified projection on resident tensors",
        cache_state="warm, repeatedly launching each shape on the same tensors",
        warmups=10, launches_per_sample=repeats,
    )
    report = {
        "runs": weighted[1024], "unit": "ms", "command": shlex.join([sys.executable, *sys.argv]),
        "environment": hardware, "weighted_runs_ms": weighted, "projections": projections,
    }
    print(json.dumps(report, indent=2), flush=True)
    if job_dir is not None:
        (job_dir / "runs_q6k.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="Keep the verified artifacts in this directory")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    if args.runs < 5 or args.repeats < 1:
        parser.error("At least five runs and one launch per sample are required.")
    if not torch.cuda.is_available():
        parser.error("CUDA is required.")
    job_dir = Path(os.environ["FLAGMEGA_JOB_DIR"]) if "FLAGMEGA_JOB_DIR" in os.environ else None
    if args.output_dir is None:
        with tempfile.TemporaryDirectory(prefix="flagmega-q6k-mma-") as directory:
            benchmark(Path(directory), job_dir, args.runs, args.repeats)
    else:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        benchmark(args.output_dir, job_dir, args.runs, args.repeats)


if __name__ == "__main__":
    main()
