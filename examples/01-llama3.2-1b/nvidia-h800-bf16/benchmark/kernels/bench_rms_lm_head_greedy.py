#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Measure the compiled SM90 RMSNorm, tied projection and greedy selection."""

import argparse
import json
import math
import os
from pathlib import Path
import shlex
import statistics
import subprocess
import sys

from safetensors import safe_open
import torch
from torch.nn import functional as F

from flagmega import ir, runtime


CHECKPOINT = Path(os.getenv("FLAGMEGA_LLAMA_CHECKPOINT", "/root/models/Llama-3.2-1B-Instruct"))
K = 2048
N = 128256
EPSILON = 1e-5
PLACEMENT = ir.Placement((8, 16), "yx", "bb")
BOUNDARY = (
    "1x Llama-3.2-1B batch-1 BF16 fused final RMSNorm + tied LM-head GEMV (2048->128256) "
    "+ greedy argmax, cold-L2 (128MB flush untimed), mean of 20 CUDA-event kernel-only "
    "launches per run on 1x NVIDIA H800"
)


def emit_input(path):
    broadcast = ir.SBP.broadcast()
    vocabulary = ir.SBP.split_block_cyclic((0, 1), 1)

    def distributed(dtype, shape, policies):
        return ir.DistributedType(ir.tensor_type(dtype, shape), policies, PLACEMENT)

    class Bench(ir.Module):
        def forward(self):
            hidden = self.input("hidden", distributed("bfloat16", (1, K), (broadcast, broadcast)))
            scale = self.input("scale", distributed("bfloat16", (K,), (broadcast,)))
            weight = self.input("weight", distributed(
                ir.vector_type("bfloat16", (8, 2, 8)), (K // 16, N // 8), (broadcast, vocabulary),
            ))
            norm = ir.F.nn.rms_norm(hidden, scale, epsilon=EPSILON, weight_bias=0.0, name="norm")
            absent = ir.F.builtin.none()
            projection = ir.F.ftt.packed_matmul(
                norm, weight, absent, absent, name="projection",
                metadata={"selected_vectorization": "vectorization.matmul.n",
                          "selected_vector_axes": (1, 1), "selected_vector_lanes": (2, 4)},
            )
            logits = ir.F.tensors.bitcast(projection, dtype="float32", name="logits")
            next_token = ir.F.nn.greedy_sample(logits, name="next_token")
            self.function("main", (hidden, scale, weight), (logits, next_token))

    ir.emit_module(Bench(
        dialect="high_level", stage="tuple_boxing_lowered", entry="main",
        metadata={"mode": "decode-1", "auto_distribution": {"placement": PLACEMENT.to_data()}},
    ).build(), path)


def compile_kernel(out_dir, geometry):
    def cli(*args):
        command = [sys.executable, "-m", "flagmega", *map(str, args), "--json"]
        output = subprocess.run(command, capture_output=True, text=True)
        with (out_dir / "standalone-compile.log").open("a") as log:
            log.write(shlex.join(command) + "\n" + output.stdout + output.stderr)
        if output.returncode == 30:
            print(output.stdout + output.stderr, file=sys.stderr)
            raise SystemExit(30)
        if output.returncode:
            raise RuntimeError(f"{shlex.join(command)}\n{output.stdout}{output.stderr}")
        return json.loads(output.stdout)

    target = ("--target", "nvidia-sm90", "--codegen-backend", "triton", "--placement", "yx=8x16/bb")
    source = out_dir / "standalone-input.py"
    artifact = out_dir / "standalone-artifact"
    emit_input(source)
    cli("verify", source, "--expect-stage", "tuple_boxing_lowered", "--expect-dialect", "high_level")
    proposal = out_dir / "standalone-proposal.py"
    cli("stage", "propose-tir", "--input", source, *target, "--output", proposal)
    cli("verify", proposal, "--expect-stage", "selected_tir_variants", "--expect-dialect", "high_level")
    point, = [point for point in cli("candidates", proposal)["selection_points"] if point["owner"] == "projection"]
    lower_args = []
    if geometry:
        tile_n, block_k, capacity = geometry.split("x")
        candidate = f"tir.dense_matmul.packed_projection_argmax_tn{tile_n}_bk{block_k}_c{capacity}"
        decisions = out_dir / "standalone-selection.json"
        cli("select", proposal, "--point", point["id"], "--candidate", candidate,
            "--rationale", "Measure this pipeline geometry after numerical verification.", "--output", decisions)
        lower_args.extend(("--decisions", decisions))
    else:
        candidate = point["selected"]
    if "packed_projection_argmax" not in candidate:
        raise RuntimeError(f"Expected a fused candidate, selected {candidate!r}")
    lowered = out_dir / "standalone-lowered.py"
    cli("stage", "lower-tir", "--input", proposal, *lower_args, *target, "--output", lowered)
    cli("verify", lowered, "--expect-stage", "selected_tir", "--expect-dialect", "semantic_tir")
    cli("compile", "--input", lowered, *target, "--emit-executable", "--output", artifact)
    verification = cli("artifact", "verify", artifact)
    generated = (artifact / "generated_kernels.py").read_text()
    if "norm_partials" in generated or "norm_raw" not in generated or "__project(" not in generated:
        raise RuntimeError("Standalone artifact is missing direct RMS or the fused argmax epilogue")
    return artifact, verification["module"]["semantic_hash"], candidate


def load_hidden():
    from transformers import AutoModelForCausalLM

    benchmark = Path(__file__).resolve().parents[1]
    prompt = json.loads((benchmark / "prompts.json").read_text())["prompt_ids"]
    generated = json.loads((benchmark / "reference_ppl.json").read_text())["hf_greedy_tokens"]
    ids = (prompt + generated)[:160]
    model = AutoModelForCausalLM.from_pretrained(CHECKPOINT, local_files_only=True, dtype=torch.bfloat16)
    model = model.to("cuda:0").eval()
    rows = []

    def capture(_module, args):
        rows.append(args[0][:, -1, :].contiguous().clone())

    hook = model.model.norm.register_forward_pre_hook(capture)
    try:
        model.model(input_ids=torch.tensor([ids], device="cuda:0"), use_cache=False)
    finally:
        hook.remove()
    hidden, = rows
    return hidden, ids


def prepare_inputs():
    hidden, context = load_hidden()
    with safe_open(CHECKPOINT / "model.safetensors", framework="pt", device=0) as checkpoint:
        scale = checkpoint.get_tensor("model.norm.weight")
        weight = checkpoint.get_tensor("model.embed_tokens.weight")
        if (hidden.shape != (1, K) or scale.shape != (K,) or weight.shape != (N, K)
                or any(value.dtype != torch.bfloat16 for value in (hidden, scale, weight))):
            raise RuntimeError("Expected a BF16 hidden row, normalization scale, and tied weight")
        raw = hidden.float()
        normalized = raw * torch.rsqrt(raw.square().mean(dim=-1, keepdim=True) + EPSILON) * scale.float()
        reference = F.linear(normalized, weight.float())
        packed = weight.reshape(N // 8, 8, K // 16, 16).permute(2, 0, 1, 3).contiguous()
        # Typed runtime inputs expose the vector lanes as trailing tensor axes.
        packed = packed.reshape(K // 16, N // 8, 8, 2, 8)
    return (hidden, scale, packed), reference, context


def check_parity(outputs, expected):
    logits, token = outputs
    if logits.shape != (1, N) or logits.dtype != torch.float32 or token.shape != (1,) or token.dtype != torch.int32:
        raise RuntimeError("Expected public FP32 logits [1, vocab] and the int32 greedy token [1]")
    actual = logits.flatten()
    expected = expected.flatten()
    delta = actual - expected
    return {
        "finite": bool(torch.isfinite(actual).all() & torch.isfinite(expected).all()),
        "cosine": F.cosine_similarity(actual, expected, dim=0).item(),
        "relative_l2": (delta.norm() / expected.norm()).item(),
        "peak_normalized_max_abs": (delta.abs().max() / expected.abs().max()).item(),
        "actual_token": token.item(),
        "expected_token": expected.argmax().item(),
    }


def measure(launch, stream, runs):
    flush = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device="cuda:0")
    graph = torch.cuda.CUDAGraph()
    stream.synchronize()
    with torch.cuda.graph(graph, stream=stream):
        launch()
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))

    def sample():
        flush.add_(1)
        start.record(stream)
        graph.replay()
        end.record(stream)
        end.synchronize()
        elapsed = start.elapsed_time(end)
        if not math.isfinite(elapsed) or elapsed <= 0:
            raise RuntimeError(f"Invalid CUDA event time {elapsed}")
        return elapsed

    warmups = [sample() for _ in range(5)]
    samples = []
    for run in range(runs):
        samples.append([sample() for _ in range(20)])
        print(f"Run {run + 1}: {statistics.mean(samples[-1])!r} ms", flush=True)
    return warmups, samples


def environment():
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "NVIDIA H800":
        raise RuntimeError("Expected a single leased NVIDIA H800")
    uuid = f"GPU-{torch.cuda.get_device_properties(0).uuid}"
    driver, graphics, memory, power = subprocess.check_output(
        ["nvidia-smi", "-i", uuid, "--query-gpu=driver_version,clocks.applications.graphics,clocks.applications.memory,power.limit",
         "--format=csv,noheader,nounits"], text=True,
    ).strip().split(", ")
    import triton

    try:
        flagtree = subprocess.check_output(
            ["git", "-C", str(Path(triton.__file__).resolve().parent), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL, text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        flagtree = str(getattr(triton, "__version__", "unknown"))
    return {
        "gpu": "NVIDIA H800", "gpu_uuid": uuid, "driver": driver, "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda, "application_graphics_clock_mhz": graphics,
        "application_memory_clock_mhz": memory, "power_limit_w": power,
        "flagtree": flagtree,
    }


def write_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--geometry", choices=("32x512x4", "16x1024x4", "64x512x3"))
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    env = environment()
    artifact, semantic_hash, candidate = compile_kernel(out_dir, args.geometry)
    stream = torch.cuda.Stream(device="cuda:0")
    with torch.inference_mode(), torch.cuda.stream(stream):
        inputs, expected, context = prepare_inputs()
        module = runtime.load(artifact, device="cuda:0")
        try:
            outputs = (torch.empty((1, N), device="cuda:0", dtype=torch.float32),
                       torch.empty((1,), device="cuda:0", dtype=torch.int32))
            arguments = (*inputs, *outputs)
            module.prepare(*arguments)

            def launch():
                module.run_into(*arguments)

            launch()
            parity = check_parity(outputs, expected)
            write_json(out_dir / "parity.json", parity)
            print(json.dumps(parity), flush=True)
            if not (parity["finite"] and parity["cosine"] > 0.9999 and parity["relative_l2"] <= 0.015
                    and parity["peak_normalized_max_abs"] <= 0.025
                    and parity["actual_token"] == parity["expected_token"]):
                raise RuntimeError(f"Standalone numerical parity failed. See {out_dir / 'parity.json'}")
            warmups, samples = measure(launch, stream, args.runs)
        finally:
            module.close()
    runs = [statistics.mean(sample) for sample in samples]
    write_json(out_dir / "runs.json", {
        "command": sys.orig_argv, "runs": runs, "runs_ms": runs, "unit": "ms",
        "boundary": BOUNDARY, "environment": env, "target": "nvidia-sm90",
        "checkpoint": str(CHECKPOINT), "context_token_ids": context, "artifact_semantic_hash": semantic_hash,
        "candidate": candidate, "warmups_ms": warmups, "step_samples_ms": samples,
    })


if __name__ == "__main__":
    main()
