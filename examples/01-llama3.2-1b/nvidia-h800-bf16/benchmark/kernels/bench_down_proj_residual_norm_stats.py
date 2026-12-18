#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Measure all 16 BF16 down projections and RMS partials on one H800."""

import argparse
import json
import math
import os
from pathlib import Path
import shlex
import statistics
import subprocess
import sys

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from flagmega import ir
from flagmega.ir.ops.tensors.pack import pack_physical
from flagmega.runtime import load

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark import environment


CHECKPOINT = Path(os.getenv("FLAGMEGA_LLAMA_CHECKPOINT", "/root/models/Llama-3.2-1B-Instruct"))
TARGET = "nvidia-sm90"
K, N = 8192, 2048
LAYERS = 16
MESH = (8, 16)
OWNERS = math.prod(MESH)
ACTIVATION_SEED = 257
WARMUPS = 5
STEPS = 20
FLUSH_BYTES = 128 * 1024 * 1024
BOUNDARY = (
    "16-layer Llama-3.2-1B batch-1 BF16 MLP down-projection GEMV (8192->2048) + residual add, "
    "cold-L2 (128MB flush untimed), mean of 20 CUDA-event kernel-only launches per run "
    "on 1x NVIDIA H800"
)


def cli(out_dir, name, *argv):
    command = [sys.executable, "-m", "flagmega", *map(str, argv), "--json"]
    print(shlex.join(command), flush=True)
    result = subprocess.run(command, stdout=subprocess.PIPE, text=True)
    (out_dir / f"{name}.json").write_text(result.stdout)
    if result.returncode:
        print(result.stdout, file=sys.stderr, end="")
        sys.exit(result.returncode)


def write_projection_ir(path):
    placement = ir.Placement(MESH, "yx", "bb")
    builder = ir.IRBuilder(
        dialect="distributed",
        stage="add_norm_stats_lowered",
        metadata={"auto_distribution": {"placement": placement.to_data()}},
    )
    broadcast = ir.SBP.broadcast()
    split = ir.SBP.split_contiguous((0, 1))
    lhs_type = ir.DistributedType(
        ir.tensor_type("bfloat16", (1, K)), (broadcast, broadcast), placement,
    )
    weight_type = ir.DistributedType(
        ir.tensor_type(ir.vector_type("bfloat16", (8, 2, 8)), (K // 16, N // 8)),
        (broadcast, split), placement,
    )
    value_type = ir.DistributedType(
        ir.tensor_type(ir.vector_type("bfloat16", (8,)), (1, N // 8)),
        (broadcast, split), placement,
    )
    stats_type = ir.DistributedType(
        ir.tensor_type("float32", (1, 1, 1)), (broadcast,) * 3, placement,
        partial=ir.SBP.partial((0, 1)),
    )
    op = "ftt.matmul_norm_stats"
    arguments, outputs = [], []
    for layer in range(LAYERS):
        lhs = builder.weight(f"lhs_{layer}", lhs_type, id=f"lhs_{layer}",
                             source="model.safetensors", key=f"lhs_{layer}")
        weight = builder.var(f"weight_{layer}", weight_type, id=f"weight_{layer}")
        residual = builder.var(f"residual_{layer}", value_type, id=f"residual_{layer}")
        arguments.extend((weight, residual))
        outputs.append(builder.call(
            op, (lhs, weight, residual), ir.TupleType((value_type, stats_type)),
            id=f"projection_{layer}",
            attrs=ir.get_definition(op).normalize_attrs({
                "rhs_layout": "k_major", "axis": 1, "use_mean": False,
            }),
            metadata={
                "matmul_vectorization": {
                    "selected_vectorization": "vectorization.matmul.n",
                    "selected_vector_axes": (1,),
                    "selected_vector_lanes": (8,),
                },
                "residual_input": residual.id,
            },
        ))
    builder.function("main", arguments, outputs)
    ir.emit_module(builder.build(entry="main"), path)


def compile_projection(out_dir, lhs):
    module, artifact = out_dir / "projection.py", out_dir / "projection_artifact"
    # An artifact-owned activation row matches the full model's staging ABI.
    inputs = out_dir / "inputs"
    inputs.mkdir(exist_ok=True)
    (inputs / "config.json").write_text("{}\n")
    save_file({f"lhs_{i}": lhs[i] for i in range(LAYERS)}, inputs / "model.safetensors")
    write_projection_ir(module)
    cli(out_dir, "verify_projection_ir", "verify", module,
        "--expect-stage", "add_norm_stats_lowered", "--expect-dialect", "distributed")
    cli(out_dir, "compile_projection", "compile", "--input", module, "--target", TARGET,
        "--placement", "yx=8x16/bb", "--codegen-backend", "triton", "--checkpoint", inputs,
        "--emit-executable", "--output", artifact)
    cli(out_dir, "verify_projection_artifact", "artifact", "verify", artifact)
    manifest = json.loads((artifact / "artifact.json").read_text())
    codegen = manifest["codegen"]
    if (manifest["target"] != TARGET or manifest["codegen_backend"] != "triton"
            or tuple(codegen["grid_mesh"]["hierarchy"]) != MESH
            or math.prod(codegen["grid"]) != OWNERS):
        raise ValueError("Expected an SM90 Triton artifact with 128 CTAs on the 8x16 mesh")
    return artifact, manifest["selections"]


def load_inputs(lhs, hidden):
    lhs, hidden = lhs.cuda(), hidden.cuda()
    packed, expected = [], []
    with safe_open(CHECKPOINT / "model.safetensors", framework="pt", device="cpu") as source:
        for layer in range(LAYERS):
            weight = source.get_tensor(f"model.layers.{layer}.mlp.down_proj.weight")
            if weight.dtype != torch.bfloat16 or weight.shape != (N, K):
                raise ValueError(f"Unexpected down-projection weight at layer {layer}")
            weight = weight.cuda()
            packed.append(pack_physical(weight.T, 2, (8, 2, 8), (1, 0, 0)))
            projection = F.linear(lhs[layer].float(), weight.float()).bfloat16()
            expected.append((projection.float() + hidden[layer].float()).bfloat16())
    return hidden, packed, expected


def parity(residual, partial_stats, expected):
    report = []
    for layer, (value, stats, reference) in enumerate(zip(residual, partial_stats, expected, strict=True)):
        x, y = value.float().flatten(), reference.float().flatten()
        if not (torch.isfinite(x).all() & torch.isfinite(y).all() & torch.isfinite(stats).all()).item():
            raise ValueError(f"Non-finite residual or statistics at layer {layer}")
        diff = x - y
        ref_sq_sum = y.square().sum()
        metrics = {
            "cosine": F.cosine_similarity(x, y, dim=0).item(),
            "relative_l2": (diff.norm() / y.norm()).item(),
            "peak_normalized_max_abs": (diff.abs().max() / y.abs().max()).item(),
            "stats_relative_error": ((stats.sum() - ref_sq_sum).abs() / ref_sq_sum).item(),
        }
        if (metrics["cosine"] <= 0.9999 or metrics["relative_l2"] > 0.015
                or metrics["peak_normalized_max_abs"] > 0.025 or metrics["stats_relative_error"] > 1e-3):
            raise ValueError(f"BF16 and RMS partial parity failed at layer {layer}: {metrics}")
        report.append(metrics)
    return report


def measure(launch, reset, stream, num_runs):
    flush = torch.zeros(FLUSH_BYTES, device="cuda:0", dtype=torch.uint8)
    graph = torch.cuda.CUDAGraph()
    stream.synchronize()
    with torch.cuda.graph(graph, stream=stream):
        launch()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    def step():
        reset()
        flush.add_(1)
        start.record(stream)
        graph.replay()
        end.record(stream)
        end.synchronize()
        return start.elapsed_time(end)

    warmups = [step() for _ in range(WARMUPS)]
    all_samples, runs = [], []
    for run in range(num_runs):
        samples = [step() for _ in range(STEPS)]
        if not all(math.isfinite(sample) and sample > 0 for sample in samples):
            raise ValueError(f"Invalid CUDA event times: {samples}")
        all_samples.append(samples)
        runs.append(statistics.mean(samples))
        print(f"Run {run + 1}: {runs[-1]} ms", flush=True)
    return warmups, all_samples, runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    generator = torch.Generator().manual_seed(ACTIVATION_SEED)
    lhs = torch.randn((LAYERS, 1, K), generator=generator).bfloat16()
    hidden = torch.randn((LAYERS, 1, N), generator=generator).bfloat16()
    artifact, selections = compile_projection(args.out_dir, lhs)
    env = environment(torch, "cuda:0")
    uuid = str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-")
    device_settings = subprocess.check_output(
        ["nvidia-smi", "--id", f"GPU-{uuid}",
         "--query-gpu=clocks.applications.graphics,clocks.applications.memory,power.limit",
         "--format=csv,noheader,nounits"], text=True,
    ).strip()
    graphics, memory, power = (value.strip() for value in device_settings.split(","))
    env.update(gpu_uuid=f"GPU-{uuid}", application_graphics_clock_mhz=graphics,
               application_memory_clock_mhz=memory, power_limit_w=power)

    stream = torch.cuda.Stream()
    with torch.inference_mode(), torch.cuda.stream(stream):
        hidden, packed, expected = load_inputs(lhs, hidden)
        residual = hidden.clone()
        partial_stats = torch.full((LAYERS, OWNERS), float("nan"), device="cuda:0", dtype=torch.float32)
        inputs = tuple(tensor for i in range(LAYERS) for tensor in (packed[i], residual[i]))
        outputs = tuple(tensor for i in range(LAYERS) for tensor in (residual[i], partial_stats[i]))
        arguments = (*inputs, *outputs)
        runtime = load(artifact, device="cuda:0")

        def launch():
            runtime._enqueue_external(arguments, dynamic_descriptors=descriptors)

        def reset():
            residual.copy_(hidden)

        try:
            runtime.prepare(*arguments)
            resources = runtime.resource_report
            descriptors = runtime._materialize_dynamic_tensor_descriptors(arguments)
            launch()
            report = parity(residual, partial_stats, expected)
            print("BF16 residual and RMS partial parity passed for all 16 layers", flush=True)
            warmups, samples, runs = measure(launch, reset, stream, args.runs)
        finally:
            stream.synchronize()
            runtime.close()

    document = {
        "command": shlex.join(sys.orig_argv),
        "runs": runs,
        "runs_ms": runs,
        "unit": "ms",
        "boundary": BOUNDARY,
        "environment": env,
        "checkpoint": str(CHECKPOINT),
        "activation_seed": ACTIVATION_SEED,
        "weight_bytes": LAYERS * N * K * 2,
        "numerics": "pass",
        "artifact": str(artifact.resolve()),
        "selections": selections,
        "resources": resources,
        "parity": report,
        "warmups_ms": warmups,
        "step_samples_ms": samples,
    }
    (args.out_dir / "runs.json").write_text(json.dumps(document, indent=2) + "\n")
    print(f"Median: {statistics.median(runs)} ms", flush=True)


if __name__ == "__main__":
    main()
