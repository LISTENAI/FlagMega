#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Cold-L2 CUDA Graph replay of the compiled O projection and its RMS partials."""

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

from flagmega import ir
from flagmega.ir.ops.tensors.pack import pack_physical
from flagmega.runtime import load

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark import environment


CHECKPOINT = Path(os.getenv("FLAGMEGA_LLAMA_CHECKPOINT", "/root/models/Llama-3.2-1B-Instruct"))
TARGET = "nvidia-sm90"
WIDTH = 2048
LAYERS = 16
MESH = (8, 16)
STEPS = 20
WARMUPS = 5
FLUSH_BYTES = 128 * 1024 * 1024
ACTIVATION_SEED = 257
BOUNDARY = (
    "16-layer Llama-3.2-1B batch-1 BF16 O-projection GEMV (2048->2048) + residual add, "
    "cold-L2 (128MB flush untimed), mean of 20 CUDA-event kernel-only launches per run "
    "on 1x NVIDIA H800"
)


def cli(log_dir, name, *argv):
    command = [sys.executable, "-m", "flagmega", *map(str, argv), "--json"]
    print(shlex.join(command), flush=True)
    with (log_dir / f"{name}.json").open("w") as output:
        subprocess.run(command, check=True, stdout=output)
    return json.loads((log_dir / f"{name}.json").read_text())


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
        ir.tensor_type("bfloat16", (1, WIDTH)), (broadcast, broadcast), placement,
    )
    weight_type = ir.DistributedType(
        ir.tensor_type(ir.vector_type("bfloat16", (8, 2, 8)), (WIDTH // 16, WIDTH // 8)),
        (broadcast, split), placement,
    )
    value_type = ir.DistributedType(
        ir.tensor_type(ir.vector_type("bfloat16", (8,)), (1, WIDTH // 8)),
        (broadcast, split), placement,
    )
    stats_type = ir.DistributedType(
        ir.tensor_type("float32", (1, 1, 1)), (broadcast,) * 3, placement,
        partial=ir.SBP.partial((0, 1)),
    )
    lhs = builder.var("lhs", lhs_type, id="lhs")
    weight = builder.var("weight", weight_type, id="weight")
    residual = builder.var("residual", value_type, id="residual")
    op = "ftt.matmul_norm_stats"
    result = builder.call(
        op, (lhs, weight, residual), ir.TupleType((value_type, stats_type)),
        id="projection",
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
    )
    builder.function("main", (lhs, weight, residual), (result,))
    ir.emit_module(builder.build(entry="main"), path)


def projection_artifact(out_dir, artifact):
    if artifact is None:
        path = out_dir / "projection.py"
        write_projection_ir(path)
        cli(out_dir, "verify_projection_ir", "verify", path,
            "--expect-stage", "add_norm_stats_lowered", "--expect-dialect", "distributed")
        artifact = out_dir / "projection_artifact"
        cli(out_dir, "compile_projection", "compile", "--input", path, "--target", TARGET,
            "--codegen-backend", "triton", "--emit-executable", "--output", artifact)
    cli(out_dir, "verify_projection_artifact", "artifact", "verify", artifact)
    manifest = json.loads((artifact / "artifact.json").read_text())
    codegen = manifest["codegen"]
    if (manifest["target"] != TARGET or manifest["codegen_backend"] != "triton"
            or tuple(codegen["grid_mesh"]["hierarchy"]) != MESH
            or math.prod(codegen["grid"]) != math.prod(MESH)):
        raise ValueError("Expected the SM90 Triton artifact on the 8x16 CTA mesh")
    return artifact, manifest["selections"]


def load_inputs(activation_file):
    shape = (LAYERS, 1, WIDTH)
    if activation_file is None:
        generator = torch.Generator().manual_seed(ACTIVATION_SEED)
        inputs = [torch.randn(shape, generator=generator).bfloat16() for _ in range(2)]
    else:
        data = torch.load(activation_file, map_location="cpu", weights_only=True)
        inputs = [data["attention"], data["hidden"]]
        if any(tensor.shape != shape or tensor.dtype != torch.bfloat16 for tensor in inputs):
            raise ValueError("Expected BF16 attention and hidden inputs with shape (16, 1, 2048)")
    attention, hidden = (tensor.contiguous().cuda() for tensor in inputs)
    packed, expected = [], []
    with safe_open(CHECKPOINT / "model.safetensors", framework="pt", device="cpu") as source:
        for layer in range(LAYERS):
            weight = source.get_tensor(f"model.layers.{layer}.self_attn.o_proj.weight")
            if weight.dtype != torch.bfloat16 or weight.shape != (WIDTH, WIDTH):
                raise ValueError(f"Unexpected checkpoint weight for layer {layer}")
            weight = weight.cuda()
            packed.append(pack_physical(weight.T, 2, (8, 2, 8), (1, 0, 0)))
            expected.append(F.linear(attention[layer].float(), weight.float()).bfloat16() + hidden[layer])
    return attention, hidden, packed, expected


def parity(residual, partial_stats, expected):
    report = []
    for layer, (value, stats, reference) in enumerate(zip(residual, partial_stats, expected, strict=True)):
        x, y = value.float().flatten(), reference.float().flatten()
        if not (torch.isfinite(x).all() & torch.isfinite(y).all() & torch.isfinite(stats).all()).item():
            raise ValueError(f"Non-finite residual or statistics at layer {layer}")
        diff = x - y
        materialized_stats = x.square().sum()
        expected_stats = y.square().sum()
        partial_sum = stats.float().sum()
        metrics = {
            "cosine": F.cosine_similarity(x, y, dim=0).item(),
            "relative_l2": (diff.norm() / y.norm()).item(),
            "peak_normalized_max_abs": (diff.abs().max() / y.abs().max()).item(),
            "stats_relative_error": ((partial_sum - expected_stats).abs() / expected_stats).item(),
            "stats_materialized_relative_error": (
                (partial_sum - materialized_stats).abs() / materialized_stats
            ).item(),
        }
        if (metrics["cosine"] <= 0.9999 or metrics["relative_l2"] > 0.015
                or metrics["peak_normalized_max_abs"] > 0.025 or metrics["stats_relative_error"] > 1e-3
                or metrics["stats_materialized_relative_error"] > 1e-3):
            raise ValueError(f"BF16 parity failed at layer {layer}: {metrics}")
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
    parser.add_argument("--artifact", type=Path, help="Use an existing standalone projection artifact")
    parser.add_argument("--activations", type=Path, help="Replay saved BF16 attention and hidden tensors")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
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
    artifact, selections = projection_artifact(args.out_dir, args.artifact)
    stream = torch.cuda.Stream()
    with torch.inference_mode(), torch.cuda.stream(stream):
        attention, hidden, packed, expected = load_inputs(args.activations)
        residual = hidden.clone()
        partial_stats = torch.full((LAYERS, math.prod(MESH)), float("nan"), device="cuda:0")
        layer_arguments = [
            (attention[i], packed[i], residual[i], residual[i], partial_stats[i])
            for i in range(LAYERS)
        ]
        runtime = load(artifact, device="cuda:0")

        def launch():
            for arguments, descriptors in zip(layer_arguments, layer_descriptors, strict=True):
                runtime._enqueue_external(arguments, dynamic_descriptors=descriptors)

        def reset():
            residual.copy_(hidden)

        try:
            runtime.prepare(*layer_arguments[0])
            # Keep each layer's descriptor table resident through graph replay.
            layer_descriptors = [
                runtime._materialize_dynamic_tensor_descriptors(arguments)
                for arguments in layer_arguments
            ]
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
        "numerics": "pass",
        **({"activation_seed": ACTIVATION_SEED} if args.activations is None else
           {"activations": str(args.activations.resolve())}),
        "artifact": str(artifact.resolve()),
        "selections": selections,
        "parity": report,
        "warmups_ms": warmups,
        "step_samples_ms": samples,
    }
    (args.out_dir / "runs.json").write_text(json.dumps(document, indent=2) + "\n")
    print(f"Median: {statistics.median(runs)} ms", flush=True)


if __name__ == "__main__":
    main()
