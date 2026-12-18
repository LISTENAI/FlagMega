#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Benchmark FlagMega's 16-layer Llama-3.2-1B decode attention on one H800."""

import argparse
import json
import math
from pathlib import Path
import shlex
import statistics
import subprocess
import sys

import torch

from flagmega import ir as fm
from flagmega.evaluator import PagedAttentionStateConfig, create_paged_attention_state
from flagmega.runtime import load

LAYERS, QUERY_HEADS, KV_HEADS, HEAD_DIM, LANES = 16, 32, 8, 64, 8
POS_ID = 159
SEQ_LEN = POS_ID + 1
SCALE = HEAD_DIM**-0.5
CONFIG = PagedAttentionStateConfig(LAYERS, KV_HEADS, HEAD_DIM, block_size=256, num_blocks=16, lanes=LANES)
TARGET = "nvidia-sm90"
PLACEMENT = "yx=8x16/bb"
DEVICE = "cuda:0"
BOUNDARY = (
    "16-layer Llama-3.2-1B batch-1 BF16 GQA decode attention "
    "(32Q/8KV, head_dim=64, seq_len=160) on Hazy's pinned latency schedule "
    "(single-partition PartialAttention, skip_attn_reduction=True), cold-L2 "
    "(128MB flush untimed), mean of 20 CUDA-event kernel-only launches per run on 1x NVIDIA H800"
)


class DecodeAttention(fm.Module):
    def forward(self):
        query_type = fm.tensor_type(
            fm.vector_type("bfloat16", (LANES,)), (1, QUERY_HEADS, HEAD_DIM // LANES),
        )
        queries = [self.input(f"query_{layer}", query_type) for layer in range(LAYERS)]
        state = self.input("state", CONFIG.ref_type)
        outputs = []
        for layer, query in enumerate(queries):
            layer_id = fm.F.builtin.scalar_const(fm.tensor_type("int32", ()), layer)
            outputs.append(fm.F.nn.paged_attention(
                query, state, layer_id, scale=SCALE, layout=("seq", "head", "dim"),
                hidden_size=QUERY_HEADS * HEAD_DIM, name=f"attention_{layer}",
            ))
        self.function("main", (*queries, state), outputs)


def cli(*args):
    command = [sys.executable, "-m", "flagmega", *map(str, args), "--json"]
    print(shlex.join(command), flush=True)
    status = subprocess.run(command).returncode
    if status:
        raise SystemExit(status)


def build(directory):
    source = directory / "packed_attention.py"
    decomposed = directory / "decomposed_attention.py"
    artifact = directory / "attention_artifact"
    fm.emit_module(DecodeAttention(
        dialect="high_level", stage="stats_threaded", entry="main",
        metadata={"mode": "decode-1", "tokens_per_call": 1},
    ).build(), source)
    cli("verify", source, "--expect-stage", "stats_threaded", "--expect-dialect", "high_level")
    cli("stage", "decompose-paged-attention", "--input", source, "--target", TARGET, "--output", decomposed)
    cli("verify", decomposed, "--expect-stage", "attention_decomposed", "--expect-dialect", "high_level")
    cli("compile", "--input", decomposed, "--target", TARGET, "--placement", PLACEMENT,
        "--codegen-backend", "triton", "--emit-executable", "--output", artifact, "--dump-stages", "none")
    return artifact


def prepare(runtime):
    generator = torch.Generator(device=DEVICE).manual_seed(313)

    def random(*shape):
        return torch.randn(shape, generator=generator, device=DEVICE, dtype=torch.bfloat16)

    queries = random(LAYERS, 1, QUERY_HEADS, HEAD_DIM // LANES, LANES)
    cache_data = random(LAYERS, 2, SEQ_LEN, KV_HEADS, HEAD_DIM)
    state = create_paged_attention_state(CONFIG, device=DEVICE)
    page = 3
    state.block_table[0, 0] = page
    state.block_table[0, page] = 0
    state.slot_mapping.fill_(POS_ID)
    state.seq_lens.fill_(SEQ_LEN)
    state.kv_caches[page, :, :, :SEQ_LEN].copy_(cache_data.reshape(
        LAYERS, 2, SEQ_LEN, KV_HEADS, HEAD_DIM // LANES, LANES,
    ))

    outputs = torch.full_like(queries, float("nan"))
    binding = runtime.buffer_plan.function_map[runtime.ir_module.entry]
    state_buffers = (state.kv_caches, state.query_start_loc, state.seq_lens, state.slot_mapping, state.block_table)
    buffers = {}
    for (_, names), query in zip(binding.parameters[:-1], queries.unbind(), strict=True):
        (name,) = names
        buffers[name] = query
    buffers.update(zip(binding.parameters[-1][1], state_buffers, strict=True))
    for (_, names), output in zip(binding.outputs, outputs.unbind(), strict=True):
        (name,) = names
        buffers[name] = output
    args = [buffers[str(argument["buffer"])] for argument in runtime.external_arguments]
    runtime.prepare(*args)
    return args, outputs, queries, cache_data


def check(outputs, queries, cache_data):
    torch.set_float32_matmul_precision("highest")
    query = queries.reshape(LAYERS, KV_HEADS, QUERY_HEADS // KV_HEADS, HEAD_DIM).float()
    key, value = cache_data.unbind(dim=1)
    key = key.permute(0, 2, 3, 1).float()
    value = value.permute(0, 2, 1, 3).float()
    reference = (((query @ key) * SCALE).softmax(dim=-1) @ value).flatten(start_dim=1)
    actual = outputs.flatten(start_dim=1).float()
    difference = actual - reference
    cosine = torch.nn.functional.cosine_similarity(actual, reference, dim=1)
    relative_l2 = difference.norm(dim=1) / reference.norm(dim=1)
    peak_error = difference.abs().amax(dim=1) / reference.abs().amax(dim=1)
    metrics = [
        {"layer": layer, "cosine": cos, "relative_l2": rel, "peak_normalized_max_abs": peak}
        for layer, (cos, rel, peak) in enumerate(zip(
            cosine.tolist(), relative_l2.tolist(), peak_error.tolist(), strict=True,
        ))
    ]
    if not bool(actual.isfinite().all()) or not all(
        row["cosine"] > 0.9999 and row["relative_l2"] <= 0.015 and row["peak_normalized_max_abs"] <= 0.025
        for row in metrics
    ):
        raise RuntimeError(f"Attention numerical parity failed: {metrics}")
    return metrics


def environment():
    gpu = torch.cuda.get_device_name(DEVICE)
    if "H800" not in gpu:
        raise RuntimeError(f"The H800 timing schedule requires an H800, got {gpu}")
    driver = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader",
         "-i", f"GPU-{torch.cuda.get_device_properties(DEVICE).uuid}"],
        text=True,
    ).strip()
    import triton
    source = Path(triton.__file__).resolve().parent
    flagtree = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True,
    ).strip()
    return {"gpu": "NVIDIA H800", "driver": driver, "torch": str(torch.__version__), "flagtree": flagtree}


def measure(runtime, arguments, stream, runs, report, path):
    graph = torch.cuda.CUDAGraph()
    flush = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=DEVICE)
    stream.synchronize()
    with torch.cuda.graph(graph, stream=stream):
        runtime.run_into(*arguments)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    def step():
        flush.add_(1)
        start.record(stream)
        graph.replay()
        end.record(stream)
        end.synchronize()
        return start.elapsed_time(end)

    report["warmups_ms"] = [step() for _ in range(5)]
    report["step_samples_ms"] = []
    for run in range(runs):
        samples = [step() for _ in range(20)]
        if not all(math.isfinite(sample) and sample > 0.0 for sample in samples):
            raise RuntimeError(f"Invalid CUDA event samples: {samples}")
        mean = statistics.mean(samples)
        report["step_samples_ms"].append(samples)
        report["runs"].append(mean)
        report["runs_ms"].append(mean)
        path.write_text(json.dumps(report, indent=2) + "\n")
        print(f"Run {run + 1}: {mean!r} ms", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--artifact", type=Path, help="Load a trusted attention artifact instead of compiling one")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")

    directory = args.out_dir.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    artifact = args.artifact.resolve() if args.artifact else build(directory)
    cli("artifact", "verify", artifact)
    report = {
        "command": shlex.join(sys.orig_argv),
        "runs": [],
        "runs_ms": [],
        "unit": "ms",
        "boundary": BOUNDARY,
        "environment": environment(),
    }
    runtime = load(artifact, device=DEVICE)
    stream = torch.cuda.Stream(device=DEVICE)
    stream.wait_stream(torch.cuda.current_stream(DEVICE))
    with torch.cuda.stream(stream):
        arguments, outputs, queries, cache_data = prepare(runtime)
        runtime.run_into(*arguments)
        report["numerics"] = check(outputs, queries, cache_data)
        print("All 16 layers passed the FP32 numerical parity gate.", flush=True)
        measure(runtime, arguments, stream, args.runs, report, directory / "runs.json")


if __name__ == "__main__":
    main()
