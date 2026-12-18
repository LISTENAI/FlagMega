#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Measure a compiled 16-layer SM90 decode front against the pinned SOTA inputs."""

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
from torch.nn import functional as F

from flagmega import ir, runtime
from flagmega.evaluator import PagedAttentionStateConfig, create_paged_attention_state
from flagmega.importer.models.llama3.importer import _parse_config, llama3_inverse_frequencies

BENCHMARK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCHMARK))
from sota_per_op_bench import (  # noqa: E402
    BOUNDARIES, FLUSH_BYTES, HAZY_REPO, POS_ID, STEPS, WARMUPS, reference_step, write_json,
)

CHECKPOINT = Path(os.getenv("FLAGMEGA_LLAMA_CHECKPOINT", "/root/models/Llama-3.2-1B-Instruct"))
LAYERS, HIDDEN, Q_HEADS, KV_HEADS, HEAD_DIM, LANES = 16, 2048, 32, 8, 64, 8
DEVICE = "cuda:0"
PLACEMENT = "yx=8x16/bb"
CONFIG = PagedAttentionStateConfig(LAYERS, KV_HEADS, HEAD_DIM, block_size=256, num_blocks=16, lanes=LANES)
LAYOUT = ("seq", "head", "dim")
BOUNDARY = BOUNDARIES["rms_qkv_rope_append"]


class DecodeFront(ir.Module):
    def forward(self):
        config = _parse_config(json.loads((CHECKPOINT / "config.json").read_text()))
        ops = ir.F
        i32 = ir.tensor_type("int32", ())
        boolean = ir.tensor_type("bool", ())
        bf16_row = ir.tensor_type("bfloat16", (1, HIDDEN))
        weight_shapes = tuple((heads * HEAD_DIM, HIDDEN) for heads in (Q_HEADS, KV_HEADS, KV_HEADS))
        weight_types = tuple(ir.tensor_type("bfloat16", shape) for shape in weight_shapes)
        norm_type = ir.tensor_type("bfloat16", (HIDDEN,))
        table_type = ir.tensor_type("float32", (1, 1, HEAD_DIM))
        ids = self.input("input_ids", ir.tensor_type("int32", (1,)))
        initial_state = state = self.input("state", CONFIG.ref_type)
        residuals = [self.input(f"residual_{layer}", bf16_row) for layer in range(1, LAYERS)]

        def weight(key, tensor_type):
            return self.weight(key, tensor_type, source="model.safetensors", key=key)

        embedding = ops.nn.embedding(
            ids, weight("model.embed_tokens.weight", ir.tensor_type("bfloat16", (config.vocab_size, HIDDEN))),
            name="embedding",
        )
        rotary = ops.nn.rotary_embedding(
            embedding, state, head_dim=HEAD_DIM, theta=config.rope_theta,
            inverse_frequencies=llama3_inverse_frequencies(config), name="rotary_embedding",
        )
        cosine, sine = (ops.tensors.get_item(rotary, i) for i in range(2))
        no_advance = ops.builtin.scalar_const(boolean, False)

        hidden = self.input("layer_hidden", bf16_row)
        layer_state = self.input("layer_state", CONFIG.ref_type)
        scale = self.input("layer_scale", norm_type)
        layer_weights = tuple(self.input(f"layer_{field}_weight", t)
                              for field, t in zip("qkv", weight_types, strict=True))
        layer_id = self.input("layer_id", i32)
        layer_cosine, layer_sine = (self.input(name, table_type) for name in ("layer_cos", "layer_sin"))
        none = ops.builtin.none()
        normalized = ops.nn.rms_norm(hidden, scale, epsilon=config.epsilon, weight_bias=0.0, name="input_rms_norm")
        qkv = ops.nn.qkv_parallel_linear(
            normalized, *(ops.tensors.permute(value, axes=(1, 0)) for value in layer_weights),
            *((none,) * 9), num_heads=Q_HEADS, num_kv_heads=KV_HEADS,
            output_data_type="bfloat16", name="projection",
        )
        query, key, value = (
            ops.tensors.reshape(ops.tensors.get_item(qkv, index), shape=(1, heads, HEAD_DIM))
            for index, heads in enumerate((Q_HEADS, KV_HEADS, KV_HEADS))
        )
        key = ops.tensors.pack(ops.nn.rope(key, layer_cosine, layer_sine), axes=(2,), lanes=(LANES,))
        key_state = ops.nn.update_paged_attention_kv_cache(
            key, layer_state, layer_id, no_advance, cache_kind="key", layout=LAYOUT,
        )
        value = ops.tensors.pack(value, axes=(2,), lanes=(LANES,))
        value_state = ops.nn.update_paged_attention_kv_cache(
            value, key_state, layer_id, no_advance, cache_kind="value", layout=LAYOUT,
        )
        query = ops.tensors.pack(ops.nn.rope(query, layer_cosine, layer_sine), axes=(2,), lanes=(LANES,))
        self.function(
            "qkv_layer", (hidden, layer_state, scale, *layer_weights, layer_id, layer_cosine, layer_sine),
            (query, value_state), attrs={"calling_convention": "device", "noinline": True, "reusable": True},
        )

        result_type = ir.TupleType((query.type, value_state.type))
        queries = []
        for layer, hidden in enumerate((embedding, *residuals)):
            prefix = f"model.layers.{layer}."
            weights = tuple(weight(prefix + f"self_attn.{field}_proj.weight", t)
                            for field, t in zip("qkv", weight_types, strict=True))
            result = ops.builtin.call(
                hidden, state, weight(prefix + "input_layernorm.weight", norm_type), *weights,
                ops.builtin.scalar_const(i32, layer), cosine, sine,
                callee="qkv_layer", result_type=result_type, effect=value_state.effect, name=f"qkv_{layer}",
            )
            queries.append(ops.tensors.get_item(result, 0))
            state = ops.tensors.get_item(result, 1)
        self.function("main", (ids, *residuals, initial_state), (embedding, *queries, state))


def cli(directory, name, *arguments):
    command = [sys.executable, "-m", "flagmega", *map(str, arguments), "--json"]
    result = subprocess.run(command, capture_output=True, text=True)
    (directory / f"{name}.log").write_text(shlex.join(command) + "\n" + result.stdout + result.stderr)
    if result.returncode:
        print(result.stdout + result.stderr, file=sys.stderr)
        raise SystemExit(result.returncode)
    return json.loads(result.stdout)


def build(directory):
    source = directory / "standalone-input.py"
    artifact = directory / "standalone-artifact"
    ir.emit_module(DecodeFront(
        dialect="high_level", stage="imported", entry="main",
        metadata={"mode": "decode-1", "tokens_per_call": 1},
    ).build(), source)
    cli(directory, "standalone-verify-ir", "verify", source,
        "--expect-stage", "imported", "--expect-dialect", "high_level")
    main_work = Path(os.getenv("MAIN_WORK", BENCHMARK.parent))
    cache = main_work / ".local/cache"
    integrity = cache / "integrity/checkpoint-integrity.json"
    reuse = ("--rdata-cache-dir", cache / "rdata-cache", "--checkpoint-integrity-report", integrity
             ) if integrity.is_file() else ()
    cli(directory, "standalone-compile", "compile", "--input", source, "--checkpoint", CHECKPOINT,
        "--mode", "decode-1", "--target", "nvidia-sm90", "--placement", PLACEMENT,
        "--codegen-backend", "triton", "--emit-executable", "--output", artifact, *reuse)
    cli(directory, "standalone-verify-artifact", "artifact", "verify", artifact)
    return artifact


def reference():
    # Reconstruct the pinned SOTA input from the checked-in prompt and greedy IDs.
    prompt = json.loads((BENCHMARK / "prompts.json").read_text())["prompt_ids"]
    greedy = json.loads((BENCHMARK / "reference_ppl.json").read_text())["hf_greedy_tokens"]
    ids = torch.tensor([prompt + greedy[: POS_ID + 1 - len(prompt)]], device=DEVICE)
    sys.path.insert(0, str(HAZY_REPO))
    from megakernels.demos.latency.scheduler import make_globals
    from megakernels.llama import LlamaForCausalLM
    from megakernels.model_types import BatchState, ExtraModelConfig

    model = LlamaForCausalLM.from_pretrained(
        str(CHECKPOINT), device=DEVICE, dtype=torch.bfloat16,
        extra_config=ExtraModelConfig(interleave_rope=True, max_len_override=256, max_batch_size=1),
    ).eval()
    model.model(BatchState(input_ids=ids[:, :POS_ID],
                           position_ids=torch.arange(POS_ID, device=DEVICE)[None, :]))
    token = ids[:, POS_ID].contiguous()
    embedding = F.embedding(token, model.model.embed_tokens.embed_tokens.weight)
    layers, _ = reference_step(make_globals(model), embedding)

    def split_halves(value):
        return value.reshape(-1, HEAD_DIM // 2, 2).transpose(1, 2).reshape(-1, HEAD_DIM)

    expected = {"embedding": embedding}
    for layer, data in enumerate(layers):
        expected.update({
            f"{layer}/Q": split_halves(data.query),
            f"{layer}/K": split_halves(data.key),
            f"{layer}/V": data.value,
        })
    return token.to(torch.int32), tuple(data.hidden.reshape(1, HIDDEN).clone() for data in layers[1:]), expected, ids


def prepare(module, token, residuals):
    state = create_paged_attention_state(CONFIG, device=DEVICE)
    page = 3
    state.block_table[0, 0] = page
    state.block_table[0, page] = 0
    state.seq_lens.fill_(POS_ID)
    cache_row = state.kv_caches[page, :, :, POS_ID]
    cache_row.fill_(float("nan"))
    state_buffers = (state.kv_caches, state.query_start_loc, state.seq_lens, state.slot_mapping, state.block_table)
    embedding = torch.full((1, HIDDEN), float("nan"), dtype=torch.bfloat16, device=DEVICE)
    queries = torch.full((LAYERS, 1, Q_HEADS, HEAD_DIM // LANES, LANES), float("nan"),
                         dtype=torch.bfloat16, device=DEVICE)
    binding = module.buffer_plan.function_map[module.ir_module.entry]
    buffers = {}
    for (_, names), tensor in zip(binding.parameters[:-1], (token, *residuals), strict=True):
        (name,) = names
        buffers[name] = tensor
    buffers.update(zip(binding.parameters[-1][1], state_buffers, strict=True))
    for (_, names), tensor in zip(binding.outputs[:-1], (embedding, *queries.unbind()), strict=True):
        (name,) = names
        buffers[name] = tensor
    arguments = tuple(buffers[str(argument["buffer"])] for argument in module.external_arguments)
    module.prepare(*arguments)
    actual = {"embedding": embedding}
    for layer in range(LAYERS):
        actual.update({f"{layer}/Q": queries[layer], f"{layer}/K": cache_row[layer, 0],
                       f"{layer}/V": cache_row[layer, 1]})
    return arguments, actual


def parity(actual, expected):
    report = {}
    for name, truth in expected.items():
        a, b = actual[name].flatten().float(), truth.flatten().float()
        delta = a - b
        report[name] = {
            "finite": bool(torch.isfinite(a).all() & torch.isfinite(b).all()),
            "cosine": F.cosine_similarity(a, b, dim=0).item(),
            "relative_l2": (delta.norm() / b.norm()).item(),
            "peak_normalized_max_abs": (delta.abs().max() / b.abs().max()).item(),
        }
    return report


def measure(launch, stream, runs):
    flush = torch.zeros(FLUSH_BYTES, dtype=torch.uint8, device=DEVICE)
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

    warmups = [sample() for _ in range(WARMUPS)]
    samples = []
    for run in range(runs):
        samples.append([sample() for _ in range(STEPS)])
        print(f"Run {run + 1}: {statistics.mean(samples[-1])!r} ms", flush=True)
    return warmups, samples


def environment():
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "NVIDIA H800":
        raise RuntimeError("Expected a single leased NVIDIA H800")
    uuid = f"GPU-{torch.cuda.get_device_properties(0).uuid}"
    driver, graphics, memory = subprocess.check_output(
        ["nvidia-smi", "-i", uuid, "--query-gpu=driver_version,clocks.applications.graphics,clocks.applications.memory",
         "--format=csv,noheader,nounits"], text=True,
    ).strip().split(", ")
    import triton

    flagtree = subprocess.check_output(
        ["git", "-C", str(Path(triton.__file__).resolve().parent), "rev-parse", "HEAD"], text=True,
    ).strip()
    return {"gpu": "NVIDIA H800", "gpu_uuid": uuid, "driver": driver, "torch": str(torch.__version__),
            "flagtree": flagtree, "application_graphics_clock_mhz": graphics,
            "application_memory_clock_mhz": memory}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, help="Use a trusted standalone artifact for repeated timing")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    env = environment()
    artifact = args.artifact.resolve() if args.artifact else build(out_dir)
    if args.artifact:
        cli(out_dir, "standalone-verify-artifact", "artifact", "verify", artifact)
    module = runtime.load(artifact, device=DEVICE)
    stream = torch.cuda.Stream(device=DEVICE)
    stream.wait_stream(torch.cuda.current_stream(DEVICE))
    try:
        with torch.inference_mode(), torch.cuda.stream(stream):
            token, residuals, expected, ids = reference()
            arguments, actual = prepare(module, token, residuals)
            module.run_into(*arguments)
            report = parity(actual, expected)
            write_json(out_dir / "standalone-parity.json", report)
            for name, metrics in report.items():
                if (not metrics["finite"] or metrics["cosine"] <= 0.9999 or metrics["relative_l2"] > 0.015
                        or metrics["peak_normalized_max_abs"] > 0.025):
                    raise RuntimeError(f"{name} failed BF16 parity: {metrics}")
            print("Embedding and all 16 Q/K/V rows passed BF16 parity.", flush=True)
            warmups, samples = measure(lambda: module.run_into(*arguments), stream, args.runs)
        runs = [statistics.mean(group) for group in samples]
        write_json(out_dir / "runs.json", {
            "command": shlex.join(sys.orig_argv), "argv": sys.orig_argv, "runs": runs, "runs_ms": runs, "unit": "ms",
            "boundary": BOUNDARY, "environment": env, "context_token_ids": ids.flatten().tolist(),
            "warmups_ms": warmups, "step_samples_ms": samples,
        })
    finally:
        module.close()


if __name__ == "__main__":
    main()
