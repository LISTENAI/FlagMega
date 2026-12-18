#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Cold-L2 Phase S1 operator benchmarks for the pinned Hazy Llama 1B VM."""

import argparse
import hashlib
import json
import math
import os
import shlex
import statistics
import subprocess
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import torch
import torch.nn.functional as F
from benchmark_sota import (
    CHECKPOINT,
    HAZY_COMMIT,
    HAZY_REPO,
    ISL,
    command_output,
    gpu_environment,
    prompt_ids,
    write_json,
)
from torch import Tensor

POS_ID = 159
SEQ_LEN = POS_ID + 1
WARMUPS = 5
STEPS = 20
FLUSH_BYTES = 128 * 1024 * 1024
SUFFIX = (
    ", cold-L2 (128MB flush untimed), mean of 20 CUDA-event kernel-only "
    "launches per run on 1x NVIDIA H800"
)
BOUNDARIES = {
    "rms_qkv_rope_append": (
        "16-layer Llama-3.2-1B batch-1 BF16 fused embed + input RMSNorm + QKV GEMV "
        "(2048->2048+512+512) + RoPE + paged/contiguous KV append at pos_id=159"
    )
    + SUFFIX,
    "paged_attention_decode": (
        "16-layer Llama-3.2-1B batch-1 BF16 GQA decode attention "
        "(32Q/8KV, head_dim=64, seq_len=160) on Hazy's pinned latency schedule "
        "(single-partition PartialAttention, skip_attn_reduction=True)"
    )
    + SUFFIX,
    "o_proj_residual_norm_stats": (
        "16-layer Llama-3.2-1B batch-1 BF16 O-projection GEMV (2048->2048) + residual add"
    )
    + SUFFIX,
    "rms_mlp_gate_up_silu": (
        "16-layer Llama-3.2-1B batch-1 BF16 fused post-attn RMSNorm + gate/up GEMV "
        "(2048->2x8192) + SiLU-mul"
    )
    + SUFFIX,
    "down_proj_residual_norm_stats": (
        "16-layer Llama-3.2-1B batch-1 BF16 MLP down-projection GEMV (8192->2048) "
        "+ residual add"
    )
    + SUFFIX,
    "rms_lm_head_greedy": (
        "1x Llama-3.2-1B batch-1 BF16 fused final RMSNorm + tied LM-head GEMV "
        "(2048->128256) + greedy argmax"
    )
    + SUFFIX,
}
QKV, ATTENTION, O_PROJ, UP_GATE, DOWN, HEAD = BOUNDARIES
OPCODES = {
    QKV: (1,),
    ATTENTION: (2,),
    O_PROJ: (4,),
    UP_GATE: (5,),
    DOWN: (6,),
    HEAD: (7,),
}
NOTES = {
    QKV: "One embedding lookup supplies layer 0. Layers 1–15 use their staged residual inputs.",
    ATTENTION: (
        "Hazy's pinned latency schedule issues eight PartialAttention instructions per layer "
        "at pos_id=159 (32Q/8KV, head_dim=64, seq_len=160). Each uses num_partials=1, "
        "partial_idx=0, and writes BF16 attention output directly with skip_attn_reduction=True."
    ),
    O_PROJ: "Pinned Hazy adds the BF16 projection through TMA. The explicit timing boundary ends at the residual.",
    DOWN: "Pinned Hazy uses four BF16 TMA residual adds per output tile. The explicit timing boundary ends at the residual.",
    HEAD: "Pinned Hazy writes BF16 logits. PyTorch greedy argmax uses those logits inside the timed graph.",
}
FILE = "examples/01-llama3.2-1b/nvidia-h800-bf16/benchmark/sota_per_op_bench.py"


def build_environment():
    commit = command_output("git", "-C", str(HAZY_REPO), "rev-parse", "HEAD")
    if commit != HAZY_COMMIT:
        raise RuntimeError(f"Expected Hazy {HAZY_COMMIT}, found {commit}")
    kittens = HAZY_REPO / "ThunderKittens"
    expected_kittens = command_output(
        "git", "-C", str(HAZY_REPO), "rev-parse", "HEAD:ThunderKittens"
    )
    if (
        command_output("git", "-C", str(kittens), "rev-parse", "HEAD")
        != expected_kittens
    ):
        raise RuntimeError("ThunderKittens checkout differs from the pinned gitlink")
    subprocess.run(
        [
            "git",
            "-C",
            str(HAZY_REPO),
            "diff",
            "--quiet",
            "HEAD",
            "--",
            "megakernels",
            "include",
            "demos/low-latency-llama",
            "ThunderKittens",
            ":(exclude)demos/low-latency-llama/Makefile",
        ],
        check=True,
    )
    subprocess.run(["git", "-C", str(kittens), "diff", "--quiet", "HEAD"], check=True)
    env = gpu_environment(torch)
    if torch.cuda.get_device_properties(0).multi_processor_count != 132:
        raise RuntimeError("The pinned Hopper VM expects 132 SMs")
    env.update(hazy_commit=commit, thunderkittens_commit=expected_kittens)
    return env


def verify_extension(demo, env):
    extension = Path(sys.modules["mk_llama"].__file__).resolve()
    if extension.parent != demo:
        raise RuntimeError(f"Expected the pinned demo's extension, found {extension}")
    with extension.open("rb") as binary:
        digest = hashlib.file_digest(binary, "sha256").hexdigest()
    sass = command_output(
        "/usr/local/cuda/bin/cuobjdump", "--dump-sass", str(extension)
    )
    clock_registers = ("SR_CLOCK", "SR_GLOBALTIMER")
    if "arch = sm_90a" not in sass or any(
        register in sass for register in clock_registers
    ):
        raise RuntimeError("Expected sm_90a SASS without device clock instrumentation")
    env.update(
        extension=str(extension),
        extension_sha256=digest,
        build="existing Hazy demo extension, GPU=H100, Python 3.12, sm_90a",
        device_clock_instrumentation=False,
    )


def prepare_context(model, schedule, interpreter):
    """Reproduce the E2E prompt and its first 128 greedy tokens, then prefill 159 IDs."""
    from megakernels.generators import MK_Generator
    from megakernels.model_types import BatchState
    from megakernels.scheduler import assign_to_sms, tensorize_instructions
    from transformers import AutoTokenizer

    def prefill(ids):
        positions = torch.arange(ids.shape[1], device=ids.device).unsqueeze(0)
        return model.model(
            BatchState(input_ids=ids, position_ids=positions)
        ).hidden_states

    prompt = prompt_ids(
        AutoTokenizer.from_pretrained(CHECKPOINT, local_files_only=True)
    )
    ids = torch.empty((1, SEQ_LEN), dtype=torch.long, device=model.device)
    ids[:, :ISL] = torch.tensor(prompt, device=model.device)
    full_globs = schedule.globs
    tensorize_instructions(full_globs, assign_to_sms("rr", schedule=schedule))
    generator = MK_Generator(model, interpreter, schedule)
    last = prefill(ids[:, :ISL])[:, -1]
    ids[:, ISL] = model.lm_head.lm_head(model.lm_head.input_norm(last)).argmax(dim=-1)
    for pos in range(ISL, POS_ID):
        ids[:, pos + 1] = generator.run(ids[:, pos : pos + 1], pos)
    for cache in model.stacked_kv_cache:
        cache.zero_()
    prefill(ids[:, :POS_ID])
    full_globs.instructions = full_globs.timings = None
    full_globs.pos_id = POS_ID
    return ids


def rms(x, scale, eps):
    # Hopper's fused RMS path retains FP32 activations through the matvec.
    x = x.float()
    return x * torch.rsqrt(x.square().mean() + eps) * scale.float()


def matvec(x, weight):
    return F.linear(x.float(), weight.float())


def rope(x, cos, sin):
    pairs = x.unflatten(-1, (-1, 2))
    rotated = torch.stack((-pairs[..., 1], pairs[..., 0]), dim=-1).flatten(-2)
    return (x * cos + rotated * sin).bfloat16()


@dataclass
class LayerState:
    hidden: Tensor
    query: Tensor
    key: Tensor
    value: Tensor
    attn: Tensor
    after_attn: Tensor
    silu: Tensor
    after_down: Tensor


def reference_step(globs, embed):
    """Unsplit PyTorch reference with BF16 operands and explicit FP32 arithmetic."""
    cos, sin = globs.rope_cos[POS_ID], globs.rope_sin[POS_ID]
    hidden = embed.flatten()
    layers = []
    for layer in range(globs.num_hidden_layers):
        norm = rms(hidden, globs.attn_ln_weights[layer], globs.rms_norm_eps)
        qkv = matvec(norm, globs.qkv_proj_weights[layer])
        q, k, v = qkv.split((globs.hidden_size, 512, 512))
        q = rope(q.view(-1, globs.head_dim), cos, sin)
        k = rope(k.view(-1, globs.head_dim), cos, sin)
        v = v.view_as(k).bfloat16()

        globs.k_cache[layer, 0, POS_ID].copy_(k)
        globs.v_cache[layer, 0, POS_ID].copy_(v)
        repeat = globs.num_attention_heads // globs.num_kv_heads
        keys, values = (
            cache[layer, 0, :SEQ_LEN]
            .transpose(0, 1)
            .repeat_interleave(repeat, dim=0)
            .float()
            for cache in (globs.k_cache, globs.v_cache)
        )
        scores = torch.bmm(q.float().unsqueeze(1), keys.transpose(1, 2))
        probs = (scores * globs.attn_scale).softmax(dim=-1)
        attn = torch.bmm(probs, values).flatten().bfloat16()

        after_attn = matvec(attn, globs.o_proj_weights[layer]).bfloat16() + hidden
        norm = rms(after_attn, globs.mlp_ln_weights[layer], globs.rms_norm_eps)
        gate = matvec(norm, globs.gate_proj_weights[layer])
        up = matvec(norm, globs.up_proj_weights[layer])
        silu = (F.silu(gate) * up).bfloat16()
        after_down = (
            matvec(silu, globs.down_proj_weights[layer]) + after_attn.float()
        ).bfloat16()
        layers.append(LayerState(hidden, q, k, v, attn, after_attn, silu, after_down))
        hidden = after_down

    logits = matvec(
        rms(hidden, globs.lm_head_norm_weights, globs.rms_norm_eps),
        globs.lm_head_weights,
    )
    return layers, logits.bfloat16()


def initial_barriers(kernel, base):
    """External CUDA wait thresholds indexed by zero-based opcode slots."""
    barriers = torch.zeros_like(base.barriers)
    if kernel == QKV:
        # Layer zero enters directly. Each later layer waits on 4 x 128 down tiles.
        barriers[:-1, 5, 0] = 512
    elif kernel == ATTENTION:
        # Each Q, K and V head has four 16-wide QKV producers.
        barriers[:, 0, :] = 4
    elif kernel == O_PROJ:
        barriers[:, 2, 0] = 32  # completed Q heads
    elif kernel == UP_GATE:
        barriers[:, 3, 0] = 128  # output projection tiles
    elif kernel == DOWN:
        barriers[:, 4, :4] = 128  # gate/up tiles in each input slice
    else:
        barriers[-1, 5, 0] = 512
    return barriers


@dataclass
class Unit:
    kernel: str
    calls: list
    barriers: Tensor
    initial_barriers: Tensor
    checks: list
    residual: tuple[Tensor, Tensor] | None = None
    embedding: tuple[Tensor, Tensor, Tensor] | None = None
    token: Tensor | None = None

    def reset(self):
        self.barriers.copy_(self.initial_barriers)
        if self.residual is not None:
            dst, src = self.residual
            dst.copy_(src)

    def launch(self, interpreter):
        if self.embedding is not None:
            weight, ids, dst = self.embedding
            torch.index_select(weight, 0, ids, out=dst)
        for globs in self.calls:
            interpreter.interpret(globs)
        if self.token is not None:
            torch.argmax(self.calls[0].logits, dim=-1, out=self.token)


def make_unit(kernel, schedule, layers, logits, weight, ids, append_cache):
    from megakernels.demos.latency.instructions import PartialAttention
    from megakernels.scheduler import assign_to_sms, tensorize_instructions

    base = schedule.globs
    # The pinned ABI's activation descriptors have a single token and no layer
    # axis. Keep independent destinations and launch the VM per layer.
    count = 1 if kernel == HEAD else len(layers)
    start_barriers = initial_barriers(kernel, base)
    seeds = torch.zeros(
        (count, *start_barriers.shape), dtype=torch.int32, device=base.device
    )
    if kernel == HEAD:
        seeds[0].copy_(start_barriers)
    else:
        for layer in range(count):
            if kernel == QKV:
                if layer > 0:
                    seeds[layer, layer - 1].copy_(start_barriers[layer - 1])
            else:
                seeds[layer, layer].copy_(start_barriers[layer])
    unit = Unit(kernel, [], torch.empty_like(seeds), seeds, [])
    if kernel in (O_PROJ, DOWN):
        source = torch.stack(
            [state.hidden if kernel == O_PROJ else state.after_attn for state in layers]
        )
        unit.residual = (torch.empty_like(source), source)

    by_layer = [[] for _ in range(count)]
    for ins in schedule.get_linear_instructions():
        if ins.opcode() in OPCODES[kernel]:
            by_layer[0 if kernel == HEAD else ins.layer_idx].append(ins)

    for layer, instructions in enumerate(by_layer):
        state = layers[layer]
        globs = replace(base, barriers=unit.barriers[layer])
        if kernel == QKV:
            globs.k_cache, globs.v_cache = append_cache
            globs.hidden_states = state.hidden.clone()
            globs.post_ln_rope_q = torch.full_like(base.post_ln_rope_q, float("nan"))
            if layer == 0:
                unit.embedding = (weight, ids, globs.hidden_states.unsqueeze(0))
                unit.checks.append(("embedding", globs.hidden_states, state.hidden))
            unit.checks.extend(
                [
                    (
                        f"{layer}/Q",
                        globs.post_ln_rope_q.view_as(state.query),
                        state.query,
                    ),
                    (f"{layer}/K", globs.k_cache[layer, 0, POS_ID], state.key),
                    (f"{layer}/V", globs.v_cache[layer, 0, POS_ID], state.value),
                ]
            )
        elif kernel == ATTENTION:
            if (
                not globs.skip_attn_reduction
                or len(instructions) != 8
                or not all(
                    isinstance(ins, PartialAttention)
                    and ins.num_partials == 1
                    and ins.partial_idx == 0
                    for ins in instructions
                )
                or {ins.kv_head_idx for ins in instructions} != set(range(8))
            ):
                raise RuntimeError(f"Unexpected Hazy latency attention schedule at layer {layer}")
            globs.post_ln_rope_q = state.query.flatten()
            globs.attn_out = torch.full_like(base.attn_out, float("nan"))
            unit.checks.append((f"{layer}/attention", globs.attn_out, state.attn))
        elif kernel == O_PROJ:
            globs.attn_out = state.attn
            globs.hidden_states = unit.residual[0][layer]
            unit.checks.append(
                (f"{layer}/residual", globs.hidden_states, state.after_attn)
            )
        elif kernel == UP_GATE:
            globs.hidden_states = state.after_attn
            globs.silu_out = torch.full_like(base.silu_out, float("nan"))
            unit.checks.append((f"{layer}/SiLU", globs.silu_out, state.silu))
        elif kernel == DOWN:
            globs.silu_out = state.silu
            globs.hidden_states = unit.residual[0][layer]
            unit.checks.append(
                (f"{layer}/residual", globs.hidden_states, state.after_down)
            )
        else:
            globs.hidden_states = layers[-1].after_down
            globs.logits = torch.full_like(base.logits, float("nan"))
            unit.token = torch.empty((), dtype=torch.long, device=base.device)
            unit.checks.append(("logits", globs.logits, logits))

        if {ins.opcode() for ins in instructions} != set(OPCODES[kernel]):
            raise RuntimeError(f"Missing opcode in {kernel} launch {layer}")
        queues = assign_to_sms(
            "rr", instructions=instructions, sm_count=base.sm_count()
        )
        tensorize_instructions(globs, queues)
        unit.calls.append(globs)

    return unit


def parity(unit, interpreter):
    unit.reset()
    unit.launch(interpreter)
    if unit.kernel == ATTENTION:
        for layer, globs in enumerate(unit.calls):
            # The skip storer signals OPCODE_AttentionReduction - 1 at index 0
            # once per Q head after the direct BF16 stores complete.
            completed_heads = globs.barriers[layer, 2, 0].item()
            if completed_heads != 32:
                raise RuntimeError(
                    f"{unit.kernel} layer {layer} signaled {completed_heads} of 32 Q heads"
                )
    report = {}
    for name, actual, expected in unit.checks:
        x, y = actual.float().flatten(), expected.float().flatten()
        if not (torch.isfinite(x).all() & torch.isfinite(y).all()).item():
            raise RuntimeError(f"{unit.kernel} {name} has non-finite values")
        diff = x - y
        cosine = F.cosine_similarity(x, y, dim=0).item()
        relative_l2 = (diff.norm() / y.norm()).item()
        max_abs = diff.abs().max().item()
        # Peak-normalized error bounds isolated outliers even when cosine is high.
        peak_error = max_abs / y.abs().max().item()
        report[name] = {
            "cosine": cosine,
            "relative_l2": relative_l2,
            "max_abs": max_abs,
            "peak_normalized_max_abs": peak_error,
        }
        if cosine <= 0.9999 or relative_l2 > 0.015 or peak_error > 0.025:
            raise RuntimeError(
                f"{unit.kernel} {name} failed BF16 parity: {report[name]}"
            )

    if unit.token is not None:
        expected_token = unit.checks[0][2].argmax().item()
        if unit.token.item() != expected_token:
            raise RuntimeError(
                f"Expected greedy token {expected_token}, got {unit.token.item()}"
            )
        report["greedy_token"] = expected_token
    return report


def measure(unit, interpreter, stream, flush, runs, document, path):
    # Capture only the operation payload. The event interval sees every device
    # node and inter-kernel dependency without Python launch gaps.
    graph = torch.cuda.CUDAGraph()
    stream.synchronize()
    with torch.cuda.graph(graph, stream=stream):
        unit.launch(interpreter)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    def step():
        unit.reset()
        flush.add_(1)
        start.record(stream)
        graph.replay()
        end.record(stream)
        end.synchronize()
        return start.elapsed_time(end)

    document["warmups_ms"] = [step() for _ in range(WARMUPS)]
    write_json(path, document)
    for run in range(runs):
        samples = [step() for _ in range(STEPS)]
        if not all(math.isfinite(sample) and sample > 0 for sample in samples):
            raise RuntimeError(f"Invalid {unit.kernel} event times: {samples}")
        mean = statistics.mean(samples)
        document["step_samples_ms"].append(samples)
        document["runs"].append(mean)
        write_json(path, document)
        print(f"{unit.kernel} run {run + 1}: {mean!r} ms", flush=True)


def allocate_attempt(output):
    attempts = output / "attempts"
    attempts.mkdir(parents=True, exist_ok=True)
    for number in range(1, 1000):
        path = attempts / f"attempt_{number:03d}"
        try:
            path.mkdir()
        except FileExistsError:
            continue
        return path
    raise RuntimeError(f"No available attempt slots in {attempts}")


def benchmark(args, attempt, command):
    env = build_environment()
    sys.path.insert(0, str(HAZY_REPO))
    from megakernels.dispatch import make_mk_interpreter, make_schedule_builder
    from megakernels.llama import LlamaForCausalLM
    from megakernels.model_types import ExtraModelConfig

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    demo = HAZY_REPO / "demos" / "low-latency-llama"
    interpreter = make_mk_interpreter("latency", demo)
    verify_extension(demo, env)
    print(f"{attempt.name} {command}\n{env}", flush=True)

    stream = torch.cuda.Stream()
    with torch.inference_mode(), torch.cuda.stream(stream):
        model = LlamaForCausalLM.from_pretrained(
            CHECKPOINT,
            device="cuda:0",
            dtype=torch.bfloat16,
            extra_config=ExtraModelConfig(
                interleave_rope=True, max_len_override=16384, max_batch_size=1
            ),
        ).eval()
        if any(p.dtype != torch.bfloat16 for p in model.parameters()):
            raise RuntimeError("Expected BF16 checkpoint weights")
        schedule = make_schedule_builder("latency").build(model)
        globs = schedule.globs
        ids = prepare_context(model, schedule, interpreter)
        token = ids[:, POS_ID].contiguous()
        embedding_weight = model.model.embed_tokens.embed_tokens.weight
        if embedding_weight.data_ptr() != globs.lm_head_weights.data_ptr():
            raise RuntimeError("Expected tied embedding and LM-head weights")
        embed = F.embedding(token, embedding_weight)
        append_cache = tuple(cache.clone() for cache in (globs.k_cache, globs.v_cache))
        for cache in append_cache:
            cache[:, :, POS_ID].fill_(float("nan"))
        layers, logits = reference_step(globs, embed)
        units = [
            make_unit(
                kernel, schedule, layers, logits, embedding_weight, token, append_cache
            )
            for kernel in BOUNDARIES
        ]

        gates = {}
        numerical_report = {
            "command": command,
            "environment": env,
            "checkpoint": CHECKPOINT,
            "pos_id": POS_ID,
            "seq_len": SEQ_LEN,
            "context_token_ids": ids.flatten().tolist(),
            "status": "pending",
            "units": gates,
        }
        for unit in units:
            try:
                gates[unit.kernel] = parity(unit, interpreter)
            except (RuntimeError, AssertionError) as error:
                numerical_report.update(status="failed", error=str(error))
                write_json(attempt / "numerics.json", numerical_report)
                raise
            write_json(attempt / "numerics.json", numerical_report)
            print(
                f"PASS {unit.kernel} numerical parity ({len(unit.checks)} tensors)",
                flush=True,
            )
        numerical_report["status"] = "pass"
        write_json(attempt / "numerics.json", numerical_report)

        flush = torch.zeros(FLUSH_BYTES, dtype=torch.uint8, device=globs.device)
        documents = {}
        for unit in units:
            runs = []
            document = {
                "command": command,
                "kernel": unit.kernel,
                "runs": runs,
                "runs_ms": runs,
                "unit": "ms",
                "boundary": BOUNDARIES[unit.kernel],
                "environment": env,
                "step_samples_ms": [],
                "vm_launches_per_step": len(unit.calls),
            }
            measure(
                unit,
                interpreter,
                stream,
                flush,
                args.runs,
                document,
                attempt / f"runs_{unit.kernel}.json",
            )
            documents[unit.kernel] = document

    return env, documents, numerical_report


def publish(args, attempt, command, env, documents, numerical_report):
    totals = [
        sum(run)
        for run in zip(*(doc["runs"] for doc in documents.values()), strict=True)
    ]
    total_doc = {
        "command": command,
        "runs": totals,
        "runs_ms": totals,
        "unit": "ms",
        "environment": env,
    }
    job = os.environ.get("FLAGMEGA_JOB_ID", args.out_dir.name)
    summary = []
    for kernel, doc in documents.items():
        summary.append(
            {
                "id": f"sota-{kernel}-g001",
                "kind": "sota_per_op",
                "kernel": kernel,
                "metric": "latency_ms",
                "unit": "ms",
                "direction": "lower",
                "statistic": "median",
                "boundary": doc["boundary"],
                "hardware": env["gpu"],
                "software": "hazy-megakernels@7309cec8",
                "status": "verified",
                "runs": doc["runs"],
                "value": statistics.median(doc["runs"]),
                "job": job,
                "runs_document": f"runs_{kernel}.json",
                "note": (
                    f"{doc['vm_launches_per_step']} isolated VM launch(es) per CUDA graph. "
                    "Inputs and external barriers are staged before each 128 MiB flush. "
                    + NOTES.get(kernel, "")
                ).strip(),
            }
        )
    medians = {entry["kernel"]: entry["value"] for entry in summary}
    median_total = statistics.median(totals)
    sum_of_medians = sum(medians.values())
    result = {
        "status": "succeeded",
        "numerics": "pass",
        "runs_file": "runs.json",
        "artifact": None,
        "files": [FILE],
        "summary": (
            f"Per-operator medians in ms {medians}. Median of the per-run sums "
            f"{median_total!r} ms. Sum of medians {sum_of_medians!r} ms."
        ),
        "notes": (
            f"Each operator median uses {args.runs} runs, each averaging {STEPS} CUDA-event "
            "samples after untimed 128 MiB L2 flushes. The timings include the launch and "
            "dispatch overhead of each operator's isolated CUDA graph. "
            + NOTES[ATTENTION]
        ),
        "timing_attempt": str(attempt.relative_to(args.out_dir)),
    }
    output_docs = {
        **{f"runs_{kernel}.json": doc for kernel, doc in documents.items()},
        "numerics.json": numerical_report,
        "runs.json": total_doc,
        "sota_per_op_summary.json": summary,
        "result.json": result,
    }
    for name, document in output_docs.items():
        write_json(attempt / name, document)
    for name, document in output_docs.items():
        write_json(args.out_dir / name, document)
    print(result["summary"], flush=True)
    print(result["notes"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.runs < 2:
        parser.error("--runs must be at least 2")
    attempt = allocate_attempt(args.out_dir)
    command = shlex.join([sys.executable, *sys.argv])
    write_json(attempt / "command.json", {"command": command})
    try:
        env, documents, numerical_report = benchmark(args, attempt, command)
        publish(args, attempt, command, env, documents, numerical_report)
    except Exception as error:
        gate_path = attempt / "numerics.json"
        gate = json.loads(gate_path.read_text()) if gate_path.is_file() else {}
        numerics = {"pass": "pass", "failed": "fail"}.get(gate.get("status"), "pending")
        failure = {
            "command": command,
            "status": "failed",
            "numerics": numerics,
            "runs_file": None,
            "artifact": None,
            "files": [FILE],
            "summary": str(error),
            "notes": "See the attempt directory for the numerical gate and any completed measurements.",
            "timing_attempt": str(attempt.relative_to(args.out_dir)),
            "error": repr(error),
        }
        write_json(attempt / "failure.json", failure)
        write_json(attempt / "result.json", failure)
        if not (args.out_dir / "runs.json").exists():
            write_json(args.out_dir / "result.json", failure)
        raise


if __name__ == "__main__":
    main()
