# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Validate SM120 DFlash2 against PyTorch Q8_0 and BF16, then time CUDA graph replay."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
import triton
from safetensors import safe_open
from triton.runtime.jit import JITFunction

from flagmega.runtime.programs.dflash2_drafter import (
    CAPACITY,
    HIDDEN,
    MASK_ID,
    TAP_LAYERS,
    WINDOW,
    DFlash2DrafterRuntime,
)

MODELS = Path(os.environ.get("FLAGMEGA_MODEL_ROOT", "models"))
DRAFTER = MODELS / "RadixArk-Qwen4-35B-A3B-Dflash2"
TARGET = MODELS / "RadixArk-Qwen4-35B-A3B-NVFP4"
DEFAULT_VOCAB = Path(os.environ.get("FLAGMEGA_DFLASH2_VOCAB", DRAFTER / "draft_vocab.txt"))
SEED = 8203
ANCHOR = 55


def target_tables(path):
    files = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
    tables = []
    for key in ("model.language_model.embed_tokens.weight", "lm_head.weight"):
        with safe_open(path / files[key], framework="pt", device="cpu") as source:
            tables.append(source.get_tensor(key))
    return tables


def rms(x, w):
    x = x.float()
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * w.float()


def rope(x, w, pos, dtype=torch.bfloat16):
    y = rms(x.unflatten(-1, (-1, 128)), w)
    lo, hi = y.chunk(2, -1)
    freq = 1e7 ** (-torch.arange(64, device=y.device, dtype=torch.float32) / 64)
    angle = pos[:, None, None].float() * freq
    return torch.cat((lo * angle.cos() - hi * angle.sin(), hi * angle.cos() + lo * angle.sin()), -1).to(dtype)


def conv(x, dyn, base, side):
    coef = base[side].float() + dyn[:, side].repeat_interleave(16, dim=-1)
    prev = F.pad(x[:-1], (0, 0, 1, 0))
    return coef[:, 0] * x + coef[:, 1] * prev


def attention(q, k, v, qpos, kpos, dtype=torch.bfloat16):
    q = q.transpose(0, 1).float()
    k = k.repeat_interleave(8, dim=1).permute(1, 2, 0).float()
    v = v.repeat_interleave(8, dim=1).transpose(0, 1).float()
    score = (q @ k) * 128**-0.5
    distance = qpos[:, None] - kpos
    prob = score.masked_fill((distance < 0) | (distance >= WINDOW), -torch.inf).softmax(-1)
    return (prob @ v).transpose(0, 1).flatten(1).to(dtype)


def selector_walk(anchor, candidates, logits, hidden, pred, succ):
    tokens = []
    prev = anchor
    for p, ids in enumerate(candidates):
        adjust = succ[ids].float() @ (pred[prev].float() * hidden[p].float())
        pick = (logits[p] + adjust).argmax()
        prev = ids[pick]
        tokens.append(prev)
    return torch.stack(tokens)


class BF16Reference:
    """Pure PyTorch checkpoint math with BF16 data and FP32 accumulators."""

    wide = False

    def __init__(self, source, device):
        self.weights = {
            key: source.get_tensor(key).to(device)
            for key in source.keys()
            if not key.endswith("_codebook")
        }
        self.pred = source.get_tensor("candidate_selector.predecessor_codebook")
        self.succ = source.get_tensor("candidate_selector.successor_codebook")

    @staticmethod
    def linear(x, w):
        return F.linear(x.bfloat16().float(), w.float())

    def layer(self, l, key):
        return self.weights[f"layers.{l}.{key}"]

    def commit(self, taps, start):
        w = self.weights
        hidden = rms(self.linear(taps, w["fc.weight"]), w["hidden_norm.weight"])
        if not self.wide:
            hidden = hidden.bfloat16()
        pos = torch.arange(start, start + len(taps), device=taps.device)
        cache_dtype = torch.float16 if self.wide else torch.bfloat16
        keys = []
        values = []
        for layer in range(len(TAP_LAYERS)):
            k = F.linear(hidden.float(), self.layer(layer, "self_attn.k_proj.weight").float())
            v = F.linear(hidden.float(), self.layer(layer, "self_attn.v_proj.weight").float())
            keys.append(rope(k, self.layer(layer, "self_attn.k_norm.weight"), pos, cache_dtype))
            values.append(v.unflatten(-1, (2, 128)).to(cache_dtype))
        return torch.stack(keys), torch.stack(values)

    def draft(self, x, keys, values, start, pos):
        dtype = torch.float32 if self.wide else torch.bfloat16
        def linear(a, w):
            return F.linear(a.to(dtype).float(), w.float())

        qpos = torch.arange(pos, pos + 8, device=x.device)
        kpos = torch.arange(start, pos + 8, device=x.device)
        for l in range(len(TAP_LAYERS)):
            w = {name.split(".", 2)[2]: val for name, val in self.weights.items() if name.startswith(f"layers.{l}.")}
            norm = rms(x, w["input_layernorm.weight"])
            dyn = linear(norm, w["attention_conv.kernel_projection.weight"]).reshape(8, 2, 2, 128)
            y = conv(norm, dyn, w["attention_conv.base_kernel"], 0)
            q = rope(linear(y, w["self_attn.q_proj.weight"]), w["self_attn.q_norm.weight"], qpos, dtype)
            k = rope(linear(y, w["self_attn.k_proj.weight"]), w["self_attn.k_norm.weight"], qpos, dtype)
            v = linear(y, w["self_attn.v_proj.weight"]).unflatten(-1, (2, 128)).to(dtype)
            attn = attention(q, torch.cat((keys[l], k)), torch.cat((values[l], v)), qpos, kpos, dtype)
            x = x + conv(linear(attn, w["self_attn.o_proj.weight"]), dyn, w["attention_conv.base_kernel"], 1)
            norm = rms(x, w["post_attention_layernorm.weight"])
            dyn = linear(norm, w["mlp_conv.kernel_projection.weight"]).reshape(8, 2, 2, 128)
            y = conv(norm, dyn, w["mlp_conv.base_kernel"], 0)
            glu = F.silu(linear(y, w["mlp.gate_proj.weight"])) * linear(y, w["mlp.up_proj.weight"])
            x = x + conv(linear(glu, w["mlp.down_proj.weight"]), dyn, w["mlp_conv.base_kernel"], 1)
        hidden = rms(x[1:], self.weights["norm.weight"]).to(dtype)
        return hidden, linear(hidden, self.weights["candidate_selector.hidden_projection.weight"])


class Q8Reference(BF16Reference):
    """Dequantize checkpoint blocks independently of the runtime packing and kernels."""

    wide = True

    def __init__(self, bf16):
        self.weights = dict(bf16.weights)
        self.pred = bf16.pred
        self.succ = bf16.succ
        suffixes = (".q_proj.weight", ".k_proj.weight", ".v_proj.weight", ".o_proj.weight",
                    ".gate_proj.weight", ".up_proj.weight", ".down_proj.weight")
        for key, weight in bf16.weights.items():
            if key != "fc.weight" and not key.endswith(suffixes):
                continue
            blocks = weight.float().reshape(-1, 32)
            scale = blocks.abs().amax(dim=1, keepdim=True) / 127
            units = blocks * torch.where(scale > 0, scale.reciprocal(), 0)
            codes = units.sign() * (units.abs() + 0.5).floor().clamp_max(127)
            self.weights[key] = (codes * scale.half().float()).reshape(weight.shape)


def load_case(drafter=DRAFTER, target=TARGET, vocab=DEFAULT_VOCAB, *, context=1024):
    embed, head = target_tables(target)
    runtime = DFlash2DrafterRuntime.load(drafter, embed, head, vocab)
    with safe_open(drafter / "model.safetensors", framework="pt", device="cpu") as source:
        ref = BF16Reference(source, runtime.device)
    rng = torch.Generator(device=runtime.device).manual_seed(SEED)
    taps = torch.randn(context, HIDDEN * len(TAP_LAYERS), device=runtime.device, generator=rng, dtype=torch.bfloat16)
    prompt = torch.arange(1, context + 1).tolist()
    return runtime, ref, taps, prompt, embed, head


def check_case(runtime, ref, taps, prompt, embed, head, *, anchor=ANCHOR, start=0):
    runtime.reset()
    runtime.note_prompt(prompt)
    runtime.commit_taps(taps, start)
    draft = runtime.draft(anchor, start + len(taps))
    q8 = Q8Reference(ref)
    return {
        "q8_correctness": compare_reference(runtime, q8, taps, embed, head, draft, anchor, start),
        "bf16_fidelity": compare_reference(runtime, ref, taps, embed, head, draft, anchor, start),
    }


def row_int8_head(weights):
    values = weights.float()
    scale = values.abs().amax(dim=1, keepdim=True) / 127
    codes = (values * torch.where(scale > 0, scale.reciprocal(), 0)).round().clamp(-127, 127)
    return codes * scale


def compare_reference(runtime, ref, taps, embed, head, draft, anchor, start):
    pos = start + len(taps)
    keys, values = ref.commit(taps, start)
    x = embed[[anchor] + [MASK_ID] * 7].to(runtime.device).float()
    hidden, sel = ref.draft(x, keys, values, start, pos)
    columns = torch.tensor([token for token in runtime.vocab.ids if token >= 0])
    weights = head[columns].to(runtime.device)
    if ref.wide:
        weights = row_int8_head(weights)
    columns = columns.to(runtime.device)
    logits = F.linear(hidden.float(), weights.float())
    ranks = logits.argsort(dim=-1, descending=True, stable=True)[:, :16]
    top_ids = columns[ranks]
    top_logits = logits.gather(1, ranks)
    unique = torch.cat((top_ids.flatten(), columns.new_tensor([anchor]))).unique().cpu()
    # The reference moves only selector rows accessed by this walk.
    ids_local = torch.searchsorted(unique.to(runtime.device), top_ids)
    ref_tokens = unique.to(runtime.device)[selector_walk(
        int(torch.searchsorted(unique, anchor)), ids_local, top_logits, sel,
        ref.pred[unique].to(runtime.device), ref.succ[unique].to(runtime.device),
    )].tolist()
    cells = torch.arange(start, pos, device=runtime.device) % CAPACITY
    cosine = F.cosine_similarity(hidden.float(), runtime.hidden.float(), dim=-1)
    matches = (runtime.candidates == top_ids).sum(dim=-1).tolist()
    overlap = (runtime.candidates[:, :, None] == top_ids[:, None, :]).any(dim=2).sum(dim=1).tolist()
    return {
        "hidden_cosine_min": cosine.min().item(),
        "committed_k_cosine": F.cosine_similarity(keys.flatten().float(), runtime.keys[:, cells].flatten().float(), dim=0).item(),
        "committed_v_cosine": F.cosine_similarity(values.flatten().float(), runtime.values[:, cells].flatten().float(), dim=0).item(),
        "head_ordered_matches": matches,
        "head_set_matches": overlap,
        "selector_matches": sum(a == b for a, b in zip(draft, ref_tokens, strict=True)),
        "draft_tokens": draft,
        "reference_tokens": ref_tokens,
    }


def passed(gate):
    q8 = gate["q8_correctness"]
    bf16 = gate["bf16_fidelity"]
    return (
        q8["hidden_cosine_min"] >= 0.9995
        and q8["head_ordered_matches"] == [16] * 7
        and q8["selector_matches"] == 7
        and bf16["committed_k_cosine"] >= 0.999
        and bf16["committed_v_cosine"] >= 0.999
        and bf16["hidden_cosine_min"] >= 0.99
    )


def capture(call):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        call()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            call()
    torch.cuda.current_stream().wait_stream(stream)
    return graph


def time_graph(graph, repeats, runs):
    for _ in range(20):
        graph.replay()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    samples = []
    for _ in range(runs):
        start.record()
        for _ in range(repeats):
            graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / repeats)
    return samples


def component_times(call):
    """Time kernels on a separate graph instrumented with external CUDA events."""
    groups = {
        "gemm_m8": "5L_projections",
        "gemm_bf16_m8": "convolution_and_selector_projections",
        "dyn_conv2_add_norm": "dyn_conv2",
        "rmsnorm_bf16": "rmsnorm",
        "dyn_conv2_bf16": "dyn_conv2",
        "dyn_conv2_add": "dyn_conv2",
        "qk_norm_rope_ring_write": "ring_attn",
        "_attention_split": "ring_attn",
        "_attention_merge": "ring_attn",
        "candidate_selector_walk": "selector_walk",
        "embed_block": "embedding",
    }
    intervals = []

    def enter(metadata):
        if torch.cuda.is_current_stream_capturing():
            name = metadata.get()["name"]
            start = torch.cuda.Event(enable_timing=True, external=True)
            end = torch.cuda.Event(enable_timing=True, external=True)
            start.record()
            intervals.append((groups.get(name, "head_topk16"), name, start, end))

    def leave(metadata):
        if torch.cuda.is_current_stream_capturing():
            intervals[-1][3].record()

    triton.knobs.runtime.launch_enter_hook.add(enter)
    triton.knobs.runtime.launch_exit_hook.add(leave)
    try:
        graph = capture(call)
    finally:
        triton.knobs.runtime.launch_enter_hook.remove(enter)
        triton.knobs.runtime.launch_exit_hook.remove(leave)

    for _ in range(20):
        graph.replay()
    samples = defaultdict(list)
    details = defaultdict(list)
    for _ in range(15):
        graph.replay()
        torch.cuda.current_stream().synchronize()
        by_group = defaultdict(float)
        by_kernel = defaultdict(float)
        for group, name, start, end in intervals:
            duration = start.elapsed_time(end)
            by_group[group] += duration
            by_kernel[name] += duration
        for group, elapsed in by_group.items():
            samples[group].append(elapsed)
        for name, elapsed in by_kernel.items():
            details[name].append(elapsed)
    return {
        "method": "Median of 15 instrumented replays, summing kernel event intervals per component",
        "components": {group: statistics.median(values) for group, values in samples.items()},
        "kernels": {name: statistics.median(values) for name, values in details.items()},
    }


def kernel_resources(runtime):
    modules = (runtime._conv, runtime._gemm, runtime._attn, runtime._selector)
    resources = {}
    for module in modules:
        for function in vars(module).values():
            if not isinstance(function, JITFunction):
                continue
            cache = function.device_caches.get(runtime.device.index)
            if cache is None:
                continue
            for compiled in cache[0].values():
                if not hasattr(compiled, "n_regs"):
                    continue
                meta = compiled.metadata
                resources[compiled.hash] = {
                    "name": compiled.name,
                    "registers_per_thread": compiled.n_regs,
                    "local_memory_bytes_per_thread": compiled.n_spills * 4,
                    "spill_store_bytes": getattr(meta, "ptxas_spill_store_bytes", None),
                    "spill_load_bytes": getattr(meta, "ptxas_spill_load_bytes", None),
                }
    return list(resources.values())


def save(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2) + "\n")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drafter", type=Path, default=DRAFTER, help="drafter checkpoint under FLAGMEGA_MODEL_ROOT")
    parser.add_argument("--target", type=Path, default=TARGET, help="target checkpoint under FLAGMEGA_MODEL_ROOT")
    parser.add_argument("--draft-vocab", type=Path, default=None, help="shortlist, or set FLAGMEGA_DFLASH2_VOCAB")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=200)
    parser.add_argument("--runs-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.runs < 2 or args.repeats < 1:
        parser.error("at least two runs and one replay per run are required")
    device = torch.cuda.get_device_properties(0)
    if device.name != "NVIDIA GeForce RTX 5060 Ti":
        parser.error(f"expected leased RTX 5060 Ti, found {device.name}")
    vocab = args.draft_vocab or Path(os.environ.get("FLAGMEGA_DFLASH2_VOCAB", args.drafter / "draft_vocab.txt"))
    runtime, ref, taps, prompt, embed, head = load_case(args.drafter, args.target, vocab)
    gate = check_case(runtime, ref, taps, prompt, embed, head)
    result = {
        "target": "nvidia-sm120",
        "gpu": device.name,
        "driver": subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True).strip(),
        "pytorch": torch.__version__,
        "triton": triton.__version__,
        "flagtree_revision": subprocess.check_output(
            ["git", "-C", str(Path(triton.__file__).resolve().parents[2]), "rev-parse", "HEAD"], text=True,
        ).strip(),
        "checkpoint": str(args.drafter),
        "target_checkpoint": str(args.target),
        "boundary": "CUDA graph replay, one B=8 draft pass with context length 1024",
        "reference": {
            "q8_correctness": "PyTorch with independently dequantized Q8_0 projections and row-INT8 head, "
                              "FP32 draft activations and a 16-bit FP16 committed cache",
            "bf16_fidelity": "PyTorch with BF16 weights and activations, FP32 accumulation",
        },
        "numerics": gate,
        "numerics_passed": passed(gate),
        "kernel_resources": kernel_resources(runtime),
        "context_tokens": len(taps),
        "anchor_token": ANCHOR,
        "tap_input": {"kind": "seeded random BF16", "seed": SEED},
        "replays_per_run": args.repeats,
    }
    print(json.dumps(gate, indent=2), flush=True)
    save(args.output, result)
    if not passed(gate):
        raise SystemExit("DFlash2 numerical gates failed")
    del ref, embed, head
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    result["runtime_allocated_bytes"] = torch.cuda.memory_allocated()
    anchor = torch.tensor([ANCHOR], dtype=torch.int32, device=runtime.device)
    pos = torch.tensor([len(taps)], dtype=torch.int32, device=runtime.device)
    out = torch.empty(7, dtype=torch.int32, device=runtime.device)
    runtime.draft_device(anchor, pos, out)
    draft_graph = capture(lambda: runtime.draft_device(anchor, pos, out))
    runs = time_graph(draft_graph, args.repeats, args.runs)
    result["runs_ms"] = runs
    result["latency_ms"] = statistics.median(runs)
    result["commit_ms"] = {}
    for length in (8, 1024):
        graph = capture(lambda length=length: runtime._commit_pass(taps[:length], 0, 0))
        samples = time_graph(graph, args.repeats, args.runs)
        result["commit_ms"][str(length)] = {"runs": samples, "median": statistics.median(samples)}
    result["kernel_resources"] = kernel_resources(runtime)
    result["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    result["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
    result["draft_breakdown_ms"] = component_times(lambda: runtime.draft_device(anchor, pos, out))
    save(args.runs_json, {"runs": runs, "unit": "ms"})
    save(args.output, result)
    print(json.dumps(result, indent=2))
    if result["latency_ms"] >= 1:
        raise SystemExit("DFlash2 draft median exceeded the 1.00 ms target")
    if any(
        entry["spill_store_bytes"] or entry["spill_load_bytes"]
        or (entry["spill_store_bytes"] is None and entry["local_memory_bytes_per_thread"])
        for entry in result["kernel_resources"]
    ):
        raise SystemExit("DFlash2 compiled kernels use register spills")


if __name__ == "__main__":
    main()
