#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Check Ascend graph parity and measure teacher-forced perplexity."""

import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

from benchmark import read_prompts, snapshot_prompt

PPL_LENGTHS = (32, 128, 1024)
SATURN_PROMPT = "Write one sentence about Saturn."


def write_json(path, payload):
    document = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    if path is not None:
        path.write_text(document)
    print(document, end="")


def loss_summary(losses):
    mean = math.fsum(losses) / len(losses)
    return {"target_tokens": len(losses), "mean_nll": mean, "ppl": math.exp(mean)}


def verify_logits(logits, torch):
    if logits.dtype != torch.float32 or not torch.isfinite(logits).all().item():
        raise RuntimeError(f"Expected finite FP32 logits, got {logits.dtype} {tuple(logits.shape)}.")


def prepared(runtime, torch, device, prompt):
    state = runtime.create_state()
    logits, next_token = runtime.create_outputs()
    token = torch.tensor(prompt[:1], dtype=torch.int32, device=device)
    if not runtime.prepared:
        runtime.prepare(token, state, logits=logits, next_token=next_token)
    return state, logits, next_token, token


def graph_captures(runtime, state):
    return sum(capture[2] is state for capture in runtime._cuda_graphs.values())


def evaluate_perplexity(runtime, torch, prompts, device):
    summaries = {}
    all_losses = []
    state, logits, next_token, token = prepared(runtime, torch, device, prompts[PPL_LENGTHS[0]])
    restore_initial_state = snapshot_prompt(runtime, state, next_token)
    for length in PPL_LENGTHS:
        prompt = prompts[length]
        restore_initial_state()
        losses = []
        for index, value in enumerate(prompt):
            token.fill_(value)
            runtime.run_into(logits, next_token, token, state)
            cpu_logits = logits.cpu()
            verify_logits(cpu_logits, torch)
            if index + 1 < length:
                loss = torch.nn.functional.cross_entropy(
                    cpu_logits.double().reshape(1, -1), torch.tensor(prompt[index + 1:index + 2]),
                )
                losses.append(loss.item())
            if (index + 1) % 128 == 0 and index + 1 < length:
                print(f"Checked {index + 1}/{length} teacher-forced steps", file=sys.stderr, flush=True)
        captures = graph_captures(runtime, state)
        if captures == 0:
            raise RuntimeError("Teacher-forced decode requires NPUGraph capture.")
        summaries[str(length)] = {
            "steps": length, "finite": True, "graph_captures": captures, **loss_summary(losses),
        }
        all_losses.extend(losses)
        print(f"Checked {length} teacher-forced steps", file=sys.stderr, flush=True)
    return {"finite": True, "aggregate": loss_summary(all_losses), "prompts": summaries}


@contextmanager
def device_graph(enabled):
    name = "FLAGMEGA_DISABLE_DEVICE_GRAPH"
    previous = os.environ.pop(name, None)
    if not enabled:
        os.environ[name] = "1"
    try:
        yield
    finally:
        os.environ.pop(name, None)
        if previous is not None:
            os.environ[name] = previous


def rollout(runtime, torch, device, prompt, *, use_graph, count, eos=None, collect_logits=False):
    with device_graph(use_graph):
        state, logits, next_token, token = prepared(runtime, torch, device, prompt)
        for value in prompt:
            token.fill_(value)
            runtime.run_into(logits, next_token, token, state)
        ids, snapshots = [], []
        for step in range(count):
            token.copy_(next_token.reshape_as(token))
            runtime.run_into(logits, next_token, token, state)
            verify_logits(logits, torch)
            ids.append(int(next_token.item()))
            if collect_logits:
                snapshots.append(logits.cpu())
            if ids[-1] == eos:
                break
        graphs = graph_captures(runtime, state)
    return ids, snapshots, graphs


def saturn_tokens(checkpoint, tokenizer):
    from gguf import GGUFReader
    from jinja2 import Environment

    reader = GGUFReader(checkpoint)
    env = Environment(trim_blocks=True, lstrip_blocks=True)
    field = reader.get_field("tokenizer.chat_template")
    prompt = SATURN_PROMPT
    if field is not None:
        # Generation tags mark spans for token masking. Keep the text in
        # those spans and preserve the template's whitespace controls.
        template = re.sub(
            r"{%(-?)\s*(?:end)?generation\s*(-?)%}",
            lambda match: "{{" + match[1] + " '' " + match[2] + "}}",
            field.contents(),
        )
        prompt = env.from_string(template).render(
            messages=[{"role": "user", "content": prompt}], add_generation_prompt=True,
            enable_thinking=False, tools=None,
        )
    command = [str(tokenizer), "--offline", "-m", str(checkpoint), "--ids", "--stdin"]
    ids = json.loads(subprocess.check_output(command, text=True, input=prompt))
    vocabulary = reader.get_field("tokenizer.ggml.tokens").contents()
    eos = reader.get_field("tokenizer.ggml.eos_token_id").contents()
    return ids, vocabulary, eos


def decode_byte_bpe(ids, vocabulary):
    # GPT-2 byte BPE maps otherwise unprintable bytes to Unicode code points
    # above 255. Reverse that mapping before decoding the UTF-8 completion.
    printable = {*range(33, 127), *range(161, 173), *range(174, 256)}
    alphabet = {chr(byte): byte for byte in printable}
    for offset, byte in enumerate(byte for byte in range(256) if byte not in printable):
        alphabet[chr(256 + offset)] = byte
    return bytes(alphabet[c] for token in ids for c in vocabulary[token]).decode("utf-8", errors="replace")


def check(runtime, torch, prompts, args):
    if args.profile_input is not None:
        token = torch.load(args.profile_input, map_location=args.device, weights_only=True)
        state = runtime.create_state()
        logits, next_token = runtime.create_outputs()
        runtime.prepare(token, state, logits=logits, next_token=next_token)
        runtime.run_into(logits, next_token, token, state)
        verify_logits(logits, torch)
        print(f"Profile input prepared and ran on {args.device}", file=sys.stderr, flush=True)
    graph_ids, graph_logits, graphs = rollout(
        runtime, torch, args.device, prompts[32], use_graph=True, count=8, collect_logits=True,
    )
    eager_ids, eager_logits, eager_graphs = rollout(
        runtime, torch, args.device, prompts[32], use_graph=False, count=8, collect_logits=True,
    )
    max_difference = max((a - b).abs().max().item() for a, b in zip(graph_logits, eager_logits, strict=True))
    equivalent = graphs > 0 and eager_graphs == 0 and graph_ids == eager_ids and max_difference < 1e-4
    print(f"Graph/eager check: {len(graph_ids)} steps, {graphs} graph captures, "
          f"max absolute logit difference {max_difference}", file=sys.stderr, flush=True)
    prompt, vocabulary, eos = saturn_tokens(args.checkpoint, args.tokenizer)
    # The final prompt step supplies the first generated token.
    with device_graph(True):
        state, logits, next_token, token = prepared(runtime, torch, args.device, prompt)
        for value in prompt:
            token.fill_(value)
            runtime.run_into(logits, next_token, token, state)
        completion = []
        for index in range(40):
            verify_logits(logits, torch)
            value = int(next_token.item())
            if value == eos:
                break
            completion.append(value)
            token.fill_(value)
            runtime.run_into(logits, next_token, token, state)
    sentence = decode_byte_bpe(completion, vocabulary).strip()
    passed = equivalent and "saturn" in sentence.lower()
    return {
        "numerics": "pass" if passed else "fail",
        "finite_fp32_logits": True,
        "profile_input_prepared": str(args.profile_input.resolve()) if args.profile_input is not None else None,
        "graph": {"captures": graphs, "eager_captures": eager_graphs, "tokens": graph_ids,
                  "eager_tokens": eager_ids, "max_absolute_logit_difference": max_difference, "pass": equivalent},
        "saturn": {"prompt": SATURN_PROMPT, "completion": sentence, "token_ids": completion},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode in ("check", "perplexity"):
        options = modes.add_parser(mode)
        options.add_argument("artifact", type=Path)
        options.add_argument("--device", default="npu:0")
        options.add_argument("--prompts", type=Path, default=Path(__file__).with_name("prompts.json"))
        options.add_argument("--output", type=Path)
        if mode == "check":
            options.add_argument("--checkpoint", type=Path, required=True)
            options.add_argument("--tokenizer", type=Path, default=Path(os.getenv("LLAMA_TOKENIZE", "llama-tokenize")))
            options.add_argument("--profile-input", type=Path)
    args = parser.parse_args()

    import torch
    import torch_npu  # noqa: F401
    from flagmega.runtime import load

    prompts = read_prompts(args.prompts)
    runtime = load(args.artifact, device=args.device)
    try:
        with torch.inference_mode():
            if args.mode == "check":
                result = check(runtime, torch, prompts, args)
            else:
                with device_graph(True):
                    result = evaluate_perplexity(runtime, torch, prompts, args.device)
    finally:
        runtime.close()
    identity = {
        "artifact": str(args.artifact.resolve()),
        "artifact_sha256": hashlib.sha256((args.artifact / "artifact.json").read_bytes()).hexdigest(),
        "prompts_sha256": hashlib.sha256(args.prompts.read_bytes()).hexdigest(),
    }
    write_json(args.output, {**identity, **result})
    return 1 if result.get("numerics") == "fail" else 0


if __name__ == "__main__":
    raise SystemExit(main())
