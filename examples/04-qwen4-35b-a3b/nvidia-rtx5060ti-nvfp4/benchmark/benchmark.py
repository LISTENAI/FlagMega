#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Batch-one host-visible greedy decode over shared prompt token IDs."""

import argparse
import json
from pathlib import Path
import shlex
from statistics import median
import subprocess
import sys
from time import perf_counter_ns

PROMPT_LENGTHS = (128, 32, 1024, 2048)
PROMPTS = Path(__file__).with_name("prompts.json")
OUTPUT_TOKENS = 64
SOTA_REF_TOK_PER_S = 109.68938482110109


def read_prompts(path):
    document = json.loads(Path(path).read_text())
    if not isinstance(document, dict) or set(document) != {str(length) for length in PROMPT_LENGTHS}:
        raise ValueError("Prompts must map the keys 32, 128, 1024 and 2048 to token ID arrays.")
    prompts = {length: document[str(length)] for length in PROMPT_LENGTHS}
    for length, tokens in prompts.items():
        if not isinstance(tokens, list) or len(tokens) != length or any(type(t) is not int or t < 0 for t in tokens):
            raise ValueError(f"Prompt {length} requires exactly {length} nonnegative integer token IDs.")
    return prompts


def generate(runtime, torch, prompt, *, device, count, check_logits=None, graph_report=None,
             check_token=None, state=None):
    owns_state = state is None
    if owns_state:
        state = runtime.create_state()
    else:
        # The runtime swaps the two history bindings after every step.
        if state.length % 2:
            state.history, state.next_history = state.next_history, state.history
        state.gdn.convolution.zero_()
        state.gdn.recurrent.zero_()
        for cache in (state.paged, state.index):
            cache.kv_caches.zero_()
            cache.seq_lens.zero_()
            cache.slot_mapping.zero_()
        for history in state.history:
            history.zero_()
        state.context[:] = [runtime.manifest["host_staging"]["eos_token_id"]] * len(state.context)
        state.length = 0
    tokens = torch.tensor(prompt, dtype=torch.int32, device=device)
    io = getattr(state, "_bench_io", None)
    needs_prepare = io is None or runtime._expert_bank is None
    if io is None:
        logits, out0 = runtime.create_outputs()
        out1 = torch.empty_like(out0) if not owns_state or count > 1 else None
        input_token = torch.empty_like(tokens[:1])
        io = logits, out0, out1, input_token
        if not owns_state:
            # Both graph phases must see the same tensor addresses on each request.
            state._bench_io = io
    logits, out0, out1, input_token = io
    output = out0
    destination = out1 if count > 1 else None
    if graph_report is not None and destination is not None and runtime._expert_bank is not None:
        captured = {key: entry.graph for key, entry in runtime._step_graphs.items()}
    if needs_prepare:
        # Preparing the expert bank again clears its step graphs.
        input_token.copy_(tokens[:1])
        runtime.prepare(input_token, state, logits=logits, next_token=output)
    bank_graphs = (destination is not None and runtime._expert_bank is not None
                   and runtime._step_graph_compatible and runtime._step_graph_enabled())
    for i in range(len(prompt)):
        prediction = output
        if bank_graphs:
            # Use the decode bindings during prefill so both graphs are
            # captured before the first timed interval.
            destination.copy_(tokens[i:i + 1])
            runtime.run_into(logits, output, destination, state)
            if i + 1 < len(prompt):
                output, destination = destination, output
        else:
            input_token.copy_(tokens[i:i + 1])
            runtime.run_into(logits, output, input_token, state)
        if check_logits is not None:
            check_logits(logits)
        if check_token is not None:
            check_token(logits, prediction)
    # Reading the ID synchronizes the generating work and is the host-visible
    # token boundary. The prompt cost ends before the first measured interval.
    ids = [runtime.read_next_token(output, state)]
    timestamps = [perf_counter_ns()]
    if destination is not None:
        for _ in range(count - 1):
            runtime.run_into(logits, destination, output, state)
            if check_logits is not None:
                check_logits(logits)
            if check_token is not None:
                check_token(logits, destination)
            ids.append(runtime.read_next_token(destination, state))
            timestamps.append(perf_counter_ns())
            output, destination = destination, output
    if graph_report is not None:
        final = {key: entry.graph for key, entry in runtime._step_graphs.items()} if bank_graphs else {}
        graph_report["cuda_graph_replay"] = bank_graphs and len(final) == 2 and (not captured or final == captured)
    if bank_graphs and owns_state:
        runtime._clear_step_graphs()
    return ids, timestamps


def warm_up(runtime, torch, device, prompt, *, state=None):
    generate(runtime, torch, prompt, device=device, count=OUTPUT_TOKENS, state=state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--prompts", type=Path, default=PROMPTS)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--prompt-len", type=int, choices=PROMPT_LENGTHS, action="append",
                        help="Run only the selected prompt length. Repeat to select multiple lengths.")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--runs-json", type=Path,
                        help="Write FlagMega optimization runs for prompt length 128 or the first selected length.")
    args = parser.parse_args()
    if args.runs < 2:
        parser.error("--runs must be at least 2.")
    prompts = read_prompts(args.prompts)
    if args.prompt_len is not None:
        prompts = {length: prompts[length] for length in dict.fromkeys(args.prompt_len)}

    import torch
    import triton
    from flagmega.runtime import load

    flagtree = subprocess.check_output(
        ["git", "-C", str(Path(triton.__file__).resolve().parent), "rev-parse", "HEAD"], text=True
    ).strip()
    gpu_uuid = str(torch.cuda.get_device_properties(args.device).uuid)
    if not gpu_uuid.startswith("GPU-"):
        gpu_uuid = f"GPU-{gpu_uuid}"
    gpu, driver = subprocess.check_output(
        ["nvidia-smi", "-i", gpu_uuid, "--query-gpu=name,driver_version", "--format=csv,noheader"],
        text=True,
    ).strip().split(", ", 1)
    environment = {"gpu": gpu, "driver": driver, "torch": torch.__version__, "flagtree": flagtree}
    torch.cuda.reset_peak_memory_stats(args.device)
    runtime = load(args.artifact, device=args.device)
    try:
        state = runtime.create_state()
        warm_up(runtime, torch, args.device, next(iter(prompts.values())), state=state)
        results = {}
        for length, prompt in prompts.items():
            runs = []
            for _ in range(args.runs):
                graph_report = {}
                ids, times = generate(runtime, torch, prompt, device=args.device, count=OUTPUT_TOKENS,
                                      graph_report=graph_report, state=state)
                interval = (times[-1] - times[0]) / (OUTPUT_TOKENS - 1) / 1_000_000
                runs.append({
                    "token_ids": ids,
                    "first_token_ns": times[0],
                    "last_token_ns": times[-1],
                    "decode_interval_ms": interval,
                    "tokens_per_second": 1_000 / interval,
                    **graph_report,
                })
            interval = median(run["decode_interval_ms"] for run in runs)
            results[length] = {
                "runs": runs,
                "median_decode_interval_ms": interval,
                "tokens_per_second": 1_000 / interval,
            }
            print(json.dumps({
                "prompt_len": length,
                "runs": [run["tokens_per_second"] for run in runs],
                "runs_ms": [run["decode_interval_ms"] for run in runs],
            }), file=sys.stderr, flush=True)
    finally:
        runtime.close()
    document = {
        "artifact": str(args.artifact.resolve()),
        "device": args.device,
        "target": "nvidia-sm120",
        "environment": environment,
        "peak_torch_reserved_mib": torch.cuda.max_memory_reserved(args.device) / (1 << 20),
        "command": shlex.join([sys.executable, *sys.argv]),
        "batch_size": 1,
        "sampling": "greedy",
        "output_tokens": OUTPUT_TOKENS,
        "decode_intervals": OUTPUT_TOKENS - 1,
        "measurement_boundary": "host-visible first to last generated token",
        "prompts": results,
    }
    text = json.dumps(document, indent=2) + "\n"
    if args.output:
        args.output.write_text(text)
    if args.runs_json:
        length = 128 if 128 in results else next(iter(results))
        runs = results[length]["runs"]
        rates = [run["tokens_per_second"] for run in runs]
        run_document = {
            "command": document["command"],
            "unit": "%",
            "sota_ref_tok_per_s": SOTA_REF_TOK_PER_S,
            "runs": [100.0 * rate / SOTA_REF_TOK_PER_S for rate in rates],
            "runs_tok_per_s": rates,
            "runs_ms": [run["decode_interval_ms"] for run in runs],
            "environment": environment,
        }
        args.runs_json.write_text(json.dumps(run_document, indent=2) + "\n")
    print(text, end="")


if __name__ == "__main__":
    main()
