#!/usr/bin/env python3
"""Batch-one host-visible greedy decode over shared prompt token IDs."""

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter_ns

PROMPT_LENGTHS = (32, 128, 1024, 2048)
OUTPUT_TOKENS = 64


def parse_prompt_lengths(value):
    try:
        lengths = tuple(map(int, value.split(",")))
    except ValueError:
        raise argparse.ArgumentTypeError("Use comma-separated prompt lengths.") from None
    if len(set(lengths)) != len(lengths) or any(length not in PROMPT_LENGTHS for length in lengths):
        raise argparse.ArgumentTypeError("Choose distinct prompt lengths from 32,128,1024,2048.")
    return lengths


def read_prompts(path):
    document = json.loads(Path(path).read_text())
    if not isinstance(document, dict) or set(document) != {str(length) for length in PROMPT_LENGTHS}:
        raise ValueError("Prompts must map the keys 32, 128, 1024 and 2048 to token ID arrays.")
    prompts = {length: document[str(length)] for length in PROMPT_LENGTHS}
    for length, tokens in prompts.items():
        if not isinstance(tokens, list) or len(tokens) != length or any(type(t) is not int or t < 0 for t in tokens):
            raise ValueError(f"Prompt {length} requires exactly {length} nonnegative integer token IDs.")
    return prompts


def prefill(runtime, torch, prompt, *, device):
    state = runtime.create_state()
    logits, output = runtime.create_outputs()
    tokens = torch.tensor(prompt, dtype=torch.int32, device=device)
    input_token = torch.empty_like(tokens[:1])
    input_token.copy_(tokens[:1])
    if not runtime.prepared:
        runtime.prepare(input_token, state, logits=logits, next_token=output)
    for i in range(len(prompt)):
        input_token.copy_(tokens[i:i + 1])
        runtime.run_into(logits, output, input_token, state)
    return state, logits, output


def generate(runtime, torch, state, logits, output, *, count):
    destination = torch.empty_like(output) if count > 1 else None
    # Reading the ID synchronizes the generating work and is the host-visible
    # token boundary. The prompt cost ends before the first measured interval.
    ids = [int(output.item())]
    timestamps = [perf_counter_ns()]
    if destination is not None:
        for _ in range(count - 1):
            runtime.run_into(logits, destination, output.reshape(1), state)
            ids.append(int(destination.item()))
            timestamps.append(perf_counter_ns())
            output, destination = destination, output
    return ids, timestamps


def snapshot_prompt(runtime, state, output):
    # Capture the same first-token boundary for every round. Restore bytes into
    # their original allocations so an existing device graph stays valid.
    history, next_history = state.history, state.next_history
    tensors = (*runtime._reference_tensors(state), *history, *next_history, output)
    snapshots = tuple(tensor.clone() for tensor in tensors)
    context, length = tuple(state.context), state.length

    def restore():
        state.history, state.next_history = history, next_history
        state.context[:], state.length = context, length
        for tensor, snapshot in zip(tensors, snapshots, strict=True):
            tensor.copy_(snapshot, non_blocking=True)

    return restore


def environment(torch, torch_npu, device):
    report = subprocess.check_output(["npu-smi", "info"], text=True)
    driver = re.search(r"\bVersion:\s*([\w.]+)", report)
    home = Path(os.environ["ASCEND_HOME_PATH"]).resolve()
    for path in (home / "version.cfg", home / "version.info", home / "ascend_toolkit_install.info",
                 home / "aarch64-linux" / "ascend_toolkit_install.info",
                 home / "share/info/runtime/version.info"):
        if path.is_file():
            release = re.search(r"(?im)^(?:version|runtime_version)\s*=\s*([\d.]+)", path.read_text())
            if release:
                break
    else:
        raise RuntimeError(f"Could not read the installed CANN version under {home}.")
    if driver is None:
        raise RuntimeError("Could not read the NPU driver version from npu-smi.")
    return {
        "gpu": torch.npu.get_device_name(device), "driver": driver[1], "cann": release[1],
        "torch": torch.__version__, "torch_npu": torch_npu.__version__, "flagtree": version("flagtree"),
        "ascend_rt_visible_devices": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--prompt-lengths", type=parse_prompt_lengths, default=PROMPT_LENGTHS,
                        help="Comma-separated prompt lengths to measure (default: 32,128,1024,2048).")
    parser.add_argument("--runs-json", type=Path)
    parser.add_argument("--reuse-prompt-state", action="store_true",
                        help="Restore each prompt state outside the timed decode interval.")
    args = parser.parse_args()
    if args.runs < 2:
        parser.error("--runs must be at least 2.")
    prompts = read_prompts(args.prompts)

    import torch
    import torch_npu
    from flagmega.runtime import load

    document = {
        "command": shlex.join([sys.executable, *sys.argv]),
        "runs": [],
        "runs_ms": [],
        "unit": "tokens/s",
        "environment": environment(torch, torch_npu, args.device),
        "artifact": str(args.artifact.resolve()),
        "device": args.device,
        "batch_size": 1,
        "sampling": "greedy",
        "reuse_prompt_state": args.reuse_prompt_state,
        "output_tokens": OUTPUT_TOKENS,
        "decode_intervals": OUTPUT_TOKENS - 1,
        "measurement_boundary": "host-visible first to last generated token",
        "prompts": {},
    }

    def write_runs():
        if args.runs_json:
            args.runs_json.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")

    runtime = load(args.artifact, device=args.device)
    try:
        warm_state = prefill(runtime, torch, [prompts[PROMPT_LENGTHS[0]][0]], device=args.device)
        generate(runtime, torch, *warm_state, count=1)
        for length in args.prompt_lengths:
            prompt = prompts[length]
            results = {"runs": []}
            document["prompts"][length] = results
            restore = None
            for index in range(args.runs):
                try:
                    if restore is None:
                        state, logits, output = prefill(runtime, torch, prompt, device=args.device)
                        if args.reuse_prompt_state:
                            restore = snapshot_prompt(runtime, state, output)
                    else:
                        restore()
                    ids, times = generate(runtime, torch, state, logits, output, count=OUTPUT_TOKENS)
                except Exception as error:
                    results["runs"].append({"round": index + 1, "error": str(error)})
                    write_runs()
                    raise
                interval = (times[-1] - times[0]) / (OUTPUT_TOKENS - 1) / 1_000_000
                rate = 1_000 / interval
                results["runs"].append({
                    "round": index + 1,
                    "token_ids": ids,
                    "first_token_ns": times[0],
                    "last_token_ns": times[-1],
                    "decode_interval_ms": interval,
                    "tokens_per_second": rate,
                })
                if length == 128:
                    document["runs_ms"].append(interval)
                    document["runs"].append(rate)
                print(f"Prompt {length}, round {index + 1}: {rate:.6f} tokens/s ({interval:.6f} ms/token)",
                      file=sys.stderr, flush=True)
                write_runs()
            del restore, state, logits, output
            results["median_decode_interval_ms"] = median(run["decode_interval_ms"] for run in results["runs"])
            results["tokens_per_second"] = median(run["tokens_per_second"] for run in results["runs"])
    finally:
        runtime.close()
    write_runs()
    print(json.dumps(document, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
