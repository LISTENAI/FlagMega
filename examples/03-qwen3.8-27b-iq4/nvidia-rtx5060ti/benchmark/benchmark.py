#!/usr/bin/env python3
"""Measure host-visible batch-one greedy decode over the raw artifact ABI."""

import argparse
import json
import math
import os
import shlex
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from numerics import capture_decode_graph, new_arguments, read_prompt, reset_state

WORKING_SET_BYTES = 14_298_102_272.0
MEMORY_BANDWIDTH_BYTES_PER_SECOND = 448.0e9
GENERATED_TOKENS = 128
DECODE_INTERVALS = GENERATED_TOKENS - 1


def decode_sequence(graph, torch, prompt, device, args, cpu_token, *, measure):
    reset_state(args)
    torch.cuda.synchronize(device)
    for token in prompt:
        args[0].fill_(token)
        graph.replay()
    cpu_token.copy_(args[9], non_blocking=True)
    torch.cuda.current_stream(device).synchronize()
    first_id = current_id = int(cpu_token.item())

    started = perf_counter_ns() if measure else None
    for _ in range(DECODE_INTERVALS):
        args[0].fill_(current_id)
        graph.replay()
        cpu_token.copy_(args[9], non_blocking=True)
        torch.cuda.current_stream(device).synchronize()
        current_id = int(cpu_token.item())
    finished = perf_counter_ns()
    if started is None:
        return None

    ms_per_token = (finished - started) / DECODE_INTERVALS / 1_000_000.0
    tokens_per_second = 1000.0 / ms_per_token
    bandwidth_utilization = 100.0 * WORKING_SET_BYTES / (
        ms_per_token * 1e-3 * MEMORY_BANDWIDTH_BYTES_PER_SECOND
    )
    return {
        "first_token": first_id,
        "ms_per_token": ms_per_token,
        "tokens_per_second": tokens_per_second,
        "bandwidth_utilization": bandwidth_utilization,
    }


def environment(torch) -> dict[str, str]:
    query = subprocess.run(
        ["nvidia-smi", "--id", os.environ["CUDA_VISIBLE_DEVICES"],
         "--query-gpu=name,driver_version", "--format=csv,noheader"],
        check=True, capture_output=True, text=True,
    )
    gpu, driver = (item.strip() for item in query.stdout.strip().split(",", maxsplit=1))
    flagtree = subprocess.check_output(
        ["git", "-C", "/mnt/home-nas/work/repo/flagtree", "rev-parse", "HEAD"], text=True
    ).strip()
    return {"gpu": gpu, "driver": driver, "torch": str(torch.__version__), "flagtree": flagtree}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--runs-json", type=Path, required=True)
    args = parser.parse_args()
    if args.runs < 2:
        parser.error("--runs must be at least 2.")
    prompt = read_prompt(args.prompts)

    import torch
    from flagmega.runtime import load

    runtime = load(args.artifact, device=args.device)
    try:
        with torch.cuda.device(args.device):
            buffers = new_arguments(torch, args.device, prompt[0])
            cpu_token = torch.empty((1,), dtype=torch.int32, device="cpu", pin_memory=True)
            reset_state(buffers)
            buffers[0].fill_(prompt[0])
            runtime.prepare(*buffers)
            runtime.run_into(*buffers)
            torch.cuda.synchronize(args.device)
            if int(buffers[5].item()) != 1:
                raise RuntimeError("Artifact must advance the sequence length once per input token.")

            graph = capture_decode_graph(runtime, torch, args.device, buffers)
            decode_sequence(graph, torch, prompt, args.device, buffers, cpu_token, measure=False)
            torch.cuda.synchronize(args.device)

            measured = []
            for run in range(1, args.runs + 1):
                result = decode_sequence(graph, torch, prompt, args.device, buffers, cpu_token, measure=True)
                print(json.dumps({"run": run, **result}), flush=True)
                measured.append(result)
    finally:
        runtime.close()

    ms_values = [item["ms_per_token"] for item in measured]
    utilization_values = [item["bandwidth_utilization"] for item in measured]
    if any(not math.isfinite(value) or value <= 0 for value in ms_values + utilization_values):
        raise RuntimeError("Every timing and bandwidth-utilization result must be finite and positive.")
    payload = {
        "command": shlex.join([sys.executable, *sys.argv]),
        "runs": utilization_values,
        "runs_ms": ms_values,
        "unit": "%",
        "environment": environment(torch),
    }
    args.runs_json.parent.mkdir(parents=True, exist_ok=True)
    args.runs_json.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
