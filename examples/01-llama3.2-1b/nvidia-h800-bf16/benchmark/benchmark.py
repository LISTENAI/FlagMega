#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Measure host-visible, CUDA-graph, batch-one greedy decode on one NVIDIA H800."""

import argparse
import json
import math
from pathlib import Path
import shlex
import subprocess
import sys
from time import perf_counter_ns

from numerics import GEN_LEN, PROMPTS, read_prompt, verify_artifact, write_json


def environment(torch, device):
    import triton

    properties = torch.cuda.get_device_properties(device)
    uuid = str(properties.uuid)
    if not uuid.startswith("GPU-"):
        uuid = f"GPU-{uuid}"
    gpu, driver = (value.strip() for value in subprocess.check_output(
        ["nvidia-smi", "--id", uuid, "--query-gpu=name,driver_version",
         "--format=csv,noheader"], text=True,
    ).strip().split(",", maxsplit=1))
    if torch.cuda.device_count() != 1 or "H800" not in gpu or (properties.major, properties.minor) != (9, 0):
        raise ValueError("The timing boundary requires exactly one visible NVIDIA H800 (SM90)")
    triton_path = Path(triton.__file__).resolve()
    try:
        flagtree = subprocess.check_output(
            ["git", "-C", str(triton_path.parent), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL, text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        flagtree = str(getattr(triton, "__version__", "unknown"))
    return {"gpu": gpu, "driver": driver, "torch": str(torch.__version__), "flagtree": flagtree,
            "triton_path": str(triton_path), "gpu_uuid": uuid}


def decode(backend, prompt, gen_len, cpu_token, stream):
    backend.reset()
    fill = backend.input_ids.fill_
    replay = backend.graph.replay
    copy = cpu_token.copy_
    read = cpu_token.item
    sync = stream.synchronize
    device_token = backend.token
    for token in prompt:
        fill(token)
        replay()
    copy(device_token, True)
    sync()
    first_token = token = read()

    intervals = range(gen_len - 1)
    start = perf_counter_ns()
    for _ in intervals:
        fill(token)
        replay()
        copy(device_token, True)
        sync()
        token = read()
    elapsed = (perf_counter_ns() - start) / 1_000_000_000
    expected = len(prompt) + len(intervals)
    if backend.state.sequence_length != expected:
        raise RuntimeError(f"KV sequence length did not reach {expected}")
    rate = len(intervals) / elapsed
    if not math.isfinite(rate) or rate <= 0:
        raise RuntimeError("Invalid decode timing")
    return {
        "first_token": first_token, "timed_intervals": len(intervals),
        "elapsed_s": elapsed, "tokens_per_second": rate, "ms_per_token": 1000.0 / rate,
    }


def parse_scenarios(value):
    try:
        result = [tuple(map(int, pair.split(":"))) for pair in value.split(",")]
        if any(isl < 1 or osl < 2 for isl, osl in result):
            raise ValueError
    except ValueError as error:
        raise argparse.ArgumentTypeError("Use comma-separated ISL:OSL pairs with ISL >= 1 and OSL >= 2") from error
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--prompts", type=Path, default=PROMPTS)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--runs-json", type=Path, required=True)
    parser.add_argument("--extra-scenarios", type=parse_scenarios, default=[])
    parser.add_argument("--detail-json", type=Path)
    args = parser.parse_args()
    if args.runs < 1 or args.warmups < 0:
        parser.error("--runs must be positive and --warmups must be nonnegative")
    if args.detail_json and args.detail_json.resolve() == args.runs_json.resolve():
        parser.error("--detail-json and --runs-json must use distinct paths")
    prompt = read_prompt(args.prompts)
    verify_artifact(args.artifact)

    import torch
    from flagmega.serving.backend import ArtifactBackend

    scenarios = [(len(prompt), GEN_LEN), *args.extra_scenarios]
    payload = {
        "command": shlex.join([sys.executable, *sys.argv]),
        "runs": [], "runs_ms": [], "unit": "tokens/s",
        "environment": environment(torch, args.device),
    }
    details = []
    with torch.inference_mode(), torch.cuda.device(args.device):
        backend = ArtifactBackend.load(args.artifact, device=args.device, cuda_graph=True, warmups=0)
        try:
            if max(prompt) >= backend.vocab_size:
                raise ValueError("A prompt token exceeds the artifact vocabulary")
            if max(isl + osl - 1 for isl, osl in scenarios) > backend.capacity:
                raise ValueError(f"A scenario exceeds the artifact KV capacity of {backend.capacity}")
            cpu_token = torch.empty((1,), dtype=torch.int32, pin_memory=True)
            stream = torch.cuda.current_stream(args.device)
            for index, (isl, osl) in enumerate(scenarios):
                scenario_prompt = (prompt * ((isl + len(prompt) - 1) // len(prompt)))[:isl]
                for _ in range(args.warmups):
                    decode(backend, scenario_prompt, osl, cpu_token, stream)
                measured = []
                for run in range(1, args.runs + 1):
                    measurement = decode(backend, scenario_prompt, osl, cpu_token, stream)
                    print(json.dumps({"isl": isl, "osl": osl, "run": run, **measurement}), flush=True)
                    measured.append(measurement)
                    if index == 0:
                        payload["runs"].append(measurement["tokens_per_second"])
                        payload["runs_ms"].append(measurement["ms_per_token"])
                        write_json(args.runs_json, payload)
                details.append({"isl": isl, "osl": osl, "measurements": measured})
        finally:
            backend.close()
    if args.detail_json:
        write_json(args.detail_json, {"command": payload["command"], "scenarios": details})
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
