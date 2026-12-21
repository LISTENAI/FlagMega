#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Measure host-visible prefill and greedy decode using Basalt's stdin server."""

import argparse
import math
import os
from pathlib import Path
from queue import Empty, Queue
import shlex
import subprocess
import sys
from threading import Thread
from time import monotonic, perf_counter_ns

from benchmark_prefill import GEN_LEN, add_benchmark_options, benchmark, gpu_environment, read_prompts, timing_metrics

SOTA_ROOT = Path(os.environ.get("FLAGMEGA_SOTA_ROOT", "sota"))
CONTEXT_LEN = 4096


def server_command(args):
    return [
        str(args.basalt_bin), "--model", str(args.model), "--serve", "--spec", "0",
        "--suffix-draft", "0", "--max-context", str(CONTEXT_LEN), "--prompt-cache", "0",
        "--greedy", "--eos-ids", "9999999", "--ple-io", "direct", "--expert-profile", str(args.expert_profile),
    ]


def capture_stdout(stream, events):
    with stream:
        for line in stream:
            events.put((perf_counter_ns(), line.rstrip()))
    events.put(None)


def read_response(events, deadline):
    try:
        event = events.get(timeout=max(0, deadline - monotonic()))
    except Empty as exc:
        raise TimeoutError("Timed out waiting for Basalt's stdout response.") from exc
    if event is None:
        raise RuntimeError("Basalt closed stdout early. See server stderr.")
    timestamp, line = event
    if line.startswith("ERR "):
        raise RuntimeError(f"Basalt returned {line}")
    return timestamp, line


def wait_ready(events, timeout):
    deadline = monotonic() + timeout
    info = {}
    while True:
        _, line = read_response(events, deadline)
        print(f"[basalt stdout] {line}", file=sys.stderr, flush=True)
        if line.startswith("INFO "):
            info.update(field.split("=", 1) for field in line.split()[1:] if "=" in field)
        if line == f"READY {CONTEXT_LEN} stop":
            return info


def generate(stdin, events, prompt, timeout):
    request = f"GEN {GEN_LEN} " + ",".join(map(str, prompt)) + "\n"
    token_ids = []
    times = []
    deadline = monotonic() + timeout
    start = perf_counter_ns()
    stdin.write(request)
    stdin.flush()
    while True:
        timestamp, line = read_response(events, deadline)
        if line.startswith("T "):
            token_ids.append(int(line.split()[1]))
            times.append(timestamp)
        elif line.startswith("DONE "):
            fields = line.split()
            if len(fields) < 15 or fields[1:3] != [str(GEN_LEN), str(len(prompt))] \
                    or fields[5:9] != ["length", "0", "0", "0"] or int(fields[14]) != len(prompt) \
                    or len(token_ids) != GEN_LEN:
                raise RuntimeError(f"Unexpected Basalt completion after {len(token_ids)} token events: {line}")
            prefill_ms = float(fields[3])
            if not math.isfinite(prefill_ms) or prefill_ms <= 0:
                raise RuntimeError(f"Invalid Basalt internal prefill time: {line}")
            return {
                "token_ids": token_ids,
                "prefill_ms": prefill_ms,
                "done_line": line,
                **timing_metrics(len(prompt), start, times[0], times[-1]),
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--basalt-bin", type=Path, default=SOTA_ROOT / "basalt/bin/basalt")
    parser.add_argument("--model", type=Path, default=SOTA_ROOT / "packs/qwen4-35b-a3b-nvfp4-base-q8ple.basalt")
    parser.add_argument("--expert-profile", type=Path, default=SOTA_ROOT / "basalt/data/profiles/qwen4exp-40x256.prof")
    parser.add_argument("--revision", default="8a71034", help="Required prefix of the commit reported by Basalt.")
    parser.add_argument("--device", default=os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0])
    parser.add_argument("--startup-timeout", type=float, default=300)
    parser.add_argument("--request-timeout", type=float, default=120)
    add_benchmark_options(parser)
    args = parser.parse_args()
    if args.runs < 2:
        parser.error("--runs must be at least 2")
    prompts = read_prompts(args)
    environment = gpu_environment(args.device)
    command = server_command(args)
    print(shlex.join(command), file=sys.stderr, flush=True)
    proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
                            env={**os.environ, "CUDA_VISIBLE_DEVICES": environment["gpu_uuid"]})
    events = Queue()
    reader = Thread(target=capture_stdout, args=(proc.stdout, events), daemon=True)
    reader.start()
    try:
        info = wait_ready(events, args.startup_timeout)
        revision = info["commit"]
        if not revision.startswith(args.revision):
            raise RuntimeError(f"Basalt reported commit {revision}; expected {args.revision}.")
        environment["basalt_rev"] = revision

        def run(prompt, *, warmup):
            return generate(proc.stdin, events, prompt, args.request_timeout)

        benchmark(args, prompts, {
            "engine": "basalt",
            "revision": revision,
            "model": str(args.model),
            "server_command": shlex.join(command),
            "environment": environment,
        }, run, int(info["logit_bias"]), require_deterministic=False)
    finally:
        proc.stdin.close()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        reader.join()


if __name__ == "__main__":
    main()
