#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Measure DFlash2 through Basalt's token-ID stdin/stdout server."""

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

from _benchmark_common import add_options, benchmark, default_gpu, gpu_environment, parse_args, read_prompts, timing_metrics

BASALT = Path("basalt")
PACKS = Path("sota-packs")
CONTEXT_LEN = 4096


def server_command(args, context_len=CONTEXT_LEN):
    return [
        str(args.basalt_bin), "--model", str(args.model), "--serve",
        "--drafter", "dflash2", "--spec", "8", "--suffix-draft", "0",
        "--max-context", str(context_len), "--kv", "int8", "--prompt-cache", "0",
        "--greedy", "--eos-ids", "9999999", "--ple-io", args.ple_io,
        "--expert-profile", str(args.expert_profile),
    ]


def capture_stdout(stream, events):
    try:
        for line in stream:
            events.put((perf_counter_ns(), line.rstrip()))
    finally:
        events.put(None)


def read_response(events, deadline):
    try:
        event = events.get(timeout=max(0, deadline - monotonic()))
    except Empty as exc:
        raise TimeoutError("Timed out waiting for Basalt stdout.") from exc
    if event is None:
        raise RuntimeError("Basalt closed stdout early. See server stderr.")
    if event[1].startswith("ERR "):
        raise RuntimeError(f"Basalt returned {event[1]}")
    return event


def wait_ready(events, timeout, context_len=CONTEXT_LEN):
    deadline = monotonic() + timeout
    info = {}
    while True:
        _, line = read_response(events, deadline)
        print(f"[basalt stdout] {line}", file=sys.stderr, flush=True)
        if line.startswith("INFO "):
            info.update(field.split("=", 1) for field in line.split()[1:] if "=" in field)
        if line == f"READY {context_len} stop":
            return info


def parse_done(line, *, prompt_len, gen_len):
    fields = line.split()
    # With --spec 8, accepted and drafted may be nonzero. Field 8 has
    # server-specific meaning, and the last field counts decode windows.
    if len(fields) < 10 or fields[:3] != ["DONE", str(gen_len), str(prompt_len)] or fields[5] != "length":
        raise RuntimeError(f"Unexpected Basalt completion: {line}")
    prefill_ms = float(fields[3])
    server_decode_ms = float(fields[4])
    if not (math.isfinite(prefill_ms) and math.isfinite(server_decode_ms) and prefill_ms >= 0 and server_decode_ms >= 0):
        raise RuntimeError(f"Invalid Basalt completion timings: {line}")
    return {
        "prefill_ms": prefill_ms,
        "server_decode_ms": server_decode_ms,
        "accepted": int(fields[6]),
        "drafted": int(fields[7]),
        "rejected_or_other": int(fields[8]),
        "rounds": int(fields[-1]),
        "done_line": line,
    }


def generate(stdin, events, prompt, gen_len, timeout):
    request = f"GEN {gen_len} " + ",".join(map(str, prompt)) + "\n"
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
            done = parse_done(line, prompt_len=len(prompt), gen_len=gen_len)
            if len(token_ids) != gen_len:
                raise RuntimeError(f"Expected {gen_len} Basalt token events, received {len(token_ids)}.")
            return {
                "token_ids": token_ids,
                **done,
                **timing_metrics(len(prompt), gen_len, start, times[0], times[-1]),
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--basalt-bin", type=Path, default=BASALT / "bin/basalt")
    parser.add_argument("--model", type=Path, default=PACKS / "qwen4-35b-a3b-nvfp4-i8-iq4ple-dflash2.basalt")
    parser.add_argument("--expert-profile", type=Path, default=BASALT / "data/profiles/qwen4exp-40x256.prof")
    parser.add_argument("--ple-io", choices=("direct", "ram"), default="ram")
    parser.add_argument("--revision", default="8a71034")
    parser.add_argument("--device", default=default_gpu(), help="Physical GPU index or UUID for nvidia-smi.")
    parser.add_argument("--startup-timeout", type=float, default=300)
    parser.add_argument("--request-timeout", type=float, default=120)
    parser.add_argument("--max-context", type=int, default=CONTEXT_LEN)
    add_options(parser)
    args = parse_args(parser)
    prompts = read_prompts(args.prompts, args.workload)
    required_ctx = max(map(len, prompts.values())) + args.gen_len
    context_len = max(args.max_context, ((required_ctx + 255) // 256) * 256)
    environment = gpu_environment(args.device)
    command = server_command(args, context_len=context_len)
    print(shlex.join(command), file=sys.stderr, flush=True)
    with subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": environment["gpu_uuid"]},
    ) as proc:
        events = Queue()
        reader = Thread(target=capture_stdout, args=(proc.stdout, events), daemon=True)
        reader.start()
        try:
            info = wait_ready(events, args.startup_timeout, context_len=context_len)
            revision = info["commit"]
            if not revision.startswith(args.revision):
                raise RuntimeError(f"Basalt reported commit {revision}; expected {args.revision}.")
            environment["basalt_rev"] = revision

            def run(prompt, *, warmup):
                return generate(proc.stdin, events, prompt, args.gen_len, args.request_timeout)

            benchmark(args, prompts, {
                "engine": "basalt",
                "dflash2": True,
                "revision": revision,
                "model": str(args.model),
                "expert_profile": str(args.expert_profile),
                "ple_io": args.ple_io,
                "server_command": shlex.join(command),
                "server_info": info,
                "environment": environment,
            }, run, int(info["logit_bias"]), require_deterministic=False)
        finally:
            try:
                proc.stdin.close()
                proc.wait(timeout=15)
            except (BrokenPipeError, subprocess.TimeoutExpired):
                proc.kill()
                proc.wait()
            reader.join()


if __name__ == "__main__":
    main()
