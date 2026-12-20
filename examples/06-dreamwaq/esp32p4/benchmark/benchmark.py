# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Measure verified DreamWaQ policy latency on ESP32-P4."""

import argparse
import statistics
import sys
from pathlib import Path

from safetensors.torch import load_file

from board import ARTIFACT, BOUNDARY, artifact_pin, device_info, environment, execute, write_json
from compile import CHECKPOINT, LOCAL
from numerics import gate, verified_policy


def timing_options(parser):
    parser.add_argument("--artifact", type=Path, default=ARTIFACT)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--runs", type=int, default=5)


def timing(binary, weights, args, *, profile=False):
    if args.runs < 2 or args.steps < 1 or args.warmup < 0:
        raise ValueError("Timing requires at least two runs, one measured step and nonnegative warmup.")
    env = environment()
    resolution, rows = execute(
        binary, weights, warmup=args.warmup, steps=args.steps, runs=args.runs, profile=profile,
    )
    totals = [row["ns"] for row in rows]
    runs_ms = [ns / args.steps / 1_000_000 for ns in totals]
    median = statistics.median(runs_ms)
    result = {
        "device": device_info(env), "environment": env,
        "boundary": BOUNDARY, "warmup": args.warmup, "steps": args.steps,
        "metric": "latency_ms", "unit": "ms/step", "direction": "lower",
        "command": [sys.executable, *sys.argv],
        "runs": runs_ms, "runs_ms": runs_ms, "median_ms": median, "runs_ns": totals,
        "runs_cycles": [row["cycles"] for row in rows], "clock_resolution_ns": resolution,
    }
    print(f"Runs (ms/step): {runs_ms}\nMedian (ms/step): {median}")
    return result, rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    timing_options(parser)
    parser.add_argument("--output", type=Path, default=LOCAL / "runs.json")
    args = parser.parse_args()
    checkpoint = load_file(CHECKPOINT / "model.safetensors")
    path, binary, weights, _ = verified_policy(args.artifact, checkpoint)
    parity = gate(binary, weights, checkpoint)
    result, _ = timing(binary, weights, args)
    write_json(args.output, {**result, "artifact": artifact_pin(path), "numerics": parity})
