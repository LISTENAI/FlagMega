# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Capture real ESP32-P4 operator spans and profiling overhead."""

import argparse
import hashlib
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from safetensors.torch import load_file

from flagmega.optimize import kernel_trace, profile
from flagmega.runtime.profiling.graph_trace import GRAPH_TRACE_SCHEMA, normalize_trace

from board import ARTIFACT, artifact_pin, device_info, environment, execute, write_json
from compile import CHECKPOINT, LOCAL
from numerics import gate, verified_policy


def observations_from_spans(rows, operators):
    totals = dict.fromkeys(operators, 0)
    steps = 0
    for row in rows:
        for window, *spans in row["spans"]:
            start, end = window
            for name, (begin, finish) in zip(operators, spans, strict=True):
                if not start <= begin <= finish <= end:
                    raise ValueError(f"Invalid on-device interval for {name}.")
                totals[name] += finish - begin
            steps += 1
    return [{"name": name, "device_ms": ns / 1_000_000, "calls": steps} for name, ns in totals.items()]


def capture(args):
    checkpoint = load_file(CHECKPOINT / "model.safetensors")
    path, binary, weights, operators = verified_policy(args.artifact, checkpoint)
    gate(binary, weights, checkpoint)
    env = environment()
    _, unprofiled = execute(binary, weights, warmup=args.warmup, steps=1, runs=args.steps)
    resolution, profiled = execute(binary, weights, warmup=args.warmup, steps=1, runs=args.steps, profile=True)
    rows = observations_from_spans(profiled, operators)
    clock = {"source": "ESP32-P4 CLOCK_MONOTONIC", "resolution_ns": resolution}
    start, end = profiled[0]["spans"][0][0]
    trace = normalize_trace({
        "schema": GRAPH_TRACE_SCHEMA,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "artifact": artifact_pin(path),
        "device": device_info(env),
        "environment": env,
        "step": 1,
        "steps": args.steps,
        "clock": clock,
        "window_ns": [0, end - start],
        "launches": [
            {"name": name, "start_ns": begin - start, "end_ns": finish - start}
            for name, (begin, finish) in zip(operators, profiled[0]["spans"][0][1:], strict=True)
        ],
    })
    trace_file = write_json(args.output / "graph-trace.json", trace)
    graph = {
        "path": str(trace_file), "sha256": hashlib.sha256(trace_file.read_bytes()).hexdigest(),
        "step": 1, "steps": args.steps, "launches": len(operators), "clock": clock, "window_ns": trace["window_ns"],
    }
    summary = profile.normalize_profile({
        "schema": profile.PROFILE_SCHEMA,
        "created_at": trace["created_at"], "artifact": trace["artifact"], "device": trace["device"],
        "environment": env,
        "command": [sys.executable, *sys.argv],
        "job": {"id": os.environ.get("FLAGMEGA_JOB_ID", "esp32p4-standalone"), "dir": str(args.output)},
        "steps": args.steps, "warmup": args.warmup,
        "control": {
            "unprofiled": {"runs": [row["ns"] / 1_000_000 for row in unprofiled]},
            "profiled": {"runs": [row["ns"] / 1_000_000 for row in profiled]},
        },
        "operators": rows,
        "graph": graph,
    })
    profile.verify_graph_trace(graph, job_directory=args.output, artifact=trace["artifact"])
    print(write_json(args.output / "profile.json", summary))
    if args.kernel_trace:
        swimlanes = kernel_trace.build_document(
            trace, kernel=args.kernel, programs=args.program or operators, step_label="inference step",
        )
        print(write_json(args.output / "kernel-trace.json", swimlanes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, default=ARTIFACT)
    parser.add_argument("--output", type=Path, default=Path(os.environ.get("FLAGMEGA_JOB_DIR", LOCAL / "profile")))
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--kernel-trace", action="store_true")
    parser.add_argument("--kernel", default="dreamwaq", help="Planned kernel ID for the swimlane")
    parser.add_argument("--program", action="append", help="Restrict the swimlane to this call ID")
    args = parser.parse_args()
    if args.steps < profile.MIN_STEPS or args.warmup < 0:
        parser.error("Capture requires at least two samples and nonnegative warmup.")
    args.output = args.output.resolve()
    capture(args)
