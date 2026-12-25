# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Capture real K3 CLOCK_MONOTONIC operator intervals during greedy decode."""

import argparse
import hashlib
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from flagmega.optimize import kernel_trace, profile
from flagmega.runtime.profiling.graph_trace import GRAPH_TRACE_SCHEMA, normalize_trace

from board import ARTIFACT, JOB, deploy, environment, execute, pin, write_json
from numerics import inputs


def capture(artifact, output, steps, warmup, kernel, programs):
    prompts, _ = inputs()
    remote, manifest = deploy(artifact)
    env = environment(manifest)
    operators = next(bucket for bucket in manifest["buckets"] if bucket["id"] == "decode")
    operators = operators["codegen"]["native_runner"]["operators"]
    device = {"model": "SpacemiT K3", "driver": env["uname"], "capability": "RVV 1.0"}
    control, _ = execute(remote, prompts["16"], steps=1, runs=steps, warmup=warmup)
    measured, _ = execute(remote, prompts["16"], steps=1, runs=steps, warmup=warmup, profile=True)
    totals = dict.fromkeys((operator["call"] for operator in operators), 0)
    first = None
    for row in measured:
        start = row["first_step_start_ns"]
        duration = row["decode_step_ns"][0]
        spans = row["operator_spans_ns"]
        launches = []
        for operator, begin, end in zip(operators, spans[::2], spans[1::2], strict=True):
            if not start <= begin <= end <= start + duration:
                raise ValueError(f"Invalid board operator interval for {operator['call']}.")
            name = operator["call"]
            totals[name] += end - begin
            launches.append({"name": name, "start_ns": begin - start, "end_ns": end - start})
        if first is None:
            first = launches
    clock = {"source": "SpacemiT K3 CLOCK_MONOTONIC", "resolution_ns": measured[0]["clock_resolution_ns"]}
    trace = normalize_trace({
        "schema": GRAPH_TRACE_SCHEMA, "created_at": datetime.now(timezone.utc).isoformat(),
        "artifact": pin(artifact), "device": device, "environment": env,
        "step": 1, "steps": steps, "clock": clock, "window_ns": [0, measured[0]["decode_step_ns"][0]],
        "launches": first,
    })
    path = write_json(output / "graph-trace.json", trace)
    graph = {
        "path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "step": 1, "steps": steps, "launches": len(operators), "clock": clock, "window_ns": trace["window_ns"],
    }
    summary = profile.normalize_profile({
        "schema": profile.PROFILE_SCHEMA, "created_at": trace["created_at"], "artifact": trace["artifact"],
        "device": device, "environment": env, "command": [sys.executable, *sys.argv],
        "job": {"id": os.environ.get("FLAGMEGA_JOB_ID", "spacemit-k3-standalone"), "dir": str(output)},
        "steps": steps, "warmup": warmup,
        "control": {
            key: {"runs": [row["decode_step_ns"][0] / 1e6 for row in rows]}
            for key, rows in (("unprofiled", control), ("profiled", measured))
        },
        "operators": [{"name": name, "calls": steps, "device_ms": value / 1e6} for name, value in totals.items()],
        "graph": graph,
    })
    profile.verify_graph_trace(graph, job_directory=output, artifact=trace["artifact"])
    print(write_json(output / "profile.json", summary))
    if kernel:
        chosen = programs or [row["call"] for row in operators if row["op"] == kernel]
        document = kernel_trace.build_document(trace, kernel=kernel, programs=chosen, step_label="decode")
        print(write_json(output / "kernel-trace.json", document))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, default=ARTIFACT)
    parser.add_argument("--output", type=Path, default=JOB)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--kernel", help="Capture a kernel trace for a planned kernel ID or semantic operator.")
    parser.add_argument("--program", action="append", help="Select a specific call when capturing a kernel trace.")
    args = parser.parse_args()
    if args.steps < profile.MIN_STEPS or args.warmup < 0:
        parser.error("Profiling requires at least two samples and nonnegative warmup.")
    capture(args.artifact.resolve(), args.output.resolve(), args.steps, args.warmup, args.kernel, args.program)
