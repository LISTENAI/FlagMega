#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Measure uncached full T2I requests against the pinned LightX2V median."""

import argparse
import json
import shlex
import subprocess
import sys
import time
from math import isfinite
from pathlib import Path

import torch
import triton

from build_t2i_suite import HERE, PHASES, REFERENCE_DIR, TARGET, VISUAL_TOKENS, WORKLOAD, read_workload, verify_suite
from numerics_t2i import digest, prepare_pipeline

BOUNDARY = (
    "Warm uncached T2I wall clock through CUDA synchronize, including CPU request work, "
    "text prefill, condition prefill, 40 Euler denoise steps, VAE decode and GPU RGBA conversion. "
    "Excludes load, JIT, CUDA-graph capture, warmup, disk output and validation."
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--workload", type=Path, default=WORKLOAD)
    parser.add_argument("--reference", type=Path, default=REFERENCE_DIR / "reference_tensors.pt")
    parser.add_argument("--sota-baseline", type=Path, default=REFERENCE_DIR / "sota_baseline.json")
    parser.add_argument("--numerics", type=Path, required=True, help="Passing numerics_t2i.py report.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--runs", type=int, default=2,
                        help="Timed requests. A three-run benchmark stops after two if the first exceeds 90 s.")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--flagtree", type=Path, default=Path("/mnt/home-nas/work/repo/flagtree"))
    args = parser.parse_args()
    if args.runs < 2 or args.warmup < 0:
        parser.error("--runs must be at least two and --warmup must be nonnegative.")
    suite = verify_suite(args.suite)
    gate = json.loads(args.numerics.read_text())
    if (gate.get("ok") is not True or gate.get("artifacts") != suite["artifacts"]
            or digest(args.workload) != gate.get("workload_sha256")
            or digest(args.reference) != gate.get("reference_sha256")):
        raise ValueError("Expected a passing numerical report for this artifact suite, workload and reference.")
    workload = read_workload(args.workload, suite)
    baseline = json.loads(args.sota_baseline.read_text())
    sota_ms = baseline["median_e2e_ms"]
    if not isfinite(sota_ms) or sota_ms <= 0:
        raise ValueError("LightX2V median latency must be finite and positive.")
    torch.cuda.set_device(args.device)
    revision = subprocess.check_output(["git", "-C", str(args.flagtree), "rev-parse", "HEAD"], text=True).strip()
    compiler_revision = subprocess.check_output(["git", "-C", str(HERE), "rev-parse", "HEAD"], text=True).strip()
    driver = subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                     text=True).splitlines()[0]
    report = {
        "command": shlex.join(sys.orig_argv),
        "target": TARGET, "backend": "triton", "artifacts": suite["artifacts"], "flagtree_revision": revision,
        "flagmega_revision": compiler_revision, "torch": torch.__version__, "triton": triton.__version__,
        "device": torch.cuda.get_device_name(args.device), "driver": driver, "boundary": BOUNDARY, "unit": "%",
        "per_stage_boundary": "Elapsed CUDA events on the pipeline stream, including gaps between launches.",
        "workload_sha256": gate["workload_sha256"], "reference_sha256": gate["reference_sha256"],
        "sota_baseline_sha256": digest(args.sota_baseline), "sota_median_e2e_ms": sota_ms,
        "e2e_total_ms": [], "runs": [], "runs_ms": [], "attempts": [],
        "per_stage_ms": [], "warmup_attempts": [],
        "environment": {"gpu": torch.cuda.get_device_name(args.device), "driver": driver,
                        "torch": torch.__version__, "flagtree": revision},
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    with prepare_pipeline(args.suite, workload, args.device) as run:
        for index in range(1, args.warmup + 1):
            warmup = {"index": index, "status": "succeeded"}
            try:
                run()
            except Exception as error:
                warmup.update(status="failed", error=f"{type(error).__name__}: {error}")
                raise
            finally:
                report["warmup_attempts"].append(warmup)
                args.output.write_text(json.dumps(report, indent=2) + "\n")
                print(json.dumps({"warmup": warmup}), flush=True)
        events = [torch.cuda.Event(enable_timing=True) for _ in range(len(PHASES) + 1)]
        for event in events:
            event.record()
        torch.cuda.synchronize(args.device)

        def mark(index):
            events[index].record()

        for index in range(1, args.runs + 1):
            try:
                start = time.perf_counter_ns()
                rgba = run(mark=mark)
                elapsed = (time.perf_counter_ns() - start) / 1e6
                del rgba
                phases = {name: events[i].elapsed_time(events[i + 1]) for i, name in enumerate(PHASES)}
                report["e2e_total_ms"].append(elapsed)
                report["runs"].append(100.0 * sota_ms / elapsed)
                report["runs_ms"].append(elapsed / VISUAL_TOKENS)
                report["per_stage_ms"].append(phases)
                attempt = {"index": index, "status": "succeeded", "e2e_ms": elapsed, "per_stage_ms": phases}
            except Exception as error:
                attempt = {"index": index, "status": "failed", "error": f"{type(error).__name__}: {error}"}
            report["attempts"].append(attempt)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            print(json.dumps(attempt), flush=True)
            if (args.runs == 3 and index == 2 and report["e2e_total_ms"]
                    and report["e2e_total_ms"][0] > 90_000):
                break
    return 0 if len(report["runs"]) == len(report["attempts"]) and len(report["runs"]) >= 2 else 1


if __name__ == "__main__":
    raise SystemExit(main())
