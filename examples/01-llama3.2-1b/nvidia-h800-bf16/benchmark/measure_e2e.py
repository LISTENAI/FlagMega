#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Run the numerical gate, then write E2E benchmark results for the optimization job."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

from numerics import BENCH, PROMPTS, REFERENCE, write_json


def run(script, *args, capture=False):
    command = [sys.executable, str(BENCH / script), *map(str, args)]
    print(shlex.join(command), flush=True)
    return subprocess.run(command, stdout=subprocess.PIPE if capture else None, text=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--prompts", type=Path, default=PROMPTS)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--extra-scenarios")
    parser.add_argument("--detail-json", type=Path)
    parser.add_argument("--job-dir", type=Path, default=os.environ.get("FLAGMEGA_JOB_DIR"))
    args = parser.parse_args()
    if args.job_dir is None:
        parser.error("Supply --job-dir or set FLAGMEGA_JOB_DIR")
    if args.runs < 2 or args.warmups < 0:
        parser.error("--runs must be at least two and --warmups must be nonnegative")

    artifact = args.artifact.resolve()
    manifest = artifact / "artifact.json"
    runs_path = args.job_dir / "runs.json"
    numerics_path = args.job_dir / "numerics.json"
    result_path = args.job_dir / "result.json"
    if args.detail_json and args.detail_json.resolve() in {
        path.resolve() for path in (runs_path, numerics_path, result_path)
    }:
        parser.error("--detail-json must be distinct from the job result files")

    result = {"status": "failed", "numerics": "fail", "artifact": str(artifact), "files": []}
    notes = {}
    status = 1
    try:
        digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
        notes["artifact_sha256"] = digest
        numerical_run = run(
            "numerics.py", "check", artifact, "--device", args.device, "--prompts", args.prompts,
            "--reference", args.reference, capture=True,
        )
        print(numerical_run.stdout, end="", flush=True)
        try:
            numerics = json.loads(numerical_run.stdout)
        except json.JSONDecodeError:
            numerics = {"numerics": "fail", "stdout": numerical_run.stdout}
        write_json(numerics_path, numerics)
        result["files"].append(str(numerics_path.resolve()))
        notes.update({key: numerics.get(key) for key in ("candidate_ppl", "hf_ppl", "first_token")})
        if numerical_run.returncode or numerics.get("numerics") != "pass":
            status = numerical_run.returncode or 1
            raise RuntimeError("Numerical gate failed")
        result["numerics"] = "pass"

        if hashlib.sha256(manifest.read_bytes()).hexdigest() != digest:
            raise RuntimeError("Artifact manifest changed after verification")
        options = []
        if args.extra_scenarios is not None:
            options.extend(["--extra-scenarios", args.extra_scenarios])
        if args.detail_json is not None:
            options.extend(["--detail-json", args.detail_json])
        measured = run(
            "benchmark.py", artifact, "--device", args.device, "--prompts", args.prompts,
            "--runs", args.runs, "--warmups", args.warmups, "--runs-json", runs_path, *options,
        )
        if measured.returncode:
            status = measured.returncode
            raise RuntimeError(f"Benchmark exited with status {status}")
        if hashlib.sha256(manifest.read_bytes()).hexdigest() != digest:
            raise RuntimeError("Artifact manifest changed during measurement")
        runs = json.loads(runs_path.read_text())
        if len(runs["runs"]) != args.runs:
            raise RuntimeError("Benchmark did not record the requested number of runs")
        result["files"].extend([str(runs_path.resolve()), str(result_path.resolve())])
        if args.detail_json is not None:
            result["files"].append(str(args.detail_json.resolve()))
        result.update(status="succeeded", runs_file="runs.json",
                      summary=f"FlagMega SM90 Triton-TLE passed the PPL gate and ran at {runs['runs']} tokens/s.")
        status = 0
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        result["summary"] = str(error)
        print(str(error), file=sys.stderr)

    result["notes"] = json.dumps(notes, allow_nan=False)
    write_json(result_path, result)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
