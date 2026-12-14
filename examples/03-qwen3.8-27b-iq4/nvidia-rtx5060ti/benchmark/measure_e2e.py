#!/usr/bin/env python3
"""Run numerics.py check + benchmark.py and emit runs.json + result.json in --job-dir."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--work-dir", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--job-dir", type=Path, default=None)
    args = parser.parse_args()

    job_dir = args.job_dir or Path(os.environ["FLAGMEGA_JOB_DIR"])
    job_dir.mkdir(parents=True, exist_ok=True)
    artifact = args.artifact.resolve()
    work_dir = args.work_dir.resolve()
    bench_dir = work_dir / "benchmark" if (work_dir / "benchmark" / "numerics.py").is_file() else work_dir
    prompts = bench_dir / "prompts.json"
    reference = bench_dir / "reference_tokens.json"

    num_cmd = [
        sys.executable,
        str(bench_dir / "numerics.py"),
        "check",
        str(artifact),
        "--prompts",
        str(prompts),
        "--reference",
        str(reference),
        "--device",
        args.device,
    ]
    num_proc = subprocess.run(num_cmd, capture_output=True, text=True, check=True)
    numerics = json.loads(num_proc.stdout)
    (job_dir / "numerics.json").write_text(json.dumps(numerics, indent=2) + "\n")
    if numerics.get("numerics") != "pass":
        raise RuntimeError(f"Numerical gate failed: {json.dumps(numerics)}")

    runs_path = job_dir / "runs.json"
    bench_cmd = [
        sys.executable,
        str(bench_dir / "benchmark.py"),
        str(artifact),
        "--prompts",
        str(prompts),
        "--device",
        args.device,
        "--runs",
        str(args.runs),
        "--runs-json",
        str(runs_path),
    ]
    subprocess.run(bench_cmd, check=True)
    runs_doc = json.loads(runs_path.read_text())

    result = {
        "status": "succeeded",
        "summary": f"Pure Triton-TLE E2E runs: {runs_doc['runs']}% ({runs_doc['runs_ms']} ms/tok)",
        "numerics": "pass",
        "runs_file": "runs.json",
        "artifact": str(artifact),
        "files": [],
        "notes": json.dumps({"first_token": numerics.get("first_token"), "runs_ms": runs_doc.get("runs_ms")}),
    }
    (job_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
