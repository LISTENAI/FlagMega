#!/usr/bin/env python3
"""Measure one kernel with the pinned llama.cpp performance harness."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import statistics
import subprocess
import sys


_WORK_DIR = Path(__file__).resolve().parents[1]
_PINNED_CASES = Path("optimize/jobs/j1796672432-c722/cases.json")
PER_RUN = re.compile(r"(?<!\S)(\S+)\s+(us|ms)/run\b")


def default_cases_path(work_dir: Path = _WORK_DIR) -> Path:
    local_cases = work_dir / ".local" / _PINNED_CASES
    legacy_cases = work_dir / _PINNED_CASES
    if not local_cases.is_file() and legacy_cases.is_file():
        return legacy_cases
    return local_cases


DEFAULT_CASES = default_cases_path()


def parse_timing(output, case):
    prefix = f"{case['op']}({case['filter_prefix']}"
    matches = []
    for line in output.splitlines():
        workload, separator, metrics = line.lstrip().partition("):")
        if separator and workload.startswith(prefix):
            timing = PER_RUN.search(metrics)
            if timing:
                matches.append((workload + ")", line, timing))

    if len(matches) != 1:
        raise ValueError(f"expected one timing line for {prefix}, found {len(matches)}")
    workload, line, timing = matches[0]
    number, unit = timing.groups()
    latency_ms = float(number) / (1000 if unit == "us" else 1)
    if not math.isfinite(latency_ms) or latency_ms <= 0:
        raise ValueError(f"invalid latency in harness line: {line}")
    return workload, latency_ms, line


def invoke(argv, notes):
    command = shlex.join(argv)
    try:
        process = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    except OSError as error:
        notes.append(f"{command} (could not start: {error})")
        raise
    notes.append(f"{command} (exit {process.returncode})")
    return process


def leased_gpu(notes):
    visibility = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    device = visibility.split(",", 1)[0].strip()
    if not device:
        raise ValueError("CUDA_VISIBLE_DEVICES must name the leased GPU for CUDA0")
    notes.append(f"CUDA_VISIBLE_DEVICES={shlex.quote(visibility)}")
    process = invoke(
        ["nvidia-smi", "-i", device, "--query-gpu=name,uuid,driver_version",
         "--format=csv,noheader"],
        notes,
    )
    process.check_returncode()
    rows = csv.reader(process.stdout.decode().splitlines(), skipinitialspace=True)
    (gpu, uuid, driver), = rows
    if gpu != "NVIDIA H800":
        raise ValueError(f"expected NVIDIA H800 for CUDA0, got {gpu}")
    return {"gpu": gpu, "gpu_uuid": uuid, "gpu_driver": driver}


def measure_case(case, repeats, job_dir, files, notes):
    argv = case["argv"]
    backend_index = argv.index("-b")
    if argv[backend_index + 1 : backend_index + 2] != ["CUDA0"]:
        raise ValueError(f"{case['case_id']} must use the leased backend (-b CUDA0)")
    binary = Path(argv[0])
    digest = hashlib.sha256(binary.read_bytes()).hexdigest()
    revision = case["harness_reference"].split(":", 1)[0].removeprefix("llama.cpp@")
    notes.append(
        f"{case['case_id']}: {case['boundary']}\n"
        f"Implementation: {case['implementation_selected']} ({case['implementation_source']})"
    )

    runs = []
    workload = None
    for repeat in range(1, repeats + 1):
        process = invoke(argv, notes)
        log = Path("harness") / f"{case['case_id']}-{repeat}.log"
        (job_dir / log).write_bytes(process.stdout)
        files.append(log.as_posix())
        process.check_returncode()
        shape, latency_ms, line = parse_timing(process.stdout.decode(errors="replace"), case)
        notes.append(line)
        if workload is not None and shape != workload:
            raise ValueError(f"workload changed across repeats for {case['case_id']}")
        workload = shape
        runs.append(latency_ms)

    return {
        "unit": "ms",
        "metric": "latency_ms",
        "direction": "lower",
        "statistic": "median",
        "boundary": case["boundary"],
        "workload": workload,
        "runs": runs,
        "environment": {"llama_cpp_revision": revision, "harness": f"{binary} (sha256: {digest})"},
    }


def write_json(path, document):
    path.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel", required=True, help="kernel_id from the case definitions")
    parser.add_argument("--job-dir", required=True, type=Path, help="where to write job receipts")
    parser.add_argument("--cases", type=Path, default=default_cases_path(), help="pinned cases.json")
    parser.add_argument("--repeats", type=int, default=3, help="independent harness runs per case")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")

    job_dir = args.job_dir
    (job_dir / "harness").mkdir(parents=True, exist_ok=True)
    runs_path = job_dir / "runs.json"
    runs_path.unlink(missing_ok=True)
    notes = [f"Cases: {args.cases.resolve()}"]
    files = []
    median_ms = None
    try:
        definitions = json.loads(args.cases.read_text(encoding="utf-8"))
        cases = [case for case in definitions if case["kernel_id"] == args.kernel]
        if not cases:
            raise ValueError(f"no cases for kernel {args.kernel!r}")
        primary_cases = [case for case in cases if case["primary_for_kernel"]]
        if len(primary_cases) != 1:
            raise ValueError(f"expected one primary case for kernel {args.kernel!r}")
        primary_id = primary_cases[0]["case_id"]
        gpu = leased_gpu(notes)

        measurements = {}
        summaries = []
        for case in cases:
            case_id = case["case_id"]
            measurement = measure_case(case, args.repeats, job_dir, files, notes)
            measurement["environment"] = {**gpu, **measurement["environment"]}
            measurements[case_id] = measurement
            median = statistics.median(measurement["runs"])
            summaries.append(f"{case_id} median {median:g} ms ({args.repeats} runs)")

        primary = measurements[primary_id]
        median_ms = statistics.median(primary["runs"])
        write_json(runs_path, primary)
        files.insert(0, runs_path.name)
        status = "succeeded"
        summary = "; ".join(summaries)
    except (KeyError, OSError, ValueError, subprocess.CalledProcessError) as error:
        status = "failed"
        summary = str(error)

    write_json(job_dir / "result.json", {
        "status": status,
        "summary": summary,
        "kernel": args.kernel,
        "median_ms": median_ms,
        "files": files,
        "notes": "\n".join(notes),
    })
    print(summary, file=sys.stdout if status == "succeeded" else sys.stderr)
    return 0 if status == "succeeded" else 1


if __name__ == "__main__":
    sys.exit(main())
