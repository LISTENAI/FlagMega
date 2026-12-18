# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Run the selected decode gates and publish a single CI table."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


REPO = Path(__file__).resolve().parents[1]
MODELS = {
    "llama": ("Llama 3.2 1B BF16", ["examples/01-llama3.2-1b/nvidia-h800-bf16/benchmark/random_weights_gate.py"]),
    "qwen3": ("Qwen3-1.7B BF16", ["examples/02-qwen3-1.7b/benchmark/performance_gate.py"]),
    "qwen4": ("Qwen4-35B-A3B IQ4_XS", ["-m", "tests.integration.qwen4.performance_gate"]),
    "qwen4-ascend": ("Qwen4-35B-A3B Q4_0", ["-m", "tests.integration.qwen4.performance_gate", "--target", "ascend-910"]),
}


def run_gates(args):
    rows = [
        "### FlagMega decode gates",
        "",
        f"FlagTree `{args.candidate_revision}` · FlagMega `{args.candidate_flagmega}`",
        "",
        "| Model | GPU and target | Baseline median (ms/token) | Candidate median (ms/token) | Change | Slowdown limit | Result |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    failed = False
    environment = os.environ.copy()
    summary = environment.pop("GITHUB_STEP_SUMMARY", None)
    with tempfile.TemporaryDirectory(prefix="flagmega-perf-results-") as directory:
        for model in args.model:
            name, entrypoint = MODELS[model]
            result_path = Path(directory) / f"{model}.json"
            env = environment.copy()
            if model == "llama":
                env["FLAGTREE_TLE"] = "1"
            elif model == "qwen3":
                env["DIST_DEV"] = "1"
            print(f"Running the {name} decode performance gate", flush=True)
            status = subprocess.run([
                sys.executable, *entrypoint,
                "--candidate-revision", args.candidate_revision,
                "--candidate-flagmega", args.candidate_flagmega,
                "--result-json", str(result_path),
            ], cwd=REPO, env=env).returncode
            if result_path.is_file():
                result = json.loads(result_path.read_text(encoding="utf-8"))
                gpu = f"{result['gpu']} (`{result['target']}`)"
                baseline = result["baseline_median_ms_per_token"]
                candidate = result["candidate_median_ms_per_token"]
                verdict = "Fail" if status else "Pass"
                if baseline is None:
                    verdict = "Fail" if status else "Measured"
                    rows.append(f"| {name} | {gpu} | — | {candidate:.6f} | — | — | {verdict} |")
                else:
                    change = candidate / baseline - 1
                    rows.append(
                        f"| {name} | {gpu} | {baseline:.6f} | {candidate:.6f} | "
                        f"{change:+.2%} | {result['max_slowdown']:.0%} | {verdict} |"
                    )
            else:
                print(f"{name} gate exited with status {status} without a complete measurement.", flush=True)
                rows.append(f"| {name} | — | — | — | — | — | Error |")
                failed = True
            failed |= status != 0

    table = "\n".join(rows) + "\n"
    print(table, end="", flush=True)
    if summary:
        with open(summary, "a", encoding="utf-8") as output:
            output.write(table)
    return int(failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", nargs="+", choices=MODELS, required=True)
    parser.add_argument("--candidate-revision", required=True)
    parser.add_argument("--candidate-flagmega", required=True)
    return run_gates(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
