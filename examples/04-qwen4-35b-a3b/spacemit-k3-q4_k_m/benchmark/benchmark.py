# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Measure warm pp512 and tg128 after the numerical gate passes."""

import argparse
from pathlib import Path
from statistics import median

from board import ARTIFACT, JOB, deploy, environment, execute, pin, write_json
from numerics import gate, inputs, passed_gate

BOUNDARY = ("Warm batch-1 greedy pp512/tg128 with SSD staging on SpacemiT K3, "
            "excluding artifact load, compilation and warmup; no MTP.")


def scenario(samples, tokens, key):
    rates = [tokens * 1e9 / row[key] for row in samples]
    return {"runs": rates, "runs_ms": [1000 / rate for rate in rates], "median": median(rates),
            "tokens": tokens, "unit": "tokens/s"}


def benchmark(artifact, output, runs, warmup):
    prompts, reference = inputs()
    destination, manifest = deploy(artifact)
    numerics = output / "numerics.json"
    if not passed_gate(numerics, artifact, prompts, reference):
        gate(artifact, destination, numerics, prompts=prompts, reference=reference)
    samples, _ = execute(destination, prompts["512"], steps=128, runs=runs, warmup=warmup,
                         run_log=output / "benchmark-samples.jsonl")
    scenarios = {"pp512": scenario(samples, 512, "prefill_ns"), "tg128": scenario(samples, 128, "decode_ns")}
    primary = scenarios["tg128"]
    facts = {
        "runs": primary["runs"], "runs_ms": primary["runs_ms"], "median": primary["median"],
        "scenarios": scenarios, "artifact": str(artifact), "artifact_sha256": pin(artifact)["sha256"],
        "measurement_boundary": BOUNDARY, "status": "succeeded", "numerics": "pass",
        "environment": environment(manifest), "raw_runs": samples,
    }
    write_json(output / "runs.json", facts)
    write_json(output / "result.json", {
        "runs_file": "runs.json",
        **{key: facts[key] for key in ("status", "artifact", "artifact_sha256", "numerics",
                                     "runs", "runs_ms", "scenarios")},
        "summary": "Verified and measured the native SpacemiT K3 candidate.",
        "metrics": {"tg128": primary["median"], "pp512": scenarios["pp512"]["median"]},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, default=ARTIFACT)
    parser.add_argument("--output", type=Path, default=JOB)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    args = parser.parse_args()
    if args.runs < 2 or args.warmup < 1:
        parser.error("K3 baseline requires at least two measured runs and one warmup run.")
    benchmark(args.artifact.resolve(), args.output.resolve(), args.runs, args.warmup)
