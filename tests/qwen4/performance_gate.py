# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare seeded Qwen4 IQ4_XS decode latency with a recorded baseline for the visible GPU."""

import argparse
import json
import math
import os
from pathlib import Path
import shlex
from statistics import median
import subprocess
import sys
import tempfile
import time

TARGET = "nvidia-sm90"
WEIGHT_SEED = 2026
PROMPT_TOKEN = 17
CONTEXT = 128
STEPS = 100
SAMPLES = 5
MAX_SLOWDOWN = 0.10
BASELINE_PATH = Path(__file__).with_name("performance_baseline.json")
GPU_NAMES = {
    "NVIDIA H100 80GB HBM3": "h100",
    "NVIDIA H800": "h800",
    "NVIDIA H800 80GB HBM3": "h800",
}
WORKLOAD = {
    "model": "Qwen4 IQ4_XS two-layer GGUF fixture v1",
    "weight_seed": WEIGHT_SEED,
    "prompt_token": PROMPT_TOKEN,
    "warmup_tokens": CONTEXT,
    "timed_tokens": STEPS,
    "metric": "synchronized greedy decode ms/token",
}


def build_artifact(work):
    from .gguf_fixture import build_split_checkpoint

    checkpoint = work / "checkpoint"
    checkpoint.mkdir()
    shards, _, _ = build_split_checkpoint(checkpoint, random_seed=WEIGHT_SEED)
    artifact = work / "artifact"
    cli = [sys.executable, "-m", "flagmega"]
    for command in (
        ["compile", "--model", str(shards[0]), "--full-model", "--mode", "decode-1", "--target", TARGET,
         "--emit-executable", "--no-rdata-cache", "--dump-stages", "none", "--output", str(artifact)],
        ["verify", str(artifact / "ir" / "final.py"), "--expect-stage", "bufferized_tir",
         "--expect-dialect", "bufferized_tir"],
        ["artifact", "verify", str(artifact), "--json"],
    ):
        print(shlex.join([*cli, *command]), flush=True)
        result = subprocess.run([*cli, *command], text=True, capture_output=command[0] == "artifact")
        if result.returncode:
            if result.stdout:
                print(result.stdout, file=sys.stderr, end="")
            if result.stderr:
                print(result.stderr, file=sys.stderr, end="")
            raise SystemExit(result.returncode)
    manifest = json.loads(result.stdout)["artifact"]
    if (manifest["target"], manifest["status"]) != (TARGET, "executable"):
        raise RuntimeError(f"Expected an executable artifact for {TARGET}.")
    return manifest


def device_info(torch):
    if torch.version.hip or torch.cuda.device_count() != 1 or torch.cuda.get_device_capability(0) != (9, 0):
        raise ValueError("Expose one NVIDIA H100 or H800 (SM90) to the Qwen4 gate.")
    props = torch.cuda.get_device_properties(0)
    if (props.name not in GPU_NAMES or props.multi_processor_count != 132
            or props.total_memory < 75 * 1024**3):
        raise ValueError(f"The Qwen4 gate requires an H100 or H800 SXM 80GB, got {props.name}.")
    driver, sm, memory = subprocess.check_output([
        "nvidia-smi", "-i", f"GPU-{props.uuid}",
        "--query-gpu=driver_version,clocks.applications.graphics,clocks.applications.memory",
        "--format=csv,noheader,nounits",
    ], text=True).strip().split(", ")
    return {
        "gpu": props.name, "driver": driver, "pytorch": torch.__version__, "cuda": torch.version.cuda,
        "application_clocks_mhz": [int(clock) if clock.isdecimal() else None for clock in (sm, memory)],
    }


def decode(artifact, mode):
    import torch
    from flagmega.runtime import load

    with torch.inference_mode(), load(artifact, device="cuda:0") as runtime:
        state = runtime.create_state()
        input_ids = torch.tensor([PROMPT_TOKEN], dtype=torch.int32, device="cuda:0")
        logits, next_token = runtime.create_outputs()
        runtime.prepare(input_ids, state, logits=logits, next_token=next_token)

        def step():
            runtime.run_into(logits, next_token, input_ids, state)
            input_ids.copy_(next_token.reshape_as(input_ids))

        if mode == "check":
            for index in range(CONTEXT + STEPS):
                step()
                if not torch.isfinite(logits).all().item():
                    raise RuntimeError(f"Non-finite Qwen4 logits at token {index + 1}.")
                if not torch.equal(input_ids, logits.argmax(dim=-1)):
                    raise RuntimeError(f"Qwen4 greedy decode disagrees with logits at token {index + 1}.")
            return CONTEXT + STEPS

        for _ in range(CONTEXT):
            step()
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(STEPS):
            step()
        torch.cuda.synchronize()
        return (time.perf_counter() - start) * 1000 / STEPS


def run_sample(artifact, mode):
    command = [sys.executable, "-m", "tests.qwen4.performance_gate", "--artifact", str(artifact), "--mode", mode]
    result = subprocess.run(command, stdout=subprocess.PIPE, text=True)
    if result.returncode:
        print(result.stdout, file=sys.stderr, end="")
        raise SystemExit(result.returncode)
    return json.loads(result.stdout.splitlines()[-1])


def median_latency(samples):
    if len(samples) != SAMPLES or any(
        type(value) not in (int, float) or not math.isfinite(value) or value <= 0 for value in samples
    ):
        raise ValueError(f"Expected {SAMPLES} finite positive latency samples per revision.")
    return median(samples)


def measure(work):
    artifact = work / "artifact"
    manifest = build_artifact(work)
    checked = run_sample(artifact, "check")
    print(f"Verified finite logits and greedy sampling for {checked} tokens.", flush=True)
    samples = []
    for _ in range(SAMPLES):
        latency = run_sample(artifact, "measure")
        samples.append(latency)
        print(f"Sample {len(samples)}: {latency:.6f} ms/token", flush=True)
    median_latency(samples)
    return manifest["semantic_hash"], samples


def record_baseline(args, work, hardware):
    artifact_hash, samples = measure(work)
    source = "Local measurement"
    if os.environ.get("GITHUB_ACTIONS") == "true":
        source = f"{os.environ['GITHUB_SERVER_URL']}/{os.environ['GITHUB_REPOSITORY']}/actions/runs/{os.environ['GITHUB_RUN_ID']}"
    baseline = {
        "source": source,
        "workload": WORKLOAD,
        **hardware,
        "flagtree_revision": args.candidate_revision,
        "flagtree_build": args.flagtree_build,
        "flagmega_revision": args.candidate_flagmega,
        "artifact_semantic_hash": artifact_hash,
        "samples_ms_per_token": samples,
    }
    document = json.dumps(baseline, indent=2) + "\n"
    args.record_baseline.write_text(document)
    print(document, end="", flush=True)


def run_gate(args, work):
    import torch

    hardware = device_info(torch)
    baseline = json.loads(args.baseline.read_text())
    if baseline["workload"] != WORKLOAD:
        raise ValueError("Qwen4 workload differs from the performance baseline.")
    if GPU_NAMES[hardware["gpu"]] != GPU_NAMES.get(baseline["gpu"]):
        raise ValueError(f"No Qwen4 performance baseline for {hardware['gpu']} in {args.baseline}.")
    clocks = hardware["application_clocks_mhz"]
    if clocks != baseline["application_clocks_mhz"]:
        raise ValueError(f"GPU application clocks differ from the performance baseline, got {clocks} MHz.")
    reference = baseline["samples_ms_per_token"]
    reference_median = median_latency(reference)
    artifact_hash, samples = measure(work)
    candidate_median = median_latency(samples)
    slowdown = candidate_median / reference_median - 1
    summary = (
        "### FlagMega Qwen4 IQ4_XS synthetic decode performance\n\n"
        f"- {hardware['gpu']} (`{TARGET}`), driver {hardware['driver']}, "
        f"PyTorch {hardware['pytorch']}, CUDA {hardware['cuda']}, application clocks {clocks} MHz (SM, memory)\n"
        f"- Two-layer GGUF fixture, seed {WEIGHT_SEED}, greedy from token {PROMPT_TOKEN}\n"
        f"- Synchronized host time for {STEPS} decode steps after {CONTEXT} warmup tokens\n"
        f"- Baseline {baseline['source']}, FlagTree `{baseline['flagtree_revision']}` ({baseline['flagtree_build']}), "
        f"FlagMega `{baseline['flagmega_revision']}`, artifact `{baseline['artifact_semantic_hash']}`, "
        f"driver {baseline['driver']}, PyTorch {baseline['pytorch']}, CUDA {baseline['cuda']}\n"
        f"- Candidate FlagTree `{args.candidate_revision}`, FlagMega `{args.candidate_flagmega}`, "
        f"artifact `{artifact_hash}`\n"
        f"- Baseline {reference} ms/token, median {reference_median:.6f}\n"
        f"- Candidate {samples} ms/token, median {candidate_median:.6f}\n"
        f"- Median change {slowdown:+.2%}. Maximum slowdown {MAX_SLOWDOWN:.0%}.\n"
    )
    print(summary, flush=True)
    if summary_path := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary_path, "a", encoding="utf-8") as output:
            output.write(summary)
    if args.result_json:
        args.result_json.write_text(json.dumps({
            "gpu": hardware["gpu"],
            "target": TARGET,
            "baseline_median_ms_per_token": reference_median,
            "candidate_median_ms_per_token": candidate_median,
            "max_slowdown": MAX_SLOWDOWN,
        }) + "\n", encoding="utf-8")
    if candidate_median > reference_median * (1 + MAX_SLOWDOWN):
        raise SystemExit("Qwen4 IQ4_XS decode performance regressed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=BASELINE_PATH)
    parser.add_argument("--record-baseline", type=Path, help="Write raw measurements to this path")
    parser.add_argument("--flagtree-build", help="Describe the FlagTree build when recording a baseline")
    parser.add_argument("--result-json", type=Path, help="Write the gate measurements for CI")
    parser.add_argument("--candidate-revision")
    parser.add_argument("--candidate-flagmega")
    parser.add_argument("--artifact", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--mode", choices=("check", "measure"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.artifact and args.mode:
        print(json.dumps(decode(args.artifact, args.mode)), flush=True)
    elif not args.artifact and not args.mode and args.candidate_revision and args.candidate_flagmega:
        with tempfile.TemporaryDirectory(prefix="flagmega-qwen4-gate-") as directory:
            work = Path(directory)
            if args.record_baseline:
                if not args.flagtree_build:
                    parser.error("--record-baseline requires --flagtree-build.")
                import torch

                record_baseline(args, work, device_info(torch))
            else:
                run_gate(args, work)
    else:
        parser.error("The gate requires --candidate-revision and --candidate-flagmega.")


if __name__ == "__main__":
    main()
