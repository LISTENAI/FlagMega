# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare Qwen3-1.7B BF16 decode latency with a recorded baseline."""

import argparse
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

from build_performance_artifact import PROFILE, WEIGHT_SEED, build_artifact

PROMPT_TOKEN = 9707
CONTEXT = 128
STEPS = 100
SAMPLES = 5
MAX_SLOWDOWN = 0.10
BASELINE_PATH = Path(__file__).with_name("performance_baseline.json")
WORKLOAD = {
    "model": "Qwen3-1.7B BF16",
    "numerical_profile": PROFILE,
    "weight_seed": WEIGHT_SEED,
    "prompt_token": PROMPT_TOKEN,
    "warmup_tokens": CONTEXT,
    "timed_tokens": STEPS,
    "metric": "synchronized greedy decode ms/token",
}


def target_for_device(torch):
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one GPU to the FlagMega performance gate.")
    props = torch.cuda.get_device_properties(0)
    if torch.version.hip:
        architecture = props.gcnArchName.split(":", 1)[0]
        if architecture in {"gfx1100", "gfx1201"}:
            return f"amd-{architecture}"
    elif torch.cuda.get_device_capability(0) == (9, 0):
        return "nvidia-sm90"
    raise RuntimeError(f"The Qwen3-1.7B gate has no target for {props.name}.")


def decode(artifact, mode):
    import torch
    from flagmega.runtime import load

    with torch.inference_mode():
        runtime = load(artifact, device="cuda:0")
        try:
            state = runtime.create_state()
            input_ids = torch.tensor([PROMPT_TOKEN], dtype=torch.int32, device="cuda:0")
            logits, next_token = runtime.create_outputs()
            runtime.prepare(input_ids, state, logits=logits, next_token=next_token)

            def step():
                runtime.run_into(logits, next_token, input_ids, state)
                input_ids.copy_(next_token.reshape_as(input_ids))

            if mode == "check":
                finite = torch.empty(CONTEXT + STEPS, dtype=torch.bool, device="cuda:0")
                greedy = torch.empty_like(finite)
                for index in range(CONTEXT + STEPS):
                    step()
                    finite[index].copy_(torch.isfinite(logits).all())
                    greedy[index].copy_((input_ids == logits.argmax(dim=-1)).all())
                if not finite.all().item():
                    raise RuntimeError(f"Non-finite logits in {artifact}.")
                if not greedy.all().item():
                    raise RuntimeError(f"Greedy decode disagrees with logits in {artifact}.")
                return len(finite)

            # Fill the KV cache and warm up before starting the timer.
            for _ in range(CONTEXT):
                step()
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(STEPS):
                step()
            torch.cuda.synchronize()
            return (time.perf_counter() - start) * 1000 / STEPS
        finally:
            runtime.close()


def run_sample(artifact, mode):
    command = [sys.executable, str(Path(__file__).resolve()), "--artifact", str(artifact), "--mode", mode]
    result = subprocess.run(command, stdout=subprocess.PIPE, text=True, check=False)
    if result.returncode:
        print(result.stdout, file=sys.stderr)
        raise SystemExit(result.returncode)
    return json.loads(result.stdout.splitlines()[-1])


def median_latency(samples):
    if len(samples) != SAMPLES:
        raise ValueError(f"The gate requires {SAMPLES} samples per revision.")
    if any(type(value) not in (int, float) or not math.isfinite(value) or value <= 0 for value in samples):
        raise ValueError("All latency samples must be finite and positive.")
    return statistics.median(samples)


def compare_latency(baseline, candidate):
    baseline_median = median_latency(baseline)
    candidate_median = median_latency(candidate)
    return candidate_median / baseline_median - 1, candidate_median > baseline_median * (1 + MAX_SLOWDOWN)


def load_baseline(path, target, gpu_name):
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["workload"] != WORKLOAD:
        raise ValueError(f"Performance baseline workload in {path} does not match this gate.")
    for baseline in data["baselines"]:
        if (baseline["target"], baseline["gpu_name"]) == (target, gpu_name):
            median_latency(baseline["samples_ms_per_token"])
            return baseline
    raise ValueError(f"No performance baseline for {target} with GPU name {gpu_name!r} in {path}.")


def run_gate(args, work):
    import torch

    target = target_for_device(torch)
    gpu_name = torch.cuda.get_device_name(0)
    baseline = load_baseline(args.baseline, target, gpu_name)
    artifact = work / "artifact"
    checked = build_artifact(artifact, target)

    checked_tokens = run_sample(artifact, "check")
    print(f"Verified finite logits and greedy sampling for {checked_tokens} tokens.", flush=True)
    candidate = []
    for _ in range(SAMPLES):
        latency = run_sample(artifact, "measure")
        candidate.append(latency)
        print(f"Candidate sample {len(candidate)}: {latency:.6f} ms/token", flush=True)

    reference = baseline["samples_ms_per_token"]
    slowdown, regressed = compare_latency(reference, candidate)
    reference_median = median_latency(reference)
    candidate_median = median_latency(candidate)
    gpu_runtime = f"ROCm {torch.version.hip}" if torch.version.hip else f"CUDA {torch.version.cuda}"
    summary = ("### FlagMega Qwen3-1.7B decode performance\n\n"
               f"- GPU: {gpu_name or baseline['hardware']} (`{target}`), PyTorch {torch.__version__}, {gpu_runtime}\n"
               f"- Candidate artifact: `{checked['semantic_hash']}`, random BF16 weights (seed `{WEIGHT_SEED}`), "
               f"greedy from token `{PROMPT_TOKEN}`\n"
               f"- Boundary: synchronized host time for {STEPS} decode steps after {CONTEXT} warmup tokens, "
               "including in-device greedy feedback. Excludes loading, JIT, state allocation and warmup.\n"
               f"- Recorded baseline: {baseline['hardware']}, PyTorch {baseline['pytorch']}, {baseline['gpu_runtime']}, "
               f"FlagTree `{baseline['flagtree_revision']}`, FlagMega `{baseline['flagmega_revision']}`, "
               f"artifact `{baseline['artifact_semantic_hash']}`, [CI run]({baseline['source']})\n"
               f"- Baseline: {reference} ms/token (median {reference_median:.6f})\n"
               f"- Candidate: FlagTree `{args.candidate_revision}`, FlagMega `{args.candidate_flagmega}`, "
               f"{candidate} ms/token (median {candidate_median:.6f})\n"
               f"- Median change: {slowdown:+.2%}. Maximum permitted slowdown: {MAX_SLOWDOWN:.0%}.\n")
    print(summary, flush=True)
    if summary_path := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary_path, "a", encoding="utf-8") as output:
            output.write(summary)
    if args.result_json:
        args.result_json.write_text(json.dumps({
            "gpu": gpu_name or baseline["hardware"],
            "target": target,
            "baseline_median_ms_per_token": reference_median,
            "candidate_median_ms_per_token": candidate_median,
            "max_slowdown": MAX_SLOWDOWN,
        }) + "\n", encoding="utf-8")
    if regressed:
        raise SystemExit("FlagMega example decode performance regressed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=BASELINE_PATH)
    parser.add_argument("--result-json", type=Path, help="Write the gate measurements for CI")
    parser.add_argument("--candidate-revision")
    parser.add_argument("--candidate-flagmega")
    parser.add_argument("--artifact", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--mode", choices=("check", "measure"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.artifact and args.mode:
        print(json.dumps(decode(args.artifact, args.mode)), flush=True)
    elif not args.artifact and not args.mode and args.candidate_revision and args.candidate_flagmega:
        with tempfile.TemporaryDirectory(prefix="flagmega-example-") as work:
            run_gate(args, Path(work))
    else:
        parser.error("The gate requires --candidate-revision and --candidate-flagmega.")


if __name__ == "__main__":
    main()
