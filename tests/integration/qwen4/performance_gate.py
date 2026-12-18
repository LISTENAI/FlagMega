# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare full-size seeded Qwen4 decode latency with a recorded accelerator baseline."""

import argparse
import json
import math
import os
import re
from pathlib import Path
import shlex
from statistics import median
import subprocess
import sys
import tempfile
from shutil import rmtree
import time

DEVICES = {"nvidia-sm90": "cuda:0", "ascend-910": "npu:0"}
QUANTS = {"nvidia-sm90": "IQ4_XS", "ascend-910": "Q4_0"}
ASCEND_TOPOLOGY = "ascend-910c-24aic"
WEIGHT_SEED = 2026
PROMPT_TOKEN = 17
CONTEXT = 128
STEPS = 100
SAMPLES = 5
MAX_SLOWDOWN = 0.10
GPU_NAMES = {
    "NVIDIA H100 80GB HBM3": "h100",
    "NVIDIA H800": "h800",
    "NVIDIA H800 80GB HBM3": "h800",
}


def workload(target):
    return {
        "model": f"Qwen4-35B-A3B {QUANTS[target]} 40-layer random GGUF v1",
        "target": target,
        "topology": ASCEND_TOPOLOGY if target == "ascend-910" else None,
        "weight_seed": WEIGHT_SEED,
        "prompt_token": PROMPT_TOKEN,
        "warmup_tokens": CONTEXT,
        "timed_tokens": STEPS,
        "metric": "synchronized greedy decode ms/token",
    }


def build_artifact(work, target):
    from .full_checkpoint import generate_checkpoint

    print(f"Generating full Qwen4-35B-A3B {QUANTS[target]} weights with seed {WEIGHT_SEED}.", flush=True)
    checkpoint = generate_checkpoint(work / "checkpoint", QUANTS[target], WEIGHT_SEED)
    topology = ["--topology", ASCEND_TOPOLOGY] if target == "ascend-910" else []
    artifact = work / "artifact"
    cli = [sys.executable, "-m", "flagmega"]
    for command in (
        ["compile", "--model", str(checkpoint), "--full-model", "--mode", "decode-1", "--target", target, *topology,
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
    if (manifest["target"], manifest["status"]) != (target, "executable"):
        raise RuntimeError(f"Expected an executable artifact for {target}.")
    rmtree(checkpoint.parent)
    return manifest


def device_info(torch, target):
    if target == "ascend-910":
        import torch_npu

        if torch.npu.device_count() != 1:
            raise ValueError("Expose one Ascend 910C to the Qwen4 gate.")
        props = torch.npu.get_device_properties(0)
        if (not props.name.startswith("Ascend910") or props.cube_core_num != 24 or props.vector_core_num != 48
                or props.total_memory < 60 * 1024**3):
            raise ValueError(f"The Qwen4 gate requires a 64 GB Ascend 910C with 24 Cube cores, got {props}.")
        report = subprocess.check_output(["npu-smi", "info"], text=True)
        driver = re.search(r"\bVersion:\s*([\w.]+)", report)
        if driver is None:
            raise RuntimeError("Could not read the NPU driver version from npu-smi.")
        return {
            "gpu": props.name,
            "driver": driver[1],
            "pytorch": torch.__version__,
            "torch_npu": torch_npu.__version__,
            "cann": torch.version.cann,
            "cube_cores": props.cube_core_num,
            "vector_cores": props.vector_core_num,
        }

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


def decode(artifact, mode, target):
    import torch
    from flagmega.runtime import load

    device = DEVICES[target]
    if target == "ascend-910":
        import torch_npu  # noqa: F401

    accelerator = getattr(torch, device.split(":")[0])
    with torch.inference_mode(), load(artifact, device=device) as runtime:
        state = runtime.create_state()
        input_ids = torch.tensor([PROMPT_TOKEN], dtype=torch.int32, device=device)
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
        accelerator.synchronize()
        start = time.perf_counter()
        for _ in range(STEPS):
            step()
        accelerator.synchronize()
        return (time.perf_counter() - start) * 1000 / STEPS


def run_sample(artifact, mode, target):
    command = [sys.executable, "-m", "tests.integration.qwen4.performance_gate",
               "--artifact", str(artifact), "--mode", mode, "--target", target]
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


def measure(work, target):
    artifact = work / "artifact"
    manifest = build_artifact(work, target)
    checked = run_sample(artifact, "check", target)
    print(f"Verified finite logits and greedy sampling for {checked} tokens.", flush=True)
    samples = []
    for _ in range(SAMPLES):
        latency = run_sample(artifact, "measure", target)
        samples.append(latency)
        print(f"Sample {len(samples)}: {latency:.6f} ms/token", flush=True)
    median_latency(samples)
    return manifest["semantic_hash"], samples


def record_baseline(args, work, hardware):
    artifact_hash, samples = measure(work, args.target)
    source = "Local measurement"
    if os.environ.get("GITHUB_ACTIONS") == "true":
        source = f"{os.environ['GITHUB_SERVER_URL']}/{os.environ['GITHUB_REPOSITORY']}/actions/runs/{os.environ['GITHUB_RUN_ID']}"
    baseline = {
        "source": source,
        "workload": workload(args.target),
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

    hardware = device_info(torch, args.target)
    baseline = json.loads(args.baseline.read_text())
    if baseline["workload"] != workload(args.target):
        raise ValueError("Qwen4 workload differs from the performance baseline.")
    if args.target == "ascend-910":
        match = ("gpu", "cube_cores", "vector_cores", "cann", "torch_npu", "driver", "pytorch")
    else:
        if GPU_NAMES[hardware["gpu"]] != GPU_NAMES.get(baseline["gpu"]):
            raise ValueError(f"No Qwen4 performance baseline for {hardware['gpu']} in {args.baseline}.")
        match = ("application_clocks_mhz",)
    expected = {key: baseline[key] for key in match}
    if expected != {key: hardware[key] for key in match}:
        raise ValueError(f"Qwen4 baseline requires {expected}, got {hardware}.")
    reference = baseline["samples_ms_per_token"]
    reference_median = median_latency(reference)
    artifact_hash, samples = measure(work, args.target)
    candidate_median = median_latency(samples)
    slowdown = candidate_median / reference_median - 1
    summary = (
        f"### FlagMega Qwen4-35B-A3B {QUANTS[args.target]} decode performance\n\n"
        f"- Candidate hardware and software {json.dumps(hardware)}\n"
        f"- 40-layer GGUF, seed {WEIGHT_SEED}, greedy from token {PROMPT_TOKEN}\n"
        f"- Synchronized host time for {STEPS} decode steps after {CONTEXT} warmup tokens\n"
        f"- Baseline {baseline['source']}, FlagTree `{baseline['flagtree_revision']}` ({baseline['flagtree_build']}), "
        f"FlagMega `{baseline['flagmega_revision']}`, artifact `{baseline['artifact_semantic_hash']}`, "
        f"hardware and software {json.dumps({key: baseline[key] for key in hardware})}\n"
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
            "target": args.target,
            "baseline_median_ms_per_token": reference_median,
            "candidate_median_ms_per_token": candidate_median,
            "max_slowdown": MAX_SLOWDOWN,
        }) + "\n", encoding="utf-8")
    if candidate_median > reference_median * (1 + MAX_SLOWDOWN):
        raise SystemExit("Qwen4 decode performance regressed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=DEVICES, default="nvidia-sm90")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--record-baseline", type=Path, help="Write raw measurements to this path")
    parser.add_argument("--flagtree-build", help="Describe the FlagTree build when recording a baseline")
    parser.add_argument("--result-json", type=Path, help="Write the gate measurements for CI")
    parser.add_argument("--candidate-revision")
    parser.add_argument("--candidate-flagmega")
    parser.add_argument("--artifact", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--mode", choices=("check", "measure"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.artifact and args.mode:
        print(json.dumps(decode(args.artifact, args.mode, args.target)), flush=True)
    elif not args.artifact and not args.mode and args.candidate_revision and args.candidate_flagmega:
        with tempfile.TemporaryDirectory(prefix="flagmega-qwen4-gate-") as directory:
            work = Path(directory)
            if args.record_baseline:
                if not args.flagtree_build:
                    parser.error("--record-baseline requires --flagtree-build.")
                import torch

                record_baseline(args, work, device_info(torch, args.target))
            else:
                if args.baseline is None:
                    suffix = "_ascend_910c" if args.target == "ascend-910" else ""
                    args.baseline = Path(__file__).with_name(f"performance_baseline{suffix}.json")
                run_gate(args, work)
    else:
        parser.error("The gate requires --candidate-revision and --candidate-flagmega.")


if __name__ == "__main__":
    main()
