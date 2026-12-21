#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Measure host-visible batch-one prefill and greedy decode for FlagMega artifacts."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import shlex
from statistics import median
import subprocess
import sys
from threading import Event
from time import perf_counter_ns

PROMPT_LENGTHS = (1024, 32, 128, 2048)
GEN_LEN = 64
PROMPTS = Path(__file__).resolve().parent / "prompts.json"
METRIC = "prefill_tokens_per_s"


def add_benchmark_options(parser):
    parser.add_argument("--prompts", type=Path, default=PROMPTS)
    parser.add_argument("--prompt-len", type=int, choices=PROMPT_LENGTHS, action="append",
                        help="Select a prompt length. Repeat to select multiple lengths.")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runs-json", type=Path, help="Write throughput runs at P=1024 or the first selected length.")


def read_prompts(args):
    prompts = json.loads(args.prompts.read_text())
    selected = dict.fromkeys(args.prompt_len or PROMPT_LENGTHS)
    for length in selected:
        tokens = prompts[str(length)]
        if len(tokens) != length or any(type(token) is not int or token < 0 for token in tokens):
            raise ValueError(f"Prompt {length} requires {length} nonnegative integer token IDs.")
    return {length: prompts[str(length)] for length in selected}


def nvidia_query(device, fields):
    return subprocess.check_output(
        ["nvidia-smi", "-i", device, f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
        text=True, timeout=5,
    ).strip()


def gpu_environment(device):
    gpu, driver, uuid = nvidia_query(device, "name,driver_version,uuid").split(", ")
    return {"gpu": gpu, "driver": driver, "gpu_uuid": uuid}


def sample_vram(device, stop):
    peak = int(nvidia_query(device, "memory.used"))
    while not stop.wait(0.25):
        peak = max(peak, int(nvidia_query(device, "memory.used")))
    return peak


@contextmanager
def track_vram(device):
    stop = Event()
    peak = [int(nvidia_query(device, "memory.used"))]
    with ThreadPoolExecutor(max_workers=1) as executor:
        sample = executor.submit(sample_vram, device, stop)
        try:
            yield peak
        finally:
            stop.set()
            peak[0] = max(peak[0], sample.result(), int(nvidia_query(device, "memory.used")))


def timing_metrics(prompt_len, start, first, last):
    ttft_ms = (first - start) / 1_000_000
    decode_ms = (last - first) / 1_000_000
    return {
        "ttft_ms": ttft_ms,
        METRIC: 1000.0 * prompt_len / ttft_ms,
        "decode_tokens_per_s": 1000.0 * (GEN_LEN - 1) / decode_ms,
    }


def valid_tokens(tokens, vocab_size):
    return len(tokens) == GEN_LEN and all(type(token) is int and 0 <= token < vocab_size for token in tokens)


def write_json(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")


def benchmark(args, prompts, document, generate, vocab_size, *, require_deterministic=True):
    document.update({
        "command": shlex.join([sys.executable, *sys.argv]),
        "prompts_path": str(args.prompts.resolve()),
        "prompts_sha256": sha256(args.prompts.read_bytes()).hexdigest(),
        "batch_size": 1,
        "sampling": "greedy",
        "gen_len": GEN_LEN,
        "decode_intervals": GEN_LEN - 1,
        "warmup_runs_per_prompt": 1,
        "measurement_boundary": "prefill start to host-visible first token, then first to last host-visible token",
        "vram_measurement": "peak sampled GPU memory.used during each measured run, in MiB",
        "summary_statistic": "median, except peak_vram_mib uses max",
        "numerics": "pending",
        "prompts": {},
    })
    all_valid = True
    for length, prompt in prompts.items():
        print(f"P={length}: warming up", file=sys.stderr, flush=True)
        warmup = generate(prompt, warmup=True)
        if not valid_tokens(warmup["token_ids"], vocab_size):
            raise RuntimeError(f"Invalid warmup token IDs for P={length}: {warmup['token_ids']}")
        runs = []
        entry = {"runs": runs}
        document["prompts"][length] = entry
        for index in range(1, args.runs + 1):
            with track_vram(document["environment"]["gpu_uuid"]) as peak:
                run = generate(prompt, warmup=False)
            run.update(run=index, peak_vram_mib=peak[0])
            runs.append(run)
            print(json.dumps({
                "prompt_len": length, "run": index,
                "ttft_ms": run["ttft_ms"], METRIC: run[METRIC],
                "decode_tokens_per_s": run["decode_tokens_per_s"],
            }), file=sys.stderr, flush=True)
            write_json(args.output, document)
        for field in ("ttft_ms", METRIC, "decode_tokens_per_s", "prefill_ms"):
            if field in runs[0]:
                entry[field] = median(run[field] for run in runs)
        entry["peak_vram_mib"] = max(run["peak_vram_mib"] for run in runs)
        valid = all(valid_tokens(run["token_ids"], vocab_size) for run in runs)
        deterministic = all(run["token_ids"] == warmup["token_ids"] for run in runs)
        entry["greedy_deterministic"] = deterministic
        entry["numerics"] = "pass" if (valid and (deterministic or not require_deterministic)) else "fail"
        all_valid &= entry["numerics"] == "pass"

    document["peak_vram_mib"] = max(entry["peak_vram_mib"] for entry in document["prompts"].values())
    document["numerics"] = "pass" if all_valid else "fail"
    write_json(args.output, document)
    if args.runs_json:
        length = 1024 if 1024 in prompts else next(iter(prompts))
        runs = document["prompts"][length]["runs"]
        write_json(args.runs_json, {
            "command": document["command"],
            "environment": document["environment"],
            "metric": METRIC,
            "unit": "tokens/s",
            "prompt_len": length,
            "runs": [run[METRIC] for run in runs],
            "runs_ms": [run["ttft_ms"] for run in runs],
        })
    if not all_valid:
        raise RuntimeError(f"Token IDs failed validation or greedy determinism. See {args.output}.")


def generate(runtime, prompt_tokens, state, logits, outputs, *, check_logits=None):
    length = len(prompt_tokens)
    prefill = getattr(runtime, "prefill_into", None)
    if callable(prefill):
        output, destination = outputs
        start = perf_counter_ns()
        prefill(logits, output, prompt_tokens, state)
    else:
        output, destination = outputs
        start = perf_counter_ns()
        for index in range(length):
            destination.copy_(prompt_tokens[index:index + 1])
            runtime.run_into(logits, output, destination, state)
            output, destination = destination, output
        output, destination = destination, output
    tokens = [runtime.read_next_token(output, state)]
    first = perf_counter_ns()
    for _ in range(GEN_LEN - 1):
        runtime.run_into(logits, destination, output, state)
        tokens.append(runtime.read_next_token(destination, state))
        if check_logits is not None:
            check_logits(logits)
            check_logits = None
        output, destination = destination, output
    last = perf_counter_ns()
    return {"token_ids": tokens, **timing_metrics(length, start, first, last)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--device", default="cuda:0")
    add_benchmark_options(parser)
    args = parser.parse_args()
    if args.runs < 2:
        parser.error("--runs must be at least 2")
    prompts = read_prompts(args)

    import torch
    import triton

    from flagmega.runtime import load

    artifact = args.artifact.resolve()
    manifest_bytes = (artifact / "artifact.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    gpu_uuid = str(torch.cuda.get_device_properties(args.device).uuid)
    if not gpu_uuid.startswith("GPU-"):
        gpu_uuid = f"GPU-{gpu_uuid}"
    environment = gpu_environment(gpu_uuid)
    environment["torch"] = torch.__version__
    environment["flagtree"] = subprocess.check_output(
        ["git", "-C", str(Path(triton.__file__).resolve().parent), "rev-parse", "HEAD"], text=True,
    ).strip()
    environment["triton_path"] = str(Path(triton.__file__).resolve())
    runtime = load(artifact, device=args.device)
    try:
        state = runtime.create_state()
        logits, token = runtime.create_outputs()
        outputs = token, torch.empty_like(token)
        vocab_size = manifest.get("host_staging", {}).get("vocab_size", logits.shape[-1])
        batched = callable(getattr(runtime, "prefill_into", None))
        first_prompt = next(iter(prompts.values()))
        if not batched:
            first_token = torch.tensor(first_prompt[:1], dtype=token.dtype, device=args.device)
            runtime.prepare(first_token, state, logits=logits, next_token=token)

        def check_logits(value):
            if not torch.isfinite(value).all().item():
                raise RuntimeError("Nonfinite FlagMega warmup decode logits.")

        def run(prompt, *, warmup):
            runtime.reset_state(state, preserve_graphs=True)
            prompt_tokens = torch.tensor(prompt, dtype=token.dtype, device=args.device)
            torch.cuda.synchronize(args.device)
            return generate(runtime, prompt_tokens, state, logits, outputs,
                            check_logits=check_logits if warmup else None)

        benchmark(args, prompts, {
            "engine": "flagmega",
            "artifact": str(artifact),
            "artifact_json_sha256": sha256(manifest_bytes).hexdigest(),
            "target": manifest["target"],
            "stage": manifest.get("stage"),
            "prefill_mode": "batched" if batched else "token_scan",
            "environment": environment,
        }, run, vocab_size)
    finally:
        runtime.close()


if __name__ == "__main__":
    main()
