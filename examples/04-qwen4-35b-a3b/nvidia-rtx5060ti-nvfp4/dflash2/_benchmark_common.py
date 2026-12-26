# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Shared workload validation, timing, and reporting for DFlash2 benchmarks."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import shlex
from statistics import mean, median
import subprocess
import sys
from threading import Event

PROMPTS = Path(__file__).with_name("prompts_dflash2.json")
LONGCTX_PROMPTS = Path(__file__).with_name("prompts_longctx.json")
PRIMARY_DECODE = ("conv", "prose", "struct", "p1024")
PREFILL = ("p1024", "p32", "p128", "p2048")
WORKLOADS = tuple(dict.fromkeys((*PRIMARY_DECODE, *PREFILL)))
PREFILL_LENGTHS = {f"p{length}": length for length in (1024, 32, 128, 2048)}
LONGCTX_LENGTHS = {
    "p8k": 8192,
    "p16k": 16384,
    "p32k": 32768,
    "p64k": 65536,
    "p128k": 131072,
    "p256k": 262144,
}
LONGCTX_WORKLOADS = tuple(LONGCTX_LENGTHS)
ALL_WORKLOADS = (*WORKLOADS, *LONGCTX_WORKLOADS)
ALL_LENGTHS = {**PREFILL_LENGTHS, **LONGCTX_LENGTHS}
MEDIAN_FIELDS = ("prefill_tokens_per_s", "ttft_ms", "decode_tokens_per_s")
OPTIONAL_FIELDS = ("rounds", "avg_T", "ms_per_round", "gpu_cache_hit_pct")


def add_options(parser, *, runs=3, allow_single_run=False):
    parser.add_argument("--suite", choices=("default", "longctx"), default="default")
    parser.add_argument("--prompts", type=Path, default=None)
    parser.add_argument("--workload", choices=ALL_WORKLOADS, action="append")
    parser.add_argument("--runs", type=int, default=runs)
    if allow_single_run:
        parser.add_argument("--single-run", action="store_true", help="Permit --runs 1 for a single-run sweep.")
    parser.add_argument("--gen-len", type=int, default=128)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runs-json", type=Path)


def parse_args(parser, *, reference_smoke=False):
    args = parser.parse_args()
    if args.prompts is None:
        longctx = args.suite == "longctx" or (
            args.workload and all(name in LONGCTX_LENGTHS for name in args.workload)
        )
        args.prompts = LONGCTX_PROMPTS if longctx else PROMPTS
    if args.workload is None and args.suite == "longctx":
        args.workload = list(LONGCTX_WORKLOADS)
    smoke = (reference_smoke and args.runs == 1 and args.reference_tokens
             and args.workload and args.runs_json is None)
    single = args.runs == 1 and getattr(args, "single_run", False)
    if args.runs < 2 and not (smoke or single):
        parser.error("--runs must be at least 2")
    if args.gen_len < 2:
        parser.error("--gen-len must be at least 2")
    return args


def valid_tokens(tokens, length, vocab_size=None):
    return (
        isinstance(tokens, list)
        and len(tokens) == length
        and all(type(token) is int and 0 <= token and (vocab_size is None or token < vocab_size) for token in tokens)
    )


def read_prompts(path, selected=None):
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError("Prompt fixtures must be a JSON object.")
    for key, expected in (("primary_decode_workloads", PRIMARY_DECODE), ("prefill_workloads", PREFILL),
                          ("longctx_workloads", LONGCTX_WORKLOADS)):
        if key in data and data[key] != list(expected):
            raise ValueError(f"{key} must be {list(expected)}.")
    prompts = {}
    for name in dict.fromkeys(selected or WORKLOADS):
        tokens = data.get(name)
        if not isinstance(tokens, list) or not tokens or not valid_tokens(
            tokens, ALL_LENGTHS.get(name, len(tokens)),
        ):
            raise ValueError(f"Invalid prompt token IDs or length for {name}.")
        prompts[name] = tokens
    return prompts


def exact_match(tokens, reference, length, vocab_size):
    return valid_tokens(tokens, length, vocab_size) and valid_tokens(reference, length, vocab_size) and tokens == reference


def read_references(path, workloads, length, vocab_size):
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError("Reference tokens must be a JSON object.")
    for name in workloads:
        if not valid_tokens(data.get(name), length, vocab_size):
            raise ValueError(f"Invalid or missing reference token IDs for {name}.")
    return {name: data[name] for name in workloads}


def nvidia_query(device, fields):
    return subprocess.check_output(
        ["nvidia-smi", "-i", device, f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
        text=True, timeout=5,
    ).strip()


def default_gpu():
    return (os.environ.get("CUDA_VISIBLE_DEVICES") or "0").split(",")[0]


def gpu_environment(device):
    gpu, driver, uuid = nvidia_query(device, "name,driver_version,uuid").split(", ")
    return {"gpu": gpu, "driver": driver, "gpu_uuid": uuid, "torch": None, "flagtree": None}


def sample_vram(device, stop):
    peak = 0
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


def timing_metrics(prompt_len, gen_len, start, first, last):
    ttft_ms = (first - start) / 1_000_000
    decode_ms = (last - first) / 1_000_000
    if ttft_ms <= 0 or decode_ms <= 0:
        raise ValueError("Host-visible token timestamps must delimit positive timing intervals.")
    return {
        "ttft_ms": ttft_ms,
        "decode_ms": decode_ms,
        "prefill_tokens_per_s": 1000.0 * prompt_len / ttft_ms,
        "decode_tokens_per_s": 1000.0 * (gen_len - 1) / decode_ms,
    }


def aggregate_runs(workloads, *, subset=False):
    names = tuple(workloads) if subset else PRIMARY_DECODE
    rows = [workloads[name]["runs"] for name in names]
    return [mean(run["decode_tokens_per_s"] for run in group) for group in zip(*rows, strict=True)]


def write_json(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")


def benchmark(args, prompts, document, generate, vocab_size, *, references=None, require_deterministic=True):
    command = [sys.executable, *sys.argv]
    subset = set(prompts) != set(WORKLOADS)
    workloads = {}
    document.setdefault(
        "measurement_boundary", "request start to first host-visible token, then first to last host-visible token",
    )
    document.update(
        command=shlex.join(command),
        argv=command,
        prompts_path=str(args.prompts.resolve()),
        prompts_sha256=sha256(args.prompts.read_bytes()).hexdigest(),
        batch_size=1,
        sampling="greedy",
        gen_len=args.gen_len,
        decode_intervals=args.gen_len - 1,
        warmup_runs_per_workload=1,
        vram_measurement="peak sampled GPU memory.used during each measured run, in MiB",
        primary_decode_workloads=list(prompts if subset else PRIMARY_DECODE),
        numerics="pending",
        workloads=workloads,
    )
    for name, prompt in prompts.items():
        print(f"{name} (P={len(prompt)}): warming up", file=sys.stderr, flush=True)
        warmup = generate(prompt, warmup=True)
        runs = []
        entry = {"prompt_len": len(prompt), "warmup": warmup, "runs": runs}
        workloads[name] = entry
        for index in range(1, args.runs + 1):
            with track_vram(document["environment"]["gpu_uuid"]) as peak:
                run = generate(prompt, warmup=False)
            run.update(run=index, peak_vram_mib=peak[0])
            runs.append(run)
            print(json.dumps({
                "workload": name, "run": index, **{key: run[key] for key in MEDIAN_FIELDS},
                **{key: run[key] for key in OPTIONAL_FIELDS if key in run},
            }), file=sys.stderr, flush=True)
            write_json(args.output, document)
        entry.update({field: median(run[field] for run in runs) for field in MEDIAN_FIELDS})
        entry["peak_vram_mib"] = max(run["peak_vram_mib"] for run in runs)
        valid = all(valid_tokens(run["token_ids"], args.gen_len, vocab_size) for run in (warmup, *runs))
        deterministic = all(run["token_ids"] == warmup["token_ids"] for run in runs)
        entry["greedy_deterministic"] = deterministic
        for field in OPTIONAL_FIELDS:
            if all(field in run for run in runs):
                entry[field] = median(run[field] for run in runs)
        print(json.dumps({"workload": name, "det": deterministic, **{key: entry[key] for key in
                         (*MEDIAN_FIELDS, *OPTIONAL_FIELDS) if key in entry}}),
              file=sys.stderr, flush=True)
        matched = references is None or all(
            exact_match(run["token_ids"], references[name], args.gen_len, vocab_size) for run in (warmup, *runs)
        )
        if references is not None:
            entry["reference_exact_match"] = matched
        passed = valid and matched and (deterministic or not require_deterministic)
        entry["numerics"] = "pass" if passed else "fail"

    document["peak_vram_mib"] = max(entry["peak_vram_mib"] for entry in workloads.values())
    passed = all(entry["numerics"] == "pass" for entry in workloads.values())
    document["numerics"] = "pass" if passed else "fail"
    write_json(args.output, document)
    if not passed:
        raise RuntimeError(f"Token IDs failed validation, determinism, or reference matching. See {args.output}.")
    if args.runs_json:
        runs = aggregate_runs(workloads, subset=subset)
        write_json(args.runs_json, {
            "command": document["command"],
            "environment": document["environment"],
            "metric": "tokens_per_s",
            "unit": "tokens/s",
            "runs": runs,
            "runs_ms": [1000.0 / value for value in runs],
            "per_workload_median": {
                name: {field: entry[field] for field in MEDIAN_FIELDS} for name, entry in workloads.items()
            },
        })
    return {name: entry["warmup"]["token_ids"] for name, entry in workloads.items()}
