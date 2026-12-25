#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Measure standalone SpacemiT K3 projections against scalar references."""

import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "bench_bf16.cc"
HEADERS = Path("ftt/arch/spacemit")
BOUNDARY = (
    "Q8_0 dense linear projection (K=2048, N=12288, M=1, q4_qkv) "
    "on SpacemiT K3, warm kernel time"
)
BOARD_PROCESSES = "bench_bf16|k3_kernels|k3_runner|llama-bench|llama-server|cc1plus"
FLAGS = (
    "-std=c++20", "-O3", "-ffp-contract=off",
    "-march=rv64gcv_zfh_zvfh_zba_zbb_zbs_zicbop_zihintpause_zawrs_zicond_zvbb",
    "-DFTT_ARCH_SPACEMIT_K3", "-DFTT_SPACEMIT_IME2", "-DFTT_SPACEMIT_SPERT", "-pthread",
)
PRIMARY = {
    "q4_qkv": ("runs", "q8_qkvz_m512_ms"),
    "q8_qsa_qg": ("q8_qsa_qg_m1_ms", None),
    "q8_attn_out": ("q8_attn_out_m1_ms", None),
    "q8_model_attn_out": ("q8_model_attn_out_m1_ms", None),
    "q8_attn_hc_down": ("q8_attn_hc_down_m1_ms", "q8_attn_hc_down_m512_ms"),
    "q8_shared_expert": ("q8_shared_expert_m1_ms", "q8_shared_expert_m512_ms"),
    "q8_lm_head": ("q8_lm_head_m1_ms", "q8_lm_head_m512_ms"),
    "q4_hc_down": ("hc_down_m1_ms", "hc_down_m512_dual_ms"),
    "q4_hc_up": ("hc_up_m1_ms", "hc_up_m512_dual_ms"),
    "final_hc_down": ("final_hc_down_m1_ms", "final_hc_down_m512_ms"),
    "index_query": ("index_query_m1_ms", "index_query_m512_dual_ms"),
    "raw_key": ("raw_key_m1_ms", "raw_key_m512_dual_ms"),
    "router": ("router_m1_ms", "router_m512_ime2_ms"),
    "q4_proj": ("q4_proj_m1_ms", "q4_proj_m512_ms"),
    "q4_gate_up": ("q4_gate_up_m1_ms", "q4_gate_up_m512_ms"),
    "q4_down": ("q4_down_m1_ms", "q4_down_m512_ms"),
}
SCAN_CASES = (
    "q4_qkv", "q8_attn_hc_down", "q8_shared_expert", "q4_hc_down", "q4_hc_up",
    "index_query", "router", "q4_gate_up", "q4_down",
)
EXTRA = (
    ("tail19", 1, "runtime"), ("tail19", 19, "runtime"),
    ("q4_hc_down", 19, "dual"), ("q4_hc_up", 19, "dual"),
    ("weight_range", 19, "runtime"),
    *((name, 16, mode) for name in ("activation_range", "activation_tiny", "activation_nonfinite")
      for mode in ("runtime", "dual")),
)


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def file_text(path):
    return path.read_text().rstrip("\n\0") if path.is_file() else None


def environment(args, command, include):
    sys_cpu = Path("/sys/devices/system/cpu")
    policies = {}
    for path in sorted((sys_cpu / "cpufreq").glob("policy*")):
        policies[path.name] = {
            key: file_text(path / key)
            for key in ("affected_cpus", "scaling_governor", "scaling_min_freq", "scaling_max_freq", "scaling_cur_freq")
        }
    return {
        "host": platform.node(),
        "hardware": file_text(Path("/proc/device-tree/model")),
        "target": "spacemit-k3",
        "uname": platform.platform(),
        "flagmega_revision": args.revision,
        "build": "starting worktree" if args.baseline else "candidate worktree",
        "compiler": subprocess.check_output([args.cxx, "--version"], text=True).splitlines()[0],
        "compiler_command": command,
        "sources_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (SOURCE, HERE / "bench_bf16.py", *sorted((include / HEADERS).glob("*.h")))
        },
        "cpu_frequency_policies": policies,
        "x100_weight": os.environ.get("FLAGMEGA_K3_X100_WEIGHT"),
        "storage_requested": "libspert per-worker shared buffer",
        "runtime_packages": subprocess.run(
            ["dpkg-query", "-W", "-f=${Package} ${Version}\n", "spacemit-runtime", "spacemit-tcm"],
            text=True, capture_output=True, check=False,
        ).stdout.splitlines(),
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "transparent_hugepage": file_text(Path("/sys/kernel/mm/transparent_hugepage/enabled")),
        "quantized_panel_allocation": "2 MiB-aligned anonymous mmap with MADV_HUGEPAGE for large panels",
        "workload": "deterministic synthetic activations and weights except for optional GGUF router weights",
        "router_weights": str(args.router_weights) if args.router_weights else None,
        "router_weights_sha256": hashlib.sha256(args.router_weights.read_bytes()).hexdigest()
        if args.router_weights else None,
        "warmup_per_run": 3,
        "timed": "projection call including activation packing, dispatch and reduction",
        "cold_boundary": "rotation among weight buffers or experts spanning at least 64 MiB",
        "baseline": {"id": "sota-k3_q8_0_linear-g003", "median_ms": 0.893968, "s1_limit_ms": 0.941},
        "idle_check": f"pgrep -a '{BOARD_PROCESSES}'",
    }


def require_idle_board(wait_seconds=0):
    command = ["pgrep", "-a", BOARD_PROCESSES]
    deadline = time.monotonic() + wait_seconds
    while True:
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        if result.returncode == 1:
            return
        if result.returncode != 0 or time.monotonic() >= deadline:
            raise RuntimeError(f"Idle-board check {command}: {result.stdout or result.stderr}")
        time.sleep(1)


def execute(args, binary, name, m, runs, mode, cache, host_rows=0):
    require_idle_board(120 if args.wait_idle else 0)
    argv = [str(binary), name, str(m), str(runs), mode, "tcm", str(host_rows), cache]
    if name == "router" and args.router_weights:
        argv.append(str(args.router_weights.resolve()))
    process = subprocess.run(argv, capture_output=True, text=True, timeout=300, check=False)
    if process.returncode not in (0, 2) or not process.stdout:
        raise RuntimeError(f"{argv} exited {process.returncode}\n{process.stdout}{process.stderr}")
    data = json.loads(process.stdout)
    print(json.dumps(data), flush=True)
    return data


def run_suite(args, binary, metadata):
    records = []
    warm, cold, failures = {}, {}, []
    caches = ("warm",) if args.parity_only else args.cache or ("warm", "cold")

    def record(name, m, mode, cache, count, host_rows=0):
        data = execute(args, binary, name, m, count, mode, cache, host_rows)
        records.append(data)
        needs_ime2 = (mode in ("dual", "ime2") or m == 512 and name in
                      ("q4_hc_down", "q4_hc_up", "final_hc_down", "index_query", "raw_key", "router")) and not args.baseline
        if not data["numerics_pass"] or needs_ime2 and not data["ime2_prepared"]:
            failures.append(f"{name} M={m} {mode} failed parity or IME2 preparation")
        if len(data["runs"]) != count:
            failures.append(f"{name} M={m} {cache} did not complete all runs")
        return data["runs"]

    require_idle_board(120 if args.wait_idle else 0)
    for name, keys in PRIMARY.items():
        if args.case and name not in args.case:
            continue
        for m, key in zip((1, 512), keys):
            if key is None or (args.rows and m not in args.rows):
                continue
            # Compare the BF16 throughput against the same dual precision.
            # Runtime's former single-half default is tested separately.
            mode = "dual" if args.baseline and m == 512 and name in ("q4_hc_down", "q4_hc_up") else "runtime"
            for cache in caches:
                dest = warm if cache == "warm" else cold
                dest[key] = record(name, m, mode, cache, 0 if args.parity_only else args.runs)
    if not args.baseline and (not args.case or "router" in args.case):
        for m in (1, 512):
            if not args.rows or m in args.rows:
                record("router", m, "ime2", "warm", 0)
    if not args.baseline and (not args.rows or 512 in args.rows):
        for name in ("index_query", "raw_key"):
            if not args.case or name in args.case:
                record(name, 512, "ime2", "warm", 0)
    if not args.rows or 16 in args.rows:
        for name in SCAN_CASES:
            if not args.case or name in args.case:
                record(name, 16, "runtime", "warm", 0)
    if not args.case and not args.rows:
        for name, m, mode in EXTRA:
            record(name, m, mode, "warm", 0)
        if next(row for row in records if row["case"] == "weight_range")["ime2_prepared"]:
            failures.append("BF16 dynamic range exceeded FP16 but IME2 was enabled")

    if not args.baseline and warm.get("runs") and statistics.median(warm["runs"]) > 0.941:
        failures.append("q4_qkv M=1 warm median exceeded 0.941 ms in the standalone fixture")
    output = dict(warm, unit="ms", boundary=BOUNDARY, environment=metadata,
                  cold_ms=cold, cases=records, failures=failures)
    write_json(args.output / ("parity.json" if args.parity_only else "runs.json"), output)
    for failure in failures:
        print(failure, flush=True)
    return int(bool(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--include", type=Path)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--cxx", default=os.environ.get("CXX", "g++"))
    parser.add_argument("--case", action="append", choices=PRIMARY)
    parser.add_argument("--rows", type=int, action="append", choices=(1, 16, 512))
    parser.add_argument("--cache", action="append", choices=("warm", "cold"))
    parser.add_argument("--router-weights", type=Path)
    parser.add_argument("--hybrid-rows", type=int, default=0, choices=(0,),
                        help="prefill at M=512 runs on A100 only")
    parser.add_argument("--wait-idle", action="store_true", help="wait up to 120 seconds for an idle board")
    parser.add_argument("--dispatch", action="store_true", help="measure empty A100 round trips")
    parser.add_argument("--parity-only", action="store_true")
    parser.add_argument("--baseline", action="store_true")
    args = parser.parse_args()
    if args.runs < 3:
        parser.error("--runs must be at least 3")
    if platform.machine() != "riscv64":
        parser.error("run this benchmark on the K3 board")
    include = (args.include or HERE.parents[4] / "src/flagmega/codegen/cpp/ftt/include").resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    binary = (args.output / "bench_bf16").resolve()
    extra = ["-DFLAGMEGA_BENCH_BASELINE"] if args.baseline else []
    command = [args.cxx, *FLAGS, *extra, "-I", str(include), str(SOURCE), "-o", str(binary), "-lspert", "-ldl"]
    print(subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, check=True)
    metadata = environment(args, command, include)
    if args.dispatch:
        data = execute(args, binary, "a100_dispatch", 1, args.runs, "runtime", "warm")
        write_json(args.output / "dispatch.json", dict(data, environment=metadata))
        return 0 if all(data[key] for key in
                        ("retired_after_idle", "worker_contexts_valid", "error_recovery", "caller_pinned")) else 1
    return run_suite(args, binary, metadata)


if __name__ == "__main__":
    raise SystemExit(main())
