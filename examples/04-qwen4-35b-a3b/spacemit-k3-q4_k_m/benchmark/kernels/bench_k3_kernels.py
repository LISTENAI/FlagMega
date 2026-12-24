#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compile and measure K3 kernel fixtures locally or over SSH."""
import argparse
import hashlib
import io
import json
import os
import platform
import shlex
import subprocess
import sys
import tarfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
UNITS = (
    "k3_q4k_moe", "k3_q8_0_linear", "k3_bf16_f32_linear", "k3_gdn_qsa_seq", "k3_norms_hc_fusion",
)
LM_HEAD = "k3_q8_0_lm_head"
Q8_LINEAR = "k3_q8_0_linear"
Q8_CASES = {
    Q8_LINEAR: (2048, 12288),
    LM_HEAD: (2048, 248320),
    "k3_q8_0_qg": (2048, 8192),
    "k3_q8_0_attn_out": (2048, 4096),
    "k3_q8_0_model_attn_out": (4096, 2048),
}
SCAN_UNITS = {"k3_gdn_qsa_seq", *(Q8_CASES.keys() - {LM_HEAD})}
K3_SETTINGS = (
    "FLAGMEGA_K3_THREADS", "FLAGMEGA_K3_X100_WEIGHT",
    "FLAGMEGA_K3_Q8_SHARE", "FLAGMEGA_K3_Q8_SPLIT_SHARE",
    "FLAGMEGA_K3_Q8_PREFETCH_STRIDE", "FLAGMEGA_K3_Q8_PREFETCH_LOOKAHEAD",
    "FLAGMEGA_K3_Q4_SHARE", "FLAGMEGA_K3_Q4_PREFETCH", "FLAGMEGA_K3_Q4_PREFILL_SHARE",
)
ISA = "rv64gcv_zfh_zvfh_zba_zbb_zbs_zicbop_zihintpause_zawrs_zicond_zvbb"

REMOTE = """
import pathlib, subprocess, sys, tarfile, tempfile
with tempfile.TemporaryDirectory(prefix="flagmega-k3-kernels-") as root:
    with tarfile.open(fileobj=sys.stdin.buffer, mode="r|gz") as archive:
        archive.extractall(root, filter="data")
    argv = [sys.executable, "bench_k3_kernels.py", "--native", "--include", "include", "--output", "out"]
    raise SystemExit(subprocess.call([*argv, *sys.argv[1:]], cwd=root))
"""


def measure_remote(args, include, revision):
    bundle = io.BytesIO()
    with tarfile.open(fileobj=bundle, mode="w:gz") as archive:
        for source in (Path(__file__), HERE / "k3_kernels.cc"):
            archive.add(source, arcname=source.name)
        archive.add(include, arcname="include")
    env = [f"{key}={os.environ[key]}" for key in K3_SETTINGS if key in os.environ]
    command = ["env", *env, "python3", "-c", REMOTE, "--revision", revision, "--runs", str(args.runs),
               "--cxx", args.cxx, f"--cxxflags={args.cxxflags}"]
    if args.wait_idle:
        command.append("--wait-idle")
    for token in args.tokens or ():
        command.extend(("--tokens", str(token)))
    for unit in args.unit or ():
        command.extend(("--unit", unit))
    completed = subprocess.run(["ssh", "-o", "BatchMode=yes", args.remote, shlex.join(command)],
                               input=bundle.getvalue(), stdout=subprocess.PIPE)
    results = [json.loads(line) for line in completed.stdout.splitlines()]
    return results, completed.returncode


def sysfs_values(root, pattern, field):
    values = {}
    for path in sorted(root.glob(pattern)):
        try:
            value = int(path.read_text())
        except (OSError, ValueError):
            continue
        try:
            name = (path.parent / field).read_text().strip()
        except OSError:
            name = path.parent.name
        values[path.parent.name] = {"type": name, "value": value}
    return values


def environment(args, include, revision, compiler):
    source = hashlib.sha256()
    files = [HERE / "k3_kernels.cc", *sorted(include.rglob("*.h"))]
    for path in files:
        label = path.relative_to(include) if path.is_relative_to(include) else Path(path.name)
        source.update(str(label).encode() + b"\0")
        source.update(path.read_bytes())
    result = {
        "host": platform.node(),
        "kernel": platform.release(),
        "compiler": compiler,
        "flagmega_base_revision": revision,
        "sources_sha256": source.hexdigest(),
        "pool_settings": {key: os.environ.get(key) for key in K3_SETTINGS},
    }
    if args.native:
        status = Path("/proc/self/status").read_text()
        result["cpus_allowed"] = next(
            line.split()[-1] for line in status.splitlines() if line.startswith("Cpus_allowed_list:")
        )
        root = Path("/sys/devices/system/cpu/cpufreq")
        result["cpu_frequency"] = {
            policy.name: {
                name: (policy / name).read_text().strip()
                for name in ("scaling_governor", "scaling_min_freq", "scaling_max_freq", "scaling_cur_freq")
                if (policy / name).is_file()
            }
            for policy in sorted(root.glob("policy*"))
        }
        result["devfreq_hz"] = sysfs_values(Path("/sys/class/devfreq"), "*/cur_freq", "name")
        result["ddr_freq"] = {
            device: entry["value"]
            for device, entry in result["devfreq_hz"].items()
            if any(tag in f"{device} {entry['type']}".lower() for tag in ("ddr", "dmc", "dram"))
        }
        result["thermal_millic"] = sysfs_values(Path("/sys/class/thermal"), "thermal_zone*/temp", "type")
        library = Path("/usr/lib/libspert.so")
        if library.is_file():
            result["spert"] = library.resolve().name
    return result


def wait_idle(label):
    quiet = 0
    while quiet < 3:
        check = subprocess.run(["pgrep", "-a", "bench_bf16|k3_kernels|k3_runner|^cc1plus$"],
                               capture_output=True, text=True)
        if check.returncode not in (0, 1):
            check.check_returncode()
        quiet = quiet + 1 if check.returncode == 1 else 0
        if quiet < 3:
            time.sleep(1)
    print(f"{label}: K3 benchmark and compiler processes idle", file=sys.stderr, flush=True)


def measure_local(args, include, revision):
    binary = (args.output / "k3_kernels").resolve()
    flags = ["-std=c++20", "-O3", "-ffp-contract=off", "-pthread", "-DFTT_ARCH_SPACEMIT_K3"]
    if args.unit and set(args.unit) <= Q8_CASES.keys():
        flags.append("-DFLAGMEGA_BENCH_Q8_ONLY")
    if args.unit == ["k3_q4k_moe"]:
        flags.append("-DFLAGMEGA_BENCH_Q4_ONLY")
    if args.unit and set(args.unit) <= {"k3_gdn_qsa_seq", "k3_norms_hc_fusion"}:
        flags.append("-DFLAGMEGA_BENCH_SEQ_ONLY")
    libraries = []
    if args.native:
        flags.extend((f"-march={ISA}", "-DFTT_SPACEMIT_IME2", "-DFTT_SPACEMIT_SPERT"))
        libraries = ["-lspert", "-ldl"]
    command = [args.cxx, *flags, *shlex.split(args.cxxflags),
               "-I", str(include), str(HERE / "k3_kernels.cc"), "-o", str(binary), *libraries]
    if args.wait_idle:
        wait_idle("compile")
    subprocess.run(command, check=True)
    compiler = subprocess.check_output([args.cxx, "--version"], text=True).splitlines()[0]
    device_environment = environment(args, include, revision, compiler)
    model_path = Path("/proc/device-tree/model")
    hardware = platform.platform()
    if model_path.is_file():
        hardware = f"{model_path.read_bytes().rstrip(bytes(1)).decode(errors='replace')} ({hardware})"
    cases = [
        (unit, tokens)
        for unit in args.unit or UNITS if unit != LM_HEAD
        for tokens in args.tokens or ((1, 16, 512) if unit in {Q8_LINEAR, "k3_gdn_qsa_seq"} else (1, 512))
        if tokens != 16 or unit in SCAN_UNITS
    ]
    if args.native and (LM_HEAD in (args.unit or ()) or (Q8_LINEAR, 1) in cases):
        cases.append((LM_HEAD, 1))
    results = []
    for unit, tokens in cases:
        if args.wait_idle:
            wait_idle(f"{unit}, M={tokens}")
        argv = [str(binary), unit, str(tokens), str(args.runs)]
        if args.native:
            argv.append("full")
        proc = subprocess.run(argv, capture_output=True, text=True)
        if proc.returncode:
            print(f"{unit}, M={tokens}: {proc.stderr or proc.stdout}", file=sys.stderr, flush=True)
            return results, proc.returncode
        record = json.loads(proc.stdout)
        if unit == "k3_q4k_moe":
            record.update(record.pop("projection"))
        q8_full = args.native and unit in Q8_CASES
        workload = f"M={tokens}"
        if args.native and unit == "k3_q4k_moe":
            workload += ", E=256, top-8, K=2048, N=512, uniform routes"
        if q8_full:
            k, n = Q8_CASES[unit]
            workload += f", K={k}, N={n}"
        if unit == "k3_gdn_qsa_seq":
            workload += ", GDN 16 Q/K heads and 32 state heads (128x128), 8192 conv channels, paged QSA 16x256"
        if unit == "k3_norms_hc_fusion":
            workload += (", streaming broadcasts, mul/add, contiguous slice, sigmoid, norm apply, "
                         "Q8 activation pack, top-8 reduction and routing, plus 4x2048 norms/HC and greedy")
        record.update(
            kind="kernel_result", kernel=unit, tokens=tokens, status="succeeded", metric="latency_ms", unit="ms",
            direction="lower", boundary="warmed synthetic kernel invocation",
            hardware=hardware, software=f"{revision} with {compiler}", compiler_command=command,
            workload=workload, numerics="pass", runs_ms=record["runs"], backend="riscv64" if args.native else "host",
            environment=device_environment,
        )
        results.append(record)
        print(json.dumps(record), flush=True)
    return results, 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unit", choices=tuple(dict.fromkeys((*UNITS, *Q8_CASES))), action="append")
    parser.add_argument("--tokens", choices=(1, 16, 512), type=int, action="append")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--output", type=Path,
                        default=Path(os.environ.get("FLAGMEGA_JOB_DIR", ".")) / "kernel-bench")
    parser.add_argument("--cxx")
    parser.add_argument("--include", type=Path)
    parser.add_argument("--cxxflags", default="", help="additional compiler flags")
    location = parser.add_mutually_exclusive_group()
    location.add_argument("--native", action="store_true", help="enable RVV on the current RISC-V host")
    location.add_argument("--remote", help="SSH host that compiles and runs the native benchmark")
    parser.add_argument("--wait-idle", action="store_true", help="wait for an idle K3 board before each case")
    parser.add_argument("--revision", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.tokens == [16] and args.unit and not set(args.unit) & SCAN_UNITS:
        parser.error("M=16 is available for Q8 projections and k3_gdn_qsa_seq")
    if args.runs < 3:
        parser.error("--runs must be at least 3")
    if args.native and platform.machine() != "riscv64":
        parser.error("--native requires a local RISC-V 64-bit host")
    if args.wait_idle and not (args.native or args.remote):
        parser.error("--wait-idle requires a K3 board")
    if LM_HEAD in (args.unit or ()) and not (args.native or args.remote):
        parser.error("lm_head requires --native or --remote")
    args.cxx = args.cxx or ("g++" if args.remote else os.environ.get("CXX", "g++" if args.native else "clang++"))
    repo = HERE.parents[4] if len(HERE.parents) >= 5 else HERE
    include = args.include or repo / "src/flagmega/codegen/cpp/ftt/include"
    revision = args.revision or subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    args.output.mkdir(parents=True, exist_ok=True)
    measure = measure_remote if args.remote else measure_local
    results, exit_code = measure(args, include, revision)
    for record in results:
        path = args.output / f"{record['kernel']}.m{record['tokens']}.json"
        path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        if args.remote:
            print(json.dumps(record), flush=True)
    (args.output / "suite.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    result = {
        "status": "failed" if exit_code else "succeeded",
        "numerics": "fail" if exit_code else "pass",
        "summary": f"Measured {len(results)} synthetic K3 kernel cases.",
    }
    (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
