# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Deploy verified native executables and run the SpacemiT K3 board harness."""

import hashlib
import json
import os
import shlex
import subprocess
import time
from pathlib import Path

from flagmega.codegen.cpp.platforms.spacemit.k3.build import is_riscv_elf

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = ROOT / ".local" / "optimize" / "artifacts" / "s0-baseline"
JOB = Path(os.environ.get("FLAGMEGA_JOB_DIR", ROOT / ".local" / "optimize" / "jobs" / "s0-bootstrap-b"))
HOST = os.environ.get("FLAGMEGA_K3_HOST", "baai-k3")
SSH = ("ssh", "-o", "BatchMode=yes", HOST)
MODEL = os.environ.get("FLAGMEGA_K3_MODEL_DIR", "/mnt/nvme/models/ggml-org-Q4_K_M")
REMOTE_ROOT = os.environ.get("FLAGMEGA_K3_REMOTE_ROOT", "/mnt/nvme/flagmega-k3-run")
DEFAULT_THREADS = "16"


def write_json(path, document):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)
    return path


def pin(artifact):
    artifact = Path(artifact).resolve()
    return {"path": str(artifact), "sha256": hashlib.sha256((artifact / "artifact.json").read_bytes()).hexdigest()}


def wait_idle():
    warned = False
    while subprocess.check_output([*SSH, "pgrep -x llama-bench || true"], text=True).strip():
        if not warned:
            print(f"Waiting for llama-bench to release {HOST}", flush=True)
            warned = True
        time.sleep(10)


def deploy(artifact):
    verification = subprocess.run(
        ["flagmega", "artifact", "verify", str(artifact), "--json"], check=False, text=True, capture_output=True,
    )
    if verification.returncode:
        raise RuntimeError(verification.stdout + verification.stderr)
    manifest = json.loads((artifact / "artifact.json").read_text())
    if manifest["target"] != "spacemit-k3" or {b["id"] for b in manifest["buckets"]} != {"decode", "prefill"}:
        raise ValueError("Expected a verified dual-bucket SpacemiT K3 artifact.")
    runner = artifact / "k3_runner"
    binary = runner.read_bytes()
    if not is_riscv_elf(binary[:64], shared=False):
        raise ValueError("k3_runner must be an ELF64 RISC-V executable.")
    paths = ["artifact.json", "assets/rdata.index.json", "assets/rdata.bin", "k3_runner"]
    paths.extend(source["path"] for source in manifest.get("host_staging", {}).get("sources", ()))
    paths.extend(bucket["codegen"]["library"] for bucket in manifest["buckets"])
    digest = hashlib.sha256((artifact / "artifact.json").read_bytes()).hexdigest()
    destination = f"{REMOTE_ROOT}/{digest[:24]}"
    subprocess.run([*SSH, f"mkdir -p {shlex.quote(destination)}"], check=True)
    for relative in paths:
        local_file = artifact / relative
        remote_file = f"{destination}/{relative}"
        subprocess.run([*SSH, f"mkdir -p {shlex.quote(str(Path(remote_file).parent))}"], check=True)
        subprocess.run(["scp", "-q", str(local_file), f"{HOST}:{remote_file}"], check=True)
    return destination, manifest


def execute(directory, tokens, *, steps=0, runs=1, warmup=0, scan=False, profile=False, logits=False,
            expected=None, run_log=None):
    wait_idle()
    threads = os.environ.get("FLAGMEGA_K3_THREADS", DEFAULT_THREADS)
    mask = os.environ.get("FLAGMEGA_K3_CPU_MASK")
    environment_args = ["env", f"FLAGMEGA_K3_THREADS={threads}", f"FLAGMEGA_K3_PROFILE={int(profile)}"]
    if mask is not None:
        environment_args.append(f"FLAGMEGA_K3_CPU_MASK={mask}")
    for opt_var in ("FLAGMEGA_K3_GDN_FP16_STATE",):
        value = os.environ.get(opt_var)
        if value is not None:
            environment_args.append(f"{opt_var}={value}")
    argv = [
        *environment_args, f"{directory}/k3_runner", directory, ",".join(map(str, tokens)),
        "--steps", str(steps), "--runs", str(runs), "--warmup", str(warmup),
    ]
    if scan:
        argv.append("--scan-prompt")
    if expected is not None:
        argv.extend(["--expect", ",".join(map(str, expected))])
    if logits:
        argv.extend(["--logits", f"{directory}/logits.f32"])
    print(shlex.join([*SSH, shlex.join(argv)]), flush=True)
    ssh = [*SSH, shlex.join(argv)]
    if run_log is None:
        command = subprocess.run(ssh, capture_output=True, text=True, check=False)
        stdout = command.stdout
    else:
        with run_log.open("w", encoding="utf-8") as log:
            command = subprocess.run(ssh, stdout=log, stderr=subprocess.PIPE, text=True, check=False)
        stdout = run_log.read_text()
    if command.returncode:
        raise RuntimeError(f"K3 runner exited {command.returncode}\n{stdout}{command.stderr}")
    results = [json.loads(line) for line in stdout.splitlines()]
    if len(results) != runs or not all(row["finite"] for row in results):
        raise RuntimeError("K3 runner did not report finite logits for every run.")
    raw = subprocess.check_output([*SSH, shlex.join(["cat", f"{directory}/logits.f32"])]) if logits else None
    return results, raw


def environment(manifest):
    command = ("uname -a; head -1 /proc/meminfo; "
               "cat /sys/devices/system/cpu/cpufreq/policy*/scaling_governor 2>/dev/null")
    system = subprocess.check_output([*SSH, command], text=True).splitlines()
    return {
        "host": SSH[-1], "hardware": "SpacemiT K3", "target": manifest["target"],
        "uname": system[0], "meminfo": system[1], "governors": system[2:],
        "threads": int(os.environ.get("FLAGMEGA_K3_THREADS", DEFAULT_THREADS)),
        "cpu_mask": os.environ.get("FLAGMEGA_K3_CPU_MASK"), "model_path": MODEL,
        "flagmega_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "compiler": manifest["buckets"][0]["codegen"]["build_provenance"]["compiler"],
    }
