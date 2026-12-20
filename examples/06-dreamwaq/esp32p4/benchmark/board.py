# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Run a verified FlagMega bFLT package over SSH on ESP32-P4."""

import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compile import ARTIFACT, ROOT  # noqa: E402

BOUNDARY = "warm, batch-one DreamWaQ policy call on ESP32-P4, in-memory FP32 input and output"


def verified_artifact(path=ARTIFACT):
    path = Path(path).resolve()
    verification = subprocess.run(
        (sys.executable, "-m", "flagmega", "artifact", "verify", str(path), "--json"),
        text=True, capture_output=True, check=False,
    )
    if verification.returncode:
        raise RuntimeError(verification.stdout + verification.stderr)
    manifest = json.loads(verification.stdout)["artifact"]
    if manifest["target"] != "espressif-esp32p4" or manifest["codegen_backend"] != "cpp":
        raise ValueError("Expected an ESP32-P4 executable C++ artifact.")
    return path, manifest


def artifact_pin(path):
    return {"path": str(path), "sha256": hashlib.sha256((path / "artifact.json").read_bytes()).hexdigest()}


def artifact_payload(path, manifest):
    codegen = manifest["codegen"]
    layout = codegen["native_runner"]
    inputs = [(argument["name"], argument["nbytes"]) for argument in layout["arguments"] if argument["role"] == "i"]
    outputs = [argument["nbytes"] for argument in layout["arguments"] if argument["role"] == "o"]
    if inputs != [("obs_history", 225 * 4), ("obs", 45 * 4)] or outputs != [12 * 4]:
        raise ValueError("Artifact does not have the DreamWaQ FP32 input/output binding.")
    weights = next(section["path"] for section in manifest["sections"] if section["name"] == "rdata.image")
    return path / codegen["library"], (path / weights).read_bytes(), layout["operators"]


def observations():
    random = torch.Generator().manual_seed(42)
    values = torch.randn(8, 270, dtype=torch.float32, generator=random)
    values *= torch.tensor([0, 0.05, 0.25, 0.5, 1, 1.5, 2, 3]).unsqueeze(1)
    values[2] += 0.4
    values[3] -= 0.6
    return values


def ssh_command():
    known_hosts = os.environ.get(
        "ESP32P4_KNOWN_HOSTS", "/mnt/home-nas/work/repo/esp32p4-learn/.local/p4-known-hosts",
    )
    return (
        "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
        "-o", f"UserKnownHostsFile={known_hosts}", os.environ.get("ESP32P4_HOST", "root@192.168.1.29"),
    )


def environment():
    ssh = ssh_command()
    metadata = subprocess.check_output(
        (*ssh, "uname -a && cat /proc/meminfo /proc/cpuinfo"), text=True, timeout=20,
    )
    uname, _, proc = metadata.partition("\n")
    memory = re.search(r"^MemTotal:\s*(\d+) kB$", proc, re.MULTILINE)
    isa = re.search(r"^isa[ \t]*:[ \t]*(\S+)", proc, re.MULTILINE)
    if not uname or memory is None or isa is None:
        raise RuntimeError(f"Incomplete board metadata from {ssh[-1]}: expected uname, MemTotal and ISA.")
    return {
        "host": ssh[-1], "uname": uname, "mem_total_kib": int(memory[1]), "isa": isa[1],
        "torch": str(torch.__version__),
        "flagmega_revision": subprocess.check_output(("git", "-C", str(ROOT), "rev-parse", "HEAD"), text=True).strip(),
    }


def device_info(env):
    return {
        "model": "ESP32-P4", "driver": env["uname"], "torch": env["torch"],
        "capability": f"{env['isa']}, MemTotal {env['mem_total_kib']} KiB",
    }


def execute(binary, weights, *, warmup, steps, runs, profile=False):
    inputs = observations().numpy().astype("<f4", copy=False)
    ssh = ssh_command()
    file = subprocess.run((*ssh, "mktemp /tmp/flagmega.XXXXXX"), capture_output=True, text=True, check=True)
    remote = file.stdout.strip()
    if not re.fullmatch(r"/tmp/flagmega\.[a-zA-Z0-9]+", remote):
        raise ValueError(f"Unexpected board temporary path {remote!r}.")
    try:
        subprocess.run((*ssh, f"cat > {remote} && chmod 700 {remote}"), input=binary.read_bytes(), check=True)
        command = f"trap 'rm -f {remote}' EXIT; " + shlex.join(
            (remote, str(len(inputs)), str(warmup), str(steps), str(runs), str(int(profile))),
        )
        result = subprocess.run((*ssh, command), input=weights + inputs.tobytes(), capture_output=True, check=False)
        if result.returncode:
            raise RuntimeError(
                f"ESP32-P4 runner exit {result.returncode}\n{result.stdout.decode()}\n{result.stderr.decode()}",
            )
        header, *records = map(json.loads, result.stdout.splitlines())
        if len(records) != runs or any(record["ns"] <= 0 or record["cycles"] <= 0 for record in records):
            raise RuntimeError("ESP32-P4 returned incomplete timing data.")
        return header["resolution_ns"], records
    finally:
        subprocess.run((*ssh, f"rm -f {remote}"), check=True)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    return path
