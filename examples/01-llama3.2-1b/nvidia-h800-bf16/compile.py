#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compile and verify Llama 3.2 1B BF16 batch-one decode for NVIDIA SM90."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from tempfile import NamedTemporaryFile


WORK = Path(__file__).resolve().parent
CHECKPOINT = Path(os.getenv("FLAGMEGA_LLAMA_CHECKPOINT", "/root/models/Llama-3.2-1B-Instruct"))
INTEGRITY = WORK / ".local/cache/integrity/checkpoint-integrity.json"


def shard_identity(stat):
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def cached_audit(report, checkpoint, shards):
    try:
        data = json.loads(report.read_text())
        if data["ok"] is not True or data["checkpoint"] != str(checkpoint):
            return False
        return {item["file"]: item["identity"] for item in data["shards"]} == {
            shard.name: shard_identity(shard.stat()) for shard in shards
        }
    except (FileNotFoundError, KeyError, TypeError, json.JSONDecodeError):
        return False


def record_audit(report, checkpoint, shards):
    records = []
    for shard in shards:
        with shard.open("rb") as stream:
            before = shard_identity(os.fstat(stream.fileno()))
            digest = hashlib.sha256()
            for chunk in iter(lambda: stream.read(8 << 20), b""):
                digest.update(chunk)
        if shard_identity(shard.stat()) != before:
            raise RuntimeError(f"Checkpoint shard changed while hashing {shard}")
        records.append({
            "file": shard.name, "identity": before, "size": before[2],
            "sha256": digest.hexdigest(), "ok": True,
        })
    report.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=report.parent, delete=False) as output:
        json.dump({"ok": True, "checkpoint": str(checkpoint), "shards": records}, output, indent=2)
        output.write("\n")
    os.replace(output.name, report)
    print(f"Checkpoint integrity audit: {report}", flush=True)


def run(*argv):
    command = [sys.executable, "-m", "flagmega", *map(str, argv), "--json"]
    print(shlex.join(command), flush=True)
    result = subprocess.run(command, capture_output=True, text=True)
    if result.stderr:
        print(result.stderr, end="", file=sys.stderr)
    if result.returncode:
        print(result.stdout, end="")
        return result.returncode
    payload = json.loads(result.stdout)
    keys = ("ok", "command", "module", "outputs", "rdata_cache_dir", "stage_evidence")
    print(json.dumps({key: payload[key] for key in keys if key in payload}), flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", "--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--input", type=Path, help="Trusted saved decode IR")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--placement")
    parser.add_argument("--rdata-cache-dir", type=Path, default=Path(
        os.getenv("FLAGMEGA_OPT_RDATA_CACHE_DIR") or WORK / ".local/cache/rdata-cache"))
    parser.add_argument("--checkpoint-integrity-report", type=Path)
    parser.add_argument("--dump-stages", metavar="all|none|STAGE,...")
    args = parser.parse_args()

    checkpoint = args.model.resolve()
    shards = sorted(checkpoint.glob("*.safetensors"))
    use_cache = bool(shards) and args.checkpoint_integrity_report is None
    audit_cached = use_cache and cached_audit(INTEGRITY, checkpoint, shards)
    source = (["--input", args.input, "--checkpoint", checkpoint] if args.input
              else ["--model", checkpoint, "--full-model"])
    options = []
    report = INTEGRITY if audit_cached else args.checkpoint_integrity_report
    if report is not None:
        options.extend(["--checkpoint-integrity-report", report])
    if args.placement is not None:
        options.extend(["--placement", args.placement])
    if args.dump_stages is not None:
        options.extend(["--dump-stages", args.dump_stages])

    status = run(
        "compile", *source, "--mode", "decode-1", "--target", "nvidia-sm90",
        "--codegen-backend", "triton", "--emit-executable", "--output", args.output,
        "--rdata-cache-dir", args.rdata_cache_dir, *options,
    )
    if status:
        return status
    status = run("artifact", "verify", args.output)
    if status == 0 and use_cache and not audit_cached:
        record_audit(INTEGRITY, checkpoint, shards)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
