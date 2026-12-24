# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compile and verify the native dual-bucket Qwen4 artifact for SpacemiT K3."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT / ".local"
CHECKPOINT = Path(os.environ.get(
    "FLAGMEGA_K3_CHECKPOINT",
    "/mnt/nvme/models/ggml-org-Q4_K_M/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
))
ARTIFACT = LOCAL / "optimize" / "artifacts" / "k3-artifact"


def compile_artifact(checkpoint, output):
    os.environ.setdefault("FLAGMEGA_QWEN4_GGUF_Q8_ACTIVATIONS", "1")
    env = {
        **os.environ,
        "FLAGMEGA_QWEN4_ENABLE_PREFILL": "1",
        "FLAGMEGA_QWEN4_PREFILL_MAX_TOKENS": "512",
        "FLAGMEGA_QWEN4_GGUF_ROUTED_BANK": "1",
        "FLAGMEGA_QWEN4_GGUF_HOST_TOKEN_EMBEDDING": "1",
    }
    subprocess.run([
        "flagmega", "compile", "--model", str(checkpoint), "--full-model", "--target", "spacemit-k3",
        "--codegen-backend", "cpp", "--emit-executable", "--output", str(output), "--json",
    ], check=True, env=env)
    for bucket in ("decode", "prefill"):
        subprocess.run([
            "flagmega", "verify", str(output / "buckets" / bucket / "ir" / "final.py"),
            "--expect-stage", "bufferized_tir", "--expect-dialect", "bufferized_tir", "--json",
        ], check=True)
    subprocess.run(["flagmega", "artifact", "verify", str(output), "--json"], check=True)
    from flagmega.codegen.cpp.build import FTT_INCLUDE_DIR
    from flagmega.codegen.cpp.platforms.spacemit.k3.build import build_runner

    provenance = {}
    build_runner(output / "k3_runner", FTT_INCLUDE_DIR, provenance)
    (output / "runner-build.json").write_text(json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--output", type=Path, default=ARTIFACT)
    args = parser.parse_args()
    compile_artifact(args.checkpoint.resolve(), args.output.resolve())
