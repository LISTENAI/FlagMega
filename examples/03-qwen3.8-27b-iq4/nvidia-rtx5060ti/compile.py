#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compile and verify Qwen3.8-27B IQ4_XS batch-one decode for NVIDIA SM120."""

import argparse
import subprocess
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Path to the IQ4_XS GGUF")
    parser.add_argument("--output", required=True, help="Output artifact directory")
    args = parser.parse_args()

    flagmega = [sys.executable, "-m", "flagmega"]
    compiled = subprocess.run([
        *flagmega, "compile", "--model", args.checkpoint, "--full-model",
        "--mode", "decode-1", "--target", "nvidia-sm120", "--codegen-backend", "triton",
        "--placement", "x=1/b", "--emit-executable", "--dump-stages", "none", "--output", args.output,
    ])
    if compiled.returncode:
        return compiled.returncode
    return subprocess.run([*flagmega, "artifact", "verify", args.output]).returncode


if __name__ == "__main__":
    raise SystemExit(main())
