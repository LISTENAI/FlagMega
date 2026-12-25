#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compile and verify Qwen4-35B-A3B INT4-gs32 C++ HIP executables for AMD Ryzen AI Max+ 395 (gfx1151).

Uses pure FlagMega C++ codegen templates + FTT headers (no hand-rolled runtime engines).
Builds decode (`T=1`), optional speculative verification (`T=2/4/8`), and prefill chunk
(`T=256/1024/4096`) artifacts sharing their leading weights via `MappedReadonlyPool`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shlex
import subprocess
import sys


def run(*args) -> None:
    command = [sys.executable, "-m", "flagmega", *map(str, args)]
    print(shlex.join(command), flush=True)
    subprocess.run(command, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="Path to the amd/Qwen4-35B-A3B-fp16-ve-fp16-int4-rtn-gs32 directory")
    parser.add_argument("--revision", help="Source checkpoint revision to record in the compiled artifact")
    parser.add_argument("--output", type=Path, required=True,
                        help="Output directory for compiled artifact(s)")
    parser.add_argument("--tokens", default="1",
                        help="Comma-separated fixed token counts to compile (e.g. '1' or '1,256,1024,4096')")
    parser.add_argument("--context-tokens", type=int, default=4096,
                        help="KV cache capacity in tokens (multiple of 256; e.g. 4096 or 32768)")
    parser.add_argument("--qsa-query-block", type=int, default=1,
                        help="Opt-in QSA query block size for prefill chunks (default 1 = exact per-row)")
    parser.add_argument("--rdata-cache-dir", type=Path)
    parser.add_argument("--no-rdata-cache", action="store_true")
    args = parser.parse_args()

    token_counts = [int(item.strip()) for item in args.tokens.split(",") if item.strip()]
    if not token_counts or any(count <= 0 for count in token_counts):
        raise SystemExit("--tokens must be a comma-separated list of positive integers.")

    common = ["--target", "amd-gfx1151", "--codegen-backend", "cpp", "--emit-executable", "--dump-stages", "none"]
    if args.revision is not None:
        common.extend(["--revision", args.revision])
    if args.no_rdata_cache:
        common.append("--no-rdata-cache")
    elif args.rdata_cache_dir is not None:
        common.extend(["--rdata-cache-dir", str(args.rdata_cache_dir)])

    single = len(token_counts) == 1
    try:
        for count in token_counts:
            out_dir = args.output if single else args.output / f"s{count}"
            cmd = [
                "compile",
                "--model", str(args.checkpoint),
                "--full-model",
                "--fixed-tokens", str(count),
                "--context-tokens", str(args.context_tokens),
                *common,
                "--output", str(out_dir),
            ]
            if args.qsa_query_block != 1 and count >= 16:
                cmd.extend(["--qsa-query-block", str(args.qsa_query_block)])
            run(*cmd)
            run("artifact", "verify", str(out_dir))
    except subprocess.CalledProcessError as error:
        return error.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
