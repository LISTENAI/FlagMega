#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Build and verify the Qwen4-35B-A3B Q4_0 cpu-aarch64 artifacts for the ggml-flagos provider.

Drives scripts/arm_cpu/build_ggml.py (the documented ARM build chain): one decode-1
artifact plus prefill-N artifacts sharing a single readonly weight pool, then the
ggml-cpu.manifest and share.map the ggml-flagos cpu-aarch64 provider loads inside an
unmodified llama.cpp process. Defaults to the k15 fusion configuration (--fused-hc-norm
--ple-table-input, int8 activations, 8 workers). Each emitted artifact is verified.
"""

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BUILD_GGML = ROOT / "scripts" / "arm_cpu" / "build_ggml.py"


def run(*args, env=None):
    command = [sys.executable, *map(str, args)]
    print(shlex.join(command), flush=True)
    subprocess.run(command, check=True, cwd=ROOT, env=env)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--checkpoint", type=Path, required=True, help="Qwen4-35B-A3B Q4_0 GGUF (llama.cpp qwen4exp)")
    parser.add_argument("--output", type=Path, required=True, help="OUT directory for artifacts + manifest + share.map")
    parser.add_argument("--context", type=int, default=2048, help="KV cells per block (a multiple of 256)")
    parser.add_argument("--workers", type=int, default=8, help="cpu-worker/v1 team size (8 Cortex-A720 big cores)")
    parser.add_argument("--prefill-sizes", default="512,128,32,8", help="tokens per prefill program, largest first")
    parser.add_argument("--no-fused-hc-norm", action="store_true", help="disable the k15 hc_norm/gate-scale fusion")
    parser.add_argument("--no-ple-table-input", action="store_true", help="keep the PLE n-gram table in rdata, not GGUF")
    parser.add_argument("--rdata-cache", type=Path, help="reuse a packed readonly weight cache across builds")
    args = parser.parse_args()

    out = args.output.expanduser().resolve()
    env = dict(os.environ)
    # Run against the source tree when FlagMega is not installed into the environment.
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(ROOT / "src"), env.get("PYTHONPATH")) if p)

    build = [BUILD_GGML, "--model", "qwen4", "--gguf", args.checkpoint.expanduser().resolve(),
             "--workers", args.workers, "--context", args.context,
             "--prefill-sizes", args.prefill_sizes, "--out", out]
    if not args.no_fused_hc_norm:
        build.append("--fused-hc-norm")
    if not args.no_ple_table_input:
        build.append("--ple-table-input")

    if args.rdata_cache is not None:
        build.extend(("--rdata-cache", args.rdata_cache.expanduser().resolve()))

    try:
        run(*build, env=env)
    except subprocess.CalledProcessError as error:
        return error.returncode
    print(f"\nmanifest: {out / 'ggml-cpu.manifest'}\nshare.map: {out / 'share.map'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())