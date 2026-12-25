# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compile Qwen4-35B-A3B cpu-worker/v1 C++ artifacts (decode-1 and prefill-N).

Mirrors the qwen3.5 build chain: import -> verify -> compile through the public CLI.
The real GGUF is mixed precision (Q4_0 bulk + BF16/F32/Q8_0 small tensors);
quantized matrices use native ftt::quantized::dot kernels, dense tensors use
BF16->F32 matmul.

Usage:
  compile_program.py --phase decode --tokens 1 --out ~/qwen4-work/decode1
  compile_program.py --phase prefill --tokens 512 --out ~/qwen4-work/prefill512

Environment overrides (defaults keep the board layout):
  FLAGMEGA_QWEN4_GGUF  default --gguf checkpoint path
  FLAGMEGA_WORKERS     default --workers team size (8)
  FLAGMEGA_CPU_CXX     C++ compiler for the native build (auto-pins clang++-19)
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

from flagmega.importer import GGUFCheckpoint
from flagmega.importer.models.qwen4.gguf import Qwen4GgufImporter
from flagmega.ir import emit_module


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--gguf", default=os.environ.get(
        "FLAGMEGA_QWEN4_GGUF", str(Path.home() / "models/qwen4-35b-a3b-gguf/Qwen4-35B-A3B-Q4_0.gguf")))
    ap.add_argument("--phase", choices=("decode", "prefill"), default="decode")
    ap.add_argument("--tokens", type=int, default=1)
    ap.add_argument("--num-blocks", type=int, default=1)
    ap.add_argument("--block-size", type=int, default=2048,
                    help="KV cells per block; the importer caps capacity at the checkpoint's indexer_top_k "
                         "(2048 for Qwen4-35B-A3B)")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("FLAGMEGA_WORKERS", "8")))
    ap.add_argument("--out", required=True)
    ap.add_argument("--all-logits", action="store_true")
    ap.add_argument("--int8-activations", action="store_true",
                    help="bake -DFTT_CPU_INT8_ACTIVATIONS (dynamic int8 activation quantization)")
    ap.add_argument("--fused-hc-norm", action="store_true",
                    help="emit the single-kernel hc_norm (end-aligned (hc, e) gamma scale, "
                         "wider_parameters opt-in; default off = the norm->mul->cast chain)")
    ap.add_argument("--ple-table-input", action="store_true",
                    help="keep the n-gram PLE table in the GGUF (host-gathered ple_table_rows input), not in rdata")
    ap.add_argument("--rdata-cache", default=None,
                    help="reuse packed readonly weights across compiles (cache dir)")
    args = ap.parse_args()

    # The documented build uses clang-19, whose -fopenmp ships
    # omp.h. The board's default clang++ has no OpenMP headers and fails the
    # native build, so pin clang++-19 unless the caller overrides FLAGMEGA_CPU_CXX.
    if not os.environ.get("FLAGMEGA_CPU_CXX"):
        clang19 = shutil.which("clang++-19")
        if clang19:
            os.environ["FLAGMEGA_CPU_CXX"] = clang19

    if args.int8_activations:
        os.environ["FLAGMEGA_CPU_INT8_ACTIVATIONS"] = "1"

    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    gguf = Path(args.gguf).expanduser()

    importer = Qwen4GgufImporter(
        GGUFCheckpoint(gguf), execution_phase=args.phase, num_tokens=args.tokens,
        num_blocks=args.num_blocks, block_size=args.block_size, all_logits=args.all_logits,
        ple_table_input=args.ple_table_input, fused_hc_norm=args.fused_hc_norm,
    )
    imported_ir = emit_module(importer.import_module(), out / "imported.py")
    flagmega = [sys.executable, "-m", "flagmega"]
    subprocess.run([
        *flagmega, "verify", str(imported_ir), "--expect-stage", "imported", "--expect-dialect", "high_level",
    ], check=True)
    compile_command = [
        *flagmega, "compile", "--input", str(imported_ir), "--checkpoint", str(gguf),
        "--target", "cpu-aarch64", "--codegen-backend", "cpp", "--execution-policy", "cpu-worker/v1",
        "--worker-count", str(args.workers), "--emit-executable", "--dump-stages", "none",
        "--output", str(out / "artifact"),
    ]
    if args.rdata_cache:
        compile_command += ["--rdata-cache-dir", str(Path(args.rdata_cache).expanduser())]
    subprocess.run(compile_command, check=True)
    print("COMPILE DONE", flush=True)


if __name__ == "__main__":
    main()
