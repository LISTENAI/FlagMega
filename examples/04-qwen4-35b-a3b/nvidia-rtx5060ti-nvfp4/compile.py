#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compile and verify Qwen4-35B-A3B NVFP4 batch-one decode for NVIDIA SM120."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

EXAMPLE = Path(__file__).resolve().parent


def run(command: list[str], root: str, env: dict[str, str]) -> int:
    print(shlex.join(command), flush=True)
    return subprocess.run(command, cwd=root, env=env, check=False).returncode


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="Path to the ModelOpt Qwen4-35B-A3B NVFP4 checkpoint directory.")
    parser.add_argument("--output", type=Path, required=True,
                        help="Output executable artifact directory.")
    parser.add_argument("--enable-prefill", action="store_true",
                        help="Compile single-token decode and 2–2048-token prefill into one executable.")
    parser.add_argument("--enable-dflash2-verify", action="store_true",
                        help="Compile transactional CUDA Graphs for 1–16 tokens and eager prefill above 16.")
    parser.add_argument("--placement", help="Override the nvidia-sm120 target's default placement.")
    parser.add_argument("--expert-profile", type=Path,
                        help="Frequency-ranked expert profile used for GPU resident tier assignment.")
    parser.add_argument("--weight-budget-mib", type=int,
                        help="Budget for GPU weights and expert staging in MiB.")
    dense = parser.add_mutually_exclusive_group()
    dense.add_argument("--hybrid-q6k-q8", action="store_true",
                       help="Pack dense projections in Q6_K, HC in block-32 hc8, and head/PLE/embedding in Q8_0 (default).")
    dense.add_argument("--baseline", action="store_true",
                       help="Compile the unquantized BF16-dense / FP8-PLE reference baseline.")
    dense.add_argument("--pack-dense-int8", action="store_true",
                       help="Pack dense projections in INT8 and stage BF16 token embeddings from host memory.")
    dense.add_argument("--pack-dense-nvfp4", action="store_true",
                       help="Pack attention output and shared-expert projections in NVFP4.")
    parser.add_argument("--checkpoint-integrity-report", type=Path,
                        help="Reuse a completed checkpoint SHA-256 audit.")
    parser.add_argument("--dense-q6-k", action="store_true",
                        help="Pack GDN and QSA input/output projections in Q6_K with --int8-fp32-streams.")
    parser.add_argument("--int8-fp32-streams", action="store_true",
                        help="Use FP32 streams and fused FP16-scale INT8 projections with x=1/b.")
    parser.add_argument("--dynamic-expert-slots", type=int, choices=(0, 8, 16, 24, 32, 48, 64, 96, 128),
                        help="Evictable resident slots per layer (default 64 for DFlash2 verification, "
                             "24 for other hybrid Q6_K/Q8 builds, and 16 for other INT8 FP32 builds).")
    parser.add_argument("--screen-dp4a3", action="store_true",
                        help="Pack the LM head in DP4A 3+3+2 bit planes for lossless 3-bit SM120 screening.")
    parser.add_argument("--prefill-short-max", type=int,
                        help="Split prefill into prefill_short [2, N] and prefill [N+1, max] buckets.")
    parser.add_argument("--sm120-decode-tuning", action="store_true",
                        help="Enable SM120 cascade head screening and fused residual/routed schedules.")
    parser.add_argument("--nvfp4-dense-policy",
                        choices=("outputs", "attention", "attention_hc", "attention_hc_all", "all"), default="outputs",
                        help="Choose the dense projections to pack in NVFP4.")
    head = parser.add_mutually_exclusive_group()
    head.add_argument("--pack-lm-head-nvfp4", action="store_true",
                      help="Pack the language-model head in NVFP4 with --pack-dense-nvfp4.")
    head.add_argument("--pack-lm-head-q6-k", action="store_true",
                      help="Pack the language-model head in Q6_K with --pack-dense-nvfp4.")
    parser.add_argument("--dump-stages",
                        help="Stage dump selector forwarded to flagmega compile (e.g. 'distribution_candidates,distributed').")
    parser.add_argument("--bufferize-opt-level", choices=("fast", "optimized"),
                        help="Select fast first-fit or optimized SAT buffer allocation.")
    parser.add_argument("--no-rdata-cache", action="store_true",
                        help="Write freshly packed weights directly to the artifact.")
    parser.add_argument("--reuse-weights-from", type=Path,
                        help="Reuse verified packed weights from an artifact on the same filesystem.")
    parser.add_argument("--reuse-expert-bank-from", type=Path,
                        help="Reuse verified expert and checkpoint snapshots during a fresh build.")
    parser.add_argument("--input-ir", type=Path,
                        help="Replacement bufferized IR for --reuse-weights-from.")
    args = parser.parse_args()

    if args.enable_dflash2_verify:
        if args.baseline or args.pack_dense_int8 or args.pack_dense_nvfp4:
            parser.error("--enable-dflash2-verify requires the hybrid Q6_K/Q8 profile.")
        if args.dynamic_expert_slots is None:
            args.dynamic_expert_slots = 64
        args.hybrid_q6k_q8 = args.enable_prefill = args.screen_dp4a3 = True
        if args.weight_budget_mib is None:
            args.weight_budget_mib = 14650

    if not (args.hybrid_q6k_q8 or args.baseline or args.pack_dense_int8 or args.pack_dense_nvfp4
            or (args.reuse_weights_from is not None and not args.int8_fp32_streams)):
        args.hybrid_q6k_q8 = True

    if args.hybrid_q6k_q8:
        if (args.placement not in (None, "x=1/b") or (not args.enable_dflash2_verify
                and args.dynamic_expert_slots not in (None, 24, 32, 48, 64, 96, 128))):
            parser.error("--hybrid-q6k-q8 requires x=1/b and >= 24 dynamic expert slots.")
        args.pack_dense_int8 = args.int8_fp32_streams = args.sm120_decode_tuning = True
        args.placement = "x=1/b"
        if args.dynamic_expert_slots is None:
            args.dynamic_expert_slots = 24
        if args.weight_budget_mib is None:
            args.weight_budget_mib = 15100 if args.enable_prefill else 15560
    if args.weight_budget_mib is not None and args.weight_budget_mib <= 0:
        parser.error("--weight-budget-mib must be positive.")
    if args.int8_fp32_streams and (not args.pack_dense_int8 or args.placement != "x=1/b"):
        parser.error("--int8-fp32-streams requires --pack-dense-int8 and --placement x=1/b.")
    if args.dense_q6_k and not args.int8_fp32_streams:
        parser.error("--dense-q6-k requires --int8-fp32-streams.")
    if args.dynamic_expert_slots is not None and not args.int8_fp32_streams:
        parser.error("--dynamic-expert-slots requires --int8-fp32-streams.")
    if args.sm120_decode_tuning and not args.int8_fp32_streams:
        parser.error("--sm120-decode-tuning requires --int8-fp32-streams.")
    if args.expert_profile is not None and not args.expert_profile.is_file():
        parser.error(f"Expert profile does not exist: {args.expert_profile}")
    if args.input_ir is not None and args.reuse_weights_from is None:
        parser.error("--input-ir requires --reuse-weights-from.")
    if args.reuse_expert_bank_from is not None and (args.reuse_weights_from is not None or not args.pack_dense_int8):
        parser.error("--reuse-expert-bank-from requires a fresh --pack-dense-int8 or --hybrid-q6k-q8 build.")
    if (args.pack_lm_head_nvfp4 or args.pack_lm_head_q6_k) and not args.pack_dense_nvfp4:
        parser.error("Language-model head packing requires --pack-dense-nvfp4.")

    root = str(EXAMPLE.parents[2])
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(Path(root) / "src"), env.get("PYTHONPATH"))))
    output = args.output.resolve()
    expert_profile = args.expert_profile.resolve() if args.expert_profile is not None else None
    if expert_profile is not None:
        env["FLAGMEGA_QWEN4_EXPERT_PROFILE"] = str(expert_profile)
    env["FLAGMEGA_QWEN4_WEIGHT_BUDGET_MIB"] = str(args.weight_budget_mib or 13100)
    if args.enable_prefill:
        env["FLAGMEGA_QWEN4_ENABLE_PREFILL"] = "1"
    if args.enable_dflash2_verify:
        env["FLAGMEGA_QWEN4_DFLASH_VERIFY"] = "1"
        env["FLAGMEGA_QWEN4_DFLASH_TAPS"] = "20,24,28,32,36"
        env.setdefault("FLAGMEGA_QWEN4_PREFILL_MAX_TOKENS", "8192")
        env["FLAGMEGA_QWEN4_KV_QUANT"] = "int8_g64"
        env.pop("FLAGMEGA_QWEN4_PREFILL_SHORT_MAX", None)
    if args.prefill_short_max is not None:
        env["FLAGMEGA_QWEN4_PREFILL_SHORT_MAX"] = str(args.prefill_short_max)
    if args.screen_dp4a3:
        env["FLAGMEGA_QWEN4_SCREEN_INT8_HEAD_DP4A3"] = "1"
    if args.pack_dense_int8:
        env["FLAGMEGA_QWEN4_PACK_DENSE_INT8"] = "1"
        env.pop("FLAGMEGA_QWEN4_PACK_DENSE_NVFP4", None)
    if args.hybrid_q6k_q8:
        env["FLAGMEGA_QWEN4_HYBRID_Q6K_Q8"] = "1"
    if args.dense_q6_k:
        env["FLAGMEGA_QWEN4_PACK_DENSE_Q6_K"] = "1"
    repack_dense = args.hybrid_q6k_q8 or env.get("FLAGMEGA_QWEN4_PACK_DENSE_Q6_K") == "1"
    if repack_dense and args.reuse_weights_from is not None:
        if args.reuse_expert_bank_from is not None:
            parser.error("Specify only one source for the reused expert bank.")
        # Changed constant recipes require fresh rdata. The independent expert
        # and host-table snapshots can still be hard-linked into the new build.
        args.reuse_expert_bank_from, args.reuse_weights_from = args.reuse_weights_from, None
    if args.hybrid_q6k_q8:
        host_cache = output.parent / "host-q8-tables"
        if args.reuse_expert_bank_from is not None:
            source_cache = args.reuse_expert_bank_from.resolve().parent / host_cache.name
            if source_cache.is_dir():
                host_cache = source_cache
        env.setdefault("FLAGMEGA_HOST_Q8_CACHE_DIR", str(host_cache))
    if args.int8_fp32_streams:
        for feature in ("INT8_FP32_STREAMS", "FUSE_INT8_PROJECTIONS", "PREACTIVATE_NVFP4", "QSA_BF16_NORMS",
                        "OVERLAP_GATHER", "SCREEN_INT8_HEAD", "BF16_RESIDUALS", "INT8_REUSE_ROWS"):
            env[f"FLAGMEGA_QWEN4_{feature}"] = "1"
        if args.sm120_decode_tuning:
            env["FLAGMEGA_QWEN4_SM120_DECODE_TUNING"] = "1"
        slots = 16 if args.dynamic_expert_slots is None else args.dynamic_expert_slots
        env["FLAGMEGA_QWEN4_DYNAMIC_EXPERT_SLOTS"] = str(slots)
    placement = ["--placement", args.placement] if args.placement is not None else []
    dump_stages = ["--dump-stages", args.dump_stages] if args.dump_stages is not None else []
    compile_model = [sys.executable, "-m", "flagmega", "compile", "--model", str(args.checkpoint.resolve()),
                     "--full-model", "--target", "nvidia-sm120", "--topology",
                     "nvidia-rtx5060ti", *placement, *dump_stages, "--codegen-backend", "triton", "--json"]
    if args.bufferize_opt_level is not None:
        compile_model += ["--bufferize-opt-level", args.bufferize_opt_level]
    if args.checkpoint_integrity_report is not None:
        compile_model += ["--checkpoint-integrity-report", str(args.checkpoint_integrity_report.resolve())]
    if args.reuse_weights_from is not None:
        if args.enable_prefill:
            parser.error("--enable-prefill requires a fresh compile. Use --reuse-expert-bank-from to reuse snapshots.")
        if output.exists():
            parser.error("--reuse-weights-from requires a new artifact output directory.")
        if args.int8_fp32_streams and args.input_ir is not None:
            parser.error("--input-ir and --int8-fp32-streams both supply replacement IR.")
        if not args.int8_fp32_streams and (args.placement is not None or args.expert_profile is not None
                or args.weight_budget_mib is not None or args.pack_dense_int8 or args.pack_dense_nvfp4):
            parser.error("--reuse-weights-from uses the source artifact's placement and weight settings.")
        source = args.reuse_weights_from.resolve(strict=True)
        if args.int8_fp32_streams:
            manifest = json.loads((source / "artifact.json").read_text())
            metadata = manifest["metadata"]
            if (manifest["target"] != "nvidia-sm120" or expert_profile is None
                    or Path(metadata["checkpoint_path"]).resolve() != args.checkpoint.resolve()):
                parser.error("INT8 FP32 weight reuse requires the source checkpoint and a ranked SM120 bank.")
            bank = metadata["expert_bank"]
            env["FLAGMEGA_QWEN4_PACKED_EXPERT_COUNT"] = str(sum(map(len, bank["nvfp4"]["resident_ids"])))
            env["FLAGMEGA_QWEN4_PACKED_EXPERT_LAYOUT_SHA256"] = bank["manifest_sha256"]
        output.mkdir(parents=True)
        for name in ("assets", "ir", "codegen", "program_sources", "generated_kernels.py", "artifact.json"):
            path = source / name
            target = output / path.name
            if name in {"codegen", "program_sources", "generated_kernels.py"} and not path.exists():
                continue
            if path.name == "assets":
                shutil.copytree(path, target, copy_function=os.link)
            elif path.is_dir():
                shutil.copytree(path, target)
            else:
                shutil.copy2(path, target)
        build = [sys.executable, "-m", "flagmega", "artifact", "refresh-codegen", str(output),
                 "--target", "nvidia-sm120", "--codegen-backend", "triton", "--json"]
        if args.int8_fp32_streams:
            with TemporaryDirectory(prefix=".compile-ir-", dir=output.parent) as scratch:
                module = str(Path(scratch) / "imported.py")
                status = run([sys.executable, "-m", "flagmega", "import", "--model", str(args.checkpoint.resolve()),
                              "--full-model", "--output", module, "--json"], root, env)
                if not status:
                    status = run([sys.executable, "-m", "flagmega", "verify", module, "--expect-stage", "imported",
                                  "--expect-dialect", "high_level", "--json"], root, env)
                if not status:
                    status = run([sys.executable, "-m", "flagmega", "compile", "--input", module,
                                  "--target", "nvidia-sm120", "--topology", "nvidia-rtx5060ti", *placement,
                                  "--codegen-backend", "triton", "--dump-stages", "none", "--output", scratch,
                                  "--json"], root, env)
                if not status:
                    replacement = str(Path(scratch) / "ir/final.py")
                    status = run([sys.executable, "-m", "flagmega", "verify", replacement,
                                  "--expect-stage", "bufferized_tir", "--expect-dialect", "bufferized_tir", "--json"],
                                 root, env)
                if not status:
                    status = run([*build, "--input", replacement], root, env)
        else:
            if args.input_ir is not None:
                build += ["--input", str(args.input_ir.resolve(strict=True))]
            status = run(build, root, env)
    else:
        if args.pack_dense_nvfp4:
            env["FLAGMEGA_QWEN4_PACK_DENSE_NVFP4"] = "1"
            env["FLAGMEGA_QWEN4_NVFP4_DENSE_POLICY"] = args.nvfp4_dense_policy
            env["FLAGMEGA_QWEN4_LM_HEAD_ENCODING"] = (
                "Q6_K" if args.pack_lm_head_q6_k else "NVFP4" if args.pack_lm_head_nvfp4 else "INT8"
            )
        if args.reuse_expert_bank_from is not None:
            source = args.reuse_expert_bank_from.resolve(strict=True)
            if output.exists() or expert_profile is None:
                parser.error("--reuse-expert-bank-from requires a new output directory and a ranked expert profile.")
            verify = [sys.executable, "-m", "flagmega", "artifact", "verify", str(source), "--json"]
            status = run(verify, root, env)
            if status:
                return status
            manifest = json.loads((source / "artifact.json").read_text())
            metadata = (
                next(bucket["metadata"] for bucket in manifest["buckets"] if bucket["id"] == manifest["anchor_bucket_id"])
                if manifest["schema"] == "flagmega.artifact/v3" else manifest["metadata"]
            )
            if (manifest["target"] != "nvidia-sm120"
                    or Path(metadata["checkpoint_path"]).resolve() != args.checkpoint.resolve()):
                parser.error("Expert snapshot target and checkpoint must match the new build.")
            bank = metadata.get("expert_bank", {})
            experts = bank.get("nvfp4", {}).get("resident_ids")
            if experts is None:
                parser.error("--reuse-expert-bank-from requires a ranked NVFP4 expert bank.")
            env["FLAGMEGA_QWEN4_PACKED_EXPERT_COUNT"] = str(sum(map(len, experts)))
            env["FLAGMEGA_QWEN4_PACKED_EXPERT_LAYOUT_SHA256"] = bank["manifest_sha256"]
            snapshots = ("expert-bank", "sources") if args.hybrid_q6k_q8 else ("expert-bank", "host_tables", "sources")
            for name in snapshots:
                snapshot = source / "assets" / name
                if snapshot.is_dir():
                    shutil.copytree(snapshot, output / "assets" / name, copy_function=os.link)
            cache_dir = source.parent / ".flagmega-rdata-cache"
            if args.hybrid_q6k_q8 and cache_dir.is_dir():
                env.setdefault("FLAGMEGA_OPT_RDATA_CACHE_DIR", str(cache_dir))
        cache = ["--no-rdata-cache"] if args.no_rdata_cache or (
            args.reuse_expert_bank_from and not args.hybrid_q6k_q8
        ) else []
        status = run([*compile_model, *cache, "--emit-executable", "--output", str(output)], root, env)
    if status:
        return status
    manifest = json.loads((output / "artifact.json").read_text())
    ir_paths = (
        [bucket["ir_path"] for bucket in manifest["buckets"]]
        if manifest.get("schema") == "flagmega.artifact/v3" else [manifest["final_ir"]]
    )
    for path in ir_paths:
        status = run([sys.executable, "-m", "flagmega", "verify", str(output / path),
                      "--expect-stage", "bufferized_tir", "--expect-dialect", "bufferized_tir", "--json"], root, env)
        if status:
            return status
    return run([sys.executable, "-m", "flagmega", "artifact", "verify", str(output), "--json"], root, env)


if __name__ == "__main__":
    sys.exit(main())
