#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""True B=2 (2 x 4096+1024) MR100 FlagMega MMA benchmark & accuracy verifier."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from flagmega.io.file_integrity import write_text_atomic
from flagmega.runtime.backends.triton.mr100 import MR100BatchedDecodeRunner, native_prefill
from flagmega.serving.backend import ArtifactBackend
from flagmega.serving.chat import load_tokenizer

from flagmega.runtime.backends.triton.mr100_adapters.bindings import ARTIFACT_SHA256 as _MR100_ARTIFACT_SHA256


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_b2_inputs(args: argparse.Namespace) -> Path:
    if not args.artifact.is_dir():
        raise FileNotFoundError(f"Artifact directory not found: {args.artifact}")
    manifest_path = args.artifact / "artifact.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing artifact manifest: {manifest_path}")
    digest = _sha256_file(manifest_path)
    if digest != _MR100_ARTIFACT_SHA256:
        raise ValueError(
            f"Unsupported artifact.json SHA256 for MR100 B=2 runner: {digest} != {_MR100_ARTIFACT_SHA256}"
        )
    if not args.lib_dir.is_dir():
        raise FileNotFoundError(f"MR100 library directory not found: {args.lib_dir}")
    tuned_lib = args.lib_dir / "tuned.so"
    if not tuned_lib.is_file():
        raise FileNotFoundError(f"Missing required MR100 tuned library: {tuned_lib}")
    for label, path in (("--ids-0", args.ids_0), ("--ids-1", args.ids_1)):
        if not path.is_file():
            raise FileNotFoundError(f"Missing {label} token file: {path}")
    return tuned_lib


def _read_ids(path: Path) -> list[int]:
    return [int(tok) for tok in path.read_text(encoding="utf-8").split()]


def _sha_ids(ids: list[int]) -> str:
    return hashlib.sha256(",".join(map(str, ids)).encode("utf-8")).hexdigest()


def _validate_output(args: argparse.Namespace) -> None:
    if args.jsonl_out is None:
        return
    dest = args.jsonl_out.resolve()
    if args.jsonl_out.is_symlink() or dest.is_dir():
        raise ValueError("--jsonl-out must be a regular file path")
    for path in (args.ids_0, args.ids_1, args.artifact, args.tokenizer, args.ref_dir):
        if path is not None and dest.is_relative_to(path.resolve()):
            raise ValueError(f"--jsonl-out overlaps input {path}")
    # The documented command writes the report alongside the shared libraries.
    if dest.is_relative_to(args.lib_dir.resolve()) and dest.suffix != ".jsonl":
        raise ValueError("--jsonl-out inside --lib-dir must use the .jsonl extension")


def _load_reference(path: Path, length: int) -> list[int]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    tokens = raw.get("token_ids", raw.get("output_ids")) if isinstance(raw, dict) else raw
    if not isinstance(tokens, list) or any(type(t) is not int for t in tokens):
        raise ValueError(f"Invalid reference token IDs in {path}")
    if len(tokens) != length:
        raise ValueError(f"Reference length in {path} is {len(tokens)}, expected {length}")
    return tokens


def _check_reference(seq: int, tokens: list[int], expected: list[int]) -> int:
    if len(tokens) != len(expected):
        raise ValueError(f"sequence {seq} output length differs from the reference")
    for i, (actual, target) in enumerate(zip(tokens, expected, strict=True)):
        if actual != target:
            raise ValueError(f"sequence {seq} token {i} differs from the reference ({actual} != {target})")
    return len(tokens)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run MR100 true B=2 FlagMega MMA benchmark & parity check.")
    ap.add_argument("--artifact", type=Path, required=True)
    ap.add_argument("--lib-dir", type=Path, required=True)
    ap.add_argument("--ids-0", type=Path, required=True)
    ap.add_argument("--ids-1", type=Path, required=True)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--repeat", type=int, default=4, help="Total runs (1 cold + N-1 warm).")
    ap.add_argument("--tokenizer", type=Path, default=None)
    ap.add_argument("--ref-dir", type=Path, default=None, help="Require exact parity with <prompt-stem>-1.json for each input.")
    ap.add_argument("--jsonl-out", type=Path, default=None)
    ap.add_argument(
        "--mr100-strict-fp32-moe",
        action="store_true",
        help="Keep strict FP32 per-route MoE down-projection outputs instead of +bf16-routed-moe.",
    )
    args = ap.parse_args()
    if args.repeat < 1:
        ap.error("--repeat must be >= 1")
    if args.max_new_tokens < 1:
        ap.error("--max-new-tokens must be >= 1")

    tuned_lib = _validate_b2_inputs(args)
    _validate_output(args)
    references = []
    if args.ref_dir is not None:
        references = [
            _load_reference(args.ref_dir / f"{path.stem}-1.json", args.max_new_tokens)
            for path in (args.ids_0, args.ids_1)
        ]
    ids0 = _read_ids(args.ids_0)
    ids1 = _read_ids(args.ids_1)
    if not ids0 or not ids1:
        ap.error("both prompts must contain token IDs")

    with native_prefill(
        tuned_lib,
        dense=True,
        moe=True,
        qsa_decode=True,
        hc_decode=True,
        attention=True,
        extra_libs_dir=args.lib_dir,
        mma=True,
        bf16_routed_moe=not args.mr100_strict_fp32_moe,
    ) as stats:
        backend = ArtifactBackend.load(args.artifact, device="cuda:0", cuda_graph=True)
        try:
            for seq, ids in enumerate((ids0, ids1)):
                if len(ids) + args.max_new_tokens - 1 > backend.capacity:
                    ap.error(f"sequence {seq} exceeds the artifact context capacity")
                if any(token < 0 or token >= backend.vocab_size for token in ids):
                    ap.error(f"sequence {seq} contains an invalid token ID")
            tok_dec = load_tokenizer(args.tokenizer, backend)[0] if args.tokenizer is not None else None
            with MR100BatchedDecodeRunner(backend, cuda_graph=True) as runner:
                records = []
                with torch.inference_mode():
                    for run_idx in range(args.repeat):
                        res = runner.generate_pair(ids0, ids1, max_new_tokens=args.max_new_tokens)
                        if not all(res["finite_logits"]):
                            raise RuntimeError(
                                f"Non-finite logits on run {run_idx}: {res['finite_logits']}"
                            )
                        rec = {
                            "run": run_idx,
                            "phase": "cold" if run_idx == 0 else "warm",
                            "batch_size": 2,
                            "numerical_contract": stats.numerical_contract,
                            "prompt_tokens_total": res["prompt_tokens_total"],
                            "generated_tokens_total": res["generated_tokens_total"],
                            "ttft_s": round(res["ttft_s"], 4),
                            "pp_wall_tok_s": round(res["pp_wall_tok_s"], 2),
                            "decode_s": round(res["decode_s"], 4),
                            "tg_tok_s": round(res["tg_tok_s"], 2),
                            "total_s": round(res["total_s"], 4),
                            "total_tok_s": round(res["total_tok_s"], 2),
                            "decode_step_ms": res["decode_step_ms"],
                            "tokens_0": res["tokens_0"],
                            "tokens_1": res["tokens_1"],
                            "sha_0": _sha_ids(res["tokens_0"]),
                            "sha_1": _sha_ids(res["tokens_1"]),
                            "first16_0": res["tokens_0"][:16],
                            "first16_1": res["tokens_1"][:16],
                            "finite_logits": res["finite_logits"],
                            "stats": res["stats"],
                        }
                        for seq, expected in enumerate(references):
                            rec[f"ref_prefix_match_{seq}"] = _check_reference(seq, res[f"tokens_{seq}"], expected)
                        if tok_dec is not None and run_idx == args.repeat - 1:
                            rec["preview_1"] = tok_dec.decode(res["tokens_1"][:120], skip_special_tokens=False)
                        records.append(rec)
                        print(json.dumps(rec, ensure_ascii=False, allow_nan=False), flush=True)
                if args.jsonl_out is not None:
                    write_text_atomic(
                        args.jsonl_out,
                        "\n".join(json.dumps(r, ensure_ascii=False, allow_nan=False) for r in records) + "\n",
                    )
        finally:
            backend.close()


if __name__ == "__main__":
    main()
