# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Direct FlagMega Prefill and Decode for Qwen4 W4A16."""

import argparse
import contextlib
import dataclasses
import hashlib
import json
import sys
import time
from pathlib import Path

import torch

from flagmega.serving.backend import ArtifactBackend
from flagmega.serving.chat import load_tokenizer
from flagmega.serving.engine import TextGenerationEngine

from flagmega.runtime.backends.triton.mr100_adapters.bindings import ARTIFACT_SHA256 as _MR100_ARTIFACT_SHA256
_MR100_PREFILL_TOKENS = 2048
_MR100_EXPECTED_REGISTERED = 240


def _sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _native_prefill_context(args):
    tuned = getattr(args, "mr100_tuned_lib", None)
    lib_path = tuned or args.mr100_prefill_lib
    option = "--mr100-tuned-lib" if tuned else "--mr100-prefill-lib"
    use_mma = bool(getattr(args, "mr100_mma", False))
    strict_fp32_moe = bool(getattr(args, "mr100_strict_fp32_moe", False))
    if use_mma and not tuned:
        raise ValueError("--mr100-mma requires --mr100-tuned-lib")
    if strict_fp32_moe and not use_mma:
        raise ValueError("--mr100-strict-fp32-moe requires --mr100-mma")
    extra_dir = getattr(args, "mr100_extra_libs_dir", None)
    if strict_fp32_moe and extra_dir is None:
        raise ValueError("--mr100-strict-fp32-moe requires --mr100-extra-libs-dir")
    if extra_dir is not None and not tuned:
        raise ValueError("--mr100-extra-libs-dir requires --mr100-tuned-lib")
    if lib_path is None:
        return contextlib.nullcontext()
    if args.fixture_cpu or args.artifact is None:
        raise ValueError(f"{option} requires --artifact and cannot be used with --fixture-cpu")
    if not lib_path.is_absolute() or not lib_path.is_file():
        raise ValueError(f"{option} must be an existing absolute local file: {lib_path}")
    manifest_path = args.artifact / "artifact.json"
    if not manifest_path.is_file():
        raise ValueError(f"Missing artifact manifest: {manifest_path}")
    digest = _sha256_file(manifest_path)
    if digest != _MR100_ARTIFACT_SHA256:
        raise ValueError(
            f"Unsupported artifact.json SHA256 for {option}: {digest} != {_MR100_ARTIFACT_SHA256}"
        )
    if extra_dir is not None:
        if not extra_dir.is_absolute() or not extra_dir.is_dir():
            raise ValueError(f"--mr100-extra-libs-dir must be an existing absolute directory: {extra_dir}")
    import flagmega.runtime.backends.triton.mr100

    native = flagmega.runtime.backends.triton.mr100.native_prefill
    if tuned:
        kwargs = {"qsa_decode": True, "hc_decode": True, "attention": True}
        if extra_dir is not None:
            kwargs["extra_libs_dir"] = extra_dir
        if use_mma:
            kwargs["mma"] = True
            if strict_fp32_moe:
                kwargs["bf16_routed_moe"] = False
        return native(lib_path, **kwargs)
    return native(lib_path)


def _require_tuned_bindings(stats, *, prefill=True):
    a, q, h = stats.attention, stats.qsa_decode, stats.hc_decode
    if prefill and (a is None or (a.gdn.registered, a.qsa.registered) != (30, 10) or a.prepare_skips):
        raise RuntimeError(f"MR100 GDN/QSA prefill bindings incomplete: {a}")
    if q is None or (q.idx_registered, q.pv_registered) != (10, 10) or q.fallbacks:
        raise RuntimeError(f"MR100 QSA decode bindings incomplete: {q}")
    eg = stats.extra_groups
    df_total = (
        (eg.decfuse.registered_leaders + eg.decfuse.registered_noops)
        if (eg is not None and eg.decfuse is not None)
        else 0
    )
    has_df_v2 = df_total >= 1580
    expected_hc_chains = 50 if has_df_v2 else 120
    if h is None or h.registered_chains != expected_hc_chains or h.interrupted_chains or h.fallbacks:
        raise RuntimeError(f"MR100 HC decode chains incomplete: {h}")
    if prefill and stats.registered != _MR100_EXPECTED_REGISTERED:
        raise RuntimeError(f"MR100 dense/MoE bindings incomplete: {stats.registered}")
    if eg is not None:
        compact_reg = eg.compact_gemv.registered if eg.compact_gemv is not None else 0
        compact_cap = eg.compact_gemv.captured if eg.compact_gemv is not None else 0
        df_gemv_reg = 150 if has_df_v2 else 0
        checks = [
            ("score", eg.score.registered == 10 and eg.score.fallbacks == 0 and eg.score.captured >= 10),
            (
                "gemv",
                (eg.gemv.registered + compact_reg + df_gemv_reg) == 285
                and eg.gemv.fallbacks == 0
                and (eg.gemv.captured + compact_cap + df_gemv_reg) >= 285,
            ),
            ("moe", eg.moe.registered == 160 and eg.moe.fallbacks == 0 and eg.moe.captured >= 160),
            ("decgdn", eg.decgdn.registered == 30 and eg.decgdn.fallbacks == 0 and eg.decgdn.captured >= 30),
        ]
        if prefill:
            checks.extend([
                ("hcdown", eg.hcdown.registered == 80),
                ("shared", eg.shared.registered == 80),
                ("hc", eg.hc.registered_chains == 160 and eg.hc.interrupted_chains == 0),
                ("rope", eg.rope.registered == 30),
                ("extra", eg.extra.registered == 42),
            ])
        if eg.decfast is not None:
            checks.append((
                "decfast",
                eg.decfast.registered == 91
                and eg.decfast.fallbacks == 0
                and eg.decfast.captured >= 91,
            ))
        if eg.compact_gemv is not None:
            checks.append((
                "compact_gemv",
                eg.compact_gemv.verified_matrices == 80
                and eg.compact_gemv.registered == 80
                and eg.compact_gemv.fallbacks == 0
                and eg.compact_gemv.captured >= 80,
            ))
        if eg.decfuse is not None:
            valid_pairs = {(280, 840), (390, 1190), (480, 1280), (440, 1320), (400, 1360), (350, 1230), (240, 880)}
            checks.append((
                "decfuse",
                (eg.decfuse.registered_leaders, eg.decfuse.registered_noops) in valid_pairs
                and eg.decfuse.fallbacks == 0
                and eg.decfuse.captured >= eg.decfuse.registered_leaders,
            ))
        failed = [name for name, ok in checks if not ok]
        if failed:
            raise RuntimeError(f"MR100 extra group bindings incomplete ({failed}): {eg}")


def _attention_hits(stats):
    a = stats.attention
    return a.gdn.launched, a.qsa.launched


def _require_native_prefill(stats, ids):
    if stats is None or len(ids) < _MR100_PREFILL_TOKENS:
        return
    if stats.registered != _MR100_EXPECTED_REGISTERED or stats.launched == 0:
        raise RuntimeError(
            f"MR100 native prefill did not engage for {len(ids)} tokens: "
            f"registered={stats.registered}, launched={stats.launched}, "
            f"skip_reason={stats.skip_reason}"
        )


def load(args):
    if args.fixture_cpu:
        from qwen4_w4a16 import Qwen4W4Backend

        return Qwen4W4Backend(args.fixture_cpu, device="cpu", capacity=256, chunk=4)
    if not (getattr(torch, "corex", False) and torch.cuda.is_available()):
        raise RuntimeError("A visible CoreX GPU is required")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one idle MR100 through CUDA_VISIBLE_DEVICES")
    backend = ArtifactBackend.load(args.artifact, device="cuda:0", cuda_graph=True)
    try:
        model = backend.model
        if (model.ir_module.metadata.get("numerical_contract") != "qwen4-gguf-w4a16-g32"
                or backend.num_layers != 40 or not callable(getattr(model, "prefill_into", None))
                or tuple(model.bucket_ids) != ("decode", "prefill")):
            raise ValueError("Expected a complete 40-layer W4A16 dual-bucket artifact")
    except Exception:
        backend.close()
        raise
    return backend


@torch.inference_mode()
def compare_prefill(backend, ids):
    """Replay precisely the same input in both modes before timing generation."""
    if not 2 <= len(ids) <= backend.capacity:
        raise ValueError("Comparison requires at least two prompt tokens within capacity")
    backend.prefill(ids)
    backend.synchronize()
    batched = backend.logits.detach().float().clone()
    batched_id = backend.sample()
    if backend.length != len(ids):
        raise RuntimeError("Prefill position mismatch")
    backend.reset()
    for token in ids:
        backend.append(token)
    backend.synchronize()
    sequential = backend.logits.detach().float()
    sequential_id = backend.sample()
    if backend.length != len(ids) or batched_id != sequential_id:
        raise RuntimeError(f"Prefill differs from serial replay at {len(ids)} tokens: {batched_id} vs {sequential_id}")
    if not torch.isfinite(batched).all() or not torch.isfinite(sequential).all():
        raise RuntimeError("Non-finite logits")
    torch.testing.assert_close(batched, sequential, rtol=0.01, atol=0.003)
    delta = (batched - sequential).abs().max().item()
    backend.reset()
    return {"max_abs_logits_diff": delta, "greedy_id": batched_id}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    backend = parser.add_mutually_exclusive_group(required=True)
    backend.add_argument("--artifact", type=Path, help="Verified FlagMega dual-bucket directory")
    backend.add_argument("--fixture-cpu", type=Path, help="Two-layer synthetic GGUF for regression only")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--ids", type=json.loads, help="JSON array of input token IDs")
    source.add_argument("--ids-file", type=Path, help="Whitespace-separated prompt token IDs")
    parser.add_argument("--repeat", type=int, default=1, help="Reset KV and recurrent state before each repeat")
    source.add_argument("--prompt", help="User message for the local tokenizer")
    parser.add_argument("--tokenizer", type=Path, help="Local original HF tokenizer and config")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--ignore-eos", action="store_true")
    parser.add_argument("--check-prefill", action="store_true", help="Compare last logits with sequential replay")
    native = parser.add_mutually_exclusive_group()
    native.add_argument(
        "--mr100-tuned-lib",
        type=Path,
        help="MR100 combined library for dense/MoE/GDN/QSA prefill and QSA/HC decode",
    )
    native.add_argument(
        "--mr100-prefill-lib",
        type=Path,
        help="Opt-in absolute path to MR100 native prefill shared library",
    )
    parser.add_argument(
        "--mr100-extra-libs-dir",
        type=Path,
        help="Opt-in absolute directory containing the 14 validated pure-Jinja MR100 .so libraries",
    )
    parser.add_argument(
        "--mr100-mma",
        action="store_true",
        help="Opt-in MR100 Tensor-Core MMA / cuBLAS acceleration path (requires --mr100-tuned-lib)",
    )
    parser.add_argument(
        "--mr100-strict-fp32-moe",
        action="store_true",
        help="Keep strict FP32 per-route MoE down-projection outputs under --mr100-mma instead of +bf16-routed-moe",
    )
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    if args.ids_file is not None:
        args.ids = [int(token) for token in args.ids_file.read_text().split()]
    if args.prompt is not None and not args.tokenizer:
        parser.error("--prompt requires --tokenizer")
    if args.prompt is None and not isinstance(args.ids, list):
        parser.error("--ids must be a JSON list")
    if args.artifact and not args.tokenizer and not args.ignore_eos:
        parser.error("Provide --tokenizer for EOS handling or select --ignore-eos")
    with _native_prefill_context(args) as stats:
        _run(args, stats)


def _run(args, stats):
    started = time.perf_counter()
    b = load(args)
    print(f"Backend ready in {time.perf_counter() - started:.2f}s, capacity={b.capacity}", file=sys.stderr)
    try:
        packed = args.mr100_mma and args.mr100_extra_libs_dir is not None
        if args.mr100_tuned_lib:
            _require_tuned_bindings(stats, prefill=not packed)
        ids, eos = args.ids, (b.config.eos_token_id,) if args.fixture_cpu else ()
        tokenizer = None
        if args.tokenizer:
            tokenizer, eos = load_tokenizer(args.tokenizer, b)
        if args.prompt is not None:
            ids = tokenizer.apply_chat_template(
                [{"role": "user", "content": args.prompt}], tokenize=True,
                add_generation_prompt=True, enable_thinking=False, return_dict=False,
            )
            if isinstance(ids, dict) or hasattr(ids, "keys"):
                ids = ids["input_ids"]
        comparison = compare_prefill(b, ids) if args.check_prefill else None
        if args.check_prefill:
            _require_native_prefill(stats, ids)
        engine = TextGenerationEngine(b, eos_token_ids=eos)
        for iteration in range(args.repeat):
            if iteration:
                engine.reset()
            if args.mr100_tuned_lib:
                before_gdn, before_qsa = _attention_hits(stats)
            result = engine.generate(ids, max_new_tokens=args.max_new_tokens, ignore_eos=args.ignore_eos)
            if not bool(torch.isfinite(b.logits).all().item()):
                raise RuntimeError(f"Non-finite final logits on iteration {iteration + 1}")
            _require_native_prefill(stats, ids)
            if args.mr100_tuned_lib:
                full_chunk = len(ids) >= _MR100_PREFILL_TOKENS
                _require_tuned_bindings(stats, prefill=full_chunk or not packed)
                gdn, qsa = _attention_hits(stats)
                chunks = len(ids) // _MR100_PREFILL_TOKENS
                if (gdn - before_gdn, qsa - before_qsa) != (30 * chunks, 10 * chunks):
                    raise RuntimeError("Unexpected MR100 GDN/QSA launch count for full prefill chunks")
            record = result.to_dict()
            record["iteration"] = iteration + 1
            record["finite_logits"] = True
            if comparison is not None:
                record["prefill_check"] = comparison
            record.update(device=str(b.device), layers=b.num_layers, context_consumed=b.length)
            if args.fixture_cpu:
                record.update(backend="flagmega-ir-reference", prefill_chunks=b.chunk_lengths)
            else:
                record.update(backend="flagmega-artifact", prefill_limit=b.model.max_prefill_tokens)
            if stats is not None:
                record["native_prefill"] = dataclasses.asdict(stats)
                record["numerical_contract"] = stats.numerical_contract
            if tokenizer is not None:
                record["text"] = tokenizer.decode(result.token_ids, skip_special_tokens=True)
            print(json.dumps(record, ensure_ascii=False, allow_nan=False), flush=True)
    finally:
        b.close()


if __name__ == "__main__":
    main()
