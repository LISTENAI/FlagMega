# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Standalone MR-V100 native prefill numerical and timing diagnostic."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import sys
import time
from pathlib import Path

from flagmega.runtime.backends.triton.mr100_adapters.bindings import ARTIFACT_SHA256

EXPECTED_VOCAB_SIZE = 248320
EXPECTED_PROMPT_LEN = 4096
EXPECTED_DECODE_STEPS = 6
RTOL = 0.01
ATOL = 0.003


def _json_default(obj: object) -> object:
    if isinstance(obj, Path):
        return str(obj)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.asdict(obj)
    if hasattr(obj, "item") and callable(obj.item):
        return obj.item()
    return dict(obj.__dict__) if hasattr(obj, "__dict__") else str(obj)


def emit(record: dict) -> None:
    print(json.dumps(record, sort_keys=True, allow_nan=False, default=_json_default), flush=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def topk_indices(arr, k: int = 5) -> list[int]:
    import numpy as np

    idx = np.argpartition(arr, -k)[-k:]
    return [int(i) for i in idx[np.lexsort((idx, -arr[idx]))]]


def load_ref_vector(path: Path, vocab_size: int, meta: dict):
    import numpy as np

    ref = np.fromfile(path, dtype=np.float32, count=vocab_size)
    if ref.size != vocab_size:
        raise ValueError(f"{path}: expected {vocab_size} float32 values, got {ref.size}")
    if not bool(np.isfinite(ref).all()):
        raise ValueError(f"{path}: reference logits contain non-finite values")
    expected_sha = str(meta["sha256"])
    slice_sha = hashlib.sha256(ref.tobytes()).hexdigest()
    file_sha = sha256_file(path)
    if expected_sha not in (slice_sha, file_sha):
        raise ValueError(
            f"{path}: sha256 mismatch (expected {expected_sha}, slice={slice_sha}, file={file_sha})"
        )
    expected_argmax = int(meta["argmax"])
    ref_argmax = int(np.argmax(ref))
    if ref_argmax != expected_argmax:
        raise ValueError(f"{path}: argmax mismatch (expected {expected_argmax}, got {ref_argmax})")
    return ref, expected_argmax


def verify_contract(args: argparse.Namespace) -> dict:
    if not args.lib.is_absolute():
        raise ValueError(f"--lib must be an absolute path: {args.lib}")
    if not args.lib.is_file():
        raise FileNotFoundError(f"--lib not found: {args.lib}")
    if args.repeat < 1:
        raise ValueError(f"--repeat must be >= 1, got {args.repeat}")
    artifact_json = args.artifact / "artifact.json"
    artifact_sha = sha256_file(artifact_json)
    if artifact_sha != ARTIFACT_SHA256:
        raise ValueError(f"artifact.json sha256 mismatch: {artifact_sha} != {ARTIFACT_SHA256}")
    manifest = json.loads(artifact_json.read_text(encoding="utf-8"))
    shared_readonly_sha = str(manifest["shared_readonly"]["sha256"])
    receipt = json.loads((args.reference / "receipt.json").read_text(encoding="utf-8"))
    contract = receipt["contract"]
    vocab_size = int(contract["vocab_size"])
    if vocab_size != EXPECTED_VOCAB_SIZE:
        raise ValueError(f"vocab_size mismatch: {vocab_size} != {EXPECTED_VOCAB_SIZE}")
    ids_sha = sha256_file(args.ids_file)
    if ids_sha != str(contract["ids_sha256"]):
        raise ValueError(f"ids_sha256 mismatch: {ids_sha} != {contract['ids_sha256']}")
    weights_digest = contract.get("weights_digest")
    if weights_digest is None:
        weights_digest = receipt["weights_digest"]
    weights_sha = str(weights_digest["sha256"])
    if weights_sha != shared_readonly_sha:
        raise ValueError(f"weights_digest.sha256 mismatch: {weights_sha} != {shared_readonly_sha}")
    prompt_ids = [int(tok) for tok in args.ids_file.read_text(encoding="utf-8").split()]
    if len(prompt_ids) != EXPECTED_PROMPT_LEN:
        raise ValueError(f"expected {EXPECTED_PROMPT_LEN} prompt tokens, got {len(prompt_ids)}")
    forced_tokens = [int(tok) for tok in receipt["forced_decode_tokens"]]
    steps = receipt["steps"]
    if len(forced_tokens) != EXPECTED_DECODE_STEPS or len(steps) != EXPECTED_DECODE_STEPS:
        raise ValueError(f"expected {EXPECTED_DECODE_STEPS} forced decode steps")
    prefill_ref = load_ref_vector(
        args.reference / "prefill_4096.bin",
        vocab_size,
        receipt["prefill"]["logits"],
    )
    step_refs = []
    for idx, (token_id, entry) in enumerate(zip(forced_tokens, steps), start=1):
        if int(entry["step"]) != idx:
            raise ValueError(f"expected step {idx}, got {entry['step']!r}")
        ref_vec, ref_argmax = load_ref_vector(
            args.reference / f"step_{idx}.bin",
            vocab_size,
            entry["logits"],
        )
        step_refs.append((idx, token_id, ref_vec, ref_argmax))
    return {
        "artifact_sha256": artifact_sha,
        "shared_readonly_sha256": shared_readonly_sha,
        "ids_sha256": ids_sha,
        "vocab_size": vocab_size,
        "prompt_ids": prompt_ids,
        "prefill_ref": prefill_ref,
        "step_refs": step_refs,
    }


def compare_logits(actual, ref, expected_argmax: int) -> dict:
    import numpy as np

    finite = bool(np.isfinite(actual).all())
    ref_top5 = topk_indices(ref, 5)
    mismatch_count = int(
        np.count_nonzero(~np.isclose(actual, ref, rtol=RTOL, atol=ATOL, equal_nan=False))
    )
    max_abs = mean_abs = rel_l2 = cosine = actual_top1 = None
    actual_top5: list[int] = []
    if finite:
        act64 = actual.astype(np.float64)
        ref64 = ref.astype(np.float64)
        diff = act64 - ref64
        abs_diff = np.abs(diff)
        max_abs = float(abs_diff.max())
        mean_abs = float(abs_diff.mean())
        ref_norm = float(np.linalg.norm(ref64))
        act_norm = float(np.linalg.norm(act64))
        diff_norm = float(np.linalg.norm(diff))
        rel_l2 = diff_norm / ref_norm if ref_norm > 0.0 else (0.0 if diff_norm == 0.0 else None)
        denom = act_norm * ref_norm
        cosine = float(np.dot(act64, ref64) / denom) if denom > 0.0 else None
        actual_top1 = int(np.argmax(actual))
        actual_top5 = topk_indices(actual, 5)
    top1_match = actual_top1 == expected_argmax
    return {
        "finite": finite,
        "max_abs": max_abs,
        "mean_abs": mean_abs,
        "rel_l2": rel_l2,
        "cosine": cosine,
        "actual_top1": actual_top1,
        "expected_argmax": expected_argmax,
        "top1_match": top1_match,
        "actual_top5": actual_top5,
        "ref_top5": ref_top5,
        "top5_overlap": len(set(actual_top5) & set(ref_top5)),
        "top5_exact": actual_top5 == ref_top5,
        "rtol": RTOL,
        "atol": ATOL,
        "mismatch_count": mismatch_count,
        "ok": finite and top1_match and mismatch_count == 0,
    }


def compare_repro(cur, base) -> dict:
    import numpy as np

    both_finite = bool(np.isfinite(cur).all() and np.isfinite(base).all())
    exact_bitwise = bool(np.array_equal(cur.view(np.uint32), base.view(np.uint32)))
    abs_diff = np.abs(cur.astype(np.float64) - base.astype(np.float64)) if both_finite else None
    return {
        "both_finite": both_finite,
        "exact_bitwise": exact_bitwise,
        "max_abs_diff": float(abs_diff.max()) if abs_diff is not None else None,
        "mean_abs_diff": float(abs_diff.mean()) if abs_diff is not None else None,
        "top1_same": bool(both_finite and int(np.argmax(cur)) == int(np.argmax(base))),
    }


def capture_logits(backend, vocab_size: int):
    import torch

    logits = backend.logits.detach().to(device="cpu", dtype=torch.float32).reshape(-1).numpy().copy()
    if logits.shape != (vocab_size,):
        raise ValueError(f"logits shape mismatch: {logits.shape} != ({vocab_size},)")
    return logits


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MR-V100 native prefill numerical diagnostic.")
    parser.add_argument("--lib", required=True, type=Path, help="Absolute path to native shared library.")
    parser.add_argument("--artifact", default=Path("real39"), type=Path, help="Artifact directory.")
    parser.add_argument("--ids-file", default=Path("4096-1.ids"), type=Path, help="Space-separated prompt IDs.")
    parser.add_argument("--reference", default=Path("qsa_ref29a"), type=Path, help="Reference directory.")
    parser.add_argument("--mode", choices=("dense", "moe", "both"), default="both", help="Native prefill mode.")
    parser.add_argument("--repeat", type=int, default=2, help="Number of runs (run 0 cold, later runs warm).")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    contract = verify_contract(args)
    import torch

    from flagmega.runtime.backends.triton.mr100 import native_prefill
    from flagmega.serving.backend import ArtifactBackend

    if not hasattr(torch, "corex"):
        raise RuntimeError("torch.corex is required for MR-V100 diagnostic")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError(f"expected single MR-V100 device, got count={torch.cuda.device_count()}")
    device_name = torch.cuda.get_device_name(0)
    if "MR-V100" not in device_name:
        raise RuntimeError(f"expected MR-V100 device, got {device_name!r}")
    dense = args.mode in ("dense", "both")
    moe = args.mode in ("moe", "both")
    vocab_size = contract["vocab_size"]
    emit({
        "event": "contract",
        "artifact": args.artifact,
        "artifact_sha256": contract["artifact_sha256"],
        "shared_readonly_sha256": contract["shared_readonly_sha256"],
        "ids_file": args.ids_file,
        "ids_sha256": contract["ids_sha256"],
        "reference": args.reference,
        "lib": args.lib,
        "mode": args.mode,
        "dense": dense,
        "moe": moe,
        "repeat": args.repeat,
        "vocab_size": vocab_size,
        "device": device_name,
    })
    all_ok = True
    baseline_logits: dict[str, object] = {}
    prefill_times: list[float] = []
    repro_exact_all = True
    repro_max_diff: float | None = 0.0

    def record_stage(
        run_idx: int,
        phase: str,
        stage: str,
        elapsed: float,
        ref,
        argmax: int,
        extra: dict,
    ) -> None:
        nonlocal all_ok, repro_exact_all, repro_max_diff
        actual = capture_logits(backend, vocab_size)
        metrics = compare_logits(actual, ref, argmax)
        all_ok = all_ok and metrics["ok"]
        emit({
            "event": "metric",
            "run": run_idx,
            "phase": phase,
            "stage": stage,
            "seconds": elapsed,
            **extra,
            **metrics,
        })
        if run_idx == 0:
            baseline_logits[stage] = actual
            return
        repro = compare_repro(actual, baseline_logits[stage])
        repro_exact_all = repro_exact_all and repro["exact_bitwise"]
        if repro["max_abs_diff"] is None:
            repro_max_diff = None
        elif repro_max_diff is not None:
            repro_max_diff = max(repro_max_diff, repro["max_abs_diff"])
        emit({"event": "reproducibility", "run": run_idx, "vs_run": 0, "stage": stage, **repro})

    with native_prefill(str(args.lib), dense=dense, moe=moe) as stats:
        backend = ArtifactBackend.load(args.artifact, device="cuda:0", cuda_graph=True)
        try:
            if backend.vocab_size != vocab_size:
                raise ValueError(f"backend vocab_size mismatch: {backend.vocab_size} != {vocab_size}")
            emit({
                "event": "loaded",
                "load_ms": backend.load_ms,
                "prepare_ms": backend.prepare_ms,
                "vocab_size": backend.vocab_size,
                "capacity": backend.capacity,
            })
            prefill_ref, prefill_argmax = contract["prefill_ref"]
            with torch.inference_mode():
                for run_idx in range(args.repeat):
                    phase = "cold" if run_idx == 0 else "warm"
                    backend.reset()
                    torch.cuda.synchronize(backend.device)
                    t0 = time.perf_counter()
                    backend.prefill(contract["prompt_ids"])
                    torch.cuda.synchronize(backend.device)
                    elapsed = time.perf_counter() - t0
                    prefill_times.append(elapsed)
                    record_stage(run_idx, phase, "prefill", elapsed, prefill_ref, prefill_argmax, {})
                    for step_idx, token_id, step_ref, step_argmax in contract["step_refs"]:
                        torch.cuda.synchronize(backend.device)
                        s0 = time.perf_counter()
                        backend.append(token_id)
                        torch.cuda.synchronize(backend.device)
                        step_sec = time.perf_counter() - s0
                        record_stage(
                            run_idx,
                            phase,
                            f"step_{step_idx}",
                            step_sec,
                            step_ref,
                            step_argmax,
                            {"input_id": token_id},
                        )
        finally:
            backend.close()
    emit({"event": "stats", "mode": args.mode, "dense": dense, "moe": moe, "stats": stats})
    warm_times = prefill_times[1:]
    emit({
        "event": "summary",
        "ok": all_ok,
        "mode": args.mode,
        "repeat": args.repeat,
        "cold_prefill_seconds": prefill_times[0],
        "warm_prefill_seconds": warm_times,
        "reproducible_exact": repro_exact_all if warm_times else None,
        "repro_max_abs_diff": repro_max_diff if warm_times else None,
    })
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
