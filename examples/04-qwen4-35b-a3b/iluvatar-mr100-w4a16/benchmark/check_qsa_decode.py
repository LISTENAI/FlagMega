#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
r"""Verify live MR100 QSA decode group indices and per-step logits across artifacts.

Compares live eager per-layer QSA index outputs (captured right after each
attention layer's final QSA merge and before workspace reuse) plus per-step
full-vocabulary logits after a 4096-token prefill (two 2048-token chunks) and
4+ teacher-forced decode steps covering all group-tail moduli and a group
rollover.

Run this script once in ``--save`` mode on the baseline artifact (for example
real29 single-CTA QSA decode) and once in ``--reference`` mode on the candidate
artifact (for example real30 phased QSA decode with 64 score tiles + merge):

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/work/opt29/src .venv/bin/python \
        examples/04-qwen4-35b-a3b/iluvatar-mr100-w4a16/benchmark/check_qsa_decode.py \
        --artifact /work/real29 --ids-file /work/4096-1.ids --steps 6 --save /work/qsa_ref29

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/work/opt30/src .venv/bin/python \
        examples/04-qwen4-35b-a3b/iluvatar-mr100-w4a16/benchmark/check_qsa_decode.py \
        --artifact /work/real30 --ids-file /work/4096-1.ids --reference /work/qsa_ref29

Outputs a single deterministic JSON report to stdout (and optionally to
``--output`` or ``$FLAGMEGA_JOB_DIR/result.json``). Never modifies generated
kernels or overwrites a preexisting ``--save`` directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench_phases import launch_bindings, program_map, verify_artifact
from compare_chunks import number, write_json
from diagnose import (
    ATOL,
    RTOL,
    artifact_contract,
    difference,
    layer_contract,
    layers_for,
    require,
)
from long_check import CHUNK, PROMPT_LENGTH, cache_metadata, read_ids

SCHEMA = "flagmega.mr100-qsa-decode-check/v1"
DEFAULT_DECODE_STEPS = 6
MIN_DECODE_STEPS = 4
PREFILL_LENGTHS = (CHUNK, PROMPT_LENGTH)
TOLERANCE = {"rtol": RTOL, "atol": ATOL}
SENTINEL = -1
MISMATCH_SAMPLE_LIMIT = 32


@dataclass(frozen=True)
class QsaLayerHook:
    """Resolved runtime hook and live pool views for one attention layer's QSA."""

    model_layer: int
    attention_layer: int
    call_path: tuple[str, ...]
    qsa_call_id: str
    variant: str
    phase_mode: str
    score_kernel: object | None
    score_symbol: str | None
    score_grid: tuple[int, int, int] | None
    final_kernel: object
    final_symbol: str
    final_entry_symbol: str
    final_grid: tuple[int, int, int]
    compress_ratio: int
    token_budget: int
    width: int
    k_groups: int
    selection_order: str
    max_groups: int
    group_tile: int
    result_storage: str
    result_key: str
    result_view: object
    rank_storage: str | None
    rank_key: str | None
    rank_view: object | None


def sha256_bytes(raw: bytes | memoryview) -> str:
    return hashlib.sha256(raw).hexdigest()


def tensor_raw_bytes(torch, tensor) -> bytes:
    contiguous = tensor.detach().cpu().contiguous()
    return memoryview(contiguous.view(torch.uint8).numpy()).tobytes()


def summarize_logits(torch, logits) -> dict[str, object]:
    values = logits.detach().cpu().float().flatten()
    finite = bool(torch.isfinite(values).all().item())
    argmax = int(values.argmax().item())
    top_k = min(5, values.numel())
    top = torch.argsort(values, descending=True, stable=True)[:top_k].tolist()
    top_scores = [number(values[token].item()) for token in top]
    margin = number(values[top[0]].item() - values[top[1]].item()) if len(top) >= 2 else None
    raw = tensor_raw_bytes(torch, logits)
    return {
        "argmax": argmax,
        "top_ids": top,
        "top_scores": top_scores,
        "top_two_margin": margin,
        "finite": finite,
        "elements": int(values.numel()),
        "sha256": sha256_bytes(raw),
    }


def compare_logits_tensors(torch, actual, reference) -> dict[str, object]:
    actual_cpu = actual.detach().cpu().contiguous()
    ref_cpu = reference.detach().cpu().contiguous()
    actual_raw = tensor_raw_bytes(torch, actual_cpu)
    ref_raw = tensor_raw_bytes(torch, ref_cpu)
    if actual_raw == ref_raw:
        return {
            "exact_match": True,
            "tolerance_passed": True,
            "exact": None,
            "tolerance": None,
        }
    width = actual_cpu.element_size()
    actual_bytes = actual_cpu.view(torch.uint8).reshape(-1, width)
    ref_bytes = ref_cpu.view(torch.uint8).reshape(-1, width)
    failed = (actual_bytes != ref_bytes).any(dim=1)
    first_token = int(failed.to(torch.uint8).argmax().item())
    exact = {
        "mismatched": int(failed.count_nonzero().item()),
        "elements": int(actual_cpu.numel()),
        "first_token_id": first_token,
    }
    tolerance = difference(torch, actual_cpu, ref_cpu)
    if tolerance is not None:
        tolerance["max_abs"] = number(tolerance["max_abs"])
        tolerance["first_coordinate"] = list(tolerance["first_coordinate"])
    return {
        "exact_match": False,
        "tolerance_passed": tolerance is None,
        "exact": exact,
        "tolerance": tolerance,
    }


def decode_rank_keys(
    raw_rank_bytes: bytes | memoryview,
    *,
    k_groups: int,
    group_tile: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Decode uint64 packed QSA rank_keys into (group_ids_int32, scores_float32)."""
    codes = np.frombuffer(raw_rank_bytes, dtype="<u8")
    if codes.size < k_groups:
        raise ValueError(f"rank_keys has {codes.size} entries, expected at least {k_groups}")
    top_codes = codes[:k_groups]
    low_u32 = (top_codes & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    high_u32 = ((top_codes >> np.uint64(32)) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    groups = (np.int64(group_tile) - low_u32.astype(np.int64)).astype(np.int32)
    scores = high_u32.view("<f4").copy()
    return groups, scores


def validate_qsa_output(
    indices: np.ndarray,
    *,
    length: int,
    ratio: int,
    budget: int,
    selection_order: str,
    group_tile: int,
    rank_keys_bytes: bytes | memoryview | None = None,
) -> tuple[dict[str, object], np.ndarray | None, np.ndarray | None]:
    """Strictly validate one layer's QSA indices and optional rank scores."""
    width = budget + ratio - 1
    k_groups = budget // ratio
    flat = np.asarray(indices, dtype="<i4").reshape(-1)
    violations: list[str] = []
    if flat.size != width:
        violations.append(f"Expected {width} QSA index entries, got {flat.size}")
        summary = {
            "valid": False,
            "violations": violations,
            "length": length,
            "width": width,
            "indices_sha256": sha256_bytes(flat.tobytes()),
        }
        return summary, None, None

    n_groups = length // ratio
    tail_count = length - n_groups * ratio
    sentinel_expected = (ratio - 1) - tail_count
    ranked_mode = n_groups * ratio > budget

    selected_groups: np.ndarray | None = None
    decoded_scores: np.ndarray | None = None
    score_summary: dict[str, object] | None = None
    tail_values = flat[budget:].tolist()

    if not ranked_mode:
        expected = np.array([i if i < length else SENTINEL for i in range(width)], dtype="<i4")
        if not np.array_equal(flat, expected):
            mismatch = int(np.flatnonzero(flat != expected)[0])
            violations.append(
                f"Short-context identity/sentinel mismatch at slot {mismatch}: "
                f"actual={int(flat[mismatch])}, expected={int(expected[mismatch])}"
            )
        valid_token_count = int(np.count_nonzero(flat != SENTINEL))
        sentinel_count = int(np.count_nonzero(flat == SENTINEL))
        groups_sha256 = None
        top_groups_head: list[int] = []
        top_groups_tail: list[int] = []
    else:
        ranked = flat[:budget]
        if int(np.count_nonzero(ranked == SENTINEL)) > 0:
            first_sentinel = int(np.flatnonzero(ranked == SENTINEL)[0])
            violations.append(f"Unexpected sentinel -1 in ranked slot {first_sentinel}")
        if int(np.count_nonzero((ranked < 0) | (ranked >= n_groups * ratio))) > 0:
            bad = int(np.flatnonzero((ranked < 0) | (ranked >= n_groups * ratio))[0])
            violations.append(
                f"Ranked token out of bounds [0, {n_groups * ratio}) at slot {bad}: {int(ranked[bad])}"
            )
        grouped = ranked.reshape(k_groups, ratio)
        bases = grouped[:, 0]
        if int(np.count_nonzero(bases % ratio != 0)) > 0:
            bad_group = int(np.flatnonzero(bases % ratio != 0)[0])
            violations.append(
                f"Group {bad_group} base token {int(bases[bad_group])} is not a multiple of {ratio}"
            )
        offsets = np.arange(ratio, dtype="<i4")[None, :]
        expected_grouped = bases[:, None] + offsets
        if not np.array_equal(grouped, expected_grouped):
            bad_row = int(np.flatnonzero(np.any(grouped != expected_grouped, axis=1))[0])
            violations.append(
                f"Non-contiguous group at rank {bad_row}: {grouped[bad_row].tolist()}"
            )
        selected_groups = (bases // ratio).astype("<i4")
        if int(np.count_nonzero((selected_groups < 0) | (selected_groups >= n_groups))) > 0:
            bad_g = int(np.flatnonzero((selected_groups < 0) | (selected_groups >= n_groups))[0])
            violations.append(
                f"Selected group ID out of bounds [0, {n_groups}) at rank {bad_g}: {int(selected_groups[bad_g])}"
            )
        unique_count = int(np.unique(selected_groups).size)
        if unique_count != k_groups:
            violations.append(f"Duplicate selected groups: {unique_count} unique out of {k_groups}")
        if selection_order == "index" and k_groups > 1:
            if not bool(np.all(selected_groups[:-1] < selected_groups[1:])):
                bad_ord = int(np.flatnonzero(selected_groups[:-1] >= selected_groups[1:])[0])
                violations.append(
                    f"Index-ordered groups not strictly ascending at rank {bad_ord}: "
                    f"{int(selected_groups[bad_ord])} >= {int(selected_groups[bad_ord + 1])}"
                )

        expected_tail = [
            n_groups * ratio + tok if (n_groups * ratio + tok) < length else SENTINEL
            for tok in range(ratio - 1)
        ]
        if tail_values != expected_tail:
            violations.append(f"Tail/sentinel slots mismatch: actual={tail_values}, expected={expected_tail}")

        valid_token_count = int(np.count_nonzero(flat != SENTINEL))
        sentinel_count = int(np.count_nonzero(flat == SENTINEL))
        if valid_token_count != budget + tail_count:
            violations.append(f"Valid token count {valid_token_count} != expected {budget + tail_count}")
        if sentinel_count != sentinel_expected:
            violations.append(f"Sentinel count {sentinel_count} != expected {sentinel_expected}")

        groups_sha256 = sha256_bytes(selected_groups.tobytes())
        top_groups_head = selected_groups[:8].tolist()
        top_groups_tail = selected_groups[-8:].tolist()

        if rank_keys_bytes is not None and selection_order == "score":
            decoded_groups, decoded_scores = decode_rank_keys(
                rank_keys_bytes,
                k_groups=k_groups,
                group_tile=group_tile,
            )
            finite_scores = bool(np.isfinite(decoded_scores).all())
            nonnegative_scores = bool((decoded_scores >= 0.0).all()) if finite_scores else False
            if not finite_scores:
                bad_s = int(np.flatnonzero(~np.isfinite(decoded_scores))[0])
                violations.append(f"Nonfinite QSA score at rank {bad_s}: {decoded_scores[bad_s]}")
            if finite_scores and not nonnegative_scores:
                bad_s = int(np.flatnonzero(decoded_scores < 0.0)[0])
                violations.append(f"Negative QSA score at rank {bad_s}: {float(decoded_scores[bad_s])}")
            if not np.array_equal(decoded_groups, selected_groups):
                bad_rg = int(np.flatnonzero(decoded_groups != selected_groups)[0])
                violations.append(
                    f"rank_keys winner group mismatch vs result at rank {bad_rg}: "
                    f"rank_keys={int(decoded_groups[bad_rg])}, result={int(selected_groups[bad_rg])}"
                )
            if finite_scores and k_groups > 1:
                decreasing = decoded_scores[:-1] > decoded_scores[1:]
                tie_ok = (decoded_scores[:-1] == decoded_scores[1:]) & (
                    decoded_groups[:-1] < decoded_groups[1:]
                )
                order_ok = decreasing | tie_ok
                if not bool(order_ok.all()):
                    bad_o = int(np.flatnonzero(~order_ok)[0])
                    violations.append(
                        f"QSA rank order violated at rank {bad_o}->{bad_o + 1}: "
                        f"(group={int(decoded_groups[bad_o])}, score={float(decoded_scores[bad_o])}) vs "
                        f"(group={int(decoded_groups[bad_o + 1])}, score={float(decoded_scores[bad_o + 1])})"
                    )
            tie_pairs = int(np.count_nonzero(decoded_scores[:-1] == decoded_scores[1:])) if k_groups > 1 else 0
            score_summary = {
                "finite": finite_scores,
                "nonnegative": nonnegative_scores,
                "sha256": sha256_bytes(decoded_scores.tobytes()),
                "max": number(decoded_scores[0]) if decoded_scores.size else None,
                "min": number(decoded_scores[-1]) if decoded_scores.size else None,
                "top5": [number(value) for value in decoded_scores[:5]],
                "bottom5": [number(value) for value in decoded_scores[-5:]],
                "tie_pairs": tie_pairs,
            }

    summary = {
        "valid": not violations,
        "violations": violations,
        "length": length,
        "n_groups": n_groups,
        "ranked_mode": ranked_mode,
        "width": width,
        "k_groups": k_groups,
        "valid_token_count": valid_token_count,
        "tail_token_count": tail_count,
        "sentinel_count": sentinel_count,
        "tail_tokens": tail_values,
        "indices_sha256": sha256_bytes(flat.tobytes()),
        "groups_sha256": groups_sha256,
        "top_groups_head": top_groups_head,
        "top_groups_tail": top_groups_tail,
        "scores": score_summary,
    }
    return summary, selected_groups, decoded_scores


def compare_qsa_layer(
    actual_indices: np.ndarray,
    reference_indices: np.ndarray,
    *,
    actual_groups: np.ndarray | None,
    reference_groups: np.ndarray | None,
    actual_scores: np.ndarray | None,
    reference_scores: np.ndarray | None,
    ratio: int,
    budget: int,
) -> dict[str, object]:
    """Compare one layer's QSA indices and scores against a saved reference."""
    actual = np.asarray(actual_indices, dtype="<i4").reshape(-1)
    reference = np.asarray(reference_indices, dtype="<i4").reshape(-1)
    if actual.shape != reference.shape:
        raise ValueError(f"QSA indices shape mismatch: {actual.shape} vs {reference.shape}")

    index_diffs = np.flatnonzero(actual != reference)
    exact_indices_match = index_diffs.size == 0
    tail_match = bool(np.array_equal(actual[budget:], reference[budget:]))

    first_index_mismatch = None
    if not exact_indices_match:
        slot = int(index_diffs[0])
        first_index_mismatch = {
            "slot": slot,
            "section": "ranked" if slot < budget else "tail",
            "actual": int(actual[slot]),
            "reference": int(reference[slot]),
        }

    k_groups = budget // ratio
    exact_groups_match = exact_indices_match
    same_group_set = exact_indices_match
    mismatched_group_positions = 0
    first_group_mismatch = None
    only_in_actual_count = 0
    only_in_reference_count = 0
    only_in_actual_sample: list[int] = []
    only_in_reference_sample: list[int] = []
    jaccard_overlap = 1.0

    if actual_groups is not None and reference_groups is not None:
        group_diffs = np.flatnonzero(actual_groups != reference_groups)
        mismatched_group_positions = int(group_diffs.size)
        exact_groups_match = mismatched_group_positions == 0
        actual_set = set(actual_groups.tolist())
        ref_set = set(reference_groups.tolist())
        same_group_set = actual_set == ref_set
        union_size = len(actual_set | ref_set)
        jaccard_overlap = len(actual_set & ref_set) / union_size if union_size else 1.0
        only_actual = sorted(actual_set - ref_set)
        only_ref = sorted(ref_set - actual_set)
        only_in_actual_count = len(only_actual)
        only_in_reference_count = len(only_ref)
        only_in_actual_sample = only_actual[:MISMATCH_SAMPLE_LIMIT]
        only_in_reference_sample = only_ref[:MISMATCH_SAMPLE_LIMIT]
        if not exact_groups_match:
            rank = int(group_diffs[0])
            first_group_mismatch = {
                "rank": rank,
                "actual_group": int(actual_groups[rank]),
                "reference_group": int(reference_groups[rank]),
                "actual_score": (
                    number(actual_scores[rank])
                    if actual_scores is not None and rank < actual_scores.size
                    else None
                ),
                "reference_score": (
                    number(reference_scores[rank])
                    if reference_scores is not None and rank < reference_scores.size
                    else None
                ),
            }

    score_comparison: dict[str, object] | None = None
    if actual_scores is not None and reference_scores is not None:
        if actual_scores.shape != reference_scores.shape:
            raise ValueError(f"QSA scores shape mismatch: {actual_scores.shape} vs {reference_scores.shape}")
        actual_bits = actual_scores.view("<u4")
        ref_bits = reference_scores.view("<u4")
        bit_diffs = np.flatnonzero(actual_bits != ref_bits)
        scores_exact_match = bit_diffs.size == 0
        abs_diff = np.abs(actual_scores.astype(np.float64) - reference_scores.astype(np.float64))
        rank_max_abs = float(abs_diff.max()) if abs_diff.size else 0.0
        first_score_diff = None
        if not scores_exact_match:
            rank = int(bit_diffs[0])
            first_score_diff = {
                "rank": rank,
                "actual_group": int(actual_groups[rank]) if actual_groups is not None else None,
                "reference_group": int(reference_groups[rank]) if reference_groups is not None else None,
                "actual_score": number(actual_scores[rank]),
                "reference_score": number(reference_scores[rank]),
                "abs_diff": number(abs_diff[rank]),
            }

        common_exact = 0
        common_count = 0
        common_max_abs = 0.0
        common_worst = None
        if actual_groups is not None and reference_groups is not None:
            actual_map = {
                int(group): (float(score), int(bits))
                for group, score, bits in zip(actual_groups, actual_scores, actual_bits, strict=True)
            }
            ref_map = {
                int(group): (float(score), int(bits))
                for group, score, bits in zip(reference_groups, reference_scores, ref_bits, strict=True)
            }
            for group in sorted(actual_map.keys() & ref_map.keys()):
                common_count += 1
                a_score, a_bits = actual_map[group]
                r_score, r_bits = ref_map[group]
                if a_bits == r_bits:
                    common_exact += 1
                else:
                    delta = abs(a_score - r_score)
                    if common_worst is None or not np.isfinite(delta) or delta > common_max_abs:
                        common_max_abs = delta
                        common_worst = {
                            "group": group,
                            "actual_score": number(a_score),
                            "reference_score": number(r_score),
                            "abs_diff": number(delta),
                        }
        score_comparison = {
            "exact_match": scores_exact_match,
            "mismatched_ranks": int(bit_diffs.size),
            "rank_max_abs": number(rank_max_abs),
            "first_diff": first_score_diff,
            "common_groups_compared": common_count,
            "common_groups_exact_score_matches": common_exact,
            "common_group_score_max_abs": number(common_max_abs),
            "common_group_worst_diff": common_worst,
        }

    return {
        "exact_indices_match": exact_indices_match,
        "exact_groups_match": exact_groups_match,
        "same_group_set": same_group_set,
        "tail_match": tail_match,
        "compared_indices_count": int(actual.size),
        "compared_groups_count": k_groups if actual_groups is not None else 0,
        "compared_tail_count": int(actual.size - budget),
        "mismatched_indices_count": int(index_diffs.size),
        "first_index_mismatch": first_index_mismatch,
        "mismatched_group_positions": mismatched_group_positions,
        "first_group_mismatch": first_group_mismatch,
        "only_in_actual_group_count": only_in_actual_count,
        "only_in_reference_group_count": only_in_reference_count,
        "only_in_actual_groups_sample": only_in_actual_sample,
        "only_in_reference_groups_sample": only_in_reference_sample,
        "jaccard_overlap": number(jaccard_overlap),
        "scores": score_comparison,
    }


def _resolve_scalar_int(ir_module, node_id: str, call_path: tuple[str, ...]) -> int | None:
    """Trace an int scalar value back through enclosing call_path arguments."""
    path = list(call_path)
    current = node_id
    while True:
        node = ir_module.node_map.get(current)
        if node is None:
            return None
        if node.op in ("builtin.scalar_const", "tir.scalar_const"):
            return int(node.attrs["value"])
        if not path:
            return None
        edge_id = path.pop()
        call_node = ir_module.node_map.get(edge_id)
        if call_node is None or "callee" not in call_node.attrs:
            return None
        callee = ir_module.function_map.get(str(call_node.attrs["callee"]))
        if callee is None or current not in callee.parameters:
            return None
        param_index = callee.parameters.index(current)
        current = call_node.inputs[param_index]


def _resolve_call_path_context(ir_module, call_path: tuple[str, ...]) -> tuple[str, int | None, int | None]:
    current_fn = ir_module.entry
    model_layer = None
    state_layer = None
    for edge in call_path:
        call_node = ir_module.node_map.get(edge)
        if call_node is None:
            continue
        metadata = getattr(call_node, "metadata", {}) or {}
        if "layer_index" in metadata:
            model_layer = int(metadata["layer_index"])
        if "state_layer_index" in metadata:
            state_layer = int(metadata["state_layer_index"])
        if "callee" in call_node.attrs:
            current_fn = str(call_node.attrs["callee"])
    return current_fn, model_layer, state_layer


def _find_qsa_calls_in_spec(ir_module, spec: dict[str, object]):
    from flagmega.ir.core.graph_walk import function_nodes
    from flagmega.ir.tir.kernels.kernel_dispatch import kernel_dispatch_for_call

    call_path = tuple(str(edge) for edge in spec.get("call_path", ()))
    current_fn, model_layer, state_layer = _resolve_call_path_context(ir_module, call_path)
    found = []
    for call_id in spec.get("calls", ()):
        node = ir_module.node_map.get(str(call_id))
        if node is None:
            continue
        if node.op == "tir.call":
            dispatch = kernel_dispatch_for_call(ir_module, node)
            if dispatch is not None and dispatch.semantic_op == "nn.qsa_indexer":
                found.append((call_path, current_fn, node, dispatch, model_layer, state_layer))
        elif node.op == "builtin.call" and "callee" in node.attrs:
            callee_name = str(node.attrs["callee"])
            callee_fn = ir_module.function_map.get(callee_name)
            if callee_fn is None:
                continue
            nested_path = (*call_path, node.id)
            nested_meta = getattr(node, "metadata", {}) or {}
            nested_model = int(nested_meta["layer_index"]) if "layer_index" in nested_meta else model_layer
            nested_state = int(nested_meta["state_layer_index"]) if "state_layer_index" in nested_meta else state_layer
            for child in function_nodes(ir_module, callee_fn):
                if child.op != "tir.call":
                    continue
                dispatch = kernel_dispatch_for_call(ir_module, child)
                if dispatch is not None and dispatch.semantic_op == "nn.qsa_indexer":
                    found.append((nested_path, callee_name, child, dispatch, nested_model, nested_state))
    return found


def discover_qsa_hooks(
    artifact: Path,
    decode_runtime,
    attention_layers: tuple[int, ...],
    index_cache_config,
    *,
    torch,
) -> tuple[list[QsaLayerHook], dict[object, tuple[str, str]], dict[str, dict[str, object]]]:
    """Discover all attention-layer QSA final-merge hooks and live pool views."""
    programs = program_map(artifact, decode_runtime.codegen)
    bindings = launch_bindings(decode_runtime, "decode", programs)
    specs = decode_runtime.codegen.get("kernels") or [decode_runtime.codegen]
    ir_module = decode_runtime.ir_module
    buffer_plan = decode_runtime.buffer_plan
    pools = decode_runtime.diagnostic_memory_pools(clone=False)

    grouped: dict[tuple[tuple[str, ...], str], dict[str, object]] = {}
    for launch_index, (spec, binding) in enumerate(zip(specs, decode_runtime._prepared, strict=True)):
        prepared_kernel = getattr(binding, "prepared", binding)
        qsa_calls = _find_qsa_calls_in_spec(ir_module, spec)
        for call_path, fn_name, qsa_node, dispatch, model_layer, state_layer in qsa_calls:
            site_key = (call_path, qsa_node.id)
            entry = grouped.get(site_key)
            if entry is None:
                entry = {
                    "call_path": call_path,
                    "fn_name": fn_name,
                    "qsa_node": qsa_node,
                    "dispatch": dispatch,
                    "model_layer": model_layer,
                    "state_layer": state_layer,
                    "launches": [],
                }
                grouped[site_key] = entry
            entry["launches"].append((launch_index, spec, prepared_kernel))

    if len(grouped) != len(attention_layers):
        raise RuntimeError(
            f"Expected {len(attention_layers)} QSA sites in decode bucket, found {len(grouped)}"
        )

    max_tokens = int(index_cache_config.num_blocks) * int(index_cache_config.block_size)
    hooks: list[QsaLayerHook] = []
    seen_attention: set[int] = set()
    for entry in grouped.values():
        call_path = entry["call_path"]
        fn_name = entry["fn_name"]
        qsa_node = entry["qsa_node"]
        dispatch = entry["dispatch"]
        launches = entry["launches"]
        microkernel = dispatch.microkernel
        if microkernel is None or microkernel.family != "qsa_indexer":
            raise RuntimeError(f"QSA site {qsa_node.id} lacks a qsa_indexer microkernel selection")
        variant = str(microkernel.variant)
        if variant not in ("decode", "decode_phased"):
            raise RuntimeError(f"Unsupported QSA decode variant {variant!r} at {qsa_node.id}")

        state_layer = entry["state_layer"]
        if state_layer is None and "layer_id" in dispatch.arguments:
            arg_idx = dispatch.arguments.index("layer_id")
            if arg_idx < len(qsa_node.inputs):
                state_layer = _resolve_scalar_int(ir_module, qsa_node.inputs[arg_idx], call_path)
        if state_layer is None or not 0 <= state_layer < len(attention_layers):
            raise RuntimeError(f"Cannot resolve valid attention layer index for QSA site {call_path}/{qsa_node.id}")
        if state_layer in seen_attention:
            raise RuntimeError(f"Duplicate QSA site for attention layer {state_layer}")
        seen_attention.add(state_layer)
        model_layer = attention_layers[state_layer]
        if entry["model_layer"] is not None:
            require("QSA model layer index", entry["model_layer"], model_layer)

        expected_family = f"{microkernel.family}/{variant}"
        for _, spec, _ in launches:
            families = programs[spec["symbol"]]["families"]
            if expected_family not in families:
                raise RuntimeError(
                    f"Launch {spec['symbol']} families {families!r} do not include {expected_family!r}"
                )

        if variant == "decode":
            if len(launches) != 1:
                raise RuntimeError(
                    f"Single-CTA QSA layer {model_layer} expected 1 launch, found {len(launches)}"
                )
            _, final_spec, final_kernel = launches[0]
            final_grid = tuple(int(axis) for axis in final_spec["grid"])
            if final_grid != (1, 1, 1):
                raise RuntimeError(f"Single-CTA QSA layer {model_layer} expected grid (1, 1, 1), got {final_grid}")
            phase_mode = "single_cta"
            score_kernel = None
            score_symbol = None
            score_grid = None
        else:
            if len(launches) != 2:
                raise RuntimeError(
                    f"Phased QSA layer {model_layer} expected 2 launches (score + merge), found {len(launches)}"
                )
            _, score_spec, score_kernel = launches[0]
            _, final_spec, final_kernel = launches[1]
            score_grid = tuple(int(axis) for axis in score_spec["grid"])
            final_grid = tuple(int(axis) for axis in final_spec["grid"])
            if score_grid[0] <= 1 or score_grid[1:] != (1, 1):
                raise RuntimeError(
                    f"Phased QSA layer {model_layer} score launch expected grid (N>1, 1, 1), got {score_grid}"
                )
            if final_grid != (1, 1, 1):
                raise RuntimeError(
                    f"Phased QSA layer {model_layer} merge launch expected grid (1, 1, 1), got {final_grid}"
                )
            phase_mode = "phased_decode"
            score_symbol = str(score_spec["symbol"])

        if list(final_spec.get("calls", ())) != [qsa_node.id]:
            raise RuntimeError(
                f"QSA final launch {final_spec['symbol']} bundles extra calls {final_spec.get('calls')!r}; "
                "cannot guarantee live output capture before reuse"
            )

        attrs = dispatch.semantic_attrs
        ratio = int(attrs["compress_ratio"])
        budget = int(attrs["token_budget"])
        selection_order = str(attrs.get("selection_order", "score"))
        width = budget + ratio - 1
        k_groups = budget // ratio
        max_groups = max_tokens // ratio
        group_tile = 1 << (max(1, max_groups) - 1).bit_length()

        fn_plan = buffer_plan.function_map[fn_name]
        value_map = dict(fn_plan.values)
        result_buffers = value_map.get(qsa_node.id)
        if not result_buffers or len(result_buffers) != 1:
            raise RuntimeError(f"QSA node {qsa_node.id} does not map to a single result buffer")
        result_buf_id = result_buffers[0]
        result_desc = buffer_plan.buffer_map[result_buf_id]
        result_storage = str(result_desc.storage)
        result_key = f"{'/'.join(call_path)}::{result_buf_id}" if call_path else result_buf_id
        if result_storage not in pools or result_key not in pools[result_storage]:
            raise RuntimeError(
                f"Missing live diagnostic view for QSA result {result_storage}:{result_key}"
            )
        result_view = pools[result_storage][result_key]
        if result_view.dtype != torch.int32 or result_view.numel() != width:
            raise RuntimeError(
                f"Unexpected QSA result view {result_key}: dtype={result_view.dtype}, "
                f"shape={tuple(result_view.shape)}, expected int32 with {width} elements"
            )

        kernel_call = next((kc for kc in fn_plan.kernel_calls if kc.call == qsa_node.id), None)
        rank_buf_id = dict(kernel_call.workspaces).get("rank_keys") if kernel_call is not None else None
        rank_storage = None
        rank_key = None
        rank_view = None
        if rank_buf_id is not None:
            rank_desc = buffer_plan.buffer_map[rank_buf_id]
            rank_storage = str(rank_desc.storage)
            rank_key = f"{'/'.join(call_path)}::{rank_buf_id}" if call_path else rank_buf_id
            candidate_view = pools.get(rank_storage, {}).get(rank_key)
            if candidate_view is None:
                raise RuntimeError(
                    f"Missing live diagnostic view for QSA rank_keys {rank_storage}:{rank_key}"
                )
            if candidate_view.dtype != torch.int64 or candidate_view.numel() < k_groups:
                raise RuntimeError(
                    f"Unexpected QSA rank_keys view {rank_key}: dtype={candidate_view.dtype}, "
                    f"shape={tuple(candidate_view.shape)}, expected int64 with >= {k_groups} elements"
                )
            rank_view = candidate_view

        hooks.append(
            QsaLayerHook(
                model_layer=model_layer,
                attention_layer=state_layer,
                call_path=call_path,
                qsa_call_id=qsa_node.id,
                variant=variant,
                phase_mode=phase_mode,
                score_kernel=score_kernel,
                score_symbol=score_symbol,
                score_grid=score_grid,
                final_kernel=final_kernel,
                final_symbol=str(final_spec["symbol"]),
                final_entry_symbol=str(final_spec.get("entry_symbol", final_spec["symbol"])),
                final_grid=final_grid,
                compress_ratio=ratio,
                token_budget=budget,
                width=width,
                k_groups=k_groups,
                selection_order=selection_order,
                max_groups=max_groups,
                group_tile=group_tile,
                result_storage=result_storage,
                result_key=result_key,
                result_view=result_view,
                rank_storage=rank_storage,
                rank_key=rank_key,
                rank_view=rank_view,
            )
        )

    hooks.sort(key=lambda item: item.attention_layer)
    return hooks, bindings, programs


class QsaDecodeCapturer:
    """Hook PreparedKernel._launch to snapshot live QSA outputs after final merge."""

    def __init__(
        self,
        torch,
        device,
        hooks: list[QsaLayerHook],
        bindings: dict[object, tuple[str, str]],
        *,
        prepared_type=None,
        stream_resolver=None,
        active_stream_getter=None,
    ) -> None:
        if prepared_type is None:
            from flagmega.runtime.core.prepared import PreparedKernel

            prepared_type = PreparedKernel
        if stream_resolver is None:
            from flagmega.runtime.core.device_backend import torch_stream

            stream_resolver = torch_stream
        if active_stream_getter is None:
            from triton.runtime.driver import driver

            def _default_stream():
                active = driver.active
                return active.get_current_stream(active.get_current_device())

            active_stream_getter = _default_stream

        self.torch = torch
        self.device = device
        self.hooks = list(hooks)
        self.bindings = bindings
        self.prepared_type = prepared_type
        self.original_launch = prepared_type._launch
        self.stream_resolver = stream_resolver
        self.active_stream_getter = active_stream_getter
        self.expected_launches = Counter(bindings.values())
        self.score_hooks = {hook.score_kernel: hook for hook in self.hooks if hook.score_kernel is not None}
        self.final_hooks = {hook.final_kernel: hook for hook in self.hooks}
        self._observed_launches: list[tuple[str, str]] = []
        self._score_seen: set[int] = set()
        self._captured: dict[int, tuple[object, object | None]] = {}

    def scope(self):
        self._observed_launches.clear()
        self._score_seen.clear()
        self._captured.clear()
        cuda = getattr(self.torch, "cuda", None)
        if cuda is not None and callable(getattr(cuda, "is_current_stream_capturing", None)):
            if cuda.is_current_stream_capturing():
                raise RuntimeError("Eager QSA capture started during CUDA graph capture")

        def hooked_launch(kernel, arguments, *, stream=None, grid=None):
            self._wrap(kernel, arguments, stream=stream, grid=grid)

        return patch.object(self.prepared_type, "_launch", hooked_launch)

    def _wrap(self, kernel, arguments, *, stream=None, grid=None) -> None:
        invocation = self.bindings.get(kernel)
        if invocation is None:
            raise RuntimeError(
                f"Unexpected prepared kernel during QSA decode capture: "
                f"{getattr(getattr(kernel, 'compiled_kernel', None), 'name', kernel)!r}"
            )
        score_hook = self.score_hooks.get(kernel)
        final_hook = self.final_hooks.get(kernel)
        if final_hook is not None and final_hook.phase_mode == "phased_decode":
            if final_hook.attention_layer not in self._score_seen:
                raise RuntimeError(
                    f"QSA merge launched before score phase for layer {final_hook.model_layer}"
                )
        self.original_launch(kernel, arguments, stream=stream, grid=grid)
        self._observed_launches.append(invocation)
        if score_hook is not None:
            if score_hook.attention_layer in self._score_seen:
                raise RuntimeError(
                    f"QSA score phase fired more than once for layer {score_hook.model_layer}"
                )
            self._score_seen.add(score_hook.attention_layer)
        if final_hook is not None:
            if final_hook.attention_layer in self._captured:
                raise RuntimeError(
                    f"QSA merge phase fired more than once for layer {final_hook.model_layer}"
                )
            self._captured[final_hook.attention_layer] = self._snapshot_hook(final_hook, stream)

    def _snapshot_hook(self, hook: QsaLayerHook, stream) -> tuple[object, object | None]:
        cuda = getattr(self.torch, "cuda", None)
        if cuda is not None and self.device is not None and str(self.device).startswith("cuda"):
            raw_stream = self.active_stream_getter() if stream is None else stream
            actual_stream = self.stream_resolver(cuda, self.device, raw_stream)
            with cuda.stream(actual_stream):
                indices_copy = hook.result_view.detach().clone()
                rank_copy = hook.rank_view.detach().clone() if hook.rank_view is not None else None
            actual_stream.synchronize()
            return (
                indices_copy.cpu().contiguous().reshape(-1),
                rank_copy.cpu().contiguous().reshape(-1) if rank_copy is not None else None,
            )
        indices_copy = hook.result_view.detach().clone().cpu().contiguous().reshape(-1)
        rank_copy = (
            hook.rank_view.detach().clone().cpu().contiguous().reshape(-1)
            if hook.rank_view is not None
            else None
        )
        return indices_copy, rank_copy

    def collect(self) -> tuple[dict[int, tuple[object, object | None]], dict[str, int]]:
        actual_counts = Counter(self._observed_launches)
        if actual_counts != self.expected_launches:
            missing = list((self.expected_launches - actual_counts).items())[:8]
            extra = list((actual_counts - self.expected_launches).items())[:8]
            raise RuntimeError(f"Incomplete decode launch trace: missing={missing}, extra={extra}")
        expected_layers = {hook.attention_layer for hook in self.hooks}
        if set(self._captured) != expected_layers:
            raise RuntimeError(
                f"Captured QSA layers {sorted(self._captured)} != expected {sorted(expected_layers)}"
            )
        if self.score_hooks and self._score_seen != expected_layers:
            raise RuntimeError(
                f"Observed QSA score phases {sorted(self._score_seen)} != expected {sorted(expected_layers)}"
            )
        stats = {
            "total_decode_launches": len(self._observed_launches),
            "score_phase_launches": len(self._score_seen),
            "merge_phase_launches": len(self._captured),
        }
        return dict(self._captured), stats


def _torch_dtype_from_name(torch, name: str):
    short = name.removeprefix("torch.")
    dtype = getattr(torch, short, None)
    if dtype is None:
        raise ValueError(f"Unsupported torch dtype {name!r}")
    return dtype


def _write_block(stream, raw: bytes, meta: dict[str, object]) -> dict[str, object]:
    stream.write(raw)
    return {
        **meta,
        "bytes": len(raw),
        "sha256": sha256_bytes(raw),
    }


def _read_verified_block(stream, expected: dict[str, object], expected_meta: dict[str, object]) -> bytes:
    for key, value in expected_meta.items():
        require(f"reference block {key}", expected.get(key), value)
    nbytes = int(expected["bytes"])
    stored = stream.read(nbytes)
    require("reference block byte count", len(stored), nbytes)
    require("reference block SHA-256", sha256_bytes(stored), expected["sha256"])
    return stored


def _observe_prefill(torch, backend, ids, length: int, empty_context: list[int]) -> None:
    torch.cuda.synchronize(backend.device)
    require("backend length", backend.length, length)
    require("state length", backend.state.length, length)
    require("bucket", backend.model.last_bucket_id, "prefill")
    context = (empty_context + list(ids[:length]))[-len(empty_context):] if empty_context else []
    require("host n-gram context", backend.state.context, context)
    for name, metadata in cache_metadata(backend, length).items():
        require(f"{name} seq_lens", metadata["seq_lens"], [length])
        require(f"{name} query bounds", metadata["query_start_loc"], [0, CHUNK])
        require(f"{name} slot base", metadata["slot_mapping"], [length - CHUNK])


def _observe_decode(torch, backend, consumed: list[int], empty_context: list[int]) -> None:
    torch.cuda.synchronize(backend.device)
    length = len(consumed)
    require("backend length", backend.length, length)
    require("state length", backend.state.length, length)
    require("bucket", backend.model.last_bucket_id, "decode")
    context = (empty_context + consumed)[-len(empty_context):] if empty_context else []
    require("host n-gram context", backend.state.context, context)
    for name, metadata in cache_metadata(backend, length).items():
        require(f"{name} seq_lens", metadata["seq_lens"], [length])
        require(f"{name} query bounds", metadata["query_start_loc"], [0, 1])
        require(f"{name} slot base", metadata["slot_mapping"], [length - 1])


def _qsa_contract_from_hooks(hooks: list[QsaLayerHook]) -> dict[str, object]:
    first = hooks[0]
    for hook in hooks[1:]:
        for field in (
            "compress_ratio",
            "token_budget",
            "width",
            "k_groups",
            "selection_order",
            "max_groups",
            "group_tile",
        ):
            require(f"QSA uniform {field}", getattr(hook, field), getattr(first, field))
        require("QSA uniform rank_keys availability", hook.rank_view is not None, first.rank_view is not None)
    return {
        "compress_ratio": first.compress_ratio,
        "token_budget": first.token_budget,
        "width": first.width,
        "k_groups": first.k_groups,
        "selection_order": first.selection_order,
        "max_groups": first.max_groups,
        "group_tile": first.group_tile,
        "has_rank_keys": first.rank_view is not None,
        "attention_layers": [hook.model_layer for hook in hooks],
    }


def _describe_hooks(hooks: list[QsaLayerHook]) -> dict[str, object]:
    variants = sorted({hook.variant for hook in hooks})
    modes = sorted({hook.phase_mode for hook in hooks})
    score_grids = [
        list(grid)
        for grid in sorted({hook.score_grid for hook in hooks if hook.score_grid is not None})
    ]
    merge_grids = [list(grid) for grid in sorted({hook.final_grid for hook in hooks})]
    return {
        "layer_count": len(hooks),
        "variants": variants,
        "phase_modes": modes,
        "score_grids": score_grids,
        "merge_grids": merge_grids,
        "layers": [
            {
                "model_layer": hook.model_layer,
                "attention_layer": hook.attention_layer,
                "variant": hook.variant,
                "phase_mode": hook.phase_mode,
                "score_symbol": hook.score_symbol,
                "score_grid": list(hook.score_grid) if hook.score_grid is not None else None,
                "final_symbol": hook.final_symbol,
                "final_entry_symbol": hook.final_entry_symbol,
                "final_grid": list(hook.final_grid),
                "result_storage": hook.result_storage,
                "result_key": hook.result_key,
                "rank_storage": hook.rank_storage,
                "rank_key": hook.rank_key,
            }
            for hook in hooks
        ],
    }


def run_check(torch, backend, args, ids: tuple[int, ...], report: dict[str, object]) -> int:
    layers, empty_context = layers_for(backend)
    gdn, attention, ple = layers
    require("GDN / attention / PLE layer counts", (len(gdn), len(attention), len(ple)), (30, 10, 1))
    require("max prefill tokens", backend.model.max_prefill_tokens, CHUNK)
    require("prompt IDs in vocabulary", max(ids) < backend.vocab_size, True)
    require("prefill_into available", callable(getattr(backend.model, "prefill_into", None)), True)
    require("empty backend", backend.length, 0)

    directory = args.save or args.reference
    receipt_path = directory / "receipt.json"
    reference = None
    if args.reference is not None:
        if not receipt_path.is_file():
            raise FileNotFoundError(f"Missing reference receipt: {receipt_path}")
        reference = json.loads(receipt_path.read_text(encoding="utf-8"))
        require("reference artifact verified", reference["artifact_verification"]["ok"], True)
        ref_steps = int(reference["contract"]["decode_steps"])
        decode_steps = ref_steps if args.steps is None else args.steps
        require("decode steps vs reference", decode_steps, ref_steps)
    else:
        decode_steps = DEFAULT_DECODE_STEPS if args.steps is None else args.steps

    if decode_steps < MIN_DECODE_STEPS:
        raise ValueError(f"--steps must be at least {MIN_DECODE_STEPS} to cover all group tails, got {decode_steps}")
    if PROMPT_LENGTH + decode_steps > backend.capacity:
        raise ValueError(
            f"PROMPT_LENGTH + steps ({PROMPT_LENGTH + decode_steps}) exceeds capacity ({backend.capacity})"
        )

    for length in PREFILL_LENGTHS:
        backend.prefill(ids[length - CHUNK:length])
        _observe_prefill(torch, backend, ids, length, empty_context)

    prefill_logits = backend.logits.detach().cpu().contiguous()
    prefill_device_id = int(backend.token.item())
    prefill_stats = summarize_logits(torch, prefill_logits)
    prefill_sampled = backend.sample()
    require("prefill sampled vs device_id", prefill_sampled, prefill_device_id)

    decode = backend.model.bucket_runtime("decode")
    hooks, bindings, _ = discover_qsa_hooks(
        args.artifact,
        decode,
        attention,
        backend.state.index.config,
        torch=torch,
    )
    qsa_contract = _qsa_contract_from_hooks(hooks)
    report["qsa_hooks"] = _describe_hooks(hooks)

    contract = {
        "schema": SCHEMA,
        "ids_sha256": report["ids_sha256"],
        "target": report["target"],
        "weights_digest": report["weights_digest"],
        "vocab_size": backend.vocab_size,
        "layer_layout": [list(group) for group in layers],
        "tolerances": TOLERANCE,
        "prefill_lengths": list(PREFILL_LENGTHS),
        "decode_steps": decode_steps,
        "qsa_config": qsa_contract,
    }
    report["contract"] = contract

    if reference is not None:
        require("reference contract", reference["contract"], contract)
        report["reference_artifact"] = reference["artifact"]
        report["reference_manifest_sha256"] = reference["manifest_sha256"]
        report["reference_source"] = reference["source"]
        report["reference_qsa_variants"] = reference.get("qsa_hooks", {}).get("variants")
        forced_tokens = [int(token) for token in reference["forced_decode_tokens"]]
        require("reference forced token count", len(forced_tokens), decode_steps)
    else:
        forced_tokens = []

    prefill_record: dict[str, object] = {
        "length": PROMPT_LENGTH,
        "device_id": prefill_device_id,
        "sampled_id": prefill_sampled,
        "logits": prefill_stats,
        "passed": bool(prefill_stats["finite"] and prefill_device_id == prefill_stats["argmax"]),
    }
    prefill_bin = directory / "prefill_4096.bin"
    prefill_block_meta = {
        "kind": "logits",
        "layer": None,
        "attention_layer": None,
        "shape": list(prefill_logits.shape),
        "dtype": str(prefill_logits.dtype),
    }
    if reference is None:
        with prefill_bin.open("xb") as stream:
            saved_prefill_block = _write_block(stream, tensor_raw_bytes(torch, prefill_logits), prefill_block_meta)
    else:
        with prefill_bin.open("rb") as stream:
            stored = _read_verified_block(stream, reference["prefill"]["block"], prefill_block_meta)
            if stream.read(1):
                raise ValueError("Unexpected trailing data in prefill_4096.bin")
        ref_prefill_logits = torch.frombuffer(
            bytearray(stored),
            dtype=_torch_dtype_from_name(torch, prefill_block_meta["dtype"]),
        ).reshape(prefill_logits.shape)
        prefill_cmp = compare_logits_tensors(torch, prefill_logits, ref_prefill_logits)
        ref_prefill_argmax = int(reference["prefill"]["logits"]["argmax"])
        prefill_record["reference_logits"] = reference["prefill"]["logits"]
        prefill_record["comparison"] = {
            **prefill_cmp,
            "argmax_match": prefill_stats["argmax"] == ref_prefill_argmax,
        }
        prefill_record["passed"] = bool(
            prefill_record["passed"]
            and prefill_stats["argmax"] == ref_prefill_argmax
            and prefill_cmp["tolerance_passed"]
        )
    report["prefill"] = prefill_record

    capturer = QsaDecodeCapturer(torch, backend.device, hooks, bindings)
    replayed: list[bool] = []
    original_replay = decode._replay_step

    def observe_replay(*replay_args, **replay_kwargs):
        result = original_replay(*replay_args, **replay_kwargs)
        replayed.append(bool(result))
        return result

    consumed = list(ids)
    saved_steps: list[dict[str, object]] = []
    next_input = prefill_sampled
    earliest_qsa_mismatch = None
    earliest_logits_mismatch = None
    if reference is not None and not prefill_record["passed"]:
        earliest_logits_mismatch = {
            "step": 0,
            "phase": "prefill",
            "length": PROMPT_LENGTH,
            "actual_argmax": prefill_stats["argmax"],
            "reference_argmax": reference["prefill"]["logits"]["argmax"],
            "comparison": prefill_record["comparison"],
        }

    total_layers_compared = 0
    total_layers_exact_indices = 0
    total_layers_exact_scores = 0
    total_layers_with_scores = 0
    all_logits_exact = bool(reference is not None and prefill_record["comparison"]["exact_match"])
    tail_moduli_covered: set[int] = set()
    n_groups_observed: set[int] = set()

    with patch.object(decode, "_replay_step", observe_replay):
        for step in range(1, decode_steps + 1):
            input_token = next_input if reference is None else forced_tokens[step - 1]
            if reference is None:
                forced_tokens.append(input_token)
            consumed.append(input_token)
            length = len(consumed)
            tail_moduli_covered.add(length % qsa_contract["compress_ratio"])
            n_groups_observed.add(length // qsa_contract["compress_ratio"])

            replay_before = len(replayed)
            with capturer.scope():
                backend.append(input_token)
            captured_layers, launch_stats = capturer.collect()
            if len(replayed) != replay_before:
                raise RuntimeError(f"Step {step} attempted CUDA graph replay during eager QSA capture")

            _observe_decode(torch, backend, consumed, empty_context)
            step_logits = backend.logits.detach().cpu().contiguous()
            step_device_id = int(backend.token.item())
            step_logits_stats = summarize_logits(torch, step_logits)
            step_sampled = backend.sample()
            require(f"step {step} sampled vs device_id", step_sampled, step_device_id)
            next_input = step_sampled

            step_bin = directory / f"step_{step}.bin"
            step_blocks_saved: list[dict[str, object]] = []
            ref_step = reference["steps"][step - 1] if reference is not None else None
            if ref_step is not None:
                require(f"step {step} length", ref_step["length"], length)
                require(f"step {step} input_token", ref_step["input_token"], input_token)
            ref_blocks = iter(ref_step["blocks"]) if ref_step is not None else None

            layer_reports: list[dict[str, object]] = []
            step_passed = bool(step_logits_stats["finite"] and step_device_id == step_logits_stats["argmax"])

            with step_bin.open("rb" if reference is not None else "xb") as stream:
                logits_meta = {
                    "kind": "logits",
                    "layer": None,
                    "attention_layer": None,
                    "shape": list(step_logits.shape),
                    "dtype": str(step_logits.dtype),
                }
                if reference is None:
                    step_blocks_saved.append(
                        _write_block(stream, tensor_raw_bytes(torch, step_logits), logits_meta)
                    )
                    logits_cmp = None
                    ref_logits_summary = None
                else:
                    expected_block = next(ref_blocks, None)
                    if expected_block is None:
                        raise ValueError(f"Missing reference logits block for step {step}")
                    stored_logits = _read_verified_block(stream, expected_block, logits_meta)
                    ref_logits_tensor = torch.frombuffer(
                        bytearray(stored_logits),
                        dtype=_torch_dtype_from_name(torch, logits_meta["dtype"]),
                    ).reshape(step_logits.shape)
                    logits_cmp = compare_logits_tensors(torch, step_logits, ref_logits_tensor)
                    ref_logits_summary = ref_step["logits"]
                    argmax_match = step_logits_stats["argmax"] == int(ref_logits_summary["argmax"])
                    logits_cmp["argmax_match"] = argmax_match
                    all_logits_exact &= bool(logits_cmp["exact_match"])
                    if not (argmax_match and logits_cmp["tolerance_passed"]):
                        step_passed = False
                        if earliest_logits_mismatch is None:
                            earliest_logits_mismatch = {
                                "step": step,
                                "phase": "decode",
                                "length": length,
                                "input_token": input_token,
                                "actual_argmax": step_logits_stats["argmax"],
                                "reference_argmax": int(ref_logits_summary["argmax"]),
                                "comparison": logits_cmp,
                            }

                for hook in hooks:
                    indices_cpu, rank_cpu = captured_layers[hook.attention_layer]
                    indices_np = np.frombuffer(
                        tensor_raw_bytes(torch, indices_cpu),
                        dtype="<i4",
                    ).copy()
                    rank_raw = tensor_raw_bytes(torch, rank_cpu) if rank_cpu is not None else None
                    qsa_summary, selected_groups, decoded_scores = validate_qsa_output(
                        indices_np,
                        length=length,
                        ratio=hook.compress_ratio,
                        budget=hook.token_budget,
                        selection_order=hook.selection_order,
                        group_tile=hook.group_tile,
                        rank_keys_bytes=rank_raw,
                    )
                    layer_passed = bool(qsa_summary["valid"])

                    indices_meta = {
                        "kind": "qsa_indices",
                        "layer": hook.model_layer,
                        "attention_layer": hook.attention_layer,
                        "shape": [hook.width],
                        "dtype": "torch.int32",
                    }
                    scores_meta = {
                        "kind": "qsa_scores",
                        "layer": hook.model_layer,
                        "attention_layer": hook.attention_layer,
                        "shape": [hook.k_groups],
                        "dtype": "torch.float32",
                    }
                    if reference is None:
                        step_blocks_saved.append(_write_block(stream, indices_np.tobytes(), indices_meta))
                        if decoded_scores is not None:
                            step_blocks_saved.append(_write_block(stream, decoded_scores.tobytes(), scores_meta))
                        layer_cmp = None
                    else:
                        expected_idx_block = next(ref_blocks, None)
                        if expected_idx_block is None:
                            raise ValueError(
                                f"Missing reference QSA indices block at step {step} layer {hook.model_layer}"
                            )
                        stored_idx = _read_verified_block(stream, expected_idx_block, indices_meta)
                        ref_indices_np = np.frombuffer(stored_idx, dtype="<i4").copy()
                        ref_groups_np = (
                            ref_indices_np[:hook.token_budget].reshape(hook.k_groups, hook.compress_ratio)[:, 0]
                            // hook.compress_ratio
                            if qsa_summary["ranked_mode"]
                            else None
                        )
                        ref_scores_np = None
                        if decoded_scores is not None:
                            expected_score_block = next(ref_blocks, None)
                            if expected_score_block is None:
                                raise ValueError(
                                    f"Missing reference QSA scores block at step {step} layer {hook.model_layer}"
                                )
                            stored_scores = _read_verified_block(stream, expected_score_block, scores_meta)
                            ref_scores_np = np.frombuffer(stored_scores, dtype="<f4").copy()
                        layer_cmp = compare_qsa_layer(
                            indices_np,
                            ref_indices_np,
                            actual_groups=selected_groups,
                            reference_groups=ref_groups_np,
                            actual_scores=decoded_scores,
                            reference_scores=ref_scores_np,
                            ratio=hook.compress_ratio,
                            budget=hook.token_budget,
                        )
                        total_layers_compared += 1
                        if layer_cmp["exact_indices_match"]:
                            total_layers_exact_indices += 1
                        else:
                            layer_passed = False
                            if earliest_qsa_mismatch is None:
                                earliest_qsa_mismatch = {
                                    "step": step,
                                    "length": length,
                                    "model_layer": hook.model_layer,
                                    "attention_layer": hook.attention_layer,
                                    "comparison": layer_cmp,
                                }
                        if layer_cmp["scores"] is not None:
                            total_layers_with_scores += 1
                            if layer_cmp["scores"]["exact_match"]:
                                total_layers_exact_scores += 1

                    step_passed &= layer_passed
                    layer_entry: dict[str, object] = {
                        "model_layer": hook.model_layer,
                        "attention_layer": hook.attention_layer,
                        "passed": layer_passed,
                        "qsa": qsa_summary,
                    }
                    if layer_cmp is not None:
                        layer_entry["comparison"] = layer_cmp
                    layer_reports.append(layer_entry)

                if ref_blocks is not None:
                    if next(ref_blocks, None) is not None or stream.read(1):
                        raise ValueError(f"Unexpected trailing reference data in step_{step}.bin")

            step_report: dict[str, object] = {
                "step": step,
                "length": length,
                "n_groups": length // qsa_contract["compress_ratio"],
                "tail_modulus": length % qsa_contract["compress_ratio"],
                "input_token": input_token,
                "device_id": step_device_id,
                "sampled_id": step_sampled,
                "logits": step_logits_stats,
                "launches": launch_stats,
                "layers_checked": len(layer_reports),
                "layers": layer_reports,
                "passed": step_passed,
            }
            if logits_cmp is not None:
                step_report["reference_logits"] = ref_logits_summary
                step_report["logits_comparison"] = logits_cmp
            report["steps"].append(step_report)

            if reference is None:
                saved_steps.append(
                    {
                        "step": step,
                        "length": length,
                        "input_token": input_token,
                        "sampled_id": step_sampled,
                        "logits": step_logits_stats,
                        "blocks": step_blocks_saved,
                    }
                )

    expected_layer_checks = decode_steps * len(hooks)
    all_steps_passed = bool(
        prefill_record["passed"] and all(step_row["passed"] for step_row in report["steps"])
    )
    if reference is not None:
        require("compared QSA layer-step count", total_layers_compared, expected_layer_checks)

    report["forced_decode_tokens"] = forced_tokens
    report["summary"] = {
        "decode_steps": decode_steps,
        "attention_layers": len(hooks),
        "expected_layer_step_checks": expected_layer_checks,
        "tail_moduli_covered": sorted(tail_moduli_covered),
        "n_groups_observed": sorted(n_groups_observed),
        "all_tail_moduli_covered": len(tail_moduli_covered) == qsa_contract["compress_ratio"],
        "group_rollover_covered": len(n_groups_observed) >= 2,
        "compared_layer_steps": total_layers_compared,
        "exact_qsa_index_layer_steps": total_layers_exact_indices,
        "compared_score_layer_steps": total_layers_with_scores,
        "exact_qsa_score_layer_steps": total_layers_exact_scores,
        "exact_logits_all_steps": all_logits_exact if reference is not None else None,
        "earliest_qsa_mismatch": earliest_qsa_mismatch,
        "earliest_logits_mismatch": earliest_logits_mismatch,
        "passed": all_steps_passed,
    }

    if not all_steps_passed:
        return 1

    if args.save is not None:
        if receipt_path.exists():
            raise FileExistsError(f"Refusing to overwrite existing receipt: {receipt_path}")
        receipt = {
            "artifact": report["artifact"],
            "manifest_sha256": report["manifest_sha256"],
            "source": report["source"],
            "contract": contract,
            "qsa_hooks": report["qsa_hooks"],
            "artifact_verification": {"ok": True},
            "forced_decode_tokens": forced_tokens,
            "prefill": {
                "length": PROMPT_LENGTH,
                "logits": prefill_stats,
                "block": saved_prefill_block,
            },
            "steps": saved_steps,
        }
        write_json(receipt_path, receipt)
    return 0


def run(args, report: dict[str, object]) -> int:
    ids, report["ids_sha256"] = read_ids(args.ids_file)
    verify_artifact(args.artifact, report)
    manifest_bytes = (args.artifact / "artifact.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    buckets, _ = artifact_contract(manifest)
    for bucket in buckets.values():
        layer_contract(bucket["metadata"])
    weights = manifest["shared_readonly"]
    report.update(
        target=manifest["target"],
        manifest_sha256=sha256_bytes(manifest_bytes),
        weights_digest={key: weights[key] for key in ("digest_kind", "sha256")},
    )

    import flagmega
    import torch
    import triton
    from flagmega.serving.backend import ArtifactBackend

    if not (getattr(torch, "corex", False) and torch.cuda.is_available() and torch.cuda.device_count() == 1):
        raise RuntimeError("Expose exactly one CoreX MR100 through CUDA_VISIBLE_DEVICES")
    gpu = torch.cuda.get_device_name(0)
    if not re.search(r"\bMR[- ]?V?100\b", gpu, re.IGNORECASE):
        raise RuntimeError(f"Expected a CoreX MR100, got {gpu}")
    report.update(
        source=str(Path(flagmega.__file__).resolve()),
        gpu=gpu,
        torch=str(torch.__version__),
        triton=triton.__version__,
        flagtree_revision=os.environ.get("FLAGTREE_REVISION") or getattr(triton, "__git_version__", None),
    )

    if args.save is not None:
        args.save.mkdir(mode=0o700, exist_ok=False)

    torch.set_num_threads(1)
    with torch.inference_mode(), patch.dict(os.environ, {"FLAGMEGA_DISABLE_CUDA_GRAPH": "1"}):
        backend = ArtifactBackend.load(args.artifact, device="cuda:0", cuda_graph=False, warmups=0)
        try:
            return run_check(torch, backend, args, ids, report)
        finally:
            backend.close()


def _parse_args(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--artifact", type=Path, required=True, help="Verified dual-bucket MR100 artifact directory")
    parser.add_argument("--ids-file", type=Path, required=True, help="4096 whitespace-separated prompt token IDs")
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help=f"Eager decode steps after 4096 prefill (default {DEFAULT_DECODE_STEPS} in --save, "
        f"matches reference in --reference; minimum {MIN_DECODE_STEPS})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional JSON report path (defaults to $FLAGMEGA_JOB_DIR/result.json when set)",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--save", type=Path, help="Create a new private reference directory (never overwrites)")
    mode.add_argument("--reference", type=Path, help="Read a completed reference directory and compare")
    return parser, parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    parser, args = _parse_args(argv)
    job = os.environ.get("FLAGMEGA_JOB_DIR")
    output = args.output if args.output is not None else (Path(job) / "result.json" if job else None)
    artifact = args.artifact.resolve()
    ids_file = args.ids_file.resolve()
    target_dir = (args.save or args.reference).resolve()

    if args.steps is not None and args.steps < MIN_DECODE_STEPS:
        parser.error(f"--steps must be at least {MIN_DECODE_STEPS} to cover all group tails")
    if args.save is not None:
        if target_dir.is_relative_to(artifact) or target_dir == ids_file:
            parser.error("--save must be outside the artifact and ids file")
        if args.save.exists():
            parser.error(f"--save directory already exists (refusing to overwrite): {args.save}")
    if output is not None:
        resolved_output = output.resolve()
        if any(resolved_output.is_relative_to(root) for root in (artifact, target_dir)) or resolved_output == ids_file:
            parser.error("Report output must be outside the artifact, reference directory, and ids file")

    command = [sys.executable, *(sys.argv if argv is None else [str(Path(__file__)), *argv])]
    report: dict[str, object] = {
        "schema": SCHEMA,
        "command": command,
        "artifact": str(artifact),
        "ids_file": str(ids_file),
        "mode": "save" if args.save is not None else "compare",
        "directory": str(target_dir),
        "steps": [],
    }
    try:
        code = run(args, report)
    except Exception as error:
        report["error"] = {"type": type(error).__name__, "message": str(error)}
        code = error.returncode if isinstance(error, subprocess.CalledProcessError) else 1
        if type(error).__name__ == "ReviewRequired":
            code = 30

    report["status"] = "passed" if code == 0 else "failed"
    report["exit_code"] = code
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        write_json(output, report)
    print(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False), flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
