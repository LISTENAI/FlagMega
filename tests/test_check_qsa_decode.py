# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Focused CPU unit tests for the MR100 QSA decode verification script."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT_PATH = (
    _REPO_ROOT
    / "examples/04-qwen4-35b-a3b/iluvatar-mr100-w4a16/benchmark/check_qsa_decode.py"
)


def _load_module():
    spec = importlib.util.spec_from_file_location("_flagmega_check_qsa_decode", _SCRIPT_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(spec.name, None)
        raise
    return module


qsa_check = _load_module()


def _pack_rank_keys(groups: list[int], scores: list[float], *, group_tile: int, total_slots: int) -> bytes:
    codes = np.zeros((total_slots,), dtype="<u8")
    for idx, (group, score) in enumerate(zip(groups, scores, strict=True)):
        high = np.array([score], dtype="<f4").view("<u4")[0].astype(np.uint64) << np.uint64(32)
        low = np.uint64(group_tile - group)
        codes[idx] = high | low
    return codes.tobytes()


def _build_qsa_indices(groups: list[int], *, length: int, ratio: int, budget: int) -> np.ndarray:
    width = budget + ratio - 1
    out = np.empty((width,), dtype="<i4")
    cursor = 0
    for group in groups:
        for tok in range(ratio):
            out[cursor] = group * ratio + tok
            cursor += 1
    n_groups = length // ratio
    for tok in range(ratio - 1):
        pos = n_groups * ratio + tok
        out[budget + tok] = pos if pos < length else -1
    return out


def test_validate_qsa_output_covers_all_tail_moduli_and_rollover():
    ratio = 4
    budget = 16
    k_groups = budget // ratio
    group_tile = 64
    groups = [10, 3, 7, 12]
    scores = [5.5, 2.25, 2.25, 1.0]
    rank_bytes = _pack_rank_keys(groups, scores, group_tile=group_tile, total_slots=32)

    expected_tails = {
        4097: [4096, -1, -1],
        4098: [4096, 4097, -1],
        4099: [4096, 4097, 4098],
        4100: [-1, -1, -1],
    }
    for length, expected_tail in expected_tails.items():
        indices = _build_qsa_indices(groups, length=length, ratio=ratio, budget=budget)
        summary, selected, decoded_scores = qsa_check.validate_qsa_output(
            indices,
            length=length,
            ratio=ratio,
            budget=budget,
            selection_order="score",
            group_tile=group_tile,
            rank_keys_bytes=rank_bytes,
        )
        assert summary["valid"] is True
        assert summary["violations"] == []
        assert summary["k_groups"] == k_groups
        assert summary["tail_tokens"] == expected_tail
        assert summary["tail_token_count"] == length % ratio
        assert summary["sentinel_count"] == (ratio - 1) - (length % ratio)
        assert summary["valid_token_count"] == budget + (length % ratio)
        assert selected is not None
        assert selected.tolist() == groups
        assert decoded_scores is not None
        assert decoded_scores.tolist() == pytest.approx(scores)
        assert summary["scores"]["finite"] is True
        assert summary["scores"]["tie_pairs"] == 1
        assert summary["indices_sha256"]
        assert summary["groups_sha256"]
        assert summary["scores"]["sha256"]


def test_validate_qsa_output_detects_bounds_duplicate_sentinel_and_order_errors():
    ratio = 4
    budget = 16
    group_tile = 64
    length = 4097

    dup_indices = _build_qsa_indices([5, 5, 8, 9], length=length, ratio=ratio, budget=budget)
    summary, _, _ = qsa_check.validate_qsa_output(
        dup_indices,
        length=length,
        ratio=ratio,
        budget=budget,
        selection_order="score",
        group_tile=group_tile,
    )
    assert summary["valid"] is False
    assert any("Duplicate selected groups" in msg for msg in summary["violations"])

    bad_tail = _build_qsa_indices([1, 2, 3, 4], length=length, ratio=ratio, budget=budget)
    bad_tail[budget + 1] = 4097
    summary, _, _ = qsa_check.validate_qsa_output(
        bad_tail,
        length=length,
        ratio=ratio,
        budget=budget,
        selection_order="score",
        group_tile=group_tile,
    )
    assert summary["valid"] is False
    assert any("Tail/sentinel slots mismatch" in msg for msg in summary["violations"])

    bad_tie_groups = [10, 7, 3, 12]
    bad_tie_scores = [5.5, 2.25, 2.25, 1.0]
    bad_tie_indices = _build_qsa_indices(bad_tie_groups, length=length, ratio=ratio, budget=budget)
    bad_tie_rank = _pack_rank_keys(bad_tie_groups, bad_tie_scores, group_tile=group_tile, total_slots=32)
    summary, _, _ = qsa_check.validate_qsa_output(
        bad_tie_indices,
        length=length,
        ratio=ratio,
        budget=budget,
        selection_order="score",
        group_tile=group_tile,
        rank_keys_bytes=bad_tie_rank,
    )
    assert summary["valid"] is False
    assert any("QSA rank order violated" in msg for msg in summary["violations"])

    nan_rank = _pack_rank_keys([1, 2, 3, 4], [float("nan"), 3.0, 2.0, 1.0], group_tile=group_tile, total_slots=32)
    nan_indices = _build_qsa_indices([1, 2, 3, 4], length=length, ratio=ratio, budget=budget)
    summary, _, _ = qsa_check.validate_qsa_output(
        nan_indices,
        length=length,
        ratio=ratio,
        budget=budget,
        selection_order="score",
        group_tile=group_tile,
        rank_keys_bytes=nan_rank,
    )
    assert summary["valid"] is False
    assert any("Nonfinite QSA score" in msg for msg in summary["violations"])


def test_compare_qsa_layer_exact_order_tie_swap_and_set_mismatch():
    ratio = 4
    budget = 16
    length = 4098
    ref_groups = np.array([10, 3, 7, 12], dtype="<i4")
    ref_scores = np.array([5.5, 2.25, 2.25, 1.0], dtype="<f4")
    ref_indices = _build_qsa_indices(ref_groups.tolist(), length=length, ratio=ratio, budget=budget)

    exact_cmp = qsa_check.compare_qsa_layer(
        ref_indices,
        ref_indices,
        actual_groups=ref_groups,
        reference_groups=ref_groups,
        actual_scores=ref_scores,
        reference_scores=ref_scores,
        ratio=ratio,
        budget=budget,
    )
    assert exact_cmp["exact_indices_match"] is True
    assert exact_cmp["exact_groups_match"] is True
    assert exact_cmp["same_group_set"] is True
    assert exact_cmp["tail_match"] is True
    assert exact_cmp["scores"]["exact_match"] is True
    assert exact_cmp["scores"]["common_group_score_max_abs"] == 0.0

    swapped_groups = np.array([10, 7, 3, 12], dtype="<i4")
    swapped_indices = _build_qsa_indices(swapped_groups.tolist(), length=length, ratio=ratio, budget=budget)
    swap_cmp = qsa_check.compare_qsa_layer(
        swapped_indices,
        ref_indices,
        actual_groups=swapped_groups,
        reference_groups=ref_groups,
        actual_scores=ref_scores,
        reference_scores=ref_scores,
        ratio=ratio,
        budget=budget,
    )
    assert swap_cmp["exact_indices_match"] is False
    assert swap_cmp["exact_groups_match"] is False
    assert swap_cmp["same_group_set"] is True
    assert swap_cmp["jaccard_overlap"] == 1.0
    assert swap_cmp["first_group_mismatch"]["rank"] == 1
    assert swap_cmp["first_group_mismatch"]["actual_group"] == 7
    assert swap_cmp["first_group_mismatch"]["reference_group"] == 3

    diff_groups = np.array([10, 3, 7, 15], dtype="<i4")
    diff_scores = np.array([5.5, 2.25, 2.25, 1.0625], dtype="<f4")
    diff_indices = _build_qsa_indices(diff_groups.tolist(), length=length, ratio=ratio, budget=budget)
    diff_cmp = qsa_check.compare_qsa_layer(
        diff_indices,
        ref_indices,
        actual_groups=diff_groups,
        reference_groups=ref_groups,
        actual_scores=diff_scores,
        reference_scores=ref_scores,
        ratio=ratio,
        budget=budget,
    )
    assert diff_cmp["same_group_set"] is False
    assert diff_cmp["only_in_actual_groups_sample"] == [15]
    assert diff_cmp["only_in_reference_groups_sample"] == [12]
    assert diff_cmp["scores"]["exact_match"] is False
    assert diff_cmp["scores"]["common_groups_compared"] == 3
    assert diff_cmp["scores"]["common_groups_exact_score_matches"] == 3


def test_capturer_snapshots_live_qsa_outputs_before_workspace_reuse(monkeypatch):
    class FakePrepared:
        def __init__(self, name, action):
            self.compiled_kernel = SimpleNamespace(name=name)
            self._action = action

        def _launch(self, arguments, *, stream=None, grid=None):
            self._action(arguments)

    shared_result = torch.zeros((1, 19), dtype=torch.int32)
    shared_rank = torch.zeros((32,), dtype=torch.int64)

    expected_l0 = _build_qsa_indices([2, 4, 6, 8], length=4097, ratio=4, budget=16)
    expected_l1 = _build_qsa_indices([1, 3, 5, 9], length=4097, ratio=4, budget=16)

    def write_l0_merge(_args):
        shared_result.copy_(torch.from_numpy(expected_l0).reshape(1, 19))
        shared_rank.fill_(111)

    def clobber_workspace(_args):
        shared_result.fill_(-999)
        shared_rank.fill_(-888)

    def write_l1_merge(_args):
        shared_result.copy_(torch.from_numpy(expected_l1).reshape(1, 19))
        shared_rank.fill_(222)

    k_score_0 = FakePrepared("l0_score", lambda _a: None)
    k_merge_0 = FakePrepared("l0_merge", write_l0_merge)
    k_attn_0 = FakePrepared("l0_attn", clobber_workspace)
    k_score_1 = FakePrepared("l1_score", lambda _a: None)
    k_merge_1 = FakePrepared("l1_merge", write_l1_merge)
    k_attn_1 = FakePrepared("l1_attn", clobber_workspace)

    hooks = [
        qsa_check.QsaLayerHook(
            model_layer=3,
            attention_layer=0,
            call_path=("layer_3_call",),
            qsa_call_id="qsa_0",
            variant="decode_phased",
            phase_mode="phased_decode",
            score_kernel=k_score_0,
            score_symbol="l0_score",
            score_grid=(64, 1, 1),
            final_kernel=k_merge_0,
            final_symbol="l0_merge",
            final_entry_symbol="l0_merge",
            final_grid=(1, 1, 1),
            compress_ratio=4,
            token_budget=16,
            width=19,
            k_groups=4,
            selection_order="score",
            max_groups=32,
            group_tile=64,
            result_storage="workspace",
            result_key="layer_3_call::res",
            result_view=shared_result,
            rank_storage="qsa_rank_workspace",
            rank_key="layer_3_call::rank",
            rank_view=shared_rank,
        ),
        qsa_check.QsaLayerHook(
            model_layer=7,
            attention_layer=1,
            call_path=("layer_7_call",),
            qsa_call_id="qsa_1",
            variant="decode_phased",
            phase_mode="phased_decode",
            score_kernel=k_score_1,
            score_symbol="l1_score",
            score_grid=(64, 1, 1),
            final_kernel=k_merge_1,
            final_symbol="l1_merge",
            final_entry_symbol="l1_merge",
            final_grid=(1, 1, 1),
            compress_ratio=4,
            token_budget=16,
            width=19,
            k_groups=4,
            selection_order="score",
            max_groups=32,
            group_tile=64,
            result_storage="workspace",
            result_key="layer_7_call::res",
            result_view=shared_result,
            rank_storage="qsa_rank_workspace",
            rank_key="layer_7_call::rank",
            rank_view=shared_rank,
        ),
    ]
    bindings = {
        k_score_0: ("decode", "l0_score"),
        k_merge_0: ("decode", "l0_merge"),
        k_attn_0: ("decode", "l0_attn"),
        k_score_1: ("decode", "l1_score"),
        k_merge_1: ("decode", "l1_merge"),
        k_attn_1: ("decode", "l1_attn"),
    }
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    capturer = qsa_check.QsaDecodeCapturer(
        torch,
        "cpu",
        hooks,
        bindings,
        prepared_type=FakePrepared,
        stream_resolver=lambda _c, _d, s: s,
        active_stream_getter=lambda: None,
    )
    with capturer.scope():
        for kernel in (k_score_0, k_merge_0, k_attn_0, k_score_1, k_merge_1, k_attn_1):
            kernel._launch(())
    captured, stats = capturer.collect()

    assert shared_result.eq(-999).all().item() is True
    assert captured[0][0].numpy().tolist() == expected_l0.tolist()
    assert captured[1][0].numpy().tolist() == expected_l1.tolist()
    assert int(captured[0][1][0].item()) == 111
    assert int(captured[1][1][0].item()) == 222
    assert stats == {
        "total_decode_launches": 6,
        "score_phase_launches": 2,
        "merge_phase_launches": 2,
    }
    described = qsa_check._describe_hooks(hooks)
    assert described["layer_count"] == 2
    assert described["variants"] == ["decode_phased"]
    assert described["phase_modes"] == ["phased_decode"]
    assert described["score_grids"] == [[64, 1, 1]]
    assert described["merge_grids"] == [[1, 1, 1]]
    contract = qsa_check._qsa_contract_from_hooks(hooks)
    assert contract["attention_layers"] == [3, 7]
    assert contract["has_rank_keys"] is True

    with capturer.scope():
        with pytest.raises(RuntimeError, match="before score phase"):
            k_merge_0._launch(())


def test_logits_comparison_and_cli_no_overwrite_guards(tmp_path):
    ref_logits = torch.tensor([[0.5, 2.0, -1.0, 1.5]], dtype=torch.float32)
    same = qsa_check.compare_logits_tensors(torch, ref_logits, ref_logits.clone())
    assert same["exact_match"] is True
    assert same["tolerance_passed"] is True

    far = qsa_check.compare_logits_tensors(torch, ref_logits + 0.5, ref_logits)
    assert far["exact_match"] is False
    assert far["tolerance_passed"] is False
    assert far["exact"]["first_token_id"] == 0

    artifact = tmp_path / "artifact"
    artifact.mkdir()
    ids_file = tmp_path / "4096-1.ids"
    ids_file.write_text("1 2\n", encoding="utf-8")
    existing_save = tmp_path / "existing_ref"
    existing_save.mkdir()
    sentinel_file = existing_save / "keep.txt"
    sentinel_file.write_text("do-not-touch", encoding="utf-8")

    with pytest.raises(SystemExit) as exc_info:
        qsa_check.main(
            [
                "--artifact",
                str(artifact),
                "--ids-file",
                str(ids_file),
                "--save",
                str(existing_save),
            ]
        )
    assert exc_info.value.code == 2
    assert sentinel_file.read_text(encoding="utf-8") == "do-not-touch"

    with pytest.raises(SystemExit) as exc_steps:
        qsa_check.main(
            [
                "--artifact",
                str(artifact),
                "--ids-file",
                str(ids_file),
                "--steps",
                "3",
                "--save",
                str(tmp_path / "new_ref"),
            ]
        )
    assert exc_steps.value.code == 2

    source_text = _SCRIPT_PATH.read_text(encoding="utf-8")
    assert "pickle" not in source_text
    assert "torch.load" not in source_text
