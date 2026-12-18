# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""The task contract: validation, draft answers, freeze, and identity."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from flagmega.optimize import task as task_mod
from flagmega.optimize.errors import TaskError

ANSWERS: dict[str, Any] = {
    "model": {"checkpoint": "/trusted/model", "precision": "bf16"},
    "device": {"model": "NVIDIA B200", "count": 2},
    "metric": {"boundary": "end-to-end decode, 128 generated tokens"},
    "goal": {"target": 120.0},
    "sota": {
        "candidates": [
            {"name": "vllm", "repo": "auto"},
            {"name": "strata", "repo": "https://example.invalid/strata"},
        ]
    },
}


def _mutated(document: dict[str, Any], path: tuple[Any, ...], value: Any) -> dict[str, Any]:
    node: Any = document
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    return document


def _freeze(work: Path) -> dict[str, Any]:
    task_mod.write_draft(work)
    task_mod.apply_answers(work, ANSWERS)
    return task_mod.freeze_task(work)


def test_a_complete_document_validates(manifest) -> None:
    document = manifest()
    assert task_mod.validate_task(document) == document


def test_template_is_a_draft_with_open_questions() -> None:
    template = yaml.safe_load(task_mod.EXAMPLE_FILE.read_text(encoding="utf-8"))
    task_mod.validate_task(template)
    assert set(task_mod.unresolved_paths(template)) == {
        "task",
        "model.checkpoint",
        "model.precision",
        "device.model",
        "metric.boundary",
        "goal.target",
        "sota.candidates[4].repo",
        "stop.target_metric",
    }


def test_unknown_keys_are_rejected(manifest) -> None:
    document = manifest()
    document["bogus"] = 1
    with pytest.raises(TaskError, match="unknown key"):
        task_mod.validate_task(document)

    with pytest.raises(TaskError, match="budgets: unknown key"):
        task_mod.validate_task(manifest(budgets={"bogus": 1}))

    with pytest.raises(TaskError, match="model: unknown key"):
        task_mod.validate_task(manifest(model={"bogus": 1}))


@pytest.mark.parametrize(
    ("path", "value", "match"),
    [
        (("schema",), "flagmega.optimize.task/v2", "must be"),
        (("task",), "   ", "non-empty"),
        (("model", "checkpoint"), "", "non-empty"),
        (("device", "vendor"), "tpu", "must be one of"),
        (("device", "count"), 0, "integer >= 1"),
        (("workload", "mode"), "train", "must be one of"),
        (("workload", "gen_len"), 0, "integer >= 1"),
        (("metric", "direction"), "sideways", "must be one of"),
        (("metric", "unit"), "", "non-empty"),
        (("metric", "boundary"), " ", "non-empty"),
        (("goal", "target"), -1.0, ">= 0.0"),
        (("goal", "sota", "ratio"), 0.0, "positive"),
        (("goal", "sota", "ratio"), 1.5, "must be <= 1.0"),
        (("goal", "sota", "per_op_oracle"), 1, "must be true or false"),
        (("budgets", "stage2_hours"), 0, "positive"),
        (("budgets", "max_attempts_per_kernel"), 0, "integer >= 1"),
        (("budgets", "noise_pct"), -0.5, ">= 0.0"),
        (("stop", "max_hours"), 0, "positive"),
        (("acceptance", "verifier"), "sometimes", "must be one of"),
        (("sota", "candidates"), [], "non-empty list"),
    ],
)
def test_invalid_values_are_rejected(manifest, path, value, match) -> None:
    with pytest.raises(TaskError, match=match):
        task_mod.validate_task(_mutated(manifest(), path, value))


def test_the_metric_needs_a_unit(manifest) -> None:
    document = manifest()
    del document["metric"]["unit"]
    with pytest.raises(TaskError, match="metric.unit"):
        task_mod.validate_task(document)


def test_goal_and_stop_targets_must_agree(manifest) -> None:
    with pytest.raises(TaskError, match="must equal goal.target"):
        task_mod.validate_task(manifest(goal={"target": 30.0}, stop={"target_metric": 31.0}))
    task_mod.validate_task(manifest(goal={"target": None}, stop={"target_metric": None}))


def test_answering_the_goal_target_moves_the_stop_target(tmp_path: Path) -> None:
    _freeze(tmp_path)
    task_mod.apply_answers(tmp_path, {"goal": {"target": 99.0}})
    draft = task_mod.read_draft(tmp_path)
    assert draft["stop"]["target_metric"] == 99.0

    with pytest.raises(TaskError, match="must equal goal.target"):
        task_mod.apply_answers(tmp_path, {"goal": {"target": 50.0}, "stop": {"target_metric": 60.0}})
    assert task_mod.read_draft(tmp_path)["goal"]["target"] == 99.0


def test_nan_and_bool_numbers_are_rejected(manifest) -> None:
    with pytest.raises(TaskError, match="finite number"):
        task_mod.validate_task(_mutated(manifest(), ("budgets", "stage1_hours"), float("nan")))
    with pytest.raises(TaskError, match="integer"):
        task_mod.validate_task(_mutated(manifest(), ("budgets", "max_big_loops"), True))


def test_auto_device_count_is_allowed(manifest) -> None:
    document = _mutated(manifest(), ("device", "count"), "auto")
    task_mod.validate_task(document)


def test_duplicate_sota_candidates_are_rejected(manifest) -> None:
    document = manifest()
    document["sota"]["candidates"] = [
        {"name": "vllm", "repo": "auto"},
        {"name": "vllm", "repo": "auto"},
    ]
    with pytest.raises(TaskError, match="duplicate candidate"):
        task_mod.validate_task(document)


def test_freeze_refuses_unanswered_questions(tmp_path: Path) -> None:
    path = task_mod.task_path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text(task_mod.EXAMPLE_FILE.read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(TaskError, match="open questions"):
        task_mod.freeze_task(tmp_path)
    assert not task_mod.frozen_path(tmp_path).exists()


def test_write_answers_freeze_round_trip(tmp_path: Path) -> None:
    path = task_mod.write_draft(tmp_path)
    text = path.read_text(encoding="utf-8")
    assert "FlagMega optimization task contract" in text
    assert "ASK" in text

    task_mod.apply_answers(tmp_path, ANSWERS)
    draft = task_mod.read_draft(tmp_path)
    assert task_mod.unresolved_paths(draft) == []
    assert draft["stop"]["target_metric"] == 120.0  # resolved from goal.target

    frozen = task_mod.freeze_task(tmp_path)
    assert frozen == draft
    assert frozen["work_dir"] == "."
    assert frozen["task"] == tmp_path.name
    assert task_mod.load_frozen(tmp_path) == frozen
    assert task_mod.frozen_sha_path(tmp_path).read_text().strip() == task_mod.task_sha256(frozen)


def test_write_draft_requires_force_to_overwrite(tmp_path: Path) -> None:
    task_mod.write_draft(tmp_path)
    with pytest.raises(TaskError, match="already exists"):
        task_mod.write_draft(tmp_path)
    assert task_mod.write_draft(tmp_path, force=True).is_file()


def test_apply_answers_rejects_unknown_keys_without_writing(tmp_path: Path) -> None:
    task_mod.write_draft(tmp_path)
    before = task_mod.task_path(tmp_path).read_text(encoding="utf-8")
    with pytest.raises(TaskError, match="unknown key"):
        task_mod.apply_answers(tmp_path, {"bogus": True})
    assert task_mod.task_path(tmp_path).read_text(encoding="utf-8") == before


def test_freeze_requires_an_existing_draft(tmp_path: Path) -> None:
    with pytest.raises(TaskError, match="cannot read"):
        task_mod.freeze_task(tmp_path)


def test_load_frozen_before_freeze(tmp_path: Path) -> None:
    with pytest.raises(TaskError, match="not frozen"):
        task_mod.load_frozen(tmp_path)


def test_load_frozen_detects_edits(tmp_path: Path) -> None:
    _freeze(tmp_path)
    frozen = task_mod.frozen_path(tmp_path)
    original = frozen.read_text(encoding="utf-8")
    assert "gen_len: 128" in original
    frozen.write_text(original.replace("gen_len: 128", "gen_len: 64"), encoding="utf-8")
    with pytest.raises(TaskError, match="sha256 does not match"):
        task_mod.load_frozen(tmp_path)


def test_load_frozen_requires_the_sha_file(tmp_path: Path) -> None:
    _freeze(tmp_path)
    task_mod.frozen_sha_path(tmp_path).unlink()
    with pytest.raises(TaskError, match="missing its sha256"):
        task_mod.load_frozen(tmp_path)


def test_sha_is_independent_of_layout(manifest) -> None:
    document = manifest()
    reordered = {key: document[key] for key in reversed(list(document))}
    assert task_mod.canonical_json(document) == task_mod.canonical_json(reordered)
    assert task_mod.task_sha256(document) == task_mod.task_sha256(reordered)


def test_draft_changed_tracks_the_frozen_copy(tmp_path: Path) -> None:
    _freeze(tmp_path)
    assert task_mod.draft_changed(tmp_path) is False
    task_mod.apply_answers(tmp_path, {"goal": {"target": 99.0}})
    assert task_mod.draft_changed(tmp_path) is True


def test_discover_work_dir_walks_up(tmp_path: Path) -> None:
    nested = tmp_path / "a" / "b"
    nested.mkdir(parents=True)
    assert task_mod.discover_work_dir(nested) is None

    state = tmp_path / ".local" / "optimize" / "state"
    state.mkdir(parents=True)
    (state / "run.json").write_text("{}", encoding="utf-8")
    assert task_mod.discover_work_dir(nested) == tmp_path.resolve()


def test_ascend_is_a_supported_task_vendor(manifest) -> None:
    document = manifest(device={"vendor": "ascend", "model": "Ascend910_9382"})
    assert task_mod.validate_task(document) == document
