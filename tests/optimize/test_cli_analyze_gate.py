# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Artifact digest checks through the real ``flagmega opt analyze`` command."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

import flagmega.cli as cli
from flagmega.analyze.engine import build_ruleset, select_packs
from flagmega.optimize import state as state_mod


@pytest.fixture
def artifact_digest(built_artifact: Path) -> str:
    return hashlib.sha256((built_artifact / "artifact.json").read_bytes()).hexdigest()


def _write_run(
    work: Path,
    stage: str,
    good: str,
    candidate: str | None,
    *,
    verified: bool = True,
) -> None:
    loops = {"g001": {"verified": True, "artifact_sha256": good}}
    if candidate is not None:
        loops["g002"] = {"verified": verified, "artifact_sha256": candidate}
    state = {
        "schema": state_mod.STATE_SCHEMA,
        "stage": stage,
        "loop": {"id": "g002"},
        "measurements": {"top": {"artifact_sha256": good}},
        "artifacts": {"loops": loops},
        # With only TTGIR rules and no evidence, the handler stops after the digest gate.
        "analysis": {"ruleset": {"ttgir": build_ruleset(select_packs(subject="ttgir"))}},
    }
    path = state_mod.state_path(work)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(state), encoding="utf-8")


def _analyze_error(capsys, work: Path, artifact: Path) -> str:
    code = cli.main([
        "opt", "analyze", "--work-dir", str(work), "--artifact", str(artifact), "--json",
    ])
    out = capsys.readouterr()
    assert code == 10, out.out + out.err
    error = json.loads(out.out)["error"]
    assert error["code"] == "optimize_task_error"
    return error["message"]


@pytest.mark.parametrize("stage", ["INTEGRATE", "VERIFY_MEASURE", "DECIDE"])
def test_analyze_accepts_the_verified_loop_artifact(
    tmp_path, capsys, built_artifact, artifact_digest, stage,
) -> None:
    _write_run(tmp_path, stage, "a" * 64, artifact_digest)

    message = _analyze_error(capsys, tmp_path, built_artifact)

    assert "but this loop ships" not in message, message
    assert "there is nothing to analyze" in message


def test_analyze_graph_plan_rejects_an_artifact_other_than_top(
    tmp_path, capsys, built_artifact, artifact_digest,
) -> None:
    good = "a" * 64
    _write_run(tmp_path, "GRAPH_PLAN", good, artifact_digest)

    message = _analyze_error(capsys, tmp_path, built_artifact)

    assert message == (
        f"the artifact at {built_artifact} is {artifact_digest[:12]}, but this loop ships "
        f"{good[:12]}; analyze the artifact the loop would ship"
    )


@pytest.mark.parametrize(
    ("candidate", "verified"),
    [(None, False), ("b" * 64, False), ("g" * 64, True)],
    ids=["missing", "unverified", "non-hex"],
)
def test_analyze_integrate_falls_back_to_top(
    tmp_path, capsys, built_artifact, artifact_digest, candidate, verified,
) -> None:
    _write_run(tmp_path, "INTEGRATE", artifact_digest, candidate, verified=verified)

    message = _analyze_error(capsys, tmp_path, built_artifact)

    assert "but this loop ships" not in message, message
    assert "there is nothing to analyze" in message
