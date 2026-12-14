# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Evidence requirements: what each workflow boundary needs before it may pass.

A boundary evaluates every requirement and refuses with the complete list of
what is missing, each with the command that satisfies it, instead of failing on
the first gap.  These tests pin the requirement vocabulary, the four gated
boundaries (advance, decide, close, report), and the ``opt check`` dry run.
"""

from __future__ import annotations

import json

import pytest

import flagmega.cli as cli
from flagmega.optimize import evidence
from flagmega.optimize import gates
from flagmega.optimize import state as state_mod
from flagmega.optimize.errors import EvidenceMissing


def _subjects(items) -> list[str]:
    return [item.subject for item in items]


# ---------------------------------------------------------------------------
# the requirement vocabulary


def test_a_requirement_serializes_its_subject_detail_remedy_and_gap():
    item = evidence.Requirement(
        subject="profile",
        detail="a profile of this loop's artifact is recorded",
        remedy="run `flagmega opt profile`",
        satisfied=False,
        gap="nothing is recorded",
    )

    assert item.to_data() == {
        "schema": evidence.REQUIREMENT_SCHEMA,
        "subject": "profile",
        "detail": "a profile of this loop's artifact is recorded",
        "remedy": "run `flagmega opt profile`",
        "satisfied": False,
        "gap": "nothing is recorded",
    }


def test_a_satisfied_requirement_omits_the_empty_gap():
    item = evidence.Requirement("plan", "a plan is recorded", "`opt plan`", True)

    data = item.to_data()

    assert data["satisfied"] is True
    assert "gap" not in data


def test_missing_keeps_only_the_unsatisfied_requirements():
    ok = evidence.Requirement("plan", "a plan is recorded", "`opt plan`", True)
    gap = evidence.Requirement("profile", "a profile is recorded", "`opt profile`", False)

    assert evidence.missing([ok, gap]) == [gap]
    assert evidence.missing([ok]) == []


def test_describe_names_each_requirement_with_its_remedy():
    item = evidence.Requirement(
        "profile",
        "a profile is recorded",
        "`opt profile`",
        False,
        gap="nothing is recorded",
    )

    text = evidence.describe([item])

    assert "profile" in text
    assert "a profile is recorded" in text
    assert "nothing is recorded" in text
    assert "`opt profile`" in text


# ---------------------------------------------------------------------------
# the boundaries


def test_advance_to_graph_plan_requires_a_recorded_profile(harness):
    h = harness()
    h.baseline()
    h.begin()
    h.start()

    with pytest.raises(EvidenceMissing) as caught:
        h.advance("GRAPH_PLAN")

    error = caught.value
    assert error.boundary == "advance from PROFILE to GRAPH_PLAN"
    assert _subjects(error.requirements) == ["profile", "graph"]
    data = error.to_data()
    assert data["code"] == "optimize_evidence_missing"
    assert data["boundary"] == "advance from PROFILE to GRAPH_PLAN"
    assert data["requirements"][0]["subject"] == "profile"
    assert data["requirements"][0]["satisfied"] is False
    assert data["requirements"][0]["remedy"]
    assert (state_mod.load_state(h.work) or {}).get("stage") == "PROFILE"

    h.profile()
    h.advance("GRAPH_PLAN")
    assert h.state["stage"] == "GRAPH_PLAN"


def test_advance_to_kernel_loops_requires_a_plan(harness):
    h = harness()
    h.baseline()
    h.begin()
    h.start()
    h.profile()
    h.advance("GRAPH_PLAN")

    with pytest.raises(EvidenceMissing) as caught:
        h.advance("KERNEL_LOOPS")

    assert _subjects(caught.value.requirements) == ["plan"]


def test_advance_to_integrate_names_the_kernels_without_a_result(harness):
    h = harness()
    h.baseline()
    h.begin()
    h.to_kernel_loops()

    with pytest.raises(EvidenceMissing) as caught:
        h.advance("INTEGRATE")

    (kernel,) = caught.value.requirements
    assert kernel.subject == "kernels"
    assert "k" in kernel.gap


def test_advance_to_verify_measure_requires_the_artifact_and_a_current_analysis(harness):
    h = harness()
    h.baseline()
    h.begin()
    h.to_kernel_loops()
    h.kernel_result("k", 1.0)
    h.integrate()

    with pytest.raises(EvidenceMissing) as caught:
        h.advance("VERIFY_MEASURE")

    assert _subjects(caught.value.requirements) == ["artifact", "analysis"]

    h.artifact()
    h.advance("VERIFY_MEASURE")
    assert h.state["stage"] == "VERIFY_MEASURE"


def test_a_stale_analysis_blocks_the_measurement_boundary(harness):
    h = harness()
    h.baseline()
    h.begin()
    h.to_kernel_loops()
    h.kernel_result("k", 1.0)
    h.integrate()
    h.artifact(digest="c" * 64)

    with pytest.raises(EvidenceMissing) as caught:
        h.advance("VERIFY_MEASURE")

    assert _subjects(caught.value.requirements) == ["analysis"]
    assert "cccccccccccc" in caught.value.requirements[0].gap


def test_deciding_requires_a_verified_candidate_measurement(harness):
    h = harness()
    h.baseline()
    h.begin()
    h.to_kernel_loops()
    h.kernel_result("k", 1.0)
    h.integrate()
    h.artifact()
    h.advance("VERIFY_MEASURE")

    with pytest.raises(EvidenceMissing, match="verified candidate measurement"):
        h.advance("DECIDE")

    h.candidate(38.0)
    h.advance("DECIDE")
    assert h.state["stage"] == "DECIDE"


def test_a_preview_decision_without_a_loop_asks_for_nothing(harness):
    h = harness()

    assert evidence.for_decide(h.state) == []


def test_closing_a_loop_requires_figures_of_the_state_it_closes(harness):
    h = harness()
    h.baseline()
    h.begin()
    h.to_kernel_loops()
    h.kernel_result("k", 1.0)
    h.integrate()
    h.artifact()
    h.advance("VERIFY_MEASURE")
    h.candidate(38.0)
    h.advance("DECIDE")
    outcome = gates.decide(h.state, h.at(0))["outcome"]

    with pytest.raises(EvidenceMissing) as caught:
        h.apply({"type": "close_loop", "outcome": outcome, "rationale": "recorded reason"})

    assert _subjects(caught.value.requirements) == ["figures"]
    assert "no figures were collected" in caught.value.requirements[0].gap

    h.figures()
    h.apply({"type": "close_loop", "outcome": outcome, "rationale": "recorded reason"})
    assert h.state["loop"] is None


def test_collected_figures_go_stale_when_the_run_changes(harness):
    h = harness()
    h.figures()
    assert state_mod.figures_problems(h.state) == []

    h.baseline()

    assert "stale" in state_mod.figures_problems(h.state)[0]
    h.figures()
    assert state_mod.figures_problems(h.state) == []


def test_collecting_figures_does_not_change_the_run(harness):
    h = harness()
    before = h.state["revision"]

    h.figures()

    reloaded = state_mod.load_state(h.work)
    assert reloaded is not None
    assert reloaded["revision"] == before
    assert state_mod.figures_problems(reloaded) == []


def _analysis_only_state(*findings: dict) -> dict:
    return {
        "phase": "DONE",
        "analysis": {
            "ruleset": {
                "artifact": {"schema": "flagmega.analysis-ruleset/v1", "packs": []},
                "ttgir": None,
            },
            "records": {},
            "findings": {item["fingerprint"]: item for item in findings},
        },
    }


def test_the_report_requires_no_open_finding():
    fingerprint = "a" * 64
    state = _analysis_only_state(
        {
            "rule": "kernel/concat",
            "subject": "artifact",
            "status": "open",
            "fingerprint": fingerprint,
        }
    )

    (finding,) = evidence.missing(evidence.for_report(state))

    assert finding.subject == "findings"
    assert "kernel/concat" in finding.gap
    assert evidence.missing(evidence.for_report(_analysis_only_state())) == []


# ---------------------------------------------------------------------------
# the CLI dry run and refusal envelope


def _opt(capsys, *argv: str) -> tuple[int, str]:
    code = cli.main(["opt", *argv])
    out = capsys.readouterr()
    return code, out.out + out.err


def test_check_advance_reports_the_missing_evidence(harness, capsys):
    h = harness()
    h.baseline()
    h.begin()
    h.start()

    code, out = _opt(
        capsys,
        "check", "--action", "advance", "--payload", '{"to": "GRAPH_PLAN"}',
        "--work-dir", str(h.work), "--json",
    )

    payload = json.loads(out)
    assert code == 1
    assert payload["action"] == "advance"
    assert payload["accepted"] is False
    assert payload["missing"] == ["profile", "graph"]
    assert payload["requirements"][0]["subject"] == "profile"
    assert payload["requirements"][0]["remedy"]


def test_check_advance_accepts_with_the_evidence_recorded(harness, capsys):
    h = harness()
    h.baseline()
    h.begin()
    h.start()
    h.profile()

    code, out = _opt(
        capsys,
        "check", "--action", "advance", "--payload", '{"to": "GRAPH_PLAN"}',
        "--work-dir", str(h.work), "--json",
    )

    payload = json.loads(out)
    assert code == 0
    assert payload["accepted"] is True
    assert payload["missing"] == []


def test_a_refused_advance_carries_the_requirement_list(harness, capsys):
    h = harness()
    h.baseline()
    h.begin()
    h.start()

    code, out = _opt(capsys, "loop", "advance", "--to", "GRAPH_PLAN", "--work-dir", str(h.work), "--json")

    envelope = json.loads(out)
    assert code == 1
    assert envelope["ok"] is False
    error = envelope["error"]
    assert error["code"] == "optimize_evidence_missing"
    assert error["boundary"] == "advance from PROFILE to GRAPH_PLAN"
    assert [item["subject"] for item in error["requirements"]] == ["profile", "graph"]
