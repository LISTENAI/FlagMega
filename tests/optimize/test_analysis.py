# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Analysis injection into ``flagmega opt``: frozen rulesets and finding gates.

The run freezes one ruleset per subject when stage 1 starts, records analyses
of the profiled artifact, and refuses to plan or to measure while a finding is
open unless the plan says ``fix`` (and a re-analysis proves it) or
``accept`` with a rationale.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from flagmega.analyze.engine import RULESET_SCHEMA, build_ruleset, select_packs
from flagmega.analyze.model import finding_fingerprint
from flagmega.optimize import brief as brief_mod
from flagmega.optimize import state as state_mod
from flagmega.optimize.errors import DecisionRequired, StateError, TaskError
from flagmega.optimize.task import freeze_task, load_frozen, task_path, validate_task

from tests.optimize.conftest import FAKE_DIGEST, Harness, task_document

_TOP_ARTIFACT = "a" * 64
_REBUILT = "b" * 64


# ---------------------------------------------------------------------------
# helpers


def _finding_data(
    rule: str = "kernel/standalone-elementwise",
    severity: str = "warning",
    symbol: str = "k1",
) -> dict[str, Any]:
    location: dict[str, Any] = {"kind": "artifact", "entry_symbol": symbol}
    evidence: dict[str, Any] = {"entry_symbol": symbol}
    return {
        "rule": rule,
        "severity": severity,
        "location": location,
        "evidence": evidence,
        "fingerprint": finding_fingerprint(rule, location, evidence),
    }


def _record_analysis_event(
    findings: list[dict[str, Any]] | None = None,
    subject: str = "artifact",
    artifact_sha256: str = FAKE_DIGEST,
    ruleset: dict[str, Any] | None = None,
) -> dict[str, Any]:
    findings = findings or []
    if ruleset is None:
        ruleset = build_ruleset(select_packs(subject=subject))
    warnings = sum(1 for item in findings if item.get("severity") == "warning")
    errors = sum(1 for item in findings if item.get("severity") == "error")
    return {
        "type": "record_analysis",
        "subject": subject,
        "ruleset": ruleset,
        "document_sha256": "a" * 64,
        "artifact_sha256": artifact_sha256,
        "summary": {
            "total": len(findings),
            "by_severity": {"warning": warnings, "error": errors},
        },
        "findings": findings,
    }


def _at_graph_plan(harness: Any, **task_overrides: Any) -> Harness:
    """A loop stopped at GRAPH_PLAN with the profile recorded and no analysis."""

    h: Harness = harness(**task_overrides)
    h.baseline()
    h.begin()
    h.start()
    h.profile(hotspots=["k"])
    h.advance("GRAPH_PLAN")
    return h


def _plan_with(h: Harness, plan: dict[str, Any], hours: float = 0.0) -> None:
    entry = h.plan_kernel("k", no_sota=True)
    h.plan([entry], hours, **plan)


# ---------------------------------------------------------------------------
# A. Task validation


def test_validate_task_accepts_optional_analysis_field():
    result = validate_task(task_document(analysis={"packs": ["kernel-v1"], "rules": []}))
    assert result["analysis"]["packs"] == ["kernel-v1"]


def test_validate_task_rejects_an_unknown_analysis_pack():
    with pytest.raises(TaskError, match="unknown pack 'unknown-pack'"):
        validate_task(task_document(analysis={"packs": ["unknown-pack"], "rules": []}))


def test_validate_task_rejects_an_unknown_analysis_rule():
    with pytest.raises(TaskError, match="unknown rule 'kernel/nope'"):
        validate_task(task_document(analysis={"packs": [], "rules": ["kernel/nope"]}))


def test_validate_task_rejects_unknown_analysis_keys():
    with pytest.raises(TaskError, match="unknown key"):
        validate_task(task_document(analysis={"packs": [], "rules": [], "mode": "strict"}))


def test_freeze_task_round_trips_the_analysis_field(tmp_path: Path):
    document = task_document(analysis={"packs": ["kernel-v1"], "rules": []})
    path = task_path(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(document, sort_keys=True), encoding="utf-8")

    freeze_task(tmp_path)

    assert load_frozen(tmp_path)["analysis"]["packs"] == ["kernel-v1"]


# ---------------------------------------------------------------------------
# B. Frozen rulesets at start_stage1


def test_start_stage1_freezes_one_ruleset_per_subject(harness: Any):
    h: Harness = harness()
    h.baseline()
    h.begin()

    ruleset = h.state["analysis"]["ruleset"]
    assert ruleset["artifact"]["schema"] == RULESET_SCHEMA
    assert [pack["subject"] for pack in ruleset["artifact"]["packs"]] == ["artifact"]
    assert ruleset["ttgir"]["schema"] == RULESET_SCHEMA
    assert [pack["subject"] for pack in ruleset["ttgir"]["packs"]] == ["ttgir"]


def test_start_stage1_analysis_packs_narrow_the_frozen_ruleset(harness: Any):
    h: Harness = harness(analysis={"packs": ["kernel-v1"], "rules": []})
    h.baseline()
    h.begin()

    ruleset = h.state["analysis"]["ruleset"]
    assert [pack["name"] for pack in ruleset["artifact"]["packs"]] == ["kernel-v1"]
    assert ruleset["ttgir"] is None, "a selection without a TTGIR pack disables that subject"


def test_start_stage1_analysis_rules_narrow_every_pack(harness: Any):
    h: Harness = harness(analysis={"packs": [], "rules": ["kernel/concat"]})
    h.baseline()
    h.begin()

    ruleset = h.state["analysis"]["ruleset"]
    assert [rule["name"] for pack in ruleset["artifact"]["packs"] for rule in pack["rules"]] == [
        "kernel/concat"
    ]
    assert ruleset["ttgir"] is None, "no TTGIR rule was selected, so that subject is disabled"


def test_start_stage1_initialises_empty_records_and_findings(harness: Any):
    h: Harness = harness()
    h.baseline()
    h.begin()

    assert h.state["analysis"]["records"] == {}
    assert h.state["analysis"]["findings"] == {}


# ---------------------------------------------------------------------------
# C. record_analysis lifecycle


@pytest.fixture
def recorder_state(harness: Any) -> dict[str, Any]:
    h: Harness = harness()
    h.baseline()
    h.begin()
    h.start()
    state = h.state
    state["loop"]["id"] = "g002"
    state["measurements"]["top"] = {"artifact_sha256": _TOP_ARTIFACT}
    state["artifacts"]["loops"] = {
        "g001": {"artifact_sha256": _TOP_ARTIFACT, "verified": True},
        "g002": {"artifact_sha256": _REBUILT, "verified": True},
    }
    return state


def test_recorder_accepts_the_integrated_loop_artifact(recorder_state: dict[str, Any]) -> None:
    recorder_state["stage"] = "INTEGRATE"

    state = state_mod.transition(recorder_state, _record_analysis_event(artifact_sha256=_REBUILT))

    assert state["analysis"]["records"]["artifact"]["artifact_sha256"] == _REBUILT


def test_recorder_rejects_a_non_top_analysis_at_graph_plan(recorder_state: dict[str, Any]) -> None:
    recorder_state["stage"] = "GRAPH_PLAN"

    with pytest.raises(StateError) as caught:
        state_mod.transition(recorder_state, _record_analysis_event(artifact_sha256=_REBUILT))

    assert str(caught.value) == (
        f"the analysis names artifact {_REBUILT[:12]}, but the current artifact is "
        f"{_TOP_ARTIFACT[:12]}; analyze the artifact this loop would ship"
    )


def test_recorder_falls_back_to_top_without_a_verified_loop_artifact(
    recorder_state: dict[str, Any],
) -> None:
    recorder_state["stage"] = "INTEGRATE"
    del recorder_state["artifacts"]["loops"]["g001"]
    recorder_state["artifacts"]["loops"]["g002"]["verified"] = False

    state = state_mod.transition(
        recorder_state, _record_analysis_event(artifact_sha256=_TOP_ARTIFACT)
    )
    assert state["analysis"]["records"]["artifact"]["artifact_sha256"] == _TOP_ARTIFACT

    with pytest.raises(StateError) as caught:
        state_mod.transition(state, _record_analysis_event(artifact_sha256=_REBUILT))

    assert str(caught.value) == (
        f"the analysis names artifact {_REBUILT[:12]}, but the current artifact is "
        f"{_TOP_ARTIFACT[:12]}; analyze the artifact this loop would ship"
    )


def test_record_analysis_opens_the_findings_of_the_recorded_subject(harness: Any):
    h = _at_graph_plan(harness)
    finding = _finding_data()

    h.apply(_record_analysis_event(findings=[finding]))

    stored = h.state["analysis"]["findings"][finding["fingerprint"]]
    assert stored["status"] == "open"
    assert stored["subject"] == "artifact"
    record = h.state["analysis"]["records"]["artifact"]
    assert record["artifact_sha256"] == FAKE_DIGEST
    assert record["summary"] == {"total": 1, "by_severity": {"warning": 1, "error": 0}}
    assert record["findings"] == [finding["fingerprint"]]


def test_record_analysis_resolves_a_finding_the_next_run_no_longer_reports(harness: Any):
    h = _at_graph_plan(harness)
    finding = _finding_data()
    h.apply(_record_analysis_event(findings=[finding]))

    h.apply(_record_analysis_event(findings=[]), hours=1.0)

    stored = h.state["analysis"]["findings"][finding["fingerprint"]]
    assert stored["status"] == "resolved"
    assert stored["first_seen"] < stored["resolved_at"]


def test_record_analysis_leaves_other_subjects_untouched(harness: Any):
    h = _at_graph_plan(harness)
    finding = _finding_data()
    h.apply(_record_analysis_event(findings=[finding]))

    h.apply(_record_analysis_event(findings=[], subject="ttgir"))

    assert h.state["analysis"]["findings"][finding["fingerprint"]]["status"] == "open"


def test_record_analysis_keeps_a_waived_finding_waived_across_rebuilds(harness: Any):
    h = _at_graph_plan(harness)
    finding = _finding_data()
    h.apply(_record_analysis_event(findings=[finding]))
    _plan_with(
        h,
        {"findings": {finding["fingerprint"]: {
            "disposition": "accept", "rationale": "outside the measured boundary"}}},
    )
    h.advance("KERNEL_LOOPS")
    h.integrate()

    h.apply(_record_analysis_event(findings=[finding]))

    stored = h.state["analysis"]["findings"][finding["fingerprint"]]
    assert stored["status"] == "waived"
    assert stored["rationale"] == "outside the measured boundary"


def test_record_analysis_rejects_a_ruleset_that_differs_from_the_frozen_one(harness: Any):
    h = _at_graph_plan(harness)

    with pytest.raises(StateError, match="ruleset"):
        h.apply(_record_analysis_event(ruleset={"schema": RULESET_SCHEMA, "packs": []}))


def test_record_analysis_rejects_a_subject_the_task_disabled(harness: Any):
    h = _at_graph_plan(harness, analysis={"packs": ["kernel-v1"], "rules": []})

    with pytest.raises(StateError, match="disables"):
        h.apply(_record_analysis_event(findings=[], subject="ttgir"))


def test_record_analysis_rejects_a_finding_whose_fingerprint_was_edited(harness: Any):
    h = _at_graph_plan(harness)
    finding = {**_finding_data(), "fingerprint": "0" * 64}

    with pytest.raises(StateError, match="fingerprint"):
        h.apply(_record_analysis_event(findings=[finding]))


def test_record_analysis_rejects_an_artifact_other_than_the_current_one(harness: Any):
    h = _at_graph_plan(harness)

    with pytest.raises(StateError, match="current artifact"):
        h.apply(_record_analysis_event(artifact_sha256=_REBUILT))


def test_record_analysis_is_refused_outside_graph_plan_and_integrate(harness: Any):
    h = _at_graph_plan(harness)
    h.apply(_record_analysis_event(findings=[]))
    _plan_with(h, {})
    h.advance("KERNEL_LOOPS")

    with pytest.raises(StateError, match="GRAPH_PLAN or INTEGRATE"):
        h.apply(_record_analysis_event(findings=[]))


# ---------------------------------------------------------------------------
# D. The plan gate


def test_record_plan_refuses_without_a_current_analysis(harness: Any):
    h = _at_graph_plan(harness)

    with pytest.raises(StateError, match="opt analyze"):
        _plan_with(h, {})


def test_record_plan_accepts_a_plan_when_the_analysis_is_clean(harness: Any):
    h = _at_graph_plan(harness)
    h.apply(_record_analysis_event(findings=[]))

    _plan_with(h, {})

    assert h.state["plan"] is not None


def test_record_plan_refuses_an_open_warning_without_a_disposition(harness: Any):
    h = _at_graph_plan(harness)
    h.apply(_record_analysis_event(findings=[_finding_data()]))

    with pytest.raises(StateError, match="open finding"):
        _plan_with(h, {})


def test_record_plan_fix_keeps_the_finding_open_for_the_measurement_gate(harness: Any):
    h = _at_graph_plan(harness)
    finding = _finding_data()
    h.apply(_record_analysis_event(findings=[finding]))

    _plan_with(h, {"findings": {finding["fingerprint"]: {"disposition": "fix"}}})

    stored = h.state["analysis"]["findings"][finding["fingerprint"]]
    assert stored["status"] == "open"
    assert stored["disposition"]["kind"] == "fix"


def test_record_plan_accept_waives_the_finding_with_its_rationale(harness: Any):
    h = _at_graph_plan(harness)
    finding = _finding_data()
    h.apply(_record_analysis_event(findings=[finding]))

    _plan_with(
        h,
        {"findings": {finding["fingerprint"]: {
            "disposition": "accept", "rationale": "covered by the fused epilogue"}}},
    )

    stored = h.state["analysis"]["findings"][finding["fingerprint"]]
    assert stored["status"] == "waived"
    assert stored["rationale"] == "covered by the fused epilogue"


def test_record_plan_rejects_an_accept_without_a_rationale(harness: Any):
    h = _at_graph_plan(harness)
    finding = _finding_data()
    h.apply(_record_analysis_event(findings=[finding]))

    with pytest.raises(StateError, match="rationale"):
        _plan_with(h, {"findings": {finding["fingerprint"]: {"disposition": "accept"}}})


def test_record_plan_rejects_a_disposition_for_an_unknown_finding(harness: Any):
    h = _at_graph_plan(harness)
    h.apply(_record_analysis_event(findings=[]))

    with pytest.raises(StateError, match="not open"):
        _plan_with(h, {"findings": {"0" * 64: {"disposition": "fix"}}})


def test_record_plan_stops_on_an_open_error_finding(harness: Any):
    h = _at_graph_plan(harness)
    h.apply(_record_analysis_event(findings=[_finding_data(severity="error")]))

    with pytest.raises(DecisionRequired, match="error finding"):
        _plan_with(h, {})


# ---------------------------------------------------------------------------
# E. The measurement gate


def test_advance_to_verify_measure_refuses_a_stale_analysis(harness: Any):
    h = _at_graph_plan(harness)
    h.apply(_record_analysis_event(findings=[]))
    _plan_with(h, {})
    h.advance("KERNEL_LOOPS")
    h.integrate()
    h.artifact(digest=_REBUILT)  # the loop rebuilt the artifact after the analysis

    with pytest.raises(StateError, match="stale"):
        h.advance("VERIFY_MEASURE")


def test_advance_to_verify_measure_refuses_a_finding_left_open_by_fix(harness: Any):
    h = _at_graph_plan(harness)
    finding = _finding_data()
    h.apply(_record_analysis_event(findings=[finding]))
    _plan_with(h, {"findings": {finding["fingerprint"]: {"disposition": "fix"}}})
    h.advance("KERNEL_LOOPS")
    h.integrate()
    h.artifact()

    with pytest.raises(StateError, match="open finding"):
        h.advance("VERIFY_MEASURE")


def test_advance_to_verify_measure_accepts_a_reanalysis_that_no_longer_reports_it(harness: Any):
    h = _at_graph_plan(harness)
    finding = _finding_data()
    h.apply(_record_analysis_event(findings=[finding]))
    _plan_with(h, {"findings": {finding["fingerprint"]: {"disposition": "fix"}}})
    h.advance("KERNEL_LOOPS")
    h.integrate()
    h.artifact()
    h.apply(_record_analysis_event(findings=[]))  # the fix landed

    h.advance("VERIFY_MEASURE")

    assert h.state["stage"] == "VERIFY_MEASURE"
    assert h.state["analysis"]["findings"][finding["fingerprint"]]["status"] == "resolved"


def test_advance_to_verify_measure_accepts_an_accepted_finding(harness: Any):
    h = _at_graph_plan(harness)
    finding = _finding_data()
    h.apply(_record_analysis_event(findings=[finding]))
    _plan_with(
        h,
        {"findings": {finding["fingerprint"]: {
            "disposition": "accept", "rationale": "not on the measured path"}}},
    )
    h.advance("KERNEL_LOOPS")
    h.integrate()
    h.artifact()

    h.advance("VERIFY_MEASURE")

    assert h.state["stage"] == "VERIFY_MEASURE"


def test_the_user_can_waive_a_finding_by_answering_a_question(harness: Any):
    h = _at_graph_plan(harness)
    finding = _finding_data(severity="error")
    h.apply(_record_analysis_event(findings=[finding]))
    h.block("The analysis reports an error; waive it?", ["waive", "fix"])
    h.unblock(
        "waive it",
        waive_findings={finding["fingerprint"]: "the rule does not apply to this artifact"},
    )

    stored = h.state["analysis"]["findings"][finding["fingerprint"]]
    assert stored["status"] == "waived"
    assert stored["rationale"] == "the rule does not apply to this artifact"


# ---------------------------------------------------------------------------
# F. The brief


def test_brief_at_graph_plan_names_opt_analyze_before_analysis(harness: Any):
    h = _at_graph_plan(harness)

    action = brief_mod.next_action(h.state)

    assert "flagmega opt analyze" in action


def test_brief_at_graph_plan_names_the_plan_after_a_clean_analysis(harness: Any):
    h = _at_graph_plan(harness)
    h.apply(_record_analysis_event(findings=[]))

    action = brief_mod.next_action(h.state)

    assert "flagmega opt plan" in action


def test_brief_at_graph_plan_names_the_plan_with_open_findings(harness: Any):
    h = _at_graph_plan(harness)
    h.apply(_record_analysis_event(findings=[_finding_data()]))

    action = brief_mod.next_action(h.state)

    assert "flagmega opt plan" in action
    assert "open finding" in action
