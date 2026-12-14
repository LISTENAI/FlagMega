# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Deterministic gates: ratios, kernel rows, stage gates, and loop decisions."""

from __future__ import annotations

import copy
from typing import Any

import pytest

from flagmega.optimize import gates
from flagmega.optimize.errors import StateError


def check_of(gate: dict[str, Any], ident: str) -> dict[str, Any]:
    for entry in gate["checks"]:
        if entry["id"] == ident:
            return entry
    raise AssertionError(f"no check {ident!r}; got {[entry['id'] for entry in gate['checks']]}")


def to_s1(
    harness,
    *,
    value: float = 38.0,
    sota: float = 40.0,
    kernel: str = "k_attn",
    sota_ms: float = 1.0,
    best_ms: float = 1.0,
    hours: float = 0.0,
):
    h = harness()
    h.baseline(hours=hours)
    h.begin(hours)
    h.sota_e2e(hours=hours, value=sota)
    h.loop(kernel=kernel, sota_ms=sota_ms, best_ms=best_ms, value=value, hours=hours)
    return h


def to_s2(harness, **kwargs: Any):
    h = to_s1(harness, **kwargs)
    h.close("s1_pass", hours=kwargs.get("hours", 0.0))
    return h


def test_ratio_of_uses_the_metric_direction() -> None:
    assert gates.ratio_of("higher", 38.0, 40.0) == pytest.approx(0.95)
    assert gates.ratio_of("lower", 0.8, 1.0) == pytest.approx(1.25)
    assert gates.ratio_of("higher", 1.0, 0.0) is None
    assert gates.ratio_of("lower", 0.0, 1.0) is None
    with pytest.raises(StateError, match="direction"):
        gates.ratio_of("sideways", 1.0, 1.0)


def test_gain_ok_requires_beating_the_noise() -> None:
    assert gates.gain_ok("higher", 20.0, 20.5, 2.0) is True
    assert gates.gain_ok("higher", 20.0, 20.3, 2.0) is False
    assert gates.gain_ok("higher", 20.0, 20.0, 2.0) is False
    assert gates.gain_ok("higher", None, 20.0, 2.0) is True
    assert gates.gain_ok("lower", 100.0, 97.0, 2.0) is True
    assert gates.gain_ok("lower", 100.0, 98.5, 2.0) is False
    assert gates.gain_ok("higher", 20.0, float("nan"), 2.0) is False


def test_promotable_requires_verified_runs_and_passing_numerics() -> None:
    good = {"status": "verified", "value": 1.0, "runs": [0.9, 1.0, 1.1], "numerics": "pass"}
    assert gates.promotable(good) is True
    assert gates.promotable({**good, "numerics": None}) is False
    assert gates.promotable({**good, "status": "provisional"}) is False
    assert gates.promotable({**good, "numerics": "fail"}) is False
    assert gates.promotable({**good, "value": float("nan")}) is False
    assert gates.promotable({**good, "runs": [1.0]}) is False
    assert gates.promotable({**good, "value": 1.05}) is False
    assert gates.promotable(None) is False


def test_a_reference_needs_no_numerics_but_must_not_fail_them() -> None:
    reference = {"status": "verified", "value": 2.0, "runs": [2.0, 2.0]}
    assert gates.valid_reference(reference) is True
    assert gates.valid_reference({**reference, "numerics": "fail"}) is False
    assert gates.promotable(reference) is False


def test_runs_consistent_uses_the_declared_statistic() -> None:
    assert gates.runs_consistent({"value": 2.0, "runs": [1.0, 2.0, 9.0]}) is True
    assert gates.runs_consistent({"value": 4.0, "runs": [1.0, 2.0, 9.0], "statistic": "mean"}) is True
    assert gates.runs_consistent({"value": 4.0, "runs": [1.0, 2.0, 9.0]}) is False
    assert gates.runs_consistent({"value": 1.0, "runs": [1.0], "statistic": "median"}) is False
    with pytest.raises(StateError, match="statistic must be one of"):
        gates.summarize([1.0, 2.0], "max")


def test_comparisons_need_the_same_metric_boundary_and_setup() -> None:
    left = {"metric": "latency_ms", "unit": "ms", "direction": "lower", "boundary": "attn"}
    assert gates.comparison_mismatch(left, dict(left)) is None
    assert "boundary mismatch" in gates.comparison_mismatch(left, {**left, "boundary": "attn+rope"})
    assert "precision mismatch" in gates.comparison_mismatch({**left, "precision": "fp8"}, left)
    assert "workload mismatch" in gates.comparison_mismatch(
        {**left, "workload": "batch 1"}, {**left, "workload": "batch 8"}
    )


def test_hardware_must_name_the_task_device() -> None:
    policy = {"device": {"model": "RTX 5090"}}
    assert gates.hardware_ok({"hardware": "NVIDIA GeForce RTX 5090"}, policy) is True
    assert gates.hardware_ok({"hardware": "NVIDIA GeForce RTX 5060 Ti"}, policy) is False
    assert gates.hardware_ok({"hardware": "NVIDIA GeForce RTX 5090"}, {"device": {}}) is False


def test_s0_gate_passes_with_a_verified_baseline(harness) -> None:
    h = harness()
    h.baseline()
    gate = gates.evaluate(h.state, "s0")
    assert gate["pass"], gate["summary"]
    assert check_of(gate, "baseline_runs")["detail"].startswith("3 run(s)")


def test_s0_gate_needs_two_runs_and_a_verified_baseline(harness) -> None:
    h = harness()
    h.baseline(status="provisional", runs=[20.0])
    gate = gates.evaluate(h.state, "s0")
    assert gate["pass"] is False
    assert check_of(gate, "baseline")["ok"] is True
    assert check_of(gate, "baseline_verified")["ok"] is False
    assert check_of(gate, "baseline_runs")["ok"] is False


def test_s0_gate_rejects_measurements_from_another_device(harness) -> None:
    h = harness()
    h.baseline(hardware="NVIDIA GeForce RTX 4090")
    gate = gates.evaluate(h.state, "s0")
    assert gate["pass"] is False
    assert check_of(gate, "baseline_hardware")["ok"] is False
    assert check_of(gate, "hardware")["ok"] is False


def to_kernel_loops(harness, kernels):
    h = harness()
    h.baseline()
    h.begin()
    h.to_kernel_loops(kernels(h))
    return h


def test_kernel_rows_cover_every_planned_kernel(harness) -> None:
    h = to_kernel_loops(
        harness,
        lambda h: [
            h.plan_kernel("attn", sota_value=1.0),
            h.plan_kernel("rope", sota_value=0.5),
            h.plan_kernel("sampler", no_sota=True),
        ],
    )
    h.kernel_result("attn", 1.0)
    h.kernel_result("rope", 0.6)

    rows = {row["id"]: row for row in gates.kernel_rows(h.state)}
    assert rows["attn"]["status"] == "qualified"
    assert rows["attn"]["ratio"] == pytest.approx(1.0)
    assert rows["rope"]["status"] == "open"
    assert "83.3%" in rows["rope"]["detail"]
    assert rows["sampler"] == {
        "id": "sampler",
        "status": "no_sota",
        "ok": True,
        "ratio": None,
        "detail": "no SOTA implementation: searched vllm, sglang, tensorrt-llm, llama.cpp: no fused equivalent",
    }

    ready, failures = gates.kernels_ready(h.state)
    assert ready is False
    assert failures and failures[0].startswith("rope:")


def test_kernel_rows_need_a_verified_best(harness) -> None:
    h = to_kernel_loops(harness, lambda h: [h.plan_kernel("attn", sota_value=1.0)])

    row = gates.kernel_rows(h.state)[0]
    assert row["status"] == "open"
    assert "no verified result" in row["detail"]


def test_an_s2_kernel_result_must_come_from_the_task_device(harness) -> None:
    """The no-SOTA fallback keeps a rejected result visible, never eligible."""

    h = to_s2(harness)
    state = copy.deepcopy(h.state)
    result = {
        "status": "verified",
        "numerics": "pass",
        "metric": "latency_ms",
        "unit": "ms",
        "direction": "lower",
        "boundary": "attn decode kernel, batch 1, bf16, kernel time only",
        "value": 1.1,
        "runs": [1.1, 1.1],
        "statistic": "median",
        "hardware": "NVIDIA H800",
    }
    no_sota = {"id": "sampler", "no_sota": True, "no_sota_reason": "searched vllm", "best": result}
    row = gates.kernel_row(state, "sampler", no_sota)
    assert row["ok"] is False
    assert "NVIDIA H800" in row["detail"]

    no_sota["best"] = {**result, "hardware": "NVIDIA GeForce RTX 5090"}
    row = gates.kernel_row(state, "sampler", no_sota)
    assert row["ok"] is True
    assert "no SOTA reference" in row["detail"]

    unpinned = {"id": "later", "sota": None, "best": result}
    assert gates.kernel_row(state, "later", unpinned)["ok"] is False


def test_the_s2_kernel_rule_survives_the_finished_run(harness) -> None:
    """Re-evaluating s2 after DONE must not turn a rejected no-SOTA result into a pass."""

    h = to_s2(harness)
    state = copy.deepcopy(h.state)
    state["phase"] = "DONE"
    result = {
        "status": "verified",
        "numerics": "pass",
        "metric": "latency_ms",
        "unit": "ms",
        "direction": "lower",
        "boundary": "attn decode kernel, batch 1, bf16, kernel time only",
        "value": 1.1,
        "runs": [1.1, 1.1],
        "statistic": "median",
        "hardware": "NVIDIA H800",
    }
    no_sota = {"id": "sampler", "no_sota": True, "no_sota_reason": "searched vllm", "best": result}
    row = gates.kernel_row(state, "sampler", no_sota)
    assert row["ok"] is False
    assert "NVIDIA H800" in row["detail"]


def test_each_gate_evaluates_kernels_under_its_own_rule(harness) -> None:
    h = to_kernel_loops(harness, lambda h: [h.plan_kernel("sampler", no_sota=True)])
    state = copy.deepcopy(h.state)
    state["phase"] = "DONE"

    ready_s1, _ = gates.kernels_ready(state, "s1")
    ready_s2, failures = gates.kernels_ready(state, "s2")
    assert ready_s1 is True
    assert ready_s2 is False
    assert failures == ["sampler: no verified result yet"]

    def kernels_check(verdict: dict) -> dict:
        return next(check for check in verdict["checks"] if check["id"] == "kernels")

    assert kernels_check(gates.evaluate(state, "s1"))["ok"] is True
    assert kernels_check(gates.evaluate(state, "s2"))["ok"] is False
    assert kernels_check(gates.evaluate(h.state, "s2"))["ok"] is False


def test_kernel_rows_reject_unit_mismatch(harness) -> None:
    h = to_kernel_loops(harness, lambda h: [h.plan_kernel("attn", sota_value=0.001)])
    h.kernel_result("attn", 900.0, unit="us")

    row = gates.kernel_rows(h.state)[0]
    assert row["status"] == "open"
    assert "unit mismatch" in row["detail"]


def test_kernel_rows_reject_direction_mismatch(harness) -> None:
    h = to_kernel_loops(harness, lambda h: [h.plan_kernel("attn", sota_value=1.0)])
    h.kernel_result("attn", 0.9, direction="higher")

    row = gates.kernel_rows(h.state)[0]
    assert row["status"] == "open"
    assert "direction mismatch" in row["detail"]


def test_kernel_latency_is_compared_lower_is_better(harness) -> None:
    h = to_kernel_loops(harness, lambda h: [h.plan_kernel("attn", sota_value=1.0)])
    h.kernel_result("attn", 1.1)
    assert gates.kernel_rows(h.state)[0]["ratio"] == pytest.approx(1.0 / 1.1)

    h.kernel_result("attn", 0.9)
    row = gates.kernel_rows(h.state)[0]
    assert row["status"] == "qualified"
    assert row["ratio"] == pytest.approx(1.0 / 0.9)


def test_s1_gate_passes_at_the_ratio(harness) -> None:
    h = to_s1(harness)
    gate = gates.evaluate(h.state, "s1", now=h.at(0))
    assert gate["pass"], gate["summary"]
    assert "95.0%" in check_of(gate, "e2e_ratio")["detail"]
    assert check_of(gate, "profile")["ok"] is True


def test_s1_gate_rejects_profile_evidence_that_does_not_hold_up(harness) -> None:
    h = to_s1(harness)
    h.state["profile"]["overhead_pct"] = 500.0
    gate = gates.evaluate(h.state, "s1", now=h.at(0))
    check = check_of(gate, "profile")
    assert check["ok"] is False
    assert "200%" in check["detail"]
    assert gate["pass"] is False


def test_s2_gate_requires_a_recorded_profile_job(harness) -> None:
    h = to_s2(harness)
    assert check_of(gates.evaluate(h.state, "s2", now=h.at(0)), "profile")["ok"] is True
    h.state["profile"]["job"] = "job-unknown"
    gate = gates.evaluate(h.state, "s2", now=h.at(0))
    check = check_of(gate, "profile")
    assert check["ok"] is False
    assert "never recorded" in check["detail"]


def test_s1_gate_fails_below_the_ratio(harness) -> None:
    h = to_s1(harness, value=30.0)
    gate = gates.evaluate(h.state, "s1", now=h.at(0))
    assert gate["pass"] is False
    ratio = check_of(gate, "e2e_ratio")
    assert ratio["ok"] is False
    assert "75.0%" in ratio["detail"]


def test_s1_gate_needs_a_verified_artifact(harness) -> None:
    h = to_s1(harness)
    h.state["artifacts"]["loops"]["g001"]["verified"] = False
    gate = gates.evaluate(h.state, "s1", now=h.at(0))
    assert gate["pass"] is False
    assert check_of(gate, "artifact")["ok"] is False


def test_s1_gate_binds_the_best_to_its_artifact_digest(harness) -> None:
    h = to_s1(harness)
    h.state["artifacts"]["loops"]["g001"]["artifact_sha256"] = "1" * 64
    gate = gates.evaluate(h.state, "s1", now=h.at(0))
    assert check_of(gate, "artifact")["ok"] is False
    assert "no recorded artifact" in check_of(gate, "artifact")["detail"]


def test_s1_gate_compares_like_with_like(harness) -> None:
    h = to_s1(harness)
    h.state["measurements"]["sota_e2e"]["precision"] = "bf16"
    gate = gates.evaluate(h.state, "s1", now=h.at(0))
    ratio = check_of(gate, "e2e_ratio")
    assert ratio["ok"] is False
    assert "precision mismatch" in ratio["detail"]


def test_s1_gate_rejects_a_sota_from_another_device(harness) -> None:
    h = harness()
    h.baseline()
    h.begin()
    h.sota_e2e(hardware="NVIDIA H800")
    h.loop(kernel="k_attn", value=38.0)
    gate = gates.evaluate(h.state, "s1", now=h.at(0))
    assert gate["pass"] is False
    assert "sota_e2e" in check_of(gate, "hardware")["detail"]


def test_decide_rejects_a_loop_that_is_not_at_decide(harness) -> None:
    h = harness()
    with pytest.raises(StateError, match="active S1 or S2"):
        gates.decide(h.state, now=h.at(0))

    h.baseline()
    h.begin()
    h.start()
    with pytest.raises(StateError, match="DECIDE"):
        gates.decide(h.state, now=h.at(0))


def test_decide_reports_s1_pass_and_blocked(harness) -> None:
    passing = to_s1(harness)
    decision = gates.decide(passing.state, now=passing.at(0))
    assert decision["outcome"] == "s1_pass"
    assert decision["gate"]["pass"] is True

    failing = to_s1(harness, value=30.0)
    decision = gates.decide(failing.state, now=failing.at(0))
    assert decision["outcome"] == "s1_blocked"
    assert "ask the user" in decision["rationale"]


def test_decide_reports_s2_done(harness) -> None:
    h = to_s2(harness)
    h.loop(value=45.0, no_sota=True)
    gate = gates.evaluate(h.state, "s2", now=h.at(0))
    target = check_of(gate, "target")
    assert target["ok"] is True and target["informational"] is True
    assert gates.decide(h.state, now=h.at(0))["outcome"] == "s2_done"


def test_decide_continues_when_the_target_is_met_but_verification_is_not(harness) -> None:
    h = to_s2(harness)
    h.loop(value=45.0, no_sota=True)
    h.state["artifacts"]["loops"]["g002"]["verified"] = False
    decision = gates.decide(h.state, now=h.at(0))
    assert decision["outcome"] == "continue"
    assert "verification is incomplete" in decision["rationale"]


def test_three_no_gain_loops_stall(harness) -> None:
    h = to_s2(
        lambda: harness(goal={"target": 100.0}, stop={"target_metric": 100.0})
    )
    for expected in ("continue", "continue"):
        h.loop(value=38.0, no_sota=True)
        assert gates.decide(h.state, now=h.at(0))["outcome"] == expected
        h.close(expected)

    h.loop(value=38.0, no_sota=True)
    decision = gates.decide(h.state, now=h.at(0))
    assert decision["outcome"] == "s2_stalled"
    assert "without a gain" in decision["rationale"]
    h.close("s2_stalled")
    assert h.state["phase"] == "DONE"
    assert h.state["stop_reason"] == "no_gain"
    assert h.state["stop_kind"] == "no_gain"
    assert gates.verdict(h.state) == "no_gain"
    assert h.state["budget"]["no_gain_rounds"] == 3


def test_a_gain_inside_the_noise_still_counts_as_no_gain(harness) -> None:
    h = to_s2(lambda: harness(goal={"target": 100.0}, stop={"target_metric": 100.0}))
    h.loop(value=38.5, no_sota=True)  # +1.3% < 2% noise
    decision = gates.decide(h.state, now=h.at(0))
    assert decision["counters"]["gained"] is False
    assert decision["counters"]["no_gain_rounds"] == 1


def test_the_total_time_budget_stops_stage_two(harness) -> None:
    h = to_s2(
        lambda: harness(
            goal={"target": 100.0},
            stop={"target_metric": 100.0, "max_hours": 1.0},
        )
    )
    h.loop(value=38.0, no_sota=True, hours=0.5)
    decision = gates.decide(h.state, now=h.at(2.0))
    assert decision["outcome"] == "s2_budget"
    assert "total time" in decision["rationale"]
    h.close("s2_budget", hours=2.0)
    assert h.state["stop_reason"] == "budget"
    assert h.state["stop_kind"] == "budget"


def test_a_stop_with_incomplete_verification_asks_the_user(harness) -> None:
    """A budget stop cannot freeze a disputed result in DONE."""

    h = to_s2(
        lambda: harness(
            goal={"target": 100.0},
            stop={"target_metric": 100.0, "max_hours": 1.0},
        )
    )
    h.loop(value=38.0, no_sota=True, hours=0.5)
    result = h.state["kernels"]["k_attn"]["latest"]
    h.apply({"type": "verify_measurement", "id": result["id"], "status": "disputed", "note": "shared card"})

    decision = gates.decide(h.state, now=h.at(2.0))
    assert decision["outcome"] == "s2_budget"
    assert check_of(decision["gate"], "kernels")["ok"] is False

    h.close("s2_budget", hours=2.0)
    assert h.state["phase"] == "BLOCKED_USER"
    assert h.state["gates"]["s2"]["pass"] is False
    assert h.state["stop_kind"] is None
    assert "verification is incomplete" in h.state["questions"][-1]["text"]

    h.finish("the user stopped with a disputed kernel", hours=2.0)
    assert h.state["phase"] == "DONE"
    assert h.state["stop_kind"] == "manual"


def test_paused_time_is_not_charged_to_the_budget(harness) -> None:
    h = to_s2(
        lambda: harness(
            goal={"target": 100.0},
            stop={"target_metric": 100.0, "max_hours": 1.0},
        )
    )
    h.to_kernel_loops([h.plan_kernel("k_attn", no_sota=True)], hours=0.25)
    h.block("which fusion next?", [], hours=0.5)
    h.unblock("attention first", hours=10.0)
    assert gates.budget_reasons(h.state, h.at(10.25)) == []
    assert gates.active_hours(h.state, h.at(10.25)) == pytest.approx(0.75)


def test_stop_rule_reports_each_fired_condition(harness) -> None:
    h = to_s1(harness)
    state = copy.deepcopy(h.state)
    state["loop"] = None
    state["stage"] = None
    state["budget"]["no_gain_rounds"] = 3
    ok, detail = gates.stop_rule_met(state, now=h.at(0))
    assert ok is True
    assert "without a measurable gain" in detail


def test_pending_gain_reads_the_loop_at_decide(harness) -> None:
    equal = to_s2(harness)
    equal.loop(value=38.0, no_sota=True)
    assert gates.pending_gain(equal.state) == (1, False)

    improving = to_s2(harness)
    improving.loop(value=45.0, no_sota=True)
    assert gates.pending_gain(improving.state) == (0, True)


def test_waivers_are_scoped_to_named_checks(harness) -> None:
    h = to_s1(harness, value=30.0)
    h.close("s1_blocked")
    h.apply(
        {
            "type": "waive_gate",
            "gate": "s1",
            "checks": ["e2e_ratio"],
            "reason": "user accepted 75% for this release",
        }
    )
    gate = gates.evaluate(h.state, "s1", now=h.at(0))
    assert gate["pass"] is True and gate["waived"] is True
    assert gate["summary"] == "s1 pass (waived)"
    ratio = check_of(gate, "e2e_ratio")
    assert ratio["waived"] is True
    assert "user accepted 75%" in ratio["detail"]


def test_waivers_do_not_leak_to_other_checks(harness) -> None:
    h = to_s1(harness, value=30.0)
    state = copy.deepcopy(h.state)
    state["kernels"]["k_attn"]["best"]["numerics"] = "fail"
    state["waivers"]["s1"] = [
        {"check": "e2e_ratio", "at": h.at(0), "reason": "user accepted the e2e ratio", "question": "q001"}
    ]

    gate = gates.evaluate(state, "s1", now=h.at(0))
    assert gate["pass"] is False
    assert check_of(gate, "e2e_ratio")["ok"] is True
    assert check_of(gate, "kernels")["ok"] is False
    assert "kernels:" in gate["summary"]


def test_integrity_checks_and_completion_cannot_be_waived(harness) -> None:
    h = to_s2(lambda: harness(goal={"target": 100.0}, stop={"target_metric": 100.0}))
    h.loop(value=38.0, no_sota=True)
    h.block("the target looks out of reach; stop?", ["stop", "continue"])
    assert "completion" in gates.failing_checks(h.state, "s2", now=h.at(0))
    with pytest.raises(StateError, match="cannot be waived"):
        h.apply({"type": "waive_gate", "gate": "s2", "checks": ["completion"], "reason": "user stop"})

    # A forged grant is ignored by the gate as well.
    state = copy.deepcopy(h.state)
    state["waivers"]["s2"] = [{"check": "completion", "reason": "forged", "question": "q001"}]
    gate = gates.evaluate(state, "s2", now=h.at(0))
    assert check_of(gate, "completion")["ok"] is False
    assert gate["pass"] is False


def test_a_forged_waiver_cannot_pass_an_unverified_artifact(harness) -> None:
    h = to_s1(harness)
    state = copy.deepcopy(h.state)
    state["artifacts"]["loops"]["g001"]["verified"] = False
    state["waivers"]["s1"] = [{"check": "artifact", "reason": "forged", "question": "q001"}]
    gate = gates.evaluate(state, "s1", now=h.at(0))
    assert check_of(gate, "artifact")["ok"] is False
    assert gate["pass"] is False


def test_evaluate_rejects_an_unknown_stage(harness) -> None:
    h = harness()
    with pytest.raises(StateError, match="unknown gate stage"):
        gates.evaluate(h.state, "s9")
