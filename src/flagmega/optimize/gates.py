# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Deterministic gates and decisions for the optimization workflow.

The orchestrator never decides whether a stage passed.  This module reads the
recorded state and returns a check list, a pass flag, and -- at ``DECIDE`` --
one of the documented outcomes.  Every check carries the numbers it used, so a
report can quote the gate instead of paraphrasing it.  Nothing here reads the
wall clock unless the caller omits ``now``.
"""

from __future__ import annotations

import hashlib
import math
import statistics as _statistics
from collections.abc import Mapping
from pathlib import Path
from typing import Any, TypeGuard

from flagmega.optimize import clock
from flagmega.optimize import kernel_trace as kernel_trace_mod
from flagmega.optimize import profile as profile_mod
from flagmega.optimize.errors import StateError

GATE_SCHEMA = "flagmega.optimize.gate/v1"
DECISION_SCHEMA = "flagmega.optimize.decision/v1"
GATE_STAGES = ("s0", "s1", "s2", "done")
WAIVABLE_GATES = ("s1", "s2")
STATISTICS = ("median", "mean")
MIN_RUNS = 2

S1_OUTCOMES = ("s1_pass", "s1_blocked")
S2_OUTCOMES = ("s2_done", "s2_stalled", "s2_budget", "continue")
E2E_KINDS = ("baseline", "sota_e2e", "candidate")
KERNEL_KINDS = ("sota_per_op", "kernel_result")
INTEGRITY_CHECKS = ("best", "kernels", "artifact", "hardware", "generalization", "architecture")
#: Checks no answer can waive: shipping needs a verified best, a verified
#: artifact, and numbers from the task device; completion is decided by the
#: target or a stop rule, never by a waiver.
UNWAIVABLE_CHECKS = ("best", "artifact", "hardware", "generalization", "architecture", "completion")


# ---------------------------------------------------------------------------
# arithmetic shared with the state machine

def _finite(value: Any) -> TypeGuard[int | float]:
    return type(value) in (int, float) and math.isfinite(value)


def summarize(runs: Any, statistic: str = "median") -> float:
    """The comparison value of ``runs`` under ``statistic``."""

    if statistic not in STATISTICS:
        raise StateError(f"statistic must be one of {', '.join(STATISTICS)}")
    if not isinstance(runs, list) or not runs or not all(_finite(item) for item in runs):
        raise StateError("runs must be a non-empty list of finite numbers")
    if statistic == "mean":
        return float(_statistics.fmean(runs))
    return float(_statistics.median(runs))


def same_value(left: float, right: float) -> bool:
    return abs(float(left) - float(right)) <= 1e-9 * max(1.0, abs(float(right)))


def ratio_of(direction: str, value: Any, reference: Any) -> float | None:
    """``value`` as a fraction of ``reference`` in the metric's direction."""

    if direction == "higher":
        if not _finite(reference) or reference <= 0 or not _finite(value):
            return None
        return float(value) / float(reference)
    if direction == "lower":
        if not _finite(value) or value <= 0 or not _finite(reference):
            return None
        return float(reference) / float(value)
    raise StateError(f"unknown metric direction {direction!r}")


def gain_ok(direction: str, old: Any, new: Any, noise_pct: float) -> bool:
    """True when ``new`` beats ``old`` by more than the configured noise."""

    if not _finite(new):
        return False
    if not _finite(old):
        return True
    margin = max(float(noise_pct), 0.0) / 100.0
    if direction == "higher":
        return float(new) > float(old) * (1.0 + margin)
    if direction == "lower":
        return float(new) < float(old) * (1.0 - margin)
    raise StateError(f"unknown metric direction {direction!r}")


# ---------------------------------------------------------------------------
# state views

def policy_of(state: Mapping[str, Any]) -> dict[str, Any]:
    raw = state.get("policy") or {}
    direction = str(raw.get("direction", "higher"))
    if direction not in ("higher", "lower"):
        raise StateError(f"policy.direction must be higher or lower, got {direction!r}")
    return {
        "metric": str(raw.get("metric", "")),
        "unit": str(raw.get("unit", "")),
        "boundary": str(raw.get("boundary", "")),
        "precision": str(raw.get("precision", "")),
        "direction": direction,
        "ratio": float(raw.get("ratio", 0.95)),
        "target": raw.get("target"),
        "noise_pct": float(raw.get("noise_pct", 2.0)),
        "stage1_hours": float(raw.get("stage1_hours", 24.0)),
        "stage2_hours": float(raw.get("stage2_hours", 72.0)),
        "max_big_loops": int(raw.get("max_big_loops", 12)),
        "max_attempts_per_kernel": int(raw.get("max_attempts_per_kernel", 4)),
        "max_parallel_jobs": int(raw.get("max_parallel_jobs", 2)),
        "no_gain_rounds": int(raw.get("no_gain_rounds", 3)),
        "max_hours": float(raw.get("max_hours", 96.0)),
        "device": raw.get("device") or {},
        "workload": raw.get("workload") or {},
        "verifier": str(raw.get("verifier", "async")),
    }


def runs_consistent(measurement: Any) -> bool:
    """The value is the declared statistic of at least two finite runs."""

    if not isinstance(measurement, Mapping):
        return False
    runs = measurement.get("runs")
    if not isinstance(runs, list) or len(runs) < MIN_RUNS:
        return False
    try:
        derived = summarize(runs, str(measurement.get("statistic") or "median"))
    except StateError:
        return False
    return _finite(measurement.get("value")) and same_value(measurement["value"], derived)


def valid_reference(measurement: Any) -> TypeGuard[Mapping[str, Any]]:
    """Verified, consistent with its runs, and not numerically failed."""

    return (
        isinstance(measurement, Mapping)
        and measurement.get("status") == "verified"
        and measurement.get("numerics") != "fail"
        and runs_consistent(measurement)
    )


def promotable(measurement: Any) -> TypeGuard[Mapping[str, Any]]:
    """A result may become ``best`` only when verified with passing numerics."""

    return valid_reference(measurement) and measurement.get("numerics") == "pass"


def _metadata_ok(measurement: Any) -> bool:
    if not isinstance(measurement, Mapping):
        return False
    return all(
        isinstance(measurement.get(key), str) and measurement[key].strip()
        for key in ("boundary", "hardware", "unit")
    )


def hardware_ok(measurement: Any, policy: Mapping[str, Any]) -> bool:
    expected = str((policy.get("device") or {}).get("model") or "").strip().lower()
    actual = str((measurement or {}).get("hardware") or "").strip().lower()
    return bool(expected) and expected in actual


def comparison_mismatch(left: Mapping[str, Any], right: Mapping[str, Any]) -> str | None:
    """Why two measurements cannot be compared, or ``None`` when they can."""

    for key in ("metric", "unit", "direction", "boundary"):
        if left.get(key) != right.get(key):
            return f"{key} mismatch: {left.get(key)!r} vs {right.get(key)!r}"
    for key in ("precision", "workload"):
        if (key in left or key in right) and left.get(key) != right.get(key):
            return f"{key} mismatch: {left.get(key)!r} vs {right.get(key)!r}"
    return None


def kernel_row(
    state: Mapping[str, Any],
    kernel_id: str,
    record: Mapping[str, Any],
    stage: str | None = None,
) -> dict[str, Any]:
    """The gate's view of one planned kernel.

    The rules follow the gate being evaluated, not the run's current phase: a
    finished run re-evaluated as ``s2`` must reach the same verdict it did at
    DECIDE, and a finished run re-evaluated as ``s1`` must still exempt a
    kernel with no SOTA implementation.
    """

    policy = policy_of(state)
    if stage is None:
        phase = state.get("phase")
        if phase == "BLOCKED_USER":
            phase = (state.get("blocked_from") or {}).get("phase")
        stage = "s2" if phase in ("S2", "DONE") else "s1"

    def row(status: str, ok: bool, detail: str, ratio: float | None = None) -> dict[str, Any]:
        return {"id": kernel_id, "status": status, "ok": ok, "ratio": ratio, "detail": detail}

    sota = record.get("sota")
    best = record.get("best")
    if stage == "s2" and (record.get("no_sota") or sota is None):
        # No SOTA to compare against, but a verified result on the task device
        # is still required: the fallback in ``_recompute_kernel`` keeps the
        # last promotable result for diagnostics, even when it is not eligible.
        if not promotable(best):
            return row("open", False, "no verified result yet")
        if not hardware_ok(best, policy):
            return row("open", False, f"result was measured on {best.get('hardware')!r}, not the task device")
        detail = f"verified result {_fmt(best.get('value'), str(best.get('unit') or ''))}"
        if record.get("no_sota"):
            detail += " (no SOTA reference)"
        return row("measured", True, detail)
    if record.get("no_sota"):
        return row(
            "no_sota",
            True,
            f"no SOTA implementation: {record.get('no_sota_reason') or 'reason not recorded'}",
        )
    if not valid_reference(sota):
        return row("open", False, "no verified SOTA measurement pinned")
    if not hardware_ok(sota, policy):
        return row("open", False, f"SOTA was measured on {sota.get('hardware')!r}, not the task device")
    if not promotable(best):
        return row(
            "open",
            False,
            f"SOTA {_fmt(sota.get('value'), str(sota.get('unit') or ''))}; no verified result yet",
        )
    if not hardware_ok(best, policy):
        return row("open", False, f"result was measured on {best.get('hardware')!r}, not the task device")
    mismatch = comparison_mismatch(best, sota)
    if mismatch is not None:
        return row("open", False, f"best and SOTA are not comparable: {mismatch}")
    ratio = ratio_of(str(sota["direction"]), best.get("value"), sota.get("value"))
    ok = ratio is not None and ratio >= policy["ratio"]
    unit = str(sota.get("unit") or "")
    return row(
        "qualified" if ok else "open",
        ok,
        f"{_pct(ratio)} of SOTA ({_fmt(best.get('value'), unit)} vs {_fmt(sota.get('value'), unit)})",
        ratio,
    )


def kernel_rows(state: Mapping[str, Any], stage: str | None = None) -> list[dict[str, Any]]:
    """One row per planned kernel with the ratio the gate would use."""

    kernels = state.get("kernels") or {}
    return [
        kernel_row(state, kernel_id, kernels[kernel_id] or {}, stage)
        for kernel_id in sorted(kernels)
    ]


def kernels_ready(state: Mapping[str, Any], stage: str | None = None) -> tuple[bool, list[str]]:
    rows = kernel_rows(state, stage)
    if not rows:
        return False, ["no kernels registered in the current plan"]
    failures = [f"{row['id']}: {row['detail']}" for row in rows if not row["ok"]]
    return not failures, failures


def failing_kernel_ids(state: Mapping[str, Any], stage: str | None = None) -> list[str]:
    return [row["id"] for row in kernel_rows(state, stage) if not row["ok"]]


# ---------------------------------------------------------------------------
# waivers

def waiver_grants(state: Mapping[str, Any], stage: str) -> list[Mapping[str, Any]]:
    """Every check the user waived for ``stage``, oldest first."""

    grants = (state.get("waivers") or {}).get(stage)
    if not isinstance(grants, list):
        return []
    return [grant for grant in grants if isinstance(grant, Mapping)]


def waiver_for(state: Mapping[str, Any], stage: str, check: str) -> Mapping[str, Any] | None:
    for grant in reversed(waiver_grants(state, stage)):
        if grant.get("check") == check:
            return grant
    return None


def kernels_waived(state: Mapping[str, Any], stage: str) -> bool:
    """A ``kernels`` waiver covers exactly the kernels that failed when it was granted."""

    grant = waiver_for(state, stage, "kernels")
    if grant is None:
        return False
    failing = failing_kernel_ids(state, stage)
    return bool(failing) and set(failing) <= set(grant.get("kernels") or [])


def accepted_kernel_ids(state: Mapping[str, Any], stage: str | None = None) -> list[str]:
    """The planned kernels that passed the gate: each one is a delivered change."""

    return [row["id"] for row in kernel_rows(state, stage) if row["ok"]]


def kernel_trace_ready(
    state: Mapping[str, Any],
    kernel_id: str,
    record: Mapping[str, Any],
) -> tuple[bool, str]:
    """Whether ``kernel_id`` pins a verifiable swimlane, and why not if it does not."""

    pin = record.get("trace")
    if not isinstance(pin, Mapping):
        return False, "no pinned kernel trace"
    job = pin.get("job")
    directory = str(job.get("dir") or "") if isinstance(job, Mapping) else ""
    if not directory:
        return False, "the pinned kernel trace cites no job directory"
    try:
        kernel_trace_mod.verify_kernel_trace(
            pin, job_directory=directory, kernel=kernel_id
        )
    except StateError as error:
        return False, str(error)
    return True, ""


def missing_kernel_traces(state: Mapping[str, Any]) -> dict[str, str]:
    """Every accepted kernel whose pinned trace is absent or no longer verifies."""

    kernels = state.get("kernels") or {}
    missing: dict[str, str] = {}
    for kernel_id in accepted_kernel_ids(state):
        record = kernels.get(kernel_id)
        ok, gap = kernel_trace_ready(state, kernel_id, record if isinstance(record, Mapping) else {})
        if not ok:
            missing[kernel_id] = gap
    return missing


def traces_waived(state: Mapping[str, Any], missing: Mapping[str, str]) -> bool:
    """A trace waiver covers exactly the accepted kernels missing one in this loop."""

    if not missing:
        return False
    loop = state.get("loop")
    loop_id = loop.get("id") if isinstance(loop, Mapping) else None
    for grant in state.get("trace_waivers") or []:
        if not isinstance(grant, Mapping):
            continue
        if grant.get("loop") != loop_id:
            continue
        if set(missing) <= set(grant.get("kernels") or []):
            return True
    return False


def loop_artifact(state: Mapping[str, Any], loop_id: Any) -> Mapping[str, Any] | None:
    record = ((state.get("artifacts") or {}).get("loops") or {}).get(str(loop_id))
    return record if isinstance(record, Mapping) else None


def artifact_latest(state: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """The artifact of the active loop."""

    loop = state.get("loop")
    if not isinstance(loop, Mapping):
        return None
    return loop_artifact(state, loop.get("id"))


def artifact_for(state: Mapping[str, Any], measurement: Any) -> Mapping[str, Any] | None:
    """The artifact a candidate measured, when the digests agree."""

    if not isinstance(measurement, Mapping):
        return None
    record = loop_artifact(state, measurement.get("loop"))
    if record is None or record.get("artifact_sha256") != measurement.get("artifact_sha256"):
        return None
    return record


def artifact_verified(record: Any) -> bool:
    return (
        isinstance(record, Mapping)
        and record.get("verified") is True
        and isinstance(record.get("artifact_sha256"), str)
        and len(record["artifact_sha256"]) == 64
    )


def target_met(state: Mapping[str, Any]) -> bool:
    policy = policy_of(state)
    target = policy.get("target")
    best = (state.get("measurements") or {}).get("best")
    if not _finite(target) or not promotable(best):
        return False
    if policy["direction"] == "higher":
        return float(best["value"]) >= float(target)
    return float(best["value"]) <= float(target)


def paused_hours(state: Mapping[str, Any], at: str, phase: str | None = None) -> float:
    """Hours spent waiting on the user, including an open question."""

    budget = state.get("budget") or {}
    key = "paused_hours" if phase is None else f"paused_{phase.lower()}_hours"
    total = float(budget.get(key, 0.0) or 0.0)
    if state.get("phase") == "BLOCKED_USER":
        origin = state.get("blocked_from") or {}
        if phase is None or origin.get("phase") == phase:
            total += clock.hours_between(origin.get("at"), at)
    return total


def active_hours(state: Mapping[str, Any], at: str, phase: str | None = None) -> float:
    budget = state.get("budget") or {}
    start = state.get("created_at") if phase is None else budget.get(f"stage{phase[1]}_started_at")
    if not start:
        return 0.0
    return max(0.0, clock.hours_between(start, at) - paused_hours(state, at, phase))


def budget_reasons(state: Mapping[str, Any], now: str | None = None) -> list[str]:
    policy = policy_of(state)
    budget = state.get("budget") or {}
    at = now or clock.utcnow()
    reasons: list[str] = []

    total = active_hours(state, at)
    if total >= policy["max_hours"]:
        reasons.append(f"total time {total:.1f}h reached {policy['max_hours']:.0f}h")

    loops = int(budget.get("big_loops", 0) or 0)
    if loops >= policy["max_big_loops"]:
        reasons.append(f"{loops} of {policy['max_big_loops']} big loops used")

    phase = state.get("phase")
    if phase == "BLOCKED_USER":
        phase = (state.get("blocked_from") or {}).get("phase")
    if phase == "S2":
        limit = policy["stage2_hours"] + float(budget.get("stage2_extra_hours", 0.0) or 0.0)
        elapsed = active_hours(state, at, "S2")
        if elapsed >= limit:
            reasons.append(f"stage 2 time {elapsed:.1f}h reached {limit:.1f}h")

    return reasons


def pending_gain(state: Mapping[str, Any]) -> tuple[int, bool] | None:
    """The no-gain count and gain flag the loop at ``DECIDE`` would record.

    The loop compares against the best (or, before any candidate, the
    verified baseline) recorded when it started.
    """

    loop = state.get("loop")
    if not isinstance(loop, Mapping) or state.get("stage") != "DECIDE":
        return None
    policy = policy_of(state)
    best = (state.get("measurements") or {}).get("best")
    gained = bool(
        promotable(best)
        and best.get("loop") == loop.get("id")
        and gain_ok(policy["direction"], loop.get("baseline_best"), best["value"], policy["noise_pct"])
    )
    recorded = int((state.get("budget") or {}).get("no_gain_rounds", 0) or 0)
    return (0 if gained else recorded + 1), gained


def stop_rule_met(state: Mapping[str, Any], now: str | None = None) -> tuple[bool, str]:
    policy = policy_of(state)
    budget = state.get("budget") or {}
    parts: list[str] = []
    pending = pending_gain(state)
    no_gain = pending[0] if pending else int(budget.get("no_gain_rounds", 0) or 0)
    if no_gain >= policy["no_gain_rounds"]:
        parts.append(f"{no_gain} consecutive loop(s) without a measurable gain")
    parts.extend(budget_reasons(state, now))
    return bool(parts), "; ".join(parts)


# ---------------------------------------------------------------------------
# gate evaluation

def _fmt(value: Any, unit: str = "") -> str:
    if not _finite(value):
        return "n/a"
    text = f"{float(value):.4g}"
    return f"{text} {unit}".strip() if unit else text


def _pct(ratio: float | None) -> str:
    if ratio is None:
        return "n/a"
    return f"{ratio * 100:.1f}%"


def _check(checks: list[dict[str, Any]], ident: str, ok: bool, detail: str, **extra: Any) -> None:
    entry = {"id": ident, "ok": bool(ok), "detail": detail}
    entry.update(extra)
    checks.append(entry)


def _measurement_detail(name: str, measurement: Mapping[str, Any] | None, unit: str) -> str:
    if not isinstance(measurement, Mapping):
        return f"no {name} measurement recorded"
    runs = measurement.get("runs") or []
    detail = (
        f"{name} {_fmt(measurement.get('value'), unit)} "
        f"({measurement.get('status', 'unknown')}, {len(runs)} run(s) on {measurement.get('hardware', '?')})"
    )
    if measurement.get("numerics") == "fail":
        detail += "; numerics failed"
    elif runs and not runs_consistent(measurement):
        detail += "; value is not the declared statistic of at least two runs"
    return detail


def _sha256(value: Any) -> bool:
    """True when ``value`` is a lowercase sha256 hex digest."""

    return (
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdef" for char in value)
    )


def _baseline_checks(state: Mapping[str, Any], policy: Mapping[str, Any], checks: list[dict[str, Any]]) -> None:
    baseline = (state.get("measurements") or {}).get("baseline")
    unit = policy["unit"]
    _check(checks, "baseline", isinstance(baseline, Mapping), _measurement_detail("baseline", baseline, unit))
    ok = valid_reference(baseline) and _metadata_ok(baseline)
    _check(
        checks,
        "baseline_verified",
        ok,
        _measurement_detail("baseline", baseline, unit) if baseline else "no verified baseline",
    )
    runs = (baseline or {}).get("runs") or []
    _check(
        checks,
        "baseline_runs",
        len(runs) >= MIN_RUNS,
        f"{len(runs)} run(s); at least {MIN_RUNS} are required before timing is trusted",
    )
    _check(
        checks,
        "baseline_hardware",
        hardware_ok(baseline, policy),
        f"baseline hardware {(baseline or {}).get('hardware', '?')!r} must name "
        f"{(policy.get('device') or {}).get('model', '?')!r}",
    )
    digest = (baseline or {}).get("artifact_sha256")
    named = _sha256(digest)
    _check(
        checks,
        "baseline_artifact",
        named,
        f"baseline artifact sha256 {str(digest)[:12]}"
        if named
        else "the baseline names no artifact digest, so PROFILE has nothing to profile; "
        "record the baseline again with --artifact-sha256 <sha256 of artifact.json>",
    )


def _hardware_checks(state: Mapping[str, Any], policy: Mapping[str, Any], checks: list[dict[str, Any]]) -> None:
    measurements = state.get("measurements") or {}
    named = {
        "baseline": measurements.get("baseline"),
        "sota_e2e": measurements.get("sota_e2e"),
        "best": measurements.get("best"),
    }
    missing = [name for name, item in named.items() if isinstance(item, Mapping) and not hardware_ok(item, policy)]
    _check(
        checks,
        "hardware",
        not missing,
        "all measurements match the requested device"
        if not missing
        else "measurement(s) on another device: " + ", ".join(missing),
    )


def _artifact_check(state: Mapping[str, Any], checks: list[dict[str, Any]]) -> None:
    best = (state.get("measurements") or {}).get("best")
    record = artifact_for(state, best)
    if not isinstance(best, Mapping):
        detail, ok = "no best candidate, so no artifact to ship", False
    elif record is None:
        detail, ok = f"best {best.get('id')} has no recorded artifact for loop {best.get('loop')}", False
    elif not artifact_verified(record):
        detail, ok = f"artifact {record.get('path')} did not pass `flagmega artifact verify`", False
    else:
        detail = f"artifact {record.get('path')} (sha256 {str(record['artifact_sha256'])[:12]}) verified"
        ok = True
    _check(checks, "artifact", ok, detail)


def _generalization_check(state: Mapping[str, Any], checks: list[dict[str, Any]]) -> None:
    best = (state.get("measurements") or {}).get("best")
    record = artifact_for(state, best)
    if record is None:
        record = artifact_latest(state)
    evidence = (record or {}).get("generalization", state.get("generalization"))
    if evidence is None:
        _check(checks, "generalization", False, "artifact has no generalization evidence")
        return
    ok = isinstance(evidence, Mapping) and evidence.get("ok") is True
    summary = evidence.get("summary") if isinstance(evidence, Mapping) else None
    _check(checks, "generalization", ok, str(summary or "generalization evidence is incomplete"))


def _architecture_check(state: Mapping[str, Any], checks: list[dict[str, Any]]) -> None:
    best = (state.get("measurements") or {}).get("best")
    record = artifact_for(state, best) or artifact_latest(state) or {}
    if "architecture" not in record and "architecture" not in state:
        _check(checks, "architecture", False, "artifact has no architecture evidence")
        return
    evidence = record.get("architecture", state.get("architecture"))
    ok = isinstance(evidence, Mapping) and evidence.get("ok") is True
    summary = evidence.get("summary") if isinstance(evidence, Mapping) else None
    _check(checks, "architecture", ok, str(summary or "architecture evidence is incomplete"))


def _profile_digests(state: Mapping[str, Any]) -> set[str]:
    """Every artifact digest this run has recorded: the baseline and its loops."""

    digests: set[str] = set()
    baseline = (state.get("measurements") or {}).get("baseline")
    if isinstance(baseline, Mapping):
        digest = baseline.get("artifact_sha256")
        if isinstance(digest, str):
            digests.add(digest)
    artifacts = (state.get("artifacts") or {}).get("loops") or {}
    for record in artifacts.values():
        if isinstance(record, Mapping):
            digest = record.get("artifact_sha256")
            if isinstance(digest, str):
                digests.add(digest)
    return digests


def _profile_check(
    state: Mapping[str, Any], policy: Mapping[str, Any], checks: list[dict[str, Any]]
) -> None:
    """The profile is what the plan was built on, so it must be real evidence.

    The record is written by ``_record_profile`` only from a succeeded job, but
    the gate re-checks the parts later edits could invalidate: the job receipt
    still stands, the table is large enough to be stable, profiling did not
    distort the workload, and the profiled artifact is one of this run's own.
    """

    record = state.get("profile")
    if not isinstance(record, Mapping):
        _check(
            checks,
            "profile",
            False,
            "no profile was recorded; `flagmega opt profile capture` must run in a job before planning",
        )
        return
    problems: list[str] = []
    job_id = record.get("job")
    job = (state.get("jobs") or {}).get(job_id) if isinstance(job_id, str) else None
    if not isinstance(job, Mapping):
        problems.append(f"it cites job {job_id!r}, which was never recorded")
    else:
        if job.get("status") != "succeeded" or job.get("exit_code") != 0:
            problems.append(
                f"job {job_id} ended as {job.get('status')!r} (exit {job.get('exit_code')!r})"
            )
        if not job.get("loop"):
            problems.append(f"job {job_id} was not dispatched inside a loop")
    raw_hotspots = record.get("hotspots")
    hotspots = [str(name) for name in raw_hotspots] if isinstance(raw_hotspots, list) else []
    if not hotspots:
        problems.append("it derived no hotspots")
    steps = record.get("steps")
    step_count = steps if type(steps) is int else 0
    if step_count < profile_mod.MIN_STEPS:
        problems.append(f"it used {steps!r} step(s); at least {profile_mod.MIN_STEPS} are required")
    overhead = record.get("overhead_pct")
    overhead_pct = float(overhead) if _finite(overhead) else 0.0
    if not _finite(overhead) or overhead_pct > profile_mod.MAX_OVERHEAD_PCT:
        problems.append(
            f"profiling overhead {overhead!r}% exceeds {profile_mod.MAX_OVERHEAD_PCT:.0f}%"
        )
    digest = record.get("artifact_sha256")
    if not isinstance(digest, str) or digest not in _profile_digests(state):
        problems.append("the profiled artifact is not one this run recorded")
    if not hardware_ok({"hardware": record.get("device")}, policy):
        problems.append(f"it ran on {record.get('device')!r}, not the task device")

    if problems:
        _check(checks, "profile", False, "the recorded profile cannot be used: " + "; ".join(problems))
        return
    _check(
        checks,
        "profile",
        True,
        f"{len(hotspots)} hotspot(s) from {step_count} step(s) at {overhead_pct:.1f}% overhead "
        f"on {record.get('device')}: " + ", ".join(hotspots),
    )


def _s0_checks(state: Mapping[str, Any], policy: Mapping[str, Any], checks: list[dict[str, Any]]) -> None:
    _baseline_checks(state, policy, checks)
    _hardware_checks(state, policy, checks)


def _s1_checks(state: Mapping[str, Any], policy: Mapping[str, Any], checks: list[dict[str, Any]]) -> None:
    measurements = state.get("measurements") or {}
    unit = policy["unit"]
    sota = measurements.get("sota_e2e")
    best = measurements.get("best")

    _profile_check(state, policy, checks)
    _check(
        checks,
        "sota_e2e",
        valid_reference(sota) and _metadata_ok(sota),
        _measurement_detail("SOTA e2e", sota, unit),
    )
    _check(checks, "best", promotable(best), _measurement_detail("best", best, unit))

    if valid_reference(sota) and promotable(best):
        mismatch = comparison_mismatch(
            {**best, "direction": policy["direction"]}, {**sota, "direction": policy["direction"]}
        )
        ratio = ratio_of(policy["direction"], best["value"], sota["value"])
        if mismatch is not None:
            _check(checks, "e2e_ratio", False, f"best and SOTA e2e are not comparable: {mismatch}")
        else:
            _check(
                checks,
                "e2e_ratio",
                ratio is not None and ratio >= policy["ratio"],
                f"{_fmt(best['value'], unit)} / {_fmt(sota['value'], unit)} = "
                f"{_pct(ratio)} (need {policy['ratio'] * 100:.1f}%)",
            )
    else:
        _check(checks, "e2e_ratio", False, "cannot compute a ratio without a verified best and SOTA e2e")

    ready, failures = kernels_ready(state, "s1")
    _check(
        checks,
        "kernels",
        ready,
        "every planned kernel is at or above the ratio, or has no SOTA implementation"
        if ready
        else "; ".join(failures),
    )
    _artifact_check(state, checks)
    _generalization_check(state, checks)
    _architecture_check(state, checks)

    plan = state.get("plan") or {}
    kernels = state.get("kernels") or {}
    _check(
        checks,
        "plan",
        bool(plan.get("document")) and bool(kernels),
        f"{len(kernels)} kernel(s) registered in the plan" if kernels else "no plan with kernels was recorded",
    )
    exempt = sorted(kernel_id for kernel_id, record in kernels.items() if (record or {}).get("no_sota"))
    if exempt:
        _check(
            checks,
            "no_sota",
            True,
            "excluded from the per-operator gate: " + ", ".join(exempt),
            informational=True,
        )
    _hardware_checks(state, policy, checks)


def _s2_checks(
    state: Mapping[str, Any],
    policy: Mapping[str, Any],
    checks: list[dict[str, Any]],
    at: str,
) -> None:
    measurements = state.get("measurements") or {}
    unit = policy["unit"]
    best = measurements.get("best")

    _profile_check(state, policy, checks)
    _check(checks, "best", promotable(best), _measurement_detail("best", best, unit))
    ready, failures = kernels_ready(state, "s2")
    _check(
        checks,
        "kernels",
        ready,
        "every planned kernel has a verified result or is exempt" if ready else "; ".join(failures),
    )
    _artifact_check(state, checks)
    _generalization_check(state, checks)
    _architecture_check(state, checks)
    _hardware_checks(state, policy, checks)

    target = policy.get("target")
    if _finite(target):
        target_ok = target_met(state)
        _check(
            checks,
            "target",
            target_ok,
            f"best {_fmt((best or {}).get('value'), unit)} vs target {_fmt(target, unit)}",
            informational=True,
        )
    else:
        target_ok = False
        _check(checks, "target", False, "no target was set; completion depends on the stop rule", informational=True)

    stop_ok, stop_detail = stop_rule_met(state, at)
    _check(checks, "stop_rule", stop_ok, stop_detail or "no stop condition fired", informational=True)
    _check(
        checks,
        "completion",
        target_ok or stop_ok,
        "target reached" if target_ok else (stop_detail or "target not reached and no stop condition fired"),
        informational=True,
    )


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _done_checks(state: Mapping[str, Any], checks: list[dict[str, Any]]) -> None:
    from flagmega.optimize import artifacts as artifacts_mod
    from flagmega.optimize import figures as figures_mod

    kind = state.get("stop_kind")
    recorded = (state.get("gates") or {}).get("s2")
    if kind == "manual":
        _check(
            checks,
            "s2_gate",
            True,
            f"stopped by the user ({state.get('stop_reason')}); no achievement is claimed",
        )
    elif isinstance(recorded, Mapping):
        _check(
            checks,
            "s2_gate",
            recorded.get("pass") is True,
            str(recorded.get("summary") or "recorded s2 gate"),
        )
    else:
        _check(checks, "s2_gate", False, "the run did not record a final s2 gate")

    best = (state.get("measurements") or {}).get("best")
    best_digest = best.get("artifact_sha256") if isinstance(best, Mapping) and promotable(best) else None
    profile = state.get("profile")
    if kind != "manual" and isinstance(best_digest, str) and best_digest and isinstance(profile, Mapping):
        prof_digest = str(profile.get("artifact_sha256") or "")
        _check(
            checks,
            "final_profile",
            prof_digest == best_digest,
            (
                f"final profile pins best artifact {best_digest[:12]}"
                if prof_digest == best_digest
                else f"recorded profile pins {prof_digest[:12] or 'none'}, not final best artifact {best_digest[:12]}; "
                "run `flagmega opt profile capture` on the final best artifact and record it with `flagmega opt "
                "profile`"
            ),
        )

    report = state.get("report")
    if not isinstance(report, Mapping) or not report.get("path"):
        _check(checks, "report", False, "no report recorded")
        return

    report_path_text = str(report.get("path") or "")
    recorded_sha = str(report.get("sha256") or "")
    if not recorded_sha:
        _check(checks, "report", True, f"report {report_path_text}")
        return

    report_path = Path(report_path_text)
    if not report_path.is_file():
        _check(checks, "report", False, f"report {report_path} is missing on disk")
        return
    actual_sha = _file_sha256(report_path)
    if actual_sha != recorded_sha:
        _check(
            checks,
            "report",
            False,
            f"report {report_path} changed since `flagmega opt report` "
            f"(recorded {recorded_sha[:12]}, on disk {actual_sha[:12]}); re-run `flagmega opt report --file "
            f"{report_path}`",
        )
        return

    figure_problems = figures_mod.verify_report_figures(report_path)
    _check(
        checks,
        "report",
        not figure_problems,
        f"report {report_path}" if not figure_problems else "; ".join(figure_problems),
    )

    if kind != "manual" and isinstance(best_digest, str) and best_digest:
        artifacts_dir = report_path.parent / "artifacts"
        has_published_state = bool((state.get("artifacts") or {}).get("published"))
        if artifacts_dir.is_dir() or has_published_state:
            artifact_problems = artifacts_mod.verify_published(
                artifacts_dir, expected_best_sha256=best_digest, allow_superseded=True
            )
            _check(
                checks,
                "published_artifacts",
                not artifact_problems,
                (
                    f"published artifacts under {artifacts_dir} pin best {best_digest[:12]}"
                    if not artifact_problems
                    else "; ".join(artifact_problems)
                ),
            )


def _apply_waiver(state: Mapping[str, Any], stage: str, checks: list[dict[str, Any]]) -> bool:
    applied = False
    for entry in checks:
        if entry["ok"] or entry.get("informational") or entry["id"] in UNWAIVABLE_CHECKS:
            continue
        grant = waiver_for(state, stage, entry["id"])
        if grant is None:
            continue
        if entry["id"] == "kernels" and not kernels_waived(state, stage):
            covered = ", ".join(grant.get("kernels") or []) or "none"
            entry["detail"] += f" (the waiver from {grant.get('question', '?')} covers only: {covered})"
            continue
        entry["ok"] = True
        entry["waived"] = True
        entry["detail"] = (
            f"waived by the user's answer to {grant.get('question', '?')} "
            f"({grant.get('reason', '')}): {entry['detail']}"
        )
        applied = True
    return applied


def verdict(state: Mapping[str, Any]) -> str | None:
    """What a finished run may claim: ``target_met``, ``no_gain``, ``budget``, or ``stopped``."""

    if state.get("phase") != "DONE":
        return None
    return "stopped" if state.get("stop_kind") == "manual" else state.get("stop_kind")


def evaluate(state: Mapping[str, Any], stage: str, now: str | None = None) -> dict[str, Any]:
    """Evaluate one gate against the recorded state, without mutating it."""

    stage = str(stage).lower()
    if stage not in GATE_STAGES:
        raise StateError(f"unknown gate stage {stage!r}; expected one of {', '.join(GATE_STAGES)}")
    at = now or clock.utcnow()
    policy = policy_of(state)
    checks: list[dict[str, Any]] = []

    if stage == "s0":
        _s0_checks(state, policy, checks)
    elif stage == "s1":
        _s1_checks(state, policy, checks)
    elif stage == "s2":
        _s2_checks(state, policy, checks, at)
    else:
        _done_checks(state, checks)

    waived = _apply_waiver(state, stage, checks) if stage in WAIVABLE_GATES else False
    if stage == "s2":
        completion = next(entry for entry in checks if entry["id"] == "completion")
        completion["informational"] = False
    passed = all(entry["ok"] for entry in checks if not entry.get("informational"))
    failing = [entry for entry in checks if not entry["ok"] and not entry.get("informational")]
    if passed and waived:
        summary = f"{stage} pass (waived)"
    elif passed:
        summary = f"{stage} pass"
    else:
        summary = f"{stage} fail: " + "; ".join(f"{entry['id']}: {entry['detail']}" for entry in failing)

    return {
        "schema": GATE_SCHEMA,
        "stage": stage,
        "at": at,
        "revision": state.get("revision"),
        "pass": passed,
        "waived": waived,
        "checks": checks,
        "summary": summary,
    }


def failing_checks(state: Mapping[str, Any], stage: str, now: str | None = None) -> list[str]:
    """Ids of the non-informational checks that fail before any waiver applies.

    The list includes :data:`UNWAIVABLE_CHECKS`; the state machine refuses to
    waive those by name.
    """

    unwaived = dict(state)
    unwaived["waivers"] = {}
    gate = evaluate(unwaived, stage, now)
    return [entry["id"] for entry in gate["checks"] if not entry["ok"] and not entry.get("informational")]


# ---------------------------------------------------------------------------
# loop decision

def _counters(state: Mapping[str, Any], now: str) -> dict[str, Any]:
    budget = state.get("budget") or {}
    return {
        "stage1_hours": round(active_hours(state, now, "S1"), 3),
        "stage2_hours": round(active_hours(state, now, "S2"), 3),
        "total_hours": round(active_hours(state, now), 3),
        "paused_hours": round(paused_hours(state, now), 3),
        "big_loops": int(budget.get("big_loops", 0) or 0),
        "s1_loops": int(budget.get("s1_loops", 0) or 0),
        "s2_loops": int(budget.get("s2_loops", 0) or 0),
        "no_gain_rounds": int(budget.get("no_gain_rounds", 0) or 0),
    }


def decide(state: Mapping[str, Any], now: str | None = None) -> dict[str, Any]:
    """Return the only legal outcome for a loop that reached ``DECIDE``."""

    at = now or clock.utcnow()
    phase = state.get("phase")
    if phase not in ("S1", "S2"):
        raise StateError(f"decide needs an active S1 or S2 phase, state is {phase!r}")
    if state.get("stage") != "DECIDE":
        raise StateError("decide requires the loop to reach the DECIDE stage")

    policy = policy_of(state)
    measurements = state.get("measurements") or {}
    best = measurements.get("best")
    unit = policy["unit"]

    counters = _counters(state, at)
    pending = pending_gain(state)
    if pending is not None:
        counters["no_gain_rounds"] = pending[0]
        counters["gained"] = pending[1]

    if phase == "S1":
        gate = evaluate(state, "s1", at)
        outcome = "s1_pass" if gate["pass"] else "s1_blocked"
        rationale = gate["summary"] if gate["pass"] else (
            "S1 gate failed; ask the user before continuing: " + gate["summary"]
        )
        return {
            "schema": DECISION_SCHEMA,
            "phase": phase,
            "at": at,
            "outcome": outcome,
            "rationale": rationale,
            "gate": gate,
            "counters": counters,
        }

    gate = evaluate(state, "s2", at)
    target_ok = target_met(state)
    integrity = [
        entry for entry in gate["checks"] if entry["id"] in INTEGRITY_CHECKS and not entry["ok"]
    ]
    no_gain = int(counters["no_gain_rounds"])
    stalled = no_gain >= policy["no_gain_rounds"]
    reasons = budget_reasons(state, at)
    incomplete = "; ".join(f"{entry['id']}: {entry['detail']}" for entry in integrity)

    if target_ok and not integrity:
        outcome = "s2_done"
        rationale = (
            f"target reached: best {_fmt((best or {}).get('value'), unit)} vs "
            f"target {_fmt(policy.get('target'), unit)}"
        )
    elif target_ok and not (stalled or reasons):
        outcome = "continue"
        rationale = "target reached but verification is incomplete: " + incomplete
    elif stalled:
        outcome = "s2_stalled"
        rationale = (
            f"{no_gain} consecutive loop(s) without a gain above "
            f"{policy['noise_pct']:.1f}%; best {_fmt((best or {}).get('value'), unit)}"
        )
        if integrity:
            rationale += "; verification incomplete: " + incomplete
    elif reasons:
        outcome = "s2_budget"
        rationale = "stop condition reached: " + "; ".join(reasons)
        if integrity:
            rationale += "; verification incomplete: " + incomplete
    else:
        outcome = "continue"
        rationale = "S2 gate not met and no stop condition fired: " + gate["summary"]

    return {
        "schema": DECISION_SCHEMA,
        "phase": phase,
        "at": at,
        "outcome": outcome,
        "rationale": rationale,
        "gate": gate,
        "counters": counters,
    }
