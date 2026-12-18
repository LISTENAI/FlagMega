# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""The short workflow brief.

Every agent turn starts with ``flagmega opt brief``.  It is deliberately tiny:
the current phase, the numbers the next decision needs, the jobs in flight, and
the single next action.  ``--hook`` prints nothing when no task is active, so
editor hooks can inject it without disturbing unrelated work.

The next action is derived from the recorded state only, and every command it
names is one the state machine accepts at that point, so an orchestrator that
follows the brief cannot drift from the workflow.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from flagmega.optimize import evidence, gates
from flagmega.optimize import state as state_mod
from flagmega.optimize import task as task_mod

BRIEF_SCHEMA = "flagmega.optimize.brief/v1"
MAX_LINES = 10


def _number(value: Any) -> float | None:
    if type(value) in (int, float) and math.isfinite(value):
        return float(value)
    return None


def _kernel_counts(state: Mapping[str, Any]) -> dict[str, int]:
    counts = {"total": 0, "qualified": 0, "measured": 0, "open": 0, "no_sota": 0}
    for record in (state.get("kernels") or {}).values():
        counts["total"] += 1
        status = str(record.get("status") or "open")
        counts[status if status in counts else "open"] += 1
    return counts


def _running_jobs(state: Mapping[str, Any]) -> list[dict[str, Any]]:
    jobs = []
    for job in (state.get("jobs") or {}).values():
        if job.get("status") == "running":
            jobs.append({"id": job.get("id"), "label": job.get("label") or job.get("action")})
    return sorted(jobs, key=lambda item: str(item["id"]))


def _question(state: Mapping[str, Any]) -> dict[str, Any] | None:
    for item in state.get("questions") or []:
        if isinstance(item, Mapping) and "answer" not in item:
            return {
                "id": item.get("id"),
                "text": item.get("text"),
                "options": list(item.get("options") or []),
            }
    return None


def _kernel_action(state: Mapping[str, Any]) -> str:
    loop = state.get("loop") or {}
    policy = gates.policy_of(state)
    limit = int(policy["max_attempts_per_kernel"])
    failing = gates.failing_kernel_ids(state)
    if not failing or gates.kernels_waived(state, str(state.get("phase")).lower()):
        traces = gates.missing_kernel_traces(state)
        if traces and not gates.traces_waived(state, traces):
            kernel = next(iter(traces))
            return (
                f"pin the swimlane for {', '.join(traces)}: inside a dispatched job run "
                f"`flagmega opt kernel trace --kernel {kernel} --artifact <artifact> "
                "--input <input.pt>`, then record it once the job succeeded: "
                "`flagmega opt kernel record --file <trace file> --job <job id>`"
            )
        return _advance_action(state, "INTEGRATE")
    kernels = state.get("kernels") or {}
    exhausted = [
        kernel_id
        for kernel_id in failing
        if (kernels.get(kernel_id) or {}).get("attempts_loop") == loop.get("id")
        and int((kernels.get(kernel_id) or {}).get("attempts", 0)) >= limit
    ]
    fresh = [kernel_id for kernel_id in failing if kernel_id not in exhausted]
    if fresh:
        kernel = fresh[0]
        parallel = min(len(fresh), int(policy["max_parallel_jobs"]) - len(_running_jobs(state)))
        dispatch = (
            f"dispatch up to {parallel} independent kernel jobs with --worktree"
            if parallel >= 2 else "dispatch the kernel job"
        )
        return (
            f"small loop for {', '.join(fresh)}: `flagmega opt loop attempt --kernel {kernel}`, "
            f"{dispatch}, `flagmega opt wait --any`, then "
            f"`flagmega opt measure --kind kernel_result --kernel {kernel} --job <job id>`"
        )
    return (
        f"{', '.join(exhausted)} used all {limit} attempts: replan with "
        "`flagmega opt loop replan --reason ...` or ask the user with `flagmega opt block`"
    )


def _advance_action(state: Mapping[str, Any], target: str) -> str:
    """Name the advance, or the requirement that would refuse it.

    The brief promises only commands the state machine accepts right now, so a
    stage transition is offered only when its evidence is complete; otherwise
    the brief names the missing evidence and the command that supplies it.
    """

    lacking = evidence.missing(evidence.for_advance(state, target))
    if not lacking:
        return f"advance the loop: `flagmega opt loop advance --to {target}`"
    first = lacking[0]
    gap = f" ({first.gap})" if first.gap else ""
    return f"{first.detail}{gap}; {first.remedy}"


def _done_action(state: Mapping[str, Any], work_dir: Path | None = None) -> str:
    from flagmega.optimize import artifacts as artifacts_mod
    from flagmega.optimize import figures as figures_mod

    running = _running_jobs(state)
    if running:
        return "wait for the running job to end: `flagmega opt wait --any`"

    kind = state.get("stop_kind")
    best = (state.get("measurements") or {}).get("best")
    best_digest = best.get("artifact_sha256") if isinstance(best, Mapping) and gates.promotable(best) else None
    profile = state.get("profile")
    if (
        (kind != 'manual' and isinstance(best_digest, str) and best_digest and isinstance(profile, Mapping))
        and (str(profile.get('artifact_sha256') or '') != best_digest)
    ):
        return (
            "profile the final best artifact before reporting: "
            "`flagmega opt profile capture --artifact <best artifact> --input <input.pt>`, then "
            "`flagmega opt profile --file <profile.json> --job <job>`"
        )

    if kind != "manual" and isinstance(best_digest, str) and best_digest:
        root = work_dir
        report_rec = state.get("report")
        if root is None and isinstance(report_rec, Mapping) and report_rec.get("sha256") and report_rec.get("path"):
            root = Path(str(report_rec["path"])).parent
        if (
            root is not None
            and ((root / "artifacts").is_dir() or (state.get("artifacts") or {}).get("published"))
            and artifacts_mod.verify_published(
                root / "artifacts", expected_best_sha256=best_digest, allow_superseded=True,
            )
        ):
            return "publish lightweight reviewable artifacts for the best build: `flagmega opt artifact publish`"

    report = state.get("report")
    if not isinstance(report, Mapping) or not report.get("path"):
        return "write the report, then: `flagmega opt report --file report.md`"
    recorded_sha = str(report.get("sha256") or "")
    if recorded_sha:
        report_path = Path(str(report["path"]))
        if not report_path.is_file() or gates._file_sha256(report_path) != recorded_sha:
            return f"report changed on disk; re-record it: `flagmega opt report --file {report_path}`"
        if figures_mod.verify_report_figures(report_path):
            return f"refresh published figures and report pins: `flagmega opt report --file {report_path}`"
    return "done; no further action"


def next_action(state: Mapping[str, Any], work_dir: Path | None = None) -> str:
    """The one command the orchestrator should run next."""

    phase = str(state.get("phase") or "")
    if phase == "BLOCKED_USER":
        question = _question(state)
        text = question["text"] if question else "the open question"
        return f"ask the user: {text} — then `flagmega opt unblock --answer \"...\"`"
    if phase == "DONE":
        return _done_action(state, work_dir=work_dir)

    running = _running_jobs(state)
    if running and len(running) >= int(gates.policy_of(state)["max_parallel_jobs"]):
        return "every job slot is busy; block until one ends: `flagmega opt wait --any`"

    measurements = state.get("measurements") or {}
    stage = state.get("stage")
    if phase == "BASELINE":
        if not gates.valid_reference(measurements.get("baseline")):
            return (
                "record the baseline: `flagmega opt measure --kind baseline --run <v> --run <v> "
                "--artifact-sha256 <sha256 of artifact.json> --job <job id>`"
            )
        return "pass the baseline gate and enter stage 1: `flagmega opt start`"

    if stage is None:
        if phase == "S1" and not gates.valid_reference(measurements.get("sota_e2e")):
            return (
                "measure the SOTA end-to-end reference: "
                "`flagmega opt measure --kind sota_e2e --run <v> --run <v> --software <stack@rev> --job <job id>`"
            )
        return "start a big loop: `flagmega opt loop start`"
    if stage == "PROFILE":
        if isinstance(state.get("profile"), Mapping):
            return _advance_action(state, "GRAPH_PLAN")
        return (
            "dispatch a profiling job: `flagmega opt profile capture --artifact <artifact> "
            "--input <input.pt>`; record its file: `flagmega opt profile --file <profile.json> --job <job>`"
        )
    if stage == "GRAPH_PLAN":
        return _next_graph_plan_action(state)
    if stage == "KERNEL_LOOPS":
        return _kernel_action(state)
    if stage == "INTEGRATE":
        artifact = gates.artifact_latest(state)
        if gates.artifact_verified(artifact):
            return _advance_action(state, "VERIFY_MEASURE")
        return (
            "build the artifact (`flagmega compile ... --emit-executable`), then verify and record it: "
            "`flagmega opt loop artifact --path <dir>`"
        )
    if stage == "VERIFY_MEASURE":
        loop_id = (state.get("loop") or {}).get("id")
        measured = any(
            item.get("loop") == loop_id and item.get("status") == "verified"
            for item in measurements.get("candidates") or []
        )
        if measured:
            return _advance_action(state, "DECIDE")
        return (
            "measure this loop's artifact end to end: "
            "`flagmega opt measure --kind candidate --run <v> --run <v> --numerics pass|fail --job <job id>`"
        )
    if stage == "DECIDE":
        lacking = evidence.missing(evidence.for_decide(state))
        if lacking:
            first = lacking[0]
            gap = f" ({first.gap})" if first.gap else ""
            return f"{first.detail}{gap}; {first.remedy}"
        return "run the decision, then close with its outcome: `flagmega opt decide`"
    return f"unknown stage {stage!r}; inspect `flagmega opt status`"


def _next_graph_plan_action(state):
    if isinstance(state.get("plan"), Mapping):
        return _advance_action(state, "KERNEL_LOOPS")
    current, missing = state_mod.analysis_current(state)
    if not current:
        return (
            "analyze the profiled artifact: `flagmega opt analyze`"
            + (f" — {'; '.join(missing)}" if missing else "")
        )
    ready, problems = state_mod.analysis_ready(state)
    if not ready:
        return (
            "record the plan, dispositioning every open finding as fix or accept: "
            "`flagmega opt plan --file plan.json` — " + "; ".join(problems)
        )
    return "record the graph expert's plan: `flagmega opt plan --file plan.json`"


def _inactive(draft: bool, next_step: str) -> dict[str, Any]:
    return {
        "schema": BRIEF_SCHEMA,
        "active": False,
        "draft": draft,
        "task": None,
        "phase": None,
        "stage": None,
        "next": next_step,
    }


def build(work_dir: str | Path, now: str | None = None) -> dict[str, Any]:
    """Collect the brief for ``work_dir`` without mutating any state."""

    root = Path(work_dir)
    state = state_mod.load_state(root)
    if state is None:
        if task_mod.frozen_path(root).is_file():
            state = state_mod.new_state(task_mod.load_frozen(root), now)
        else:
            draft = task_mod.task_path(root)
            if draft.is_file():
                report = _inactive(True, "answer the ASK values with the user, then: `flagmega opt init --apply`")
                return {**report, "draft_path": str(draft.relative_to(root))}
            return _inactive(False, "write the task contract: `flagmega opt init`")

    policy = gates.policy_of(state)
    measurements = state.get("measurements") or {}
    best = measurements.get("best")
    best = best if gates.promotable(best) else None
    sota = measurements.get("sota_e2e")
    sota = sota if gates.valid_reference(sota) else None
    ratio = None
    if best is not None and sota is not None:
        ratio = gates.ratio_of(policy["direction"], best["value"], sota["value"])
    target = _number(policy.get("target"))
    best_value = _number(best.get("value")) if best is not None else None
    target_met = None
    if target is not None and best_value is not None:
        target_met = best_value >= target if policy["direction"] == "higher" else best_value <= target

    loop = state.get("loop")
    return {
        "schema": BRIEF_SCHEMA,
        "active": True,
        "draft": False,
        "task": state.get("task"),
        "phase": state.get("phase"),
        "stage": state.get("stage"),
        "loop": loop.get("id") if isinstance(loop, Mapping) else None,
        "unit": policy["unit"],
        "target": target,
        "target_met": target_met,
        "best": best_value,
        "sota_e2e": _number(sota.get("value")) if sota is not None else None,
        "ratio": ratio,
        "kernels": _kernel_counts(state),
        "jobs": _running_jobs(state),
        "question": _question(state),
        "stop_reason": state.get("stop_reason"),
        "verdict": gates.verdict(state),
        "next": next_action(state, work_dir=root),
    }


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4g}"


def render(report: Mapping[str, Any]) -> str:
    """Render the brief as at most ten short lines."""

    if not report.get("active"):
        lines = ["[flagmega opt] no active optimization task"]
        if report.get("draft"):
            lines = [f"[flagmega opt] task draft at {report['draft_path']}"]
        lines.append(f"next: {report.get('next')}")
        return "\n".join(lines)

    lines = []
    where = str(report.get("phase") or "?")
    if report.get("stage"):
        where += f" / {report['stage']}"
    if report.get("loop"):
        where += f" (loop {report['loop']})"
    lines.append(f"[flagmega opt] {report.get('task')} — {where}")

    unit = str(report.get("unit") or "")
    best = report.get("best")
    if best is not None:
        parts = [f"best {_fmt(best)} {unit}".strip()]
        if report.get("ratio") is not None:
            parts.append(f"{report['ratio'] * 100:.1f}% of SOTA {_fmt(report.get('sota_e2e'))} {unit}".strip())
        if report.get("target_met") is not None:
            state = "reached" if report["target_met"] else "not reached"
            parts.append(f"target {_fmt(report.get('target'))} {unit}: {state}".strip())
        lines.append("; ".join(parts))
    elif report.get("target") is not None:
        lines.append(f"no verified best yet; target {_fmt(report.get('target'))} {unit}".strip())

    counts = report.get("kernels") or {}
    if counts.get("total"):
        line = (
            f"kernels {counts.get('qualified', 0)}/{counts.get('total', 0)} qualified, "
            f"{counts.get('open', 0)} open, {counts.get('no_sota', 0)} no-SOTA"
        )
        if counts.get("measured"):
            line += f", {counts['measured']} measured"
        lines.append(line)

    jobs = report.get("jobs") or []
    if jobs:
        lines.append("jobs: " + ", ".join(f"{job['id']} ({job['label']})" for job in jobs))
    if report.get("question"):
        lines.append(f"question {report['question']['id']}: {report['question']['text']}")
    if report.get("stop_reason"):
        lines.append(f"stopped: {report['stop_reason']} (verdict {report.get('verdict')})")
    tail = [f"next: {report.get('next')}"]
    leader = report.get("leader") or {}
    if leader.get("live") and not leader.get("self"):
        tail.insert(0, (
            f"leader: session pid {leader['pid']} holds the orchestrator lease "
            "(`--takeover` to claim, or `flagmega opt wait --any --follow-state` to observe)"
        ))
    return "\n".join(lines[: MAX_LINES - len(tail)] + tail)
