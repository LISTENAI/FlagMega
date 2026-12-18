# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Evidence requirements: what each workflow boundary needs before it may pass.

A requirement is one named, checkable fact about the run's recorded evidence.
A boundary evaluates every requirement it owns and refuses with the complete
list of what is missing, each with the command that satisfies it, so an
orchestrator learns the whole remaining list in one answer instead of one
failed attempt at a time.  Figure and analysis evidence becomes a hard part of
the workflow here rather than a soft instruction to remember.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from flagmega.optimize.errors import EvidenceMissing

REQUIREMENT_SCHEMA = "flagmega.optimize-requirement/v1"


@dataclass(frozen=True)
class Requirement:
    """One kind of evidence a boundary needs, and whether the run holds it."""

    subject: str
    detail: str
    remedy: str
    satisfied: bool
    gap: str = ""

    def to_data(self) -> dict[str, Any]:
        data = {
            "schema": REQUIREMENT_SCHEMA,
            "subject": self.subject,
            "detail": self.detail,
            "remedy": self.remedy,
            "satisfied": self.satisfied,
        }
        if self.gap:
            data["gap"] = self.gap
        return data


def missing(requirements: Sequence[Requirement]) -> list[Requirement]:
    """The requirements that are still unsatisfied, in evaluation order."""

    return [item for item in requirements if not item.satisfied]


def describe(requirements: Sequence[Requirement]) -> str:
    """One line naming each requirement, its concrete gap and its remedy."""

    parts = []
    for item in requirements:
        text = f"{item.subject}: {item.detail}"
        if item.gap:
            text += f" ({item.gap})"
        parts.append(text + f"; remedy: {item.remedy}")
    return "; ".join(parts)


def require(boundary: str, requirements: Sequence[Requirement]) -> None:
    """Refuse at ``boundary`` unless every requirement is satisfied."""

    lacking = missing(requirements)
    if lacking:
        raise EvidenceMissing(boundary, lacking)


# ---------------------------------------------------------------------------
# boundaries

def for_advance(state: Mapping[str, Any], target: str) -> list[Requirement]:
    """What a stage transition to ``target`` needs on top of being legal."""

    from flagmega.optimize import gates
    from flagmega.optimize import state as state_mod

    if target == "GRAPH_PLAN":
        profile = state.get("profile")
        recorded = isinstance(profile, Mapping)
        trace_path = str(profile.get("graph_evidence") or "") if recorded else ""
        if not trace_path:
            graph_gap = "no pinned graph trace is recorded with this loop's profile"
            graph_ready = False
        else:
            graph_ready = Path(trace_path).is_file()
            graph_gap = "" if graph_ready else f"the pinned graph trace {trace_path} is missing"
        return [
            Requirement(
                subject="profile",
                detail="record profile results before leaving PROFILE",
                remedy="run `flagmega opt profile` (or `opt profile capture`) and record its file",
                satisfied=recorded,
            ),
            Requirement(
                subject="graph",
                detail="the profile pins a device timeline of every program one step launched",
                remedy="run `flagmega opt profile capture`, which records the graph trace by default",
                satisfied=graph_ready,
                gap=graph_gap,
            ),
        ]

    if target == "KERNEL_LOOPS":
        return [
            Requirement(
                subject="plan",
                detail="record a plan before leaving GRAPH_PLAN",
                remedy="record one with `flagmega opt plan --file PLAN.json`",
                satisfied=isinstance(state.get("plan"), Mapping),
            )
        ]

    if target == "INTEGRATE":
        ready, failures = gates.kernels_ready(state)
        waived = gates.kernels_waived(state, str(state.get("phase") or "").lower())
        missing_traces = gates.missing_kernel_traces(state)
        return [
            Requirement(
                subject="kernels",
                detail="kernels are not ready",
                remedy=(
                    "record each planned kernel's benchmark with `opt measure --kind kernel_result`, "
                    "or ask the user to waive the kernel gate"
                ),
                satisfied=ready or waived,
                gap="; ".join(failures),
            ),
            Requirement(
                subject="traces",
                detail="every accepted kernel pins a swimlane of its programs",
                remedy=(
                    "run `flagmega opt kernel trace --kernel K` inside a dispatched job, "
                    "or ask the user to waive the trace"
                ),
                satisfied=not missing_traces or gates.traces_waived(state, missing_traces),
                gap="; ".join(
                    f"{kernel_id}: {gap}" for kernel_id, gap in missing_traces.items()
                ),
            ),
        ]

    if target == "VERIFY_MEASURE":
        loop = state.get("loop")
        loop_id = loop.get("id") if isinstance(loop, Mapping) else None
        record = gates.loop_artifact(state, loop_id)
        verified = gates.artifact_verified(record)
        digest = str((record or {}).get("artifact_sha256") or "")
        if digest:
            problems = state_mod.analysis_problems(state, digest)
        else:
            problems = ["record and verify this loop's artifact first"]
        open_items = state_mod.open_findings(state)
        return [
            Requirement(
                subject="artifact",
                detail="record a verified artifact for this loop before measuring it",
                remedy="run `flagmega opt loop artifact --path ARTIFACT`",
                satisfied=verified,
                gap="" if verified else "no verified artifact is recorded for this loop",
            ),
            Requirement(
                subject="analysis",
                detail="the loop needs a current analysis before measuring it",
                remedy="run `flagmega opt analyze`",
                satisfied=not problems,
                gap="; ".join(problems),
            ),
            Requirement(
                subject="findings",
                detail="the analysis must report no open finding",
                remedy=(
                    "fix them and re-analyze, accept each in a replan, "
                    "or ask the user to waive it"
                ),
                satisfied=not open_items,
                gap="open: " + ", ".join(
                    sorted(
                        f"{item.get('rule')} ({str(item.get('fingerprint'))[:12]})"
                        for item in open_items
                    )
                ),
            ),
        ]

    if target == "DECIDE":
        return for_decide(state)

    return []


def for_decide(state: Mapping[str, Any]) -> list[Requirement]:
    """What recording a loop's decision needs; empty without an active loop."""

    loop = state.get("loop")
    if not isinstance(loop, Mapping):
        return []
    loop_id = str(loop.get("id") or "")
    candidates = (state.get("measurements") or {}).get("candidates") or []
    verified = [
        item
        for item in candidates
        if item.get("loop") == loop_id and item.get("status") == "verified"
    ]
    return [
        Requirement(
            subject="measurement",
            detail="record at least one verified candidate measurement for this loop before deciding",
            remedy=(
                "measure it with `opt measure --kind candidate`, then fix a failed verification "
                "with `opt verify-measurement`"
            ),
            satisfied=bool(verified),
            gap="" if verified else f"no verified candidate measurement cites loop {loop_id}",
        ),
    ]


def for_close_loop(state: Mapping[str, Any]) -> list[Requirement]:
    """Recording the decision is the only way to close, so it needs the same evidence."""

    from flagmega.optimize import state as state_mod

    figures = state_mod.figures_problems(state)
    return [
        *for_decide(state),
        Requirement(
            subject="figures",
            detail="a loop closes with figures of the state it closes on",
            remedy=(
                "`flagmega opt decide` refreshes them; to retry by hand run "
                "`flagmega opt figures collect`"
            ),
            satisfied=not figures,
            gap="; ".join(figures),
        ),
    ]


def for_report(state: Mapping[str, Any]) -> list[Requirement]:
    """What the final report needs: no open finding may ship.

    ``opt report`` renders the figures itself right after recording, so they
    are refreshed rather than gated here: a report is the last step of a run.
    """

    from flagmega.optimize import state as state_mod

    open_items = state_mod.open_findings(state)
    return [
        Requirement(
            subject="findings",
            detail="the run must ship with no open analysis finding",
            remedy=(
                "fix them and re-analyze, accept each in a replan, "
                "or ask the user to waive it"
            ),
            satisfied=not open_items,
            gap="open: " + ", ".join(
                sorted(
                    f"{item.get('rule')} ({str(item.get('fingerprint'))[:12]})"
                    for item in open_items
                )
            ),
        )
    ]
