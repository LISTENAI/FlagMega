# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Errors raised by the optimization workflow.

Exit codes follow the repository contract: 10 for an invalid task contract,
30 when the workflow needs a human decision, 50 when an artifact fails
verification, 60 for job/runtime failures, and 1 for anything else (including
an action the current state forbids).
"""

from __future__ import annotations

from flagmega.errors import FlagMegaError


class OptimizeError(FlagMegaError):
    code = "optimize_error"
    exit_code = 1


class TaskError(OptimizeError):
    """The task contract is missing, invalid, or still asks a question."""

    code = "optimize_task_error"
    exit_code = 10


class StateError(OptimizeError):
    """The requested event is illegal for the recorded phase and stage."""

    code = "optimize_state_error"
    exit_code = 1


class EvidenceMissing(StateError):
    """A workflow boundary needs evidence the run has not recorded yet.

    The requirements are carried in :attr:`requirements` (the missing ones
    only) so ``--json`` callers get the whole list with the command that
    satisfies each item, instead of discovering them one failed attempt at a
    time.
    """

    code = "optimize_evidence_missing"

    def __init__(self, boundary: str, requirements) -> None:
        self.boundary = boundary
        self.requirements = tuple(requirements)
        parts = []
        for item in self.requirements:
            text = f"{item.subject}: {item.detail}"
            gap = getattr(item, "gap", "")
            if gap:
                text += f" ({gap})"
            text += f"; remedy: {item.remedy}"
            parts.append(text)
        super().__init__(
            f"{boundary} needs evidence the run has not recorded: " + "; ".join(parts)
        )

    def to_data(self) -> dict[str, object]:
        data = super().to_data()
        data["boundary"] = self.boundary
        data["requirements"] = [item.to_data() for item in self.requirements]
        return data


class DecisionRequired(OptimizeError):
    """The workflow cannot continue without an answer from the user."""

    code = "optimize_decision_required"
    exit_code = 30


class JobError(OptimizeError):
    code = "optimize_job_error"
    exit_code = 60


class ResourceError(OptimizeError):
    code = "optimize_resource_error"
    exit_code = 60


class ArtifactCheckError(OptimizeError):
    """`flagmega artifact verify` did not pass for the artifact being recorded."""

    code = "optimize_artifact_error"
    exit_code = 50


class FigureError(OptimizeError):
    code = "optimize_figure_error"
    exit_code = 40


def exit_code(error: BaseException) -> int:
    if isinstance(error, OptimizeError):
        return error.exit_code
    return 1
