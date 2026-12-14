# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Kernel-level rules: one artifact program is one operator.

The launch graph, not a high-level graph IR, is the subject.  A program that
contains several kernel calls is already a fused kernel and is left alone; a
program whose calls are all trivial pointwise work (or all reduction work)
ran as its own launch and is reported.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from flagmega.analyze.engine import Rule, RulePack
from flagmega.analyze.facts import ArtifactFacts, CallFact, KernelFact
from flagmega.analyze.model import Finding

_LOOP_REMEDY = (
    "Fuse this launch into a neighbouring kernel in the Python IR (an epilogue or prologue "
    "of the consumer/producer) and re-measure; the launch's own kernel work is cheaper than "
    "the extra global-memory round trip and launch it costs."
)

_POINTWISE_OPS = frozenset(
    {
        "math.vectorized_binary",
        "math.vectorized_unary",
        "math.vectorized_ternary",
        "math.vectorized_cast",
        "math.add",
        "math.mul",
        "math.silu",
    }
)

_REDUCE_OPS = frozenset({"nn.norm_stats"})


def _is_pointwise(call: CallFact) -> bool:
    op = call.semantic_op or ""
    candidate = call.semantic_candidate or ""
    return (
        op in _POINTWISE_OPS
        or op.startswith("math.vectorized_")
        or candidate.startswith("tir.elementwise.")
    )


def _is_reduce(call: CallFact) -> bool:
    op = call.semantic_op or ""
    candidate = call.semantic_candidate or ""
    return (
        op in _REDUCE_OPS
        or op.startswith("nn.norm_stats")
        or candidate.startswith("tir.norm_stats.")
    )


def _is_concat(call: CallFact) -> bool:
    op = call.semantic_op or ""
    candidate = call.semantic_candidate or ""
    return op == "tensors.concat" or op.endswith(".concat") or candidate.startswith("tir.concat.")


def _is_slice(call: CallFact) -> bool:
    op = call.semantic_op or ""
    candidate = call.semantic_candidate or ""
    return op == "tensors.slice" or op.endswith(".slice") or candidate.startswith("tir.slice.")


def _location(kernel: KernelFact) -> dict[str, Any]:
    return {"kind": "kernel", "entry_symbol": kernel.entry_symbol}


def _evidence(kernel: KernelFact, calls: Sequence[CallFact], **extra: Any) -> dict[str, Any]:
    evidence: dict[str, Any] = {
        "entry_symbol": kernel.entry_symbol,
        "program_kind": kernel.program_kind,
        "launches": kernel.launches,
        "calls": [call.to_data() for call in calls],
    }
    evidence.update(extra)
    return evidence


def _standalone(kernel: KernelFact, predicate) -> tuple[CallFact, ...] | None:
    """Return the kernel's calls when all of them satisfy ``predicate``."""

    if not kernel.calls or len(kernel.resolved_calls) != len(kernel.calls):
        return None
    if not all(predicate(call) for call in kernel.calls):
        return None
    return kernel.calls


def _concat_findings(facts: ArtifactFacts, kernel: KernelFact) -> Sequence[Finding]:
    calls = tuple(call for call in kernel.resolved_calls if _is_concat(call))
    if not calls:
        return ()
    return (
        Finding(
            rule="kernel/concat",
            severity="warning",
            location=_location(kernel),
            evidence=_evidence(kernel, calls),
            remedy=(
                "Avoid materializing the concatenated tensor: write each input directly into "
                "the consumer's buffer (or the packed weight layout) in the Python IR, or fuse "
                "the concat into the producer." + " " + _LOOP_REMEDY
            ),
        ),
    )


def _slice_findings(facts: ArtifactFacts, kernel: KernelFact) -> Sequence[Finding]:
    calls = tuple(call for call in kernel.resolved_calls if _is_slice(call))
    if not calls:
        return ()
    return (
        Finding(
            rule="kernel/slice",
            severity="warning",
            location=_location(kernel),
            evidence=_evidence(kernel, calls),
            remedy=(
                "Remove the standalone slice: index the source tensor directly in the consumer "
                "kernel, or fold the slice into the producer's output region." + " " + _LOOP_REMEDY
            ),
        ),
    )


def _standalone_elementwise_findings(facts: ArtifactFacts, kernel: KernelFact) -> Sequence[Finding]:
    calls = _standalone(kernel, _is_pointwise)
    if calls is None:
        return ()
    return (
        Finding(
            rule="kernel/standalone-elementwise",
            severity="warning",
            location=_location(kernel),
            evidence=_evidence(kernel, calls, standalone=True),
            remedy=(
                "This program launches a kernel whose entire work is pointwise arithmetic. "
                "Fuse it as an epilogue of the producing matmul/norm or a prologue of the "
                "consuming kernel so the tensor never round-trips through global memory. "
                + _LOOP_REMEDY
            ),
        ),
    )


def _standalone_reduce_findings(facts: ArtifactFacts, kernel: KernelFact) -> Sequence[Finding]:
    calls = _standalone(kernel, _is_reduce)
    if calls is None:
        return ()
    return (
        Finding(
            rule="kernel/standalone-reduce",
            severity="warning",
            location=_location(kernel),
            evidence=_evidence(kernel, calls, standalone=True),
            remedy=(
                "This program launches a kernel whose entire work is a reduction.  Fuse the "
                "reduction into the consumer (recompute the statistics there) or into the "
                "producer, and keep the reduced value on chip. " + _LOOP_REMEDY
            ),
        ),
    )


KERNEL_PACK = RulePack(
    name="kernel-v1",
    version="1",
    description=(
        "Structural checks over each generated program of an executable artifact: "
        "operator-level concat/slice materialization and unfused pointwise or reduction launches."
    ),
    rules=(
        Rule(
            name="kernel/concat",
            severity="warning",
            description="A program launches a kernel that concatenates tensors.",
            remedy="Write inputs directly into the consumer buffer or fuse the concat.",
            check=_concat_findings,
        ),
        Rule(
            name="kernel/slice",
            severity="warning",
            description="A program launches a kernel that slices a tensor.",
            remedy="Index the source directly in the consumer or fold the slice into the producer.",
            check=_slice_findings,
        ),
        Rule(
            name="kernel/standalone-elementwise",
            severity="warning",
            description=(
                "A program's only work is pointwise unary/binary arithmetic; it did not fuse "
                "into a neighbouring kernel."
            ),
            remedy="Fuse the pointwise work into the producer's epilogue or the consumer's prologue.",
            check=_standalone_elementwise_findings,
        ),
        Rule(
            name="kernel/standalone-reduce",
            severity="warning",
            description="A program's only work is a reduction that did not fuse into a neighbour.",
            remedy="Recompute the reduction in the consumer or fuse it into the producer.",
            check=_standalone_reduce_findings,
        ),
    ),
)

__all__ = ["KERNEL_PACK"]
