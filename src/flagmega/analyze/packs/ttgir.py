# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""TTGIR rules: layout changes the compiler pays for inside one program.

``ttg.convert_layout`` is the compiler's own record that a producer and its
consumer disagree on layout, so data is shuffled between registers or through
shared memory before the next operation.  The rule reads only pinned TTGIR
evidence (``flagmega analyze ttgir`` / ``opt profile capture``); a dump pasted
into a prompt is never a subject.
"""

from __future__ import annotations

from collections.abc import Sequence

from flagmega.analyze.engine import Rule, RulePack
from flagmega.analyze.model import Finding
from flagmega.analyze.ttgir import TtgirFacts, TtgirProgramFacts

_CONVERT_LAYOUT_REMEDY = (
    "Make the producer and the consumer agree on one layout so the compiler does not "
    "shuffle data between operations: keep a matmul accumulator in its MMA layout through "
    "the epilogue (apply bias/activation before the final layout change), load the dot "
    "operand in the layout the dot consumes, avoid a trans/reshape/permute between the two "
    "kernels, or split the program so each side keeps a single layout. Re-capture TTGIR and "
    "confirm the conversion count dropped; the converted tensor's bytes are the evidence, "
    "not the source line."
)


def _convert_layout_findings(
    facts: TtgirFacts, program: TtgirProgramFacts
) -> Sequence[Finding]:
    if not program.convert_layouts:
        return ()
    return (
        Finding(
            rule="ttgir/convert-layout",
            severity="warning",
            location={"kind": "ttgir", "entry_symbol": program.symbol},
            evidence={
                "entry_symbol": program.symbol,
                "convert_layouts": program.convert_layout_count,
                "transitions": [dict(item) for item in program.transitions],
            },
            remedy=_CONVERT_LAYOUT_REMEDY,
        ),
    )


TTGIR_PACK = RulePack(
    name="triton-ttgir-v1",
    version="1",
    subject="ttgir",
    prefix="ttgir",
    description=(
        "Structural checks over the pinned TTGIR of every program an executable artifact "
        "launches: ttg.convert_layout operations, where the compiler pays to change data "
        "between two layouts."
    ),
    rules=(
        Rule(
            name="ttgir/convert-layout",
            severity="warning",
            description=(
                "A program's TTGIR contains ttg.convert_layout: the producer and the consumer "
                "disagree on layout, so the compiler shuffles data between registers or "
                "through shared memory."
            ),
            remedy=_CONVERT_LAYOUT_REMEDY,
            check=_convert_layout_findings,
        ),
    ),
)

__all__ = ["TTGIR_PACK"]
