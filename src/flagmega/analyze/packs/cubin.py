# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Static instruction and resource checks for NVIDIA Triton programs."""

from __future__ import annotations

from collections.abc import Callable

from flagmega.analyze.cubin import CubinFacts, CubinProgramFacts
from flagmega.analyze.engine import Rule, RulePack
from flagmega.analyze.model import Finding


def _rule(
    slug: str, severity: str, description: str, remedy: str, fields: tuple[str, ...],
    predicate: Callable[[CubinProgramFacts], bool],
) -> Rule:
    name = f"cubin/{slug}"

    def check(facts: CubinFacts, program: CubinProgramFacts) -> tuple[Finding, ...]:
        if not predicate(program):
            return ()
        return (Finding(
            rule=name,
            severity=severity,
            location={"kind": "cubin", "entry_symbol": program.symbol, "target": program.target},
            evidence={field: getattr(program, field) for field in fields},
            remedy=remedy,
        ),)

    return Rule(name, severity, description, remedy, check)


_LOAD_FIELDS = ("ld_global_128", "ld_global_64", "ld_global_32_or_less", "tma_bulk_loads")

CUBIN_PACK = RulePack(
    name="triton-cubin-v1",
    version="1",
    subject="cubin",
    prefix="cubin",
    description="Static resource and instruction checks over Triton's NVIDIA cache.",
    rules=(
        _rule(
            "register-spill", "warning", "The program uses thread-local memory.",
            "Inspect live ranges and local allocations, then compare stack and local access counts.",
            ("registers", "stack_frame_bytes", "local_loads", "local_stores"),
            lambda p: bool(p.stack_frame_bytes or p.local_loads or p.local_stores),
        ),
        _rule(
            "low-occupancy", "info", "Register allocation limits the SM to one resident CTA.",
            "Compare register use and occupancy across tile shapes or warp counts.",
            ("registers", "num_warps", "theoretical_occupancy_waves", "occupancy_limiter"),
            lambda p: p.theoretical_occupancy_waves == 1 and p.occupancy_limiter == "registers"
            and (p.registers or 0) > 128,
        ),
        _rule(
            "narrow-global-loads", "info",
            "At least eight global loads use widths below 128 bits, with no 128-bit loads or TMA.",
            "Inspect alignment and contiguous access, then check the emitted load widths.",
            _LOAD_FIELDS,
            lambda p: p.ld_global_64 + p.ld_global_32_or_less >= 8 and not (p.ld_global_128 or p.tma_bulk_loads),
        ),
        _rule(
            "asymmetric-pdl", "info", "The program uses one side of programmatic dependent launch.",
            "Check the wait and launch-dependents placement against the launch graph.",
            ("pdl_wait_count", "pdl_launch_dependents_count", "pdl_release_position"),
            lambda p: bool(p.pdl_wait_count) != bool(p.pdl_launch_dependents_count),
        ),
    ),
)
