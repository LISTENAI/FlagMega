# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Portable elementwise implementations and preferences."""

from __future__ import annotations

from flagmega.codegen.triton.implementation import TritonImplementation


def portable_router_elementwise_implementations() -> tuple[TritonImplementation, ...]:
    """Owner-local division/sigmoid, including typed-vector sigmoid schedules."""
    return tuple(
        TritonImplementation(
            f"tir.elementwise.{variant}.{kind}",
            "elementwise",
            variant,
            {"elements_per_program": 128} if kind == "scalar" else {"vector_groups": 32},
            {"semantic_op": f"math.{variant}", "vectorization_kind": kind},
            facts={"portable_triton": True},
        )
        for variant, kind in (
            ("div", "scalar"),
            ("exp", "scalar"),
            ("exp", "axes"),
            ("sigmoid", "scalar"),
            ("sigmoid", "axes"),
            ("signed_root_sigmoid", "scalar"),
            ("scale", "scalar"),
        )
    )


def portable_ple_gate_arm_implementations() -> tuple[TritonImplementation, ...]:
    """ARM PLE elementwise gate; the typed lane is derived in core."""
    return (
        TritonImplementation(
            "tir.elementwise.ple_gate_arm.scalar", "elementwise", "ple_gate_arm",
            {"elements_per_program": 256},
            {"semantic_op": "nn.ple_gate_arm", "vectorization_kind": "scalar"},
            facts={"portable_triton": True},
        ),
    )
