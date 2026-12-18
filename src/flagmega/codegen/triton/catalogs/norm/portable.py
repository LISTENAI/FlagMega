# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Portable norm implementations and preferences."""

from __future__ import annotations

from collections.abc import Mapping

from flagmega.codegen.triton.implementation import TritonImplementation


def portable_normalization_implementations() -> tuple[TritonImplementation, ...]:
    """Return cross-owner statistics consumers using ordinary Triton loads."""

    return (
        TritonImplementation(
            "tir.gather_reduce_add_norm_stats.local_shard_sum_rms",
            "gather_reduce_add_norm_stats",
            "sum_rms",
            {"tile": 64, "partial_reduction_width": 16},
            {
                "reduction": "sum",
                "axis_kind": "last",
                "use_mean": False,
                "output_layout": "distributed",
            },
            requires=("cooperative_grid", "grid_sync"),
            facts={
                "portable_triton": True,
                "cross_owner_read": True,
                "distributed_output": True,
                "internal_grid_barriers": 1,
            },
        ),
        TritonImplementation(
            "tir.gather_reduce_add_norm_apply.sum",
            "gather_reduce_add_norm_apply",
            "sum",
            {
                "tile": 16,
                "partial_reduction_width": 32,
                "reduction_width": 128,
            },
            {
                "reduction": "sum",
                "axis_kind": "suffix",
                "supports_mean": True,
                "outer_rows": "batched",
            },
            requires=("cooperative_grid",),
            facts={
                "portable_triton": True,
                "cross_owner_read": True,
                "internal_grid_barriers": 1,
            },
        ),
        TritonImplementation(
            "tir.gather_reduce_norm_apply.sum",
            "gather_reduce_norm_apply",
            "sum",
            {"block_size": 1024, "reduction_width": 32},
            {"supports_mean": True, "axis_kind": "suffix"},
            requires=("cooperative_grid",),
            facts={
                "portable_triton": True,
                "cross_owner_read": True,
                "internal_grid_barriers": 0,
            },
        ),
    )


def portable_normalization_preferences() -> Mapping[str, tuple[str, ...]]:
    return {
        "gather_reduce_add_norm_stats": (
            "tir.gather_reduce_add_norm_stats.local_shard_sum_rms",
        ),
        "gather_reduce_add_norm_apply": (
            "tir.gather_reduce_add_norm_apply.sum",
        ),
        "gather_reduce_norm_apply": (
            "tir.gather_reduce_norm_apply.sum",
        ),
    }
