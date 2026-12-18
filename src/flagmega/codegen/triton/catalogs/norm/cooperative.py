# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Norm implementation descriptors for the portable catalog."""

from flagmega.codegen.triton.catalogs.specification import _implementation


def cooperative_implementations():
    return (
        _implementation(
            "tir.gather_reduce_add_norm_stats.sum_rms",
            "gather_reduce_add_norm_stats",
            "sum_rms",
            {"tile": 64, "partial_reduction_width": 16},
            contract={
                "reduction": "sum",
                "axis_kind": "last",
                "use_mean": False,
                "output_layout": "broadcast",
            },
            requires=("cooperative_grid", "grid_sync"),
            facts={"internal_grid_barriers": 1},
        ),
        _implementation(
            "tir.add_norm_stats.rms",
            "add_norm_stats",
            "rms",
            {"tile": 16},
            contract={
                "input_kind": "materialized",
                "axis_kind": "last",
                "use_mean": False,
                "output_layout": "broadcast",
            },
            requires=("cooperative_grid", "grid_sync"),
            facts={"internal_grid_barriers": 1, "result_memory_scope": "chip"},
        ),
        _implementation(
            "tir.add_norm_stats.persistent_rms",
            "add_norm_stats",
            "persistent_rms",
            {"tile": 128},
            contract={
                "input_kind": "materialized",
                "axis_kind": "last",
                "use_mean": False,
                "output_layout": "broadcast",
            },
            facts={
                "portable_triton": True,
                "participant_scope": "single_program",
            },
        ),
    )
