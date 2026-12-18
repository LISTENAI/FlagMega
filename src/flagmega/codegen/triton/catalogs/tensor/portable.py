# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Portable tensor implementations and preferences."""

from __future__ import annotations

from collections.abc import Mapping

from flagmega.codegen.triton.implementation import TritonImplementation


def portable_tensor_transform_implementations() -> tuple[TritonImplementation, ...]:
    ordinary = tuple(
        TritonImplementation(
            f"tir.{family}.local",
            family,
            "local",
            {"elements_per_program": 128},
            {"indexing": "local"},
            facts={"portable_triton": True},
        ) for family in ("pad", "slice", "pack", "unpack", "broadcast_to"))
    concat = tuple(
        TritonImplementation(
            f"tir.concat.local{tile}",
            "concat",
            "local",
            {"elements_per_program": tile},
            {"indexing": "local"},
            facts={"portable_triton": True},
        ) for tile in (128, 2048))
    return ordinary + concat


def portable_axis_reduction_implementations() -> tuple[TritonImplementation, ...]:
    """Tiled axis reductions, without a fixed maximum reduction extent."""
    return tuple(
        TritonImplementation(
            f"tir.{family}.local",
            family,
            "local",
            {"elements_per_program": 256},
            {"indexing": "local"},
            facts={"portable_triton": True},
        ) for family in ("softmax", "reduce_sum", "top_k", "l2_normalization"))


def portable_gather_implementations() -> tuple[TritonImplementation, ...]:
    """Owner-local runtime-index gathers over scalar (unpacked) elements."""
    return (TritonImplementation(
        "tir.gather.local",
        "gather",
        "local",
        {"elements_per_program": 128},
        {"indexing": "local"},
        facts={"portable_triton": True},
    ),)


def portable_local_reduction_implementations() -> tuple[TritonImplementation, ...]:
    """Return owner-local value/statistics implementations.

    These kernels consume only the current owner's local shard.  Distributed
    partial materialization, when required, remains an explicit Boxing call;
    the implementation therefore has no target or mesh-size dependency.
    """

    return (
        *(TritonImplementation(
            "tir.add_norm_stats.local_rows_rms_" + layout,
            "add_norm_stats", "local_rows_rms", {"tile": 128},
            {"input_kind": "materialized", "axis_kind": "last", "use_mean": False,
             "outer_rows": "multiple", "output_layout": layout},
            facts={"portable_triton": True, "owner_local_stats": True},
        ) for layout in ("broadcast", "distributed")),
        TritonImplementation(
            "tir.add_norm_stats.local_partial_rms",
            "add_norm_stats",
            "local_partial_rms",
            {"tile": 128},
            {
                "input_kind": "materialized",
                "axis_kind": "last",
                "use_mean": False,
                "output_layout": "distributed",
            },
            facts={"portable_triton": True, "owner_local_stats": True},
        ),
    )


def portable_local_reduction_preferences() -> Mapping[str, tuple[str, ...]]:
    return {
        "add_norm_stats": ("tir.add_norm_stats.local_partial_rms", "tir.add_norm_stats.local_rows_rms_distributed",
                           "tir.add_norm_stats.local_rows_rms_broadcast"),
    }
