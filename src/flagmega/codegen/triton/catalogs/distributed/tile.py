# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Distributed implementation descriptors for the portable catalog."""

from flagmega.codegen.triton.catalogs.specification import _implementation


def tile_implementations():
    return (
        _implementation(
            "tir.distributed_boxing.tensor_load",
            "distributed_boxing",
            "tensor_load",
            {"tile": 1024},
            contract={"transition": "tensor_load"},
        ),
        _implementation(
            "tir.distributed_boxing.tensor_store",
            "distributed_boxing",
            "tensor_store",
            {"tile": 1024},
            contract={"transition": "tensor_store"},
        ),
        _implementation(
            "tir.distributed_boxing.gather_reduce_scatter",
            "distributed_boxing",
            # Maximum scalar elements across local-value and partial-owner axes.
            "gather_reduce_scatter",
            {"tile": 1024},
            contract={"transition": "gather_reduce_scatter"},
            requires=("cooperative_grid", "grid_sync"),
        ),
    )
