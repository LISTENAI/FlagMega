# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Sampling implementation descriptors for the portable catalog."""

from flagmega.codegen.triton.catalogs.specification import _implementation


def tile_implementations():
    cooperative = ("cooperative_grid",)
    return (
        _implementation(
            "tir.greedy_sample.distributed_argmax",
            "greedy_sample",
            "distributed_argmax",
            {"vocab_tile": 1024},
            contract={"tie_break": "lowest_index"},
            requires=cooperative,
            facts={"internal_grid_barriers": 1},
        ),
    )
