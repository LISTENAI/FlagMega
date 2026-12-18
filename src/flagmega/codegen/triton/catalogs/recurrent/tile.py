# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Recurrent implementation descriptors for the portable catalog."""

from flagmega.codegen.triton.catalogs.specification import _implementation


def tile_implementations():
    cooperative = ("cooperative_grid",)
    return (
        _implementation(
            "tir.gdn_convolution.persistent",
            "gdn_convolution",
            "persistent",
            {"tile_channels": 128},
            requires=cooperative,
        ),
        _implementation(
            "tir.gdn_recurrent.persistent",
            "gdn_recurrent",
            "persistent",
            {"tile_state": (128, 4), "projection_tile": 128},
            requires=("cooperative_grid", "grid_sync"),
            facts={"internal_grid_barriers": 1},
        ),
    )
