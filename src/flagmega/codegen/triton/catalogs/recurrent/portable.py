# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Portable recurrent implementations and preferences."""

from __future__ import annotations

from flagmega.codegen.triton.implementation import TritonImplementation


def portable_kda_implementations() -> tuple[TritonImplementation, ...]:
    """GLM KDA decode operators over compact scalar decode buffers."""
    return (
        TritonImplementation("tir.kda_convolution.local", "kda_convolution", "local",
                             {"elements_per_program": 1024}, {"indexing": "local"},
                             facts={"portable_triton": True}),
        TritonImplementation("tir.kda_recurrent_core.local", "kda_recurrent_core", "local",
                             {"elements_per_program": 128}, {"indexing": "local"},
                             facts={"portable_triton": True}),
        TritonImplementation("tir.kda_gated_recurrent_core.local", "kda_gated_recurrent_core",
                             "local", {"elements_per_program": 128}, {"indexing": "local"},
                             facts={"portable_triton": True}),
    )


def portable_ple_convolution_implementations() -> tuple[TritonImplementation, ...]:
    """ARM PLE short convolution over a cooperative grid."""
    return (
        TritonImplementation(
            "tir.ple_convolution.persistent", "ple_convolution", "persistent",
            {"tile_channels": 128}, requires=("cooperative_grid",),
        ),
    )
