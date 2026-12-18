# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Quantized implementation descriptors for the portable catalog."""

from flagmega.codegen.triton.catalogs.specification import _implementation


def gated_block_implementations():
    return (
        _implementation(
            "tir.gated_block_fp8.simt", "gated_block_fp8", "simt", {"tile_n": 16},
            facts={"portable_triton": True},
        ),
    )
