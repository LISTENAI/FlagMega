# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Quantized implementation descriptors for the portable catalog."""

from flagmega.codegen.triton.catalogs.specification import _implementation


def tile_implementations():
    return (
        _implementation(
            "tir.block_fp8.simt",
            "block_fp8",
            "simt",
            {"tile_n": 16},
            contract={"weight_storage": "fp8"},
            requires=("fp8", ),
        ),
        _implementation(
            "tir.block_fp8.gguf_simt", "block_fp8", "simt", {"tile_n": 16},
            contract={"weight_storage": "gguf"},
            requires=(),
            facts={"portable_triton": True},
        ),
        _implementation(
            "tir.interleaved_projection.simt",
            "interleaved_projection",
            "simt",
            {"tile_n": 16},
            facts={"portable_triton": True},
        ),
        _implementation(
            "tir.block_fp8.mma",
            "block_fp8",
            "mma",
            {"tile_n": 16},
            requires=("fp8_mma", ),
        ),
        _implementation(
            "tir.matmul_glu.simt",
            "matmul_glu",
            "simt",
            {"tile_n": 16},
            contract={"weight_storage": "fp8"},
            requires=("fp8", ),
        ),
        _implementation(
            "tir.matmul_glu.gguf_simt", "matmul_glu", "simt", {"tile_n": 16},
            contract={"weight_storage": "gguf"},
            requires=(),
            facts={"portable_triton": True},
        ),
        _implementation(
            "tir.matmul_glu.mma",
            "matmul_glu",
            "mma",
            {"tile_n": 16},
            requires=("fp8_mma", ),
        ),
    )
