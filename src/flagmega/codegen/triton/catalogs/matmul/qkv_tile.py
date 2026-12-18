# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Matmul implementation descriptors for the portable catalog."""

from flagmega.codegen.triton.catalogs.specification import _implementation


def qkv_tile_implementations():
    return (
        _implementation(
            "tir.qkv_parallel_linear.packed_fused_gemv",
            "qkv_parallel_linear",
            "packed_fused_gemv",
            {"block_k": 64, "tile_n": 16},
            contract={"input_kind": "fused_rhs", "rhs_layout": "k_major"},
            facts={"portable_triton": True},
        ),
        _implementation(
            "tir.qkv_parallel_linear.packed_fused_gemv_tn64",
            "qkv_parallel_linear",
            "packed_fused_gemv",
            {"block_k": 64, "tile_n": 64},
            contract={"input_kind": "fused_rhs", "rhs_layout": "k_major"},
            facts={"portable_triton": True},
        ),
        _implementation(
            "tir.qkv_parallel_linear.packed_fused_gemv_tn128",
            "qkv_parallel_linear",
            "packed_fused_gemv",
            {"block_k": 64, "tile_n": 128},
            contract={"input_kind": "fused_rhs", "rhs_layout": "k_major"},
            facts={"portable_triton": True},
        ),
        _implementation(
            "tir.qkv_parallel_linear.packed_fused_gemv_tn256",
            "qkv_parallel_linear",
            "packed_fused_gemv",
            {"block_k": 64, "tile_n": 256, "compute_num_warps": 16},
            contract={"input_kind": "fused_rhs", "rhs_layout": "k_major"},
            facts={"portable_triton": True},
        ),
        _implementation(
            "tir.qkv_parallel_linear.packed_fused_gemv_tn512",
            "qkv_parallel_linear",
            "packed_fused_gemv",
            {"block_k": 64, "tile_n": 512},
            contract={"input_kind": "fused_rhs", "rhs_layout": "k_major"},
            facts={"portable_triton": True},
        ),
    )
