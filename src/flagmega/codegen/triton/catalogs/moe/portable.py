# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Portable moe implementations and preferences."""

from __future__ import annotations

from flagmega.codegen.triton.implementation import TritonImplementation


def portable_sparse_experts_implementations() -> tuple[TritonImplementation, ...]:
    """SIMT selected-expert projections without moving route rounding across K.

    Candidate selection adds the FP8 requirement for partitioned down projections
    that use FP8 weights or activations.
    """
    return tuple(
        TritonImplementation(
            f"tir.{family}.simt", family, "simt",
            {"block_n": 8, "block_k": 128},
            {"indexing": "local", "rounding": "explicit"},
            facts={"portable_triton": True},
        )
        for family in (
            "sparse_experts_gate_up",
            "sparse_experts_down",
            "sparse_experts_dispatch",
            "sparse_experts_weighted_sum",
            "partitioned_sparse_experts_down",
        )
    )


def portable_quantized_moe_decode_implementations() -> tuple[TritonImplementation, ...]:
    """ARM int8 quantized MoE decode gemv over compact decode buffers.

    Catalog admission only: the C++ backend owns the implementation and the
    provider gates on it, so the Triton route never selects or renders this
    candidate (its template is a guard stub). Hence portable_triton=False.
    """
    return (
        TritonImplementation(
            "tir.quantized_moe_decode.gemv", "quantized_moe_decode", "gemv",
            {"elements_per_program": 256}, {"mode": "decode"},
            facts={"portable_triton": False},
        ),
    )


def portable_staged_routing_implementations() -> tuple[TritonImplementation, ...]:
    """Single-tile staged routing; the tile must cover the whole router extent."""
    return tuple(
        TritonImplementation(
            f"tir.staged_routing.local{tile}",
            "staged_routing",
            "local",
            {"elements_per_program": tile},
            {"indexing": "local"},
            facts={"portable_triton": True},
        ) for tile in (128, 256, 512, 1024))
