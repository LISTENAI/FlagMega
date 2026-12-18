# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Portable residual implementations and preferences."""

from __future__ import annotations

from flagmega.codegen.triton.implementation import TritonImplementation


def portable_mhc_implementations() -> tuple[TritonImplementation, ...]:
    """GLM-5 hyper-connection stages over replicated decode buffers.

    ``elements_per_program`` bounds the hidden/flattened tile; both renderers
    shrink it further so the staged weight or product block fits in registers.
    """
    return (
        TritonImplementation("tir.mhc_pre.local", "mhc_pre", "local",
                             {"elements_per_program": 256}, {"indexing": "local"},
                             facts={"portable_triton": True}),
        TritonImplementation("tir.mhc_pre.stream_fma", "mhc_pre", "stream_fma",
                             {"elements_per_program": 256, "compute_num_warps": 4},
                             {"indexing": "local", "projection_reduction": "stream_fma_128"},
                             facts={"portable_triton": True}),
        TritonImplementation("tir.mhc_post.local", "mhc_post", "local",
                             {"elements_per_program": 256}, {"indexing": "local"},
                             facts={"portable_triton": True}),
    )
