# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Elementwise implementation descriptors for the portable catalog."""

from flagmega.codegen.triton.catalogs.specification import _implementation


def tile_implementations():
    return (
        _implementation(
            "tir.elementwise.add.scalar",
            "elementwise",
            "add",
            # Scalar is an IR element/packing contract, not a single CUDA
            # lane. Process owner-local tensors in masked parallel tiles.
            {"elements_per_program": 256},
            contract={"semantic_op": "math.add", "vectorization_kind": "scalar"},
            facts={"portable_triton": True},
        ),
        _implementation(
            "tir.elementwise.add",
            "elementwise",
            "add",
            {"vector_groups": 32},
            contract={"semantic_op": "math.add", "vectorization_kind": "axes"},
            facts={"portable_triton": True},
        ),
        _implementation(
            "tir.elementwise.mul.scalar",
            "elementwise",
            "mul",
            {"elements_per_program": 256},
            contract={"semantic_op": "math.mul", "vectorization_kind": "scalar"},
            facts={"portable_triton": True},
        ),
        _implementation(
            "tir.elementwise.mul",
            "elementwise",
            "mul",
            {"vector_groups": 32},
            contract={"semantic_op": "math.mul", "vectorization_kind": "axes"},
            facts={"portable_triton": True},
        ),
        _implementation(
            "tir.elementwise.silu.scalar",
            "elementwise",
            "silu",
            {"elements_per_program": 256},
            contract={"semantic_op": "math.silu", "vectorization_kind": "scalar"},
            facts={"portable_triton": True},
        ),
        _implementation(
            "tir.elementwise.silu",
            "elementwise",
            "silu",
            {"vector_groups": 32},
            contract={"semantic_op": "math.silu", "vectorization_kind": "axes"},
            facts={"portable_triton": True},
        ),
        _implementation(
            "tir.elementwise.cast.scalar",
            "elementwise",
            "cast",
            {"elements_per_program": 256},
            contract={"semantic_op": "tensors.cast", "vectorization_kind": "scalar"},
            facts={"portable_triton": True},
        ),
        _implementation(
            "tir.elementwise.cast",
            "elementwise",
            "cast",
            {"vector_groups": 32},
            contract={"semantic_op": "tensors.cast", "vectorization_kind": "axes"},
            facts={"portable_triton": True},
        ),
        _implementation(
            "tir.elementwise.cast.typed",
            "elementwise",
            "cast",
            {"vector_groups": 32},
            contract={"semantic_op": "tensors.cast", "vectorization_kind": "typed_elements"},
            facts={"portable_triton": True},
        ),
    )
