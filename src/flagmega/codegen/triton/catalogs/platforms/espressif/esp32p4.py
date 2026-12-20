# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Selected TIR families with scalar ESP32-P4 C++ implementations."""

from flagmega.codegen.triton.catalogs.elementwise.tile import tile_implementations
from flagmega.codegen.triton.catalogs.matmul.dense_logical import dense_logical_implementations
from flagmega.codegen.triton.catalogs.tensor.portable import portable_tensor_transform_implementations
from flagmega.codegen.triton.implementation import TritonImplementation, TritonImplementationModel


def scalar_catalog():
    portable = (*dense_logical_implementations(), *tile_implementations(),
                *portable_tensor_transform_implementations())
    supported = {"tir.dense_matmul.scalar_gemv", "tir.elementwise.add.scalar", "tir.concat.local128"}
    elu = TritonImplementation(
        "tir.elementwise.elu.scalar", "elementwise", "elu", {"elements_per_program": 128},
        {"semantic_op": "nn.elu", "vectorization_kind": "scalar"},
    )
    return TritonImplementationModel(
        (*tuple(impl for impl in portable if impl.id in supported), elu),
        preferences={"dense_matmul": ("tir.dense_matmul.scalar_gemv",)},
        name="espressif-esp32p4-scalar/v1",
    )
