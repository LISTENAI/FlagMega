# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""FlagMega scalar and vector data types."""

from flagmega.ir.types.data_type import (
    DataType,
    DType,
    MaskVectorStyle,
    MaskVectorType,
    PointerType,
    VectorType,
    data_type,
    data_type_from_data,
    data_type_to_data,
    vector_type,
)

__all__ = [
    "DType",
    "DataType",
    "MaskVectorStyle",
    "MaskVectorType",
    "PointerType",
    "VectorType",
    "data_type",
    "data_type_from_data",
    "data_type_to_data",
    "vector_type",
]
