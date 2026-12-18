# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Fused residual RMSNorm and Q8_1 activation preparation."""

from math import isfinite

from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import DistributedType, DType, Effect, EffectKind, tensor_type
from flagmega.ir.types import VectorType
from flagmega.ir.types.distributed_inference import all_broadcast, broadcast_ir_type, tensor_of


def scale_types(width):
    return (tensor_type(DType.FLOAT32, (width,)),
            tensor_type(VectorType(DType.FLOAT32, (8,)), (width // 8,))) if width % 8 == 0 else (
                tensor_type(DType.FLOAT32, (width,)),
            )


def scale_matches_width(scale_type, width):
    return tensor_of(scale_type) in scale_types(width)


def activation_types(rows, width):
    return (tensor_type(DType.BFLOAT16, (rows, width)),
            tensor_type(VectorType(DType.BFLOAT16, (8,)), (rows, width // 8)))


def activation_geometry(ir_type):
    value = tensor_of(ir_type)
    if value.rank != 2 or not all(dim.is_fixed for dim in value.shape):
        return None
    rows, extent = (dim.fixed_value for dim in value.shape)
    lanes = value.dtype.lane_count if isinstance(value.dtype, VectorType) else 1
    width = extent * lanes
    if rows < 1 or width < 32 or width % 32 or value not in activation_types(rows, width):
        return None
    return rows, width


def stats_type(rows):
    return tensor_type(DType.FLOAT32, (1, rows, 1))


def q8_type(rows, width):
    return tensor_type(DType.UINT8, (rows, width // 32, 36))


def normalize_rms_q8_attrs(attrs):
    epsilon = float(attrs["epsilon"])
    if not isfinite(epsilon) or epsilon <= 0:
        raise IRSchemaError("RMSNorm Q8 preparation requires finite positive epsilon.")
    width = attrs["logical_k"]
    if attrs["source_dtype"] != "bfloat16" or width <= 0 or width % 32 or attrs["group_count"] != width // 32:
        raise IRSchemaError("RMSNorm Q8 preparation requires BF16 and complete K32 groups.")
    return {**attrs, "epsilon": epsilon}


def complete_operands(*types):
    distributed = [value for value in types if isinstance(value, DistributedType)]
    return not distributed or (
        len(distributed) == len(types)
        and all(all_broadcast(value) and value.placement.size == 1 for value in distributed)
        and len({value.placement for value in distributed}) == 1
    )


def q8_result(value):
    packed = q8_type(*activation_geometry(value))
    return broadcast_ir_type(packed, value.placement) if isinstance(value, DistributedType) else packed


def q8_effect(attrs):
    return Effect(EffectKind.READ_WRITE, "q8-activation:" + attrs["source_version_key"])
