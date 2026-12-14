# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Fused residual RMSNorm and Q8_1 activation preparation."""

from math import isfinite

from flagmega.errors import IRSchemaError
from flagmega.ir.distributed_inference import all_broadcast, broadcast_ir_type, tensor_of
from flagmega.ir.model import DType, DistributedType, Effect, EffectKind, TupleType, tensor_type
from flagmega.ir.ops.core import attribute_parameter, input_parameter, op_definition
from flagmega.ir.ops.math._iq4_q8 import Q8Contract, bind_q8_attributes
from flagmega.ir.type_pattern import is_tensor
from flagmega.ir.types import VectorType

WIDTH = 5120
def scale_types(width):
    return (tensor_type(DType.FLOAT32, (width,)),
            tensor_type(VectorType(DType.FLOAT32, (8,)), (width // 8,))) if width % 8 == 0 else (
                tensor_type(DType.FLOAT32, (width,)),
            )


SCALES = scale_types(WIDTH)


def scale_matches_width(scale_type, width):
    return tensor_of(scale_type) in scale_types(width)


def activation_types(rows, width=WIDTH):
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


def q8_type(rows, width=WIDTH):
    return tensor_type(DType.UINT8, (rows, width // 32, 36))


ACTIVATIONS = activation_types(1)
STATS = stats_type(1)
Q8 = q8_type(1)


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


def normalized_bf16(value, stats, scale, epsilon, width=None):
    width = scale.numel() if width is None else width
    wide = value.reshape(-1, width).float()
    inv_rms = (stats.reshape(-1, 1) / width).clamp_min(0.0).add(epsilon).rsqrt()
    return (wide * inv_rms * scale.reshape(width).float() + 0.0).to(value.dtype)


@op_definition("nn.add_rms_norm_q8_prepare", namespace="nn", functional_name="add_rms_norm_q8_prepare",
               display_name="NN.AddRMSNormQ8Prepare")
@bind_q8_attributes
class AddRMSNormQ8Prepare(Q8Contract):
    supports_broadcast_lifting = False
    source = input_parameter(is_tensor())
    addend = input_parameter(is_tensor())
    scale = input_parameter(is_tensor())
    epsilon = attribute_parameter()
    inplace_output_parameters = (addend, None)

    @classmethod
    def normalize_attrs(cls, attributes):
        return normalize_rms_q8_attrs(super().normalize_attrs(attributes))

    @classmethod
    def infer_type(cls, inputs, attrs):
        source, addend, scale = (node.type for node in inputs)
        geometry = activation_geometry(addend)
        width = attrs["logical_k"]
        if (source != addend or geometry is None or geometry[1] != width or not scale_matches_width(scale, width)
                or not complete_operands(source, addend, scale)):
            raise IRSchemaError("Residual RMSNorm Q8 requires complete, contiguous BF16 activations and FP32 scale.")
        return TupleType((addend, q8_result(addend)))

    @classmethod
    def infer_effect(cls, inputs, attrs):
        return q8_effect(attrs)

    @classmethod
    def evaluate(cls, node, arguments, context):
        from flagmega.evaluator.iq4_q8 import evaluate_prepare

        source, addend, scale = arguments
        residual = (source + addend).to(addend.dtype)
        stats = residual.reshape(-1, node.attrs["logical_k"]).float().square().sum(dim=1)
        norm = normalized_bf16(residual, stats, scale, node.attrs["epsilon"])
        return residual, evaluate_prepare(node, norm, context)


__all__ = ["AddRMSNormQ8Prepare"]
