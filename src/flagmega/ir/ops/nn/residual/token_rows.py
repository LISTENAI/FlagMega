# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Fused per-token prefill row operators for interleaved attention and gate products."""

from math import isfinite

from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import DType, TensorType, VectorType, logical_type, tensor_type
from flagmega.ir.ops.core import OpDefinition, PythonCall, attribute_parameter, input_parameter, op_definition
from flagmega.ir.ops.nn.residual.hc_pre import _broadcast_result
from flagmega.ir.types.type_pattern import is_tensor

GATE_DOT_TOKENS = 8  # tokens one CTA of nn.gate_dot_rows takes, one warp each


def _shape(value):
    value = value if isinstance(value, TensorType) else logical_type(value.type)
    if not isinstance(value, TensorType) or not all(dim.is_fixed for dim in value.shape):
        return ()
    return tuple(dim.fixed_value for dim in value.shape)


class _TokenRows(OpDefinition):
    @classmethod
    def python_call(cls, node):
        call = super().python_call(node)
        return PythonCall(f"fm.get_definition({cls.op_name!r}).construct", call.positional, call.keywords)


@op_definition("nn.query_norm_rope_rows")
class QueryNormRopeRows(_TokenRows):
    """RMS norm and rotary embedding of the query half of interleaved (query, gate) heads."""

    projection = input_parameter(is_tensor())
    scale = input_parameter(is_tensor())
    cosine = input_parameter(is_tensor())
    sine = input_parameter(is_tensor())
    heads = attribute_parameter()
    lanes = attribute_parameter()
    epsilon = attribute_parameter()
    rotary_dim = attribute_parameter()

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        heads, lanes, rotary = attrs["heads"], attrs["lanes"], attrs["rotary_dim"]
        epsilon = float(attrs["epsilon"])
        if (type(heads) is not int or heads <= 0 or type(lanes) is not int or lanes <= 0
                or type(rotary) is not int or rotary <= 0 or not isfinite(epsilon) or epsilon <= 0):
            raise IRSchemaError("QueryNormRopeRows requires positive integer heads/lanes/rotary_dim and epsilon > 0.")
        attrs["epsilon"] = epsilon
        return attrs

    @classmethod
    def infer_type(cls, inputs, attrs):
        projection, scale, cosine, sine = (logical_type(node.type) for node in inputs)
        shape = _shape(projection)
        if len(shape) != 2 or any(dim <= 0 for dim in shape):
            raise IRSchemaError("QueryNormRopeRows requires a positive static 2D projection tensor.")
        tokens, packed = shape
        heads, lanes, rotary = attrs["heads"], attrs["lanes"], attrs["rotary_dim"]
        width = packed // (2 * heads)
        if (projection.dtype != DType.FLOAT32 or width <= 0 or packed != 2 * heads * width or width % 32
                or width % lanes or rotary != 64 or width < rotary or scale != tensor_type("float32", (width,))
                or any(value != tensor_type("float32", (tokens, 1, rotary)) for value in (cosine, sine))):
            raise IRSchemaError("Query rows need interleaved FP32 heads, their scale and one rotation per token.")
        return _broadcast_result(
            inputs, TensorType(VectorType(DType.FLOAT32, (lanes,)), (tokens, heads, width // lanes)),
        )


@op_definition("nn.gated_attention_rows")
class GatedAttentionRows(_TokenRows):
    """fp16(attention * sigmoid(gate)) with the gate half of interleaved (query, gate) heads."""

    attention = input_parameter(is_tensor())
    projection = input_parameter(is_tensor())

    @classmethod
    def infer_type(cls, inputs, attrs):
        attention, projection = (logical_type(node.type) for node in inputs)
        lanes = attention.dtype.lanes if isinstance(attention.dtype, VectorType) else (1,)
        shape = _shape(attention)
        if len(shape) != 3 or any(dim <= 0 for dim in shape):
            raise IRSchemaError("GatedAttentionRows requires a positive static 3D attention tensor.")
        tokens, heads, width = shape
        width *= lanes[0]
        if (len(lanes) != 1 or projection != tensor_type("float32", (tokens, 2 * heads * width)) or width % 32
                or getattr(attention.dtype, "elem_type", attention.dtype) != DType.FLOAT32):
            raise IRSchemaError("Gated attention rows need FP32 heads and their interleaved projection.")
        return _broadcast_result(inputs, tensor_type("float16", (tokens, heads * width)))


@op_definition("nn.gate_dot_rows")
class GateDotRows(_TokenRows):
    """sigmoid(value[t] . weight) of every token."""

    value = input_parameter(is_tensor())
    weight = input_parameter(is_tensor())

    @classmethod
    def infer_type(cls, inputs, attrs):
        value, weight = (logical_type(node.type) for node in inputs)
        shape = _shape(value)
        if len(shape) != 2 or any(dim <= 0 for dim in shape):
            raise IRSchemaError("GateDotRows requires a positive static 2D value tensor.")
        tokens, width = shape
        if (value.dtype != DType.FLOAT32 or width % 32 or tokens % GATE_DOT_TOKENS
                or weight not in (tensor_type("float32", (width,)), tensor_type("float32", (1, width)))):
            raise IRSchemaError("A gate product needs dense FP32 rows and one weight row.")
        return _broadcast_result(inputs, tensor_type("float32", (tokens, 1)))
