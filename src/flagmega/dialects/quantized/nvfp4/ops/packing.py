# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Static byte representations for block-scaled FP4 projections."""

from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import TensorType, tensor_type
from flagmega.ir.ops.core import OpDefinition, attribute_parameter, input_parameter, op_definition
from flagmega.ir.types import DType
from flagmega.ir.types.type_pattern import is_tensor


def swap_nibbles(value):
    return (value << 4) | (value >> 4)


def unswizzle_block_scale(value, rows, groups):
    padded_rows, padded_groups = value.shape
    return (value.reshape(padded_rows // 128, padded_groups // 4, 32, 4, 4)
            .swapaxes(2, 3).reshape(padded_rows // 128, padded_groups // 4, 128, 4)
            .swapaxes(1, 2).reshape(padded_rows, padded_groups))[:rows, :groups]


@op_definition("tensors.swap_nibbles", namespace="tensors", functional_name="swap_nibbles")
class SwapNibbles(OpDefinition):
    value = input_parameter(is_tensor())
    const_evaluable = True
    numpy_materializable = True

    @classmethod
    def infer_type(cls, inputs, attrs):
        value = inputs[0].type
        if not isinstance(value, TensorType) or value.dtype != DType.UINT8:
            raise IRSchemaError("Expected a uint8 tensor of packed nibbles.")
        return tensor_type(DType.UINT8, value.shape)

    @classmethod
    def evaluate(cls, node, arguments, context):
        return swap_nibbles(arguments[0])

    materialize_numpy = evaluate


@op_definition("tensors.unswizzle_block_scale", namespace="tensors", functional_name="unswizzle_block_scale")
class UnswizzleBlockScale(OpDefinition):
    value = input_parameter(is_tensor())
    rows = attribute_parameter()
    groups = attribute_parameter()
    const_evaluable = True
    numpy_materializable = True

    @classmethod
    def infer_type(cls, inputs, attrs):
        value = inputs[0].type
        rows, groups = attrs["rows"], attrs["groups"]
        if any(type(extent) is not int or extent <= 0 for extent in (rows, groups)):
            raise IRSchemaError("Expected positive logical block-scale extents.")
        padded = ((rows + 127) // 128 * 128, (groups + 3) // 4 * 4)
        if (not isinstance(value, TensorType) or value.dtype not in (DType.UINT8, DType.FLOAT8_E4M3FN)
                or value.rank != 2 or any(not dim.is_fixed for dim in value.shape)
                or tuple(dim.fixed_value for dim in value.shape) != padded):
            raise IRSchemaError(f"Expected uint8 or E4M3 block scales with padded shape {padded}.")
        return tensor_type(DType.UINT8, (rows, groups))

    @classmethod
    def evaluate(cls, node, arguments, context):
        return unswizzle_block_scale(arguments[0].contiguous().view(context.torch.uint8), **node.attrs).contiguous()

    @classmethod
    def materialize_numpy(cls, node, arguments, context):
        return context.as_contiguous(unswizzle_block_scale(arguments[0], **node.attrs))
