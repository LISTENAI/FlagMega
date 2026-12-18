# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Dynamic activation quantization and native block-scaled FP4 semantics."""

from flagmega.dialects.quantized.nvfp4.ops.packing import unswizzle_block_scale
from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import TupleType, tensor_type
from flagmega.ir.formats.nvfp4 import decode_operands as decode_operands
from flagmega.ir.formats.nvfp4 import quantize_activation as quantize_activation
from flagmega.ir.ops.core import OpDefinition, attribute_parameter, input_parameter, op_definition
from flagmega.ir.ops.nn.tensor.image_primitives import _fixed
from flagmega.ir.types import DType
from flagmega.ir.types.type_pattern import is_tensor

AMAX_TILE = 1024






@op_definition("nn.nvfp4_amax_partials", namespace="nn", functional_name="nvfp4_amax_partials")
class Nvfp4AmaxPartials(OpDefinition):
    value = input_parameter(is_tensor())
    partials = attribute_parameter()

    @classmethod
    def infer_type(cls, inputs, attrs):
        _fixed(inputs[0], rank=2)
        if type(attrs["partials"]) is not int or attrs["partials"] not in (128, 256, 512, 1024):
            raise IRSchemaError("NVFP4 amax requires 128, 256, 512, or 1024 partials.")
        return tensor_type(DType.FLOAT32, (attrs["partials"],))

    @classmethod
    def evaluate(cls, node, arguments, context):
        x, = arguments
        p = node.attrs["partials"]
        flat = x.float().abs().flatten()
        padded = context.torch.nn.functional.pad(flat, (0, -flat.numel() % (p * AMAX_TILE)))
        return padded.reshape(-1, p, AMAX_TILE).amax((0, 2))


@op_definition("nn.nvfp4_quantize_activation", namespace="nn", functional_name="nvfp4_quantize_activation")
class Nvfp4QuantizeActivation(OpDefinition):
    value = input_parameter(is_tensor())
    partial_amax = input_parameter(is_tensor())
    store_multiplier = attribute_parameter(default=False)

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        if attrs["store_multiplier"] is False:
            del attrs["store_multiplier"]
        return attrs

    @classmethod
    def infer_type(cls, inputs, attrs):
        m, k = _fixed(inputs[0], rank=2)
        p, = _fixed(inputs[1], DType.FLOAT32, 1)
        if k % 16 or p not in (128, 256, 512, 1024):
            raise IRSchemaError(
                "NVFP4 activation quantization requires groups of 16 and 128, 256, 512, or 1024 amax partials."
            )
        if type(attrs.get("store_multiplier", False)) is not bool:
            raise IRSchemaError("NVFP4 store_multiplier must be a boolean.")
        return TupleType((tensor_type(DType.UINT8, (m, k // 2)), tensor_type(DType.UINT8, (m, k // 16)),
                          tensor_type(DType.FLOAT32, (1,))))

    @classmethod
    def evaluate(cls, node, arguments, context):
        x, partials = arguments
        return quantize_activation(x, partials.amax(), store_multiplier=node.attrs.get("store_multiplier", False))


@op_definition("nn.nvfp4_dot_scaled_matmul", namespace="nn", functional_name="nvfp4_dot_scaled_matmul")
class Nvfp4DotScaledMatmul(OpDefinition):
    activation = input_parameter(is_tensor())
    activation_scale = input_parameter(is_tensor())
    activation_tensor_scale = input_parameter(is_tensor())
    weight = input_parameter(is_tensor())
    weight_scale = input_parameter(is_tensor())
    weight_tensor_scale = input_parameter(is_tensor())
    swizzled = attribute_parameter(default=False)
    activation_scale_is_multiplier = attribute_parameter(default=False)

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        if attrs["activation_scale_is_multiplier"] is False:
            del attrs["activation_scale_is_multiplier"]
        return attrs

    @classmethod
    def infer_type(cls, inputs, attrs):
        m, packed_k = _fixed(inputs[0], DType.UINT8, 2)
        n, weight_k = _fixed(inputs[3], DType.UINT8, 2)
        groups = packed_k // 8
        swizzled = attrs["swizzled"]
        scale_shape = ((n + 127) // 128 * 128, groups) if swizzled else (n, groups)
        if (type(swizzled) is not bool or type(attrs.get("activation_scale_is_multiplier", False)) is not bool
                or packed_k % 64 or packed_k != weight_k
                or _fixed(inputs[1], DType.UINT8, 2) != (m, groups)
                or _fixed(inputs[2], DType.FLOAT32, 1) != (1,)
                or _fixed(inputs[4], DType.UINT8, 2) != scale_shape):
            raise IRSchemaError("Incompatible native NVFP4 matrix or block-scale shapes.")
        _fixed(inputs[5], DType.FLOAT32, 0)
        return tensor_type(DType.BFLOAT16, (m, n))

    @classmethod
    def evaluate(cls, node, arguments, context):
        a, a_scale, ag, b, b_scale, bg = arguments
        if node.attrs["swizzled"]:
            b_scale = unswizzle_block_scale(b_scale, b.shape[0], b.shape[1] // 8)
        alpha = bg / ag if node.attrs.get("activation_scale_is_multiplier", False) else ag * bg
        return ((decode_operands(a, a_scale) @ decode_operands(b, b_scale).T) * alpha).bfloat16()


OP_NAMES = frozenset(definition.op_name for definition in (
    Nvfp4AmaxPartials,
    Nvfp4QuantizeActivation,
    Nvfp4DotScaledMatmul,
))

Nvfp4DotScaledMatmul.broadcast_op_names = OP_NAMES
