# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""A native quantized projection with four independently scaled output segments."""

from dataclasses import replace

from flagmega.errors import IRSchemaError
from flagmega.ir.distributed_inference import all_broadcast, placement_of, tensor_of
from flagmega.ir.model import DistributedType, SBP, SBPPartial, tensor_type
from flagmega.ir.distributed_type import SBPSplit
from flagmega.ir.distributed_type import scale_split_units
from flagmega.ir.ops.core import _local_cost_type
from flagmega.ir.ops.math._matmul_cost import matmul_cost_factors
from flagmega.ir.ops.math._quantized import BLOCK_BYTES, aligned_quantized_split
from flagmega.ir.ops.core import OpDefinition, attribute_parameter, input_parameter, op_definition
from flagmega.ir.ops.math.block_scaled_matmul import BlockScaledMatMul
from flagmega.ir.ops.math._quantized import BLOCK_BYTES, block_elements
from flagmega.ir.type_pattern import has_rank, is_tensor
from flagmega.ir.types import DType


@op_definition("nn.gated_block_scaled_matmul", namespace="nn", functional_name="gated_block_scaled_matmul",
               display_name="NN.GatedBlockScaledMatMul")
class GatedBlockScaledMatMul(OpDefinition):
    """Return four contiguous gate-scaled copies of the FP32 projection."""

    value = input_parameter(is_tensor() & has_rank(2))
    weight = input_parameter(is_tensor() & has_rank(2))
    weight_scale = input_parameter(is_tensor() & has_rank(2))
    gate = input_parameter(is_tensor() & has_rank(2))
    weight_block_n = attribute_parameter(default=1)
    weight_block_k = attribute_parameter(default=256)
    weight_encoding = attribute_parameter(default="IQ4_XS")
    activation_quantization = attribute_parameter(default="ggml_q8_1_fp32")
    output_data_type = attribute_parameter(default=None)
    const_evaluable = True
    numpy_materializable = True

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = BlockScaledMatMul.normalize_attrs(super().normalize_attrs(attributes))
        return BlockScaledMatMul.ir_attrs(attrs)

    @classmethod
    def cost(cls, node):
        return BlockScaledMatMul.cost(node)

    @classmethod
    def infer_type(cls, inputs, attrs):
        types = tuple(node.type for node in inputs)
        value_type, weight_type, scale_type, gate_type = types
        logical_inputs = tuple(replace(node, type=tensor_of(node.type)) for node in inputs[:3])
        output = BlockScaledMatMul.infer_type(logical_inputs, attrs)
        value = tensor_of(value_type)
        gate = tensor_of(gate_type)
        encoding = attrs.get("weight_encoding")
        quantization = "ggml_q8_1_fp32" if encoding == "IQ4_XS" else "none"
        if (encoding not in {"IQ4_XS", "Q4_0", "Q8_0"} or attrs["weight_block_n"] != 1
                or attrs["weight_block_k"] != block_elements(encoding)
                or attrs.get("activation_quantization") != quantization
                or value.dtype != DType.FLOAT32 or output.dtype != DType.FLOAT32
                or gate.dtype != DType.FLOAT32 or gate.shape != tensor_type(DType.FLOAT32, (value.shape[0], 4)).shape):
            raise IRSchemaError("GatedBlockScaledMatMul requires a supported native FP32 projection and four FP32 gates.")
        result = tensor_type(output.dtype, (output.shape[0], output.shape[1] * 4))
        placement = placement_of(*types)
        if placement is None:
            return result
        if (not all(isinstance(t, DistributedType) and t.partial is None and t.exclusive is None for t in types)
                or not all_broadcast(scale_type)):
            raise IRSchemaError("GatedBlockScaledMatMul requires complete colocated input shards.")
        broad = SBP.broadcast()
        m, k = value_type.axis_policies
        packed_k = broad
        if isinstance(k, SBPSplit):
            packed_k = scale_split_units(k, BLOCK_BYTES["IQ4_XS"], 256)
            if packed_k is None or not aligned_quantized_split(value_type, 1, 256):
                raise IRSchemaError("GatedBlockScaledMatMul K splits must preserve IQ4_XS blocks.")
        if weight_type.axis_policies != (broad, packed_k) or gate_type.axis_policies != (m, broad):
            raise IRSchemaError("GatedBlockScaledMatMul requires matching M and packed K owners.")
        partial = SBPPartial(k.hierarchy_axes) if isinstance(k, SBPSplit) else None
        return DistributedType(result, (m, broad), placement, partial=partial)

    @classmethod
    def cost_factors(cls, inputs, attrs, return_type):
        value = _local_cost_type(inputs[0].type)
        output = _local_cost_type(return_type)
        m, width = (dim.value for dim in output.shape)
        k = value.shape[1].value
        if None in (m, width, k):
            return None
        return matmul_cost_factors(
            lhs_type=inputs[0].type, weight_types=(inputs[1].type,), scale_types=(inputs[2].type,),
            output_type=return_type, m=m, n=width // 4, k=k, is_dp4a=True,
            extra_elementwise_ops=m * width, extra_read_types=(inputs[3].type,),
        )

    @classmethod
    def evaluate(cls, node, arguments, context):
        projection = BlockScaledMatMul.evaluate(node, arguments[:3], context)
        gate = arguments[3]
        return (projection[:, None, :] * gate[:, :, None]).flatten(1)

    @classmethod
    def materialize_numpy(cls, node, arguments, context):
        np = context.numpy
        value, weight, _, gate = arguments
        encoding = node.attrs["weight_encoding"]
        if encoding == "IQ4_XS":
            projected = project_iq4_xs_q8_1_numpy(value, weight, np)
        else:
            blocks = weight.reshape(weight.shape[0], -1, BLOCK_BYTES[encoding])
            delta = np.ascontiguousarray(blocks[..., :2]).view("<f2").astype(np.float32)
            codes = blocks[..., 2:]
            if encoding == "Q4_0":
                codes = np.concatenate((codes & 15, codes >> 4), axis=-1).astype(np.float32) - 8
            else:
                codes = codes.view(np.int8).astype(np.float32)
            projected = value @ (delta * codes).reshape(weight.shape[0], -1).T
        return (projected[:, None, :] * gate[:, :, None]).reshape(value.shape[0], -1)


def project_iq4_xs_q8_1_numpy(value, weight, np):
    blocks = weight.reshape(weight.shape[0], -1, 136)
    group = np.arange(8)
    low = (blocks[..., 4 + group // 2] >> (4 * (group % 2))) & 15
    header = blocks[..., 2].astype(np.uint16) | (blocks[..., 3].astype(np.uint16) << 8)
    high = (header[..., None] >> (2 * group)) & 3
    scales = ((low | (high << 4)) - 32).astype(np.float32)
    delta = blocks[..., :2].copy().view("<f2").astype(np.float32)
    packed = blocks[..., 8:].reshape(*blocks.shape[:2], 8, 16)
    codes = np.concatenate((packed & 15, packed >> 4), axis=-1)
    table = np.array([-127, -104, -83, -65, -49, -35, -22, -10,
                      1, 13, 25, 38, 53, 69, 89, 113], dtype=np.float32)
    decoded = ((delta * scales)[..., None] * table[codes]).reshape(weight.shape[0], -1)

    lanes = value.reshape(value.shape[0], -1, 32)
    maximum = np.max(np.abs(lanes), axis=-1, keepdims=True)
    inverse = 127.0 / np.where(maximum > 0, maximum, 1.0)
    normalized = lanes * inverse
    magnitude = np.abs(normalized)
    integer = np.floor(magnitude)
    quantized = np.copysign(integer + (magnitude - integer >= 0.5), normalized)
    operand = quantized * np.where(maximum > 0, 1.0 / inverse, 0.0)
    return operand.reshape(value.shape) @ decoded.T
