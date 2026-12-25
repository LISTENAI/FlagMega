# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Offline regrouping of native Q4_0 rows into 256-value Q4_0X8 blocks.

The permutation is lossless: eight 18-byte Q4_0 blocks become eight FP16 scales
followed by 128 code bytes in Q4_K nibble order, so row strides are unchanged
and every code load is 16-byte aligned.
"""

from flagmega.errors import IRSchemaError, IRVerificationError
from flagmega.ir import DType, TensorType
from flagmega.ir.formats.quantized import BLOCK_BYTES
from flagmega.ir.ops.core import OpDefinition, get_definition, input_parameter, op_definition
from flagmega.ir.types.type_pattern import is_tensor


@op_definition("nn.pack_q4_0x8_weight", namespace="nn", functional_name="pack_q4_0x8_weight",
               display_name="NN.PackQ4_0X8Weight")
class PackQ40X8Weight(OpDefinition):
    const_evaluable = True
    supports_broadcast_lifting = False
    weight = input_parameter(is_tensor())

    @classmethod
    def infer_type(cls, inputs, attrs):
        weight = cls.weight.type_of(inputs)
        if (not isinstance(weight, TensorType) or weight.rank < 2 or weight.dtype != DType.UINT8
                or any(not dim.is_fixed or dim.fixed_value <= 0 for dim in weight.shape)
                or weight.shape[-1].fixed_value % BLOCK_BYTES["Q4_0X8"]):
            raise IRSchemaError("PackQ4_0X8Weight requires fixed Q4_0 rows with complete groups of 256.")
        return weight

    @classmethod
    def verify(cls, node, module):
        super().verify(node, module)
        source = module.node_map[node.inputs[0]]
        if not get_definition(source.op).constant_source or source.inputs or not source.effect.is_pure:
            raise IRVerificationError("PackQ4_0X8Weight requires a constant weight source.", node_id=node.id)
