# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Offline Q6_K storage for BF16 projection weights."""

from flagmega.errors import IRSchemaError, IRVerificationError
from flagmega.ir import DType, TensorType, tensor_type
from flagmega.ir.formats.quantized import BLOCK_BYTES, block_elements
from flagmega.ir.ops.core import OpDefinition, get_definition, input_parameter, op_definition
from flagmega.ir.types.type_pattern import is_tensor

Q6_K_ELEMENTS = block_elements("Q6_K")
Q6_K_BYTES = BLOCK_BYTES["Q6_K"]




def q6_k_weight_type(weight):
    if (not isinstance(weight, TensorType) or weight.rank != 2 or weight.dtype != DType.BFLOAT16
            or any(not dim.is_fixed or dim.fixed_value <= 0 for dim in weight.shape)
            or weight.shape[-1].fixed_value % Q6_K_ELEMENTS):
        raise IRSchemaError("PackQ6KWeight requires a fixed BF16 matrix with complete groups of 256.")
    n, k = (dim.fixed_value for dim in weight.shape)
    return tensor_type(DType.UINT8, (n, k // Q6_K_ELEMENTS * Q6_K_BYTES))


@op_definition("nn.pack_q6_k_weight", namespace="nn", functional_name="pack_q6_k_weight",
               display_name="NN.PackQ6KWeight")
class PackQ6KWeight(OpDefinition):
    const_evaluable = True
    supports_broadcast_lifting = False
    weight = input_parameter(is_tensor())

    @classmethod
    def infer_type(cls, inputs, attrs):
        return q6_k_weight_type(cls.weight.type_of(inputs))

    @classmethod
    def verify(cls, node, module):
        super().verify(node, module)
        source = module.node_map[node.inputs[0]]
        if not get_definition(source.op).constant_source or source.inputs or not source.effect.is_pure:
            raise IRVerificationError("PackQ6KWeight requires a constant weight source.", node_id=node.id)
