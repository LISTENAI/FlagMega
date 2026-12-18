# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Offline weight-only NVFP4 packing with an implicit FP32 tensor scale."""


from flagmega.errors import IRSchemaError, IRVerificationError
from flagmega.ir import DType, TensorType, TupleType, tensor_type
from flagmega.ir.ops.core import OpDefinition, attribute_parameter, get_definition, input_parameter, op_definition
from flagmega.ir.types.type_pattern import is_tensor

NVFP4_BLOCK_K = 16
NVFP4_GLOBAL_SCALE = 2**-10


def nvfp4_weight_types(weight):
    n, k = (dim.fixed_value for dim in weight.shape)
    return tensor_type(DType.UINT8, (n, k // 2)), tensor_type(DType.UINT8, (n, k // NVFP4_BLOCK_K))






@op_definition("nn.pack_nvfp4_weight", namespace="nn", functional_name="pack_nvfp4_weight",
               display_name="NN.PackNvfp4Weight")
class PackNvfp4Weight(OpDefinition):
    const_evaluable = True
    supports_broadcast_lifting = False
    weight = input_parameter(is_tensor())
    scale_policy = attribute_parameter(default="amax")

    @classmethod
    def normalize_attrs(cls, attrs):
        result = super().normalize_attrs(attrs)
        if result["scale_policy"] == "amax":
            del result["scale_policy"]
        elif result["scale_policy"] != "mse":
            raise IRSchemaError("PackNvfp4Weight scale_policy must be amax or mse.")
        return result

    @classmethod
    def infer_type(cls, inputs, attrs):
        weight = cls.weight.type_of(inputs)
        if (not isinstance(weight, TensorType) or weight.rank != 2 or weight.dtype != DType.BFLOAT16
                or any(not dim.is_fixed or dim.fixed_value <= 0 for dim in weight.shape)
                or weight.shape[-1].fixed_value % NVFP4_BLOCK_K):
            raise IRSchemaError("PackNvfp4Weight requires a fixed BF16 matrix with complete groups of 16.")
        return TupleType(nvfp4_weight_types(weight))

    @classmethod
    def verify(cls, node, module):
        super().verify(node, module)
        source = module.node_map[node.inputs[0]]
        if not get_definition(source.op).constant_source or source.inputs or not source.effect.is_pure:
            raise IRVerificationError("PackNvfp4Weight requires a constant weight source.", node_id=node.id)
