# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from flagmega.errors import IRSchemaError
from flagmega.ir.core.memory_effect import MemoryEffect
from flagmega.ir.core.model import DType, Effect, tensor_type
from flagmega.ir.formats.q8_prepare import q8_prepare_cost, q8_prepare_inputs, q8_prepare_output
from flagmega.ir.ops.core import OpDefinition, attribute_parameter, input_parameter, op_definition
from flagmega.ir.types.distributed_inference import tensor_of
from flagmega.ir.types.type_pattern import has_rank, is_tensor


@op_definition(
    "math.q6_k_q8_1_prepare", namespace="math", functional_name="q6_k_q8_1_prepare",
    display_name="Math.Q6KQ8_1Prepare",
)
class Q6KQ8_1Prepare(OpDefinition):
    value = input_parameter(is_tensor() & has_rank(2), memory_effect=MemoryEffect.CHIP_READ)
    k = attribute_parameter()
    result_memory_effects = (MemoryEffect.CHIP_WRITE,)
    const_evaluable = False

    @classmethod
    def infer_type(cls, inputs, attrs):
        k = attrs["k"]
        source = inputs[0].type
        tensor = tensor_of(source)
        if (type(k) is not int or k <= 0 or k % 512 or tensor.rank != 2
                or tensor != tensor_type(DType.FLOAT32, (tensor.shape[0], k))):
            raise IRSchemaError("Q6_K Q8_1 preparation requires float32 [rows, K] and complete K512 pairs.")
        result = tensor_type(DType.UINT8, (tensor.shape[0], k // 32 * 36))
        return q8_prepare_output(source, result, 9, 8, 512)

    @classmethod
    def infer_distributed_input_types(cls, output_type, input_types, attrs):
        return q8_prepare_inputs(output_type, input_types[0], 9, 8)

    @classmethod
    def cost_factors(cls, inputs, attrs, return_type):
        return q8_prepare_cost(inputs, return_type)

    @classmethod
    def infer_effect(cls, inputs, attrs):
        return Effect()
