# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
from flagmega.ir.model import DType, Effect, EffectKind, tensor_type
from flagmega.ir.distributed_inference import tensor_of
from flagmega.ir.ops.math._q8_prepare import q8_prepare_cost, q8_prepare_inputs, q8_prepare_output
from flagmega.ir.memory_effect import MemoryEffect
from flagmega.ir.ops.core import input_parameter, op_definition
from flagmega.ir.ops.math._iq4_q8 import Q8Contract, bind_q8_attributes
from flagmega.ir.type_pattern import is_tensor, has_rank
from flagmega.errors import IRSchemaError

@op_definition('math.q8_1_prepare', namespace='math', functional_name='q8_1_prepare', display_name='Math.Q8_1Prepare')
@bind_q8_attributes
class Q8_1Prepare(Q8Contract):
    value = input_parameter(is_tensor() & has_rank(2), memory_effect=MemoryEffect.CHIP_READ)
    result_memory_effects = (MemoryEffect.CHIP_WRITE,)
    @classmethod
    def infer_type(cls,inputs,a):
        t=inputs[0].type
        # A static token bucket may carry T activation rows; K, the source dtype
        # and the record geometry stay exactly as the single-row contract.
        rows=tensor_of(t).shape[0]
        if tensor_of(t) != tensor_type(DType(a['source_dtype']),(rows,a['logical_k'])):
            raise IRSchemaError('Q8 preparation requires original ready scalar [T,K] dtype.')
        output=tensor_type(DType.UINT8,(rows,a['group_count'],36))
        return q8_prepare_output(t, output, 1, 32, 32)

    @classmethod
    def infer_distributed_input_types(cls, output_type, input_types, attrs):
        return q8_prepare_inputs(output_type, input_types[0], 1, 32)

    @classmethod
    def cost_factors(cls, inputs, attrs, return_type):
        return q8_prepare_cost(inputs, return_type)

    @classmethod
    def infer_effect(cls,inputs,a):
        return Effect(EffectKind.READ_WRITE,'q8-activation:'+a['source_version_key'])
    @classmethod
    def evaluate(cls,node,arguments,context):
        from flagmega.evaluator.iq4_q8 import evaluate_prepare
        return evaluate_prepare(node,arguments[0],context)
