# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
from flagmega.dialects.quantized.iq4_xs_q8_1.ops.common import Q8Consumer, bind_q8_attributes
from flagmega.ir.core.memory_effect import MemoryEffect
from flagmega.ir.ops.core import attribute_parameter, input_parameter, op_definition
from flagmega.ir.types.type_pattern import has_rank, is_tensor


@op_definition('nn.iq4_xs_q8_1_glu', namespace='nn', functional_name='iq4_xs_q8_1_glu', display_name='NN.IQ4XSQ8_1Glu')
@bind_q8_attributes
class IQ4XSQ8_1Glu(Q8Consumer):
    activation=attribute_parameter(default="silu")
    gate_weight_encoding=attribute_parameter(default="IQ4_XS")
    up_weight_encoding=attribute_parameter(default="IQ4_XS")
    @classmethod
    def normalize_attrs(cls,attributes):
        a=super().normalize_attrs(attributes)
        if a["activation"]!="silu" or a["gate_weight_encoding"]!="IQ4_XS" or a["up_weight_encoding"]!="IQ4_XS":
            from flagmega.errors import IRSchemaError
            raise IRSchemaError("Q8 GLU requires SiLU and original IQ4 gate/up order.")
        return a
    q8=input_parameter(is_tensor() & has_rank(3),memory_effect=MemoryEffect.CHIP_READ)
    gate_weight=input_parameter(is_tensor() & has_rank(2),memory_effect=MemoryEffect.CHIP_READ)
    gate_weight_scale=input_parameter(is_tensor() & has_rank(2),memory_effect=MemoryEffect.NONE)
    up_weight=input_parameter(is_tensor() & has_rank(2),memory_effect=MemoryEffect.CHIP_READ)
    up_weight_scale=input_parameter(is_tensor() & has_rank(2),memory_effect=MemoryEffect.NONE)
    result_memory_effects=(MemoryEffect.CHIP_WRITE,)
