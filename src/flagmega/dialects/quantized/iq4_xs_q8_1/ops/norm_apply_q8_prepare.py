# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Apply RMSNorm and publish its Q8_1 representation in one operation."""

from flagmega.dialects.quantized.iq4_xs_q8_1.ops.add_rms_norm_q8_prepare import (
    activation_geometry,
    complete_operands,
    normalize_rms_q8_attrs,
    q8_effect,
    q8_result,
    scale_matches_width,
    stats_type,
)
from flagmega.dialects.quantized.iq4_xs_q8_1.ops.common import Q8Contract, bind_q8_attributes
from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import TupleType
from flagmega.ir.ops.core import attribute_parameter, input_parameter, op_definition
from flagmega.ir.types.distributed_inference import tensor_of
from flagmega.ir.types.type_pattern import is_tensor


@op_definition("nn.norm_apply_q8_prepare", namespace="nn", functional_name="norm_apply_q8_prepare",
               display_name="NN.NormApplyQ8Prepare")
@bind_q8_attributes
class NormApplyQ8Prepare(Q8Contract):
    supports_broadcast_lifting = False
    value = input_parameter(is_tensor())
    stats = input_parameter(is_tensor())
    scale = input_parameter(is_tensor())
    epsilon = attribute_parameter()
    dual_output = attribute_parameter(default=False)
    inplace_output_parameters = (value, None)

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = normalize_rms_q8_attrs(super().normalize_attrs(attributes))
        if not isinstance(attrs["dual_output"], bool):
            raise IRSchemaError("NormApplyQ8Prepare requires a boolean dual_output.")
        return attrs

    @classmethod
    def infer_type(cls, inputs, attrs):
        value, stats, scale = (node.type for node in inputs)
        geometry = activation_geometry(value)
        width = attrs["logical_k"]
        if (geometry is None or geometry[1] != width or tensor_of(stats) != stats_type(geometry[0])
                or not scale_matches_width(scale, width)
                or not complete_operands(value, stats, scale)):
            raise IRSchemaError("RMSNorm Q8 requires complete, contiguous BF16 input, FP32 square sum and FP32 scale.")
        packed = q8_result(value)
        return TupleType((value, packed)) if attrs["dual_output"] else packed

    @classmethod
    def infer_effect(cls, inputs, attrs):
        return q8_effect(attrs)


__all__ = ["NormApplyQ8Prepare"]
