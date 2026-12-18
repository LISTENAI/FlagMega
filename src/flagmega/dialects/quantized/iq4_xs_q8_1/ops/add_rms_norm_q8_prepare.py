# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Fused residual RMSNorm and Q8_1 activation preparation."""

from flagmega.dialects.quantized.iq4_xs_q8_1.ops.common import Q8Contract, bind_q8_attributes
from flagmega.dialects.quantized.iq4_xs_q8_1.ops.norm_q8_types import (
    activation_geometry as activation_geometry,
)
from flagmega.dialects.quantized.iq4_xs_q8_1.ops.norm_q8_types import (
    activation_types as _activation_types,
)
from flagmega.dialects.quantized.iq4_xs_q8_1.ops.norm_q8_types import (
    complete_operands as complete_operands,
)
from flagmega.dialects.quantized.iq4_xs_q8_1.ops.norm_q8_types import (
    normalize_rms_q8_attrs as normalize_rms_q8_attrs,
)
from flagmega.dialects.quantized.iq4_xs_q8_1.ops.norm_q8_types import (
    q8_effect as q8_effect,
)
from flagmega.dialects.quantized.iq4_xs_q8_1.ops.norm_q8_types import (
    q8_result as q8_result,
)
from flagmega.dialects.quantized.iq4_xs_q8_1.ops.norm_q8_types import (
    q8_type as _q8_type,
)
from flagmega.dialects.quantized.iq4_xs_q8_1.ops.norm_q8_types import (
    scale_matches_width as scale_matches_width,
)
from flagmega.dialects.quantized.iq4_xs_q8_1.ops.norm_q8_types import (
    scale_types as scale_types,
)
from flagmega.dialects.quantized.iq4_xs_q8_1.ops.norm_q8_types import (
    stats_type as stats_type,
)
from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import TupleType
from flagmega.ir.ops.core import attribute_parameter, input_parameter, op_definition
from flagmega.ir.types.type_pattern import is_tensor

WIDTH = 5120
SCALES = scale_types(WIDTH)


def activation_types(rows, width=WIDTH):
    return _activation_types(rows, width)


def q8_type(rows, width=WIDTH):
    return _q8_type(rows, width)


ACTIVATIONS = activation_types(1)
STATS = stats_type(1)
Q8 = q8_type(1)


@op_definition("nn.add_rms_norm_q8_prepare", namespace="nn", functional_name="add_rms_norm_q8_prepare",
               display_name="NN.AddRMSNormQ8Prepare")
@bind_q8_attributes
class AddRMSNormQ8Prepare(Q8Contract):
    supports_broadcast_lifting = False
    source = input_parameter(is_tensor())
    addend = input_parameter(is_tensor())
    scale = input_parameter(is_tensor())
    epsilon = attribute_parameter()
    inplace_output_parameters = (addend, None)

    @classmethod
    def normalize_attrs(cls, attributes):
        return normalize_rms_q8_attrs(super().normalize_attrs(attributes))

    @classmethod
    def infer_type(cls, inputs, attrs):
        source, addend, scale = (node.type for node in inputs)
        geometry = activation_geometry(addend)
        width = attrs["logical_k"]
        if (source != addend or geometry is None or geometry[1] != width or not scale_matches_width(scale, width)
                or not complete_operands(source, addend, scale)):
            raise IRSchemaError("Residual RMSNorm Q8 requires complete, contiguous BF16 activations and FP32 scale.")
        return TupleType((addend, q8_result(addend)))

    @classmethod
    def infer_effect(cls, inputs, attrs):
        return q8_effect(attrs)


__all__ = ["AddRMSNormQ8Prepare"]
