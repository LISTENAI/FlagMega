# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Operand and result signature for the selected packed projection epilogue."""

from flagmega.errors import IRSchemaError
from flagmega.ir.core.memory_effect import MemoryEffect
from flagmega.ir.core.model import TupleType
from flagmega.ir.ops.core import OpDefinition, attribute_parameter, input_parameter, op_definition
from flagmega.ir.types.type_pattern import is_none, is_tensor

_OPTIONAL_TENSOR = is_tensor() | is_none()


@op_definition("ftt.packed_projection_argmax", namespace="ftt", functional_name="packed_projection_argmax",
               display_name="FTT.PackedProjectionArgmax")
class PackedProjectionArgmax(OpDefinition):
    """Selected TIR dispatch for a closed packed projection and greedy sample."""

    lhs = input_parameter(is_tensor())
    rhs = input_parameter(is_tensor())
    scale = input_parameter(_OPTIONAL_TENSOR)
    bias = input_parameter(_OPTIONAL_TENSOR)
    partial_stats = input_parameter(_OPTIONAL_TENSOR, memory_effect=MemoryEffect.READ.across_partial_owners())
    result_type = attribute_parameter()
    norm = attribute_parameter(default={})
    round_logits = attribute_parameter(default=False)

    @classmethod
    def infer_type(cls, inputs, attrs):
        result = attrs["result_type"]
        if not isinstance(result, TupleType) or len(result.fields) != 2:
            raise IRSchemaError("PackedProjectionArgmax requires logits and token results.")
        return result
