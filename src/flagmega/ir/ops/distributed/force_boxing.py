# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Testing hook matching nncase ForceBoxing."""

from flagmega.ir.ops.core import attribute_parameter, input_parameter, op_definition
from flagmega.ir.ops.distributed.boxing import Boxing
from flagmega.ir.types.type_pattern import is_ir_type


@op_definition(
    "distributed.force_boxing",
    namespace="distributed",
    functional_name="force_boxing",
    display_name="Distributed.ForceBoxing",
)
class ForceBoxing(Boxing):
    value = input_parameter(is_ir_type())
    new_type = attribute_parameter(positional=True)


__all__ = ["ForceBoxing"]
