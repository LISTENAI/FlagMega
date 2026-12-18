# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Math.Silu definition and its local behaviors."""

from collections.abc import Mapping, Sequence

from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import IRType, Node
from flagmega.ir.ops.core import (
    OpCost,
    attribute_parameter,
    input_parameter,
    op_definition,
    tensor_elements,
    tensor_nbytes,
)
from flagmega.ir.ops.pointwise import SameTypePointwiseOp
from flagmega.ir.types.type_pattern import is_tensor


@op_definition("math.silu", namespace="math", functional_name="silu", display_name="Math.Silu")
class Silu(SameTypePointwiseOp):
    const_evaluable = True
    value = input_parameter(is_tensor())
    math_mode = attribute_parameter(default="fast")

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        mode = attrs["math_mode"]
        if mode not in {"fast", "accurate"}:
            raise IRSchemaError("Silu math_mode must be 'fast' or 'accurate'.")
        return {"math_mode": mode} if mode != "fast" else {}

    @classmethod
    def infer_type(cls, inputs: Sequence[Node], attrs: Mapping[str, object]) -> IRType:
        if set(attrs) - {"math_mode"}:
            raise IRSchemaError("F.math.silu only accepts math_mode.")
        return cls.value.type_of(inputs)

    @classmethod
    def cost(cls, node: Node) -> OpCost:
        elements = tensor_elements(node.type) if hasattr(node.type, "shape") else None
        size = tensor_nbytes(node.type) if hasattr(node.type, "shape") else None
        return OpCost(flops=None if elements is None else elements * 4, bytes_read=size, bytes_written=size)
