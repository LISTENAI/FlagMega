# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Elementwise division; broadcasting is explicit IR."""

from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import DistributedType
from flagmega.ir.ops.core import OpCost, input_parameter, op_definition, tensor_nbytes
from flagmega.ir.ops.pointwise import SameTypePointwiseOp
from flagmega.ir.types import DType
from flagmega.ir.types.distributed_inference import tensor_of
from flagmega.ir.types.type_pattern import is_tensor


@op_definition("math.div", namespace="math", functional_name="div", display_name="Math.Div")
class Div(SameTypePointwiseOp):
    const_evaluable = True
    lhs = input_parameter(is_tensor())
    rhs = input_parameter(is_tensor())

    @classmethod
    def infer_type(cls, inputs, attrs):
        lhs, rhs = cls.lhs.type_of(inputs), cls.rhs.type_of(inputs)
        if lhs != rhs or tensor_of(lhs).dtype not in {DType.FLOAT16, DType.BFLOAT16, DType.FLOAT32}:
            raise IRSchemaError("Div requires identical FP16/BF16/FP32 tensor types; broadcast operands explicitly.")
        if isinstance(lhs, DistributedType) and lhs.partial is not None:
            raise IRSchemaError("Div requires materialized input.")
        return lhs

    @classmethod
    def cost(cls, node):
        return OpCost(bytes_written=tensor_nbytes(node.type), notes=("elementwise-divide", ))
