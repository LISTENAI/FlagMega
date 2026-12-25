# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Sigmoid with FP32 computation and a declared output dtype boundary."""

from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import DistributedType
from flagmega.ir.ops.core import OpCost, input_parameter, op_definition, tensor_nbytes
from flagmega.ir.ops.pointwise import SameTypePointwiseOp
from flagmega.ir.types import DType
from flagmega.ir.types.distributed_inference import tensor_of
from flagmega.ir.types.type_pattern import is_tensor


@op_definition("math.sigmoid", namespace="math", functional_name="sigmoid", display_name="Math.Sigmoid")
class Sigmoid(SameTypePointwiseOp):
    const_evaluable = True
    value = input_parameter(is_tensor())

    @classmethod
    def infer_type(cls, inputs, attrs):
        value = cls.value.type_of(inputs)
        if tensor_of(value).dtype not in {DType.FLOAT16, DType.BFLOAT16, DType.FLOAT32}:
            raise IRSchemaError("Sigmoid requires scalar FP16/BF16/FP32 elements.")
        if isinstance(value, DistributedType) and value.partial is not None:
            raise IRSchemaError("Sigmoid requires materialized input.")
        return value

    @classmethod
    def cost(cls, node):
        return OpCost(bytes_written=tensor_nbytes(node.type), notes=("sigmoid", ))
