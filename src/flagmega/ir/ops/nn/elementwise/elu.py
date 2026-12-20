# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Unit-alpha exponential linear activation."""

from flagmega.errors import IRSchemaError
from flagmega.ir.ops.core import input_parameter, op_definition
from flagmega.ir.ops.pointwise import SameTypePointwiseOp
from flagmega.ir.types import DType
from flagmega.ir.types.distributed_inference import tensor_of
from flagmega.ir.types.type_pattern import is_tensor


@op_definition("nn.elu", namespace="nn", functional_name="elu", display_name="NN.Elu")
class Elu(SameTypePointwiseOp):
    const_evaluable = True
    value = input_parameter(is_tensor())

    @classmethod
    def infer_type(cls, inputs, attrs):
        value = cls.value.type_of(inputs)
        if tensor_of(value).dtype not in {DType.FLOAT16, DType.BFLOAT16, DType.FLOAT32}:
            raise IRSchemaError("ELU requires a floating point tensor.")
        return value
