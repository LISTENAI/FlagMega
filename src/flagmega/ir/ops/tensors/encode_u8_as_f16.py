# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Encode UINT8 values in the FP16 mantissa under a shared exponent."""

from dataclasses import replace

from flagmega.errors import IRSchemaError
from flagmega.ir.distributed_inference import tensor_of
from flagmega.ir.model import DistributedType
from flagmega.ir.ops.core import OpDefinition, input_parameter, op_definition
from flagmega.ir.type_pattern import is_tensor
from flagmega.ir.types import DType


@op_definition("tensors.encode_u8_as_f16", namespace="tensors", functional_name="encode_u8_as_f16")
class EncodeU8AsF16(OpDefinition):
    """Store each byte b as the exact half-precision number 256 + b."""

    const_evaluable = True
    numpy_materializable = True
    value = input_parameter(is_tensor())

    @classmethod
    def infer_type(cls, inputs, attrs):
        source = cls.value.type_of(inputs)
        tensor = tensor_of(source)
        if tensor.dtype != DType.UINT8 or getattr(source, "partial", None) is not None:
            raise IRSchemaError("FP16 byte encoding requires materialized scalar UINT8 values.")
        result = replace(tensor, dtype=DType.FLOAT16)
        return replace(source, tensor=result) if isinstance(source, DistributedType) else result

    @classmethod
    def evaluate(cls, node, arguments, context):
        return cls.value.read(arguments).to(context.torch_dtype(DType.FLOAT16)).add_(256)

    @classmethod
    def materialize_numpy(cls, node, arguments, context):
        np = context.numpy
        encoded = cls.value.read(arguments).astype(np.uint16)
        encoded <<= 2
        encoded |= np.uint16(0x5C00)
        return encoded.view(np.float16)
