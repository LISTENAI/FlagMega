# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Offline four-stream INT8 projection weight layout."""

from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import tensor_type
from flagmega.ir.ops.core import OpDefinition, input_parameter, op_definition
from flagmega.ir.types.distributed_inference import tensor_of
from flagmega.ir.types.type_pattern import has_rank, is_tensor


@op_definition("math.pack_int8_projection_weight", namespace="math", functional_name="pack_int8_projection_weight")
class PackInt8ProjectionWeight(OpDefinition):
    """Pack four stream code vectors followed by their FP32 scales in each row."""

    weight = input_parameter(is_tensor() & has_rank(2))
    scale = input_parameter(is_tensor() & has_rank(2))
    const_evaluable = True
    numpy_materializable = True

    @classmethod
    def infer_type(cls, inputs, attrs):
        weight, scale = (tensor_of(value.type) for value in inputs)
        rows, k = weight.shape
        if (weight.dtype != "uint8" or k.value != 8192
                or scale != tensor_type("float16", (rows, 256))):
            raise IRSchemaError("Four-stream INT8 packing requires block-32 weights with FP16 scales.")
        return tensor_type("uint8", (rows, 8208))

    @classmethod
    def materialize_numpy(cls, node, arguments, context):
        codes, scales = arguments
        np = context.numpy
        dequantized = (
            codes.reshape(-1, 4, 64, 32).view(np.int8).astype(np.float32)
            * scales.reshape(-1, 4, 64, 1).astype(np.float32)
        ).reshape(-1, 4, 2048)
        amax = np.abs(dequantized).max(axis=-1)
        scales = np.where(amax > 0, amax / np.float32(127), np.float32(1))
        quantized = np.rint(dequantized / scales[:, :, None]).astype(np.int8)
        return np.concatenate((quantized.reshape(-1, 8192).view(np.uint8), scales.view(np.uint8)), axis=1)
