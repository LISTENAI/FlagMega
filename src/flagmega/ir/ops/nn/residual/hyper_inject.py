# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Add a gate-scaled sublayer result to each hyper-connection stream."""

from flagmega.errors import IRSchemaError, NumpyMaterializationUnsupported
from flagmega.ir.distributed_inference import all_broadcast, placement_of, tensor_of
from flagmega.ir.model import DistributedType
from flagmega.ir.ops.core import OpCost, OpDefinition, attribute_parameter, input_parameter, op_definition, tensor_nbytes
from flagmega.ir.type_pattern import has_rank, is_tensor
from flagmega.ir.types import DType, VectorType


@op_definition("nn.hyper_inject", namespace="nn", functional_name="hyper_inject", display_name="NN.HyperInject")
class HyperInject(OpDefinition):
    """Add value[t, h] * injection[t, q] to streams[t, q * H + h]."""

    streams = input_parameter(is_tensor() & has_rank(2))
    value = input_parameter(is_tensor() & has_rank(2))
    injection = input_parameter(is_tensor() & has_rank(2))
    round_output_bf16 = attribute_parameter(default=False)
    const_evaluable = True
    numpy_materializable = True

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        rounded = attrs["round_output_bf16"]
        if type(rounded) is not bool:
            raise IRSchemaError("HyperInject round_output_bf16 must be boolean.")
        return {"round_output_bf16": True} if rounded else {}

    @classmethod
    def infer_type(cls, inputs, attrs):
        streams, value, injection = map(lambda node: tensor_of(node.type), inputs)
        stream_dtype = streams.dtype.elem_type if isinstance(streams.dtype, VectorType) else streams.dtype
        value_dtype = value.dtype.elem_type if isinstance(value.dtype, VectorType) else value.dtype
        width = value.shape[1] * getattr(value.dtype, "lane_count", 1)
        full_width = streams.shape[1] * getattr(streams.dtype, "lane_count", 1)
        if (stream_dtype != DType.FLOAT32 or value_dtype != DType.FLOAT32 or injection.dtype != DType.FLOAT32
                or streams.shape[0] != value.shape[0] or injection.shape[0] != value.shape[0]
                or not injection.shape[1].is_fixed or full_width != width * injection.shape[1].fixed_value):
            raise IRSchemaError("HyperInject requires matching FP32 token rows and one gate per stream of value width.")
        stream_type, value_type, injection_type = (node.type for node in inputs)
        placement = placement_of(stream_type, value_type, injection_type)
        if placement is None:
            return streams
        if (not all(isinstance(t, DistributedType) for t in (stream_type, value_type, injection_type))
                or stream_type.partial is not None or not all_broadcast(value_type) or not all_broadcast(injection_type)):
            raise IRSchemaError("HyperInject requires replicated value and gate operands with complete streams.")
        return stream_type

    @classmethod
    def evaluate(cls, node, arguments, context):
        streams, value, injection = arguments
        tokens, gates = injection.shape
        contribution = value.reshape(tokens, 1, -1) * injection.reshape(tokens, gates, 1)
        result = streams + contribution.reshape(streams.shape)
        if node.attrs.get("round_output_bf16"):
            if not hasattr(context, "torch"):
                raise NumpyMaterializationUnsupported("BF16 residual rounding uses the PyTorch evaluator.")
            result = result.bfloat16().float()
        return result

    materialize_numpy = evaluate

    @classmethod
    def cost(cls, node):
        size = tensor_nbytes(node.type)
        return OpCost(bytes_read=size, bytes_written=size, notes=("hyper-inject",))
