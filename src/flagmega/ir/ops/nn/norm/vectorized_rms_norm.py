# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""RMSNorm over a packed reduction axis."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import SBP, DistributedType, IRType, Node, TensorType
from flagmega.ir.ops.core import (
    OpCost,
    OpCostFactors,
    OpDefinition,
    _local_cost_type,
    attribute_parameter,
    input_parameter,
    op_definition,
    tensor_elements,
    tensor_nbytes,
)
from flagmega.ir.types import VectorType
from flagmega.ir.types.distributed_inference import all_broadcast, broadcast_type, placement_of, tensor_of
from flagmega.ir.types.type_pattern import is_tensor


@op_definition(
    "nn.vectorized_rms_norm",
    namespace="nn",
    functional_name="vectorized_rms_norm",
    display_name="NN.VectorizedRMSNorm",
)
class VectorizedRMSNorm(OpDefinition):
    value = input_parameter(is_tensor())
    weight = input_parameter(is_tensor())
    value_axes = attribute_parameter()
    weight_axes = attribute_parameter()
    logical_extent = attribute_parameter()
    epsilon = attribute_parameter()
    weight_bias = attribute_parameter(default=1.0)

    @classmethod
    def normalize_attrs(cls, attributes: Mapping[str, object]) -> dict[str, object]:
        attrs = super().normalize_attrs(attributes)
        attrs["value_axes"] = tuple(int(value) for value in attrs["value_axes"])
        attrs["weight_axes"] = tuple(int(value) for value in attrs["weight_axes"])
        attrs["logical_extent"] = int(attrs["logical_extent"])
        attrs["epsilon"] = float(attrs["epsilon"])
        attrs["weight_bias"] = float(attrs["weight_bias"])
        if attrs["logical_extent"] <= 0 or attrs["epsilon"] <= 0:
            raise IRSchemaError("VectorizedRMSNorm requires positive logical_extent and epsilon.")
        return attrs

    @classmethod
    def infer_type(cls, inputs: Sequence[Node], attrs: Mapping[str, object]) -> IRType:
        value_type = cls.value.type_of(inputs)
        weight_type = cls.weight.type_of(inputs)
        value, weight = tensor_of(value_type), tensor_of(weight_type)
        if (
            not isinstance(value.dtype, VectorType) or not isinstance(weight.dtype, VectorType)
            or value.dtype != weight.dtype or value.dtype.elem_type != weight.dtype.elem_type
            or value.rank < 1 or weight.rank != 1
        ):
            raise IRSchemaError("VectorizedRMSNorm requires compatible packed value and weight tensors.")
        if placement_of(value_type, weight_type) is None:
            return value
        if (not isinstance(value_type, DistributedType) or not isinstance(weight_type, DistributedType)
                or value_type.partial is not None or value_type.exclusive is not None
                or value_type.axis_policies[-1] != SBP.broadcast() or not all_broadcast(weight_type)):
            raise IRSchemaError("VectorizedRMSNorm requires complete reduction axes and weight.")
        return value_type

    @classmethod
    def infer_distributed_input_types(cls, output_type, input_types, attrs):
        if not isinstance(output_type, DistributedType) or output_type.axis_policies[-1] != SBP.broadcast():
            return ()
        return ((output_type, broadcast_type(tensor_of(input_types[1]), output_type.placement)),)

    @classmethod
    def cost_factors(cls, inputs, attrs, return_type):
        output = _local_cost_type(return_type)
        elements = tensor_elements(output)
        weight_bytes = tensor_nbytes(_local_cost_type(inputs[1].type))
        output_bytes = tensor_nbytes(output)
        if None in (elements, weight_bytes, output_bytes):
            return None
        return OpCostFactors(
            elementwise_operations=5 * elements,
            chip_global_memory_load_bytes=output_bytes + weight_bytes,
            chip_global_memory_store_bytes=output_bytes,
        )

    @classmethod
    def cost(cls, node: Node) -> OpCost:
        assert isinstance(node.type, TensorType)
        return OpCost(
            flops=None, bytes_read=None, bytes_written=tensor_nbytes(node.type), notes=("vectorized-rms-norm",)
        )


__all__ = ["VectorizedRMSNorm"]
