# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Tensor element type conversion."""

from collections.abc import Mapping, Sequence
from dataclasses import replace

from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import DistributedType, IRType, Node, tensor_type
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
from flagmega.ir.types import data_type, data_type_from_data, data_type_to_data
from flagmega.ir.types.distributed_inference import tensor_of
from flagmega.ir.types.type_pattern import is_tensor


@op_definition("tensors.cast", namespace="tensors", functional_name="cast", display_name="Tensors.Cast")
class Cast(OpDefinition):
    @classmethod
    def normalize_pattern_attr(cls, name, value):
        if name == "dtype":
            return cls.normalize_attrs({name: value})[name]
        return value

    const_evaluable = True
    value = input_parameter(is_tensor())
    dtype = attribute_parameter(positional=True)
    rounding_contract = attribute_parameter(default="relaxed")

    @classmethod
    def normalize_attrs(cls, attributes: Mapping[str, object]) -> dict[str, object]:
        attrs = super().normalize_attrs(attributes)
        dtype = attrs["dtype"]
        if isinstance(dtype, dict):
            dtype = data_type_from_data(dtype)
        return {"dtype": data_type_to_data(data_type(dtype)), **rounding_attrs(attrs)}

    @classmethod
    def infer_type(cls, inputs: Sequence[Node], attrs: Mapping[str, object]) -> IRType:
        value = cls.value.type_of(inputs)
        tensor = tensor_of(value)
        dtype = data_type_from_data(attrs["dtype"])
        if tuple(getattr(tensor.dtype, "lanes", ())) != tuple(getattr(dtype, "lanes", ())):
            raise IRSchemaError("Cast must preserve vector lanes; use an explicit vectorized_cast for repacking.")
        output = tensor_type(
            dtype, tensor.shape, layout=tensor.layout
        )
        if not isinstance(value, DistributedType):
            return output
        return DistributedType(
            output, value.axis_policies, value.placement,
            partial=value.partial, exclusive=value.exclusive,
        )

    @classmethod
    def infer_distributed_input_types(cls, output_type, input_types, attrs):
        if not isinstance(output_type, DistributedType):
            return ()
        return ((replace(output_type, tensor=tensor_of(input_types[0])),),)

    @classmethod
    def distributed_input_type_tuples(cls, choices, attrs):
        return ((value,) for value in choices[0])

    @classmethod
    def distributed_output_type_candidates(cls, choices, return_type, attrs):
        return tuple(replace(value, tensor=tensor_of(return_type))
                     for value in choices[0] if isinstance(value, DistributedType))

    @classmethod
    def cost_factors(cls, inputs, attrs, return_type):
        source = _local_cost_type(inputs[0].type)
        result = _local_cost_type(return_type)
        operations, read, written = tensor_elements(result), tensor_nbytes(source), tensor_nbytes(result)
        if None in (operations, read, written):
            return None
        return OpCostFactors(
            elementwise_operations=operations, chip_global_memory_load_bytes=read,
            chip_global_memory_store_bytes=written,
        )

    @classmethod
    def python_attrs(cls, node: Node):
        # Public Python constructor accepts DataType, while stored attrs use its
        # deterministic serialization form.
        return {"dtype": data_type_from_data(node.attrs["dtype"]), **rounding_attrs(node.attrs)}

    @classmethod
    def cost(cls, node: Node) -> OpCost:
        return OpCost(flops=0, bytes_read=None, bytes_written=tensor_nbytes(node.type), notes=("cast",))


def rounding_attrs(attrs):
    """Explicit stores survive relaxed round-trip elimination and repacking.

    Omit the historical default from serialization to preserve old IR hashes.
    ``preserve`` constrains arithmetic rewrites, without requiring a separate
    kernel or memory store for the conversion.
    """
    contract = attrs.get("rounding_contract", "relaxed")
    if contract not in {"relaxed", "preserve"}:
        raise IRSchemaError("Cast rounding_contract must be 'relaxed' or 'preserve'.")
    return {"rounding_contract": contract} if contract == "preserve" else {}


__all__ = ["Cast"]
