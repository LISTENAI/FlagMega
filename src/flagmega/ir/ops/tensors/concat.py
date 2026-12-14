# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Concatenate tensors along one logical axis."""

from __future__ import annotations

from itertools import product
from typing import Mapping, Sequence

from flagmega.errors import IRSchemaError
from flagmega.ir.model import DistributedType, IRType, Node, SBP, tensor_type
from flagmega.ir.distributed_inference import placement_of, tensor_of
from flagmega.ir.axis import normalize_axis
from flagmega.ir.ops.core import (
    OpCost,
    OpDefinition,
    attribute_parameter,
    op_definition,
    tensor_nbytes,
    variadic_input_parameter,
)
from flagmega.ir.type_pattern import is_tensor


@op_definition("tensors.concat", namespace="tensors", functional_name="concat", display_name="Tensors.Concat")
class Concat(OpDefinition):
    """A normal tensor operation that is also legal in constant recipes."""

    const_evaluable = True
    numpy_materializable = True
    values = variadic_input_parameter(is_tensor())
    axis = attribute_parameter()

    @classmethod
    def normalize_attrs(cls, attributes: Mapping[str, object]) -> dict[str, object]:
        attrs = super().normalize_attrs(attributes)
        axis = attrs["axis"]
        if isinstance(axis, bool) or not isinstance(axis, int):
            raise IRSchemaError("F.tensors.concat axis must be an integer.")
        return {"axis": axis}

    @classmethod
    def infer_type(cls, inputs: Sequence[Node], attrs: Mapping[str, object]) -> IRType:
        values = cls.values.type_of(inputs)
        assert isinstance(values, tuple)
        if not values:
            raise IRSchemaError("F.tensors.concat requires at least one tensor.")
        tensors = tuple(tensor_of(value) for value in values)
        reference = tensors[0]
        axis = int(attrs["axis"])
        axis = axis + reference.rank if axis < 0 else axis
        if axis < 0 or axis >= reference.rank:
            raise IRSchemaError(f"F.tensors.concat axis {attrs['axis']} is out of range for rank {reference.rank}.")
        extent = 0
        for value in tensors:
            if value.rank != reference.rank or value.dtype != reference.dtype or value.layout != reference.layout:
                raise IRSchemaError("F.tensors.concat inputs must have identical rank, dtype and layout.")
            for index, (lhs, rhs) in enumerate(zip(reference.shape, value.shape)):
                if index != axis and lhs != rhs:
                    raise IRSchemaError("F.tensors.concat non-concatenated dimensions must match.")
            if not value.shape[axis].is_fixed:
                raise IRSchemaError("F.tensors.concat currently requires a static concatenated dimension.")
            extent += value.shape[axis].fixed_value
        shape = list(reference.shape)
        shape[axis] = extent
        output = tensor_type(reference.dtype, shape, layout=reference.layout)
        placement = placement_of(*values)
        if placement is None:
            return output
        if not all(isinstance(value, DistributedType) for value in values):
            raise IRSchemaError("Distributed Concat requires explicit placement on every input.")
        first = values[0]
        if first.axis_policies[axis] != SBP.broadcast() or any(
            value.axis_policies != first.axis_policies or value.partial != first.partial
            or value.exclusive != first.exclusive for value in values
        ):
            raise IRSchemaError("Concat requires a broadcast concatenation axis and matching owners; insert Boxing.")
        return DistributedType(output, first.axis_policies, placement, first.partial, first.exclusive)

    @classmethod
    def distributed_input_type_tuples(cls, choices, attrs):
        # The concatenation axis can have different extents, but every input
        # must use the same owners. Join those layouts before inference.
        layouts = []
        for values in choices:
            by_layout = {}
            for value in values:
                key = None
                if isinstance(value, DistributedType):
                    axis = normalize_axis(attrs["axis"], value.tensor.rank)
                    if value.axis_policies[axis] != SBP.broadcast():
                        continue
                    key = (value.placement, value.axis_policies, value.partial, value.exclusive)
                by_layout.setdefault(key, []).append(value)
            layouts.append(by_layout)
        if layouts:
            for key in layouts[0]:
                if all(key in operand for operand in layouts[1:]):
                    yield from product(*(operand[key] for operand in layouts))

    @classmethod
    def evaluate(cls, node, arguments, context):
        axis = normalize_axis(node.attrs["axis"], tensor_of(node.type).rank)
        return context.torch.cat(tuple(arguments), dim=axis).contiguous()

    @classmethod
    def materialize_numpy(cls, node, arguments, context):
        return context.as_contiguous(
            context.numpy.concatenate(tuple(arguments), axis=normalize_axis(node.attrs["axis"], tensor_of(node.type).rank))
        )

    @classmethod
    def cost(cls, node: Node) -> OpCost:
        size = tensor_nbytes(tensor_of(node.type))
        return OpCost(bytes_read=size, bytes_written=size, notes=("concat",))


__all__ = ["Concat"]
