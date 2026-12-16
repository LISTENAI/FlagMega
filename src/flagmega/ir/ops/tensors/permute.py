# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Permute logical tensor axes."""

from __future__ import annotations

from dataclasses import replace
from typing import Mapping, Sequence

from flagmega.errors import IRSchemaError
from flagmega.ir.distributed_inference import tensor_of
from flagmega.ir.model import DistributedType, IRType, Node, TensorType, tensor_type
from flagmega.ir.ops.core import OpCost, OpDefinition, attribute_parameter, input_parameter, op_definition, tensor_nbytes
from flagmega.ir.type_pattern import is_tensor


@op_definition("tensors.permute", namespace="tensors", functional_name="permute", display_name="Tensors.Permute")
class Permute(OpDefinition):
    const_evaluable = True
    numpy_materializable = True
    value = input_parameter(is_tensor())
    axes = attribute_parameter()

    @classmethod
    def normalize_attrs(cls, attributes: Mapping[str, object]) -> dict[str, object]:
        attrs = super().normalize_attrs(attributes)
        axes = attrs["axes"]
        if not isinstance(axes, (tuple, list)) or any(
            isinstance(value, bool) or not isinstance(value, int) for value in axes
        ):
            raise IRSchemaError("F.tensors.permute axes must be an integer sequence.")
        return {"axes": tuple(axes)}

    @classmethod
    def infer_type(cls, inputs: Sequence[Node], attrs: Mapping[str, object]) -> IRType:
        source = cls.value.type_of(inputs)
        value = tensor_of(source)
        axes = tuple(int(axis) for axis in attrs["axes"])
        if sorted(axes) != list(range(value.rank)):
            raise IRSchemaError(f"F.tensors.permute axes must be a permutation of 0..{value.rank - 1}.")
        output = tensor_type(value.dtype, tuple(value.shape[axis] for axis in axes), layout=value.layout)
        if not isinstance(source, DistributedType):
            return output
        if source.partial is not None:
            raise IRSchemaError("Permute of a partial tensor requires an explicit reduction.")
        return replace(source, tensor=output, axis_policies=tuple(source.axis_policies[axis] for axis in axes))

    @classmethod
    def infer_distributed_input_types(cls, output_type, input_types, attrs):
        if not isinstance(output_type, DistributedType):
            return ()
        axes = tuple(attrs["axes"])
        inverse = tuple(axes.index(index) for index in range(len(axes)))
        return ((replace(
            output_type, tensor=tensor_of(input_types[0]),
            axis_policies=tuple(output_type.axis_policies[axis] for axis in inverse),
        ),),)

    @classmethod
    def evaluate(cls, node, arguments, context):
        value = cls.value.read(arguments)
        outer_axes = tuple(int(axis) for axis in node.attrs["axes"])
        # VectorType lanes are physical trailing dimensions, not logical
        # tensor axes named by this op.  Preserve them after permuting only the
        # outer tensor rank.
        lane_axes = tuple(range(len(outer_axes), value.ndim))
        return value.permute(*outer_axes, *lane_axes).contiguous()

    @classmethod
    def materialize_numpy(cls, node, arguments, context):
        value = cls.value.read(arguments)
        outer_axes = tuple(int(axis) for axis in node.attrs["axes"])
        lane_axes = tuple(range(len(outer_axes), value.ndim))
        return context.as_contiguous(value.transpose((*outer_axes, *lane_axes)))

    @classmethod
    def cost(cls, node: Node) -> OpCost:
        size = tensor_nbytes(node.type) if isinstance(node.type, TensorType) else None
        return OpCost(bytes_read=size, bytes_written=size, notes=("permute",))


__all__ = ["Permute"]
