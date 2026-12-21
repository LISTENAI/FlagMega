# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Static-axis tensor slicing with Python/ONNX index semantics."""

import builtins

from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import SBP, DistributedType, tensor_type
from flagmega.ir.ops.core import (
    OpCost,
    OpDefinition,
    attribute_parameter,
    input_parameter,
    op_definition,
    tensor_nbytes,
)
from flagmega.ir.types.distributed_inference import tensor_of
from flagmega.ir.types.type_pattern import is_tensor


@op_definition("tensors.slice", namespace="tensors", functional_name="slice", display_name="Tensors.Slice")
class Slice(OpDefinition):
    const_evaluable = True
    numpy_materializable = True
    value = input_parameter(is_tensor())
    starts = attribute_parameter()
    ends = attribute_parameter()
    axes = attribute_parameter(default=None)
    steps = attribute_parameter(default=None)

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        for name in ("starts", "ends"):
            items = attrs[name]
            if not isinstance(items, (tuple, list)) or any(
                    item is not None and (isinstance(item, bool) or not isinstance(item, int)) for item in items):
                raise IRSchemaError(f"Slice {name} must be a sequence of integers or None.")
            attrs[name] = tuple(items)
        count = len(attrs["starts"])
        if len(attrs["ends"]) != count:
            raise IRSchemaError("Slice starts/ends must have identical lengths.")
        for name, default in (("axes", tuple(range(count))), ("steps", (1, ) * count)):
            items = default if attrs[name] is None else attrs[name]
            if not isinstance(items, (tuple, list)) or len(items) != count or any(
                    isinstance(item, bool) or not isinstance(item, int) for item in items):
                raise IRSchemaError(f"Slice {name} must contain one integer per range.")
            attrs[name] = tuple(items)
        if any(step == 0 for step in attrs["steps"]):
            raise IRSchemaError("Slice steps must be nonzero.")
        return attrs

    @staticmethod
    def dynamic_last_axes(tensor, attrs):
        return tuple(
            axis % tensor.rank for axis, start, end, step in
            zip(attrs["axes"], attrs["starts"], attrs["ends"], attrs["steps"], strict=True)
            if start == -1 and end is None and step == 1
            and not tensor.shape[axis % tensor.rank].is_fixed
            and (tensor.shape[axis % tensor.rank].minimum or 0) >= 1
        )

    @classmethod
    def ranges(cls, tensor, attrs):
        axes = tuple(axis + tensor.rank if axis < 0 else axis for axis in attrs["axes"])
        if len(set(axes)) != len(axes) or any(not 0 <= axis < tensor.rank for axis in axes):
            raise IRSchemaError("Slice axes must be distinct and within the tensor rank.")
        result = []
        trailing = cls.dynamic_last_axes(tensor, attrs)
        for axis, start, end, step in zip(axes, attrs["starts"], attrs["ends"], attrs["steps"], strict=True):
            extent = tensor.shape[axis]
            if not extent.is_fixed:
                if axis in trailing or start in (None, 0) and end is None and step == 1:
                    continue
                raise IRSchemaError(
                    "Slice requires a static extent on sliced axes; untouched dimensions may be dynamic.")
            result.append((axis, range(*builtins.slice(start, end, step).indices(extent.fixed_value))))
        return tuple(result)

    @classmethod
    def infer_type(cls, inputs, attrs):
        source = cls.value.type_of(inputs)
        value = tensor_of(source)
        shape = list(value.shape)
        ranges = cls.ranges(value, attrs)
        for axis, indices in ranges:
            shape[axis] = len(indices)
        trailing = cls.dynamic_last_axes(value, attrs)
        for axis in trailing:
            shape[axis] = 1
        output = tensor_type(value.dtype, shape)
        if not isinstance(source, DistributedType):
            return output
        if any(source.axis_policies[axis] != SBP.broadcast() for axis in trailing):
            raise IRSchemaError("Slice on a split axis requires explicit resharding.")
        for axis, indices in ranges:
            identity = indices == range(value.shape[axis].fixed_value)
            if not identity and source.axis_policies[axis] != SBP.broadcast():
                raise IRSchemaError("Slice on a split axis requires explicit resharding.")
        return DistributedType(output, source.axis_policies, source.placement, source.partial, source.exclusive)

    @classmethod
    def materialize_numpy(cls, node, arguments, context):
        # Use native views before the final contiguous materialization: slicing
        # an expert bank must not iterate/copy each scalar through Python.
        value = cls.value.read(arguments)
        tensor = tensor_of(context.types[cls.value.read(node.inputs)])
        cls.ranges(tensor, node.attrs)
        slices = [builtins.slice(None)] * value.ndim
        for axis, start, end, step in zip(node.attrs["axes"], node.attrs["starts"], node.attrs["ends"],
                                          node.attrs["steps"], strict=True):
            slices[axis % tensor.rank] = builtins.slice(start, end, step)
        return context.as_contiguous(value[tuple(slices)])

    @classmethod
    def cost(cls, node):
        size = tensor_nbytes(node.type)
        return OpCost(bytes_read=size, bytes_written=size, notes=("static-axis-slice", ))
