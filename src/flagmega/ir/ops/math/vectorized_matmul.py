# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Matrix multiplication over independently packed input axes."""

from __future__ import annotations

from math import prod
from typing import Mapping, Sequence

from flagmega.errors import IRSchemaError
from flagmega.ir.distributed_inference import all_broadcast, split_policy, tensor_of
from flagmega.ir.model import DistributedType, IRType, Node, TensorType, tensor_type
from flagmega.ir.ops.core import OpCost, OpDefinition, attribute_parameter, input_parameter, op_definition, tensor_nbytes
from flagmega.ir.ops.tensors.pack import pack_physical
from flagmega.ir.ops.tensors.unpack import unpack_physical
from flagmega.ir.ops.math._matmul_cost import matmul_cost_factors
from flagmega.ir.ops.core import _local_cost_type
from flagmega.ir.type_pattern import is_tensor
from flagmega.ir.types import DType, VectorType
from flagmega.ir.ops.math.matmul import matmul_value, normalize_output_data_type, normalize_reduction_order, validate_reduction_order


@op_definition(
    "math.vectorized_matmul",
    namespace="math",
    functional_name="vectorized_matmul",
    display_name="Math.VectorizedMatMul",
)
class VectorizedMatMul(OpDefinition):
    const_evaluable = True
    lhs = input_parameter(is_tensor())
    rhs = input_parameter(is_tensor())
    lhs_axes = attribute_parameter()
    rhs_axes = attribute_parameter()
    output_axes = attribute_parameter()
    output_lanes = attribute_parameter()
    transpose_a = attribute_parameter(default=False)
    transpose_b = attribute_parameter(default=False)
    output_data_type = attribute_parameter(default=None)
    reduction_order = attribute_parameter(default="relaxed")

    @classmethod
    def normalize_attrs(cls, attributes: Mapping[str, object]) -> dict[str, object]:
        attrs = super().normalize_attrs(attributes)
        for name in ("lhs_axes", "rhs_axes", "output_axes", "output_lanes"):
            value = attrs[name]
            if not isinstance(value, (tuple, list)) or any(isinstance(item, bool) or not isinstance(item, int) for item in value):
                raise IRSchemaError(f"F.math.vectorized_matmul {name} must be an integer sequence.")
            attrs[name] = tuple(value)
        if len(attrs["output_axes"]) != len(attrs["output_lanes"]):
            raise IRSchemaError("VectorizedMatMul output axes and lanes must have equal length.")
        return normalize_output_data_type(normalize_reduction_order(attrs, allow_split_k4=True))

    @classmethod
    def infer_type(cls, inputs: Sequence[Node], attrs: Mapping[str, object]) -> IRType:
        lhs_type, rhs_type = cls.lhs.type_of(inputs), cls.rhs.type_of(inputs)
        lhs, rhs = tensor_of(lhs_type), tensor_of(rhs_type)
        lhs_logical = _logical_type(lhs, tuple(attrs["lhs_axes"]))
        validate_reduction_order(attrs, lhs_logical, 0 if attrs["transpose_a"] else 1)
        rhs_logical = _logical_type(rhs, tuple(attrs["rhs_axes"]))
        lm, lk = (lhs_logical.shape[1], lhs_logical.shape[0]) if attrs["transpose_a"] else lhs_logical.shape
        rk, rn = (rhs_logical.shape[1], rhs_logical.shape[0]) if attrs["transpose_b"] else rhs_logical.shape
        if lk != rk or lhs_logical.dtype != rhs_logical.dtype:
            raise IRSchemaError("VectorizedMatMul logical input types are incompatible.")
        scalar_result = tensor_type(DType(attrs.get("output_data_type") or lhs_logical.dtype), (lm, rn), layout=lhs.layout)
        axes = tuple(int(value) for value in attrs["output_axes"])
        lanes = tuple(int(value) for value in attrs["output_lanes"])
        result = scalar_result
        if lanes:
            shape = list(scalar_result.shape)
            for axis, lane in zip(axes, lanes):
                shape[axis] = shape[axis] // lane
            result = tensor_type(VectorType(scalar_result.dtype, lanes), shape, layout=scalar_result.layout)
        if not isinstance(lhs_type, DistributedType) and not isinstance(rhs_type, DistributedType):
            return result
        from flagmega.ir.distributed_type import SBP

        n_axis = 0 if attrs["transpose_b"] else 1
        if (not isinstance(lhs_type, DistributedType) or not isinstance(rhs_type, DistributedType)
                or lhs_type.placement != rhs_type.placement or not all_broadcast(lhs_type)
                or rhs_type.partial is not None or rhs_type.axis_policies[1 - n_axis] != SBP.broadcast()):
            raise IRSchemaError("VectorizedMatMul distributed inputs require complete, replicated K.")
        n_split = split_policy(rhs_type, n_axis)
        if rhs_type.exclusive is not None or (n_split is None and rhs_type.axis_policies[n_axis] != SBP.broadcast()):
            raise IRSchemaError("VectorizedMatMul requires a broadcast or split RHS N axis with no exclusive owner.")
        if n_split is not None and (
                tuple(attrs["rhs_axes"]) not in ((), (n_axis,)) or axes not in ((), (1,))
                or getattr(rhs.dtype, "lane_count", 1) != prod(lanes)
                or rhs.shape[n_axis] != result.shape[1]):
            raise IRSchemaError("VectorizedMatMul requires compatible packed N output ownership.")
        return DistributedType(result, (SBP.broadcast(), n_split or SBP.broadcast()), lhs_type.placement)

    @classmethod
    def evaluate(cls, node, arguments, context):
        lhs = cls.lhs.read(arguments)
        rhs = cls.rhs.read(arguments)
        lhs_type = tensor_of(context.types[cls.lhs.read(node.inputs)])
        rhs_type = tensor_of(context.types[cls.rhs.read(node.inputs)])
        if isinstance(lhs_type.dtype, VectorType):
            lhs = unpack_physical(lhs, lhs_type.rank, lhs_type.dtype.lanes, tuple(node.attrs["lhs_axes"]))
        if isinstance(rhs_type.dtype, VectorType):
            rhs = unpack_physical(rhs, rhs_type.rank, rhs_type.dtype.lanes, tuple(node.attrs["rhs_axes"]))
        if node.attrs["transpose_a"]:
            lhs = lhs.transpose(-2, -1)
        if node.attrs["transpose_b"]:
            rhs = rhs.transpose(-2, -1)
        result = matmul_value(lhs, rhs, node.attrs.get("output_data_type"), context,
                              reduction_order=node.attrs.get("reduction_order"))
        lanes = tuple(node.attrs["output_lanes"])
        return result if not lanes else pack_physical(result, 2, lanes, tuple(node.attrs["output_axes"]))

    @classmethod
    def cost_factors(cls, inputs, attrs, return_type):
        lhs_type, rhs_type = (value.type for value in inputs)
        lhs = _logical_type(_local_cost_type(lhs_type), tuple(attrs["lhs_axes"]))
        out = _logical_type(_local_cost_type(return_type), tuple(attrs["output_axes"]))
        m, n = (dimension.value for dimension in out.shape)
        k = lhs.shape[0 if attrs.get("transpose_a") else 1].value
        if None in (m, n, k):
            return None
        return matmul_cost_factors(
            lhs_type=lhs_type, weight_types=(rhs_type,), scale_types=(), output_type=return_type,
            m=m, n=n, k=k, is_fp32_strict=lhs.dtype == DType.FLOAT32,
        )

    @classmethod
    def cost(cls, node: Node) -> OpCost:
        output_type = tensor_of(node.type)
        return OpCost(flops=None, bytes_read=None, bytes_written=tensor_nbytes(output_type), notes=("vectorized-matmul",))


def _logical_type(value: TensorType, axes: tuple[int, ...]) -> TensorType:
    if not isinstance(value.dtype, VectorType):
        if axes:
            raise IRSchemaError("Scalar VectorizedMatMul input cannot declare vectorized axes.")
        return value
    if len(axes) != len(value.dtype.lanes):
        raise IRSchemaError("VectorizedMatMul axes must describe every input vector lane.")
    shape = list(value.shape)
    for axis, lane in zip(axes, value.dtype.lanes):
        shape[axis] = shape[axis] * lane
    return tensor_type(value.dtype.elem_type, shape, layout=value.layout)


__all__ = ["VectorizedMatMul"]
