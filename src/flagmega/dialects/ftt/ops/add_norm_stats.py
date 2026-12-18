# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Residual addition and normalization statistics with optional Sum materialization."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import prod

from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import DistributedType, IRType, Node, TensorType, TupleType
from flagmega.ir.ops.core import (
    CostKind,
    OpCost,
    OpCostFactors,
    OpDefinition,
    attribute_parameter,
    input_parameter,
    op_definition,
    tensor_elements,
    tensor_nbytes,
)
from flagmega.ir.ops.nn.norm.norm_common import norm_stats_value, normalize_axis, unpack_default_vector
from flagmega.ir.ops.nn.norm.norm_stats import NormStats
from flagmega.ir.schemas.partial_materialization import can_materialize_sum_partial as can_materialize_sum_partial
from flagmega.ir.types.distributed_inference import tensor_of
from flagmega.ir.types.type_pattern import is_tensor


@op_definition(
    "ftt.add_norm_stats",
    namespace="ftt",
    functional_name="add_norm_stats",
    display_name="FTT.AddNormStats",
)
class AddNormStats(OpDefinition):
    """Add a materialized or Sum-partial input and publish value plus statistics.

    The operation is deliberately target-neutral.  Its first operand may be a
    distributed Sum-partial value; ``addend`` names the desired
    materialized value layout.  Keeping the two results in the graph prevents
    a backend from smuggling normalization statistics through a workspace.
    """

    input = input_parameter(is_tensor())
    addend = input_parameter(is_tensor())
    axis = attribute_parameter()
    use_mean = attribute_parameter()
    inplace_output_parameters = (addend, None)

    @classmethod
    def normalize_attrs(cls, attributes: Mapping[str, object]) -> dict[str, object]:
        attrs = super().normalize_attrs(attributes)
        axis = attrs["axis"]
        if isinstance(axis, bool) or not isinstance(axis, int):
            raise IRSchemaError("AddNormStats axis must be an integer.")
        return {"axis": axis, "use_mean": bool(attrs["use_mean"])}

    @classmethod
    def infer_type(cls, inputs: Sequence[Node], attrs: Mapping[str, object]) -> IRType:
        input_type = cls.input.type_of(inputs)
        output_type = cls.addend.type_of(inputs)
        if tensor_of(input_type) != tensor_of(output_type):
            raise IRSchemaError("AddNormStats input and addend must have the same logical tensor type.")
        if not can_materialize_sum_partial(input_type, output_type):
            raise IRSchemaError(f"AddNormStats cannot materialize {input_type!r} into {output_type!r}.")
        axis = normalize_axis(int(attrs["axis"]), tensor_of(output_type).rank)
        stats_type = NormStats.infer_type(
            (_typed_node("<materialized_value>", output_type), ),
            {"axis": axis, "use_mean": bool(attrs["use_mean"])},
        )
        return TupleType((output_type, stats_type))

    @classmethod
    def evaluate(cls, node, arguments, context):
        value = cls.input.read(arguments) + cls.addend.read(arguments)
        # Dense evaluation observes the logical (already materialized) value;
        # distributed collectives are represented and executed by TIR/runtime.
        value = value.to(dtype=cls.addend.read(arguments).dtype)
        value_type = tensor_of(context.types[cls.addend.read(node.inputs)])
        logical_value = unpack_default_vector(value, value_type)
        return (
            value,
            norm_stats_value(
                logical_value,
                axis=int(node.attrs["axis"]),
                use_mean=bool(node.attrs["use_mean"]),
            ),
        )

    @classmethod
    def cost(cls, node: Node) -> OpCost:
        if not isinstance(node.type, TupleType) or len(node.type.fields) != 2:
            return OpCost(notes=("invalid-add-norm-stats-type", ))
        value = tensor_of(node.type.fields[0])
        stats = tensor_of(node.type.fields[1])
        elements = tensor_elements(value)
        return OpCost(
            flops=None if elements is None else elements * (4 if node.attrs["use_mean"] else 3),
            bytes_read=None if elements is None else 2 * tensor_nbytes(value),
            bytes_written=_sum_optional(tensor_nbytes(value), tensor_nbytes(stats)),
            # Cost(node) deliberately has no access to operand types.  Whether
            # this operation owns a collective is therefore unknown here and
            # is supplied by AutoDistribution/TIR candidate evidence.
            communication_bytes=None,
            synchronizations=None,
            kind=CostKind.ANALYTIC,
            model="flagmega.add-norm-stats/v1",
            notes=("materialize-add-additive-normalization-statistics", ),
        )

    @classmethod
    def cost_factors(
        cls,
        inputs: Sequence[Node],
        attrs: Mapping[str, object],
        return_type: IRType,
    ) -> OpCostFactors | None:
        """Describe partial materialization over the requested output region.

        The input may be Sum-partial, while ``addend`` also names the
        materialized value layout.  A different accumulator/result layout
        means this operation owns the partial reduction and its grid barrier.
        Each output element consumes one accumulator from every partial owner,
        even when the output is reduce-scattered or gathers other split axes.
        Partial additions count scalar lanes and use target arithmetic rates.
        """

        if not isinstance(return_type, TupleType) or len(return_type.fields) != 2:
            return None
        input_type = cls.input.type_of(inputs)
        addend_type = cls.addend.type_of(inputs)
        value_type, stats_type = return_type.fields
        tensors = tuple(_local_cost_tensor(value) for value in (
            input_type,
            addend_type,
            value_type,
            stats_type,
        ))
        if any(not dimension.is_fixed for tensor in tensors for dimension in tensor.shape):
            return None
        _, addend_tensor, value_tensor, stats_tensor = tensors
        value_elements = prod(dimension.fixed_value for dimension in value_tensor.shape)
        fan_in = (prod(input_type.placement.hierarchy[axis] for axis in input_type.partial.axes)
                  if isinstance(input_type, DistributedType) and input_type.partial is not None else 1)
        value_bytes = _fixed_tensor_nbytes(value_tensor)
        return OpCostFactors(
            cpu_cycles=value_elements * (4 if attrs["use_mean"] else 3),
            elementwise_operations=value_elements * getattr(value_tensor.dtype, "lane_count", 1) * (fan_in - 1),
            block_local_memory_load_bytes=(value_bytes * fan_in + value_bytes + _fixed_tensor_nbytes(addend_tensor)),
            block_local_memory_store_bytes=sum(_fixed_tensor_nbytes(tensor) for tensor in (value_tensor, stats_tensor)),
            grid_synchronizations=int(input_type != value_type),
        )


def _typed_node(node_id: str, value_type: IRType) -> Node:
    return Node(node_id, "builtin.var", (), value_type, attrs={"name": node_id})


def _local_cost_tensor(value: IRType) -> TensorType:
    from flagmega.ir.types.distributed_type import local_tensor_type

    return local_tensor_type(value) if isinstance(value, DistributedType) else tensor_of(value)


def _fixed_tensor_nbytes(value: TensorType) -> int:
    return prod(dimension.fixed_value for dimension in value.shape) * value.dtype.itemsize


def _sum_optional(lhs: int | None, rhs: int | None) -> int | None:
    return None if lhs is None or rhs is None else lhs + rhs


__all__ = ["AddNormStats", "can_materialize_sum_partial"]
