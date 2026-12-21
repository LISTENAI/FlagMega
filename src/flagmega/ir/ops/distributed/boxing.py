# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Materialized distributed reshard operation."""

from collections.abc import Mapping, Sequence
from math import prod

from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import DistributedType, IRType, Node, TensorType, TupleType
from flagmega.ir.ops.core import (
    OpCost,
    OpCostFactors,
    OpDefinition,
    attribute_parameter,
    input_parameter,
    op_definition,
    tensor_elements,
)
from flagmega.ir.types.dim_cost import shape_cost_elements
from flagmega.ir.types.distributed_inference import broadcast_ir_type
from flagmega.ir.types.distributed_type import (
    SBPSplit,
    boxing_crossing_chip_axes,
    is_local_shard_subview,
    local_tensor_type,
)
from flagmega.ir.types.local_shard import chip_active_element_bounds
from flagmega.ir.types.type_pattern import is_ir_type


@op_definition(
    "distributed.boxing",
    namespace="distributed",
    functional_name="boxing",
    display_name="Distributed.Boxing",
)
class Boxing(OpDefinition):
    # The destination is explicit, including a plain tensor destination for
    # TensorStore. Broadcast lifting would silently undo that type transition.
    supports_broadcast_lifting = False
    # Reference evaluation represents distributed values by their full logical
    # tensor.  Therefore a boxing edge inside an all-constant island is an
    # identity and is safe to execute while materializing the constant asset.
    const_evaluable = True
    numpy_materializable = True
    value = input_parameter(is_ir_type())
    new_type = attribute_parameter(positional=True)

    @classmethod
    def normalize_attrs(cls, attributes: Mapping[str, object]) -> dict[str, object]:
        attrs = super().normalize_attrs(attributes)
        if not isinstance(attrs["new_type"], IRType):
            raise IRSchemaError("F.distributed.boxing new_type must be an IRType.")
        return attrs

    @classmethod
    def infer_type(cls, inputs: Sequence[Node], attrs: Mapping[str, object]) -> IRType:
        source = cls.value.type_of(inputs)
        target = cls.new_type.read(inputs, attrs)
        if not _same_logical_type(source, target):
            raise IRSchemaError("Distributed.Boxing cannot change the logical tensor type.")
        return target

    @classmethod
    def materialize_numpy(cls, node, arguments, context):
        del node, context
        return cls.value.read(arguments)

    @classmethod
    def cost(cls, node: Node) -> OpCost:
        source = node.metadata.get("source_type")
        return OpCost(communication_bytes=None, notes=("reshard", str(source or "dynamic")))

    @classmethod
    def cost_factors(cls, inputs, attrs, return_type):
        return cls.estimate_cost(cls.value.type_of(inputs), return_type)

    @staticmethod
    def estimate_cost(source, target, *, dim_bindings=None):
        return _boxing_factors(source, target, dim_bindings)


def _boxing_factors(source, target, dim_bindings):
    if source == target:
        return OpCostFactors()
    if not isinstance(source, (TensorType, DistributedType)) or not isinstance(target, (TensorType, DistributedType)):
        return None
    if isinstance(target, DistributedType) and target.partial is not None:
        return None
    if isinstance(target, TensorType) and isinstance(source, DistributedType):
        return _boxing_factors(source, broadcast_ir_type(target, source.placement), dim_bindings)
    source_bounds = _chip_local_byte_bounds(source, dim_bindings)
    target_bytes = chip_local_bytes(target, dim_bindings=dim_bindings)
    if source_bounds is None or target_bytes is None:
        return None
    smallest_source_bytes, source_bytes = source_bounds

    def copy(*, synchronize=False):
        return OpCostFactors(
            chip_aggregate_memory_load_bytes=target_bytes,
            chip_aggregate_memory_store_bytes=target_bytes,
            grid_synchronizations=int(synchronize),
        )

    if isinstance(source, TensorType):
        return copy()

    placement = source.placement
    crossing = boxing_crossing_chip_axes(source, target)
    chip_group = prod(placement.hierarchy[axis] for axis in crossing)
    reduced = () if source.partial is None else source.partial.axes
    if reduced:
        block_fan_in = prod(placement.hierarchy[axis] for axis in reduced if placement.is_physical_block_axis(axis))
        chip_fan_in = prod(placement.hierarchy[axis] for axis in reduced if axis in crossing)
        local = local_tensor_type(target)
        elements = shape_cost_elements(local.shape, dim_bindings)
        if elements is None:
            return None
        size = elements * local.dtype.itemsize
        count = elements * getattr(local.dtype, "lane_count", 1)
        if not crossing:
            return OpCostFactors(
                elementwise_operations=count * (block_fan_in - 1),
                chip_global_memory_load_bytes=size * block_fan_in,
                chip_global_memory_store_bytes=size,
                grid_synchronizations=1,
            )
        target_split_axes = _split_axes(target)
        scatter_axes = tuple(axis for axis in reduced if axis in crossing and axis in target_split_axes)
        scatter = prod(placement.hierarchy[axis] for axis in scatter_axes)
        all_reduce = chip_fan_in // scatter
        remote = ((2 * (all_reduce - 1) * source_bytes) // all_reduce
                  + (scatter - 1) * target_bytes)
        gather = prod(placement.hierarchy[axis] for axis in crossing if axis not in reduced)
        remote += (gather - 1) * target_bytes // gather
        return OpCostFactors(
            elementwise_operations=count * (block_fan_in * chip_fan_in - 1),
            chip_aggregate_memory_load_bytes=source_bytes * block_fan_in,
            chip_aggregate_memory_store_bytes=target_bytes,
            grid_synchronizations=1,
            inter_chip_load_bytes=remote,
            inter_chip_store_bytes=remote,
            inter_chip_synchronizations=1,
        )

    source_split = _split_axes(source)
    target_split = _split_axes(target)
    if not crossing:
        local = (not source_split and source.exclusive is None and source.partial is None
                 and target.exclusive is None
                 and source.placement == target.placement) or is_local_shard_subview(source, target)
        return copy(synchronize=not local)

    if source.exclusive is not None and set(source.exclusive.axes).intersection(crossing):
        receive = send = target_bytes
    elif source_split and not target_split and target.exclusive is None:
        # In a ring all-gather the busiest link sends everything missing on
        # its receiver, which can own fewer active elements than its peers.
        receive = send = target_bytes - smallest_source_bytes
    else:
        receive = (chip_group - 1) * target_bytes // chip_group
        send = (chip_group - 1) * source_bytes // chip_group
    return OpCostFactors(
        chip_aggregate_memory_load_bytes=source_bytes,
        chip_aggregate_memory_store_bytes=target_bytes,
        grid_synchronizations=1,
        inter_chip_load_bytes=receive,
        inter_chip_store_bytes=send,
        inter_chip_synchronizations=1,
    )


def _split_axes(value):
    return {axis for policy in value.axis_policies if isinstance(policy, SBPSplit)
            for axis in policy.hierarchy_axes}


def _chip_local_byte_bounds(value: IRType, dim_bindings) -> tuple[int, int] | None:
    tensor = value.tensor if isinstance(value, DistributedType) else value
    if (dim_bindings is None and isinstance(tensor, TensorType)
            and any(not axis.is_fixed for axis in tensor.shape)):
        return None
    if isinstance(value, DistributedType):
        bounds = chip_active_element_bounds(value, dim_bindings=dim_bindings)
        if bounds is not None:
            smallest, largest = bounds
            itemsize = value.tensor.dtype.itemsize
            return smallest * itemsize, largest * itemsize
    elif isinstance(value, TensorType):
        elements = shape_cost_elements(value.shape, dim_bindings)
        if elements is not None:
            size = elements * value.dtype.itemsize
            return size, size
    return None


def chip_local_bytes(value: IRType, *, dim_bindings=None) -> int | None:
    bounds = _chip_local_byte_bounds(value, dim_bindings)
    return None if bounds is None else bounds[1]


def chip_local_elements(value: IRType) -> int | None:
    if isinstance(value, TensorType):
        return tensor_elements(value)
    if isinstance(value, DistributedType):
        if any(not axis.is_fixed for axis in value.tensor.shape):
            return None
        bounds = chip_active_element_bounds(value)
        if bounds is not None:
            return bounds[1] * getattr(value.tensor.dtype, "lane_count", 1)
    return None


def _same_logical_type(lhs: IRType, rhs: IRType) -> bool:
    if isinstance(lhs, TupleType) or isinstance(rhs, TupleType):
        return (
            isinstance(lhs, TupleType)
            and isinstance(rhs, TupleType)
            and len(lhs.fields) == len(rhs.fields)
            and all(
                _same_logical_type(lhs_field, rhs_field)
                for lhs_field, rhs_field in zip(lhs.fields, rhs.fields, strict=True)
            )
        )
    lhs_tensor = lhs.tensor if isinstance(lhs, DistributedType) else lhs
    rhs_tensor = rhs.tensor if isinstance(rhs, DistributedType) else rhs
    return isinstance(lhs_tensor, TensorType) and lhs_tensor == rhs_tensor


__all__ = ["Boxing"]
