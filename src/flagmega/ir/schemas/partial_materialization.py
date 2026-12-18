# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Representation proofs for materializing coupled or ordinary partials."""

from dataclasses import replace

from flagmega.ir.core.model import DistributedType, IRType, TupleType
from flagmega.ir.types import DType, VectorType
from flagmega.ir.types.distributed_type import ReduceOp, SBPBroadCast, SBPPartial, SBPSplit


def can_materialize_sum_partial(input_type: IRType, output_type: IRType) -> bool:
    """Whether a Sum-partial value can become ``output_type`` in one combine.

    This is the Python port of the reference ``PackedMatMulNormStatsCombineEvaluator.CanMaterialize``.  It compares
    placement hierarchy policies, not target names or mesh sizes.
    """

    if input_type == output_type:
        return _is_materialized(output_type)
    if not isinstance(input_type, DistributedType) or not isinstance(output_type, DistributedType):
        return False
    if (input_type.tensor != output_type.tensor or input_type.placement != output_type.placement
            or input_type.partial is None or input_type.partial.reduce_op is not ReduceOp.SUM
            or output_type.partial is not None):
        return False
    input_hierarchy = _hierarchy_policies(input_type)
    output_hierarchy = _hierarchy_policies(output_type)
    if input_hierarchy is None or output_hierarchy is None:
        return False
    partial_axes = frozenset(input_type.partial.axes)
    for hierarchy_axis, (source, target) in enumerate(zip(input_hierarchy, output_hierarchy, strict=True)):
        if hierarchy_axis in partial_axes:
            if source is not None:
                return False
            # A reduced axis may remain broadcast or become an output split.
            continue
        if source is None:
            if target is not None:
                return False
        elif target is not None and source != target:
            return False
        # A non-partial split may be gathered to broadcast.
    return True


def _is_materialized(value_type: IRType) -> bool:
    return not isinstance(value_type, DistributedType) or (value_type.partial is None
                                                           and all(not isinstance(policy, SBPPartial)
                                                                   for policy in value_type.axis_policies))


def _hierarchy_policies(value_type: DistributedType) -> tuple[int | None, ...] | None:
    result: list[int | None] = [None] * value_type.placement.rank
    for tensor_axis, policy in enumerate(value_type.axis_policies):
        if isinstance(policy, SBPBroadCast):
            continue
        if not isinstance(policy, SBPSplit):
            return None
        for hierarchy_axis in policy.hierarchy_axes:
            if result[hierarchy_axis] is not None:
                return None
            result[hierarchy_axis] = tensor_axis
    return tuple(result)


def can_materialize_packed_qkv(input_type: IRType, output_type: IRType) -> bool:
    """Match the reference three-field identity or coupled Sum-partial contract."""

    if not isinstance(input_type, TupleType) or not isinstance(output_type, TupleType):
        return False
    if len(input_type.fields) != 3 or len(output_type.fields) != 3:
        return False
    if input_type == output_type:
        return all(_is_materialized(field) for field in input_type.fields)
    input_fields = input_type.fields
    output_fields = output_type.fields
    if not all(isinstance(field, DistributedType) for field in input_fields):
        return False
    if not all(isinstance(field, DistributedType) for field in output_fields):
        return False
    distributed_inputs = tuple(input_fields)
    first_partial = distributed_inputs[0].partial
    if (not isinstance(first_partial, SBPPartial) or first_partial.reduce_op is not ReduceOp.SUM
            or any(field.partial != first_partial for field in distributed_inputs[1:])):
        return False
    return all(
        can_materialize_qkv_field(source, target) for source, target in zip(input_fields, output_fields, strict=True)
    )


def can_materialize_qkv_field(source, target) -> bool:
    """Allow only the declared FP32 accumulator → BF16 result narrowing."""
    if can_materialize_sum_partial(source, target):
        return True
    before, after = source.tensor.dtype, target.tensor.dtype
    if not (isinstance(before, VectorType) and isinstance(after, VectorType) and before.elem_type is DType.FLOAT32
            and after.elem_type is DType.BFLOAT16 and before.lanes == after.lanes):
        return False
    return can_materialize_sum_partial(replace(source, tensor=replace(source.tensor, dtype=after)), target)
