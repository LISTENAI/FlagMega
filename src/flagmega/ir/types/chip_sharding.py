# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Chip-level placement and tensor ownership, independent of block geometry."""

from dataclasses import dataclass, replace

from flagmega.ir.core.model import DistributedType, TupleType
from flagmega.ir.types.distributed_type import SBP, SBPSplit, chip_owner_axes


@dataclass(frozen=True)
class ChipShardingSignature:
    mesh: tuple[tuple[str, int], ...] = ()
    policies: tuple[SBP, ...] = ()
    exclusive: tuple[tuple[int, int], ...] = ()
    fields: tuple["ChipShardingSignature", ...] = ()


def chip_sharding_signature(value_type) -> ChipShardingSignature:
    if isinstance(value_type, TupleType):
        return ChipShardingSignature(fields=tuple(chip_sharding_signature(field) for field in value_type.fields))
    if not isinstance(value_type, DistributedType) or not (axes := chip_owner_axes(value_type)):
        return ChipShardingSignature()
    placement = value_type.placement
    chip_axes = {axis: index for index, axis in enumerate(axes)}
    policies = []
    for policy in value_type.axis_policies:
        stages = ()
        if isinstance(policy, SBPSplit):
            stages = tuple(
                replace(stage, hierarchy_axes=projected)
                for stage in policy.stages
                if (projected := tuple(chip_axes[axis] for axis in stage.hierarchy_axes if axis in chip_axes))
            )
        policies.append(SBP.split(*stages) if stages else SBP.broadcast())
    exclusive = value_type.exclusive
    owners = () if exclusive is None else tuple(sorted(
        (chip_axes[axis], coordinate)
        for axis, coordinate in zip(exclusive.axes, exclusive.owner_coordinates or (0,) * len(exclusive.axes),
                                    strict=True)
        if axis in chip_axes
    ))
    return ChipShardingSignature(
        tuple((placement.hierarchy_levels[axis], placement.hierarchy[axis]) for axis in axes),
        tuple(policies),
        owners,
    )
