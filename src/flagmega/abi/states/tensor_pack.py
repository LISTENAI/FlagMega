# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Physical lane transforms used by device state containers."""

from collections import defaultdict
from math import prod

from flagmega.errors import IRSchemaError
from flagmega.ir.types.tensor_geometry import normalize_axes


def pack_physical(value, outer_rank: int, lanes: tuple[int, ...], axes: tuple[int, ...], old_lanes=()):
    """Reference physical reshape used by Pack and vectorized evaluators."""

    normalized = normalize_axes(axes, outer_rank)
    by_axis: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for lane_index, (axis, lane) in enumerate(zip(normalized, lanes, strict=False)):
        by_axis[axis].append((lane_index, lane))

    split_shape: list[int] = []
    outer_positions: list[int] = []
    lane_positions: dict[int, int] = {}
    cursor = 0
    for axis in range(outer_rank):
        factors = by_axis.get(axis, ())
        product = prod(lane for _, lane in factors)
        extent = int(value.shape[axis])
        if extent % product:
            raise IRSchemaError(f"Pack physical axis {axis} extent {extent} is not divisible by {product}.")
        split_shape.append(extent // product)
        outer_positions.append(cursor)
        cursor += 1
        for lane_index, lane in factors:
            split_shape.append(lane)
            lane_positions[lane_index] = cursor
            cursor += 1
    old_positions = tuple(range(cursor, cursor + len(old_lanes)))
    split_shape.extend(int(lane) for lane in old_lanes)
    split = value.reshape(tuple(split_shape))
    permutation = (*outer_positions, *(lane_positions[index] for index in range(len(lanes))), *old_positions)
    return split.permute(*permutation).contiguous()


def unpack_physical(value, outer_rank: int, lanes: tuple[int, ...], axes: tuple[int, ...]):
    """Reference physical reshape for a leading subset of vector lanes."""

    normalized = normalize_axes(axes, outer_rank)
    consumed = lanes[:len(normalized)]
    remaining_count = len(lanes) - len(consumed)
    by_axis: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for lane_index, (axis, lane) in enumerate(zip(normalized, consumed, strict=False)):
        by_axis[axis].append((lane_index, lane))

    interleaved: list[int] = []
    for axis in range(outer_rank):
        interleaved.append(axis)
        interleaved.extend(outer_rank + lane_index for lane_index, _ in by_axis.get(axis, ()))
    interleaved.extend(range(outer_rank + len(consumed), outer_rank + len(consumed) + remaining_count))
    split = value.permute(*interleaved).contiguous()
    result_shape: list[int] = []
    for axis in range(outer_rank):
        product = 1
        for _, lane in by_axis.get(axis, ()):
            product *= lane
        result_shape.append(int(value.shape[axis]) * product)
    result_shape.extend(int(lane) for lane in lanes[len(consumed):])
    return split.reshape(tuple(result_shape))
