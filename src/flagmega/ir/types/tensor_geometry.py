# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Axis normalization and physical lane permutation for tensor layouts."""

from collections.abc import Sequence
from math import prod

from flagmega.errors import IRSchemaError


def normalize_axes(axes: Sequence[int], rank: int) -> tuple[int, ...]:
    normalized: list[int] = []
    for axis in axes:
        value = axis + rank if axis < 0 else axis
        if value < 0 or value >= rank:
            raise IRSchemaError(f"Tensor axis {axis} is out of range for rank {rank}.")
        normalized.append(value)
    return tuple(normalized)


def pack_physical(value, outer_rank: int, lanes: tuple[int, ...], axes: tuple[int, ...], old_lanes=()):
    """Apply the registered physical lane transform."""
    from flagmega.ir.ops.core import get_evaluation_helper

    return get_evaluation_helper("pack_physical")(value, outer_rank, lanes, axes, old_lanes)


def unpack_physical(value, outer_rank: int, lanes: tuple[int, ...], axes: tuple[int, ...]):
    """Apply the registered physical lane transform."""
    from flagmega.ir.ops.core import get_evaluation_helper

    return get_evaluation_helper("unpack_physical")(value, outer_rank, lanes, axes)


def cast_vector_axes(input_lanes, output_lanes, axes, rank):
    axes = normalize_axes(tuple(int(axis) for axis in axes), rank)
    if axes and len(set(axes)) == 1:
        return (axes[0], ) * len(input_lanes), (axes[0], ) * len(output_lanes)
    if len(input_lanes) != len(output_lanes):
        short, long = sorted((tuple(input_lanes), tuple(output_lanes)), key=len)
        prefix = len(short) - 1
        if short[:-1] == long[:prefix] and short[-1] == prod(long[prefix:]):
            if len(axes) == len(short):
                short_axes, long_axes = axes, (*axes[:prefix], *((axes[-1], ) * (len(long) - prefix)))
            elif len(axes) == len(long) and len(set(axes[prefix:])) == 1:
                short_axes, long_axes = (*axes[:prefix], axes[-1]), axes
            else:
                raise IRSchemaError("VectorizedCast packet splitting must preserve logical axes.")
            return (short_axes, long_axes) if len(input_lanes) < len(output_lanes) else (long_axes, short_axes)
    if len(axes) != len(input_lanes) or len(axes) != len(output_lanes):
        raise IRSchemaError("VectorizedCast needs one input/output lane per axis, or one shared logical axis.")
    return axes, axes
