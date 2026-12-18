# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Contiguous feature windows in interleaved head projections."""

from collections.abc import Sequence
from dataclasses import replace

from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import SBP, DistributedType, tensor_type
from flagmega.ir.types.distributed_inference import tensor_of


def normalize_head_window(value):
    if value is None:
        return None
    if (not isinstance(value, Sequence) or len(value) != 2
            or any(type(item) is not int for item in value)
            or value[0] < 0 or value[1] <= 0):
        raise IRSchemaError("Head window requires a nonnegative scalar start and a positive width.")
    return tuple(value)


def head_window_type(value_type, window):
    if window is None:
        return value_type
    value = tensor_of(value_type)
    start, width = window
    tail = value.shape[2:]
    lanes = getattr(value.dtype, "lane_count", 1)
    if (value.rank not in (3, 4) or not all(dim.is_fixed for dim in tail)
            or start % lanes or width % lanes):
        raise IRSchemaError("Head window requires static contiguous feature axes and complete vector lanes.")
    extent = lanes
    for dim in tail:
        extent *= dim.fixed_value
    if start + width > extent:
        raise IRSchemaError("Head window exceeds the projection width.")
    out = tensor_type(value.dtype, (*value.shape[:2], width // lanes))
    if not isinstance(value_type, DistributedType):
        return out
    if any(policy != SBP.broadcast() for policy in value_type.axis_policies[2:]):
        raise IRSchemaError("Head window requires replicated feature axes.")
    return replace(value_type, tensor=out, axis_policies=(*value_type.axis_policies[:2], SBP.broadcast()))


def head_window_view(value, window):
    if window is None:
        return value
    start, width = window
    return value.reshape(*value.shape[:2], -1)[..., start:start + width]
