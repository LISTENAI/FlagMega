# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Bind free shape symbols before evaluating derived external extents."""

from math import prod

from flagmega.errors import IRSchemaError, RuntimeContractError
from flagmega.ir import DimVar, VectorType, evaluate_dim
from flagmega.runtime.entries.tensor_abi import _torch


def resolve_runtime_dims(shapes, tensors, bounds):
    """Validate observed tensor metadata and unify every direct DimVar axis."""
    torch = _torch()
    bindings = {}
    bound_shapes = []
    for edge, shape, dtype in shapes:
        name = edge["name"]
        if name not in tensors:
            continue
        tensor = tensors[name]
        lanes = dtype.lanes if isinstance(dtype, VectorType) else ()
        if not isinstance(tensor, torch.Tensor) or tensor.ndim != len(shape) + len(lanes):
            raise RuntimeContractError(f"External tensor {name!r} requires rank {len(shape) + len(lanes)}.")
        bound_shapes.append((edge, shape, tensor, dtype, lanes))
        for size, expression in zip(tensor.shape[:len(shape)], shape, strict=True):
            if isinstance(expression, DimVar):
                previous = bindings.setdefault(expression.symbol, size)
                if previous != size:
                    raise RuntimeContractError(
                        f"Runtime dimension {expression.symbol!r} has conflicting values {previous} and {size}."
                    )
    for symbol, (low, high) in bounds.items():
        if symbol not in bindings:
            raise RuntimeContractError(f"No external tensor axis binds runtime dimension {symbol!r}.")
        value = bindings[symbol]
        if (low is not None and value < low) or (high is not None and value > high) or value > 2**31 - 1:
            raise RuntimeContractError(f"Runtime dimension {symbol!r}={value} is outside [{low}, {high}].")
    for edge, shape, tensor, dtype, lanes in bound_shapes:
        expected = evaluate_external_shape(edge, shape, bindings)
        strides = external_strides(edge["strides"], lanes)
        dtype = dtype.elem_type if lanes else dtype
        expected_shape = (*expected, *lanes)
        elastic_kv = (
            len(expected) == 6
            and len(lanes) == 1
            and len(tensor.shape) == 7
            and 1 <= tensor.shape[0] <= expected[0]
            and tuple(tensor.shape[1:]) == expected_shape[1:]
        )
        if (tuple(tensor.shape) != expected_shape and not elastic_kv) or tensor.dtype != getattr(torch, dtype.value):
            raise RuntimeContractError(
                f"External tensor {edge['name']!r} requires shape {expected_shape} and dtype {dtype.value}."
            )
        if tuple(tensor.stride()) != strides:
            raise RuntimeContractError(f"External tensor {edge['name']!r} requires strides {strides}.")
    return bindings


def evaluate_external_shape(edge, shape, bindings):
    try:
        result = tuple(evaluate_dim(axis, bindings) for axis in shape)
    except (IRSchemaError, ArithmeticError) as error:
        raise RuntimeContractError(f"Cannot evaluate the shape of external tensor {edge['name']!r}.") from error
    if any(size < 0 or (capacity is not None and size > capacity)
           for size, capacity in zip(result, edge["capacity_shape"], strict=True)):
        raise RuntimeContractError(f"External tensor {edge['name']!r} exceeds its compiled capacity.")
    return result


def external_strides(strides, lanes):
    lane_count = prod(lanes)
    lane_strides = tuple(prod(lanes[axis + 1:]) for axis in range(len(lanes)))
    return (*[stride * lane_count for stride in strides], *lane_strides)
