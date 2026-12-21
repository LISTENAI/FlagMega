# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Representative integer dimensions for cost estimation."""

from collections.abc import Mapping, Sequence
from math import isqrt, prod

from flagmega.ir.types.dim_expr import Dimension, dim_variable_bounds, evaluate_dim, iter_dim_vars


def interval_cost_point(minimum: int, maximum: int) -> int:
    if minimum < 0:
        return (minimum + maximum) // 2
    product = minimum * maximum
    root = isqrt(product)
    return root + (product > root * (root + 1))


def shape_cost_bindings(
    shape: Sequence[Dimension], overrides: Mapping[str, int] | None = None,
) -> dict[str, int]:
    result = {}
    for name, (low, high) in dim_variable_bounds(v for axis in shape for v in iter_dim_vars(axis)).items():
        if overrides is not None and name in overrides:
            result[name] = overrides[name]
        elif low is not None and high is not None:
            result[name] = interval_cost_point(low, high)
        else:
            # A bounded expression can contain an unbounded variable, e.g. x % 8.
            result[name] = low if low is not None else min(high, 1) if high is not None else 1
    return result


def shape_cost_elements(shape: Sequence[Dimension], bindings: Mapping[str, int] | None = None) -> int | None:
    if all(axis.is_fixed for axis in shape):
        return prod(axis.fixed_value for axis in shape)
    if any(axis.minimum is None or axis.maximum is None for axis in shape):
        return None
    point = shape_cost_bindings(shape, bindings)
    return prod(evaluate_dim(axis, point) for axis in shape)
