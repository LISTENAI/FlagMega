# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Sound 2-component symbolic affine workspace allocation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import gcd, prod

from flagmega.ir.bufferization.descriptor import BufferDescriptor
from flagmega.ir.bufferization.memory import MemorySpace
from flagmega.ir.bufferization.memory_pool import AffinePoolSize
from flagmega.ir.bufferization.physical_buffer import AffinePlacement
from flagmega.ir.types.dim_expr import DimConst, Dimension, DimExpr, DimVar, iter_dim_vars
from flagmega.ir.types.distributed_storage import DistributedBufferStorageKind
from flagmega.ir.types.distributed_type import block_owner_count, local_shape, placement_owner_count
from flagmega.passes.tir.bufferize.allocation import AllocationResult, BufferLifetime


@dataclass(frozen=True)
class AffineSizeSpec:
    """Upper bound ``fixed_bytes + linear_bytes * S`` on ``[lower_bound, upper_bound]``."""

    symbol: str | None
    lower_bound: int | None
    upper_bound: int | None
    fixed_bytes: int
    linear_bytes: int


def _lcm(lhs: int, rhs: int) -> int:
    return lhs // gcd(lhs, rhs) * rhs


def _rational_affine_upper_bound(
    dimension: Dimension,
    symbol: str,
) -> tuple[int, int, int] | None:
    """Return ``(num_c, num_a, den)`` with ``dimension(T) <= (num_c + num_a * T) / den``."""
    expr = dimension.simplify()
    if isinstance(expr, DimConst):
        return (expr.fixed, 0, 1) if expr.fixed >= 0 else None
    if isinstance(expr, DimVar):
        return (0, 1, 1) if expr.symbol == symbol else None
    if not isinstance(expr, DimExpr):
        return None
    if expr.op == "add":
        num_c, num_a, den = 0, 0, 1
        for operand in expr.operands:
            part = _rational_affine_upper_bound(operand, symbol)
            if part is None:
                return None
            oc, oa, oden = part
            common = _lcm(den, oden)
            num_c = num_c * (common // den) + oc * (common // oden)
            num_a = num_a * (common // den) + oa * (common // oden)
            den = common
        return (num_c, num_a, den) if num_c >= 0 and num_a >= 0 else None
    if expr.op == "mul":
        scale = 1
        dynamic_part = None
        for operand in expr.operands:
            if operand.is_fixed:
                if operand.fixed_value < 0:
                    return None
                scale *= operand.fixed_value
            elif dynamic_part is None:
                dynamic_part = _rational_affine_upper_bound(operand, symbol)
                if dynamic_part is None:
                    return None
            else:
                return None
        if dynamic_part is None:
            return (scale, 0, 1)
        return (dynamic_part[0] * scale, dynamic_part[1] * scale, dynamic_part[2])
    if expr.op in {"floor_div", "ceil_div"} and len(expr.operands) == 2:
        lhs, rhs = expr.operands
        if not rhs.is_fixed or rhs.fixed_value <= 0:
            return None
        part = _rational_affine_upper_bound(lhs, symbol)
        if part is None:
            return None
        divisor = rhs.fixed_value
        num_c, num_a, den = part
        if expr.op == "ceil_div":
            num_c += (divisor - 1) * den
        return (num_c, num_a, den * divisor)
    return None


def descriptor_affine_size(descriptor: BufferDescriptor) -> AffineSizeSpec:
    """Compute a sound affine byte-size bound for one workspace buffer descriptor."""
    max_bytes = descriptor.physical_access_span.nbytes
    fixed_fallback = AffineSizeSpec(None, None, None, max_bytes, 0)
    if max_bytes == 0:
        return fixed_fallback
    if not descriptor.mem_span.start.is_fixed or descriptor.mem_span.start.fixed_value != 0:
        return fixed_fallback
    if descriptor.owner_stride_bytes is not None:
        return fixed_fallback

    shape = descriptor.logical_shape
    owner_count = 1
    if descriptor.distributed_type is not None:
        if not descriptor.distributed_storage_kind.exposes_logical_coordinates:
            storage_type = descriptor.storage_distributed_type
            assert storage_type is not None
            shape = local_shape(storage_type)
            if descriptor.distributed_storage_kind is DistributedBufferStorageKind.COMPACT_PER_OWNER:
                owner_count = placement_owner_count(storage_type)
            elif descriptor.distributed_storage_kind is DistributedBufferStorageKind.COMPACT_PER_CHIP:
                owner_count = block_owner_count(storage_type)
        elif shape is None:
            shape = descriptor.distributed_type.tensor.shape
    if shape is None or not shape:
        return fixed_fallback

    variables = tuple(
        variable
        for axis in shape
        for variable in iter_dim_vars(axis)
    )
    if not variables:
        return fixed_fallback
    symbols = {variable.symbol for variable in variables}
    if len(symbols) != 1:
        return fixed_fallback
    symbol = next(iter(symbols))
    lowers = {variable.minimum for variable in variables}
    uppers = {variable.maximum for variable in variables}
    if len(lowers) != 1 or len(uppers) != 1:
        return fixed_fallback
    lower, upper = lowers.pop(), uppers.pop()
    if lower is None or upper is None or lower < 0 or lower >= upper:
        return fixed_fallback
    # Require all inner axes to be fixed so dense row-major strides stay constant.
    if any(not axis.is_fixed for axis in shape[1:]):
        return fixed_fallback
    rational = _rational_affine_upper_bound(shape[0], symbol)
    if rational is None:
        return fixed_fallback
    num_c, num_a, den = rational
    if num_a <= 0:
        return fixed_fallback
    unit_bytes = prod((axis.fixed_value for axis in shape[1:]), start=1) * descriptor.dtype.itemsize * owner_count
    fixed_bytes = (num_c * unit_bytes + den - 1) // den
    linear_bytes = (num_a * unit_bytes + den - 1) // den
    if fixed_bytes + linear_bytes * upper < max_bytes:
        return fixed_fallback
    return AffineSizeSpec(symbol, lower, upper, fixed_bytes, linear_bytes)


def combine_affine_sizes(specs: Sequence[AffineSizeSpec], fallback_nbytes: int) -> AffineSizeSpec:
    """Return a single affine upper bound dominating every alias descriptor."""
    dynamic = [spec for spec in specs if spec.symbol is not None and spec.linear_bytes > 0]
    if not dynamic:
        return AffineSizeSpec(None, None, None, fallback_nbytes, 0)
    symbols = {spec.symbol for spec in dynamic}
    uppers = {spec.upper_bound for spec in dynamic}
    if len(symbols) != 1 or len(uppers) != 1:
        return AffineSizeSpec(None, None, None, fallback_nbytes, 0)
    symbol = symbols.pop()
    upper = uppers.pop()
    lower = min(spec.lower_bound for spec in dynamic if spec.lower_bound is not None)
    fixed_bytes = max(spec.fixed_bytes for spec in specs)
    linear_bytes = max(spec.linear_bytes for spec in specs)
    if fixed_bytes + linear_bytes * upper < fallback_nbytes:
        return AffineSizeSpec(None, None, None, fallback_nbytes, 0)
    return AffineSizeSpec(symbol, lower, upper, fixed_bytes, linear_bytes)


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def _filter_preferences(
    preferences: Sequence[tuple[str, str]],
    active_ids: set[str],
) -> tuple[tuple[str, str], ...]:
    return tuple(pair for pair in preferences if pair[0] in active_ids and pair[1] in active_ids)


def allocate_affine_pool(
    lifetimes: Sequence[BufferLifetime],
    affine_specs: Mapping[str, AffineSizeSpec],
    space: MemorySpace,
    allocator,
    *,
    avoid_reuse: Sequence[tuple[str, str]] = (),
    bytes_budget: int = 0,
) -> tuple[AffinePoolSize, dict[str, AffinePlacement], AllocationResult] | None:
    """Pack fixed, pure-linear, and mixed affine lifetimes with 2-component dominance.

    Every allocation ``i`` receives ``[o_i + k_i*T, (o_i+c_i) + (k_i+a_i)*T)`` with
    ``o_i, k_i`` aligned to ``alignment_i``. Any two time-overlapping allocations
    satisfy ``(o_i+c_i <= o_j and k_i+a_i <= k_j)`` or the symmetric relation,
    which proves non-overlap for every ``T >= 0``.
    """
    if not lifetimes:
        return None
    dynamic_specs = [
        spec
        for lifetime in lifetimes
        if (spec := affine_specs.get(lifetime.id)) is not None
        and spec.symbol is not None
        and spec.linear_bytes > 0
    ]
    if not dynamic_specs:
        return None
    symbols = {spec.symbol for spec in dynamic_specs}
    uppers = {spec.upper_bound for spec in dynamic_specs}
    if len(symbols) != 1 or len(uppers) != 1:
        return None
    symbol = symbols.pop()
    upper = uppers.pop()
    lower = min(spec.lower_bound for spec in dynamic_specs if spec.lower_bound is not None)
    assert symbol is not None and lower is not None and upper is not None

    fixed_items: list[BufferLifetime] = []
    dynamic_items: list[BufferLifetime] = []
    specs_by_id: dict[str, tuple[int, int]] = {}

    for lifetime in lifetimes:
        spec = affine_specs.get(lifetime.id)
        if spec is None or spec.symbol != symbol or spec.linear_bytes == 0:
            c, a = lifetime.nbytes, 0
        else:
            c, a = spec.fixed_bytes, spec.linear_bytes
        specs_by_id[lifetime.id] = (c, a)
        if a == 0:
            fixed_items.append(
                BufferLifetime(
                    lifetime.id, c, lifetime.alignment, lifetime.live_start, lifetime.live_end, lifetime.role,
                )
            )
        else:
            dynamic_items.append(
                BufferLifetime(
                    lifetime.id, a, lifetime.alignment, lifetime.live_start, lifetime.live_end, lifetime.role,
                )
            )

    fixed_offsets: dict[str, int] = {}
    fixed_height = 0
    fixed_result: AllocationResult | None = None
    if fixed_items:
        fixed_ids = {item.id for item in fixed_items}
        fixed_result = allocator.allocate(
            tuple(fixed_items),
            space,
            avoid_reuse=_filter_preferences(avoid_reuse, fixed_ids),
            bytes_budget=bytes_budget,
        )
        fixed_offsets = dict(fixed_result.offsets)
        fixed_height = space.allocation_bytes(fixed_result.pool_bytes)

    linear_strides: dict[str, int] = {}
    linear_result: AllocationResult | None = None
    if dynamic_items:
        dynamic_ids = {item.id for item in dynamic_items}
        linear_result = allocator.allocate(
            tuple(dynamic_items),
            space,
            avoid_reuse=_filter_preferences(avoid_reuse, dynamic_ids),
            bytes_budget=0,
        )
        linear_strides = dict(linear_result.offsets)

    placed: list[tuple[BufferLifetime, int, int, int, int]] = []
    placements: dict[str, AffinePlacement] = {}
    for item in fixed_items:
        o = fixed_offsets[item.id]
        c = item.nbytes
        placed.append((item, o, 0, c, 0))
        placements[item.id] = AffinePlacement(symbol, o, 0, c, 0)

    # Propagate fixed base offsets o_i in topological order of linear stride k_i.
    # For any time-overlapping pair (j, i) in dynamic_items with k_j + a_j <= k_i,
    # enforcing o_i >= o_j + c_j proves 2-component dominance for all T >= 0
    # while letting mixed callee frames reuse linear strides with non-overlapping
    # pure-linear buffers.
    avoid = {frozenset(pair) for pair in avoid_reuse}
    reused_fixed_storage = False
    dynamic_placed: list[tuple[BufferLifetime, int, int, int, int]] = []
    for item in sorted(dynamic_items, key=lambda entry: (linear_strides[entry.id], entry.live_start, entry.id)):
        k = linear_strides[item.id]
        c, a = specs_by_id[item.id]
        o_floor = max((
            fixed_offsets[other.id] + other.nbytes
            for other in fixed_items
            if (other.live_start <= item.live_end and item.live_start <= other.live_end)
            or frozenset((other.id, item.id)) in avoid
        ), default=0)
        reused_fixed_storage |= o_floor < fixed_height
        for other, oo, ok, oc, oa in dynamic_placed:
            if other.live_start <= item.live_end and item.live_start <= other.live_end and ok + oa <= k:
                o_floor = max(o_floor, oo + oc)
        o = _align_up(o_floor, item.alignment)
        entry = (item, o, k, c, a)
        dynamic_placed.append(entry)
        placed.append(entry)
        placements[item.id] = AffinePlacement(symbol, o, k, c, a)

    pool_fixed = space.allocation_bytes(max((o + c for _, o, _, c, _ in placed), default=0))
    pool_linear = space.allocation_bytes(max((k + a for _, _, k, _, a in placed), default=0))
    if pool_linear <= 0:
        return None
    terms: tuple[tuple[int, int], ...] = ()
    if reused_fixed_storage:
        candidates = {
            (space.allocation_bytes(o + c), space.allocation_bytes(k + a))
            for _, o, k, c, a in placed
        }
        # In descending stride order, a previously retained term with at
        # least as large an intercept dominates this one for every T >= 0.
        retained = []
        highest_base = -1
        for base, stride in sorted(candidates, key=lambda term: (term[1], term[0]), reverse=True):
            if base > highest_base:
                retained.append((base, stride))
                highest_base = base
        terms = tuple(retained)
        low = max(base + stride * lower for base, stride in terms)
        high = max(base + stride * upper for base, stride in terms)
        # The maximum of affine terms is convex. The secant bounds it
        # on the full interval. Round the slope down while anchoring at
        # the upper endpoint, preserving the concrete frame size.
        pool_linear = (high - low) // (upper - lower)
        pool_fixed = high - pool_linear * upper

    pool_max = pool_fixed + pool_linear * upper
    if pool_max > space.maximum_bytes:
        return None

    pool_affine = AffinePoolSize(symbol, lower, upper, pool_fixed, pool_linear, terms)
    concrete_offsets = tuple(
        (lifetime.id, placements[lifetime.id].start_at(upper))
        for lifetime in lifetimes
    )
    status = (
        linear_result.status if linear_result is not None
        else fixed_result.status if fixed_result is not None
        else "feasible"
    )
    objectives = (
        linear_result.objectives if linear_result is not None
        else fixed_result.objectives if fixed_result is not None
        else ()
    )
    return pool_affine, placements, AllocationResult(concrete_offsets, pool_max, status, objectives)


__all__ = [
    "AffineSizeSpec",
    "allocate_affine_pool",
    "combine_affine_sizes",
    "descriptor_affine_size",
]
