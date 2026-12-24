# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Emit structured local-shard accesses for Triton package renderers.

This is the renderer-side equivalent of PyFTT's canonical access
rewriter. Kernel algorithms are written over dense local coordinates. The
buffer ABI decides whether those coordinates address a compact owner slice or
must first be mapped into canonical-global storage.
"""

from __future__ import annotations

import ast
import operator
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from flagmega.abi.package.dim_format import _TRITON_SCALAR_TYPES, emit_triton_scalar_type
from flagmega.errors import CodegenError

_INTEGER_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}


@dataclass(frozen=True)
class _IndexDomain:
    bounds: Mapping[str, int]
    truncating: bool


def _integer(node: ast.expr) -> int | None:
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    return None


def _scaled(node: ast.expr, coefficient: int) -> ast.expr:
    if coefficient == 0:
        return ast.Constant(0)
    if (value := _integer(node)) is not None:
        return ast.Constant(value * coefficient)
    if coefficient == 1:
        return node
    return ast.BinOp(node, ast.Mult(), ast.Constant(coefficient))


def _affine_terms(node: ast.expr, coefficient: int = 1):
    """Yield integer multiples of atoms without going inside opaque nodes."""
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        yield from _affine_terms(node.operand, -coefficient)
    elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
        yield from _affine_terms(node.left, coefficient)
        yield from _affine_terms(node.right, -coefficient if isinstance(node.op, ast.Sub) else coefficient)
    elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        left, right = _integer(node.left), _integer(node.right)
        if left is not None:
            yield from _affine_terms(node.right, coefficient * left)
        elif right is not None:
            yield from _affine_terms(node.left, coefficient * right)
        else:
            yield node, coefficient
    elif (value := _integer(node)) is not None:
        yield ast.Constant(1), coefficient * value
    else:
        yield node, coefficient


def _sum_terms(terms) -> ast.expr:
    result = None
    for node, coefficient in terms:
        if coefficient == 0:
            continue
        if result is None:
            result = _scaled(node, coefficient)
        else:
            result = ast.BinOp(result, ast.Sub() if coefficient < 0 else ast.Add(),
                               _scaled(node, abs(coefficient)))
    return ast.Constant(0) if result is None else result


def _recompose(terms, domain: _IndexDomain) -> ast.expr:
    # A mixed-radix digit and its lower remainder become a single term.
    # Rescan after a match so consecutive digits can recompose in turn.
    terms = list(terms)
    while True:
        remainders = {(ast.dump(node.left), _integer(node.right), coefficient): i
                      for i, (node, coefficient) in enumerate(terms)
                      if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod) and coefficient}
        for i, (quotient, coefficient) in enumerate(terms):
            if not coefficient or not isinstance(quotient, ast.BinOp):
                continue
            radix = None
            if isinstance(quotient.op, ast.Mod):
                radix, quotient = _integer(quotient.right), quotient.left
                if radix is None or radix <= 0 or not isinstance(quotient, ast.BinOp):
                    continue
            divisor = _integer(quotient.right)
            if not isinstance(quotient.op, ast.FloorDiv) or divisor is None or divisor <= 0:
                continue
            scale, remainder = divmod(coefficient, divisor)
            j = remainders.get((ast.dump(quotient.left), divisor, scale))
            if remainder or j is None or i == j:
                continue
            value = quotient.left
            if radix is not None:
                value = _simplify_division(value, ast.Mod(), radix * divisor, domain)
            terms[i] = value, scale
            terms[j] = terms[j][0], 0
            break
        else:
            return _sum_terms(terms)


def _interval(node: ast.expr, domain: _IndexDomain) -> tuple[int, int] | None:
    if (value := _integer(node)) is not None:
        return value, value
    if isinstance(node, ast.Name) and domain.bounds.get(node.id, 0) > 0:
        return 0, domain.bounds[node.id] - 1
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        interval = _interval(node.operand, domain)
        return None if interval is None else (-interval[1], -interval[0])
    if not isinstance(node, ast.BinOp):
        return None
    divisor = _integer(node.right)
    lhs = _interval(node.left, domain)
    if isinstance(node.op, ast.Mod) and divisor is not None and divisor > 0:
        if domain.truncating and (lhs is None or lhs[0] < 0):
            return 1 - divisor, divisor - 1
        if lhs is not None and lhs[0] // divisor == lhs[1] // divisor:
            return lhs[0] % divisor, lhs[1] % divisor
        return 0, divisor - 1
    if isinstance(node.op, ast.FloorDiv) and divisor is not None and divisor > 0 and lhs is not None:
        if domain.truncating and lhs[0] < 0:
            return None
        return lhs[0] // divisor, lhs[1] // divisor
    rhs = _interval(node.right, domain)
    if lhs is None or rhs is None:
        return None
    if isinstance(node.op, ast.Add):
        return lhs[0] + rhs[0], lhs[1] + rhs[1]
    if isinstance(node.op, ast.Sub):
        return lhs[0] - rhs[1], lhs[1] - rhs[0]
    if isinstance(node.op, ast.Mult) and (_integer(node.left) is not None or divisor is not None):
        ends = lhs[0] * rhs[0], lhs[1] * rhs[1]
        return min(ends), max(ends)
    return None


def _simplify_division(node: ast.expr, op: ast.operator, divisor: int, domain: _IndexDomain) -> ast.expr:
    division = isinstance(op, ast.FloorDiv)
    if divisor == 1:
        return node if division else ast.Constant(0)
    if isinstance(node, ast.BinOp) and (inner := _integer(node.right)) is not None and inner > 0:
        if division and isinstance(node.op, ast.FloorDiv):
            return _simplify_division(node.left, op, inner * divisor, domain)
        if isinstance(node.op, ast.Mod):
            if divisor >= inner:
                return ast.Constant(0) if division else node
            if inner % divisor == 0:
                if division:
                    quotient = _simplify_division(node.left, op, divisor, domain)
                    return _simplify_division(quotient, ast.Mod(), inner // divisor, domain)
                return _simplify_division(node.left, op, divisor, domain)

    terms = list(_affine_terms(node))
    quotient_terms, remainder_terms = [], []
    for atom, coefficient in terms:
        if coefficient % divisor == 0:
            quotient_terms.append((atom, coefficient // divisor))
        else:
            remainder_terms.append((atom, coefficient))
    interval = _interval(node, domain)
    remainder_node = _sum_terms(remainder_terms)
    # Triton signed tensor operators truncate toward zero. Translating a
    # quotient or remainder across zero is valid only for Euclidean division.
    remainder_range = _interval(remainder_node, domain) if domain.truncating and quotient_terms else None
    if quotient_terms and (not domain.truncating or not remainder_terms or (
        interval is not None and interval[0] >= 0 and remainder_range is not None and remainder_range[0] >= 0
    )):
        remainder = (_simplify_division(remainder_node, op, divisor, domain)
                     if remainder_terms else ast.Constant(0))
        return _sum_terms((*quotient_terms, *_affine_terms(remainder))) if division else remainder

    if (interval is not None and (not domain.truncating or interval[0] >= 0)
            and interval[0] // divisor == interval[1] // divisor):
        quotient = interval[0] // divisor
        if division:
            return ast.Constant(quotient)
        return _sum_terms((*terms, (ast.Constant(1), -quotient * divisor)))
    return ast.BinOp(node, op, ast.Constant(divisor))


def _simplify_index(node: ast.expr, domain: _IndexDomain) -> ast.expr:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return _sum_terms(_affine_terms(_simplify_index(node.operand, domain), -1))
    if not isinstance(node, ast.BinOp) or type(node.op) not in _INTEGER_OPERATORS:
        return node
    lhs, rhs = _simplify_index(node.left, domain), _simplify_index(node.right, domain)
    left, right = _integer(lhs), _integer(rhs)
    division = isinstance(node.op, (ast.FloorDiv, ast.Mod))
    if left is not None and right is not None and (right != 0 or not division):
        if (domain.truncating and division and (left < 0 or right < 0)
                and any(isinstance(child, (ast.Name, ast.Call, ast.Subscript, ast.Attribute))
                        for child in ast.walk(node))):
            # A canceled tensor expression cannot switch to constexpr Python
            # division if the quotient or remainder can change sign.
            return node
        return ast.Constant(_INTEGER_OPERATORS[type(node.op)](left, right))
    if isinstance(node.op, (ast.FloorDiv, ast.Mod)) and right is not None and right > 0:
        return _simplify_division(lhs, node.op, right, domain)
    expr = ast.BinOp(lhs, node.op, rhs)
    if isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)):
        return _recompose(_affine_terms(expr), domain)
    return expr


def simplify_affine_index(
    expression: str, *, bounded_vars: Mapping[str, int] | None = None, _truncating: bool = False,
) -> str:
    """Simplify an integer index on the domain 0 <= variable < bound."""
    node = ast.parse(expression.strip(), mode="eval").body
    return ast.unparse(_simplify_index(node, _IndexDomain(bounded_vars or {}, _truncating)))


def simplify_active_predicate(
    predicate: str, *, bounded_vars: Mapping[str, int] | None = None, _truncating: bool = False,
) -> str:
    """Drop proven comparisons from a conjunction of Triton masks."""
    domain = _IndexDomain(bounded_vars or {}, _truncating)

    def simplify(node):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitAnd):
            left, right = simplify(node.left), simplify(node.right)
            if isinstance(left, ast.Constant) and left.value is True:
                return right
            if isinstance(right, ast.Constant) and right.value is True:
                return left
            return ast.BinOp(left, node.op, right)
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], ast.Lt):
            left = _simplify_index(node.left, domain)
            right = _simplify_index(node.comparators[0], domain)
            lhs, rhs = _interval(left, domain), _interval(right, domain)
            if lhs is not None and rhs is not None and lhs[1] < rhs[0]:
                return ast.Constant(True)
            return ast.Compare(left, node.ops, [right])
        return node

    return ast.unparse(simplify(ast.parse(predicate.strip(), mode="eval").body))


def _emit_offset(terms: list[str], bounds: Mapping[str, int] | None) -> str:
    raw = " + ".join(terms) or "0"
    if bounds is not None:
        return simplify_affine_index(raw, bounded_vars=bounds, _truncating=True)
    return raw


def emit_buffer_pointer(
    abi: Mapping[str, object],
    argument: str,
    *,
    owner_index: str = "shard_index",
) -> str:
    """Return a typed scalar pointer for one local-buffer ABI binding."""

    pointer = emit_storage_pointer(abi, argument)
    return emit_owner_base(abi, pointer, owner_index=owner_index)


def emit_storage_pointer(
    abi: Mapping[str, object],
    argument: str,
) -> str:
    """Return the allocation/component-table base before owner selection."""

    storage = str(abi.get("storage"))
    if storage == "scalar":
        raise CodegenError("Compile-time/runtime scalar values are not buffer pointers.")
    if storage in {"rdata", "workspace"} or bool(abi.get("pooled", False)):
        scalar_dtype = _TRITON_SCALAR_TYPES.get(str(abi.get("scalar_dtype")))
        if scalar_dtype is None:
            raise CodegenError(
                "Triton pooled storage cannot cast scalar dtype "
                f"{abi.get('scalar_dtype')!r}."
            )
        itemsize = int(abi["scalar_itemsize"])
        byte_offset = int(abi["pool_byte_offset"])
        linear = abi.get("pool_byte_offset_linear")
        linear_stride = 0 if linear is None else int(linear["stride_bytes"])
        scope_stride = int(abi.get("pool_scope_stride_bytes", 0))
        scope_index = abi.get("pool_scope_index")
        if itemsize <= 0 or byte_offset % itemsize or scope_stride % itemsize or linear_stride % itemsize:
            raise CodegenError(
                f"Pooled buffer offset/stride {byte_offset}/{scope_stride}/{linear_stride} is not aligned to "
                f"{itemsize}-byte {abi.get('scalar_dtype')} elements."
            )
        typed_root = abi.get("listenai_typed_pool_argument")
        if typed_root is not None:
            if not isinstance(typed_root, str) or not typed_root.isidentifier():
                raise CodegenError("ListenAI typed pool pointer root is invalid.")
            pointer = typed_root
        else:
            base = f"{argument}.to(tl.int64)" if abi.get("address_cast") else argument
            pointer = f"{base}.to(tl.pointer_type({scalar_dtype}))"
        terms = []
        if scope_stride:
            if not isinstance(scope_index, str) or not scope_index:
                raise CodegenError("Replicated pooled storage has no scope index.")
            terms.append(f"({scope_index}) * {scope_stride // itemsize}")
        if byte_offset:
            terms.append(str(byte_offset // itemsize))
        if linear_stride:
            terms.append(f"tl.cast(dim_{linear['symbol']}, tl.int64) * {linear_stride // itemsize}")
        if terms:
            pointer = f"({pointer} + {' + '.join(terms)})"
    else:
        pointer = str(argument)
        # External aliases also carry a byte offset. Most representation
        # views have zero offset, but a reference subspan need not start at
        # its parent's base pointer.
        offset = int(abi.get("pool_byte_offset", 0))
        if offset:
            itemsize = int(abi["scalar_itemsize"])
            if itemsize <= 0 or offset % itemsize:
                raise CodegenError("External view byte offset is not scalar aligned.")
            pointer = f"({pointer} + {offset // itemsize})"
    if "view_byte_offset" in abi:
        expression = abi.get("view_byte_offset_expression")
        if not isinstance(expression, str):
            raise CodegenError("Runtime-indexed view has no bound byte-offset expression.")
        pointer = f"({pointer} + (({expression}) // {int(abi['scalar_itemsize'])}))"
    return pointer


def emit_remote_storage_pointer(
    abi: Mapping[str, object],
    *,
    peer: str,
    device_context: str = "device_dptr",
    window_byte_offset: str | None = None,
) -> str:
    """Return a peer chip's base pointer for one pooled buffer ABI.

    Every chip owns a private instance of the pool at the same offsets, so the
    peer's copy of this buffer is addressed by the identical element offset
    inside the symmetric window. ``window_byte_offset`` supplies the complete
    displacement when the buffer belongs to a function-relative pool frame;
    ``pool_byte_offset`` alone is relative to that frame, not the window.
    Only the pool itself is registered with
    FlagCX, so a buffer whose base depends on local state (a per-block
    replication scope or a runtime-indexed view) has no peer-side equivalent.
    """

    storage = str(abi.get("storage"))
    if storage not in {"rdata", "workspace"} and not bool(abi.get("pooled", False)):
        raise CodegenError(
            f"Remote reads require pooled storage registered as the device "
            f"window, got storage {storage!r}."
        )
    scalar_dtype = _TRITON_SCALAR_TYPES.get(str(abi.get("scalar_dtype")))
    if scalar_dtype is None:
        raise CodegenError(
            "Triton remote storage cannot cast scalar dtype "
            f"{abi.get('scalar_dtype')!r}."
        )
    itemsize = int(abi["scalar_itemsize"])
    byte_offset = int(abi["pool_byte_offset"])
    if itemsize <= 0 or byte_offset % itemsize:
        raise CodegenError(
            f"Pooled buffer offset {byte_offset} is not aligned to "
            f"{itemsize}-byte {abi.get('scalar_dtype')} elements."
        )
    if int(abi.get("pool_scope_stride_bytes") or 0):
        raise CodegenError(
            "A per-scope replicated pool has no single peer-side instance; "
            "remote reads require a chip-scoped pool."
        )
    if "view_byte_offset" in abi or "pool_byte_offset_linear" in abi:
        raise CodegenError(
            "A runtime-indexed view offset is local state; remote reads "
            "require a statically addressed pool buffer."
        )
    offset = (str(byte_offset // itemsize) if window_byte_offset is None else
              f"({window_byte_offset}) // {itemsize}")
    return (
        f'tle.remote({device_context}, space="device", dtype={scalar_dtype}, '
        f"shard_id={peer}, offset={offset})"
    )


def emit_scalar_immediate(
    abi: Mapping[str, object],
    value: str,
) -> str:
    """Materialize a scalar constant as a runtime rank-zero SSA value.

    A Python literal crossing a reusable Triton function boundary becomes a
    ``constexpr`` specialization parameter.  Repeated calls with different
    literals would therefore clone the same function body.  ``tl.full`` keeps
    the scalar value dynamic at that boundary and preserves code reuse.
    """

    if str(abi.get("storage")) != "scalar":
        raise CodegenError("Only scalar ABI values can materialize an immediate.")
    scalar_dtype = _TRITON_SCALAR_TYPES.get(str(abi.get("scalar_dtype")))
    if scalar_dtype is None:
        raise CodegenError(
            "Triton cannot materialize scalar dtype "
            f"{abi.get('scalar_dtype')!r}."
        )
    return f"tl.full((), {value}, {scalar_dtype})"


def emit_owner_base(
    abi: Mapping[str, object],
    argument: str,
    *,
    owner_index: str = "shard_index",
) -> str:
    """Return the scalar-pointer base for the current owner's component."""

    stride = int(abi.get("component_stride_scalar_elements", 0))
    if str(abi.get("storage_kind")) in {"compact_per_owner", "compact_per_chip"}:
        if stride <= 0:
            raise CodegenError("Compact-per-owner buffer has no scalar owner stride.")
        selected_owner = str(
            abi.get("owner_index_expression", owner_index)
            if owner_index == "shard_index"
            else owner_index
        )
        selected_owner = _bind_coordinate_expression(
            selected_owner, (), _shard_coordinates(abi, None)
        )
        return f"({argument} + ({selected_owner}) * {stride})"
    return str(argument)


def emit_local_scalar_offset(
    abi: Mapping[str, object],
    local_coordinates: Sequence[str],
    *,
    lane_coordinate: str | None = None,
    shard_coordinates: Sequence[str] | None = None,
    bounded_vars: Mapping[str, int] | None = None,
) -> str:
    """Map dense local coordinates to a scalar-element storage offset."""

    shard_coordinates = _shard_coordinates(abi, shard_coordinates)
    strides = tuple(int(value) for value in abi["scalar_storage_strides"])
    if len(local_coordinates) != len(strides):
        raise CodegenError(
            "Local access rank does not match the physical buffer ABI: "
            f"{len(local_coordinates)} != {len(strides)}."
        )
    coordinate_space = str(abi.get("coordinate_space"))
    if coordinate_space in {"canonical_global", "parent_shard_local"}:
        expression_key = (
            "logical_coordinate_expressions"
            if coordinate_space == "canonical_global"
            else "storage_coordinate_expressions"
        )
        raw_coordinates = tuple(str(value) for value in abi[expression_key])
        if len(raw_coordinates) != len(strides):
            raise CodegenError(
                f"{coordinate_space} buffer coordinate rank is incomplete."
            )
        coordinates = tuple(
            _bind_coordinate_expression(
                expression,
                local_coordinates,
                shard_coordinates,
            )
            for expression in raw_coordinates
        )
    else:
        coordinates = tuple(str(value) for value in local_coordinates)
    terms = [
        f"({coordinate}) * {stride}"
        for coordinate, stride in zip(coordinates, strides, strict=True)
        if stride
    ]
    if lane_coordinate is not None:
        lane_count = int(abi.get("scalar_lane_count", 1))
        if lane_count == 1:
            raise CodegenError("A scalar buffer cannot be indexed with a vector lane.")
        terms.append(f"({lane_coordinate})")
    return _emit_offset(terms, bounded_vars)


def emit_logical_coordinate(
    abi: Mapping[str, object],
    axis: int,
    local_coordinates: Sequence[str],
    *,
    shard_coordinates: Sequence[str] | None = None,
) -> str:
    """Map one dense local tensor coordinate to its logical coordinate."""

    shard_coordinates = _shard_coordinates(abi, shard_coordinates)
    expressions = tuple(
        str(value) for value in abi["logical_coordinate_expressions"]
    )
    if len(local_coordinates) != len(expressions):
        raise CodegenError(
            "Logical-coordinate rank does not match the physical buffer ABI."
        )
    try:
        expression = expressions[axis]
    except IndexError as error:
        raise CodegenError(
            f"Logical-coordinate axis {axis} is outside rank {len(expressions)}."
        ) from error
    return _bind_coordinate_expression(
        expression, local_coordinates, shard_coordinates
    )


def emit_global_scalar_offset(
    abi: Mapping[str, object],
    logical_coordinates: Sequence[str],
    *,
    lane_coordinate: str | None = None,
    bounded_vars: Mapping[str, int] | None = None,
) -> str:
    """Address canonical storage from already-global logical coordinates."""

    strides = tuple(int(value) for value in abi["scalar_storage_strides"])
    if len(logical_coordinates) != len(strides):
        raise CodegenError(
            "Global access rank does not match the physical buffer ABI."
        )
    terms = [
        f"({coordinate}) * {stride}"
        for coordinate, stride in zip(logical_coordinates, strides, strict=True)
        if stride
    ]
    if lane_coordinate is not None:
        lane_count = int(abi.get("scalar_lane_count", 1))
        if lane_count == 1:
            raise CodegenError("A scalar buffer cannot be indexed with a vector lane.")
        terms.append(f"({lane_coordinate})")
    return _emit_offset(terms, bounded_vars)


def emit_active_extent(
    abi: Mapping[str, object],
    axis: int,
    *,
    shard_coordinates: Sequence[str] | None = None,
) -> str:
    shard_coordinates = _shard_coordinates(abi, shard_coordinates)
    expressions = tuple(str(value) for value in abi["active_shape_expressions"])
    try:
        expression = expressions[axis]
    except IndexError as error:
        raise CodegenError(
            f"Active-extent axis {axis} is outside rank {len(expressions)}."
        ) from error
    return _bind_coordinate_expression(expression, (), shard_coordinates)


def _shard_coordinates(
    abi: Mapping[str, object],
    explicit: Sequence[str] | None,
) -> tuple[str, ...]:
    if explicit is not None:
        return tuple(str(value) for value in explicit)
    distributed = abi.get("distributed_type")
    if not isinstance(distributed, Mapping):
        return ("shard_y", "shard_x")
    placement = distributed.get("placement")
    if not isinstance(placement, Mapping):
        raise CodegenError("Distributed buffer ABI has no placement metadata.")
    hierarchy = placement.get("hierarchy")
    if not isinstance(hierarchy, (tuple, list)) or not hierarchy:
        raise CodegenError("Distributed buffer placement requires a hierarchy.")
    rank = len(hierarchy)
    if rank == 2:
        # Preserve the established 2-D source ABI while higher/lower ranks use
        # nncase's placement-indexed spelling.
        return ("shard_y", "shard_x")
    return tuple(f"shard_coord{axis}" for axis in range(rank))


def _bind_coordinate_expression(
    expression: str,
    local_coordinates: Sequence[str],
    shard_coordinates: Sequence[str],
) -> str:
    result = str(expression)
    # Replace longer numeric suffixes first (axis 10 before axis 1).
    for axis in reversed(range(len(local_coordinates))):
        result = result.replace(
            f"local_coord_{axis}", f"({local_coordinates[axis]})"
        )
    for axis in reversed(range(len(shard_coordinates))):
        result = result.replace(
            f"shard_coord_{axis}", f"({shard_coordinates[axis]})"
        )
    if "local_coord_" in result or "shard_coord_" in result:
        raise CodegenError(
            f"Unbound local-shard coordinate in expression {result!r}."
        )
    return result


__all__ = [
    "emit_active_extent",
    "emit_buffer_pointer",
    "emit_global_scalar_offset",
    "emit_local_scalar_offset",
    "emit_logical_coordinate",
    "emit_owner_base",
    "emit_remote_storage_pointer",
    "emit_scalar_immediate",
    "emit_storage_pointer",
    "emit_triton_scalar_type",
    "simplify_active_predicate",
    "simplify_affine_index",
]
