# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Emit FlagMega :class:`Dimension`/:class:`LogicalExpr` trees for source emission."""

from __future__ import annotations

from collections.abc import Mapping

from flagmega.errors import CodegenError
from flagmega.ir.types.dim_expr import DimConst, Dimension, DimExpr, DimVar, UnknownDim, dim
from flagmega.ir.types.logical_expr import BoolConst, DimCompare, LogicalExpr, LogicalNot, LogicalOp

_COMPARISON_SOURCE = {
    "equal": "==",
    "not_equal": "!=",
    "less_than": "<",
    "less_or_equal": "<=",
    "greater_than": ">",
    "greater_or_equal": ">=",
}


def emit_dimension(
    value: Dimension, *, symbols: Mapping[str, str] | None = None, mode: str = "triton",
) -> str:
    """Render integer algebra for a Triton device or Python host expression."""
    if mode not in {"triton", "host"}:
        raise CodegenError(f"Unknown dimension source mode {mode!r}.")
    return _dimension(value, symbols, mode)


def emit_cpp_dimension(value: Dimension, *, symbols: Mapping[str, str] | None = None) -> str:
    """Render C++ integer algebra with floor and ceil rounding for positive divisors."""
    return _dimension(value, symbols, "cpp")


def emit_host_grid(symbol, expressions, symbols):
    """Produce the Python grid function shared by source emission and verification."""
    parameters = ", ".join(f"{name}: int" for name in symbols.values())
    grid = ", ".join(
        emit_dimension(Dimension.from_data(axis) if isinstance(axis, Mapping) else dim(axis),
                       symbols=symbols, mode="host") for axis in expressions
    )
    return f"def _flagmega_grid_{symbol}({parameters}):\n    return ({grid})\n"


def _division(op, lhs, rhs, mode, *, nonnegative):
    if mode == "host":
        if op == "ceil_div":
            return f"(-(-({lhs}) // ({rhs})))"
        operator = "//" if op == "floor_div" else "%"
        return f"(({lhs}) {operator} ({rhs}))"

    # C++ and Triton signed integer division truncate toward zero.
    operator = "/" if mode == "cpp" else "//"
    quotient = f"(({lhs}) {operator} ({rhs}))"
    remainder = f"(({lhs}) % ({rhs}))"
    if nonnegative and op != "ceil_div":
        return quotient if op == "floor_div" else remainder
    if op == "ceil_div":
        return f"({quotient} + ({remainder} > 0))"
    if op == "floor_div":
        return f"({quotient} - ({remainder} < 0))"
    return _select(f"{remainder} < 0", f"({remainder} + ({rhs}))", remainder, mode)


def _select(condition, yes, no, mode):
    if mode == "triton":
        return f"tl.where({condition}, {yes}, {no})"
    if mode == "host":
        return f"({yes} if {condition} else {no})"
    return f"({condition} ? {yes} : {no})"


def _dimension(value, symbols, mode):
    if isinstance(value, DimConst):
        return str(value.fixed)
    if isinstance(value, DimVar):
        return _emit_symbol(value, symbols)
    if isinstance(value, UnknownDim):
        raise CodegenError("An unknown dimension cannot be emitted into source.")
    if not isinstance(value, DimExpr):  # pragma: no cover - Dimension is closed.
        raise CodegenError(f"Unsupported dimension node {type(value).__name__}.")
    operands = tuple(_dimension(operand, symbols, mode) for operand in value.operands)
    op = value.op
    if op in {"add", "mul"}:
        joiner = " + " if op == "add" else " * "
        return "(" + joiner.join(operands) + ")"
    if op in {"floor_div", "ceil_div", "mod"}:
        lower = value.operands[0].minimum
        # Preserve the established spelling for existing device expressions.
        # Explicit runtime symbol mappings select signed Triton arithmetic.
        division_mode = "host" if mode == "triton" and symbols is None else mode
        return _division(op, *operands, division_mode, nonnegative=lower is not None and lower >= 0)
    if op == "pow":
        if mode == "cpp":
            exponent = value.operands[1].fixed_value
            return "(" + " * ".join([f"({operands[0]})"] * exponent or ["1"]) + ")"
        return f"(({operands[0]}) ** ({operands[1]}))"

    minimum, maximum, absolute = {
        "triton": ("tl.minimum", "tl.maximum", "tl.abs"),
        "host": ("min", "max", "abs"),
        "cpp": ("std::min<int64_t>", "std::max<int64_t>", "std::abs"),
    }[mode]
    if op in {"min", "max"}:
        function = minimum if op == "min" else maximum
        result = operands[0]
        for operand in operands[1:]:
            result = f"{function}({result}, {operand})"
        return result
    if op == "abs":
        return f"{absolute}({operands[0]})"
    if op == "clamp":
        return f"{minimum}({maximum}({operands[0]}, {operands[1]}), {operands[2]})"
    if op == "positive":
        return _select(f"({operands[0]}) >= 0", operands[0], f"({operands[0]}) + ({operands[1]})", mode)
    if op.startswith("select_"):
        comparison = {"eq": "==", "ne": "!=", "lt": "<", "le": "<=", "gt": ">", "ge": ">="}[op[7:]]
        return _select(f"({operands[0]}) {comparison} ({operands[1]})", operands[2], operands[3], mode)
    raise CodegenError(f"Unsupported dimension expression op {op!r}.")


def _emit_symbol(value: DimVar, symbols: Mapping[str, str] | None) -> str:
    if symbols is None:
        return value.symbol
    try:
        return symbols[value.symbol]
    except KeyError as error:
        raise CodegenError(f"Unbound runtime dimension symbol {value.symbol!r}.") from error


def emit_logical(
    value: LogicalExpr, *, symbols: Mapping[str, str] | None = None, mode: str = "triton",
) -> str:
    """Render a scalar predicate over dimensions for Triton or the Python host."""
    if mode not in {"triton", "host"}:
        raise CodegenError(f"Unknown logical source mode {mode!r}.")
    return _logical(value, symbols, mode)


def emit_cpp_logical(value: LogicalExpr, *, symbols: Mapping[str, str] | None = None) -> str:
    """Render a C++ scalar predicate over dimensions."""
    return _logical(value, symbols, "cpp")


def _logical(value, symbols, mode):
    if isinstance(value, BoolConst):
        return str(value.constant).lower() if mode == "cpp" else str(value.constant)
    if isinstance(value, DimCompare):
        comparison = _COMPARISON_SOURCE[value.compare.value]
        lhs = _dimension(value.lhs, symbols, mode)
        rhs = _dimension(value.rhs, symbols, mode)
        return f"(({lhs}) {comparison} ({rhs}))"
    if isinstance(value, LogicalNot):
        operator = "!" if mode == "cpp" else "not "
        return f"({operator}{_logical(value.operand, symbols, mode)})"
    if isinstance(value, LogicalOp):
        joiner = (" && " if value.op == "and" else " || ") if mode == "cpp" else f" {value.op} "
        return "(" + joiner.join(_logical(operand, symbols, mode) for operand in value.operands) + ")"
    raise CodegenError(f"Unsupported logical expression node {type(value).__name__}.")


__all__ = ["emit_cpp_dimension", "emit_cpp_logical", "emit_dimension", "emit_logical"]


_TRITON_SCALAR_TYPES = {
    "bool": "tl.int1",
    "int8": "tl.int8",
    "uint8": "tl.uint8",
    "int16": "tl.int16",
    "uint16": "tl.uint16",
    "int32": "tl.int32",
    "uint32": "tl.uint32",
    "int64": "tl.int64",
    "uint64": "tl.uint64",
    "float16": "tl.float16",
    "bfloat16": "tl.bfloat16",
    "float32": "tl.float32",
    "float64": "tl.float64",
    "float8_e4m3fn": "tl.float8e4nv",
}

def emit_triton_scalar_type(dtype: str) -> str:
    """Return Triton's spelling for one serialized scalar dtype."""

    try:
        return _TRITON_SCALAR_TYPES[str(dtype)]
    except KeyError as error:
        raise CodegenError(
            f"Triton has no scalar spelling for dtype {dtype!r}."
        ) from error
