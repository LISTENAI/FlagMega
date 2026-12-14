# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Interpret integer address expressions and optional predicates emitted by codegen."""

from __future__ import annotations

import ast
from collections.abc import Mapping
from dataclasses import dataclass
import operator
from typing import Any

import numpy as np


class SafeExpressionError(ValueError):
    """Raised when an expression uses unsupported syntax, operators, or names."""


_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}
_BITWISE = {ast.BitAnd: operator.and_, ast.BitOr: operator.or_}
_COMPARE = {
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
}
_MIN_MAX = {"min": np.minimum, "max": np.maximum}


def _require_arithmetic_operands(*values: Any) -> None:
    for value in values:
        if isinstance(value, (bool, np.bool_)) or isinstance(value, np.ndarray) and value.dtype.kind == "b":
            raise SafeExpressionError("Boolean values are not arithmetic operands")


def _is_broadcast_slice(node: ast.expr) -> bool:
    if not isinstance(node, ast.Tuple) or len(node.elts) != 2:
        return False
    first, second = node.elts
    if isinstance(first, ast.Slice):
        first, second = second, first
    return (
        isinstance(first, ast.Constant) and first.value is None
        and isinstance(second, ast.Slice)
        and second.lower is second.upper is second.step is None
    )


@dataclass(frozen=True)
class CompiledArithmeticExpr:
    node: ast.expr
    allow_broadcast_subscript: bool = False
    allow_bitwise_and_compare: bool = False
    allow_min_max: bool = False
    allow_boolean_literals: bool = False

    def __post_init__(self) -> None:
        self._validate(self.node)

    def _validate(self, node: ast.expr, *, arithmetic_operand: bool = False) -> None:
        if isinstance(node, ast.Constant) and (
            type(node.value) is int
            or (self.allow_boolean_literals and not arithmetic_operand and type(node.value) is bool)
        ):
            return
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            return
        arithmetic = False
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            children = (node.operand,)
            arithmetic = True
        elif isinstance(node, ast.BinOp) and (
            type(node.op) in _BINARY
            or (self.allow_bitwise_and_compare and type(node.op) in _BITWISE)
        ):
            children = (node.left, node.right)
            arithmetic = type(node.op) in _BINARY
        elif self.allow_bitwise_and_compare and isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)):
            children = node.values
        elif (
            self.allow_bitwise_and_compare and isinstance(node, ast.Compare)
            and len(node.ops) == len(node.comparators) == 1 and type(node.ops[0]) in _COMPARE
        ):
            children = (node.left, *node.comparators)
        elif (
            self.allow_broadcast_subscript and isinstance(node, ast.Subscript)
            and isinstance(node.ctx, ast.Load) and _is_broadcast_slice(node.slice)
        ):
            children = (node.value,)
        elif (
            self.allow_min_max and isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name) and node.func.id in _MIN_MAX
            and len(node.args) == 2 and not node.keywords
        ):
            children = node.args
            arithmetic = True
        else:
            raise SafeExpressionError(f"Unsupported expression syntax: {type(node).__name__}")
        for child in children:
            self._validate(child, arithmetic_operand=arithmetic)

    def evaluate(self, env: Mapping[str, Any]) -> Any:
        return self._evaluate(self.node, env)

    def _evaluate(self, node: ast.expr, env: Mapping[str, Any]) -> Any:
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            try:
                return env[node.id]
            except KeyError as error:
                raise SafeExpressionError(f"Unknown expression name: {node.id}") from error
        if isinstance(node, ast.UnaryOp):
            operand = self._evaluate(node.operand, env)
            _require_arithmetic_operands(operand)
            return _UNARY[type(node.op)](operand)
        if isinstance(node, ast.BinOp):
            left = self._evaluate(node.left, env)
            right = self._evaluate(node.right, env)
            op = type(node.op)
            if op in _BITWISE:
                return _BITWISE[op](left, right)
            _require_arithmetic_operands(left, right)
            if isinstance(node.op, (ast.FloorDiv, ast.Mod)) and np.any(right == 0):
                raise SafeExpressionError("Division or modulo by zero")
            return _BINARY[op](left, right)
        if isinstance(node, ast.BoolOp):
            combine = all if isinstance(node.op, ast.And) else any
            return combine(self._evaluate(value, env) for value in node.values)
        if isinstance(node, ast.Compare):
            return _COMPARE[type(node.ops[0])](
                self._evaluate(node.left, env), self._evaluate(node.comparators[0], env)
            )
        if isinstance(node, ast.Subscript):
            return self._evaluate(node.value, env)
        left, right = (self._evaluate(arg, env) for arg in node.args)
        _require_arithmetic_operands(left, right)
        if isinstance(left, (np.ndarray, np.integer)) or isinstance(right, (np.ndarray, np.integer)):
            return _MIN_MAX[node.func.id](left, right)
        return (min if node.func.id == "min" else max)(left, right)


def parse_arithmetic_expr(
    source: str,
    *,
    allow_broadcast_subscript: bool = False,
    allow_bitwise_and_compare: bool = False,
    allow_min_max: bool = False,
    allow_boolean_literals: bool = False,
) -> CompiledArithmeticExpr:
    try:
        node = ast.parse(source, mode="eval").body
    except (SyntaxError, TypeError) as error:
        raise SafeExpressionError("Invalid arithmetic expression") from error
    return CompiledArithmeticExpr(
        node, allow_broadcast_subscript=allow_broadcast_subscript,
        allow_bitwise_and_compare=allow_bitwise_and_compare, allow_min_max=allow_min_max,
        allow_boolean_literals=allow_boolean_literals,
    )
