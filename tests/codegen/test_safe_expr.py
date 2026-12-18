# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest

from flagmega.codegen.cpp.renderer import (
    _gemv_k_streams,
    _weight_block,
    _weight_group_stride,
    _weight_k_lane,
)
from flagmega.abi.package.safe_expr import SafeExpressionError, parse_arithmetic_expr


def test_integer_arithmetic_and_broadcast():
    expression = parse_arithmetic_expr(
        "-x[None, :] + (+y[:, None] * 3 - 1) // 2 % 5",
        allow_broadcast_subscript=True,
    )
    assert expression.evaluate({"x": 4, "y": 3}) == 0
    np.testing.assert_array_equal(
        expression.evaluate({"x": np.arange(3, dtype=np.int64), "y": 3}), [4, 3, 2]
    )


def test_optional_calls_and_predicates():
    expression = parse_arithmetic_expr(
        "(min(x, 3) < 4) & (max(x, 2) >= 2)",
        allow_min_max=True, allow_bitwise_and_compare=True,
    )
    assert expression.evaluate({"x": 5})
    np.testing.assert_array_equal(expression.evaluate({"x": np.arange(5)}), [True] * 5)


@pytest.mark.parametrize(("source", "expected"), [
    ("True", True),
    ("False", False),
    ("True & (x > 1) | False", True),
    ("False and missing or True", True),
])
def test_boolean_literals_in_predicates(source, expected):
    expression = parse_arithmetic_expr(source, allow_bitwise_and_compare=True, allow_boolean_literals=True)
    assert expression.evaluate({"x": 2}) is expected


@pytest.mark.parametrize("options", [{}, {"allow_boolean_literals": True}])
def test_boolean_literal_is_not_an_arithmetic_operand(options):
    with pytest.raises(SafeExpressionError):
        parse_arithmetic_expr("True + 1", **options)


@pytest.mark.parametrize("source", ["-(x > 1)", "1 + (x > 1)", "min(x, 1)"])
def test_boolean_predicate_values_are_not_arithmetic_operands(source):
    expression = parse_arithmetic_expr(
        source, allow_bitwise_and_compare=True, allow_boolean_literals=True, allow_min_max=True,
    )
    with pytest.raises(SafeExpressionError):
        expression.evaluate({"x": True if source.startswith("min") else 2})


@pytest.mark.parametrize("source", [
    "1.5", "'x'", "True", "None", "2j", "b'x'", "x.__class__", "__import__('os')",
    "lambda: 1", "[x for x in xs]", "min(*x, 1)", "max(x, y=1)", "x[0]",
    "x[None, ::2]", "x < y < z", "x / y",
])
def test_rejects_unsupported_syntax(source):
    with pytest.raises(SafeExpressionError):
        parse_arithmetic_expr(
            source, allow_broadcast_subscript=True, allow_bitwise_and_compare=True,
            allow_min_max=True,
        )


@pytest.mark.parametrize("source", ["min(x, 4)", "x[None, :]", "x & 2", "x < 2"])
def test_optional_syntax_is_disabled_by_default(source):
    with pytest.raises(SafeExpressionError):
        parse_arithmetic_expr(source)


def test_rejects_missing_names_and_zero_divisors():
    with pytest.raises(SafeExpressionError, match="Unknown"):
        parse_arithmetic_expr("x + 1").evaluate({})
    for source, divisor in [("x // y", 0), ("x % y", np.array([0, 1]))]:
        with pytest.raises(SafeExpressionError, match="zero"):
            parse_arithmetic_expr(source).evaluate({"x": 4, "y": divisor})


def test_cpp_packed_weight_geometry():
    call = {
        "family": "dense_matmul",
        "local_k_capacity": 128,
        "source_active": "True",
        "weight_offset": "(dense_global_k[None, :] // 16 * 8 + dense_global_n[:, None] // 8)"
                         " * 128 + dense_global_n[:, None] % 8 * 16 + dense_global_k[None, :] % 16",
    }
    assert _weight_k_lane(call, "dense") == 16
    assert _weight_block(call, "dense", 16, 128) == (64, 16)
    assert _weight_group_stride(call, "dense", 16) == 1024
    _gemv_k_streams({"render_calls": [call]})
    assert (call["k_streams"], call["weight_block_n"], call["weight_block_k"]) == (4, 64, 16)


@pytest.mark.parametrize("call", [{}, {"weight_offset": "tl.arange(0, 32)"}, {"weight_offset": "x // 0"}])
def test_cpp_unknown_weight_geometry(call):
    assert _weight_k_lane(call, "dense") == 0
    assert _weight_block(call, "dense", 16, 128) is None
    assert _weight_group_stride(call, "dense", 16) is None


def test_cpp_row_major_weight():
    call = {"weight_offset": "dense_global_n[:, None] * 32 + dense_global_k[None, :]"}
    assert _weight_k_lane(call, "dense") == 0
    assert _weight_block(call, "dense", 32, 128) == (64, 32)
    assert _weight_group_stride(call, "dense", 32) == 32
