# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import shutil
import subprocess
from types import SimpleNamespace

import pytest

from flagmega.abi.package.dim_format import emit_cpp_dimension, emit_cpp_logical, emit_dimension, emit_logical
from flagmega.ir.types.dim_expr import DimExpr, DimVar, evaluate_dim
from flagmega.ir.types.logical_expr import BoolConst, DimCompare, LogicalNot, LogicalOp

X, Y = DimVar("x", -20, 20), DimVar("y", 2, 7)
SYMBOLS = {"x": "dim_x", "y": "dim_y"}
CASES = (
    DimExpr("add", (X, Y, 4)),
    DimExpr("mul", (X, Y, 2)),
    DimExpr("floor_div", (X, Y)),
    DimExpr("ceil_div", (X, Y)),
    DimExpr("mod", (X, Y)),
    DimExpr("pow", (X, 3)),
    DimExpr("min", (X, Y, 5)),
    DimExpr("max", (X, Y, 5)),
    DimExpr("abs", (X,)),
    DimExpr("clamp", (X, -3, Y)),
    DimExpr("positive", (X, Y)),
    *(DimExpr(f"select_{cmp}", (X, Y, X + 2, Y * 3)) for cmp in ("eq", "ne", "lt", "le", "gt", "ge")),
)
LOGICAL = LogicalOp("or", (
    LogicalOp("and", (BoolConst(True), DimCompare(X, Y, "less_than"))),
    LogicalNot(DimCompare(X, Y + 1, "equal")),
))
VALUES = ((-20, 3), (-4, 2), (-1, 7), (0, 4), (2, 2), (3, 2), (10, 3))


@pytest.mark.parametrize("expr", CASES, ids=lambda expr: expr.op)
def test_dimension_source_modes(expr):
    host = emit_dimension(expr, symbols=SYMBOLS, mode="host")
    triton = emit_dimension(expr, symbols=SYMBOLS, mode="triton")
    assert triton == emit_dimension(expr, symbols=SYMBOLS)
    assert "tl." not in host
    for x, y in VALUES:
        names = {"dim_x": x, "dim_y": y}
        assert eval(host, names) == evaluate_dim(expr, {"x": x, "y": y})
        if expr.op not in {"floor_div", "ceil_div", "mod"}:
            names["tl"] = SimpleNamespace(minimum=min, maximum=max, abs=abs, where=lambda p, a, b: a if p else b)
            assert eval(triton, names) == evaluate_dim(expr, {"x": x, "y": y})


def test_logical_source_modes():
    for mode in ("host", "triton"):
        source = emit_logical(LOGICAL, symbols=SYMBOLS, mode=mode)
        for x, y in VALUES:
            assert eval(source, {"dim_x": x, "dim_y": y}) == LOGICAL.evaluate({"x": x, "y": y})


def test_cpp_dimension_and_logical_expressions(tmp_path):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("Requires a C++ compiler for checking signed integer arithmetic")
    dimensions = [emit_cpp_dimension(expr, symbols=SYMBOLS) for expr in CASES]
    predicate = emit_cpp_logical(LOGICAL, symbols=SYMBOLS)
    source = tmp_path / "dimensions.cpp"
    executable = tmp_path / "dimensions"
    checks = []
    for x, y in VALUES:
        env = {"x": x, "y": y}
        checks.append(f"{{ int64_t dim_x = {x}, dim_y = {y};")
        checks.extend(f"assert(({code}) == {evaluate_dim(expr, env)});"
                      for code, expr in zip(dimensions, CASES, strict=True))
        checks.append(f"assert(({predicate}) == {str(LOGICAL.evaluate(env)).lower()}); }}")
    source.write_text("\n".join(["#include <algorithm>", "#include <cassert>", "#include <cstdint>",
                                 "#include <cstdlib>", "int main() {", *checks, "}"]))
    subprocess.run([compiler, "-std=c++17", str(source), "-o", str(executable)], check=True, capture_output=True)
    subprocess.run([str(executable)], check=True)
