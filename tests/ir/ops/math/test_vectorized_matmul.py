# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest

from flagmega import ir as fm
from flagmega.errors import IRSchemaError
from flagmega.evaluator import inspect_cost_coverage


def _operands(rhs_n_policy, *, exclusive=None):
    builder = fm.IRBuilder(dialect="distributed", stage="distributed")
    placement = fm.Placement((2,), "x", "b")
    broadcast = fm.SBP.broadcast()
    lhs_type = fm.DistributedType(fm.tensor_type("bfloat16", (1, 16)), (broadcast, broadcast), placement)
    rhs_type = fm.DistributedType(
        fm.tensor_type(fm.vector_type("bfloat16", (4,)), (16, 8)),
        (broadcast, rhs_n_policy),
        placement,
        exclusive=exclusive,
    )
    lhs = builder.var("lhs", lhs_type, id="lhs")
    rhs = builder.var("rhs", rhs_type, id="rhs")
    return builder, (lhs, rhs)


_ATTRS = {"lhs_axes": (), "rhs_axes": (1,), "output_axes": (1,), "output_lanes": (4,)}


@pytest.mark.parametrize("axis_policy", [True, False])
def test_vectorized_matmul_rejects_exclusive_rhs(axis_policy):
    exclusive = fm.SBP.exclusive((0,), (1,))
    if axis_policy:
        _, inputs = _operands(exclusive)
    else:
        _, inputs = _operands(fm.SBP.broadcast(), exclusive=exclusive)
    definition = fm.get_definition("math.vectorized_matmul")

    with pytest.raises(IRSchemaError, match="RHS.*N"):
        definition.infer_type(inputs, definition.normalize_attrs(_ATTRS))


def test_vectorized_matmul_cost_coverage_for_split_n_output():
    split = fm.SBP.split_contiguous((0,))
    builder, inputs = _operands(split)
    definition = fm.get_definition("math.vectorized_matmul")
    prepared = definition.prepare(inputs, _ATTRS)
    output = builder.call(
        definition.op_name, inputs, prepared.result_type, id="output", effect=prepared.effect, attrs=prepared.attrs,
    )
    builder.function("main", inputs, (output,))
    module = fm.verify_module(builder.build(entry="main"))
    assert isinstance(output.type, fm.DistributedType)
    assert output.type.axis_policies == (fm.SBP.broadcast(), split)

    cost = fm.get_cost(output)
    assert cost.bytes_written == 1 * 8 * 4 * 2
    assert cost.flops is None
    assert cost.bytes_read is None
    report = inspect_cost_coverage(module)
    entry = next(entry for entry in report.entries if entry.node_id == output.id)
    assert entry.cost == cost
    assert entry in report.partial
