# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from flagmega import ir as fm
from flagmega.ir.ops.core import tensor_elements, tensor_nbytes


def test_vector_tensor_elements_and_bytes_count_lane_payload_exactly_once():
    value_type = fm.tensor_type(fm.vector_type("bfloat16", (2, 8)), (3, 5))

    assert tensor_elements(value_type) == 3 * 5 * 2 * 8
    assert tensor_nbytes(value_type) == 3 * 5 * 2 * 8 * 2


def test_scalar_tensor_byte_count_is_unchanged():
    value_type = fm.tensor_type("float32", (3, 5))

    assert tensor_elements(value_type) == 15
    assert tensor_nbytes(value_type) == 60


def test_broadcast_to_cost_counts_distributed_output_bytes():
    builder = fm.IRBuilder(dialect="distributed", stage="distributed")
    source_type = fm.DistributedType(
        fm.tensor_type("float32", (1, 8)),
        (fm.SBP.broadcast(), fm.SBP.split_contiguous((0,))),
        fm.Placement((2,), "x", "b"),
    )
    source = builder.var("source", source_type)
    definition = fm.get_definition("tensors.broadcast_to")
    prepared = definition.prepare((source,), {"shape": (3, 8)})
    output = builder.call(definition.op_name, (source,), prepared.result_type, attrs=prepared.attrs)

    assert fm.get_cost(output).bytes_written == 3 * 8 * 4
