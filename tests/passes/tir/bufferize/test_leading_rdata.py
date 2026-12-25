# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Large constants lead the readonly pool in an order that small constants do not change."""

from dataclasses import replace

import pytest

from flagmega import ir as fm
from flagmega.passes.tir.bufferize import BufferizationOptions


def _offsets(shapes, leading):
    builder = fm.IRBuilder(dialect="tir", stage="selected_tir")
    weights = tuple(builder.weight(name, fm.tensor_type("float32", (size,)), source="memory", key=name, id=name)
                    for name, size in shapes.items())
    builder.function("main", (), weights)
    plan = fm.make_buffer_plan(builder.build(entry="main"), options=replace(
        BufferizationOptions.generic(alignment=4), rdata_leading_bytes=leading))
    physical = {buffer.id: buffer for buffer in plan.physical_buffers}
    return {name: physical[plan.buffer_map[name].physical_id].start.fixed_value for name in shapes}


def test_large_constants_lead_whatever_small_ones_the_program_adds():
    one = _offsets({"a": 3, "bank0": 1024, "b": 5, "bank1": 1024, "head": 2048}, 4096)
    many = _offsets({"a": 300, "extra": 70, "bank0": 1024, "bank1": 1024, "b": 5, "head": 2048}, 4096)
    assert [one[name] for name in ("head", "bank0", "bank1")] == [0, 8192, 12288]
    assert {name: one[name] for name in ("head", "bank0", "bank1")} == {
        name: many[name] for name in ("head", "bank0", "bank1")}
    assert (one["a"], one["b"]) == (16384, 16396)


def test_zero_keeps_the_order_of_the_graph():
    assert _offsets({"a": 3, "bank": 1024, "b": 5}, 0) == {"a": 0, "bank": 12, "b": 4108}


def test_the_threshold_is_a_byte_count():
    with pytest.raises(ValueError, match="rdata_leading_bytes"):
        replace(BufferizationOptions.generic(), rdata_leading_bytes=-1)
