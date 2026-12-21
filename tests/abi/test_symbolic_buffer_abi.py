# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import pytest

from flagmega import ir
from flagmega.abi.package.call_abi import describe_local_buffer_abi
from flagmega.abi.package.vectorization import elementwise_work_size


def test_plain_buffer_uses_logical_shape_for_active_extents():
    tokens = ir.DimVar("tokens", 2, 64)
    shape = (tokens + 1, ir.dim(8))
    capacity = (65, 8)
    physical = ir.PhysicalBuffer("workspace:0", "workspace", 65 * 8 * 2, 16)
    buffer = ir.BufferDescriptor(
        id="value", dtype=ir.DType.BFLOAT16, shape=capacity, strides=(8, 1),
        storage="workspace", alignment=16, mem_span=ir.MemSpan(physical, 0, physical.nbytes),
        logical_shape=shape,
    )

    abi = describe_local_buffer_abi(buffer)
    assert abi["local_capacity_shape"] == capacity
    assert abi["logical_shape_data"] == [axis.to_data() for axis in shape]
    assert ir.Dimension.from_data(abi["logical_shape_data"][0]).evaluate({"tokens": 7}) == 8
    assert "tokens" in abi["active_shape_expressions"][0]
    assert abi["active_shape_expressions"][1] == "8"
    assert buffer.nbytes == physical.nbytes
    assert ir.BufferDescriptor.from_data(buffer.to_data(), {physical.id: physical}) == buffer
    legacy = replace(buffer, logical_shape=None)
    assert "logical_shape" not in legacy.to_data()
    assert ir.BufferDescriptor.from_data(legacy.to_data(), {physical.id: physical}) == legacy

    for invalid in ((tokens,), (tokens, ir.dim(8)), (tokens + 1, ir.dim(7))):
        with pytest.raises(ValueError, match="logical_shape"):
            replace(buffer, logical_shape=invalid)


def test_vectorized_elementwise_work_counts_symbolic_rows():
    tokens = ir.DimVar("tokens", 2, 64)
    tensor = ir.tensor_type("bfloat16", (tokens, 9))
    contract = {"kind": "axes", "lanes": (8,), "axes": (1,)}
    size = elementwise_work_size(tensor, contract)
    assert isinstance(size, ir.Dimension)
    assert size.evaluate({"tokens": 7}) == 7 * 16
    assert elementwise_work_size(ir.tensor_type("bfloat16", (7, 9)), contract) == 7 * 16
    assert elementwise_work_size(ir.tensor_type("bfloat16", ()), {"kind": "scalar"}) == 1
