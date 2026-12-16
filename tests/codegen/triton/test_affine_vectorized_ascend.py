# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from itertools import product
from math import prod
from types import SimpleNamespace

import pytest

from flagmega import ir
from flagmega.codegen.triton import render_triton_package
from flagmega.codegen.triton.abi.call_abi import describe_local_buffer_abi
from flagmega.codegen.triton.abi.distributed_abi import distributed_buffer_abi
from flagmega.codegen.triton.kernel_call_renderers import _scalar_last_axis_domain, _scalar_local_domain
from flagmega.codegen.triton.layout.physical_access import (
    emit_global_scalar_offset,
    emit_local_scalar_offset,
    simplify_active_predicate,
    simplify_affine_index,
)
from flagmega.codegen.triton.tir_package import describe_tir_package
from flagmega.compiler import CompileOptions, Compiler


VECTOR = ir.vector_type("float32", (4,))
CONCAT_TAIL_WIDTHS = (257, 173)


def _graph(case):
    class Graph(ir.Module):
        def __init__(self):
            super().__init__(dialect="high_level", stage="imported", entry="main")

        def forward(self):
            if case in {"add", "packed"}:
                vector = ir.tensor_type(VECTOR, (1, 8192))
                lhs_type = ir.tensor_type("float32", (1, 32768)) if case == "packed" else vector
                inputs = (self.input("lhs", lhs_type, id="lhs"), self.input("rhs", vector, id="rhs"))
                pack = {"lhs_pack": {"axis": 1, "lanes": (4,)}} if case == "packed" else {}
                out = ir.F.math.vectorized_binary(*inputs, binary_op="add", **pack)
            elif case in {"concat", "concat_tail"}:
                if case == "concat_tail":
                    types = tuple(ir.tensor_type(VECTOR, (3, width)) for width in CONCAT_TAIL_WIDTHS)
                else:
                    types = (ir.tensor_type(VECTOR, (1, 4097)),) * 2
                inputs = tuple(self.input(name, value_type, id=name)
                               for name, value_type in zip(("lhs", "rhs"), types, strict=True))
                out = ir.F.tensors.concat(*inputs, axis=1)
            else:
                width = 1 if case == "broadcast_to" else 8194
                inputs = (self.input("source", ir.tensor_type(VECTOR, (1, width)), id="source"),)
                if case == "broadcast_to":
                    out = ir.F.tensors.broadcast_to(*inputs, shape=(1, 8192))
                elif case == "slice_to_shape":
                    out = ir.F.tensors.slice_to_shape(*inputs, shape=(1, 8192))
                elif case == "pad":
                    out = ir.F.tensors.pad(*inputs, pad_end=(0, 3))
                else:
                    step = {"reverse": -1, "strided": 2}.get(case, 1)
                    start, end = (8192, 0) if step < 0 else (1, 8193)
                    out = ir.F.tensors.slice(*inputs, starts=(start,), ends=(end,), axes=(1,), steps=(step,))
            self.function("main", inputs, (out,))

    return Graph().build()


@pytest.mark.parametrize("case", ["add", "packed", "concat", "broadcast_to", "slice", "slice_to_shape"])
def test_ascend_linear_access_and_task_tiles(tmp_path, case):
    module = Compiler(CompileOptions(target="ascend-910")).compile(_graph(case)).module
    package = render_triton_package(module, tmp_path)
    source = (tmp_path / "generated_kernels.py").read_text()
    assert "_flagmega_task_index.to(tl.int32)" in source
    assert all(kernel["grid"] == [48, 1, 1] and kernel["num_warps"] == 4 for kernel in package["kernels"])
    assert "// 4" not in source
    assert "& (True)" not in source
    assert "+ tl.zeros_like(local_offsets)" not in source
    assert "tl.where" not in source
    if case in {"add", "packed", "concat", "slice", "slice_to_shape"}:
        assert "% " not in source


@pytest.mark.parametrize("case", ["pad", "reverse"])
def test_ascend_transform_keeps_required_bounds(tmp_path, case):
    module = Compiler(CompileOptions(target="ascend-910")).compile(_graph(case)).module
    render_triton_package(module, tmp_path)
    source = (tmp_path / "generated_kernels.py").read_text()
    assert "tl.where" in source
    assert ">= 0" in source


def _expression(source):
    compiled = compile(source, "<generated index>", "eval")
    return lambda **bindings: eval(compiled, {"__builtins__": {}}, bindings)


@pytest.mark.parametrize(("source", "expected"), [
    ("(-x * 1 + y * 0 + 0) // 1", "x * -1"),
    ("x % 1", "0"),
    ("(x // 7) // 3", "x // 21"),
    ("(x % 21) % 7", "x % 7"),
    ("(x % 21) // 7", "x // 7 % 3"),
    ("(x % 7) // 8", "0"),
    ("(x % 7) % 8", "x % 7"),
    ("(x * 18 + 9 - y * 27 + z) // 9", "x * 2 + 1 - y * 3 + z // 9"),
    ("(x * 18 + 9 - y * 27 + z) % 9", "z % 9"),
    ("((x // 7) % 3) * (-2 * 7) + (x % 7) * -2", "x % 21 * -2"),
    ("(x // 7) * 14 + (x % 7) * 2", "x * 2"),
])
def test_euclidean_rewrites_for_signed_inputs(source, expected):
    simplified = simplify_affine_index(source)
    assert simplified == expected
    original, replacement = _expression(source), _expression(simplified)
    for x, y, z in product(range(-24, 25), (-5, 0, 3), (-10, -1, 0, 10)):
        assert replacement(x=x, y=y, z=z) == original(x=x, y=y, z=z)


def test_bounded_rewrites_and_opaque_nodes():
    bounds = {"x": 4}
    assert simplify_affine_index("(x * 2 - 8) // 8", bounded_vars=bounds) == "-1"
    modulo = _expression(simplify_affine_index("(x * 2 - 8) % 8", bounded_vars=bounds))
    assert [modulo(x=x) for x in range(4)] == [0, 2, 4, 6]
    assert simplify_active_predicate("True & ((x * -2 + 7) < 8)", bounded_vars=bounds) == "True"
    assert simplify_active_predicate("True & (x < extent)", bounded_vars=bounds) == "x < extent"
    opaque = "tl.where(x < 2, x % 4, 0)"
    assert simplify_affine_index(f"({opaque}) * 1", bounded_vars=bounds) == opaque
    non_affine = "(x + 1) % y"
    assert simplify_affine_index(non_affine, bounded_vars=bounds) == non_affine


def test_triton_emission_preserves_signed_division_and_remainder():
    # Signed tensor division truncates. Extracting +4 across zero would
    # change the result when x == -1 even with a positive divisor.
    abi = {"scalar_storage_strides": (1,)}
    for source in ("(x + 4) // 4", "(x + 4) % 4", "(x * 0 - 1) // 4"):
        assert emit_global_scalar_offset(abi, (source,), bounded_vars={}) == source
        assert emit_global_scalar_offset(abi, (source,)) == f"({source}) * 1"
    assert emit_global_scalar_offset(abi, ("(x + 4) // 4",), bounded_vars={"x": 4}) == "1"
    assert emit_global_scalar_offset(abi, ("(x + 4) % 4",), bounded_vars={"x": 4}) == "x"


def test_packed_gemv_weight_rows_recompose_before_applying_physical_stride():
    dtype = VECTOR
    n = 13
    size = n * dtype.lane_count * dtype.elem_type.itemsize
    buffer = ir.BufferDescriptor(
        "result", dtype, (1, n), (n, 1), "workspace", 256,
        ir.MemSpan(ir.PhysicalBuffer("workspace:result", "workspace", size, 256), 0, size),
    )
    abi = describe_local_buffer_abi(buffer)
    domain = _scalar_last_axis_domain(abi, "local_n_offsets", owner="test")
    row_stride = 17
    assert emit_global_scalar_offset(
        {"scalar_storage_strides": (row_stride, 1)}, (domain["global_scalar"], "0"),
        bounded_vars={"local_n_offsets": domain["capacity"]},
    ) == f"local_n_offsets * {row_stride}"


@pytest.mark.parametrize("storage_kind", ["canonical_global", "compact_per_owner"])
@pytest.mark.parametrize("split", [ir.SBP.split_contiguous((0,)), ir.SBP.split_block_cyclic((0,), 2)])
def test_split_vector_view_index_and_active_tail(storage_kind, split):
    rows, columns, lanes, row_stride = 2, 10, 4, 13
    distributed = ir.DistributedType(ir.tensor_type(VECTOR, (rows, columns)),
                                    (ir.SBP.broadcast(), split), ir.Placement((2,), "x", "b"))
    compact = storage_kind == "compact_per_owner"
    component = ir.local_tensor_type(distributed).shape if compact else distributed.tensor.shape
    span = prod(dim.fixed_value for dim in component) * VECTOR.itemsize
    stride_bytes = rows * row_stride * VECTOR.itemsize
    buffer = ir.BufferDescriptor(
        "view", VECTOR, (rows, columns), (row_stride, 1), "workspace", 256,
        ir.MemSpan(ir.PhysicalBuffer("workspace:view", "workspace", 2 * stride_bytes, 256), 0, span),
        distributed_type=distributed, distributed_storage_kind=ir.DistributedBufferStorageKind(storage_kind),
        owner_stride_bytes=stride_bytes if compact else None,
    )
    abi = describe_local_buffer_abi(buffer)
    domain = _scalar_local_domain(abi, "offsets", bounded=True)
    offset = _expression(emit_local_scalar_offset(
        abi, domain["local_coordinates"], lane_coordinate=domain["lane_coordinate"], bounded_vars=domain["bounded_vars"]
    ))
    active = _expression(domain["active"])
    tl = SimpleNamespace(minimum=min, maximum=max)
    for owner in range(2):
        bound = distributed_buffer_abi(buffer, owner)
        local_rows, local_columns = bound.local_capacity_shape
        assert domain["capacity"] == local_rows * local_columns * lanes
        for row, column, lane in product(range(local_rows), range(local_columns), range(lanes)):
            bindings = {"offsets": (row * local_columns + column) * lanes + lane, "shard_coord0": owner, "tl": tl}
            assert bool(active(**bindings)) == (row < bound.active_shape[0] and column < bound.active_shape[1])
            expected = (bound.storage_axis_coordinate(0, row) * row_stride
                        + bound.storage_axis_coordinate(1, column)) * lanes + lane
            assert offset(**bindings) == expected


@pytest.mark.parametrize("case", ["slice", "strided", "pad", "reverse"])
def test_transform_offsets_and_masks_match_every_coordinate(case):
    module = Compiler(CompileOptions(target="ascend-910")).compile(_graph(case)).module
    call, = describe_tir_package(module)["render_calls"]
    source = _expression(call["source_offset"])
    result = _expression(call["result_offset"])
    input_active = _expression(call["input_active"])
    tl = SimpleNamespace(where=lambda mask, valid, invalid: valid if mask else invalid)
    for offset in range(call["capacity"]):
        column, lane = divmod(offset, 4)
        input_column = {"slice": column + 1, "strided": column * 2 + 1,
                        "pad": column, "reverse": 8192 - column}[case]
        valid = 0 <= input_column < 8194
        assert bool(input_active(offsets=offset)) == valid
        assert source(offsets=offset, tl=tl) == (input_column if valid else 0) * 4 + lane
        assert result(offsets=offset) == offset


def test_concat_task_dispatch_covers_unequal_input_tails_on_smaller_topology(tmp_path):
    options = CompileOptions(target="ascend-910", topology="ascend-910b-20aic")
    module = Compiler(options).compile(_graph("concat_tail")).module
    call, = describe_tir_package(module)["render_calls"]
    package = render_triton_package(module, tmp_path)
    tasks = 40
    assert package["kernels"][0]["grid"] == [tasks, 1, 1]
    assert call["total_tiles"] > tasks
    seen = set()
    for task in range(tasks):
        for tile in range(task, call["total_tiles"], tasks):
            i, entry = next((i, entry) for i, entry in enumerate(call["entries"]) if tile < entry["tile_end"])
            src = _expression(entry["input_offset"])
            dst = _expression(entry["output_offset"])
            start = (tile - entry["tile_start"]) * call["tile"]
            width = CONCAT_TAIL_WIDTHS[i]
            for offset in range(start, min(start + call["tile"], entry["capacity"])):
                row, column = divmod(offset, width * 4)
                expected = row * sum(CONCAT_TAIL_WIDTHS) * 4 + (CONCAT_TAIL_WIDTHS[0] * 4 if i else 0) + column
                assert src(_fm_offsets=offset) == offset
                assert dst(_fm_offsets=offset) == expected
                assert expected not in seen
                seen.add(expected)
    assert seen == set(range(3 * sum(CONCAT_TAIL_WIDTHS) * 4))
