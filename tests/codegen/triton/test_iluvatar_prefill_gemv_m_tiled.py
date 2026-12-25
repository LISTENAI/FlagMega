# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Unit, codegen AST, boundary, and negative tests for CoreX M-tiled prefill row-GEMV."""

from __future__ import annotations

import ast
from copy import deepcopy

import pytest

from flagmega.codegen.triton.renderers.matmul import dense
from flagmega.codegen.triton.templates import KernelTemplateSpec, TritonTemplateRegistry
from flagmega.errors import CodegenError
from flagmega.ir import DistributedType, DType, Placement, VectorType, tensor_type
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
from flagmega.ir.types.dim_expr import DimVar, ceil_div
from flagmega.ir.types.distributed_type import SBP

OWNER = Placement((1,), "x", "b")
TOKENS = DimVar("tokens", 2, 2048)
BM2_SHAPES = (
    (2048, 12288),
    (4096, 2048),
    (2048, 8192),
    (256, 8192),
)


def _distributed(dtype, shape, *, placement=OWNER, policies=None):
    tensor = tensor_type(dtype, shape)
    axis_policies = (SBP.broadcast(), SBP.broadcast()) if policies is None else policies
    return DistributedType(tensor, axis_policies, placement)


def _qkvz_types(rows, *, k=2048, n=12288, result_lanes=(8,), placement=OWNER):
    source = _distributed(DType.BFLOAT16, (rows, k), placement=placement)
    weight = _distributed(VectorType(DType.BFLOAT16, (8, 2, 8)), (k // 16, n // 8), placement=placement)
    result_dtype = VectorType(DType.BFLOAT16, result_lanes) if result_lanes else DType.BFLOAT16
    result_cols = n // result_lanes[0] if result_lanes else n
    result = _distributed(result_dtype, (rows, result_cols), placement=placement)
    return source, weight, result


def _buffer_abi(dist_type, *, active_rows_expr=None):
    tensor = dist_type.tensor
    dtype = tensor.dtype
    lanes = dtype.lanes if isinstance(dtype, VectorType) else ()
    scalar_dtype = dtype.elem_type.value if lanes else dtype.value
    lane_count = dtype.lane_count if lanes else 1
    capacity_shape = [axis.maximum if isinstance(axis, DimVar) else axis.fixed_value for axis in tensor.shape]
    active_exprs = [
        active_rows_expr if active_rows_expr is not None else str(capacity_shape[0]),
        str(capacity_shape[1]),
    ]
    itemsize = 2 if scalar_dtype == "bfloat16" else 4
    abi = {
        "distributed_type": dist_type.to_data(),
        "coordinate_space": "local",
        "storage": "parameter",
        "storage_kind": "replicated",
        "memory_sharing_scope": "chip",
        "owner_count": 1,
        "placement_owner_count": 1,
        "component_stride_scalar_elements": 0,
        "pool_byte_offset": 0,
        "pool_scope_stride_bytes": 0,
        "logical_shape": list(capacity_shape),
        "logical_shape_data": [axis.to_data() for axis in tensor.shape],
        "local_capacity_shape": list(capacity_shape),
        "active_shape_expressions": active_exprs,
        "logical_coordinate_expressions": ["local_coord_0", "local_coord_1"],
        "storage_coordinate_expressions": ["local_coord_0", "local_coord_1"],
        "scalar_dtype": scalar_dtype,
        "scalar_itemsize": itemsize,
        "scalar_lane_shape": list(lanes),
        "scalar_lane_count": lane_count,
        "scalar_storage_strides": [capacity_shape[1] * lane_count, lane_count],
    }
    if active_rows_expr is not None:
        abi["active_shape_data"] = [axis.to_data() for axis in tensor.shape]
    return abi


def _raw_packed_call(
    rows, *, k=2048, n=12288, result_lanes=(8,), tile_n=64, block_k=256, corex_dynamic=True, task_mapping=None,
):
    source_type, weight_type, result_type = _qkvz_types(rows, k=k, n=n, result_lanes=result_lanes)
    active_rows = "dim_tokens" if isinstance(rows, DimVar) else None
    if task_mapping is None:
        tiles = dense.corex_packed_projection_tiles(source_type, weight_type, result_type, tile_n)
        assert tiles is not None
        task_mapping = tiles[0].to_data()
    return {
        "call": "qkvz_proj",
        "family": "dense_matmul",
        "variant": "packed_k_major_gemv",
        "semantic_op": "ftt.packed_matmul",
        "semantic_attrs": {},
        "facts": {},
        "platform": "iluvatar",
        "corex_dynamic": corex_dynamic,
        "parameters": {
            "packed_layout": "k_major_n8_k16",
            "tile_n": tile_n,
            "block_k": block_k,
            "task_mapping": task_mapping,
        },
        "inputs": [
            {
                "formal": "lhs",
                "buffers": [
                    {"runtime_argument": "lhs_ptr", "abi": _buffer_abi(source_type, active_rows_expr=active_rows)}
                ],
            },
            {
                "formal": "weight",
                "buffers": [{"runtime_argument": "weight_ptr", "abi": _buffer_abi(weight_type)}],
            },
        ],
        "outputs": [
            {
                "formal": "result",
                "buffers": [
                    {"runtime_argument": "result_ptr", "abi": _buffer_abi(result_type, active_rows_expr=active_rows)}
                ],
            },
        ],
        "workspaces": [],
    }


def _render_iluvatar_packed_gemv(call, *, num_warps=4):
    registry = TritonTemplateRegistry()
    spec = KernelTemplateSpec("dense_matmul", "packed_k_major_gemv", "iluvatar", "bi_v150")
    render_call = {
        **call,
        "symbol": "_flagmega_test_qkvz",
        "family": "dense_matmul",
        "variant": "packed_k_major_gemv",
        "signature": "lhs_ptr, weight_ptr, result_ptr, dim_tokens",
        "internal_grid_barriers": 0,
    }
    rendered = registry.render_kernel(
        spec,
        {
            "render_calls": [render_call],
            "distributed_entry": False,
            "mesh_hierarchy": (1,),
            "num_warps": num_warps,
        },
    )
    return rendered.source


@pytest.mark.parametrize("k,n", BM2_SHAPES)
def test_corex_packed_projection_tiles_qkvz_dynamic_prefill_bm2(k, n):
    expected_n_tiles = n // 64
    for result_lanes in ((8,), ()):
        source, weight, result = _qkvz_types(TOKENS, k=k, n=n, result_lanes=result_lanes)
        tiles = dense.corex_packed_projection_tiles(source, weight, result, 64)
        assert tiles is not None
        recipe, bm, n_tiles = tiles
        assert bm == 2
        assert n_tiles == expected_n_tiles
        assert recipe == TaskLaunchRecipe(ceil_div(TOKENS, 2) * expected_n_tiles, 1, "ordinary")
        assert recipe.grid_upper_bound == (1024 * expected_n_tiles, 1, 1)
        for token_count in (2, 3, 4, 5, 17, 2047, 2048):
            assert recipe.resolve(sm_count=16, runtime_dims={"tokens": token_count}) == (
                (-(-token_count // 2)) * expected_n_tiles, 1, 1,
            )


def test_corex_packed_projection_tiles_decode_and_other_shapes_unchanged():
    for k, n in BM2_SHAPES:
        expected_n_tiles = n // 64
        source, weight, result = _qkvz_types(1, k=k, n=n)
        tiles = dense.corex_packed_projection_tiles(source, weight, result, 64)
        assert tiles == (TaskLaunchRecipe(expected_n_tiles, 1, "ordinary"), 1, expected_n_tiles)

    other_shapes = (
        (8192, 256),
        (8192, 264),
        (2048, 128),
        (2048, 512),
        (2048, 2048),
    )
    for k, n in other_shapes:
        source, weight, result = _qkvz_types(TOKENS, k=k, n=n)
        tiles = dense.corex_packed_projection_tiles(source, weight, result, 64)
        assert tiles is not None
        recipe, bm, n_tiles = tiles
        expected_n_tiles = (n + 63) // 64
        assert bm == 1
        assert n_tiles == expected_n_tiles
        assert recipe == TaskLaunchRecipe(TOKENS * expected_n_tiles, 1, "ordinary")

    lm_source = _distributed(DType.BFLOAT16, (1, 2048))
    lm_weight = _distributed(VectorType(DType.BFLOAT16, (8, 2, 8)), (128, 31040))
    lm_result = _distributed(DType.FLOAT32, (1, 248320))
    assert dense.corex_packed_projection_tiles(lm_source, lm_weight, lm_result, 64) == (
        TaskLaunchRecipe(3880, 1, "ordinary"), 1, 3880,
    )
    lm_dynamic_source = _distributed(DType.BFLOAT16, (TOKENS, 2048))
    lm_dynamic_result = _distributed(DType.FLOAT32, (TOKENS, 248320))
    assert dense.corex_packed_projection_tiles(lm_dynamic_source, lm_weight, lm_dynamic_result, 64) is None


@pytest.mark.parametrize("k,n", BM2_SHAPES)
def test_corex_prefill_gemv_bm_tunable_constant_and_negative_validation(monkeypatch, k, n):
    expected_n_tiles = n // 64
    source, weight, result = _qkvz_types(TOKENS, k=k, n=n)

    monkeypatch.setattr(dense, "_COREX_PREFILL_GEMV_BM", 1)
    assert dense.corex_packed_projection_tiles(source, weight, result, 64) == (
        TaskLaunchRecipe(TOKENS * expected_n_tiles, 1, "ordinary"), 1, expected_n_tiles,
    )

    monkeypatch.setattr(dense, "_COREX_PREFILL_GEMV_BM", 4)
    recipe, bm, n_tiles = dense.corex_packed_projection_tiles(source, weight, result, 64)
    assert (bm, n_tiles) == (4, expected_n_tiles)
    assert recipe == TaskLaunchRecipe(ceil_div(TOKENS, 4) * expected_n_tiles, 1, "ordinary")
    assert recipe.grid_upper_bound == (512 * expected_n_tiles, 1, 1)

    monkeypatch.setattr(dense, "_COREX_PREFILL_ROW_GEMV_DIAGNOSTIC", False)
    if (k, n) in dense._COREX_BF16_DOT_SHAPES:
        assert dense.corex_packed_projection_tiles(source, weight, result, 64) == (
            TaskLaunchRecipe(ceil_div(TOKENS, 32) * expected_n_tiles, 1, "ordinary"), 32, expected_n_tiles,
        )
    else:
        assert dense.corex_packed_projection_tiles(source, weight, result, 64) == (
            TaskLaunchRecipe(TOKENS * expected_n_tiles, 1, "ordinary"), 1, expected_n_tiles,
        )

    monkeypatch.setattr(dense, "_COREX_PREFILL_ROW_GEMV_DIAGNOSTIC", True)
    for bad_bm in (0, -2, True, "2"):
        monkeypatch.setattr(dense, "_COREX_PREFILL_GEMV_BM", bad_bm)
        with pytest.raises(CodegenError, match="positive integer"):
            dense.corex_packed_projection_tiles(source, weight, result, 64)


def test_corex_packed_projection_tiles_negative_contracts():
    multi_cta = Placement((4, 4), "yx", "bb")
    source, weight, result = _qkvz_types(TOKENS, placement=multi_cta)
    assert dense.corex_packed_projection_tiles(source, weight, result, 64) is None

    other_var = DimVar("seq", 2, 2048)
    source, weight, result = _qkvz_types(other_var)
    assert dense.corex_packed_projection_tiles(source, weight, result, 64) is None

    too_wide = DimVar("tokens", 2, 4096)
    source, weight, result = _qkvz_types(too_wide)
    assert dense.corex_packed_projection_tiles(source, weight, result, 64) is None

    source, weight, result = _qkvz_types(TOKENS, k=2048, n=4096)
    assert dense.corex_packed_projection_tiles(source, weight, result, 64) is None

    bad_source = _distributed(DType.FLOAT16, (TOKENS, 2048))
    _, weight, result = _qkvz_types(TOKENS)
    assert dense.corex_packed_projection_tiles(bad_source, weight, result, 64) is None


@pytest.mark.parametrize("k,n", BM2_SHAPES)
def test_corex_packed_launch_rendering_and_negative_validation(k, n):
    expected_n_tiles = n // 64
    for result_lanes in ((8,), ()):
        raw = _raw_packed_call(TOKENS, k=k, n=n, result_lanes=result_lanes)
        call = dense._dense_matmul_core(raw)
        assert call["corex_prefill_gemv_bm"] == 2
        assert call["corex_projection_n_tiles"] == expected_n_tiles
        assert call["local_k_capacity"] == k
        assert call["local_n_capacity"] == n
        assert call["block_k"] == 256
        assert call["tile_n"] == 64
        assert call["requires_task_launch"] is True
        assert not call.get("corex_prefill_bf16")
        assert len(call["corex_prefill_gemv_rows"]) == 2
        assert [row["index"] for row in call["corex_prefill_gemv_rows"]] == [0, 1]
        for row_idx in (0, 1):
            row = call["corex_prefill_gemv_rows"][row_idx]
            assert f"dense_local_m_{row_idx}" in row["source_offset"]
            assert f"dense_local_m_{row_idx}" in row["result_offset"]
            if result_lanes:
                assert "// 8" in row["result_offset"]
                assert "% 8" in row["result_offset"]
            else:
                assert "// 8" not in row["result_offset"]

    # Decode M=1 stays single-row BM=1 without M-tiled metadata.
    decode_call = dense._dense_matmul_core(_raw_packed_call(1, k=k, n=n, corex_dynamic=False))
    assert "corex_prefill_gemv_bm" not in decode_call
    assert decode_call["corex_projection_n_tiles"] == expected_n_tiles
    assert decode_call["requires_task_launch"] is True

    # Stale BM=1 task mapping must be rejected when BM=2 is active.
    stale_mapping = TaskLaunchRecipe(TOKENS * expected_n_tiles, 1, "ordinary").to_data()
    with pytest.raises(CodegenError, match="matching tile geometry"):
        dense._dense_matmul_core(_raw_packed_call(TOKENS, k=k, n=n, task_mapping=stale_mapping))

    # Malformed task mapping must be rejected.
    with pytest.raises(CodegenError, match="valid ordinary task mapping"):
        dense._dense_matmul_core(_raw_packed_call(TOKENS, k=k, n=n, task_mapping={"schema": "invalid"}))

    # Missing corex_dynamic on dynamic prefill must be rejected (no silent BM=2 grid / BM=1 body mismatch).
    with pytest.raises(CodegenError, match="matching tile geometry"):
        dense._dense_matmul_core(_raw_packed_call(TOKENS, k=k, n=n, corex_dynamic=False))

    # Fused / post_ops projections must be rejected.
    raw = _raw_packed_call(TOKENS, k=k, n=n)
    fused = deepcopy(raw)
    fused["semantic_attrs"] = {"fused_reduce": "sum"}
    with pytest.raises(CodegenError, match="complete, unfused"):
        dense._dense_matmul_core(fused)

    # Non-identity storage strides must be rejected.
    bad_stride = deepcopy(raw)
    bad_stride["inputs"][0]["buffers"][0]["abi"]["scalar_storage_strides"] = [k * 2, 1]
    with pytest.raises(CodegenError, match="matching tile geometry"):
        dense._dense_matmul_core(bad_stride)

    # Non-identity logical coordinates must be rejected for M-tiled GEMV.
    bad_logical = deepcopy(raw)
    bad_logical["inputs"][0]["buffers"][0]["abi"]["logical_coordinate_expressions"] = [
        "local_coord_0",
        "local_coord_1 + local_coord_0",
    ]
    with pytest.raises(CodegenError, match="row-independent"):
        dense._dense_matmul_core(bad_logical)


@pytest.mark.parametrize("k,n", BM2_SHAPES)
def test_prefill_gemv_m_tiled_template_ast_per_shape(k, n):
    n_tiles = n // 64
    for result_lanes in ((8,), ()):
        call = dense._dense_matmul_core(_raw_packed_call(TOKENS, k=k, n=n, result_lanes=result_lanes))
        source = _render_iluvatar_packed_gemv(call, num_warps=4)
        tree = ast.parse(source)
        compile(source, f"<bm2-k{k}-n{n}>", "exec")
        assert "tle." not in source
        assert "tl.dot(" not in source
        assert f"dense_m_base = (dense_pid // {n_tiles}) * 2" in source
        assert f"dense_local_n_start = (dense_pid % {n_tiles}) * 64" in source
        assert "dense_local_m_0 = dense_m_base" in source
        assert "dense_local_m_1 = dense_m_base + 1" in source
        assert "dense_weight_f32 = dense_weight_value.to(tl.float32)" in source
        assert "dense_weight_k_mask" not in source
        assert "dense_weight_n_mask" not in source

        fn = next(
            node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "_flagmega_test_qkvz"
        )
        loops = [node for node in fn.body if isinstance(node, ast.For)]
        assert len(loops) == 1
        assert ast.dump(loops[0].iter) == ast.dump(ast.parse(f"tl.range(0, {k}, 256)", mode="eval").body)

        weight_loads = [
            node for node in ast.walk(fn)
            if isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "dense_weight_value"
        ]
        assert len(weight_loads) == 1
        assert isinstance(weight_loads[0].value, ast.Call)
        assert all(kw.arg != "mask" for kw in weight_loads[0].value.keywords)
        assert "dense_local_m_" not in ast.unparse(weight_loads[0])

        zeros_targets = [
            node.targets[0].id for node in ast.walk(fn)
            if isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id.startswith("dense_acc_")
        ]
        assert zeros_targets == ["dense_acc_0", "dense_acc_1"]

        sum_calls = [
            node for node in ast.walk(fn)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "sum"
        ]
        assert len(sum_calls) == 2

        store_calls = [
            node for node in ast.walk(fn)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "store"
        ]
        assert len(store_calls) == 2
        for row_idx, store in enumerate(store_calls):
            assert any(kw.arg == "mask" for kw in store.keywords)
            if result_lanes:
                expected_dest = (
                    f"result_ptr + (dense_local_m_{row_idx} * {n} "
                    "+ (dense_local_n_offsets // 8) * 8 + dense_local_n_offsets % 8)"
                )
            else:
                expected_dest = f"result_ptr + (dense_local_m_{row_idx} * {n} + dense_local_n_offsets * 1)"
            assert ast.dump(store.args[0]) == ast.dump(ast.parse(expected_dest, mode="eval").body)
        assert "dense_local_m_0 < (dim_tokens)" in source
        assert "dense_local_m_1 < (dim_tokens)" in source


def test_prefill_gemv_m_tiled_template_ast_and_n_tail_mask(monkeypatch):
    # Non-divisible N boundary test (8192x264, 264 % 64 == 8): N-only mask on weight load,
    # and N + row masks on both per-row stores.
    monkeypatch.setattr(dense, "_COREX_PREFILL_GEMV_SHAPES", frozenset({(8192, 264)}))
    tail_call = dense._dense_matmul_core(_raw_packed_call(TOKENS, k=8192, n=264))
    tail_source = _render_iluvatar_packed_gemv(tail_call, num_warps=4)
    tail_tree = ast.parse(tail_source)
    compile(tail_source, "<tail-n264-bm2>", "exec")
    assert "tle." not in tail_source
    assert "dense_weight_n_mask = dense_local_n_offsets < 264" in tail_source
    tail_fn = next(
        node for node in tail_tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_flagmega_test_qkvz"
    )
    tail_weight_loads = [
        node for node in ast.walk(tail_fn)
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == "dense_weight_value"
    ]
    assert len(tail_weight_loads) == 1
    weight_mask_kw = [kw for kw in tail_weight_loads[0].value.keywords if kw.arg == "mask"]
    assert len(weight_mask_kw) == 1
    weight_mask_src = ast.unparse(weight_mask_kw[0].value)
    assert "dense_weight_n_mask" in weight_mask_src
    assert "dense_local_m" not in weight_mask_src
    assert "dense_local_n_offsets < 264" in tail_source
    assert "dense_local_m_0 < (dim_tokens)" in tail_source
    assert "dense_local_m_1 < (dim_tokens)" in tail_source

    # Setting _COREX_PREFILL_GEMV_BM = 1 restores the single-row template cleanly.
    monkeypatch.setattr(dense, "_COREX_PREFILL_GEMV_SHAPES", frozenset(BM2_SHAPES))
    monkeypatch.setattr(dense, "_COREX_PREFILL_GEMV_BM", 1)
    for k, n in BM2_SHAPES:
        bm1_call = dense._dense_matmul_core(_raw_packed_call(TOKENS, k=k, n=n))
        bm1_source = _render_iluvatar_packed_gemv(bm1_call, num_warps=4)
        ast.parse(bm1_source)
        assert "dense_m_base" not in bm1_source
        assert "dense_acc_0" not in bm1_source
        assert "dense_accumulator = tl.zeros(" in bm1_source
