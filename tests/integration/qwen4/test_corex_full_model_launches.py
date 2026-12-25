# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Opt-in compile-only launch coverage for the trusted 40-layer imported IR."""

import ast
import json
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from textwrap import dedent

import pytest

from flagmega.abi.package.runtime_binding import describe_function_runtime_binding
from flagmega.codegen.triton.renderers.matmul.matmul import _dense_matmul_call
from flagmega.codegen.triton.renderers.moe.routes import sparse_experts_routes_call
from flagmega.errors import CodegenError
from flagmega.ir import load_module
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
from flagmega.ir.types.dim_expr import DimVar, ceil_div


def read_launches(artifact):
    source = (artifact / "generated_kernels.py").read_text()
    line = next(line for line in source.splitlines() if line.startswith("FLAGMEGA_KERNEL_PROGRAMS = "))
    return ast.literal_eval(line.split(" = ", 1)[1]), source


def assert_ordinary_tiles(launch, upper, tile, tasks):
    assert launch["execution_mesh"]["kind"] == "dynamic", launch["calls"]
    assert launch["data_placement"] == {"name": "x", "hierarchy": [1], "hierarchy_levels": "b"}
    assert launch["program_kind"] == "ordinary"
    assert launch.get("tasks_per_owner", 1) == 1
    assert launch["requires_grid_wide_sync"] is False
    assert launch["grid"] == [tasks(upper), 1, 1]
    recipe = TaskLaunchRecipe.from_data(launch["launch_recipe"])
    assert recipe.tile_size == tile
    for tokens in (1,) if upper == 1 else (2, 3, 4, 5, 31, 32, 33, 34, 2047, 2048):
        assert recipe.resolve(sm_count=1, runtime_dims={"tokens": tokens}) == (tasks(tokens), 1, 1)


def router_launches(artifact):
    launches, source = read_launches(artifact)
    builds = re.split(r"^def _flagmega_build_(\w+)\(\):\n", source, flags=re.M)
    bodies = dict(zip(builds[1::2], builds[2::2], strict=True))
    for launch in launches:
        if not any("_router_logits" in call for call in launch["calls"]):
            continue
        assert len(launch["calls"]) == 1
        entry = launch["entry_symbol"]
        namespace = bodies[entry]
        node, = launch["calls"]
        callee = re.search(
            rf"# tir.call {re.escape(node)} -> dense_matmul/gemv [^\n]*\n +(_flagmega_\w+)\(",
            namespace.split(f"    def {entry}(", 1)[1],
        )[1]
        body = namespace.split(f"    def {callee}(", 1)[1].partition("\n    #")[0]
        yield launch, body


def assert_router_coverage(artifact, bucket):
    routers = list(router_launches(artifact))
    assert [launch["call_path"] for launch, _ in routers] == [[f"layer_{i}_call"] for i in range(40)]
    for launch, body in routers:
        assert_ordinary_tiles(launch, 2048 if bucket == "prefill" else 1, 1, lambda tokens: tokens * 16)
        assert launch["num_warps"] == 4
        assert "dense_pid = tl.program_id(0)" in body
        assert "dense_local_n_start = (dense_pid % 16) * 16" in body
        if bucket == "prefill":
            assert "dense_local_m = dense_pid // 16" in body
        assert re.search(r"tl\.zeros\(\s*\(16, 128\), tl\.float32\s*\)", body)
        assert re.search(r"tl\.range\(\s*0, 2048, 128\s*\)", body)
        assert re.search(
            r"dense_accumulator \+= \(\s*dense_weight_value\.to\(tl\.float32\)"
            r" \* dense_source_value\[None, :\]\.to\(tl\.float32\)\s*\)\.to\(tl\.float32\)",
            body,
        )
        assert body.count("tl.range(") == body.count("tl.sum(") == body.count("tl.store(") == 1
        assert "dense_result = tl.sum(dense_accumulator, axis=1)" in body
        assert "dense_result.to(tl.float32)" in body


def assert_router_mapping_admission(checkpoint):
    module = load_module(checkpoint)
    for function in ("decode_linear_gguf_0", "decode_qsa_gguf_3"):
        binding = describe_function_runtime_binding(module, function_name=function)
        call, = [call for call in binding["call_abi"]["kernel_calls"] if "_router_logits" in call["call"]]
        raw = {**call, "platform": "iluvatar"}
        parameters = dict(raw["parameters"])
        recipe = parameters.pop("task_mapping")
        tiled = _dense_matmul_call(raw)
        assert tiled.pop("corex_projection_n_tiles") == 16
        assert tiled.pop("requires_task_launch") is True
        assert tiled.pop("task_launch_recipe") == recipe
        assert _dense_matmul_call({**raw, "parameters": parameters}) == tiled
        with pytest.raises(CodegenError, match="complete ordinary router task mapping"):
            _dense_matmul_call({**raw, "parameters": {
                **parameters, "task_mapping": {**recipe, "tile_size": 2},
            }})
        with pytest.raises(CodegenError, match="complete ordinary router task mapping"):
            _dense_matmul_call({**raw, "platform": "nvidia"})


def packed_projections(artifact):
    launches, source = read_launches(artifact)
    builds = re.split(r"^def _flagmega_build_(\w+)\(\):\n", source, flags=re.M)
    bodies = dict(zip(builds[1::2], builds[2::2], strict=True))
    for launch in launches:
        entry = launch["entry_symbol"]
        namespace = bodies[entry]
        marker = re.search(
            r"# tir.call (\S+) -> dense_matmul/packed_k_major_gemv [^\n]*\n +(_flagmega_\w+)\(",
            namespace.split(f"    def {entry}(", 1)[1],
        )
        if marker is None:
            continue
        node, callee = marker.groups()
        assert launch["calls"] == [node]
        body = namespace.split(f"    def {callee}(", 1)[1].partition("\n    #")[0]
        function = ast.parse(dedent(f"    def {callee}({body}")).body[0]
        yield (node, tuple(launch["call_path"])), launch, body, function.body[3:]


_MESH_COORDINATE_NAMES = frozenset({
    "shard_coord0", "shard_index", "block_index", "_flagmega_task_index",
})


def _expr_dump(expression):
    return ast.dump(ast.parse(expression, mode="eval").body)


def _eval_host_grid_expr(node, env):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return env[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_eval_host_grid_expr(node.operand, env)
    if isinstance(node, ast.BinOp):
        left = _eval_host_grid_expr(node.left, env)
        right = _eval_host_grid_expr(node.right, env)
        if isinstance(node.op, ast.FloorDiv):
            return left // right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Add):
            return left + right
    if isinstance(node, ast.Tuple):
        return tuple(_eval_host_grid_expr(item, env) for item in node.elts)
    raise AssertionError(f"Unexpected host grid AST node: {ast.dump(node)}")


def assert_host_grid(source, symbol, tasks, token_counts):
    matches = re.findall(
        rf"^def _flagmega_grid_{re.escape(symbol)}\([^\n]*\):\n    return [^\n]+$",
        source,
        flags=re.M,
    )
    assert len(matches) == 1, symbol
    grid_func = ast.parse(matches[0]).body[0]
    assert isinstance(grid_func, ast.FunctionDef)
    assert len(grid_func.body) == 1
    assert isinstance(grid_func.body[0], ast.Return)
    for tokens in token_counts:
        assert _eval_host_grid_expr(grid_func.body[0].value, {"dim_tokens": tokens}) == (
            tasks(tokens), 1, 1,
        )


def assert_result_mask_expr(node, row, width):
    assert isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitAnd)
    assert ast.dump(node.left) == _expr_dump(f"dense_local_n_offsets < {width}")
    active = node.right
    assert isinstance(active, ast.BinOp) and isinstance(active.op, ast.BitAnd)
    assert ast.dump(active.left) == _expr_dump(f"dense_local_m_{row} < dim_tokens")
    col_bound = active.right
    if ast.dump(col_bound) == _expr_dump(f"dense_local_n_offsets < {width}"):
        return
    assert isinstance(col_bound, ast.Compare)
    assert len(col_bound.ops) == 1 and isinstance(col_bound.ops[0], ast.Lt)
    assert isinstance(col_bound.left, ast.BinOp) and isinstance(col_bound.left.op, ast.FloorDiv)
    assert ast.dump(col_bound.left.left) == _expr_dump("dense_local_n_offsets")
    assert isinstance(col_bound.left.right, ast.Constant) and type(col_bound.left.right.value) is int
    assert isinstance(col_bound.comparators[0], ast.Constant) and type(col_bound.comparators[0].value) is int
    lanes = col_bound.left.right.value
    assert lanes > 1 and lanes * col_bound.comparators[0].value == width


def assert_prefill_m_tiled_body(body, stmts, width, k, n_tiles):
    assert "tle." not in body
    assert "tl.dot(" not in body
    assert "dense_local_m = " not in body
    assert "dense_accumulator" not in body
    assert body.count("tl.range(") == 1
    assert body.count("dense_weight_value = tl.load(") == 1
    assert body.count("tl.load(") == 3
    assert body.count("tl.sum(") == 2
    assert body.count("tl.store(") == 2

    assigns = {}
    loops = []
    stores = []
    for stmt in stmts:
        if isinstance(stmt, ast.Assign):
            assert len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name)
            name = stmt.targets[0].id
            if name in _MESH_COORDINATE_NAMES:
                continue
            assert name not in assigns, name
            assigns[name] = stmt.value
        elif isinstance(stmt, ast.For):
            loops.append(stmt)
        elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            assert ast.dump(stmt.value.func) == _expr_dump("tl.store")
            stores.append(stmt.value)
        else:
            raise AssertionError(f"Unexpected statement in M-tiled projection body: {ast.dump(stmt)}")

    assert ast.dump(assigns["dense_pid"]) == _expr_dump("tl.program_id(0)")
    assert ast.dump(assigns["dense_m_base"]) == _expr_dump(f"(dense_pid // {n_tiles}) * 2")
    assert ast.dump(assigns["dense_local_n_start"]) == _expr_dump(f"(dense_pid % {n_tiles}) * 64")
    assert ast.dump(assigns["dense_local_m_0"]) == _expr_dump("dense_m_base")
    assert ast.dump(assigns["dense_local_m_1"]) == _expr_dump("dense_m_base + 1")
    assert ast.dump(assigns["dense_local_n_offsets"]) == _expr_dump("dense_local_n_start + tl.arange(0, 64)")
    global_n_expr = ast.unparse(assigns["dense_global_n"])
    assert "dense_local_n_offsets" in global_n_expr
    assert "dense_local_m" not in global_n_expr
    for row in (0, 1):
        assert ast.dump(assigns[f"dense_acc_{row}"]) == _expr_dump("tl.zeros((64, 256), tl.float32)")

    assert len(loops) == 1
    loop = loops[0]
    assert isinstance(loop.target, ast.Name) and loop.target.id == "dense_local_k_start"
    assert ast.dump(loop.iter) == _expr_dump(f"tl.range(0, {k}, 256)")
    loop_assigns = {}
    loop_augs = {}
    for stmt in loop.body:
        if isinstance(stmt, ast.Assign):
            assert len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name)
            name = stmt.targets[0].id
            assert name not in loop_assigns, name
            loop_assigns[name] = stmt.value
        elif isinstance(stmt, ast.AugAssign):
            assert isinstance(stmt.target, ast.Name) and isinstance(stmt.op, ast.Add)
            name = stmt.target.id
            assert name not in loop_augs, name
            loop_augs[name] = stmt.value
        else:
            raise AssertionError(f"Unexpected statement in M-tiled projection loop: {ast.dump(stmt)}")

    assert ast.dump(loop_assigns["dense_local_k_offsets"]) == _expr_dump(
        "dense_local_k_start + tl.arange(0, 256)"
    )
    assert ast.dump(loop_assigns["dense_global_k"]) == _expr_dump("dense_local_k_offsets")

    weight_load = loop_assigns["dense_weight_value"]
    assert isinstance(weight_load, ast.Call)
    assert ast.dump(weight_load.func) == _expr_dump("tl.load")
    assert len(weight_load.args) == 1 and not weight_load.keywords
    weight_addr = ast.unparse(weight_load.args[0])
    assert "dense_local_m" not in weight_addr
    assert "dim_tokens" not in weight_addr
    assert "dense_global_n" in weight_addr or "dense_local_n_offsets" in weight_addr
    assert "dense_global_k" in weight_addr or "dense_local_k_offsets" in weight_addr
    assert ast.dump(loop_assigns["dense_weight_f32"]) == _expr_dump("dense_weight_value.to(tl.float32)")

    assert len(stores) == 2
    for row in (0, 1):
        other_row = 1 - row
        assert ast.dump(loop_assigns[f"dense_source_mask_{row}"]) == _expr_dump(
            f"(dense_local_k_offsets < {k}) & "
            f"((dense_local_m_{row} < dim_tokens) & (dense_local_k_offsets < {k}))"
        )
        source_load = loop_assigns[f"dense_source_value_{row}"]
        assert isinstance(source_load, ast.Call)
        assert ast.dump(source_load.func) == _expr_dump("tl.load")
        assert len(source_load.args) == 1
        source_kwargs = {kw.arg: ast.dump(kw.value) for kw in source_load.keywords}
        assert source_kwargs == {
            "mask": _expr_dump(f"dense_source_mask_{row}"),
            "other": _expr_dump("0.0"),
        }
        source_addr = ast.unparse(source_load.args[0])
        assert f"dense_local_m_{row} * {k}" in source_addr
        assert f"dense_local_m_{other_row}" not in source_addr
        assert "dense_local_k_offsets" in source_addr
        assert ast.dump(loop_augs[f"dense_acc_{row}"]) == _expr_dump(
            f"(dense_weight_f32 * dense_source_value_{row}[None, :].to(tl.float32)).to(tl.float32)"
        )

        assert ast.dump(assigns[f"dense_result_{row}"]) == _expr_dump(f"tl.sum(dense_acc_{row}, axis=1)")
        assert_result_mask_expr(assigns[f"dense_result_mask_{row}"], row, width)
        store_call = stores[row]
        assert len(store_call.args) == 2
        assert ast.dump(store_call.args[1]) == _expr_dump(f"dense_result_{row}.to(tl.bfloat16)")
        store_kwargs = {kw.arg: ast.dump(kw.value) for kw in store_call.keywords}
        assert store_kwargs == {"mask": _expr_dump(f"dense_result_mask_{row}")}
        dest_addr = ast.unparse(store_call.args[0])
        assert f"dense_local_m_{row} * {width}" in dest_addr
        assert f"dense_local_m_{other_row}" not in dest_addr
        assert "dense_local_n_offsets" in dest_addr


def assert_projection_coverage(artifact, bucket):
    counts = Counter()
    hc_down_layers = []
    qkvz_layers = []
    _, source = read_launches(artifact)
    reference = os.environ.get("FLAGMEGA_TEST_QWEN4_LAUNCH_REFERENCE")
    original = (
        {key: (launch, body, stmts)
         for key, launch, body, stmts in packed_projections(Path(f"{reference}-{bucket}"))}
        if reference else None
    )
    m_tiled_shapes = frozenset({(2048, 12288), (4096, 2048), (2048, 8192), (256, 8192)})
    m_tiled_suffixes = frozenset({"_qkvz", "_qg", "_attention_output", "n116", "_hc_up"})
    for key, launch, body, stmts in packed_projections(artifact):
        node, _ = key
        assert "tl.dot(" not in body
        fixed_row = node.startswith(("logits.", "hyper_connection_mixer_"))
        rows = 2048 if bucket == "prefill" and not fixed_row else 1
        suffix, (width, k) = next((suffix, shape) for suffix, shape in (
            ("_hc_down", (264, 8192)), ("_hc_up", (8192, 256)),
            ("_qkvz", (12288, 2048)), ("_qg", (8192, 2048)), ("_attention_output", (2048, 4096)),
            ("n116", (8192, 2048)), ("_ple_value", (2048, 2048)), ("_raw_key", (128, 2048)),
            ("_index_query", (512, 2048)), ("_key", (512, 2048)), ("_value", (512, 2048)),
            ("mixer_down", (256, 8192)), ("mixer_up", (8192, 256)), ("logits", (248320, 2048)),
        ) if node.removesuffix(".vectorized.compute").endswith(suffix))
        decode_hc_down_tn8 = bucket == "decode" and suffix == "_hc_down"
        tile_n = 8 if decode_hc_down_tn8 else 64
        n_tiles = (width + tile_n - 1) // tile_n
        if suffix == "_hc_down":
            hc_down_layers.append(launch["call_path"])
        if suffix == "_qkvz":
            qkvz_layers.append(launch["call_path"])
        m_tiled = bucket == "prefill" and not fixed_row and (k, width) in m_tiled_shapes
        assert m_tiled == (bucket == "prefill" and suffix in m_tiled_suffixes)
        if m_tiled:
            counts[suffix] += 1
            assert rows == 2048
            assert launch["num_warps"] == 4
            assert launch["grid"] == [1024 * n_tiles, 1, 1]
            assert_ordinary_tiles(
                launch, rows, 1, lambda tokens, n_tiles=n_tiles: ((tokens + 1) // 2) * n_tiles,
            )
            expected_recipe = TaskLaunchRecipe(
                ceil_div(DimVar("tokens", 2, 2048), 2) * n_tiles, 1, "ordinary",
            )
            assert TaskLaunchRecipe.from_data(launch["launch_recipe"]) == expected_recipe
            assert_host_grid(
                source,
                launch["symbol"],
                lambda tokens, n_tiles=n_tiles: ((tokens + 1) // 2) * n_tiles,
                (2, 3, 4, 5, 31, 32, 33, 34, 2047, 2048),
            )
            assert_prefill_m_tiled_body(body, stmts, width, k, n_tiles)
        else:
            assert_ordinary_tiles(
                launch, rows, 1, lambda tokens, n_tiles=n_tiles: tokens * n_tiles,
            )
            assert "dense_pid = tl.program_id(0)" in body
            assert "dense_m_base" not in body
            assert "dense_acc_0" not in body
            if fixed_row and bucket == "prefill":
                recipe = TaskLaunchRecipe.from_data(launch["launch_recipe"])
                assert recipe.resolve(sm_count=1, runtime_dims={"tokens": 2048}) == (n_tiles, 1, 1)
            assert f"dense_local_n_start = (dense_pid % {n_tiles}) * {tile_n}" in body
            assert f"dense_local_n_offsets = dense_local_n_start + tl.arange(0, {tile_n})" in body
            if rows > 1:
                assert f"dense_local_m = dense_pid // {n_tiles}" in body
            assert re.search(rf"tl\.range\(\s*0, {k}, 256\s*\)", body)
            assert body.count("tl.range(") == body.count("tl.store(") == 1
            if width % tile_n != 0:
                assert f"dense_local_n_offsets < {width}" in body
            if decode_hc_down_tn8:
                counts[suffix] += 1
                assert launch["num_warps"] == 4
                assert launch["grid"] == [33, 1, 1]
                assert TaskLaunchRecipe.from_data(launch["launch_recipe"]) == TaskLaunchRecipe(33, 1, "ordinary")
                assert width == n_tiles * tile_n == 264
                assert "dense_local_m" not in body
                assert body.count("tl.sum(") == 1
                assert re.search(r"tl\.zeros\(\s*\(8, 256\), tl\.float32\s*\)", body)
                assert re.search(
                    r"dense_accumulator \+= \(\s*dense_weight_value\.to\(tl\.float32\)"
                    r" \* dense_source_value\[None, :\]\.to\(tl\.float32\)\s*\)\.to\(tl\.float32\)",
                    body,
                )
                assert "dense_result = tl.sum(dense_accumulator, axis=1)" in body
                assert "dense_result.to(tl.bfloat16)" in body
            elif suffix == "_hc_down":
                counts[suffix] += 1
                assert launch["num_warps"] == 4
                assert launch["grid"] == [2048 * 5, 1, 1]
                assert re.search(r"tl\.zeros\(\s*\(64, 256\), tl\.float32\s*\)", body)
                assert "dense_result = tl.sum(dense_accumulator, axis=1)" in body
                assert "dense_result.to(tl.bfloat16)" in body
            if suffix in (m_tiled_suffixes | {"mixer_up"}):
                counts[suffix] += 1
                # The same FP32 lane accumulation, final K fold and BF16 store
                # must appear in both buckets.
                assert re.search(r"tl\.zeros\(\s*\(64, 256\), tl\.float32\s*\)", body)
                assert re.search(
                    r"dense_accumulator \+= \(\s*dense_weight_value\.to\(tl\.float32\)"
                    r" \* dense_source_value\[None, :\]\.to\(tl\.float32\)\s*\)\.to\(tl\.float32\)",
                    body,
                )
                assert "dense_result = tl.sum(dense_accumulator, axis=1)" in body
                assert "dense_result.to(tl.bfloat16)" in body
                if rows > 1:
                    loads, store = body.split("tl.store(")
                    assert loads.count("dense_local_m < (dim_tokens)") == 2
                    assert re.search(rf"dense_local_m\)+ \* {k}\b", loads)
                    assert re.search(rf"dense_local_m\)+ \* {width}\b", store)
                    assert f"dense_local_k_offsets < {k}" in loads
                    assert f"dense_local_n_offsets < {width}" in loads
                    assert "mask=dense_k_mask, other=0.0" in loads
                    assert "mask=dense_n_mask[:, None] & dense_k_mask[None, :]" in loads
                    assert "mask=dense_n_mask" in store
        counts["gemv"] += 1
        counts["logits"] += node == "logits.vectorized.compute"
        if original is not None:
            before, original_body, original_stmts = original.pop(key)
            for field in ("argument_bindings", "dynamic_argument_indices", "num_warps", "data_placement"):
                assert launch[field] == before[field], (key, field)
            if "tl.dot(" in original_body:
                assert bucket == "prefill" and suffix in {"_qkvz", "_qg", "_attention_output", "n116"}
                assert "dense_local_m < dim_tokens" in original_body
                assert f"tl.range(0, {k}, 32)" in original_body
                if "dense_pid = tl.program_id(0)" in original_body:
                    assert f"m0 = (dense_pid // {n_tiles}) * 32" in original_body
                    assert f"n0 = (dense_pid % {n_tiles}) * 64" in original_body
                continue
            if m_tiled and "dense_m_base" not in original_body:
                assert "dense_accumulator = tl.zeros(" in original_body
                continue
            if decode_hc_down_tn8 and "tl.arange(0, 64)" in original_body:
                assert "dense_accumulator = tl.zeros(" in original_body
                continue
            if "dense_pid = tl.program_id(0)" not in original_body:
                # A serial reference used M/N loops in place of PID coordinates.
                if rows > 1:
                    original_stmts = original_stmts[0].body
                original_stmts = original_stmts[0].body
                stmts = stmts[3 if rows > 1 else 2:]
            assert [ast.dump(stmt) for stmt in stmts] == [ast.dump(stmt) for stmt in original_stmts], key
    assert counts["gemv"] == 285
    assert {
        suffix: counts[suffix]
        for suffix in ("_hc_down", "_qkvz", "_qg", "_attention_output", "n116", "_hc_up", "mixer_up")
    } == {
        "_hc_down": 80, "_qkvz": 30, "_qg": 10, "_attention_output": 40, "n116": 1, "_hc_up": 80, "mixer_up": 1,
    }
    assert hc_down_layers == [[f"layer_{i}_call"] for i in range(40) for _ in range(2)]
    assert qkvz_layers == [[f"layer_{i}_call"] for i in range(40) if i % 4 != 3]
    assert counts["logits"] == 1
    assert not original


def assert_ple_coverage(launches):
    gate, = (launch for launch in launches if launch["calls"] == ["n146"])
    assert_ordinary_tiles(gate, 2048, 128, lambda tokens: (tokens + 31) // 32)


def assert_route_tiles(launch, body, family, upper, routes):
    dispatch = family == "sparse_experts_dispatch"
    width = routes * 2048 if dispatch else 2048
    assert_ordinary_tiles(launch, upper, 128, lambda tokens: tokens * width // 128)
    assert "_fm_start = tl.program_id(0) * 128" in body
    assert "_fm_offsets = _fm_start + tl.arange(0, 128)" in body
    assert f"_fm_offsets < {upper * width}" in body
    assert f"< ({'dim_tokens' if upper > 1 else '1'})" in body
    assert "for _fm_start" not in body
    assert body.count("tl.store(") == 1
    assert "mask=_fm_mask & ((shard_coord0 == 0))" in body
    if dispatch:
        assert body.count("tl.load(") == 1
        assert "tl.range(" not in body
        assert f"// {width}" in body and "% 2048" in body
        assert "tl.pointer_type(tl.bfloat16)" in body
    else:
        assert body.count("tl.range(") == 1
        assert f"for _fm_route in tl.range(0, {routes}):" in body
        assert body.count("tl.load(") == body.count(".to(tl.float32)") == 2
        assert "_fm_output = tl.full((128,), 0, tl.float32)" in body
        assert "_fm_weighted = _fm_value * _fm_coefficient" in body
        assert "_fm_output += _fm_weighted" in body
        assert ".to(tl.bfloat16)" not in body
        store = body.split("tl.store(", 1)[1]
        assert "tl.pointer_type(tl.bfloat16)" in store and ", _fm_output," in store


def assert_route_mapping_admission(checkpoint):
    module = load_module(checkpoint)
    binding = describe_function_runtime_binding(module, function_name="decode_linear_gguf_0")
    routes = [call for call in binding["call_abi"]["kernel_calls"]
              if call["family"] in {"sparse_experts_dispatch", "sparse_experts_weighted_sum"}]
    assert len(routes) == 4
    for call in routes:
        raw = {**call, "platform": "iluvatar"}
        parameters = dict(raw["parameters"])
        recipe = parameters.pop("task_mapping")
        tiled = sparse_experts_routes_call(raw)
        assert tiled.pop("tiled") is True
        assert tiled.pop("requires_task_launch") is True
        assert tiled.pop("task_launch_recipe") == recipe
        assert sparse_experts_routes_call({**raw, "parameters": parameters}) == {**tiled, "tiled": False}
        with pytest.raises(CodegenError, match="complete ordinary route task mapping"):
            sparse_experts_routes_call({**raw, "parameters": {
                **parameters, "task_mapping": {**recipe, "tile_size": 64},
            }})
        with pytest.raises(CodegenError, match="complete ordinary route task mapping"):
            sparse_experts_routes_call({**raw, "platform": "nvidia"})


_COREX_DSA_DECODE_PHASES = (
    ("score", "_score", [16, 1, 1], 4),
    ("pv", "_pv", [1056, 1, 1], 4),
    ("reduce", "", [32, 1, 1], 4),
)


def _assert_corex_dsa_decode_phase_body(phase, body):
    assert "tle." not in body
    assert "tl.dot(" not in body
    assert "tl.static_range" not in body
    assert "tl.atomic" not in body
    assert "barrier" not in body
    if phase == "score":
        assert "head = tl.program_id(0)" in body
        assert "query_dim = tl.arange(0, 256)" in body
        assert "topk_offsets = tl.arange(0, 64)" in body
        assert "kv_head = head // 8" in body
        assert "kv_head_offset = kv_head.to(tl.int64) * 256" in body
        assert "head_block" not in body
        assert "q_group" not in body
        assert "head_base" not in body
        assert "for token_start in tl.range(0, 2051, 64):" in body
        assert "in_bounds = token_slot < 2051" in body
        assert "valid_token = in_bounds & (logical_token >= 0) & (logical_token <= query_position)" in body
        assert "logical_block = logical_token // 256" in body
        assert "block_offset = logical_token % 256" in body
        assert "+ block_offset.to(tl.int64) * 512" in body
        assert "if head == 0:" in body
        assert "cache_base = slot_base + kv_head_offset" in body
        assert "score = tl.sum(key * query_value[None, :], axis=1) * " in body
        assert 'score = tl.where(valid_token, score, -float("inf"))' in body
        assert 'origin = tl.where(updated_max == -float("inf"), 0.0, updated_max)' in body
        assert "previous_scale = tl.where(running_sum > 0.0, tl.exp(running_max - origin), 0.0)" in body
        assert "probability = tl.where(valid_token, tl.exp(score - origin), 0.0)" in body
        assert "running_sum = running_sum * previous_scale + tl.sum(probability, axis=0)" in body
        assert body.count("tl.range(") == body.count("tl.range(0, 2051, 64)") == 1
        assert body.count("tl.store(") == 4
    elif phase == "pv":
        assert "pid = tl.program_id(0)" in body
        assert "d_block = pid % 2" in body
        assert "head_tile = pid // 2" in body
        assert "head = head_tile // 33" in body
        assert "tile_idx = head_tile % 33" in body
        assert "kv_head = head // 8" in body
        assert "head_block" not in body
        assert "q_group" not in body
        assert "head_base" not in body
        assert "query_dim" not in body
        assert "token_start = tile_idx * 64" in body
        assert "in_bounds = token_slot < 2051" in body
        assert "valid_token = in_bounds & (slot_base >= 0)" in body
        assert "has_valid = tl.sum(valid_token.to(tl.int32), axis=0) > 0" in body
        assert "running_max = tl.load(" in body
        assert "running_sum = tl.load(" in body
        assert "score = tl.load(" in body
        assert (
            "probability = tl.where(valid_token, "
            "tl.exp(score - running_max) / tl.maximum(running_sum, 1e-20), 0.0)"
        ) in body
        assert "rounded_probability = probability.to(tl.bfloat16).to(tl.float32)" in body
        assert "cache_base = slot_base + kv_head * 256 + 131072" in body
        assert "d = d_block * 128 + tl.arange(0, 128)" in body
        assert "+ cache_base[:, None] + d[None, :]," in body
        assert "tile_acc = tl.sum(rounded_probability[:, None] * value, axis=0)" in body
        assert "+ head_tile * 256 + d," in body
        assert "zeros = tl.zeros((128,), tl.float32)" in body
        assert (
            body.index("running_max = tl.load(")
            < body.index("running_sum = tl.load(")
            < body.index("score = tl.load(")
            < body.index("rounded_probability = probability.to(tl.bfloat16).to(tl.float32)")
            < body.index("d = d_block * 128 + tl.arange(0, 128)")
            < body.index("value = tl.load(")
            < body.index("tile_acc = tl.sum(rounded_probability[:, None] * value, axis=0)")
        )
        assert body.count("tl.range(") == 0
        assert body.count("tl.store(") == 2
    elif phase == "reduce":
        assert "pid = tl.program_id(0)" in body
        assert "head = pid // 2" in body
        assert "d_block = pid % 2" in body
        assert "d = d_block * 128 + tl.arange(0, 128)" in body
        assert "acc = tl.zeros((128,), tl.float32)" in body
        assert "tile_base = head * 8448 + d" in body
        assert "+ head * 256 + d, acc)" in body
        assert body.count("tl.range(") == body.count("tl.range(0, 33)") == 1
        assert body.count("tl.store(") == 1
    else:
        raise AssertionError(f"Unexpected CoreX DSA decode phase: {phase!r}")


def assert_dsa_coverage(launches, bodies, bucket):
    positions = {}
    cache_updates = Counter()
    expected_paths = [(f"layer_{i}_call",) for i in range(3, 40, 4)]
    prefill_paths = []
    decode_phases = []
    for i, launch in enumerate(launches):
        entry = launch["entry_symbol"]
        namespace = bodies[entry]
        marker = re.search(
            r"# tir.call (\S+) -> (qsa_indexer|dsa_paged_attention|update_paged_attention_kv_cache)/(\w+) "
            r"[^\n]*\n +(_flagmega_\w+)\(",
            namespace.split(f"    def {entry}(", 1)[1],
        )
        if marker is None:
            continue
        node, family, variant, callee = marker.groups()
        path = tuple(launch["call_path"])
        if family == "update_paged_attention_kv_cache":
            if path in positions:
                cache_updates[path] += 1
            continue
        assert launch["calls"] == [node]
        if family == "qsa_indexer":
            assert variant == ("bi_v150_prefill" if bucket == "prefill" else "decode_phased")
            positions[path] = i
            continue
        body = namespace.split(f"    def {callee}(", 1)[1].partition("\n    #")[0].split("\n    @", 1)[0]
        if bucket == "prefill":
            assert positions.pop(path) < i
            assert variant == "bi_v150_prefill"
            assert_ordinary_tiles(launch, 2048, 1, lambda tokens: tokens * 16)
            assert "query_row = tl.program_id(0) // 16" in body
            prefill_paths.append(path)
            continue
        assert variant == "bi_v150_decode_phased"
        assert path in positions and positions[path] < i
        assert cache_updates[path] == 2
        decode_phases.append((i, path, node, launch, body))
    if bucket == "prefill":
        assert prefill_paths == expected_paths
        assert not positions
        return
    assert len(decode_phases) == len(expected_paths) * 3 == 30
    assert [path for _, path, _, _, _ in decode_phases] == [
        path for path in expected_paths for _ in range(3)
    ]
    for group_idx, expected_path in enumerate(expected_paths):
        start = group_idx * 3
        group = decode_phases[start:start + 3]
        indices = [item[0] for item in group]
        assert indices == list(range(indices[0], indices[0] + 3))
        assert positions.pop(expected_path) < indices[0]
        reduce_entry = group[-1][3]["entry_symbol"]
        assert not reduce_entry.endswith(("_score", "_stats", "_pv"))
        call_node = group[0][2]
        for (phase, suffix, expected_grid, expected_warps), (_, path, node, launch, body) in zip(
            _COREX_DSA_DECODE_PHASES, group, strict=True
        ):
            assert path == expected_path
            assert node == call_node
            assert launch["calls"] == [call_node]
            assert launch["entry_symbol"] == f"{reduce_entry}{suffix}"
            assert launch["program_kind"] == "ordinary"
            assert launch["requires_grid_wide_sync"] is False
            assert launch["data_placement"] == {"name": "x", "hierarchy": [1], "hierarchy_levels": "b"}
            assert launch.get("tasks_per_owner", 1) == 1
            assert "launch_recipe" not in launch
            assert "task_owner_partition" not in launch
            assert launch["grid"] == expected_grid
            assert launch["num_warps"] == expected_warps
            _assert_corex_dsa_decode_phase_body(phase, body)
    assert not positions


def assert_full_model_coverage(artifact, bucket):
    launches, source = read_launches(artifact)
    assert all(launch["program_kind"] == "ordinary" and not launch["requires_grid_wide_sync"]
               for launch in launches)
    assert "tle.distributed_barrier" not in source
    if bucket == "prefill":
        assert_ple_coverage(launches)

    builds = re.split(r"^def _flagmega_build_(\w+)\(\):\n", source, flags=re.M)
    bodies = dict(zip(builds[1::2], builds[2::2], strict=True))
    qsa_launches = [
        launch for launch in launches if any(call.endswith("_qsa_indices") for call in launch["calls"])
    ]
    qsa_paths = [[f"layer_{i}_call"] for i in range(3, 40, 4)]
    assert_dsa_coverage(launches, bodies, bucket)
    if bucket == "prefill":
        assert [launch["call_path"] for launch in qsa_launches] == qsa_paths
        for launch in qsa_launches:
            assert_ordinary_tiles(launch, 2048, 1, lambda tokens: tokens)
    else:
        assert [launch["call_path"] for launch in qsa_launches] == [
            path for path in qsa_paths for _ in range(2)
        ]
        for score_launch, merge_launch in zip(qsa_launches[0::2], qsa_launches[1::2], strict=True):
            assert score_launch["call_path"] == merge_launch["call_path"]
            assert score_launch["calls"] == merge_launch["calls"]
            assert score_launch["entry_symbol"] == f"{merge_launch['entry_symbol']}_score"
            assert score_launch["data_placement"] == {"name": "x", "hierarchy": [1], "hierarchy_levels": "b"}
            assert merge_launch["data_placement"] == {"name": "x", "hierarchy": [1], "hierarchy_levels": "b"}
            assert score_launch["grid"] == [64, 1, 1]
            assert merge_launch["grid"] == [1, 1, 1]
            assert score_launch["num_warps"] == 4
            assert merge_launch["num_warps"] == 4
            assert "launch_recipe" not in score_launch
            assert "launch_recipe" not in merge_launch
    for entry in {launch["entry_symbol"] for launch in qsa_launches}:
        namespace = bodies[entry]
        variant = "bi_v150_prefill" if bucket == "prefill" else "decode_phased"
        assert "tle." not in namespace
        assert "tl.inline_asm_elementwise" not in namespace
        callee = re.search(
            rf"# tir.call \S+ -> qsa_indexer/{variant} [^\n]*\n +(_flagmega_\w+)\(",
            namespace.split(f"    def {entry}(", 1)[1],
        )[1]
        score = namespace.split(f"    def {callee}__score(", 1)[1].split("\n    @", 1)[0]
        assert "group_offsets = tl.arange(0, 2)" in score
        assert "exponent = -(d % 32).to(tl.float64) / 32" in score
        assert "inv_freq = libdevice.pow(tl.full((), 10000000.0, tl.float64), exponent).to(tl.float32)" in score
        assert "angle = key_start[:, None].to(tl.float32) * inv_freq[None, :]" in score
        assert "rotated = key * libdevice.cos(angle) + signed_pair * libdevice.sin(angle)" in score
        callee_body = namespace.split(f"    def {callee}(", 1)[1].split(f"\n    def {entry}(", 1)[0]
        if bucket == "decode" and entry.endswith("_score"):
            assert f"{callee}__score(" in callee_body
            assert ", tl.program_id(0), 64)" in callee_body
            assert f"{callee}__merge(" not in callee_body
            assert f"{callee}__emit(" not in callee_body
        elif bucket == "decode":
            assert f"{callee}__score(" not in callee_body
            assert f"{callee}__merge(" in callee_body
            assert "tl.debug_barrier()" in callee_body
            assert f"{callee}__emit(" in callee_body
        else:
            assert f"{callee}__score(" in callee_body
    stages = []
    counts = Counter()
    upper = 2048 if bucket == "prefill" else 1
    for launch in launches:
        entry = launch["entry_symbol"]
        namespace = bodies[entry]
        marker = re.search(
            r"# tir.call (\S+) -> (ple_gate|sparse_experts_\w+)/(\w+) [^\n]*\n"
            r" +(_flagmega_\w+)\(", namespace.split(f"    def {entry}(", 1)[1],
        )
        if marker is None:
            continue
        node, family, variant, callee = marker.groups()
        assert launch["calls"] == [node]
        body = namespace.split(f"    def {callee}(", 1)[1].partition("\n    #")[0]
        if family == "ple_gate":
            assert node == "n146"
            if bucket == "prefill":
                assert variant == "prefill" and "tl.program_id(0) * 128" in body
                assert "index < (dim_tokens) * 4" in body
            else:
                assert variant == "decode" and launch["grid"] == [1, 1, 1]
                assert "launch_recipe" not in launch
            continue

        stages.append(family)
        if family in {"sparse_experts_dispatch", "sparse_experts_weighted_sum"}:
            routes = 8 if (len(stages) - 1) % 8 < 4 else 1
            counts[family, routes] += 1
            assert_route_tiles(launch, body, family, upper, routes)
            continue
        width, k = (512, 2048) if family == "sparse_experts_gate_up" else (2048, 512)
        routes = int(re.search(r"_fm_route = _fm_slot % (1|8)\b", body)[1])
        counts[family, routes] += 1
        assert_ordinary_tiles(launch, upper, 32, lambda tokens, factor=routes * width // 32: tokens * factor)
        assert f"_fm_slot = _fm_pid // {width // 32}" in body
        assert f"_fm_token = _fm_slot // {routes}" in body
        assert f"_fm_tile_start = (_fm_pid % {width // 32}) * 32" in body
        assert "tl.range(_fm_tile_start, _fm_tile_start + 32, 8)" in body
        assert f"tl.range(0, {k}, 128)" in body
        assert "for _fm_token" not in body and "for _fm_route" not in body
        assert body.count("tl.store(") == 1
    expert_stages = ["sparse_experts_dispatch", "sparse_experts_gate_up", "sparse_experts_down",
                     "sparse_experts_weighted_sum"]
    assert counts == {(stage, routes): 40 for stage in expert_stages for routes in (1, 8)}
    assert stages == expert_stages * 80


@pytest.mark.parametrize("bucket", ["prefill", "decode"])
def test_corex_full_model_launches(bucket, tmp_path, monkeypatch):
    imported = os.environ.get("FLAGMEGA_TEST_QWEN4_IMPORTED_IR")
    if not imported:
        pytest.skip("Set FLAGMEGA_TEST_QWEN4_IMPORTED_IR to the trusted 40-layer imported IR.")
    monkeypatch.setenv("FLAGMEGA_QKV_PIPELINE", "0")
    artifact = tmp_path / bucket
    cli = str(Path(sys.executable).with_name("flagmega"))

    def run_cli(log_name, *args):
        log_path = tmp_path / f"{log_name}.json"
        with log_path.open("w") as log:
            completed = subprocess.run([cli, *args, "--json"], stdout=log, stderr=subprocess.STDOUT, check=False)
        assert completed.returncode == 0, (completed.args, completed.returncode, log_path)

    run_cli("resume",
        "resume", "--input", imported, "--bucket", bucket, "--target", "iluvatar-bi-v150",
        "--placement", "x=1/b", "--emit-source", "--dump-stages", "none", "--output", str(artifact),
    )
    assert len(json.loads((artifact / "artifact.json").read_text())["metadata"]["imported_layer_indices"]) == 40
    checkpoint = artifact / "ir" / "final.py"
    run_cli("verify",
        "verify", str(checkpoint), "--expect-stage", "bufferized_tir", "--expect-dialect", "bufferized_tir",
    )
    run_cli("artifact-verify", "artifact", "verify", str(artifact))
    assert_router_coverage(artifact, bucket)
    assert_full_model_coverage(artifact, bucket)
    assert_projection_coverage(artifact, bucket)
    if bucket == "decode":
        assert_route_mapping_admission(checkpoint)
        assert_router_mapping_admission(checkpoint)
