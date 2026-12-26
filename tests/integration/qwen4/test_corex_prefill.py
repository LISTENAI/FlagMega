# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compile-only test. Full attention and GDN widths, two layers, tiny vocab and expert count."""

import ast
import re

import numpy as np
import pytest

gguf = pytest.importorskip("gguf")
from tests.integration.qwen4.gguf_fixture import write_shard


def build_wide(path):
    # Synthetic buffers exercise weight layout and packing only. Never score this fixture.
    meta = {
        "embedding_length": 2048, "block_count": 2, "attention.head_count": 16, "attention.head_count_kv": 2,
        "attention.key_length": 256, "rope.dimension_count": 64, "ssm.inner_size": 4096, "ssm.state_size": 128,
        "ssm.group_count": 16, "ssm.time_step_rank": 32, "ssm.conv_kernel": 4, "expert_count": 8,
        "expert_used_count": 8, "expert_feed_forward_length": 512, "expert_shared_feed_forward_length": 512,
        "hyper_connection.count": 4, "hyper_connection.low_rank": 256, "attention.indexer.head_count": 4,
        "attention.indexer.key_length": 128, "attention.indexer.top_k": 2048, "attention.compress_ratios": [0, 4],
        "ple.layers": [0], "ple.ngram_size": 3, "ple.heads_per_ngram": 8, "ple.conv_kernel": 4,
        "ple.eos_token_id": 0, "embedding_length_per_layer_input": 128, "ple.layer_multipliers": [3, 5, 7],
        "ple.head_offsets": list(range(0, 64, 4)), "ple.head_vocab_sizes": [4] * 16,
    }
    tensors = []

    def dense(name, *shape):
        tensors.append((name, np.zeros(shape, dtype="<f4"), None))

    def bf(name, n, k):
        tensors.append((name, np.zeros((n, k * 2), dtype="u1"), gguf.GGMLQuantizationType.BF16))

    def bank(name, *shape):
        storage = (*shape[:-1], shape[-1] // 32 * 18)
        tensors.append((name, np.zeros(storage, dtype="u1"), gguf.GGMLQuantizationType.Q4_0))

    bf("token_embd.weight", 256, 2048)
    bf("output.weight", 256, 2048)
    dense("output_hc_norm.weight", 8192)
    bf("output_hc_down.weight", 256, 8192)
    bf("output_hc_up.weight", 8192, 256)
    bf("per_layer_token_embd.weight", 64, 128)
    for idx in range(2):
        prefix = f"blk.{idx}."
        dense(prefix + "ffn_gate_inp.weight", 8, 2048)
        dense(prefix + "ffn_gate_inp_shexp.weight", 1, 2048)
        for proj in ("gate", "up", "down"):
            dims = (2048, 512) if proj == "down" else (512, 2048)
            bank(f"{prefix}ffn_{proj}_exps.weight", 8, *dims)
            bank(f"{prefix}ffn_{proj}_shexp.weight", *dims)
        for stage in ("attn", "ffn"):
            dense(f"{prefix}hc_{stage}_norm.weight", 8192)
            bf(f"{prefix}hc_{stage}_down_inject.weight", 260, 8192)
            bf(f"{prefix}hc_{stage}_up.weight", 8192, 256)
    bf("blk.0.attn_qkv_gate.weight", 12288, 2048)
    bf("blk.0.ssm_beta_alpha.weight", 64, 2048)
    tensors.append(("blk.0.ssm_a", np.full((32,), -2.0, dtype="<f4"), None))
    dense("blk.0.ssm_conv1d.weight", 8192, 4)
    dense("blk.0.ssm_dt.bias", 32)
    dense("blk.0.ssm_norm.weight", 128)
    bf("blk.0.ssm_out.weight", 2048, 4096)
    bf("blk.0.ple_key.weight", 8192, 2048)
    bf("blk.0.ple_value.weight", 2048, 2048)
    dense("blk.0.ple_conv1d.weight", 8192, 4)
    for name in ("key", "query", "conv"):
        dense(f"blk.0.ple_norm_{name}.weight", 8192)
    for proj, rows in (("q", 8192), ("k", 512), ("v", 512)):
        bf(f"blk.1.attn_{proj}.weight", rows, 2048)
    bf("blk.1.attn_output.weight", 2048, 4096)
    for proj, rows in (("q", 512), ("k", 128)):
        dense(f"blk.1.attn_{proj}_norm.weight", 256)
        dense(f"blk.1.indexer.{proj}_norm.weight", 128)
        bf(f"blk.1.indexer.{proj}_proj.weight", rows, 2048)
    write_shard(path, tensors, metadata=meta)


@pytest.fixture(scope="module")
def wide_gguf(tmp_path_factory):
    model = tmp_path_factory.mktemp("corex_wide") / "wide.gguf"
    build_wide(model)
    return model


@pytest.fixture(scope="module")
def rdata_cache(tmp_path_factory):
    return tmp_path_factory.mktemp("corex_rdata_cache")


@pytest.mark.full_model
def test_compile_corex_w4a16(wide_gguf, rdata_cache, tmp_path, capsys):
    import json

    from flagmega import cli

    artifact = tmp_path / "compiled"
    assert cli.main(["compile", "--model", str(wide_gguf), "--full-model", "--buckets", "1,2-2048",
                     "--target", "iluvatar-bi-v150", "--placement", "x=4/b",
                     "--emit-executable", "--rdata-cache-dir", str(rdata_cache),
                     "--output", str(artifact), "--json"]) == 0, capsys.readouterr()
    for bucket in ("decode", "prefill"):
        final = artifact / "buckets" / bucket / "ir" / "final.py"
        assert cli.main(["verify", str(final), "--expect-stage", "bufferized_tir", "--expect-dialect",
                         "bufferized_tir", "--json"]) == 0, capsys.readouterr()
    assert cli.main(["artifact", "verify", str(artifact), "--json"]) == 0, capsys.readouterr()
    manifest = json.loads((artifact / "artifact.json").read_text())
    assert [(b["id"], b["ranges"]["tokens"], b["execution_mode"]) for b in manifest["buckets"]] == [
        ("decode", [1, 1], "cuda_graph"), ("prefill", [2, 2048], "eager_dynamic"),
    ]
    assert manifest["shared_readonly"]
    assert manifest["host_staging"]["tables"][0]["host_dtype"] == "bfloat16"
    sources = [p.read_text() for p in (artifact / "programs").rglob("*.py")]
    for source in sources:
        compile(source, "<generated>", "exec")
    programs = "\n".join(sources)
    for fragment in ("cache_position + dim_tokens", "for recurrent_token in tl.range(0, dim_tokens)",
                     "for token_index in range(dim_tokens)", "for _fm_token in tl.range(0, dim_tokens)",
                     "query_row = tl.program_id(0) // 16", "query_row * ", " + query_row"):
        assert fragment in programs
    assert "for _fm_token in tl.range(0, 2048)" not in programs
    assert "tl.inline_asm_elementwise" not in programs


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


def _extract_packed_projection(artifact, bucket, launch):
    codegen = bucket["codegen"]
    aliases = codegen.get("program_entry_aliases", {})
    by_symbol = {
        name: record["source"]
        for record in codegen.get("program_sources", ())
        for name in record.get("symbols", (record["symbol"],))
    }
    symbol = launch["symbol"]
    while symbol in aliases:
        symbol = aliases[symbol]
    entry = launch.get("entry_symbol", symbol)
    while entry in aliases:
        entry = aliases[entry]
    relative = by_symbol.get(symbol) or by_symbol.get(entry) or codegen["source"]
    source = (artifact / relative).read_text()
    compile(source, f"<{bucket['id']}-{launch['symbol']}>", "exec")
    tree = ast.parse(source)
    builder = next(
        (
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == f"_flagmega_build_{entry}"
        ),
        None,
    )
    namespace_body = builder.body if builder is not None else tree.body
    functions = {
        node.name: node
        for node in namespace_body
        if isinstance(node, ast.FunctionDef)
    }
    entry_func = functions[entry]
    entry_source = ast.get_source_segment(source, entry_func)
    assert entry_source is not None
    marker = re.search(
        r"# tir.call (\S+) -> dense_matmul/packed_k_major_gemv [^\n]*\n"
        r"(?: +if [^\n]+:\n)? +(_flagmega_\w+)\(",
        entry_source,
    )
    if marker is None:
        return None
    node_name, callee_name = marker.groups()
    if entry == launch.get("entry_symbol", symbol):
        assert launch["calls"] == [node_name]
    else:
        assert len(launch["calls"]) == 1
    callee_func = functions[callee_name]
    callee_source = ast.get_source_segment(source, callee_func)
    assert callee_source is not None
    return source, callee_source, callee_func


def _assert_result_mask_expr(node, row, width):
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


def _assert_prefill_m_tiled_function(callee_source, callee_func, *, width, k, n_tiles):
    assert "tle." not in callee_source
    assert "tl.dot(" not in callee_source
    assert "dense_local_m = " not in callee_source
    assert "dense_accumulator" not in callee_source
    assert callee_source.count("tl.range(") == 1
    assert callee_source.count("dense_weight_value = tl.load(") == 1
    assert callee_source.count("tl.load(") == 3
    assert callee_source.count("tl.sum(") == 2
    assert callee_source.count("tl.store(") == 2

    assigns = {}
    loops = []
    stores = []
    for stmt in callee_func.body:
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
            raise AssertionError(f"Unexpected statement in M-tiled projection function: {ast.dump(stmt)}")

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
    weight_load = loop_assigns["dense_weight_value"]
    assert isinstance(weight_load, ast.Call)
    assert ast.dump(weight_load.func) == _expr_dump("tl.load")
    assert len(weight_load.args) == 1 and not weight_load.keywords
    weight_addr = ast.unparse(weight_load.args[0])
    assert "dense_local_m" not in weight_addr
    assert "dim_tokens" not in weight_addr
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
        _assert_result_mask_expr(assigns[f"dense_result_mask_{row}"], row, width)
        store_call = stores[row]
        assert len(store_call.args) == 2
        assert ast.dump(store_call.args[1]) == _expr_dump(f"dense_result_{row}.to(tl.bfloat16)")
        store_kwargs = {kw.arg: ast.dump(kw.value) for kw in store_call.keywords}
        assert store_kwargs == {"mask": _expr_dump(f"dense_result_mask_{row}")}
        dest_addr = ast.unparse(store_call.args[0])
        assert f"dense_local_m_{row} * {width}" in dest_addr
        assert f"dense_local_m_{other_row}" not in dest_addr
        assert "dense_local_n_offsets" in dest_addr


def _packed_projection_k(callee_source):
    match = re.search(r"tl\.range\(\s*0,\s*(\d+),\s*256\s*\)", callee_source)
    assert match is not None
    return int(match.group(1))


def _assert_bm1_packed_projection(launch, program, callee, *, n_tiles, k, dynamic_tokens=None):
    from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe

    assert launch["num_warps"] == 4
    assert launch["program_kind"] == "ordinary"
    assert launch["requires_grid_wide_sync"] is False
    expected_work = n_tiles if dynamic_tokens is None else dynamic_tokens * n_tiles
    assert TaskLaunchRecipe.from_data(launch["launch_recipe"]) == TaskLaunchRecipe(expected_work, 1, "ordinary")
    assert "tle." not in program
    assert "tl.dot(" not in callee
    assert "dense_m_base" not in callee
    assert "dense_acc_0" not in callee
    if dynamic_tokens is not None:
        assert f"dense_local_m = dense_pid // {n_tiles}" in callee
    assert f"dense_local_n_start = (dense_pid % {n_tiles}) * 64" in callee
    assert re.search(rf"tl\.range\(\s*0, {k}, 256\s*\)", callee)
    assert "dense_accumulator = tl.zeros(" in callee
    assert callee.count("dense_weight_value = tl.load(") == 1
    assert callee.count("tl.store(") == 1


def _collect_packed_projections_by_grid_k(artifact, bucket):
    by_key = {}
    for kernel in bucket["codegen"]["kernels"]:
        if kernel.get("launch_recipe") is None:
            continue
        extracted = _extract_packed_projection(artifact, bucket, kernel)
        if extracted is None:
            continue
        program, callee, func = extracted
        key = (kernel["grid"][0], _packed_projection_k(callee))
        by_key.setdefault(key, []).append((kernel, program, callee, func))
    return by_key


@pytest.mark.full_model
def test_compile_corex_w4a16_single_owner_qkvz_m_tiled(wide_gguf, rdata_cache, tmp_path, capsys):
    import json

    from flagmega import cli
    from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
    from flagmega.ir.types.dim_expr import DimVar, ceil_div

    artifact = tmp_path / "compiled-x1"
    assert cli.main([
        "compile", "--model", str(wide_gguf), "--full-model", "--buckets", "1,2-2048",
        "--target", "iluvatar-bi-v150", "--placement", "x=1/b",
        "--emit-executable", "--rdata-cache-dir", str(rdata_cache),
        "--output", str(artifact), "--json",
    ]) == 0, capsys.readouterr()
    for bucket in ("decode", "prefill"):
        final = artifact / "buckets" / bucket / "ir" / "final.py"
        assert cli.main([
            "verify", str(final), "--expect-stage", "bufferized_tir",
            "--expect-dialect", "bufferized_tir", "--json",
        ]) == 0, capsys.readouterr()
    assert cli.main(["artifact", "verify", str(artifact), "--json"]) == 0, capsys.readouterr()
    manifest = json.loads((artifact / "artifact.json").read_text())
    buckets = {bucket["id"]: bucket for bucket in manifest["buckets"]}

    from flagmega.abi.programs.sequence_launch import SequenceLaunchPlan

    decode = buckets["decode"]["codegen"]
    plan = SequenceLaunchPlan.verified(decode)
    assert [entry.symbol for entry in plan.entries] == [k["entry_symbol"] for k in decode["kernels"]]
    assert {r.buffer for r in plan.roots if r.role == "workspace"} == {"workspace", "qsa_rank_workspace"}
    assert any(view.dtype for entry in plan.entries for view in entry.views)
    assert "sequence_launch_plan" not in buckets["prefill"]["codegen"]

    decode_by_key = _collect_packed_projections_by_grid_k(artifact, buckets["decode"])
    decode_expected = {
        (192, 2048): (192, 2048, 1),
        (32, 4096): (32, 4096, 2),
        (128, 2048): (128, 2048, 2),
        (128, 256): (128, 256, 5),
    }
    for key, (n_tiles, k, expected_count) in decode_expected.items():
        matches = decode_by_key.get(key, [])
        assert len(matches) == expected_count, (key, len(matches))
        for launch, program, callee, _ in matches:
            _assert_bm1_packed_projection(launch, program, callee, n_tiles=n_tiles, k=k)
    for matches in decode_by_key.values():
        for _, _, callee, _ in matches:
            assert "dense_m_base" not in callee
            assert "dense_acc_0" not in callee

    prefill_bucket = buckets["prefill"]
    tokens = DimVar("tokens", 2, 2048)
    top_source = (artifact / prefill_bucket["codegen"]["source"]).read_text()
    top_tree = ast.parse(top_source)
    prefill_by_key = _collect_packed_projections_by_grid_k(artifact, prefill_bucket)
    assert not any(grid_x == 262144 for grid_x, _ in prefill_by_key)

    bm2_expected = {
        (196608, 2048): (12288, 2048, 192, 1),
        (32768, 4096): (2048, 4096, 32, 2),
        (131072, 2048): (8192, 2048, 128, 2),
        (131072, 256): (8192, 256, 128, 4),
    }
    for key, (width, k, n_tiles, expected_count) in bm2_expected.items():
        matches = prefill_by_key.get(key, [])
        assert len(matches) == expected_count, (key, len(matches))
        expected_recipe = TaskLaunchRecipe(ceil_div(tokens, 2) * n_tiles, 1, "ordinary")
        for launch, program, callee, func in matches:
            assert launch["num_warps"] == 4
            assert launch["program_kind"] == "ordinary"
            assert launch["requires_grid_wide_sync"] is False
            assert TaskLaunchRecipe.from_data(launch["launch_recipe"]) == expected_recipe
            grid_name = f"_flagmega_grid_{launch['symbol']}"
            grid_funcs = [
                node for node in top_tree.body
                if isinstance(node, ast.FunctionDef) and node.name == grid_name
            ]
            assert len(grid_funcs) == 1
            assert len(grid_funcs[0].body) == 1
            assert isinstance(grid_funcs[0].body[0], ast.Return)
            for count in (2, 3, 4, 5, 2047, 2048):
                assert _eval_host_grid_expr(grid_funcs[0].body[0].value, {"dim_tokens": count}) == (
                    (-(-count // 2)) * n_tiles, 1, 1,
                )
            assert "tle." not in program
            _assert_prefill_m_tiled_function(callee, func, width=width, k=k, n_tiles=n_tiles)

    # Fixed-row output_hc_up (K=256, N=8192, rows=1) must remain BM=1 in prefill.
    fixed_hc_up = prefill_by_key.get((128, 256), [])
    assert len(fixed_hc_up) == 1
    for launch, program, callee, _ in fixed_hc_up:
        _assert_bm1_packed_projection(launch, program, callee, n_tiles=128, k=256)

    # Other dynamic prefill shapes must remain BM=1.
    bm1_dynamic_expected = {
        (65536, 2048): (32, 2048, 1),
        (16384, 2048): (8, 2048, 3),
        (4096, 2048): (2, 2048, 1),
    }
    for key, (n_tiles, k, expected_count) in bm1_dynamic_expected.items():
        matches = prefill_by_key.get(key, [])
        assert len(matches) == expected_count, (key, len(matches))
        for launch, program, callee, _ in matches:
            _assert_bm1_packed_projection(launch, program, callee, n_tiles=n_tiles, k=k, dynamic_tokens=tokens)
    for key, matches in prefill_by_key.items():
        if key in bm2_expected:
            continue
        for _, _, callee, _ in matches:
            assert "dense_m_base" not in callee
            assert "dense_acc_0" not in callee
