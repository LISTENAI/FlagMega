# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import ast
import io
import json
import runpy
from contextlib import closing, redirect_stderr, redirect_stdout
from pathlib import Path

import pytest

from flagmega import cli as flagmega_cli
from flagmega import ir

KERNELS = (Path(__file__).resolve().parents[3] / "examples/04-qwen4-35b-a3b"
           / "nvidia-rtx5060ti-nvfp4/benchmark/kernels")
GRAPHS = runpy.run_path(str(KERNELS / "_prefill_graphs.py"))


def cli(*args):
    argv = [*map(str, args), "--json"]
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = flagmega_cli.main(argv)
    assert rc == 0, (argv, out.getvalue(), err.getvalue())


def compile_graph(path, graph, *, decode=False, weights=None):
    path.mkdir(parents=True, exist_ok=True)
    checkpoint = ir.emit_module(graph, path / "imported.py")
    cli("verify", checkpoint, "--expect-stage", "imported", "--expect-dialect", "high_level")
    artifact = path / "artifact"
    placement = ("--placement", "x=1/b") if decode else ()
    weights_arg = ("--checkpoint", weights) if weights is not None else ()
    cli("compile", "--input", checkpoint, "--target", "nvidia-sm120", "--topology", "nvidia-rtx5060ti",
        *placement, *weights_arg, "--emit-executable", "--output", artifact)
    cli("verify", artifact / "ir/final.py", "--expect-stage", "bufferized_tir", "--expect-dialect", "bufferized_tir")
    cli("artifact", "verify", artifact)
    return artifact


def _rendered_programs(artifact):
    return "\n".join(source.read_text() for source in sorted((artifact / "program_sources").glob("*.py")))


def _compile_dynamic_slice(tmp_path):
    tokens = ir.DimVar("tokens", 2, 2048)

    class RowSlice(ir.Module):
        def forward(self):
            x = self.input("x", ir.tensor_type("float32", (tokens, 3584)))
            sliced = ir.F.tensors.slice(x, starts=(512,), ends=(2560,), axes=(1,))
            self.function("slice_rows", (x,), (sliced,))
            value = self.input("value", x.type)
            result = ir.F.builtin.call(value, callee="slice_rows", result_type=sliced.type)
            self.function("main", (value,), (result,))

    graph = RowSlice(dialect="high_level", stage="imported", entry="main").build()
    return compile_graph(tmp_path, graph)


def test_dynamic_prefill_slice_uses_wide_ctas(tmp_path):
    artifact = _compile_dynamic_slice(tmp_path)
    kernels = json.loads((artifact / "program_abi.json").read_text())["kernels"]
    launch, = kernels
    assert launch["launch_recipe"]["tile_size"] == 1024
    assert launch["grid"] == [4096, 1, 1]
    assert "tl.arange(0, 1024)" in _rendered_programs(artifact)



def test_long_prefill_wy_reuses_scratch_across_ordered_subchunks(tmp_path):
    from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe

    artifact = compile_graph(tmp_path, GRAPHS["gdn_graph"](ir.DimVar("tokens", 17, 8192)))
    kernels = json.loads((artifact / "program_abi.json").read_text())["kernels"]
    prepare = [launch for launch in kernels if launch["entry_symbol"].endswith("_prepare")]
    assert len(prepare) == 8
    assert all(launch["grid"] == [512, 1, 1] for launch in prepare)
    second = TaskLaunchRecipe.from_data(prepare[1]["launch_recipe"])
    assert second.resolve(sm_count=36, runtime_dims={"tokens": 1024}) == (1, 1, 1)
    assert second.resolve(sm_count=36, runtime_dims={"tokens": 1025}) == (16, 1, 1)
    source = _rendered_programs(artifact)
    assert "active_rows = tl.minimum(1024, dim_tokens - 1024)" in source
    assert "for pair in range(2):" in source
    finish = [launch for launch in kernels if launch["entry_symbol"].endswith("_finish")]
    assert all(launch["grid"] == [1024, 1, 1] for launch in finish)

@pytest.mark.gpu
def test_wide_prefill_slice_preserves_values(tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires NVIDIA SM120")
    from flagmega.runtime import load

    with load(_compile_dynamic_slice(tmp_path), device="cuda:0") as runtime:
        for rows in (3, 32, 127, 1024, 2048):
            source = torch.randn(rows, 3584, device="cuda")
            assert torch.equal(runtime.run(source), source[:, 512:2560])
        assert runtime.resource_report["spill_bytes"] == 0


@pytest.mark.parametrize("suite", ["gdn", "qsa"])
def test_dynamic_prefill_compiles(tmp_path, suite):
    artifact = compile_graph(tmp_path, GRAPHS[f"{suite}_graph"]())
    source = _rendered_programs(artifact)
    tree = ast.parse(source)
    dim_args = [node for node in ast.walk(tree) if isinstance(node, ast.arg) and node.arg == "dim_tokens"]
    assert dim_args and all(node.annotation is None or ast.unparse(node.annotation) == "int" for node in dim_args)
    assert any(node.arg == "do_not_specialize" and "dim_tokens" in ast.literal_eval(node.value)
               for node in ast.walk(tree) if isinstance(node, ast.keyword))

    kernels = json.loads((artifact / "program_abi.json").read_text())["kernels"]
    assert all(not launch["requires_grid_wide_sync"] for launch in kernels)
    if suite == "gdn":
        assert "gdn_convolution/sm120_prefill" in source
        assert "sm120_chunked_wy" in source and "tl.dot" in source
        from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe

        assert [tuple(launch["grid"]) for launch in kernels] == [
            (8192, 1, 1), (2048, 1, 1), (128, 1, 1), (2048, 1, 1),
        ]
        conv_recipe = TaskLaunchRecipe.from_data(kernels[0]["launch_recipe"])
        assert conv_recipe.resolve(sm_count=36, runtime_dims={"tokens": 32}) == (128, 1, 1)
        assert conv_recipe.resolve(sm_count=36, runtime_dims={"tokens": 33}) == (256, 1, 1)
    else:
        for family in ("rotary_embedding", "rms_norm_rope", "update_paged_attention_kv_cache", "qsa_indexer"):
            assert f"{family}/sm120_prefill" in source
        assert "sm120_paged_flash" in source and "tl.dot" in source
        wrapper = ast.parse((artifact / "generated_kernels.py").read_text())
        grids = [node for node in ast.walk(wrapper) if isinstance(node, ast.FunctionDef)
                 and node.name.startswith("_flagmega_grid_")]
        assert grids and all(node.args.args[0].arg == "dim_tokens" for node in grids)
        from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe

        dynamic = [launch for launch in kernels if "dynamic_grid_expressions" in launch]
        assert len(dynamic) >= 7
        flash = next(
            launch for launch in dynamic
            if "dsa_paged_attention/sm120_paged_flash (local_shard)" in (
                artifact / "program_sources" / f'{launch["entry_symbol"]}.py'
            ).read_text()
        )
        recipe = TaskLaunchRecipe.from_data(flash["launch_recipe"])
        assert recipe.resolve(sm_count=36, runtime_dims={"tokens": 17}) == (5, 1, 1)
        assert recipe.resolve(sm_count=36, runtime_dims={"tokens": 128}) == (32, 1, 1)
        assert "q0 = pid // 2 * 8" in source
        assert "rows: tl.constexpr = 8 * 8" in source
        core = next(launch for launch in kernels if launch["entry_symbol"] == flash["entry_symbol"][:-6])
        dense = next(launch for launch in kernels if launch["entry_symbol"] == core["entry_symbol"] + "_dense")
        dense_recipe = TaskLaunchRecipe.from_data(dense["launch_recipe"])
        for tokens in (256, 257, 1024, 2048):
            assert dense_recipe.resolve(sm_count=36, runtime_dims={"tokens": tokens}) == (2 * -(-tokens // 8), 1, 1)
        core_recipe = TaskLaunchRecipe.from_data(core["launch_recipe"])
        for tokens in (256, 257, 1024, 2048):
            grid, _, _ = core_recipe.resolve(sm_count=36, runtime_dims={"tokens": tokens})
            assert grid == 8 * (tokens // 16) + 2 * -(-(tokens % 16) // 4)
        assert core["num_warps"] == 8
        assert core["compile_options"] == {"num_stages": 2}
        core_source = (artifact / "program_sources" / f'{core["entry_symbol"]}.py').read_text()
        assert "live = live & (base + out_q >= 2048)" in core_source
        assert sum(launch.get("entry_symbol", "").endswith("_metadata") for launch in kernels) == 3


def test_dense_gqa_int8_prefill(tmp_path):
    artifact = compile_graph(tmp_path, GRAPHS["qsa_graph"](kv_quant="int8_g64"))
    dense, = (artifact / "program_sources").glob("*_dense.py")
    source = dense.read_text()
    assert "k_codes.reshape(64, 4, 64)" in source
    assert "rows: tl.constexpr = 8 * 8" in source
    assert "pid % 2" in source and "kv_head * 8 + lane % 8" in source
    assert "num_stages=2" not in source


def test_long_int8_prefill_emits_quad_pair_query_cascade(tmp_path):
    from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe

    artifact = compile_graph(tmp_path, GRAPHS["qsa_graph"](kv_quant="int8_g64", pages=160))
    phase, = (artifact / "program_sources").glob("*_prefill_query.py")
    source = phase.read_text()
    assert "if base < 8192:" in source
    assert "query = pid // 2" in source
    assert "if tl.load(pair_counts + query // 2) != -1:" in source
    assert "sparse: tl.constexpr = True" in source
    assert "tl.range(0, ucnt, 16, num_stages=1)" in source
    assert "tl.dot(q1_tile, tl.trans(key1), scores" in source
    assert "tl.dot(probability, value1, acc1" in source
    kernels = json.loads((artifact / "program_abi.json").read_text())["kernels"]
    launch, = [launch for launch in kernels if launch["entry_symbol"] == phase.stem]
    assert launch["num_warps"] == 4
    assert launch["compile_options"] == {"num_stages": 1}
    recipe = TaskLaunchRecipe.from_data(launch["launch_recipe"])
    assert recipe.resolve(sm_count=36, runtime_dims={"tokens": 512}) == (1024, 1, 1)
    for role, grid, warps in (("union_quad", 129, 4), ("core_quad", 258, 4),
                              ("union_pair", 257, 8), ("core_pair", 514, 4)):
        pair_phase, = (artifact / "program_sources").glob(f"*_{role}.py")
        pair_source = pair_phase.read_text()
        assert "if base < 8192:" in pair_source
        assert ".to(tl.pointer_type(tl.int16))" in pair_source
        if role == "union_pair":
            assert "if base >= 8192:" in pair_source
            assert "if tl.load(counts + tile) < -1:" in pair_source
            assert "tl.where(count <= union_stride, count, -1)" in pair_source
        elif role == "core_pair":
            assert "if ucnt < 0:" in pair_source
        elif role == "union_quad":
            assert "eligible = count <= 1024" in pair_source
        else:
            assert "ucnt = -2 - tl.load(counts + 2 * tile)" in pair_source
        pair_launch, = [launch for launch in kernels if launch["entry_symbol"] == pair_phase.stem]
        assert pair_launch["num_warps"] == warps
        pair_recipe = TaskLaunchRecipe.from_data(pair_launch["launch_recipe"])
        assert pair_recipe.resolve(sm_count=36, runtime_dims={"tokens": 513}) == (grid, 1, 1)


def test_long_prefill_uses_one_pooled_score_tile_per_strip(tmp_path, monkeypatch):
    from dataclasses import replace

    qsa_graph = GRAPHS["qsa_graph"]
    globals_ = qsa_graph.__globals__
    monkeypatch.setitem(globals_, "INDEX", replace(globals_["INDEX"], pooled_ratio=4))
    tokens = ir.DimVar("tokens", 2, 8192)
    artifact = compile_graph(tmp_path, qsa_graph(tokens, kv_quant="int8_g64", pages=512))
    programs = artifact / "program_sources"
    score, = programs.glob("*_score_0.py")
    source = score.read_text()
    assert "gn = tl.arange(0, 64)" in source
    assert "for it in tl.range(page_tile, num_stages=2):" in source
    assert not list(programs.glob("*_score_wide_*.py"))


@pytest.mark.gpu
@pytest.mark.nvidia
def test_verify_qsa_split_flash_compiles_and_matches_uniform_values(tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires NVIDIA SM120")
    from flagmega.codegen.triton.templates import KernelTemplateSpec, TritonTemplateRegistry

    registry = TritonTemplateRegistry()
    spec = KernelTemplateSpec("dsa_paged_attention", "sm120_paged_flash", "nvidia", "sm120")
    channels, page_rows, pages = 512, 264, 9
    plane = channels * page_rows
    fields = dict(
        family="dsa_paged_attention", variant="sm120_paged_flash",
        signature="Q, KV, GATE, OUT, POS, TABLE, TOPK, PARTIALS, TOKENS",
        query="Q", cache="KV", gate="GATE", result="OUT", position="POS", table="TABLE", topk="TOPK",
        verify_kv_partials="PARTIALS", tokens="TOKENS", layer=0, block_size=256,
        scales_offset=256 * channels, kv_quant="int8_g64",
        query_strides=(4096, 256, 1), gate_strides=(4096, 256, 1), result_strides=(4096, 256, 1),
        cache_strides=(2 * plane, 2 * plane, plane, channels, 256),
        topk_strides=(2048, 1), scale_log2=0.09016844005556021,
        parameters={"sparse_num_stages": 1}, verify_query_prefix=True, has_union_sparse=True,
    )
    sources = ["import triton\nimport triton.language as tl\n"]
    for phase in ("kv_maximum", "kv_partials", "core", "serial"):
        call = {**fields, "symbol": phase, "flash_phase": phase}
        if phase == "serial":
            del call["verify_kv_partials"]
        sources.append(registry.render_kernel(
            spec, dict(render_calls=[call], platform="nvidia", num_warps=8, distributed_entry=False,
                       mesh_hierarchy=()),
        ).source)
    source = tmp_path / "split_flash.py"
    source.write_text("\n".join(sources))
    kernels = runpy.run_path(str(source))

    cache = torch.zeros((pages, 2, plane), dtype=torch.uint8, device="cuda")
    cache[:, 1, :256 * channels].fill_(4)
    cache[:, :, 256 * channels:].view(torch.float16).fill_(0.25)
    query = torch.ones((8, 16, 256), device="cuda")
    gate, out = torch.zeros_like(query), torch.empty_like(query)
    table = torch.arange(pages, dtype=torch.int32, device="cuda")
    topk = torch.arange(2048, dtype=torch.int32, device="cuda").repeat(8, 1)
    partials = torch.empty((8, 2, 8, 8, 258), device="cuda")
    def check_split_flash(base, tokens):
        operands = query, cache, gate, out, table.new_tensor([base]), table, topk, partials, tokens
        for phase, ctas in (("kv_maximum", tokens * 16), ("kv_partials", tokens * 16), ("core", tokens * 2)):
            compiled = kernels[phase][(ctas,)](*operands, num_warps=8, num_stages=1)
            assert compiled.n_spills == 0

    for base, tokens in ((1020, 8), (2048, 4), (2048, 8)):
        check_split_flash(base, tokens)
        assert torch.equal(out[:tokens], torch.full_like(out[:tokens], 0.5))

    generator = torch.Generator(device="cuda").manual_seed(173)
    cache[:, :, :256 * channels].copy_(
        torch.randint(-8, 9, (pages, 2, 256 * channels), generator=generator, device="cuda").to(torch.uint8)
    )
    query.normal_(generator=generator)
    check_split_flash(2048, 4)
    first = out[:4].clone()
    check_split_flash(2048, 8)
    assert torch.equal(first, out[:4])
    kernels["serial"][(8,)](query, cache, gate, out, table.new_tensor([2048]), table, topk, partials, 4,
                           num_warps=8, num_stages=1)
    torch.testing.assert_close(first, out[:4], rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("suite", ["gdn", "qsa"])
def test_single_token_keeps_decode_path(tmp_path, suite):
    artifact = compile_graph(tmp_path, GRAPHS[f"{suite}_graph"](1), decode=True)
    source = (artifact / "generated_kernels.py").read_text()
    assert "sm120_prefill" not in source
    assert "sm120_chunked_wy" not in source
    assert "sm120_token_scan" not in source
    assert "sm120_paged_flash" not in source


@pytest.mark.gpu
@pytest.mark.nvidia
@pytest.mark.parametrize("suite", ["gdn", "qsa"])
def test_gpu_prefill_decode_parity(tmp_path, monkeypatch, suite):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (12, 0):
        pytest.skip("Requires an SM120 CUDA device")

    monkeypatch.syspath_prepend(str(KERNELS))
    from _prefill_bench import PARITY_LENGTHS, PAST_LENGTHS, parity

    from flagmega.runtime import load

    build = GRAPHS[f"{suite}_graph"]
    candidate = compile_graph(tmp_path / "candidate", build())
    decode = compile_graph(tmp_path / "decode", build(1), decode=True)
    with closing(load(candidate, device="cuda:0")) as candidate_runtime, closing(
            load(decode, device="cuda:0")) as decode_runtime:
        errors = {
            (t, past): parity(suite, candidate_runtime, decode_runtime, t, past, "cuda:0")
            for past in PAST_LENGTHS[suite] for t in PARITY_LENGTHS
        }
    assert not any(errors.values()), errors


@pytest.mark.gpu
@pytest.mark.nvidia
def test_gpu_chunked_wy_collinear_keys_match_decode(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (12, 0):
        pytest.skip("Requires an SM120 CUDA device")

    monkeypatch.syspath_prepend(str(KERNELS))
    import _prefill_bench
    from flagmega.runtime import load

    original_inputs = _prefill_bench._inputs

    def collinear_inputs(*args):
        arrays, state, outputs = original_inputs(*args)
        qkv, _, beta, decay, convolution, a_log, dt_bias, _ = arrays
        qkv[:, 2048:4096].fill_(1.0)
        beta.fill_(10.0)
        decay.zero_()
        convolution.zero_()
        convolution[:, -1].fill_(1.0)
        a_log.zero_()
        dt_bias.fill_(-20.0)
        state[0].zero_()
        return arrays, state, outputs

    monkeypatch.setattr(_prefill_bench, "_inputs", collinear_inputs)
    build = GRAPHS["gdn_graph"]
    candidate = compile_graph(tmp_path / "candidate", build())
    decode = compile_graph(tmp_path / "decode", build(1), decode=True)
    with closing(load(candidate, device="cuda:0")) as candidate_runtime, closing(
            load(decode, device="cuda:0")) as decode_runtime:
        failures = _prefill_bench.parity("gdn", candidate_runtime, decode_runtime, 32, 0, "cuda:0")
    assert not failures, failures


@pytest.mark.gpu
@pytest.mark.parametrize("capacity", [8, 16])
def test_verify_gated_paged_flash_q8_epilogue_exact_and_spill_free(tmp_path, capacity):
    from dataclasses import replace

    import torch

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires NVIDIA SM120")
    from flagmega.abi.states.paged_attention import create_paged_attention_state
    from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120 import verify_dense_m8
    from flagmega.runtime import load

    rows = ir.DimVar("tokens", 1, capacity)
    config = replace(GRAPHS["KV"], kv_quant="int8_g64", cache_dtype=ir.DType.UINT8)
    outputs = 512

    class Flash(ir.Module):
        def __init__(self, *, explicit_prepare, **kwargs):
            self.explicit_prepare = explicit_prepare
            super().__init__(**kwargs)

        def forward(self):
            q = self.input("query", ir.tensor_type("float32", (rows, 16, 256)))
            gate = self.input("gate", q.type)
            topk = self.input("topk", ir.tensor_type("int32", (rows, 2051)))
            state = self.input("state", config.ref_type)
            weight = self.input("weight", ir.tensor_type("uint8", (outputs, 3360)))
            scale = self.input("scale", ir.tensor_type("float32", (outputs, 16)))
            identity = self.input("identity", ir.tensor_type("float32", (rows, 4096)))
            layer = ir.F.builtin.scalar_const(ir.tensor_type("int32", ()), 0)
            flash = ir.F.nn.dsa_paged_attention_gated(
                q, topk, state, layer, gate, scale=256**-0.5, layout=("seq", "head", "dim"),
                hidden_size=4096, prefix_topk=True, name="flash",
            )
            flat = ir.F.tensors.reshape(flash, (rows, 4096))
            value = ir.F.math.mul(flat, identity) if self.explicit_prepare else flat
            project = ir.F.math.block_scaled_matmul(
                value, weight, scale, weight_encoding="Q6_K", weight_block_n=1, weight_block_k=256,
                activation_quantization="ggml_q8_1", output_data_type="float32", name="project",
            )
            self.function("main", (q, gate, topk, state, weight, scale, identity), (flash, project))

    declaration = {"schema": "flagmega.shape-bucket/v2", "enable": True, "bucket": "verify", "buckets": [
        {"id": "prefill", "ranges": {"tokens": [2, 8]}},
        {"id": "verify", "ranges": {"tokens": [8, 8]}, "role": "speculative_verify"},
    ]}
    if capacity == 16:
        declaration = {"schema": "flagmega.shape-bucket/v2", "enable": True, "bucket": "small_t", "buckets": [
            {"id": "small_t", "ranges": {"tokens": [1, 16]}, "role": "speculative_verify",
             "execution_mode": "cuda_graph"},
        ]}

    def build(name, explicit):
        graph = Flash(dialect="high_level", stage="imported", entry="main", explicit_prepare=explicit,
                      metadata={"shape_bucket": declaration, "speculative_state_abi": 1}).build()
        return compile_graph(tmp_path / name, graph, decode=True)

    baseline = build("baseline", True)
    candidate = build("candidate", False)
    assert "q6_k_q8_1_prepare_m8(" in _rendered_programs(baseline)
    assert "q6_k_q8_1_prepare_m8(" not in _rendered_programs(candidate)
    assert "_store_q8_1_rows_m8(" in _rendered_programs(candidate)
    generator = torch.Generator(device="cuda").manual_seed(205)
    state = create_paged_attention_state(config, device="cuda")
    cache_planes = state.kv_caches.flatten(3)
    code_bytes = config.block_size * config.num_kv_heads * config.head_dim
    cache_planes[..., :code_bytes].random_(0, 256, generator=generator)
    cache_planes[..., code_bytes:].view(torch.float16).fill_(0.01)
    state.block_table[0].copy_(torch.arange(config.num_blocks, device="cuda"))
    query, gate = torch.randn((2, capacity, 16, 256), device="cuda", generator=generator)
    topk = torch.full((capacity, 2051), -1, device="cuda", dtype=torch.int32)
    if capacity == 16:
        # Distinct, sorted sparse groups change the union's tile boundaries.
        shift = torch.arange(capacity, device="cuda", dtype=torch.int32)[:, None] * 4
        topk[:, :2048] = torch.arange(2048, device="cuda", dtype=torch.int32) + shift
    else:
        topk[:, :512] = torch.arange(512, device="cuda", dtype=torch.int32)
    weight = torch.randint(0, 256, (outputs, 16, 210), device="cuda", generator=generator, dtype=torch.uint8)
    weight[..., 208] = 0
    weight[..., 209] = 20
    scale = torch.ones((outputs, 16), device="cuda")
    identity = torch.ones((capacity, 4096), device="cuda")
    with load(baseline, device="cuda:0") as reference, load(candidate, device="cuda:0") as fused:
        state_args = state.kv_caches, state.query_start_loc, state.seq_lens, state.slot_mapping, state.block_table
        inputs = query, gate, topk, *state_args, weight.flatten(1), scale, identity
        expected = torch.empty_like(query), torch.empty((capacity, outputs), device="cuda")
        actual = tuple(torch.empty_like(value) for value in expected)
        reference.prepare(*inputs, *expected)
        fused.prepare(*inputs, *actual)
        plan = fused.buffer_plan
        packed_id, = dict(plan.function_map[fused.ir_module.entry].values)["flash.verify_q8"]
        packed = plan.buffer_map[packed_id]
        storage = fused._pool_values[packed.storage].narrow(0, packed.offset, packed.nbytes)
        words = torch.empty((capacity, 1024), device="cuda", dtype=torch.int32)
        scales = torch.empty((capacity // 8, 128, 8), device="cuda", dtype=torch.float16)
        for past in (128, 2192):
            state.seq_lens.fill_(past)
            state.slot_mapping.fill_(past)
            if capacity == 16 and past > 2048:
                lengths = past + torch.arange(1, capacity + 1, device="cuda", dtype=torch.int32)[:, None]
                remainder = torch.arange(3, device="cuda", dtype=torch.int32)
                tail = lengths // 4 * 4 + remainder
                topk[:, 2048:] = torch.where(tail < lengths, tail, -1)
            reference.run_into(*inputs, *expected)
            fused.run_into(*inputs, *actual)
            for output, (value, target) in enumerate(zip(actual, expected, strict=True)):
                assert torch.equal(value, target), (past, output, (value - target).abs().amax(dim=tuple(
                    range(1, value.ndim))).tolist())
            verify_dense_m8.q6_k_q8_1_prepare_m8[(32, capacity // 8)](
                expected[0].view(capacity, 4096), words, scales, 4096, tokens=capacity, GROUPS=capacity // 8,
            )
            assert torch.equal(storage[:capacity * 4096].view_as(words.view(torch.uint8)), words.view(torch.uint8))
            scale_bytes = scales.view(torch.uint8).flatten()
            assert torch.equal(storage[capacity * 4096:capacity * 4096 + scale_bytes.numel()], scale_bytes)
            if capacity == 16:
                for row in (0, 3, 7, 15):
                    state.seq_lens.fill_(past + row)
                    state.slot_mapping.fill_(past + row)
                    take = slice(row, row + 1)
                    arguments = (query[take], gate[take], topk[take].clone(), *state_args,
                                 weight.flatten(1), scale, identity[take])
                    result = tuple(torch.empty_like(value[take]) for value in actual)
                    fused.run_into(*arguments, *result)
                    for output, (value, single) in enumerate(zip(actual, result, strict=True)):
                        assert torch.equal(value[take], single), (past, row, output,
                                                                    (value[take] - single).abs().max().item())
        assert all(phase["spill_bytes"] == 0 for phase in fused.resource_report)


@pytest.mark.gpu
@pytest.mark.nvidia
def test_paged_flash_sorted_union_preserves_group_order_and_masks(tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires NVIDIA SM120")
    from flagmega.codegen.triton.templates import KernelTemplateSpec, TritonTemplateRegistry

    registry = TritonTemplateRegistry()
    spec = KernelTemplateSpec("dsa_paged_attention", "sm120_paged_flash", "nvidia", "sm120")
    fields = dict(
        family="dsa_paged_attention", variant="sm120_paged_flash", flash_phase="union",
        signature="POS, TOPK, BLOCKS, MASKS, COUNTS, TOKENS", position="POS", topk="TOPK",
        topk_strides=(2051, 1), union_blocks="BLOCKS", union_masks="MASKS", union_counts="COUNTS",
        tokens="TOKENS", union_slots_per_query=512,
    )
    sources = ["import triton\nimport triton.language as tl\nimport triton.experimental.tle.language as tle\n"]
    for name, sort in (("scan", False), ("sorted_union", True)):
        rendered = registry.render_kernel(spec, dict(
            render_calls=[dict(fields, symbol=name, union_sort=sort)],
            platform="nvidia", num_warps=8, distributed_entry=False, mesh_hierarchy=(),
        )).source
        if sort:
            assert "tl.sort(" in rendered
        sources.append(rendered)
    source = tmp_path / "union.py"
    source.write_text("\n".join(sources))
    kernels = runpy.run_path(str(source))

    for base, tokens in ((8191, 5), (196609, 257), (262131, 259)):
        lanes = torch.arange(512)[None, :]
        query = torch.arange(tokens)[:, None]
        groups = (base + tokens + 3) // 4
        selected = (query * 509 + lanes) % groups
        selected = torch.where((query + lanes) % 33 == 0, -1, selected * 4)
        topk = torch.full((tokens, 2051), -(1 << 31), dtype=torch.int32)
        topk[:, :2048:4] = selected
        topk = topk.cuda()
        tiles = (tokens + 3) // 4
        pos = torch.tensor([base], dtype=torch.int32, device="cuda")

        def launch(name):
            blocks = torch.full((tiles, 2048), -1, dtype=torch.int32, device="cuda")
            masks = torch.zeros((tiles, 2048), dtype=torch.uint8, device="cuda")
            counts = torch.zeros(tiles, dtype=torch.int32, device="cuda")
            compiled = kernels[name][(tiles,)](pos, topk, blocks, masks, counts, tokens, num_warps=8)
            assert compiled.n_spills == 0
            return blocks, masks, counts

        for expected, actual in zip(launch("scan"), launch("sorted_union"), strict=True):
            assert torch.equal(expected, actual)


@pytest.mark.gpu
@pytest.mark.nvidia
def test_verify_pooled_rank_partitions_preserve_ordered_ties(tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires NVIDIA SM120")
    from flagmega.abi.programs.prefill_projection import pooled_verify_rank_geometry
    from flagmega.codegen.triton.templates import KernelTemplateSpec, TritonTemplateRegistry

    registry = TritonTemplateRegistry()
    spec = KernelTemplateSpec("qsa_indexer", "sm120_prefill", "nvidia", "sm120")
    groups, strip, ratio, budget = 65600, 16, 4, 2048
    width = budget + ratio - 1
    fields = dict(
        family="qsa_indexer", variant="sm120_prefill", can_rank=True, pooled_index=True,
        verify_parallel_rows=True, signature="POS, KEYS, RESULT, TOKENS", active_tokens="TOKENS",
        position="POS", rank_keys="KEYS", result="RESULT", strip_start=0, pooled_strip=strip,
        groups=groups, ratio=ratio, ratio_tile=ratio, budget=budget, width=width,
        output_tile=4096, output_stride=width,
    )
    rank = pooled_verify_rank_geometry(groups, ratio, budget, strip)
    sources = ["import triton\nimport triton.language as tl\n"]
    phases = (
        ("reference", "pooled_radix", {}),
        ("candidate", "pooled_radix", rank),
        ("histogram", "parallel_histogram", rank),
        ("threshold", "parallel_threshold", rank),
        ("select", "parallel_selection", rank),
    )
    for name, phase, geometry in phases:
        sources.append(registry.render_kernel(spec, dict(
            render_calls=[dict(fields, **geometry, qsa_phase=phase, symbol=name)],
            platform="nvidia", num_warps=4, distributed_entry=False, mesh_hierarchy=(),
        )).source)
    source = tmp_path / "pooled_rank.py"
    source.write_text("\n".join(sources))
    kernels = runpy.run_path(str(source))
    generator = torch.Generator(device="cuda").manual_seed(569)
    for base, tokens, levels in ((37, 4, 7), (24573, 8, 1), (262139, 8, 5), (262139, 16, 128)):
        pos = torch.tensor([base], device="cuda", dtype=torch.int32)
        keys = torch.randint(levels, (strip, groups), dtype=torch.uint8, device="cuda", generator=generator)
        expected = torch.full((tokens, width), -2, dtype=torch.int32, device="cuda")
        actual = torch.full_like(expected, -2)
        baseline = kernels["reference"][(strip,)](pos, keys, expected, tokens, num_warps=4)
        assert baseline.n_spills == 0
        for phase, grid in (("histogram", (strip, rank["radix_parts"])), ("threshold", (strip,)),
                            ("select", (strip, rank["radix_parts"])), ("candidate", (strip,))):
            compiled = kernels[phase][grid](pos, keys, actual, tokens, num_warps=4)
            assert compiled.n_spills == 0
        assert torch.equal(expected, actual)


def test_verify_pooled_rank_launch_abi_checks_order_and_grid(monkeypatch):
    from types import SimpleNamespace

    from flagmega.abi.package.call_abi import dynamic_grid_expressions
    from flagmega.abi.programs import validation
    from flagmega.errors import ArtifactError
    from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
    from flagmega.ir.schemas.states.paged_attention import PagedAttentionStateConfig

    tokens = ir.DimVar("tokens", 1, 16)
    config = PagedAttentionStateConfig(1, 1, 128, num_blocks=1025, pooled_ratio=4)
    module = SimpleNamespace(node_map={
        "query": SimpleNamespace(type=ir.tensor_type("float32", (tokens, 4, 128))),
        "state": SimpleNamespace(type=config.ref_type),
        "qsa": SimpleNamespace(inputs=("query", "state")),
    })
    dispatch = SimpleNamespace(semantic_attrs={"token_budget": 2048})
    monkeypatch.setattr(validation, "kernel_dispatch_for_call", lambda module, node: dispatch)
    recipe = TaskLaunchRecipe(ir.ceil_div(tokens, 4), 1, "ordinary")
    request = {"symbol": "qsa", "calls": ["qsa"]}
    selected = {"qsa": {"variant": "sm120_prefill", "verify_parallel_rows": True}}

    def phase(symbol, grid, **kwargs):
        return dict(entry_symbol=symbol, grid=grid, calls=["qsa"], call_path=[],
                    requires_grid_wide_sync=False, num_warps=4, **kwargs)

    commit = phase("qsa_commit", recipe.grid_upper_bound, launch_recipe=recipe.to_data(),
                   dynamic_grid_expressions=dynamic_grid_expressions(recipe))
    score = phase("qsa_score_0", (4 * 257, 1, 1))
    radix = phase("qsa", (16, 1, 1))
    histogram = phase("qsa_parallel_histogram", (16, 33, 1))
    threshold = phase("qsa_parallel_threshold", (16, 1, 1))
    selection = phase("qsa_parallel_selection", (16, 33, 1))

    for phases in ([commit, score, radix], [commit, score, histogram, threshold, selection, radix]):
        for index in range(len(phases)):
            validation._verify_pooled_qsa_indexer(phases, index, request, len(phases), module, selected)
    for phases in (
        [commit, score, histogram, selection, threshold, radix],
        [commit, score, histogram, threshold, radix],
    ):
        with pytest.raises(ArtifactError, match="ordered"):
            validation._verify_pooled_qsa_indexer(phases, 0, request, len(phases), module, selected)
    phases = [commit, score, dict(histogram, grid=(16, 32, 1)), threshold, selection, radix]
    with pytest.raises(ArtifactError, match="ranking launch"):
        validation._verify_pooled_qsa_indexer(phases, 0, request, len(phases), module, selected)
