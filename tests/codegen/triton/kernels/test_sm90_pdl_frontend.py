# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from types import SimpleNamespace

import pytest

from flagmega import ir
from flagmega.contracts.target import ModuleProfile
from flagmega.codegen.triton.candidates.core import TritonCandidateContext
from flagmega.codegen.triton.renderers.attention.platforms.nvidia.sm90.pdl_frontend import RmsQkvProjCandidateProvider
from flagmega.codegen.triton.programs.kernel_programs import target_kernel_programs
from flagmega.errors import IRSchemaError, IRVerificationError
from flagmega.targets.nvidia.sm90.pdl_policy import supports_sm90_pdl_ordinary_decode
from flagmega.ir.schemas.states.paged_attention import PagedAttentionStateConfig
from flagmega.runtime.states.paged_attention import create_paged_attention_state
from flagmega.dialects.hardware.nvidia.sm90.ops.pdl_frontend import RmsQkvProj, RopeKvCacheGqaDecode
from flagmega.targets.nvidia.sm90.passes.form_pdl_frontend import form_sm90_pdl_frontend
from flagmega.rules import DataflowRewriter
from flagmega.rules.neutral.fusion.decompose_rms_norm import decompose_rms_norm_rule
from flagmega.runtime.hal.nvidia.launch import compilation_options
from flagmega.runtime.core.prepared import ResourceContract
from flagmega.targets.nvidia.capability import Sm89Capability, Sm90Capability
from flagmega.targets.nvidia.sm90.target import NvidiaSm90Target


def test_pdl_capability_round_trip():
    data = Sm90Capability().to_data()
    assert "pdl" in Sm90Capability.from_data(data).features
    data.pop("supports_pdl")
    assert Sm90Capability.from_data(data).supports_pdl is True
    assert Sm90Capability.from_data({**data, "supports_pdl": False}).supports_pdl is False
    assert Sm89Capability().to_data()["supports_pdl"] is False
    with pytest.raises(IRSchemaError, match="supports_pdl"):
        Sm90Capability(supports_pdl=1)


@pytest.mark.parametrize("value,capability,synchronized,valid", [
    (True, Sm90Capability(), False, True),
    (False, Sm90Capability(supports_pdl=False), False, True),
    (1, Sm90Capability(), False, False),
    (True, Sm89Capability(), False, False),
    (True, Sm90Capability(supports_pdl=False), False, False),
    (True, Sm90Capability(), True, False),
])
def test_program_pdl_validation(value, capability, synchronized, valid):
    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    x = builder.var("x", ir.tensor_type("bfloat16", (1,)), id="x")
    builder.function("main", (x,), (x,))
    module = builder.build(entry="main")
    program = dict(symbol="flagmega_main_0", calls=("x",), num_warps=4, launch_pdl=value,
                   requires_grid_wide_sync=synchronized)
    module = replace(module, metadata={"kernel_program_partition": [program]})
    if valid:
        assert target_kernel_programs(module, capability)[0]["launch_pdl"] is value
    else:
        with pytest.raises(IRVerificationError, match="PDL|launch_pdl"):
            target_kernel_programs(module, capability)


def test_runtime_pdl_options(monkeypatch):
    pytest.importorskip("triton")
    monkeypatch.setattr("triton.backends.nvidia.distributed.Distributed.get_extern_libs", lambda self: {})
    contract = ResourceContract(4, 1)
    assert compilation_options(contract, launch_pdl=True)["launch_pdl"] is True
    assert compilation_options(contract, launch_pdl=False)["launch_pdl"] is False
    with pytest.raises(ValueError, match="strict bool"):
        compilation_options(contract, launch_pdl=1)
    with pytest.raises(ValueError, match="NVIDIA"):
        compilation_options(contract, "amd-gfx1100", launch_pdl=True)
    with pytest.raises(ValueError, match="grid-wide"):
        compilation_options(replace(contract, requires_grid_wide_sync=True), launch_pdl=True)


def _frontend(rotary_dim=32, *, layer_before_projection=True):
    builder = ir.IRBuilder(dialect="high_level", stage="imported",
                           metadata={"mode": "decode-1", "tokens_per_call": 1, "sm90_pdl_ordinary_decode": True})
    config = PagedAttentionStateConfig(1, 2, 32, block_size=32, num_blocks=2)

    def var(name, shape, dtype="bfloat16"):
        return builder.var(name, ir.tensor_type(dtype, shape), id=name)

    def call(op, name, *inputs, **attrs):
        prepared = ir.get_definition(op).prepare(inputs, attrs)
        return builder.call(op, prepared.inputs, prepared.result_type, id=name,
                            attrs=prepared.attrs, effect=prepared.effect)

    hidden = var("hidden", (1, 128))
    scale = var("scale", (128,))
    q_weight = var("q_weight", (128, 128))
    k_weight = var("k_weight", (64, 128))
    v_weight = var("v_weight", (64, 128))
    cos = var("cos", (1, 1, rotary_dim), "float32")
    sin = var("sin", (1, 1, rotary_dim), "float32")
    state = builder.var("state", config.ref_type, id="state")
    def layer_const():
        return call("builtin.scalar_const", "layer", result_type=ir.tensor_type("int32", ()), value=0)

    if layer_before_projection:
        layer = layer_const()
    no = call("builtin.scalar_const", "no", result_type=ir.tensor_type("bool", ()), value=False)
    yes = call("builtin.scalar_const", "yes", result_type=ir.tensor_type("bool", ()), value=True)
    norm = call("nn.rms_norm", "norm", hidden, scale, epsilon=1e-5, weight_bias=0.0)
    weights = tuple(call("tensors.permute", weight.id + "_kn", weight, axes=(1, 0))
                    for weight in (q_weight, k_weight, v_weight))
    none = call("builtin.none", "none")
    qkv = call("nn.qkv_parallel_linear", "projection", norm, *weights, *((none,) * 9),
               num_heads=4, num_kv_heads=2, output_data_type="bfloat16")
    packed = []
    for i, heads in enumerate((4, 2, 2)):
        x = call("builtin.get_item", f"part_{i}", qkv, index=i)
        x = call("tensors.reshape", f"head_{i}", x, shape=(1, heads, 32))
        if i < 2:
            x = call("nn.rope", f"rotate_{i}", x, cos, sin, rotary_dim=rotary_dim)
        packed.append(call("tensors.pack", f"pack_{i}", x, lanes=(8,), axes=(2,)))
    layout = ("seq", "head", "dim")
    if not layer_before_projection:
        layer = layer_const()
    updated = call("nn.update_paged_attention_kv_cache", "write_k", packed[1], state, layer, no,
                   cache_kind="key", layout=layout)
    updated = call("nn.update_paged_attention_kv_cache", "write_v", packed[2], updated, layer, yes,
                   cache_kind="value", layout=layout)
    out = call("nn.paged_attention", "attend", packed[0], updated, layer, scale=32 ** -0.5,
               layout=layout, hidden_size=128)
    out = call("tensors.unpack", "result", out, axes=(2,))
    builder.function("main", (hidden, scale, q_weight, k_weight, v_weight, cos, sin, state), (out, updated))
    return builder.build(entry="main"), config


@pytest.mark.parametrize("decomposed", [False, True])
def test_fuse_frontend_and_round_trip(tmp_path, decomposed):
    module, _ = _frontend()
    if decomposed:
        module = DataflowRewriter((decompose_rms_norm_rule(),)).rewrite(module)
    fused = form_sm90_pdl_frontend(module)
    assert fused.node_map["projection"].op == "nn.rms_qkv_proj"
    assert len(fused.node_map["projection"].inputs) == 9
    assert fused.node_map["result.gqa"].op == "nn.rope_kv_cache_gqa_decode"
    assert all(fused.node_map[value].op == "builtin.none"
               for value in fused.node_map["result.gqa"].inputs[1:5])
    assert all(f"part_{i}" not in fused.node_map and f"head_{i}" not in fused.node_map
               for i in range(3))
    assert "write_k" not in fused.node_map and "attend" not in fused.node_map
    path = tmp_path / "fused.py"
    ir.emit_module(fused, path)
    assert ir.load_module(path).semantic_hash == fused.semantic_hash


def test_pdl_opt_in_keeps_topology():
    module, _ = _frontend()
    module = replace(module, metadata={
        **{key: value for key, value in module.metadata.items() if key not in {"mode", "tokens_per_call"}},
        "shape_bucket_binding": {"ranges": {"tokens": (1, 1)}},
    })
    fused = form_sm90_pdl_frontend(module)
    target = NvidiaSm90Target()
    assert supports_sm90_pdl_ordinary_decode(module, target)
    interval = replace(module, metadata={**module.metadata, "shape_bucket_binding": {"ranges": {"tokens": (2, 16)}}})
    assert not supports_sm90_pdl_ordinary_decode(interval, target)
    assert supports_sm90_pdl_ordinary_decode(fused, target)
    assert target.for_profile(ModuleProfile.from_module(fused)).options.placements[0].hierarchy == (8, 16)
    assert not supports_sm90_pdl_ordinary_decode(fused, NvidiaSm90Target(Sm90Capability(supports_pdl=False)))
    assert not supports_sm90_pdl_ordinary_decode(fused, target.with_placement(target.options.placements[0]))
    assert not supports_sm90_pdl_ordinary_decode(replace(fused, metadata={**fused.metadata, "layer": 0}), target)


@pytest.mark.parametrize("sm_count", [16, 37, 40, 78, 132])
def test_rms_projection_candidate_preserves_target_sm_count(sm_count):
    module, _ = _frontend()
    module = form_sm90_pdl_frontend(module)
    target = NvidiaSm90Target()
    target = target.with_topology(replace(target.machine.topology, sm_count=sm_count))
    context = TritonCandidateContext(module, target, {}, {}, {}, frozenset(), False,
                                     target.triton_implementation_model)
    candidate, = RmsQkvProjCandidateProvider().propose(module.node_map["projection"], context).candidates
    assert candidate.parameters["sm_count"] == sm_count


def test_pdl_attention_arrival_counter_workspace():
    module, _ = _frontend()
    module = form_sm90_pdl_frontend(module)
    target = NvidiaSm90Target().for_profile(ModuleProfile.from_module(module))
    node = module.node_map["result.gqa"]
    candidate = ir.Candidate("test.attention", {"family": "rope_kv_cache_gqa_decode", "variant": "sm90_pdl"})
    other = ir.Candidate("test.other", {"family": "rope_kv_cache_gqa_decode", "variant": "portable"})
    selected, unchanged = target.tir_selection_policy.workspace_annotator(
        node, (candidate, other), module, mesh_hierarchy=(1, 1))
    assert selected.parameters["workspaces"] == ({
        "name": "gqa_arrival_counter", "type": ir.tensor_type("int32", (1,)),
        "memory_space": "workspace", "alignment": 128, "lifetime": "persistent_zeroed",
    },)
    assert unchanged == other


@pytest.mark.parametrize("split_kv", (2, 4))
def test_pdl_attention_split_workspaces(split_kv):
    module, _ = _frontend()
    module = form_sm90_pdl_frontend(module)
    target = NvidiaSm90Target().for_profile(ModuleProfile.from_module(module))
    node = module.node_map["result.gqa"]
    _, heads, width = ir.logical_type(module.node_map[node.inputs[0]].type).shape
    candidate = ir.Candidate("test.attention", {
        "family": "rope_kv_cache_gqa_decode", "variant": "sm90_pdl", "split_kv": split_kv,
    })
    selected, = target.tir_selection_policy.workspace_annotator(
        node, (candidate,), module, mesh_hierarchy=(1, 1))
    counter, partials, arrival = selected.parameters["workspaces"]
    assert counter["name"] == "gqa_arrival_counter"
    assert partials == {
        "name": "gqa_split_partials", "type": ir.tensor_type("float32", (heads, split_kv, width + 4)),
        "memory_space": "workspace", "alignment": 128, "lifetime": "invocation",
    }
    assert arrival == {
        "name": "gqa_split_arrival", "type": ir.tensor_type("int32", (heads,)),
        "memory_space": "workspace", "alignment": 128, "lifetime": "persistent_zeroed",
    }


@pytest.mark.parametrize("position", [0, 31, 32])
@pytest.mark.parametrize("rotary_dim", [16, 32])
def test_fp32_evaluation_and_paged_state(position, rotary_dim):
    torch = pytest.importorskip("torch")
    generator = torch.Generator().manual_seed(71)
    source, config = _frontend(rotary_dim)
    fused = form_sm90_pdl_frontend(source)
    legacy = form_sm90_pdl_frontend(_frontend(rotary_dim, layer_before_projection=False)[0])
    assert len(legacy.node_map["projection"].inputs) == 5
    assert legacy.node_map["result.gqa"].inputs[1:5] == ("head_1", "head_2", "cos", "sin")
    hidden, scale, *weights = (torch.randn(shape, generator=generator).bfloat16() for shape in (
        (1, 128), (128,), (128, 128), (64, 128), (64, 128)))
    context = SimpleNamespace(torch=torch)
    q, k, v = RmsQkvProj.evaluate(legacy.node_map["projection"], (hidden, scale, *weights), context)
    state = create_paged_attention_state(config)
    state.kv_caches.normal_(generator=generator)
    state.block_table = state.block_table.flip(1).contiguous()
    state.seq_lens.fill_(position)
    fused_state = create_paged_attention_state(config)
    for field, _ in config.ref_type.fields:
        getattr(fused_state, field).copy_(getattr(state, field))
    angles = torch.randn((1, 1, rotary_dim), generator=generator)
    cos, sin = angles.cos(), angles.sin()
    query, key, value = (q.view(1, 4, 32), k.view(1, 2, 32), v.view(1, 2, 32))
    output, updated = RopeKvCacheGqaDecode.evaluate(
        legacy.node_map["result.gqa"], (query, key, value, cos, sin, state, 0, True), context,
    )
    assert output.shape == (1, 4, 32) and output.isfinite().all()
    assert updated is state and state.sequence_length == position + 1
    assert state.kv_caches[1 - position // 32, 0, 1, position % 32].reshape_as(value).equal(value)
    q_rot, appended = RmsQkvProj.evaluate(
        fused.node_map["projection"], (hidden, scale, *weights, cos, sin, fused_state, 0), context)
    assert appended is fused_state and appended.sequence_length == position
    actual, advanced = RopeKvCacheGqaDecode.evaluate(
        fused.node_map["result.gqa"], (q_rot, None, None, None, None, appended, 0, True), context)
    assert advanced is fused_state
    torch.testing.assert_close(actual, output, atol=0, rtol=0)
    for field, _ in config.ref_type.fields:
        torch.testing.assert_close(getattr(advanced, field), getattr(updated, field), atol=0, rtol=0)


@pytest.mark.parametrize("load_policy, load_instruction", (
    ("tl", None),
    ("evict_first_l2_256b", "ld.global.L1::evict_first.L2::256B.v4.b32"),
    ("no_alloc_l2_128b", "ld.global.L1::no_allocate.L2::128B.v4.b32"),
    ("no_alloc_ef_128b", "ld.global.L1::no_allocate.L2::128B.L2::cache_hint.v4.b32"),
    ("no_alloc_l2_256b", "ld.global.L1::no_allocate.L2::256B.v4.b32"),
    ("no_alloc_ef_256b", "ld.global.L1::no_allocate.L2::256B.L2::cache_hint.v4.b32"),
))
def test_paired_qkv_prefetches_two_vector_tiles_before_wait(load_policy, load_instruction):
    from flagmega.codegen.triton.templates import TritonTemplateRegistry

    pointers = {key: key for key in ("hidden", "norm_weight", "q_weight", "k_weight", "v_weight",
                                     "q", "cache", "seq_lens", "block_table", "cosine", "sine")}
    call = dict(
        **pointers, family="rms_qkv_proj", fused_rope_kv=True, symbol="paired_qkv",
        signature=", ".join(pointers), width=2048, n_q=2048, n_k=512, head_dim=64,
        rotary_dim=64, block_size=256, num_layers=1, layer_id=0,
        epsilon=1e-5, round_before_scale=True,
        parameters=dict(tile_n=4, block_k=512, prefetch_k=2, load_policy=load_policy, release_early=False),
    )
    source = TritonTemplateRegistry().render("kernels/attention/rms_qkv_proj/platforms/nvidia/sm90/pdl.py.jinja",
                                             dict(render_calls=[call], launch_pdl=True, num_warps=2))
    before_wait, after_wait = source.split("griddepcontrol.wait;")
    assert "BlockEncoding([1, 8], [1, 32], [2, 1], [1, 0])" in before_wait
    assert "current = (" in before_wait and "second = (" in before_wait
    assert "current = second" in after_wait and "current = following" in after_wait
    assert "_pdl_pair_dot" not in source
    assert "dtype=tl.bfloat16, is_pure=False, pack=8" in source
    if load_instruction is not None:
        assert load_instruction in before_wait
    if load_policy in ("no_alloc_ef_128b", "no_alloc_ef_256b"):
        assert "createpolicy.fractional.L2::evict_first.b64" in before_wait


def test_paired_qkv_distributes_four_warps_across_rows_and_columns():
    from flagmega.codegen.triton.templates import TritonTemplateRegistry

    pointers = {key: key for key in ("hidden", "norm_weight", "q_weight", "k_weight", "v_weight",
                                     "q", "cache", "seq_lens", "block_table", "cosine", "sine")}
    call = dict(
        **pointers, family="rms_qkv_proj", fused_rope_kv=True, symbol="paired_qkv",
        signature=", ".join(pointers), width=2048, n_q=2048, n_k=512, head_dim=64,
        rotary_dim=64, block_size=256, num_layers=1, layer_id=0,
        epsilon=1e-5, round_before_scale=True,
        parameters=dict(tile_n=4, block_k=512, load_policy="no_alloc_l2_256b"),
    )
    source = TritonTemplateRegistry().render("kernels/attention/rms_qkv_proj/platforms/nvidia/sm90/pdl.py.jinja",
                                             dict(render_calls=[call], launch_pdl=True, num_warps=4))
    before_wait, after_wait = source.split("griddepcontrol.wait;")
    assert "BlockEncoding([1, 8], [1, 32], [2, 2], [1, 0])" in before_wait
    assert "ld.global.L1::no_allocate.L2::256B.v4.b32" in source
    for table in ("cosine", "sine"):
        assert f"tl.load({table} +" not in before_wait
        assert f"tl.load({table} +" in after_wait
    assert "for next_tile" not in source


@pytest.mark.parametrize("q_heads_per_cta", (1, 4))
@pytest.mark.parametrize("pre_rotated", (True, False))
def test_gqa_decouples_history_tiles_with_one_dimensional_state(q_heads_per_cta, pre_rotated):
    from flagmega.codegen.triton.templates import TritonTemplateRegistry

    pointers = {key: key for key in ("query", "key", "value", "cache", "seq_lens", "block_table",
                                     "cosine", "sine", "slot_mapping", "query_start_loc", "result")}
    call = dict(
        **pointers, family="rope_kv_cache_gqa_decode", symbol="gqa", signature=", ".join(pointers),
        head_dim=64, rotary_dim=0 if pre_rotated else 64, num_q_heads=32, num_kv_heads=8,
        q_heads_per_cta=q_heads_per_cta, block_size=256, num_layers=1, layer_id=0,
        block_n=32, prefetch_n=256, scale=0.125, pre_rotated=pre_rotated, advance=False,
        parameters=dict(num_stages=1, issue_v_with_k=True),
    )
    source = TritonTemplateRegistry().render("kernels/attention/rope_kv_cache_gqa_decode/platforms/nvidia/sm90/pdl.py.jinja",
                                             dict(render_calls=[call], launch_pdl=True, num_warps=8))
    body = source.split("def gqa(", 1)[1]
    assert "BLOCK_N: tl.constexpr = 32" in body
    assert "PREFETCH_N: tl.constexpr = 256" in body
    assert "if pos > PREFETCH_N // BLOCK_N * BLOCK_N:" in body
    assert "_pdl_attention_init_1d(" in body and "_pdl_attention_update_1d(" in body
    assert "row_acc" not in body
    assert ("query = _pdl_rotate(" in body) == (not pre_rotated)
    assert ("queries += (query,)" in body) == (not pre_rotated and q_heads_per_cta > 1)


def _render_pdl_family(family, warps, **call):
    import textwrap

    from flagmega.codegen.triton.templates import TritonTemplateRegistry

    source = TritonTemplateRegistry().render(
        f"kernels/attention/{family}/platforms/nvidia/sm90/pdl.py.jinja",
        dict(render_calls=[dict(call, family=family)], launch_pdl=True, num_warps=warps),
    )
    return textwrap.dedent(source)


def _chunked_gqa_source(mode, group, pre_rotated, *, warps=4, block=64, prefetch=256, chunk=None,
                        slice_n=64, split_kv=1, advance=False, inline_advance=False, **parameters):
    pointers = {key: f"{key}_ptr" for key in ("query", "key", "value", "cache", "seq_lens", "block_table",
                                             "cosine", "sine", "slot_mapping", "query_start_loc", "result")}
    if split_kv > 1:
        pointers.update(gqa_split_partials="partials", gqa_split_arrival="split_arrival")
    if split_kv > 1 or inline_advance:
        pointers.update(gqa_arrival_counter="gqa_arrival")
    return _render_pdl_family(
        "rope_kv_cache_gqa_decode", warps, **pointers, symbol="flagmega_main_rope_kv_cache_gqa_decode",
        signature=", ".join(pointers.values()), head_dim=64, rotary_dim=0 if pre_rotated else 64,
        num_q_heads=32, num_kv_heads=8, q_heads_per_cta=group, block_size=256, num_layers=1,
        layer_id=0, block_n=block, prefetch_n=prefetch, chunk_n=chunk or (16 if mode == "local_chunked" else 64),
        softmax_mode=mode, scale=0.125, pre_rotated=pre_rotated, advance=advance,
        slice_n=slice_n, split_kv=split_kv, inline_advance_seq=split_kv > 1 or inline_advance,
        parameters=dict(num_stages=1, issue_v_with_k=True, **parameters),
    )


@pytest.mark.parametrize("mode", ("local_chunked", "1d_chunked"))
@pytest.mark.parametrize("group", (1, 2, 4))
@pytest.mark.parametrize("pre_rotated", (True, False))
def test_chunked_gqa_stages_history_and_final_merge(mode, group, pre_rotated):
    body = _chunked_gqa_source(mode, group, pre_rotated).split("def flagmega_main_rope_kv_cache_gqa_decode(", 1)[1]
    before, after = body.split("griddepcontrol.wait;")
    assert "tl.static_range(NUM_CHUNKS)" in before and "prefetched_v +=" in before
    assert "tl.float32" not in before and ".nc" not in before
    assert "keys_f32 = keys_raw.to(tl.float32)" in after
    assert "tl.static_range(SUB_CHUNKS)" in after
    if mode == "local_chunked":
        assert "_pdl_attention_finish(" in after
        if pre_rotated:
            assert after.index("key = tl.load(current_ptr") > after.index("tl.static_range(SUB_CHUNKS)")
    else:
        assert "tl.max(scores, 0)" in after


@pytest.mark.parametrize("block", (32, 64))
def test_gqa_2d_prefix_reduces_to_1d_before_overflow(block):
    source = _chunked_gqa_source("2d_1d_tail", 1, True, block=block)
    body = source.split("def flagmega_main_rope_kv_cache_gqa_decode(", 1)[1]
    before, after = body.split("griddepcontrol.wait;")
    assert "tl.arange(0, PREFETCH_N)" in before
    assert before.count("first_keys = tl.load(") == before.count("first_values = tl.load(") == 1
    assert "tl.static_range" not in body and "row_acc" not in body
    assert ".nc" not in before and "tl.float32" not in before
    assert after.index("prefix_score =") < after.index("key = tl.load(current_ptr")
    prefix, tail = after.split("if pos > PREFETCH_N:")
    assert "acc_1d = tl.sum(" in prefix
    assert "tl.range(PREFETCH_N, pos, BLOCK_N, num_stages=1)" in tail
    assert "_pdl_attention_update_1d(" in tail


@pytest.mark.parametrize(("parameters", "chunk", "mode"), (
    ({"block_n": 32}, 32, "1d"),
    ({"block_n": 32, "prefetch_n": 256, "softmax_mode": "2d_1d_tail"}, 32, "2d_1d_tail"),
    ({"block_n": 32, "use_2d_softmax": True}, 32, "2d"),
    ({"block_n": 32, "prefetch_n": 256, "use_2d_softmax": True}, 32, "1d"),
    ({"block_n": 64, "prefetch_n": 32, "chunk_n": 64, "softmax_mode": "1d_chunked"}, 32, "1d_chunked"),
))
def test_gqa_renderer_chunk_and_legacy_mode(monkeypatch, parameters, chunk, mode):
    rendered = _render_gqa_call(monkeypatch, parameters)
    assert (rendered["chunk_n"], rendered["softmax_mode"]) == (chunk, mode)


@pytest.mark.parametrize("parameters", ({"chunk_n": 0}, {"chunk_n": 3}, {"softmax_mode": "invalid"}))
def test_gqa_renderer_rejects_invalid_chunk_parameters(monkeypatch, parameters):
    from flagmega.errors import CodegenError

    with pytest.raises(CodegenError, match="history chunk|softmax mode"):
        _render_gqa_call(monkeypatch, dict(block_n=32, **parameters))


def _render_gqa_call(monkeypatch, parameters):
    from flagmega.codegen.triton.renderers.attention.platforms.nvidia.sm90 import pdl_frontend as sm90_pdl_frontend

    monkeypatch.setattr(sm90_pdl_frontend, "_parameter", lambda *_: {})
    monkeypatch.setattr(sm90_pdl_frontend, "_buffer", lambda *args: args[-1])
    monkeypatch.setattr(sm90_pdl_frontend, "_shape", lambda _: (1, 32, 64))
    monkeypatch.setattr(sm90_pdl_frontend, "_scalar_expression", lambda value: value)
    monkeypatch.setattr(sm90_pdl_frontend, "_cache_view",
                        lambda *_: dict(block_size=256, num_kv_heads=8))
    monkeypatch.setattr(sm90_pdl_frontend, "_checked_native_views", lambda *args, **kwargs: {})
    rendered = sm90_pdl_frontend.rope_kv_cache_gqa_decode_call(
        dict(parameters=parameters, semantic_attrs={"scale": None}),
    )
    return rendered


@pytest.mark.parametrize(("group", "prefetch", "split_kv", "mode"), (
    (1, 64, 1, "2d_1d_tail"),
    (2, 128, 1, "2d_1d_tail"),
    (4, 256, 1, "2d_1d_tail"),
    (4, 256, 2, "quad_2d_1d_tail"),
    (4, 256, 4, "quad_2d_1d_tail"),
))
def test_gqa_renderer_accepts_grouped_prefix_and_split(monkeypatch, group, prefetch, split_kv, mode):
    rendered = _render_gqa_call(monkeypatch, dict(
        block_n=32, prefetch_n=prefetch, softmax_mode=mode, split_kv=split_kv,
        num_warps=8, slice_n=64, q_heads_per_cta=group,
    ))
    assert (rendered["q_heads_per_cta"], rendered["prefetch_n"], rendered["split_kv"]) == (
        group, prefetch, split_kv,
    )


@pytest.mark.parametrize(("mode", "prefetch", "split_kv", "warps", "slice_n", "group"), (
    ("tri_2d_1d_tail", 192, 1, 8, 32, 2),
    ("quad_2d_1d_tail", 256, 1, 8, 128, 1),
    ("quad_2d_1d_tail", 256, 2, 4, 64, 1),
    ("quad_2d_1d_tail", 128, 4, 2, 8, 1),
))
def test_gqa_renderer_sliced(monkeypatch, mode, prefetch, split_kv, warps, slice_n, group):
    rendered = _render_gqa_call(monkeypatch, dict(
        block_n=32, prefetch_n=prefetch, softmax_mode=mode, split_kv=split_kv,
        num_warps=warps, slice_n=slice_n, q_heads_per_cta=group,
    ))
    assert (rendered["prefetch_n"], rendered["slice_n"], rendered["split_kv"]) == (prefetch, slice_n, split_kv)


@pytest.mark.parametrize("overrides", (
    {"prefetch_n": 288}, {"prefetch_n": 176}, {"slice_n": 16}, {"slice_n": 24},
    {"q_heads_per_cta": 8}, {"split_kv": 3}, {"split_kv": 4, "q_heads_per_cta": 2},
    {"split_kv": 4, "prefetch_n": 192, "slice_n": 32},
    {"split_kv": 2, "softmax_mode": "2d_1d_tail"},
))
def test_gqa_renderer_rejects_invalid_slice_geometry(monkeypatch, overrides):
    from flagmega.errors import CodegenError

    parameters = dict(block_n=32, prefetch_n=256, softmax_mode="quad_2d_1d_tail", num_warps=8, slice_n=32)
    with pytest.raises(CodegenError):
        _render_gqa_call(monkeypatch, parameters | overrides)


def _load_pdl_source(tmp_path, source, symbol):
    import runpy

    generated = tmp_path / f"{symbol}.py"
    generated.write_text(
        "import triton\nimport triton.language as tl\nimport triton.experimental.tle.language as tle\n"
        + source
    )
    return runpy.run_path(str(generated))[symbol]


@pytest.fixture
def sm90_device():
    import torch

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("requires NVIDIA SM90")
    return torch.device("cuda", 0)


def _assert_clean_kernel(compiled):
    assert compiled.n_spills == 0
    assert compiled.metadata.ptxas_spill_store_bytes == compiled.metadata.ptxas_spill_load_bytes == 0
    assert "ttg.convert_layout" not in compiled.asm["ttgir"]
    prefix = compiled.asm["ptx"].split("griddepcontrol.wait;", 1)[0]
    assert ".nc" not in prefix


_SLICED_POSITIONS = (0, 1, 32, 64, 65, 128, 129, 159, 160, 192, 193, 255, 256, 271)


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("mode", "group", "warps", "block", "prefetch", "slice_n", "split_kv"),
    [
        (mode, group, 4, 64, 256, 64, 1)
        for mode in ("local_chunked", "1d_chunked")
        for group in (1, 2, 4)
    ] + [("2d_1d_tail", 1, warps, block, 256, 64, 1) for warps in (4, 8) for block in (32, 64)]
    + [("2d_1d_tail", group, 8, 32, prefetch, 64, 1)
       for group, prefetch in ((1, 64), (2, 128), (4, 64), (4, 256))]
    + [("quad_2d_1d_tail", 4, 8, 32, 256, 64, split) for split in (2, 4)]
    + [
        (mode, group, 8, 32, prefetch, slice_n, 1)
        for mode, prefetch in (("quad_2d_1d_tail", 256), ("tri_2d_1d_tail", 192))
        for group in (1, 2)
        for slice_n in (32, 64)
    ] + [
        ("quad_2d_1d_tail", 1, warps, 32, 128, 16, split_kv)
        for warps in (2, 4)
        for split_kv in (2, 4)
    ],
)
@pytest.mark.parametrize("pre_rotated", (True, False))
def test_chunked_gqa_gpu(tmp_path, sm90_device, mode, group, warps, block, prefetch, slice_n, split_kv, pre_rotated):
    import torch

    device = sm90_device
    symbol = "flagmega_main_rope_kv_cache_gqa_decode"
    source = _chunked_gqa_source(mode, group, pre_rotated, warps=warps, block=block,
                                 prefetch=prefetch, slice_n=slice_n, split_kv=split_kv, advance=split_kv > 1)
    kernel = _load_pdl_source(tmp_path, source, symbol)
    rng = torch.Generator(device=device).manual_seed(12)

    def rand(*shape):
        return torch.randn(shape, dtype=torch.bfloat16, device=device, generator=rng) * 0.25

    query, key, value = rand(32, 64), rand(8, 64), rand(8, 64)
    history = rand(2, 2, 256, 8, 64)
    cache = history.clone()
    angle = torch.linspace(-2, 2, 32, device=device).repeat(2)
    cos, sin = angle.cos(), angle.sin()
    seq_lens = torch.zeros(1, dtype=torch.int32, device=device)
    block_table = torch.tensor([1, 0], dtype=torch.int32, device=device)
    slot_mapping = torch.zeros(1, dtype=torch.int64, device=device)
    query_start_loc = torch.zeros(2, dtype=torch.int32, device=device)
    output = torch.empty_like(query)

    def rotate(x):
        lo, hi = x.float().chunk(2, dim=-1)
        return (x.float() * cos + torch.cat((-hi, lo), dim=-1) * sin).bfloat16()

    q, k = (query, key) if pre_rotated else (rotate(query), rotate(key))
    split_args = ()
    if split_kv > 1:
        partials = torch.full((32, split_kv, 68), float("nan"), device=device)
        split_arrival = torch.zeros(32, dtype=torch.int32, device=device)
        arrival = torch.zeros_like(seq_lens)
        split_args = (partials, split_arrival, arrival)

    def launch(result):
        return kernel[(32 // group * split_kv,)](
            query, key, value, cache, seq_lens, block_table, cos, sin, slot_mapping,
            query_start_loc, result, *split_args, num_warps=warps, launch_pdl=True,
        )

    def expected_at(pos, prior_cache):
        tokens = torch.arange(pos, device=device)
        prior = prior_cache[1 - tokens // 256, :, tokens % 256]
        keys = torch.cat((prior[:, 0], k[None])).repeat_interleave(4, dim=1).float()
        values = torch.cat((prior[:, 1], value[None])).repeat_interleave(4, dim=1).float()
        scores = torch.einsum("hd,thd->ht", q.float(), keys) * 0.125
        return torch.einsum("ht,thd->hd", scores.softmax(-1), values)

    positions = _SLICED_POSITIONS if mode in ("quad_2d_1d_tail", "tri_2d_1d_tail") else (0, 1, 31, 32, 159, 255, 256, 271)
    for pos in positions:
        cache.copy_(history)
        seq_lens.fill_(pos)
        page, offset = 1 - pos // 256, pos % 256
        if pre_rotated:
            cache[page, 0, offset] = k
            cache[page, 1, offset] = value
        compiled = launch(output)
        torch.testing.assert_close(output.float(), expected_at(pos, history), atol=0.001, rtol=0.008)
        torch.testing.assert_close(cache[page, 0, offset], k, atol=0.002, rtol=0.008)
        torch.testing.assert_close(cache[page, 1, offset], value, atol=0, rtol=0)
        if pos == 0:
            assert output.equal(value.repeat_interleave(4, dim=0))
        if split_kv > 1:
            assert int(seq_lens.item()) == pos + 1
            assert not split_arrival.any() and not arrival.any()
    _assert_clean_kernel(compiled)

    if split_kv > 1:
        start = 254
        expected_cache = history.clone()
        references = []
        for pos in range(start, start + 4):
            references.append(expected_at(pos, expected_cache))
            expected_cache[1 - pos // 256, 0, pos % 256] = k
            expected_cache[1 - pos // 256, 1, pos % 256] = value
        cache.copy_(expected_cache if pre_rotated else history)
        seq_lens.fill_(start)
        outputs = [torch.empty_like(query) for _ in references]
        lengths = [torch.empty_like(seq_lens) for _ in references]
        slots = [torch.empty_like(slot_mapping) for _ in references]
        counters = [(torch.empty_like(split_arrival), torch.empty_like(arrival)) for _ in references]
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for result, length, slot, (split_count, head_count) in zip(outputs, lengths, slots, counters, strict=True):
                launch(result)
                length.copy_(seq_lens)
                slot.copy_(slot_mapping)
                split_count.copy_(split_arrival)
                head_count.copy_(arrival)
        for _ in range(2):
            seq_lens.fill_(start)
            graph.replay()
            for i, (result, expected) in enumerate(zip(outputs, references, strict=True)):
                torch.testing.assert_close(result.float(), expected, atol=0.001, rtol=0.008)
                assert int(lengths[i].item()) == start + i + 1
                assert int(slots[i].item()) == start + i
                assert not counters[i][0].any() and not counters[i][1].any()


def _tile8_qkv_source(*, block=256, prefetch=4, load_policy="no_alloc_ef_256b", **parameters):
    pointers = {key: key for key in ("hidden", "norm_weight", "q_weight", "k_weight", "v_weight",
                                     "q", "cache", "seq_lens", "block_table", "cosine", "sine",
                                     "sum_sq_input", "norm_shards_active")}
    signature = ", ".join(pointers)
    return _render_pdl_family(
        "rms_qkv_proj", 4, **pointers, symbol="flagmega_main_rms_qkv_proj", signature=signature,
        fused_rope_kv=True, width=2048, n_q=2048, n_k=512, n_total=3072, head_dim=64,
        rotary_dim=64, block_size=256, num_layers=1, layer_id=0, epsilon=1e-5, round_before_scale=True,
        parameters=dict(tile_n=8, block_k=block, prefetch_k=prefetch, load_policy=load_policy, **parameters),
    )


def test_tile8_qkv_pipelines_tail_and_consumes_norm_shards():
    before, after = _tile8_qkv_source().split("griddepcontrol.wait;")
    assert "BlockEncoding([1, 8], [1, 32], [4, 1], [1, 0])" in before
    assert "tl.load(sum_sq_input + shard, eviction_policy=\"evict_last\")" in after
    assert "tle.gpu.set_layout(tl.arange(0, 32), shard_layout)" in after
    assert "tl.load(norm_weight +" not in before
    assert "tle.gpu.set_layout(tl.arange(0, NORM_BLOCK_K), norm_layout)" not in before
    assert "tle.gpu.set_layout(tl.arange(0, NORM_BLOCK_K), norm_layout)" in after
    assert after.index("y1 = tl.sum(acc1, 1)") < after.index("out_row =")
    assert after.index("following = ") < after.index("acc0 = tl.fma(x[None, :], current[0]")
    for table in ("cosine", "sine"):
        assert f"tl.load({table} +" not in before and f"tl.load({table} +" in after


def test_persistent_paired_qkv_publishes_the_prefetched_tile():
    source = _tile8_qkv_source(ctas_per_sm=3)
    assert "cur_tile = tile" in source
    assert "cur_tile = next_tile" in source
    assert source.count("out_row = cur_tile * TILE_N") == 2


@pytest.mark.gpu
@pytest.mark.parametrize("norm_shards_active", (False, True))
def test_tile8_qkv_gpu(tmp_path, sm90_device, norm_shards_active):
    import torch

    device = sm90_device
    symbol = "flagmega_main_rms_qkv_proj"
    kernel = _load_pdl_source(tmp_path, _tile8_qkv_source(), symbol)
    rng = torch.Generator(device=device).manual_seed(43)

    def rand(*shape):
        return torch.randn(shape, dtype=torch.bfloat16, device=device, generator=rng)

    hidden, weight = rand(2048), rand(2048)
    weights = [rand(n, 2048) / 64 for n in (2048, 512, 512)]
    shard_sum = hidden.float().view(32, 64).square().sum(1)
    if norm_shards_active:
        shard_sum *= 1.5  # Distinguish the provided sum from an in-kernel fallback.
    else:
        shard_sum.fill_(float("nan"))
    seq_lens = torch.tensor([257], dtype=torch.int32, device=device)
    block_table = torch.tensor([1, 0], dtype=torch.int32, device=device)
    theta = torch.linspace(-1, 1, 32, device=device).repeat(2)
    cosine, sine = theta.cos(), theta.sin()
    q = torch.empty((32, 64), dtype=torch.bfloat16, device=device)
    cache = torch.zeros((2, 2, 256, 8, 64), dtype=torch.bfloat16, device=device)
    compiled = kernel[(384,)](
        hidden, weight, *weights, q, cache, seq_lens, block_table, cosine, sine, shard_sum,
        norm_shards_active, num_warps=4, launch_pdl=True,
    )
    denom = shard_sum.mean() / 64 if norm_shards_active else hidden.float().square().mean()
    norm = (hidden.float() * (denom + 1e-5).rsqrt()).bfloat16() * weight
    for index, (matrix, actual) in enumerate(zip(weights, (q, cache[0, 0, 1], cache[0, 1, 1]), strict=True)):
        projected = (matrix.float() @ norm.float()).bfloat16().view(-1, 64).float()
        if index < 2:
            lo, hi = projected.chunk(2, dim=-1)
            projected = projected * cosine + torch.cat((-hi, lo), dim=-1) * sine
        torch.testing.assert_close(actual.float(), projected, atol=0.012, rtol=0.008)
    _assert_clean_kernel(compiled)
    ptx = compiled.asm["ptx"]
    before_dot, vector_load, dot_and_store = ptx.partition("ld.shared.v4.b32")
    assert "bar.sync" in before_dot and vector_load and "bar.sync" not in dot_and_store


@pytest.mark.parametrize("launch_pdl", (False, True))
def test_program_0_embedding_store_policy(launch_pdl):
    from flagmega.codegen.triton.templates import TritonTemplateRegistry

    call = dict(family="embedding", variant="decode", symbol="flagmega_main_program_0",
                signature="indices, weight, result", rows=1, row_active=True, indices="indices",
                indices_offset=0, vocab_size=1024, local_capacity=32, tile=32, active=32,
                weight_encoding=None, weight_scalar_dtype="tl.bfloat16", weight="weight",
                weight_offset="token_id * 32 + local_offsets", padding_idx=-1, fusion_post_lines=(),
                result="result", result_offset="local_offsets", writer_active=True)
    source = TritonTemplateRegistry().render(
        "kernels/embedding/embedding/_function.py.jinja",
        dict(render_calls=[call], launch_pdl=launch_pdl, mesh_size=1, mesh_hierarchy=(), distributed_entry=False),
    )
    assert ('eviction_policy="evict_last"' in source.partition("tl.store(")[2]) == launch_pdl

    decorator = "@triton.jit" if launch_pdl else "@triton.jit(noinline=True)"
    assert source.partition("def flagmega_main_program_0")[0].strip() == decorator


@pytest.mark.parametrize("sm_count", (37, 78))
def test_rope_gqa_candidate_preserves_target_sm_count(sm_count):
    from flagmega.codegen.triton.renderers.attention.platforms.nvidia.sm90.pdl_frontend import RopeKvCacheGqaDecodeCandidateProvider

    module, _ = _frontend()
    module = form_sm90_pdl_frontend(module)
    target = NvidiaSm90Target()
    target = target.with_topology(replace(target.machine.topology, sm_count=sm_count))
    context = TritonCandidateContext(module, target, {}, {}, {}, frozenset(), False,
                                     target.triton_implementation_model)
    candidate, = RopeKvCacheGqaDecodeCandidateProvider().propose(module.node_map["result.gqa"], context).candidates
    assert candidate.parameters["sm_count"] == sm_count
    # The small cache in this fixture still uses its supported unsliced path.
    assert candidate.parameters["small_cache_fallback"] is True


def test_small_cache_fallback_preserves_unsliced_attention(monkeypatch):
    rendered = _render_gqa_call(monkeypatch, dict(
        block_n=32, prefetch_n=256, num_warps=4, softmax_mode="quad_2d_1d_tail", split_kv=2,
        fuse_output_projection=True, small_cache_fallback=True,
    ))
    assert rendered["softmax_mode"] == "1d"
    assert rendered["split_kv"] == 1
    assert rendered["fuse_output_projection"] is False


@pytest.mark.parametrize("fuse,has_output", ((True, True), (True, False), (False, True)))
def test_pdl_attention_fused_oproj_workspaces(fuse, has_output):
    module, _ = _frontend()
    module = form_sm90_pdl_frontend(module)
    target = NvidiaSm90Target().for_profile(ModuleProfile.from_module(module))
    node = module.node_map["result.gqa"]
    if has_output:
        module = SimpleNamespace(nodes=(*module.nodes, SimpleNamespace(op="nn.matmul_residual")))
    candidate = ir.Candidate("test.attention", {
        "family": "rope_kv_cache_gqa_decode", "variant": "sm90_pdl", "fuse_output_projection": fuse,
    })
    selected, = target.tir_selection_policy.workspace_annotator(
        node, (candidate,), module, mesh_hierarchy=(1, 1))
    _, *workspaces = selected.parameters["workspaces"]
    expected = [
        dict(name=name, type=ir.tensor_type("int64", (size,)), memory_space="workspace",
             alignment=128, lifetime="persistent_zeroed")
        for name, size in (("pdl_layer_epoch", 1), ("gqa_oproj_ready", 4))
    ]
    assert workspaces == (expected if fuse and has_output else [])


@pytest.mark.parametrize("launch_pdl", (False, True))
def test_program_0_rotary_embedding_inline_and_store_policy(launch_pdl):
    from flagmega.codegen.triton.templates import TritonTemplateRegistry

    call = dict(family="rotary_embedding", variant="decode", symbol="rotary", signature="position, table, cos, sin",
                sequence_lengths="position", local_capacity=32, tile=32, active=True,
                dimension_coordinate="rotary_offsets", cache_table="table",
                cache_offsets=("rotary_offsets", "32 + rotary_offsets"), cosine="cos", sine="sin",
                cosine_offset="rotary_offsets", sine_offset="rotary_offsets",
                cosine_writer_active=True, sine_writer_active=True, bounded_accurate=False)
    source = TritonTemplateRegistry().render(
        "kernels/attention/rotary_embedding/_function.py.jinja",
        dict(render_calls=[call], launch_pdl=launch_pdl, mesh_size=1, mesh_hierarchy=(), distributed_entry=False),
    )
    assert source.partition("def rotary")[0].strip() == (
        "@triton.jit" if launch_pdl else "@triton.jit(noinline=True)")
    assert source.count('eviction_policy="evict_last"') == (2 if launch_pdl else 0)


@pytest.mark.parametrize("warps, sm_count, grid", (
    (4, 132, 288), (4, 40, 160), (4, 16, 32),
    (8, 132, 160), (8, 40, 80), (8, 16, 32),
))
def test_fused_oproj_topology(warps, sm_count, grid):
    from flagmega.codegen.triton.programs.structured_programs import _StructuredPrograms

    def program(symbol, call, *args):
        names = ["workspace", *args]
        return dict(symbol=symbol, owning_function="layer", num_warps=warps,
                    signature_arguments=names, typed_signature_arguments=names, scalar_arguments=[],
                    render_calls=[dict(call, call=symbol, arguments=names)],
                    entry_events=[dict(arguments=", ".join(names))])

    qkv = program("qkv", dict(family="rms_qkv_proj", fused_rope_kv=True, parameters={"sm_count": sm_count}))
    attn = program("gqa", dict(family="rope_kv_cache_gqa_decode", native_phase="rope_kv_cache_gqa_decode",
                              result="workspace + 16", fuse_output_projection=True, pre_rotated=True,
                              pdl_layer_epoch="workspace + 8", gqa_oproj_ready="workspace + 12",
                              num_q_heads=32, q_heads_per_cta=1, head_dim=64, softmax_mode="quad_2d_1d_tail",
                              oproj_handoff_chunks=4, oproj_cache_mode=None))
    output = program("out", dict(family="sm90_pdl_gemv", variant="matmul_residual", x="workspace + 16",
                                 collaborative=False, persistent=False, work_queue=False, tile_n=8,
                                 k=2048, n=2048, block_k=512, cache_mode="evict_first"), "weight")

    def launch(symbol, ctas, *bindings):
        return dict(entry_symbol=symbol, launch_pdl=True, grid=[ctas, 1, 1], call_path=["layer"],
                    calls=[symbol], argument_bindings=["workspace_base", *bindings], dynamic_argument_indices=[])

    def buffer(formal, actual):
        return dict(formal=formal, buffers=[dict(actual=actual, abi={"physical_buffer": "attention-storage"})])

    builder = _StructuredPrograms.__new__(_StructuredPrograms)
    builder.bindings = {"layer": {"call_abi": {"kernel_calls": [
        dict(call="gqa", outputs=[buffer("result_0", "attention")]),
        dict(call="out", inputs=[buffer("value", "attention_reshape")]),
    ]}}}
    builder.programs = [qkv, attn, output]
    builder.launches = [launch("qkv", 768), launch("gqa", 32), launch("out", 256, "weight_base")]
    builder.fuse_sm90_pdl_attn_output()

    assert builder.launches[1]["grid"] == [grid, 1, 1]
    if grid > 32:
        assert [p["symbol"] for p in builder.programs] == ["qkv", "gqa"]
        assert builder.launches[1]["calls"] == ["gqa", "out"]
        assert builder.launches[1]["num_warps"] == warps
        assert builder.launches[1]["maxnreg"] == attn["maxnreg"] == 128
        call = attn["render_calls"][0]
        assert call["oproj_tile_n"] == 2 * warps
        assert call["oproj_ctas"] == grid - 32
        assert call["oproj_persistent"] is (call["oproj_ctas"] < call["oproj_tiles"])
    else:
        assert [p["symbol"] for p in builder.programs] == ["qkv", "gqa", "out"]
        assert "pdl_layer_epoch" not in qkv["render_calls"][0]


@pytest.mark.gpu
@pytest.mark.parametrize(("warps", "split_kv", "heads_per_cta"), ((4, 1, 1), (4, 1, 2), (4, 2, 1), (8, 1, 1)))
@pytest.mark.parametrize("release", ("early", "mid_handoff", "after_gqa"))
@pytest.mark.parametrize(("persistent", "chunks", "compile_options"), (
    (False, 1, {}), (False, 4, {}), (True, 1, {}), (True, 4, {}),
    pytest.param(True, 1, {"enable_fp_fusion": False}, id="persistent-without-fp-fusion"),
))
def test_fused_gqa_oproj_gpu(tmp_path, sm90_device, warps, split_kv, heads_per_cta, chunks, release, persistent,
                             compile_options):
    import torch

    device = sm90_device
    symbol = "flagmega_main_rope_kv_cache_gqa_decode"
    gqa_ctas = 32 * split_kv // heads_per_cta
    tile_n = 2 * warps
    tiles = 2048 // tile_n
    oproj_ctas = tiles // 2 if persistent else tiles
    pointers = {name: name + "_ptr" for name in (
        "query", "cache", "seq_lens", "block_table", "slot_mapping", "query_start_loc", "result",
        "gqa_arrival_counter", "pdl_layer_epoch", "gqa_oproj_ready", "oproj_weight", "oproj_residual",
        "oproj_out", "oproj_sum_sq_input", "oproj_sum_sq_output")}
    if split_kv > 1:
        pointers.update(gqa_split_partials="partials", gqa_split_arrival="split_arrival")
    source = _render_pdl_family(
        "rope_kv_cache_gqa_decode", warps, **pointers, oproj_x=pointers["result"], symbol=symbol,
        signature=", ".join(pointers.values()), head_dim=64, rotary_dim=0, num_q_heads=32, num_kv_heads=8,
        q_heads_per_cta=heads_per_cta, block_size=256, num_layers=1, layer_id=0, block_n=32,
        prefetch_n=256 if warps == 8 else 128, slice_n=128 if warps == 8 else 32,
        split_kv=split_kv, scale=0.125, softmax_mode="quad_2d_1d_tail",
        advance=True, inline_advance_seq=True, pre_rotated=True, parameters={}, fused_oproj=True,
        gqa_ctas=gqa_ctas, oproj_ctas=oproj_ctas, oproj_tiles=tiles, oproj_persistent=persistent,
        oproj_n=2048, oproj_k=2048, oproj_tile_n=tile_n, oproj_block_k=512,
        oproj_cache_mode="no_alloc_ef_256b" if warps == 8 else "evict_first",
        oproj_handoff_chunks=chunks, oproj_release_mode=release, oproj_prefetch_residual=True,
        oproj_sharded_sum_input=True, oproj_clear_shards=None, oproj_sharded_sum_output=True,
    )
    gqa_body, _, oproj_body = source.rpartition("    else:\n        OPROJ_N:")
    assert gqa_body.count("griddepcontrol.launch_dependents;") == 1
    before_release, _, _ = oproj_body.partition("griddepcontrol.launch_dependents;")
    expected_waits = {"early": 0, "mid_handoff": max(1, chunks // 2), "after_gqa": chunks}
    assert before_release.count("ld.global.acquire.gpu.u64") == expected_waits[release]
    kernel = _load_pdl_source(tmp_path, source, symbol)

    def zeros(*shape, dtype=torch.bfloat16):
        return torch.zeros(shape, dtype=dtype, device=device)

    query, cache = zeros(32, 64), zeros(2, 2, 256, 8, 64)
    value = ((torch.arange(512, device=device).reshape(8, 64) % 7 - 3) / 8).bfloat16()
    cache[:, 1] = value
    seq = zeros(1, dtype=torch.int32)
    table = torch.tensor([1, 0], device=device, dtype=torch.int32)
    slot, start = zeros(1, dtype=torch.int64), zeros(2, dtype=torch.int32)
    attention, arrival = zeros(32, 64), zeros(1, dtype=torch.int32)
    epoch, ready = zeros(1, dtype=torch.int64), zeros(4, dtype=torch.int64)
    weight = zeros(2048, 2048)
    rows = torch.arange(2048, device=device)
    for chunk in range(4):
        weight[rows, (rows + chunk * 17) % 512 + chunk * 512] = 0.25
    residual = ((rows % 5 - 2) / 8).bfloat16()
    result, clear, shards = zeros(2048), zeros(32, dtype=torch.float32), zeros(32, dtype=torch.float32)
    partials = (zeros(32, split_kv, 68, dtype=torch.float32), zeros(32, dtype=torch.int32)) if split_kv > 1 else ()

    def launch():
        epoch.add_(1)
        clear.fill_(3)
        shards.zero_()
        return kernel[(gqa_ctas + oproj_ctas,)](
            query, cache, seq, table, slot, start, attention, arrival, epoch, ready, weight,
            residual, result, clear, shards, *partials, num_warps=warps, maxnreg=128, launch_pdl=True,
            **compile_options)

    def reference(sign):
        x = (value * sign).repeat_interleave(4, dim=0).float().flatten()
        projected = (weight.float() @ x + residual.float()).bfloat16()
        tile_sums = projected.float().square().view(tiles, tile_n).sum(dim=1)
        return projected, tile_sums.view(-1, 32).sum(dim=0)

    expected = {sign: reference(sign) for sign in (-1, 1)}
    for pos in (0, 1, 32, 64, 128, 159, 160, 192, 255, 256, 271):
        seq.fill_(pos)
        compiled = launch()
        assert result.equal(expected[1][0]) and shards.equal(expected[1][1])
        assert not clear.any() and seq.item() == pos + 1 and slot.item() == pos
    _assert_clean_kernel(compiled)
    ptx = compiled.asm["ptx"]
    assert "ld.global.cg.b64" in ptx and "ld.global.cg.v4.b32" in ptx
    assert ptx.count("griddepcontrol.wait;") == 2
    assert ".nc" not in ptx

    snapshots = [(torch.empty_like(result), torch.empty_like(shards), torch.empty_like(clear),
                  torch.empty_like(seq), torch.empty_like(epoch), torch.empty_like(ready)) for _ in range(4)]
    seq.fill_(254)
    initial_epoch = int(epoch.item())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for snapshot in snapshots:
            cache[:, 1].neg_()
            launch()
            for dst, src in zip(snapshot, (result, shards, clear, seq, epoch, ready), strict=True):
                dst.copy_(src)
    signals = (32 // heads_per_cta) // chunks
    for replay in range(3):
        graph.replay()
        for step, (out, norm, cleared, length, generation, handoff) in enumerate(snapshots):
            ref, norm_ref = expected[-1 if step % 2 == 0 else 1]
            expected_epoch = initial_epoch + 4 * replay + step + 1
            assert out.equal(ref) and norm.equal(norm_ref)
            assert not cleared.any()
            assert length.item() == 255 + 4 * replay + step
            assert generation.item() == expected_epoch
            assert (handoff[:chunks] == expected_epoch * signals).all() and not handoff[chunks:].any()


@pytest.mark.parametrize("inline_merge", (False, True))
@pytest.mark.parametrize("failure", (None, "toggle", "legacy", "residual", "rotary", "shape", "grid"))
def test_startup_fusion_legality(inline_merge, failure):
    from copy import deepcopy

    from flagmega.codegen.triton.programs.structured_programs import _StructuredPrograms

    builder = _StructuredPrograms.__new__(_StructuredPrograms)

    def program(symbol, *calls, args=()):
        return dict(
            symbol=f"flagmega_main_{symbol}", render_calls=list(calls), device_functions=[],
            signature_arguments=list(args), typed_signature_arguments=list(args),
            entry_events=[dict(arguments=", ".join(args)) for _ in calls],
        )

    embed = dict(family="embedding", local_capacity=2048, weight_hidden=2048, rows=1, call="embed",
                 weight_encoding=None, weight_scalar_dtype="tl.bfloat16", indices="input_ids",
                 weight="rdata.to(tl.pointer_type(tl.bfloat16))", padding_idx=-1)
    rotary = dict(family="rotary_embedding", cache_table=False, inverse_frequencies=(1.0,) * 32, call="rope")
    prologue = program("program_0", embed, rotary, args=("input_ids", "rdata"))
    qkv = dict(family="rms_qkv_proj", call="qkv", fused_rope_kv=True, head_dim=64, rotary_dim=64,
               width=2048, n_q=2048, arguments=[], signature="hidden",
               sum_sq_input="norm_shards", norm_shards_active="active",
               parameters=dict(fuse_startup=failure != "toggle", norm_in_registers=True, ctas_per_sm=None,
                               fold_norm_shards=True, block_k=512, startup_block_k=256))
    projection = program("rms_qkv_proj", qkv, args=("active",))
    gqa = program("rope_kv_cache_gqa_decode", dict(family="rope_kv_cache_gqa_decode", pre_rotated=True, call="gqa"))
    output = program("program_3_sm90_pdl_gemv_0", dict(family="sm90_pdl_gemv", variant="matmul_residual",
                                                     prefetch_residual=True, call="out"))
    glu = program("glu", dict(call="glu"))
    down = program("down", dict(call="down"))
    body = program("head", dict(call="head", inline_merge=inline_merge))
    merge = program("head_merge", dict(call="merge"))
    if failure == "legacy":
        qkv["parameters"].pop("fuse_startup")
    if failure == "rotary":
        rotary["cache_table"] = "table"
    if failure == "shape":
        embed["weight_hidden"] = 1024
    entries = [prologue, *([projection, gqa, output, glu, down] * 16), body]
    if not inline_merge:
        entries.append(merge)
    builder.programs = list({p["symbol"]: p for p in entries}.values())
    builder.symbols = {p["symbol"] for p in builder.programs}
    builder.launches = [
        dict(entry_symbol=p["symbol"], launch_pdl=True, grid=[1, 1, 1],
             calls=[c["call"] for c in p["render_calls"]],
             argument_bindings=([dict(kind="immediate", dtype="bool", value=i != 1)] if p is projection
                                else [dict(kind="argument", source=j) for j in range(len(p["signature_arguments"]))]),
             dynamic_argument_indices=[0] if i == 0 else [])
        for i, p in enumerate(entries)
    ]
    if failure == "grid":
        builder.launches[0]["grid"] = [2, 1, 1]
    before = deepcopy((builder.programs, builder.launches, builder.symbols))

    def feeds(producer, consumer, formal):
        return (producer, consumer, formal) == (0, 1, "hidden") or (
            failure != "residual" and (producer, consumer, formal) == (0, 3, "residual")
        )

    builder.fuse_sm90_pdl_start(entries, feeds)
    if failure:
        assert (builder.programs, builder.launches, builder.symbols) == before
        assert len(builder.launches) == 83 - inline_merge
        return
    assert len(builder.launches) == 82 - inline_merge
    assert builder.launches[0]["dynamic_argument_indices"] == [1]
    symbols = [launch["entry_symbol"] for launch in builder.launches]
    assert symbols[0] == "flagmega_main_rms_qkv_proj_startup"
    assert symbols[2] == "flagmega_main_program_3_sm90_pdl_gemv_0_startup"
    assert symbols.count(projection["symbol"]) == symbols.count(output["symbol"]) == 15
    assert symbols[-1] == (body if inline_merge else merge)["symbol"]
    calls = {p["symbol"]: p["render_calls"][0] for p in builder.programs}
    assert calls[symbols[2]]["prefetch_residual"] is False
    assert calls[output["symbol"]]["prefetch_residual"] is True
    assert calls[projection["symbol"]]["norm_shards_active"] is True
    assert "sum_sq_input" not in calls[symbols[0]]
    assert calls[symbols[0]]["parameters"]["block_k"] == 256
    assert calls[projection["symbol"]]["parameters"]["block_k"] == 512


@pytest.mark.gpu
@pytest.mark.parametrize("policy,block_k,prefetch_k,rotary_dim,shared_norm,single_round", (
    *((policy, block_k, prefetch_k, rotary_dim, shared_norm, False)
      for policy in ("no_alloc_l2_128b", "no_alloc_ef_128b")
      for block_k, prefetch_k, rotary_dim, shared_norm in (
          (256, 2, 64, True), (512, 2, 64, True), (256, 4, 32, False), (512, 2, 64, False),
      )),
    pytest.param("no_alloc_ef_128b", 512, 2, 64, False, True, id="single-round"),
))
def test_qkv_startup_and_128b_gpu(
    tmp_path, sm90_device, policy, block_k, prefetch_k, rotary_dim, shared_norm, single_round,
):
    import torch

    device = sm90_device
    rng = torch.Generator(device=device).manual_seed(18)

    def rand(*shape):
        return torch.randn(shape, device=device, dtype=torch.bfloat16, generator=rng)

    pointers = ("hidden", "norm_weight", "q_weight", "k_weight", "v_weight", "q", "cache", "seq_lens",
                "block_table", "cosine", "sine")
    call = dict(
        **{name: name for name in pointers}, fused_rope_kv=True, width=2048, n_q=2048, n_k=512,
        head_dim=64, rotary_dim=rotary_dim, block_size=256, num_layers=1, layer_id=0, epsilon=1e-5,
        round_before_scale=True, single_round_qkv=single_round,
        parameters=dict(tile_n=4, block_k=block_k, prefetch_k=prefetch_k, load_policy=policy, qkv_release_mode="mid_k",
                        norm_in_registers=True, startup_shared_norm=shared_norm),
    )
    half = rotary_dim // 2
    frequencies = tuple(500000 ** (-i / half) for i in range(half))
    rotary = dict(inverse_frequencies=frequencies, bounded_accurate=True, attention_scaling=1.0)
    names = ("flagmega_main_rms_qkv_proj", "flagmega_main_rms_qkv_proj_startup")
    if rotary_dim != 64:
        names = names[:1]
    embedding = rand(3, 2048)
    ids = torch.tensor([1], device=device, dtype=torch.int32)
    weights = (rand(2048), *(rand(n, 2048) / 64 for n in (2048, 512, 512)))
    pos = torch.tensor([272], device=device, dtype=torch.int32)
    table = torch.tensor([1, 0], device=device, dtype=torch.int32)
    angle = torch.tensor(frequencies, device=device).repeat(2) * 272
    norm_weight, *projections = weights
    hidden_fp32 = embedding[1].float()
    normalized = hidden_fp32 * (hidden_fp32.square().mean() + 1e-5).rsqrt()
    if single_round:
        normalized = normalized * norm_weight.float()
    else:
        normalized = normalized.bfloat16() * norm_weight
    norm_shards = hidden_fp32.reshape(32, 64).square().sum(dim=-1)
    results = []
    for startup, symbol in enumerate(names):
        extra = ("_startup_ids", "_startup_rdata") if startup else ()
        attrs = dict(startup_embedding=dict(vocab_size=3), startup_rotary=rotary) if startup else {}
        extra_args = (ids, embedding) if startup else ()
        if not startup and not shared_norm:
            extra = ("sum_sq_input",)
            extra_args = (norm_shards,)
            attrs.update(sum_sq_input="sum_sq_input", norm_shards_active=True)
        source = _render_pdl_family("rms_qkv_proj", 2, symbol=symbol,
                                    signature=", ".join((*pointers, *extra)), **call, **attrs)
        kernel = _load_pdl_source(tmp_path, source, symbol)
        hidden = torch.empty_like(embedding[1]) if startup else embedding[1].clone()
        cosine, sine = (torch.empty_like(angle), torch.empty_like(angle)) if startup else (angle.cos(), angle.sin())
        q = torch.empty((32, 64), device=device, dtype=torch.bfloat16)
        cache = torch.zeros((2, 2, 256, 8, 64), device=device, dtype=torch.bfloat16)
        compiled = kernel[(768,)](hidden, *weights, q, cache, pos, table, cosine, sine,
                                  *extra_args, num_warps=2, launch_pdl=True)
        _assert_clean_kernel(compiled)
        if block_k == 256 and shared_norm:
            assert compiled.n_regs <= 128
        if not startup and not shared_norm:
            assert compiled.metadata.shared == 0
            assert "bar.sync" not in compiled.asm["ptx"]
        before_wait, _, after_wait = compiled.asm["ptx"].partition("griddepcontrol.wait;")
        hint = ".L2::cache_hint" if policy == "no_alloc_ef_128b" else ""
        load = f"ld.global.L1::no_allocate.L2::128B{hint}.v4.b32"
        assert load in before_wait
        if block_k == 512 and not shared_norm and policy == "no_alloc_ef_128b":
            assert before_wait.count(load) == 4 * prefetch_k
            assert after_wait.count(load) == 4 * (4 - prefetch_k)
        torch.testing.assert_close(hidden, embedding[1], atol=0, rtol=0)
        torch.testing.assert_close(cosine, angle.cos(), atol=1e-7, rtol=1e-6)
        torch.testing.assert_close(sine, angle.sin(), atol=1e-7, rtol=1e-6)
        cache_k, cache_v = cache[0, :, 16]
        for index, (actual, weight) in enumerate(zip((q, cache_k, cache_v), projections, strict=True)):
            expected = (weight.float() @ normalized.float()).view(-1, 64)
            if not single_round:
                expected = expected.bfloat16().float()
            if index < 2:
                front = expected[:, :rotary_dim]
                lo, hi = front.chunk(2, dim=-1)
                expected = torch.cat((front * angle.cos() + torch.cat((-hi, lo), dim=-1) * angle.sin(),
                                      expected[:, rotary_dim:]), dim=-1)
            torch.testing.assert_close(actual.float(), expected, atol=0.012, rtol=0.008)
        results.append((q, cache[0, :, 16]))
    if len(results) == 2:
        for actual, expected in zip(results[1], results[0], strict=True):
            torch.testing.assert_close(actual, expected, atol=0.008, rtol=0.008)


@pytest.mark.gpu
@pytest.mark.parametrize(("adaptive", "warps", "sequential", "defer"), (
    ("two_tiles", 8, True, False),
    ("three_tiles", 8, True, False),
    ("four_tiles", 8, True, False),
))
def test_adaptive_gqa_gpu_graph(tmp_path, sm90_device, adaptive, warps, sequential, defer):
    import torch

    device = sm90_device
    symbol = "flagmega_main_rope_kv_cache_gqa_decode"
    rng = torch.Generator(device=device).manual_seed(44)
    query = torch.randn((32, 64), device=device, dtype=torch.bfloat16, generator=rng) * 0.25
    cache = torch.randn((2, 2, 256, 8, 64), device=device, dtype=torch.bfloat16, generator=rng) * 0.25
    seq = torch.zeros(1, device=device, dtype=torch.int32)
    table = torch.tensor([1, 0], device=device, dtype=torch.int32)
    slot = torch.full_like(seq, -1, dtype=torch.int64)
    start = torch.zeros(2, device=device, dtype=torch.int32)
    arrival = torch.zeros_like(seq)
    results = [torch.empty_like(query) for _ in range(4)]

    def expected(pos):
        tokens = torch.arange(pos + 1, device=device)
        history = cache[1 - tokens // 256, :, tokens % 256].repeat_interleave(4, dim=2).float()
        scores = torch.einsum("hd,thd->ht", query.float(), history[:, 0]) * 0.125
        return torch.einsum("ht,thd->hd", scores.softmax(-1), history[:, 1])

    kernels = {}
    for advance in (False, True):
        source = _chunked_gqa_source("2d_1d_tail", 1, True, warps=warps, block=32,
                                     adaptive_prefix=adaptive, release_before_wait=True,
                                     sequential_prefix=sequential, defer_prefix_values=defer,
                                     inline_advance=True, advance=str(advance))
        directory = tmp_path / str(advance)
        directory.mkdir()
        kernels[advance] = _load_pdl_source(directory, source, symbol)

    def launch(advance, out):
        return kernels[advance][(32,)](
            query, query, query, cache, seq, table, query, query, slot, start, out, arrival,
            num_warps=warps, launch_pdl=True)

    for advance in (False, True):
        for pos in (1, 32, 63, 64, 127, 128, 160, 191, 192, 255, 256, 272):
            seq.fill_(pos)
            compiled = launch(advance, results[0])
            torch.testing.assert_close(results[0].float(), expected(pos), atol=0.001, rtol=0.008)
            assert seq.item() == pos + advance and not arrival.item()
        _assert_clean_kernel(compiled)
        assert ("atom.global" in compiled.asm["ptx"]) is advance
        assert compiled.asm["ptx"].count("griddepcontrol.wait;") == {
            "two_tiles": 2, "three_tiles": 3, "four_tiles": 4,
        }[adaptive]
    graph = torch.cuda.CUDAGraph()
    lengths = [torch.empty_like(seq) for _ in results]
    seq.fill_(190)
    with torch.cuda.graph(graph):
        for out, length in zip(results, lengths, strict=True):
            launch(True, out)
            # This consumer waits for the completed state update, as the
            # intervening decode kernels do between attention launches.
            length.copy_(seq)
    for _ in range(2):
        seq.fill_(190)
        graph.replay()
        for pos, (out, length) in enumerate(zip(results, lengths, strict=True), 190):
            torch.testing.assert_close(out.float(), expected(pos), atol=0.001, rtol=0.008)
            assert length.item() == pos + 1
        assert seq.item() == 194 and slot.item() == 193 and not arrival.item()


def test_sm90_pdl_attention_decode_defaults():
    implementations = NvidiaSm90Target().triton_implementation_model
    qkv = implementations.implementation("tir.rms_qkv_proj.sm90_pdl").parameters
    gqa = implementations.implementation("tir.rope_kv_cache_gqa_decode.sm90_pdl").parameters
    assert (qkv["block_k"], qkv["prefetch_k"], qkv["load_policy"], qkv["qkv_release_mode"]) == (
        512, 2, "no_alloc_ef_128b", "mid_k",
    )
    assert (gqa["adaptive_prefix"], gqa["specialize_advance"], gqa["num_warps"]) == (
        "three_tiles", True, 8,
    )
    assert (gqa["sequential_prefix"], gqa["defer_prefix_values"]) == (True, False)


@pytest.mark.parametrize("strict", (False, True))
def test_single_round_qkv_respects_fp_contract(monkeypatch, strict):
    from flagmega.codegen.triton.renderers.attention.platforms.nvidia.sm90 import pdl_frontend as frontend

    module, _ = _frontend()
    module = form_sm90_pdl_frontend(module)
    if strict:
        module = replace(module, metadata={**module.metadata, "floating_point_contract": "strict"})
    target = NvidiaSm90Target()
    spec = frontend.SM90_PDL_RMS_QKV_IMPLEMENTATION
    spec = replace(spec, parameters={**spec.parameters, "single_round_qkv": True})
    implementation_model = SimpleNamespace(implementation=lambda implementation_id: spec)
    context = TritonCandidateContext(module, target, {}, {}, {}, frozenset(), False, implementation_model)
    candidate, = RmsQkvProjCandidateProvider().propose(module.node_map["projection"], context).candidates

    binding = {"abi": {"logical_shape": (1, 4)}}
    matrix = {"abi": {"logical_shape": (4, 4), "storage": "rdata", "pool_byte_offset": 0}}
    inputs = {"hidden": binding, **dict.fromkeys(("norm_weight", "q_weight", "k_weight", "v_weight"), matrix)}
    monkeypatch.setattr(frontend, "_buffer", lambda raw, group, name: inputs[name] if group == "inputs" else binding)
    monkeypatch.setattr(frontend, "_checked_native_views", lambda *args, **kwargs: {})
    raw = {"parameters": candidate.parameters, "inputs": [{"formal": name} for name in inputs],
           "semantic_attrs": {"epsilon": 1e-5, "round_before_scale": True}}
    assert frontend.rms_qkv_proj_call(raw)["single_round_qkv"] is (not strict)
