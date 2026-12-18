# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from tests.compiler_host import compiler_for_target

from dataclasses import replace

from flagmega import ir as fm
from flagmega.contracts.target import ModuleProfile
from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1 import warp_row as warp_row
from flagmega.compiler import Compiler
from flagmega.passes.distributed.cost.fusion_cost import candidate_fusions
from flagmega.passes.distributed.providers.matmul import PackedMatMulCandidateProvider
from flagmega.passes.core.pipeline import PipelinePass, PipelinePassRegistry
from flagmega.dialects.ftt.rules.decompose_paged_attention import decompose_paged_attention_rule
from flagmega.dialects.ftt.rules.fuse_gather_reduce_add_norm_apply import fuse_gather_reduce_add_norm_apply_rule
from flagmega.dialects.ftt.rules.fuse_gather_reduce_norm_apply import fuse_gather_reduce_norm_apply_rule
from flagmega.dialects.ftt.rules.promote_packing import FttPackingPolicy
from flagmega.dialects.ftt.rules.vectorize import VectorizeNormApply, VectorizeNormStats, VectorizeQKVRoPEWithCache, VectorizeRMSNorm
from flagmega.dialects.ftt.rules.vectorize.propagation.block_scaled_matmul import block_scaled_matmul_producer_rule
from flagmega.dialects.ftt.rules.vectorize.propagation.embedding import embedding_producer_rule
from flagmega.rules.neutral.helpers.utility import make_node
from flagmega.targets import FttTarget, NvidiaSm120Target, PyFttTarget
from tests.passes.auto_distributed.test_projection_epilogue_cost import projection_search
from tests.passes.tir.bufferize.test_program_lifetimes import repeated_private_frame_graph
from tests.rules.ftt.packing.test_pack_qkv_parallel_linear import QKVModule
from tests.rules.ftt.packing.test_pack_vectorized_matmul import _module as projection_module
from tests.rules.ftt.test_decompose_paged_attention import _Graph as PagedAttentionGraph
from tests.rules.ftt.vectorize.test_norm_apply_rule import _ApplyModule
from tests.rules.ftt.vectorize.test_norm_stats_rule import _StatsModule
from tests.rules.ftt.vectorize.test_qkv_rope_with_cache_rule import _FusedModule


def test_nvidia_sm120_target_inherits_pyftt_and_preserves_iq4_and_launch_geometry():
    assert issubclass(NvidiaSm120Target, PyFttTarget)
    assert NvidiaSm120Target.policy_version == "pyftt-nvidia-sm120/v1"

    module = _StatsModule().build()
    module = replace(module, metadata={
        **module.metadata, "scope": "text-decoder", "mode": "decode-1",
        "model_type": "qwen3_5", "hidden_size": 5120, "tokens_per_call": 1,
    })
    target = NvidiaSm120Target().with_placement(fm.Placement((1,), "x", "b")).for_profile(ModuleProfile.from_module(module))
    assert target.ordinary_decode
    assert target.enable_iq4_q8_preparation is True
    registry = PipelinePassRegistry()
    target.register_post_decompose_passes(registry)
    assert registry.passes == (PipelinePass("InsertIQ4Q8Preparation", "insert-iq4-q8-preparation"),)

    family = "q8_1_prepare"
    parameters = warp_row.parameters(family, {"logical_k": 5120, "group_count": 160})
    candidate = fm.Candidate(
        "tir.q8",
        {**parameters, "family": family, "variant": warp_row.VARIANT},
        {"launch_geometry": {"num_warps": (16,)}},
    )
    args = (module, module.node_map["stats"], (candidate,), candidate.id)
    inherited = FttTarget.launch_geometry_candidates(target, *args)
    warp_row_geometries = warp_row.launch_geometries(candidate)
    assert inherited and warp_row_geometries
    assert target.launch_geometry_candidates(*args) == (*inherited, *warp_row_geometries)


def test_ftt_rules_preserve_compute_profile_and_iq4_vector_packing_merges():
    paged = PagedAttentionGraph().build()
    attention = paged.node_map["attention"]
    decompose = decompose_paged_attention_rule(0, 8)
    assert decompose.apply(attention, paged).replacement.op == "ftt.paged_attention_combine"
    exact_attention = replace(attention, attrs={**attention.attrs, "compute_profile": "ggml_cpu_f16_1t_v1"})
    assert decompose.apply(exact_attention, paged) is exact_attention

    norm_apply = _ApplyModule().build()
    norm_stats = _StatsModule().build()
    exact_norm = replace(norm_apply.node_map["output"],
                         attrs={**norm_apply.node_map["output"].attrs, "compute_profile": "ggml_f32_v1"})
    norm_match = {"norm": exact_norm, "boxing": norm_apply.node_map["stats"], "partial": norm_apply.node_map["stats"]}
    assert fuse_gather_reduce_add_norm_apply_rule().apply_match(norm_match, norm_apply) is exact_norm
    assert fuse_gather_reduce_norm_apply_rule().apply_match(norm_match, norm_apply) is exact_norm

    builder = fm.IRBuilder(dialect="nn", stage="decomposed")
    value = builder.var("value", fm.tensor_type("bfloat16", (2, 16)), id="value")
    weight = builder.var("weight", fm.tensor_type("bfloat16", (16,)), id="weight")
    rms = make_node("nn.rms_norm", "rms", (value, weight), {"epsilon": 1e-6}, {})
    rms = builder.call(rms.op, rms.inputs, rms.type, id=rms.id, attrs=rms.attrs)
    builder.function("main", (value, weight), (rms,))
    rms_module = builder.build(entry="main")
    for rule, module, node_id in (
        (VectorizeRMSNorm(), rms_module, "rms"),
        (VectorizeNormApply(), norm_apply, "output"),
        (VectorizeNormStats(), norm_stats, "stats"),
    ):
        node = module.node_map[node_id]
        assert rule.candidates(node, module)
        assert rule.candidates(replace(node, attrs={**node.attrs, "compute_profile": "ggml_f32_v1"}), module) == ()

    qkv_rope = _FusedModule().build()
    fused = qkv_rope.node_map["fused"]
    vectorize_qkv = VectorizeQKVRoPEWithCache()
    assert vectorize_qkv.candidates(fused, qkv_rope)
    for attrs in ({"norm_compute_profile": "ggml_f32_v1"}, {"query_output_lanes": (8,)}):
        assert vectorize_qkv.candidates(replace(fused, attrs={**fused.attrs, **attrs}), qkv_rope) == ()

    propagate = block_scaled_matmul_producer_rule()
    for op in ("math.iq4_xs_q8_1_matmul", "nn.iq4_xs_q8_1_glu"):
        assert op in propagate.root_ops
        assert propagate.matches(replace(attention, op=op), paged)

    policy = FttPackingPolicy(vector_bytes=16, k_pack=2)
    module = projection_module()
    dense = module.node_map["output"]
    rhs = module.node_map["rhs"]
    transposed = replace(module, nodes=tuple(
        replace(rhs, type=fm.tensor_type("bfloat16", (128, 64))) if node.id == rhs.id else node
        for node in module.nodes
    ))
    dense = replace(dense, attrs={**dense.attrs, "transpose_b": True})
    assert policy._can_pack_dense_matmul(dense, transposed)
    assert not policy._can_pack_dense_matmul(replace(dense, attrs={**dense.attrs, "round_product": True}), transposed)

    vectorized = Compiler().compile(module, stop_after="apply-vectorization").module
    vector_matmul = next(node for node in vectorized.nodes if node.op == "math.vectorized_matmul")
    assert policy._can_pack_vectorized_matmul(vector_matmul, vectorized)
    offline = replace(vectorized, nodes=tuple(
        replace(node, metadata={**node.metadata, "offline_vector_rhs": True}) if node.id == "rhs" else node
        for node in vectorized.nodes
    ))
    assert not policy._can_pack_vectorized_matmul(vector_matmul, offline)
    packed = policy.apply(offline, NvidiaSm120Target())
    packed_rhs = packed.node_map[packed.node_map[vector_matmul.id].inputs[1]]
    assert packed_rhs.metadata["packed_from"] == "rhs"
    assert packed_rhs.metadata["packed_layout"] == "output_axis"

    qkv_module = QKVModule().build()
    qkv = qkv_module.node_map["qkv"]
    assert policy._qkv_k_major_parameters(qkv, qkv_module)
    for role in ("q", "k", "v"):
        encoded = replace(qkv, attrs={**qkv.attrs, f"{role}_weight_encoding": "iq4_xs"})
        assert policy._qkv_k_major_parameters(encoded, qkv_module) is None

    builder = fm.IRBuilder(dialect="nn", stage="decomposed")
    indices = builder.var("indices", fm.tensor_type("int32", (2,)), id="indices")
    weight = builder.var("weight", fm.tensor_type("bfloat16", (32, 16)), id="weight")
    embedding = make_node("nn.embedding", "embedding", (indices, weight), {}, {})
    cast = make_node("tensors.cast", "cast", (embedding,), {"dtype": fm.DType.FLOAT32}, {})
    embedding = replace(embedding, type=cast.type, attrs={
        **embedding.attrs, "post_ops": (fm.Fusion.from_call(cast, embedding),),
    })
    demand = make_node("tensors.pack", "demand", (embedding,), {"axes": (1,), "lanes": (4,)}, {})
    builder.call(embedding.op, embedding.inputs, embedding.type, id=embedding.id, attrs=embedding.attrs)
    demand = builder.call(demand.op, demand.inputs, demand.type, id=demand.id, attrs=demand.attrs)
    builder.function("main", (indices, weight), (demand,))
    embeddings = builder.build(entry="main")
    rule = embedding_producer_rule()
    assert rule.supports_fusion
    rewritten = rule.apply(embedding, embeddings)
    assert rewritten.replacement.type == embedding.type
    packed_embedding = rewritten.prefix_nodes[-1]
    post_op, = packed_embedding.attrs["post_ops"]
    assert post_op.output_type.dtype == fm.vector_type("float32", (4,))


def test_ftt_auto_distributed_packed_matmul_and_fusion_cost_use_ftt_exclusively():
    assert PackedMatMulCandidateProvider.op_names == frozenset({"ftt.packed_matmul"})
    graph = projection_search()
    assert graph.module.node_map["projection"].op == "ftt.packed_matmul"
    assert graph.module.node_map["combined"].op == "ftt.add_norm_stats"
    assert graph.bucket_map["projection"].candidates
    fusions = candidate_fusions(graph)
    assert fusions
    assert all(fusion.operation == "ftt.matmul_norm_stats" for fusion in fusions)


def test_serial_non_loop_call_reuses_scratch_pool_on_ftt():
    compiler = compiler_for_target(NvidiaSm120Target())
    module = compiler.compile(repeated_private_frame_graph()).module
    plan = fm.verify_buffer_plan(module)
    physical = {buffer.id: buffer for buffer in plan.physical_buffers}
    left, right = (physical[f"callframe:main:call{i}:workspace"] for i in range(2))
    assert left.nbytes > 0 and left.nbytes == right.nbytes
    assert left.live_end < right.live_start
    assert left.offset == right.offset
