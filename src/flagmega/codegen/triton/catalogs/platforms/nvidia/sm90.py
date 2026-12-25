# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""NVIDIA SM90 Triton catalog."""

from dataclasses import replace
from functools import lru_cache

from flagmega.codegen.triton.catalogs.platforms.nvidia.common import _ordinary_portable_model
from flagmega.ir import tensor_type


@lru_cache(maxsize=2)
def _sm90_implementation_model(*, hopper_decode=True):
    from flagmega.codegen.triton.candidates.attention.platforms.nvidia.sm90.pdl_frontend import (
        SM90_PDL_RMS_QKV_IMPLEMENTATION,
        SM90_PDL_ROPE_KV_GQA_IMPLEMENTATION,
    )
    from flagmega.codegen.triton.candidates.moe.routed_bank_gate_up import SM90_IMPLEMENTATIONS as ROUTED_GATE_UP
    from flagmega.codegen.triton.catalogs.attention.dsa_paged_attention import SM90_DSA_GQA_SPLIT_KV, SM90_RMS_NORM_ROPE
    from flagmega.codegen.triton.catalogs.matmul.dense_matmul import (
        ordered_mma_glu_implementations,
        packed_mma_accumulator_implementations,
        packed_mma_norm_stats_implementations,
        packed_projection_argmax_implementations,
    )
    from flagmega.codegen.triton.catalogs.matmul.platforms.nvidia.sm90.pdl_gemv import sm90_pdl_gemv_implementations
    from flagmega.codegen.triton.catalogs.matmul.split_k_dense_glu import split_k_dense_glu_implementations
    from flagmega.codegen.triton.catalogs.matmul.split_n_gemv import (
        split_n_fp32_gemv_implementations,
        staged_routing_warp_implementations,
    )
    from flagmega.codegen.triton.catalogs.moe.routed_bank_down import ROUTED_BANK_DOWN
    from flagmega.codegen.triton.catalogs.moe.sparse_experts_ordered import ordered_sparse_experts_implementations
    from flagmega.codegen.triton.catalogs.quantized.block_fp8 import (
        Q5_K_DP4A,
        Q5_K_DP4A_ROW4,
        Q5_K_DP4A_V3,
        Q5_K_DP4A_V4,
        Q5_K_DP4A_WARP,
        Q6_K_DP4A,
        Q6_K_DP4A_Q8,
        Q6_K_DP4A_Q8_ROW4,
        Q6_K_Q8_PREPARE,
        iq4_xs_dp4a_implementations,
        iq4_xs_row_task_implementations,
    )
    from flagmega.codegen.triton.catalogs.quantized.swiglu_block_scaled_matmul import SWIGLU_IMPLEMENTATIONS
    from flagmega.codegen.triton.catalogs.recurrent.delta_rule import resident_delta_rule_implementations
    from flagmega.codegen.triton.catalogs.recurrent.gdn import (
        SM90_DIRECT_IMPLEMENTATIONS,
        SM90_PHASED_IMPLEMENTATIONS,
        SM90_WHOLE_HEAD_IMPLEMENTATIONS,
    )
    from flagmega.codegen.triton.catalogs.residual.gated_residual_inject import (
        INJECT_IMPLEMENTATIONS,
        PRECOMPUTED_IMPLEMENTATION,
    )
    from flagmega.codegen.triton.implementation import TritonImplementation
    base = _ordinary_portable_model()
    pdl_gemv = sm90_pdl_gemv_implementations() if hopper_decode else ()
    pdl_embedding = (replace(
        base.implementation("tir.embedding.decode"), id="tir.embedding.decode_sm90_pdl",
        parameters={"elements_per_program": 2048},
    ),) if hopper_decode else ()
    # These GEMV tiles fit an eight-warp consumer. Requiring sixteen warps
    # enlarges every consumer in a persistent pipeline, where fixed device
    # calls prevent register redistribution to its state-heavy stages.
    eight_warp_gemv = {
        "tir.dense_matmul.split_k_n_packed_k_major_gemv_tn64",
        "tir.qkv_parallel_linear.packed_fused_gemv_tn256",
    }
    implementations = tuple(
        replace(value, facts={**value.facts, "ordered_mma_accumulation": True})
        if value.id == "tir.dense_matmul.packed_k_major_mma" else
        replace(value, parameters={**value.parameters, "bounded_accurate_trig": True})
        if value.family == "rotary_embedding" else
        replace(value, parameters={**value.parameters, "compute_num_warps": 8,
                                   "block_k": 128, "preserve_packed_layout": True})
        if value.family == "qkv_parallel_linear" and value.id in eight_warp_gemv else
        replace(value, parameters={**value.parameters, "compute_num_warps": 8})
        if value.id in eight_warp_gemv else value
        for value in base.implementations
    )
    cache_front = tuple(
        TritonImplementation(
            f"tir.packed_qkv_cache_front.decode_s{slices}", "packed_qkv_cache_front", "decode",
            {"owner_slices": slices}, {"mode": "decode"},
            requires=("cooperative_grid", "grid_sync"),
            facts={"internal_grid_barriers": 1, "required_codegen_backend": "triton"},
        )
        for slices in (8, 4, 1)
    ) if hopper_decode else ()
    from flagmega.codegen.triton.catalogs.matmul.packed_qkv import packed_qkv_hopper_tma_implementations
    qkv_pipeline = packed_qkv_hopper_tma_implementations(next(
        value for value in implementations
        if value.id == "tir.qkv_parallel_linear.packed_partial_gemv_n_tiled_table_direct_pipeline"
    )) if hopper_decode else ()
    norm_stats = base.implementation(
        "tir.dense_matmul.packed_tensor_descriptor_table_smem_pipeline_gemv_norm_stats"
    )
    weight_stage, = norm_stats.shared_workspaces
    norm_stats_three_stage = replace(
        norm_stats,
        id=norm_stats.id + "_three_stage",
        parameters={**norm_stats.parameters, "retain_activations": True, "reduction_group": 128},
        contract={**norm_stats.contract, "min_reduction_tiles": 8},
        shared_workspaces=(replace(weight_stage, type=tensor_type("bfloat16", (3, 64, 2, 2, 64))),),
        transfer_pipeline=replace(norm_stats.transfer_pipeline, capacity=3),
    )
    staged_norm_stats = base.implementation(norm_stats.id + "_lhs8192")
    norm_stats_async = replace(
        norm_stats_three_stage,
        id=norm_stats_three_stage.id + "_async",
        parameters={**norm_stats_three_stage.parameters, "block_k": 512, "num_stages": 4, "lhs_stage_extent": 8192,
                    "lhs_copy_tile": staged_norm_stats.parameters["lhs_stage_extent"], "lhs_copy_kind": "prefer_async"},
        contract={**norm_stats_three_stage.contract, "min_reduction_tiles": 16},
        requires=(*norm_stats_three_stage.requires, "async_copy"),
        shared_workspaces=(
            replace(weight_stage, type=tensor_type("bfloat16", (4, 32, 2, 2, 64))),
            staged_norm_stats.shared_workspaces[1],
        ),
        transfer_pipeline=replace(
            norm_stats_three_stage.transfer_pipeline, capacity=4, consumer_shared_workspace_indices=(1,)
        ),
    )
    short_norm_stats = base.implementation(norm_stats.id + "_bk512_lhs2048")
    short_norm_stats_async = replace(
        short_norm_stats,
        id=short_norm_stats.id + "_async",
        parameters={**short_norm_stats.parameters,
                    "lhs_copy_tile": short_norm_stats.parameters["lhs_stage_extent"],
                    "lhs_copy_kind": "prefer_async"},
        requires=(*short_norm_stats.requires, "async_copy"),
    )
    ordered = (*packed_mma_accumulator_implementations(), *packed_mma_norm_stats_implementations())
    projection_argmax = packed_projection_argmax_implementations() if hopper_decode else ()
    norm_stats_variants = (short_norm_stats_async, norm_stats_async, norm_stats_three_stage) if hopper_decode else ()
    glu = ordered_mma_glu_implementations()
    recurrent = resident_delta_rule_implementations()
    experts = ordered_sparse_experts_implementations()
    split_glu = split_k_dense_glu_implementations()
    split_n = split_n_fp32_gemv_implementations()
    routing = staged_routing_warp_implementations()
    local_routing = base.preferences.get("staged_routing", tuple(
        value.id for value in base.find("staged_routing", indexing="local")))
    preferences = {
        **base.preferences,
        "rms_qkv_proj": (SM90_PDL_RMS_QKV_IMPLEMENTATION.id,),
        "rope_kv_cache_gqa_decode": (SM90_PDL_ROPE_KV_GQA_IMPLEMENTATION.id,),
        **({"sm90_pdl_gemv": tuple(value.id for value in pdl_gemv)} if pdl_gemv else {}),
        "dsa_paged_attention": (SM90_DSA_GQA_SPLIT_KV.id, *base.preferences["dsa_paged_attention"]),
        "rms_norm_rope": (SM90_RMS_NORM_ROPE.id,),
        "qkv_parallel_linear": (*(value.id for value in reversed(qkv_pipeline)),
                                *base.preferences["qkv_parallel_linear"]),
        **({"packed_qkv_cache_front": tuple(value.id for value in cache_front)} if cache_front else {}),
        "greedy_sample": ("tir.greedy_sample.local_argmax", *base.preferences["greedy_sample"]),
        "dense_matmul": (*(value.id for value in projection_argmax),
                         "tir.dense_matmul.split_n_gemv_tn1_bk1024_w4_ev",
                         "tir.dense_matmul.split_n_gemv_tn1_bk256_w4",
                         *((short_norm_stats_async.id, short_norm_stats.id) if hopper_decode else ()),
                         *(value.id for value in norm_stats_variants if value is not short_norm_stats_async),
                         *base.preferences["dense_matmul"],
                         "tir.dense_matmul.packed_k_major_mma", *(value.id for value in ordered)),
        "staged_routing": (*(value.id for value in routing), *local_routing),
        "dense_matmul_glu": (*base.preferences["dense_matmul_glu"], *(value.id for value in glu)),
        "gdn_recurrent": (*(impl.id for impl in reversed(SM90_PHASED_IMPLEMENTATIONS)),
                          *(impl.id for impl in SM90_DIRECT_IMPLEMENTATIONS), *base.preferences["gdn_recurrent"]),
        "block_fp8": ("tir.block_fp8.mma", Q6_K_DP4A_Q8.id, Q6_K_DP4A_Q8_ROW4.id, Q6_K_DP4A.id,
                      *(impl.id for impl in Q5_K_DP4A_V4),
                      *(impl.id for impl in iq4_xs_row_task_implementations() if impl.family == "block_fp8"),
                      "tir.block_fp8.gguf_simt", "tir.block_fp8.simt"),
        "gated_block_fp8": (*(impl.id for impl in iq4_xs_dp4a_implementations()
                              if impl.family == "gated_block_fp8" and impl.parameters.get("iq4_round_to_even")),
                            "tir.gated_block_fp8.simt"),
        "interleaved_projection": (*(impl.id for impl in iq4_xs_row_task_implementations()
                                     if impl.family == "interleaved_projection"), "tir.interleaved_projection.simt"),
        "routed_bank_gate_up": tuple(impl.id for impl in sorted(
            ROUTED_GATE_UP, key=lambda impl: (not impl.parameters.get("v4"), not impl.parameters.get("v3"),
                                             impl.parameters.get("fp32_simt", False)))),
        "routed_bank_down": tuple(impl.id for impl in sorted(
            ROUTED_BANK_DOWN, key=lambda impl: (impl.variant not in ("simt_iq4_xs_v4", "dp4a_q5_k_v4"),
                                               not impl.parameters.get("pre_load"),
                                               impl.parameters.get("weight_cache") != 1))),
        "swiglu_block_scaled_matmul": tuple(impl.id for impl in reversed(SWIGLU_IMPLEMENTATIONS)),
        "gated_residual_inject": tuple(impl.id for impl in reversed(INJECT_IMPLEMENTATIONS)),
        "kda_input_projection": ("tir.kda_input_projection.wgmma_local",
                                 *tuple(value for value in base.preferences.get("kda_input_projection", ())
                                        if value != "tir.kda_input_projection.wgmma_local")),
        "partitioned_linear": ("tir.partitioned_linear.wgmma_local",
                               *tuple(value for value in base.preferences.get("partitioned_linear", ())
                                      if value != "tir.partitioned_linear.wgmma_local")),
        "hc_pre_collapse": ("tir.hc_pre_collapse.local_t256", "tir.hc_pre_collapse.local",
                            "tir.hc_pre_collapse.local_t1024"),
        **{value.family: (value.id, *base.preferences[value.family]) for value in recurrent},
        **{value.family: (*base.preferences.get(value.family, tuple(
            item.id for item in base.implementations if item.family == value.family)), value.id)
           for value in experts},
        'split_k_dense_glu': tuple(value.id for value in split_glu),
    }
    row_tasks = (
        Q6_K_DP4A, Q6_K_DP4A_Q8, Q6_K_DP4A_Q8_ROW4, Q5_K_DP4A, Q5_K_DP4A_ROW4,
        *Q5_K_DP4A_WARP, *Q5_K_DP4A_V3, *Q5_K_DP4A_V4,
        *iq4_xs_dp4a_implementations(), *iq4_xs_row_task_implementations(),
    )
    row_tasks = tuple(replace(impl, facts={
        **impl.facts, "default_maxnreg": 48 if impl.parameters.get("prequantize_q8_1") else 64,
    }) for impl in row_tasks)
    implementations = tuple(
        replace(impl, facts={**impl.facts, "default_maxnreg": 64})
        if impl.family == "block_fp8" and impl.variant == "simt" else impl
        for impl in implementations
    )
    return replace(base, name="nvidia-sm90-ordered/v1", implementations=(
        *implementations, *pdl_gemv, *pdl_embedding, *cache_front, *qkv_pipeline, *norm_stats_variants,
        *ordered, *projection_argmax, *glu, *recurrent,
        *experts, *split_glu, *split_n, *routing,
        Q6_K_Q8_PREPARE, *row_tasks,
        *SM90_WHOLE_HEAD_IMPLEMENTATIONS, *ROUTED_GATE_UP, *ROUTED_BANK_DOWN,
        *SWIGLU_IMPLEMENTATIONS, *INJECT_IMPLEMENTATIONS, PRECOMPUTED_IMPLEMENTATION,
        SM90_DSA_GQA_SPLIT_KV, SM90_RMS_NORM_ROPE,
        SM90_PDL_RMS_QKV_IMPLEMENTATION, SM90_PDL_ROPE_KV_GQA_IMPLEMENTATION,
    ), preferences=preferences, _cost_model_preferences=None)
