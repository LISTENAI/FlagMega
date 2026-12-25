# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Assemble the portable Triton catalog and its default preferences."""

from dataclasses import replace

from flagmega.codegen.triton.catalogs.attention.mla import mla_projection_implementations
from flagmega.codegen.triton.catalogs.attention.mma_tile import mma_tile_implementations as mma_tile_implementations
from flagmega.codegen.triton.catalogs.distributed.tile import tile_implementations as distributed_tile_implementations
from flagmega.codegen.triton.catalogs.elementwise.portable import portable_ple_gate_arm_implementations
from flagmega.codegen.triton.catalogs.elementwise.tile import tile_implementations as elementwise_tile_implementations
from flagmega.codegen.triton.catalogs.embedding.tile import tile_implementations as embedding_tile_implementations
from flagmega.codegen.triton.catalogs.matmul.dense_descriptor import dense_descriptor_implementations
from flagmega.codegen.triton.catalogs.matmul.dense_logical import dense_logical_implementations
from flagmega.codegen.triton.catalogs.matmul.dense_packed import dense_packed_implementations
from flagmega.codegen.triton.catalogs.matmul.glu_descriptor import glu_descriptor_implementations
from flagmega.codegen.triton.catalogs.matmul.glu_tile import glu_tile_implementations, rms_glu_pipelines
from flagmega.codegen.triton.catalogs.matmul.partitioned_linear import partitioned_linear_implementations
from flagmega.codegen.triton.catalogs.matmul.qkv_descriptor import (
    qkv_descriptor_implementations as qkv_descriptor_implementations,
)
from flagmega.codegen.triton.catalogs.matmul.qkv_tile import qkv_tile_implementations as qkv_tile_implementations
from flagmega.codegen.triton.catalogs.moe.portable import portable_quantized_moe_decode_implementations
from flagmega.codegen.triton.catalogs.moe.sparse_experts import sparse_experts_wgmma_implementations
from flagmega.codegen.triton.catalogs.norm.cooperative import cooperative_implementations as cooperative_implementations
from flagmega.codegen.triton.catalogs.norm.tile import tile_implementations as norm_tile_implementations
from flagmega.codegen.triton.catalogs.portable import (
    portable_attention_implementations,
    portable_attention_preferences,
    portable_axis_reduction_implementations,
    portable_gather_implementations,
    portable_kda_implementations,
    portable_local_reduction_implementations,
    portable_local_reduction_preferences,
    portable_mhc_implementations,
    portable_normalization_implementations,
    portable_normalization_preferences,
    portable_router_elementwise_implementations,
    portable_sparse_experts_implementations,
    portable_staged_routing_implementations,
    portable_tensor_transform_implementations,
)
from flagmega.codegen.triton.catalogs.quantized.gated_block import (
    gated_block_implementations as gated_block_implementations,
)
from flagmega.codegen.triton.catalogs.quantized.partitioned_block_scaled_linear import (
    partitioned_block_scaled_linear_implementations,
)
from flagmega.codegen.triton.catalogs.quantized.tile import tile_implementations as quantized_tile_implementations
from flagmega.codegen.triton.catalogs.recurrent.gdn import (
    gdn_large_key_implementations,
    gdn_scalar_head_gate_implementations,
    gdn_state_pipeline_implementations,
)
from flagmega.codegen.triton.catalogs.recurrent.kda_input_projection import kda_input_projection_implementations
from flagmega.codegen.triton.catalogs.recurrent.portable import portable_ple_convolution_implementations
from flagmega.codegen.triton.catalogs.recurrent.tile import tile_implementations as recurrent_tile_implementations
from flagmega.codegen.triton.catalogs.residual.mhc import mhc_contiguous_tf32_implementations
from flagmega.codegen.triton.catalogs.residual.portable import portable_hc_gate_scale_implementations
from flagmega.codegen.triton.catalogs.residual.tile import tile_implementations as residual_tile_implementations
from flagmega.codegen.triton.catalogs.sampling.tile import tile_implementations as sampling_tile_implementations
from flagmega.codegen.triton.catalogs.specification import (
    PLATFORM_TEMPLATED_FP8_MMA,
    _implementation,
    without_untemplated_fp8_mma,
)
from flagmega.codegen.triton.families.static_tensor import implementations as static_tensor_implementations
from flagmega.codegen.triton.implementation import (
    TritonImplementation as TritonImplementation,
)
from flagmega.codegen.triton.implementation import (
    TritonImplementationModel,
)
from flagmega.codegen.triton.renderers.recurrent.delta_rule_variants import delta_rule_implementations
from flagmega.ir import tensor_type


def portable_triton_implementation_model() -> TritonImplementationModel:
    """Describe implemented SM90 variants without putting machine knobs in rules."""

    rms_glu = rms_glu_pipelines()
    ragged = tuple(
        TritonImplementation(f"tir.{family}.local", family, "local", facts={"required_codegen_backend": "triton"})
        for family in ("rotary_positions", "ragged_kv_update", "ragged_paged_attention",
                       "ragged_gdn_convolution", "ragged_gdn_recurrent", "gather_rows")
    )
    implementations = (
        *ragged,
        *gdn_state_pipeline_implementations(),
        *gdn_large_key_implementations(),
        *gdn_scalar_head_gate_implementations(),
        *delta_rule_implementations(),
        *portable_tensor_transform_implementations(),
        *static_tensor_implementations(),
        *portable_gather_implementations(),
        *portable_kda_implementations(),
        *portable_mhc_implementations(),
        *mhc_contiguous_tf32_implementations(),
        *mla_projection_implementations(),
        *kda_input_projection_implementations(),
        *partitioned_linear_implementations(),
        *partitioned_block_scaled_linear_implementations(),
        *portable_staged_routing_implementations(),
        *portable_sparse_experts_implementations(),
        *sparse_experts_wgmma_implementations(),
        *portable_axis_reduction_implementations(),
        *portable_router_elementwise_implementations(),
        *portable_ple_gate_arm_implementations(),
        *portable_quantized_moe_decode_implementations(),
        *portable_ple_convolution_implementations(),
        *portable_hc_gate_scale_implementations(),
        *portable_attention_implementations(),
        *portable_local_reduction_implementations(),
        *portable_normalization_implementations(),
        *elementwise_tile_implementations(),
        *embedding_tile_implementations(),
        *gated_block_implementations(),
        *residual_tile_implementations(),
        *quantized_tile_implementations(),
        *sampling_tile_implementations(),
        *norm_tile_implementations(),
        *recurrent_tile_implementations(),
        *distributed_tile_implementations(),
        *cooperative_implementations(),
        *dense_logical_implementations(),
        *dense_packed_implementations(),
        *dense_descriptor_implementations(),
        *glu_descriptor_implementations(),
        *glu_tile_implementations(rms_glu),
        *qkv_descriptor_implementations(),
        *mma_tile_implementations(),
        *qkv_tile_implementations(),
    )
    # Typed pointwise lanes use the existing portable elementwise templates.
    # Keep their semantic contract separate from scalar tensors and tensor-axis
    # packing. Scalar-only semantic operations retain their existing schema;
    # typed exponential/sigmoid use the explicit VectorizedUnary operation.
    identities = {implementation.id for implementation in implementations}
    implementations += tuple(
        replace(implementation,
                id=implementation.id.removesuffix(".scalar") + ".typed",
                parameters={**{key: value for key, value in implementation.parameters.items()
                               if key != "elements_per_program"}, "vector_groups": 32},
                contract={**implementation.contract, "vectorization_kind": "typed_elements"})
        for implementation in implementations
        if implementation.family == "elementwise" and implementation.contract.get("vectorization_kind") == "scalar"
        and implementation.contract.get("semantic_op") != "math.div"
        and implementation.id.removesuffix(".scalar") + ".typed" not in identities
    )
    from flagmega.codegen.triton.catalogs.moe.sparse_experts import sparse_experts_pipeline_implementations
    implementations += sparse_experts_pipeline_implementations()
    from flagmega.codegen.triton.catalogs.matmul.packed_qkv import (
        packed_qkv_n_tiled_implementations,
        packed_qkv_ordered_implementations,
    )
    implementations += packed_qkv_n_tiled_implementations(next(
        value for value in implementations if value.id == "tir.qkv_parallel_linear.packed_partial_mma_smem_pipeline"))
    implementations += packed_qkv_ordered_implementations(next(
        value for value in implementations if value.id == "tir.qkv_parallel_linear.packed_partial_mma_smem_pipeline"))
    # A separate, explicit transport choice. The synchronous candidate keeps
    # its masked-row contract and remains the preference until measured.
    staged = next(value for value in implementations if value.id == (
        "tir.dense_matmul.packed_tensor_descriptor_table_smem_pipeline_gemv_norm_stats_lhs8192"
    ))
    # Short reductions can reuse a compact resident LHS and a smaller weight ring.
    short_staged = replace(
        staged,
        id=("tir.dense_matmul."
            "packed_tensor_descriptor_table_smem_pipeline_gemv_norm_stats_bk512_lhs2048"),
        parameters={
            **staged.parameters,
            "block_k": 512,
            "reduction_group": 128,
            "lhs_stage_extent": 2048,
            "lhs_copy_kind": "sync",
        },
        shared_workspaces=(
            replace(staged.shared_workspaces[0], type=tensor_type("bfloat16", (3, 32, 2, 2, 64))),
            replace(staged.shared_workspaces[1], type=tensor_type("bfloat16", (1, 2048))),
        ),
        transfer_pipeline=replace(staged.transfer_pipeline, capacity=3),
    )
    implementations += (short_staged,)
    from flagmega.codegen.triton.catalogs.matmul.dense_lhs_staging import dense_lhs_staging_implementations
    implementations += dense_lhs_staging_implementations(next(
        value for value in implementations if value.id == (
            "tir.dense_matmul.packed_tensor_descriptor_smem_pipeline_gemv")), staged.shared_workspaces[1])
    implementations += (replace(
        staged,
        id=staged.id + "_async",
        parameters={**staged.parameters, "lhs_copy_kind": "async"},
        requires=(*staged.requires, "async_copy"),
    ),)
    attention_preferences = portable_attention_preferences()
    implementations = (*implementations, *(
        _implementation(
            f"tir.dense_matmul_glu.split_n_gemv_tn{tile}_bk{block}_w{warps}",
            "dense_matmul_glu", "split_n_gemv",
            {"tile_n": tile, "block_k": block, "compute_num_warps": warps, "exact_num_warps": warps},
            contract={"input_kind": "logical", "fusion": "none", "supports_task_launch_recipe": True,
                      "requires_dynamic_mesh": True},
            facts={"portable_triton": True, "internal_grid_barriers": 0},
        )
        for tile in (4, 8) for block in (256, 512) for warps in (4, 8)
    ), _implementation(
        "tir.paged_attention_split.ordinary_split_kv", "paged_attention_split", "ordinary_split_kv",
        {"num_warps": 4, "token_tile": 16, "d_chunk": 64},
        contract={"mode": "decode", "single_owner_ordinary": True},
        facts={"portable_triton": True, "internal_grid_barriers": 0, "phased_whole_head": True},
    ))
    explicit_variants = {
        "tir.dense_matmul.tensor_descriptor_gemv",
        "tir.dense_matmul.tensor_descriptor_smem_pipeline_aux_gemv",
        "tir.dense_matmul.tensor_descriptor_smem_pipeline_gemv",
        "tir.dense_matmul.split_k_n_packed_tensor_descriptor_table_smem_pipeline_gemv",
    }
    implementations = tuple(
        replace(impl, facts={**impl.facts, "explicit_only": True})
        if (impl.id in explicit_variants or "lhs8192" in impl.id
            or (impl.family == "qkv_parallel_linear" and ("_n_tiled" in impl.id or "_direct_" in impl.id))
            or impl.id.startswith("tir.gdn_recurrent.state_smem_pipeline"))
        else impl for impl in implementations
    )
    preferences = {
        "mla_projection": ("tir.mla_projection.mma",),
        "delta_rule_gates": ("tir.delta_rule_gates.local",),
        "l2_normalization": ("tir.l2_normalization.local",),
        "delta_rule_coefficients": ("tir.delta_rule_coefficients.blockwise",),
        "delta_rule_log_prefix": ("tir.delta_rule_log_prefix.grouped",),
        "delta_rule_block_update": ("tir.delta_rule_block_update.blockwise",),
        "delta_rule_chunk_transfer": ("tir.delta_rule_chunk_transfer.blockwise",),
        "delta_rule_chunk_fixup": ("tir.delta_rule_chunk_fixup.ordered",),
        "delta_rule_chunked_block_update": ("tir.delta_rule_chunked_block_update.blockwise",),
        **attention_preferences,
        **portable_local_reduction_preferences(),
        **portable_normalization_preferences(),
        "block_fp8": ("tir.block_fp8.mma", "tir.block_fp8.gguf_simt", "tir.block_fp8.simt"),
        "interleaved_projection": ("tir.interleaved_projection.simt",),
        "matmul_glu": ("tir.matmul_glu.mma", "tir.matmul_glu.gguf_simt", "tir.matmul_glu.simt"),
        "quantized_moe_decode": ("tir.quantized_moe_decode.gemv",),
        "greedy_sample": ("tir.greedy_sample.distributed_argmax",),
        "rms_norm": ("tir.rms_norm.local",),
        "norm_stats": (
            "tir.norm_stats.local",
        ),
        "norm_apply": (
            "tir.norm_apply.local",
        ),
        "gated_norm_apply": (
            "tir.gated_norm_apply.local",
        ),
        "gdn_convolution": ("tir.gdn_convolution.persistent",),
        "ple_convolution": ("tir.ple_convolution.persistent",),
        "hc_gate_scale": ("tir.hc_gate_scale.local",),
        "gdn_recurrent": ("tir.gdn_recurrent.persistent", "tir.gdn_recurrent.persistent_k256",
                          "tir.gdn_recurrent.persistent_k512"),
        "distributed_boxing": (
            "tir.distributed_boxing.tensor_load",
            "tir.distributed_boxing.tensor_store",
            "tir.distributed_boxing.gather_reduce_scatter",
        ),
        "gather_reduce_add_norm_stats": (
            "tir.gather_reduce_add_norm_stats.local_shard_sum_rms",
            "tir.gather_reduce_add_norm_stats.sum_rms",
        ),
        "add_norm_stats": (
            "tir.add_norm_stats.local_partial_rms",
            "tir.add_norm_stats.rms",
            "tir.add_norm_stats.persistent_rms",
            "tir.add_norm_stats.local_rows_rms_distributed",
            "tir.add_norm_stats.local_rows_rms_broadcast",
        ),
        "dense_matmul": (
            "tir.dense_matmul."
            "split_k_n_packed_tensor_descriptor_smem_pipeline_gemv",
            "tir.dense_matmul.split_k_n_packed_k_major_gemv_tn64",
            "tir.dense_matmul.split_k_n_packed_k_major_gemv_tn128",
            "tir.dense_matmul.split_k_n_packed_k_major_gemv_tn64_bk128",
            "tir.dense_matmul."
            "split_k_n_packed_tensor_descriptor_table_smem_pipeline_gemv",
            "tir.dense_matmul.split_k_n_packed_k_major_gemv",
            "tir.dense_matmul.split_k_packed_k_major_gemv",
            "tir.dense_matmul.split_k_gemv",
            "tir.dense_matmul."
            "packed_tensor_descriptor_table_smem_pipeline_gemv_norm_stats",
            "tir.dense_matmul.packed_tensor_descriptor_smem_pipeline_gemv_norm_stats",
            "tir.dense_matmul.packed_k_major_gemv_norm_stats",
            "tir.dense_matmul.packed_tensor_descriptor_smem_pipeline_gemv",
            "tir.dense_matmul.packed_tensor_descriptor_table_smem_pipeline_gemv_tn64_bk512",
            "tir.dense_matmul.packed_k_major_gemv_tn64_bk256",
            "tir.dense_matmul.packed_k_major_gemv_tn128_bk128",
            "tir.dense_matmul.packed_k_major_gemv_tn128_bk256",
            "tir.dense_matmul.packed_k_major_gemv_tn32_bk128",
            "tir.dense_matmul.packed_k_major_gemv_tn16_bk128",
            "tir.dense_matmul.packed_k_major_gemv",
            "tir.dense_matmul.gemv",
            "tir.dense_matmul.tensor_descriptor_gemv",
            "tir.dense_matmul.tensor_descriptor_smem_pipeline_gemv",
            "tir.dense_matmul.tensor_descriptor_smem_pipeline_aux_gemv",
            "tir.dense_matmul.scalar_gemv",
            "tir.dense_matmul.mma",
            "tir.dense_matmul.mma_scalar",
        ),
        "dense_matmul_glu": (
            *(implementation.id for implementation in rms_glu),
            "tir.dense_matmul_glu."
            "packed_tensor_descriptor_table_paired_smem_pipeline_inline_gemv",
            "tir.dense_matmul_glu."
            "packed_tensor_descriptor_paired_smem_pipeline_inline_gemv",
            "tir.dense_matmul_glu."
            "packed_tensor_descriptor_smem_pipeline_inline_gemv",
            "tir.dense_matmul_glu."
            "packed_tensor_descriptor_paired_smem_pipeline_full_lhs_gemv",
            "tir.dense_matmul_glu."
            "packed_tensor_descriptor_smem_pipeline_full_lhs_inline_gemv",
            "tir.dense_matmul_glu.packed_tensor_descriptor_smem_pipeline_gemv",
            "tir.dense_matmul_glu."
            "packed_tensor_descriptor_smem_pipeline_full_lhs_gemv",
            "tir.dense_matmul_glu.packed_k_major_gemv_tn16",
            "tir.dense_matmul_glu.packed_k_major_gemv_tn32",
            "tir.dense_matmul_glu.packed_k_major_gemv_tn64",
            "tir.dense_matmul_glu.gemv_tn16",
            "tir.dense_matmul_glu.gemv_tn32",
            "tir.dense_matmul_glu.gemv_tn64",
        ),
        "qkv_parallel_linear": (
            "tir.qkv_parallel_linear.packed_ordered_mma_table_pipeline",
            "tir.qkv_parallel_linear.packed_ordered_mma",
            "tir.qkv_parallel_linear.packed_partial_mma_smem_pipeline",
            "tir.qkv_parallel_linear."
            "packed_partial_mma_descriptor_table_smem_pipeline",
            "tir.qkv_parallel_linear.packed_mma_smem_pipeline",
            # tn512 stays registered but is deliberately NOT preferred over
            # tn512: it reaches the 256-register boundary at prepare() on
            # BI-V150 (perf-iteration/ITERATION.md Trial 58), so keep the
            # lower-register tn256 choice as the default until full serving
            # validation establishes that the boundary has sufficient margin.
            "tir.qkv_parallel_linear.packed_fused_gemv_tn256",
            "tir.qkv_parallel_linear.packed_fused_gemv_tn128",
            "tir.qkv_parallel_linear.packed_fused_gemv_tn64",
            "tir.qkv_parallel_linear.packed_fused_gemv",
            "tir.qkv_parallel_linear.packed_fused_gemv_tn512",
        ),
        "paged_attention_partial": (
            "tir.paged_attention_partial.mma_tma_smem_pipeline",
            "tir.paged_attention_partial.mma_tma_smem_pipeline_d64",
            *attention_preferences["paged_attention_partial"],
        ),
    }
    # These templates emit the declared BF16 projection rounding before a
    # register-only F32 widening PostOps body. Other variants remain ineligible
    # for that contract until their own epilogue emitter supports it.
    implementations = tuple(
        replace(implementation, contract={**implementation.contract, "supports_projection_widening_post_ops": True})
        if implementation.family == "dense_matmul" and implementation.variant in {
            "packed_k_major_gemv", "packed_tensor_descriptor_smem_pipeline_gemv"}
        else implementation for implementation in implementations
    )
    return TritonImplementationModel(implementations, preferences, "nvidia-sm90/v46")


__all__ = [
    "PLATFORM_TEMPLATED_FP8_MMA",
    "portable_triton_implementation_model",
    "without_untemplated_fp8_mma",
]
