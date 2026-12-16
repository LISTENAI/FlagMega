# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Import paths kept for saved IR checkpoints and generated Triton artifacts."""

from __future__ import annotations

import ast
import sys
from importlib import import_module
from importlib.abc import Loader, MetaPathFinder
from importlib.machinery import ModuleSpec, PathFinder
from importlib.util import module_from_spec
from types import MappingProxyType, ModuleType
from typing import Mapping

# These legacy module names also name callable package exports. Register the
# aliases when their packages finish loading so imports keep both APIs usable.
_SHADOWED_MODULE_RELOCATIONS = {
    "passes.functions": {"form_add_norm_stats": "add_norm_stats"},
    "passes.tir": {
        "bind_prim_function_buffers": "prim_function_buffers",
        "canonicalize_packed_qkv_weights": "packed_qkv_weights",
        "fuse_bank_qkv_weights": "bank_qkv_weights",
        "fuse_gather_reduce_add_norm_apply": "gather_reduce_add_norm_apply",
        "fuse_gather_reduce_norm_apply": "gather_reduce_norm_apply",
        "fuse_partial_rms_packed_dense_matmul_glu": "partial_rms_packed_dense_matmul_glu",
        "fuse_rms_packed_dense_glu": "rms_packed_dense_glu",
        "lower_transfer_pipeline_regions": "transfer_pipeline_regions",
        "lower_tuple_boxing": "tuple_boxing",
        "materialize_execution_functions": "execution_functions",
        "materialize_kernel_definitions": "kernel_definitions",
        "materialize_memory_synchronization": "memory_synchronization",
        "plan_function_memory": "function_memory",
    },
}

# Only reviewed one-to-one relocations may be used as publication proofs.
RELOCATED_MODULE_ALIASES: Mapping[str, str] = MappingProxyType({
    f"flagmega.{root}.{old}": f"flagmega.{root}.{new}"
    for root, relocations in (
        *_SHADOWED_MODULE_RELOCATIONS.items(),
        ("codegen.triton", {
            "amd_prefetch": "layout.amd_prefetch",
            "amd_uniform_parameters": "layout.amd_uniform_parameters",
            "ascend_hc_prologue": "renderers.residual.ascend_hc_prologue",
            "ascend_q4_0_routed": "renderers.moe.ascend_q4_0_routed",
            "ascend_shared_expert_planar": "renderers.quantized.ascend_shared_expert_planar",
            "ascend_small_block_proj": "renderers.quantized.ascend_small_block_proj",
            "ascend_vocab_gemv": "renderers.quantized.ascend_vocab_gemv",
            "block_fp8_cooperative_renderer": "renderers.quantized.block_fp8_cooperative_renderer",
            "block_fp8_geometry": "renderers.quantized.block_fp8_geometry",
            "broadcast_renderer": "renderers.tensor.broadcast_renderer",
            "call_abi": "abi.call_abi",
            "candidates.add_norm_stats": "candidates.norm.add_norm_stats",
            "candidates.attention_primitives": "candidates.attention.attention_primitives",
            "candidates.delta_rule": "candidates.recurrent.delta_rule",
            "candidates.dense_matmul": "candidates.matmul.dense_matmul",
            "candidates.dense_matmul_glu": "candidates.matmul.dense_matmul_glu",
            "candidates.distributed_boxing": "candidates.distributed.distributed_boxing",
            "candidates.fp32_router_logits": "candidates.moe.fp32_router_logits",
            "candidates.gather_reduce_add_norm_apply": "candidates.norm.gather_reduce_add_norm_apply",
            "candidates.gather_reduce_norm_apply": "candidates.norm.gather_reduce_norm_apply",
            "candidates.gdn_head_cta": "candidates.recurrent.gdn_head_cta",
            "candidates.gdn_head_gates": "candidates.recurrent.gdn_head_gates",
            "candidates.gdn_sm120": "candidates.recurrent.gdn_sm120",
            "candidates.interleaved_projection": "candidates.matmul.interleaved_projection",
            "candidates.normalization": "candidates.norm.normalization",
            "candidates.packed_qkv": "candidates.matmul.packed_qkv",
            "candidates.paged_attention_split": "candidates.attention.paged_attention_split",
            "candidates.partial_rms_packed_dense_matmul_glu": "candidates.matmul.partial_rms_packed_dense_matmul_glu",
            "candidates.qkv_rope_with_cache": "candidates.attention.qkv_rope_with_cache",
            "candidates.reduction": "candidates.elementwise.reduction",
            "candidates.rms_packed_dense_matmul_glu": "candidates.matmul.rms_packed_dense_matmul_glu",
            "candidates.routed_bank_down": "candidates.moe.routed_bank_down",
            "candidates.routed_bank_gate_up": "candidates.moe.routed_bank_gate_up",
            "candidates.routing": "candidates.moe.staged_routing",
            "candidates.shared_expert_and_inject": "candidates.quantized.swiglu_block_scaled_matmul",
            "candidates.simple": "candidates.quantized.block_scaled",
            "candidates.sparse_experts": "candidates.moe.sparse_experts",
            "candidates.split_k_dense_glu": "candidates.matmul.split_k_dense_glu",
            "candidates.tensor_transform": "candidates.tensor.tensor_transform",
            "candidates.vectorized_add_norm_stats": "candidates.norm.vectorized_add_norm_stats",
            "concat_renderer": "renderers.tensor.concat_renderer",
            "continuous_iq4_stream": "renderers.quantized.continuous_iq4_stream",
            "cooperative_access": "layout.cooperative_access",
            "counter_lifetime": "programs.counter_lifetime",
            "corex_readonly_layout": "layout.corex_readonly_layout",
            "corex_sme_abi": "abi.corex_sme_abi",
            "delta_rule_block_renderer": "renderers.recurrent.delta_rule_block_renderer",
            "delta_rule_chunk_renderer": "renderers.recurrent.delta_rule_chunk_renderer",
            "delta_rule_decay_renderer": "renderers.recurrent.delta_rule_decay_renderer",
            "delta_rule_gates_renderer": "renderers.recurrent.delta_rule_gates_renderer",
            "delta_rule_implementations": "renderers.recurrent.delta_rule_implementations",
            "delta_rule_renderer": "renderers.recurrent.delta_rule_renderer",
            "dense_matmul_renderer": "renderers.matmul.dense_matmul_renderer",
            "descriptor_abi": "descriptors.descriptor_abi",
            "descriptor_resources": "descriptors.descriptor_resources",
            "descriptors": "descriptors.descriptors",
            "diagnostics": "programs.diagnostics",
            "dimension_expression": "layout.dimension_expression",
            "distributed_abi": "abi.distributed_abi",
            "distribution": "abi.distribution",
            "execution_programs": "programs.execution_programs",
            "fp32_router_logits_renderer": "renderers.moe.fp32_router_logits_renderer",
            "function_call": "programs.function_call",
            "function_pool_abi": "abi.function_pool_abi",
            "function_programs": "programs.function_programs",
            "function_schedule": "programs.function_schedule",
            "fusion": "layout.fusion",
            "gated_residual_inject": "renderers.residual.gated_residual_inject",
            "gated_residual_inject_renderer": "renderers.residual.gated_residual_inject_renderer",
            "gdn_fused_q8_metadata": "renderers.recurrent.gdn_fused_q8_metadata",
            "gdn_head_gates": "renderers.recurrent.gdn_head_gates",
            "gdn_sm120_kernels": "renderers.recurrent.gdn_sm120_kernels",
            "ggml_quantization": "renderers.quantized.ggml_quantization",
            "gqa_decode_attn_metadata": "renderers.attention.gqa_decode_attn_metadata",
            "gqa_decode_attn_sm120": "renderers.attention.gqa_decode_attn_sm120",
            "greedy_sample_sm120": "renderers.sampling.greedy_sample_sm120",
            "grouped_coordinates": "layout.grouped_coordinates",
            "hc_pre_renderer": "renderers.residual.hc_pre_renderer",
            "hyper_inject_renderer": "renderers.residual.hyper_inject_renderer",
            "interleaved_projection_renderer": "renderers.matmul.interleaved_projection_renderer",
            "iq4_q8_batch_reduce": "renderers.quantized.iq4_q8_batch_reduce",
            "iq4_q8_consumer_barrier": "renderers.quantized.iq4_q8_consumer_barrier",
            "iq4_q8_four_rows_renderer": "renderers.quantized.iq4_q8_four_rows_renderer",
            "iq4_q8_glu_wpr": "renderers.quantized.iq4_q8_glu_wpr",
            "iq4_q8_glu_wpr_renderer": "renderers.quantized.iq4_q8_glu_wpr_renderer",
            "iq4_q8_kernels": "renderers.quantized.iq4_q8_kernels",
            "iq4_q8_lm_head": "renderers.quantized.iq4_q8_lm_head",
            "iq4_q8_lm_head_renderer": "renderers.quantized.iq4_q8_lm_head_renderer",
            "iq4_q8_mlp_down_kernels": "renderers.quantized.iq4_q8_mlp_down_kernels",
            "iq4_q8_mlp_down_renderer": "renderers.quantized.iq4_q8_mlp_down_renderer",
            "iq4_q8_occupancy_renderer": "renderers.quantized.iq4_q8_occupancy_renderer",
            "iq4_q8_persistent_reduce": "renderers.quantized.iq4_q8_persistent_reduce",
            "iq4_q8_persistent_renderer": "renderers.quantized.iq4_q8_persistent_renderer",
            "iq4_q8_pipeline_renderer": "renderers.quantized.iq4_q8_pipeline_renderer",
            "iq4_q8_renderer": "renderers.quantized.iq4_q8_renderer",
            "iq4_q8_sm120": "renderers.quantized.iq4_q8_sm120",
            "iq4_q8_transport_renderer": "renderers.quantized.iq4_q8_transport_renderer",
            "iq4_q8_warp_row": "renderers.quantized.iq4_q8_warp_row",
            "iq4_q8_warp_row_renderer": "renderers.quantized.iq4_q8_warp_row_renderer",
            "iq4_streaming_renderer": "renderers.quantized.iq4_streaming_renderer",
            "iq4_xs_dp4a": "renderers.quantized.iq4_xs_dp4a",
            "kda_input_projection_renderer": "renderers.recurrent.kda_input_projection_renderer",
            "kda_renderer": "renderers.recurrent.kda_renderer",
            "kernel_dispatch": "programs.kernel_dispatch",
            "kernel_programs": "programs.kernel_programs",
            "kernels.distributed_boxing": "kernels.distributed.distributed_boxing",
            "kernels.distributed_boxing.reduction": "kernels.distributed.distributed_boxing.reduction",
            "kernels.gdn_recurrent": "kernels.recurrent.gdn_recurrent",
            "kernels.gdn_recurrent.whole_head_sm90_direct": "kernels.recurrent.gdn_recurrent.whole_head_sm90_direct",
            "kernels.gdn_recurrent.whole_head_sm90_phased": "kernels.recurrent.gdn_recurrent.whole_head_sm90_phased",
            "l2_normalization_renderer": "renderers.norm.l2_normalization_renderer",
            "loop_carry": "programs.loop_carry",
            "matmul_glu_cooperative_renderer": "renderers.quantized.matmul_glu_cooperative_renderer",
            "matmul_glu_geometry": "renderers.quantized.matmul_glu_geometry",
            "mhc_renderer": "renderers.residual.mhc_renderer",
            "microkernels.attention_primitives": "microkernels.attention.attention_primitives",
            "microkernels.gather_reduce_norm_apply": "microkernels.norm.gather_reduce_norm_apply",
            "microkernels.packed_qkv": "microkernels.matmul.packed_qkv",
            "microkernels.paged_attention_split": "microkernels.attention.paged_attention_split",
            "microkernels.qkv_rope_with_cache": "microkernels.attention.qkv_rope_with_cache",
            "mla_renderer": "renderers.attention.mla_renderer",
            "norm_q8_sm120": "renderers.norm.norm_q8_sm120",
            "norm_q8_sm120_metadata": "renderers.norm.norm_q8_sm120_metadata",
            "nvidia_readonly_layout": "layout.nvidia_readonly_layout",
            "paged_attention_mesh": "renderers.attention.paged_attention_mesh",
            "partitioned_block_scaled_linear_renderer": "renderers.quantized.partitioned_block_scaled_linear_renderer",
            "partitioned_linear_renderer": "renderers.matmul.partitioned_linear_renderer",
            "physical_access": "layout.physical_access",
            "pipeline_function_abi": "abi.pipeline_function_abi",
            "pipeline_geometry": "programs.pipeline_geometry",
            "pipeline_programs": "programs.pipeline_programs",
            "pipeline_source": "programs.pipeline_source",
            "pool_abi": "abi.pool_abi",
            "program_dependencies": "programs.program_dependencies",
            "program_sources": "programs.program_sources",
            "qkv_statistics_renderer": "renderers.attention.qkv_statistics_renderer",
            "readonly_scalars": "layout.readonly_scalars",
            "reduce_sum_renderer": "renderers.elementwise.reduce_sum_renderer",
            "reduction_domain": "layout.reduction_domain",
            "renderers.attention": "renderers.attention.attention",
            "renderers.distributed": "renderers.distributed.boxing",
            "renderers.elementwise": "renderers.elementwise.elementwise",
            "renderers.gdn": "renderers.recurrent.gdn",
            "renderers.matmul": "renderers.matmul.matmul",
            "renderers.misc": "renderers.embedding.embedding",
            "renderers.norm": "renderers.norm.norm",
            "renderers.quantized": "renderers.quantized.quantized",
            "renderers.sparse_experts": "renderers.moe",
            "routed_bank_down": "renderers.moe.routed_bank_down",
            "routed_bank_down_renderer": "renderers.moe.routed_bank_down_renderer",
            "routed_bank_gate_up": "renderers.moe.routed_bank_gate_up",
            "routed_bank_gate_up_renderer": "renderers.moe.routed_bank_gate_up_renderer",
            "routing_renderer": "renderers.moe.routing_renderer",
            "row_transfer": "layout.row_transfer",
            "runtime_binding": "abi.runtime_binding",
            "softmax_renderer": "renderers.elementwise.softmax_renderer",
            "sparse_experts.common": "renderers.moe.sparse_common",
            "sparse_experts.complete_k_gate_up": "renderers.moe.complete_k_gate_up",
            "sparse_experts.cooperative_gate_up": "renderers.moe.cooperative_gate_up",
            "sparse_experts.cooperative_geometry": "renderers.moe.cooperative_geometry",
            "sparse_experts.down": "renderers.moe.down",
            "sparse_experts.gate_up": "renderers.moe.gate_up",
            "sparse_experts.mma": "renderers.moe.mma",
            "sparse_experts.pipeline": "renderers.moe.pipeline",
            "sparse_experts.routed": "renderers.moe.routed",
            "sparse_experts.routed_kernels": "renderers.moe.routed_kernels",
            "sparse_experts.routes": "renderers.moe.routes",
            "split_k_dense_glu": "renderers.matmul.split_k_dense_glu",
            "structured_programs": "programs.structured_programs",
            "swiglu_block_scaled_matmul": "renderers.quantized.swiglu_block_scaled_matmul",
            "swiglu_block_scaled_matmul_renderer": "renderers.quantized.swiglu_block_scaled_matmul_renderer",
            "tensor_descriptor_planner": "descriptors.tensor_descriptor_planner",
            "tensor_transform_renderers": "renderers.tensor.tensor_transform_renderers",
            "top_k_renderer": "renderers.elementwise.top_k_renderer",
            "trace_config": "programs.trace_config",
            "vectorization": "abi.vectorization",
            "vectorized_add_norm_stats_renderer": "renderers.norm.vectorized_add_norm_stats_renderer",
        }),
        ("ir.ops.nn", {
            "_attention_layout": "attention._attention_layout",
            "_dsa_indexer_state": "attention._dsa_indexer_state",
            "_gdn_attrs": "recurrent._gdn_attrs",
            "_gdn_state": "recurrent._gdn_state",
            "_kda_state": "recurrent._kda_state",
            "_mhc_contiguous_projection": "residual._mhc_contiguous_projection",
            "_mhc_ordered_projection": "residual._mhc_ordered_projection",
            "_mla_head_distribution": "attention._mla_head_distribution",
            "_norm": "norm._norm",
            "_paged_attention_state": "attention._paged_attention_state",
            "_rotary_distribution": "attention._rotary_distribution",
            "_sparse_experts": "moe._sparse_experts",
            "add_rms_norm_q8_prepare": "norm.add_rms_norm_q8_prepare",
            "bind_norm_stats": "norm.bind_norm_stats",
            "delta_rule_block_update": "recurrent.delta_rule_block_update",
            "delta_rule_chunk_transfer": "recurrent.delta_rule_chunk_transfer",
            "delta_rule_coefficients": "recurrent.delta_rule_coefficients",
            "delta_rule_gates": "recurrent.delta_rule_gates",
            "delta_rule_log_prefix": "recurrent.delta_rule_log_prefix",
            "dense_matmul_glu": "matmul.dense_matmul_glu",
            "dsa_indexer": "attention.dsa_indexer",
            "dsa_paged_attention": "attention.dsa_paged_attention",
            "dsa_paged_attention_gated": "attention.dsa_paged_attention_gated",
            "dual_rms_norm_q8_prepare": "norm.dual_rms_norm_q8_prepare",
            "embedding": "embedding.token_embedding",
            "fp32_router_logits": "moe.fp32_router_logits",
            "gated_block_scaled_matmul": "quantized.gated_block_scaled_matmul",
            "gated_delta_net": "recurrent.gated_delta_net",
            "gated_norm_apply": "norm.gated_norm_apply",
            "gated_residual_inject": "residual.gated_residual_inject",
            "gdn_convolution": "recurrent.gdn_convolution",
            "gdn_fused_q8": "recurrent.gdn_fused_q8",
            "gdn_recurrent_core": "recurrent.gdn_recurrent_core",
            "gdn_state_slice": "recurrent.gdn_state_slice",
            "gqa_decode_attn": "attention.gqa_decode_attn",
            "greedy_sample": "sampling.greedy_sample",
            "hc_pre": "residual.hc_pre",
            "hyper_inject": "residual.hyper_inject",
            "interleaved_projection": "matmul.interleaved_projection",
            "iq4_xs_q8_1_glu": "quantized.iq4_xs_q8_1_glu",
            "iq4_xs_q8_1_interleaved_projection": "quantized.iq4_xs_q8_1_interleaved_projection",
            "kda": "recurrent.kda",
            "kda_gated_recurrent_core": "recurrent.kda_gated_recurrent_core",
            "kda_gated_step": "recurrent.kda_gated_step",
            "kda_input_projection": "recurrent.kda_input_projection",
            "l2_normalization": "norm.l2_normalization",
            "layer_norm": "norm.layer_norm",
            "matmul_glu": "quantized.matmul_glu",
            "mhc_post": "residual.mhc_post",
            "mhc_pre": "residual.mhc_pre",
            "mla_projection": "attention.mla_projection",
            "norm_apply": "norm.norm_apply",
            "norm_apply_q8_prepare": "norm.norm_apply_q8_prepare",
            "norm_stats": "norm.norm_stats",
            "packed_dense_matmul_glu": "matmul.packed_dense_matmul_glu",
            "packed_matmul_glu": "quantized.packed_matmul_glu",
            "packed_qwen3_paged_attention": "attention.packed_qwen3_paged_attention",
            "paged_attention": "attention.paged_attention",
            "partitioned_block_scaled_linear": "quantized.partitioned_block_scaled_linear",
            "partitioned_linear": "matmul.partitioned_linear",
            "partitioned_sparse_experts_down": "moe.partitioned_sparse_experts_down",
            "ple": "recurrent.ple",
            "qkv_parallel_linear": "matmul.qkv_parallel_linear",
            "qkv_rope_with_cache": "attention.qkv_rope_with_cache",
            "qsa_indexer": "attention.qsa_indexer",
            "qwen3_paged_attention": "attention.qwen3_paged_attention",
            "qwen4_hc_pre": "residual.qwen4_hc_pre",
            "requantize_block_scaled_fp8": "quantized.requantize_block_scaled_fp8",
            "rms_norm": "norm.rms_norm",
            "rms_norm_rope": "attention.rms_norm_rope",
            "rope": "attention.rope",
            "rotary_cache_table": "attention.rotary_cache_table",
            "rotary_embedding": "attention.rotary_embedding",
            "routed_bank_down": "moe.routed_bank_down",
            "routed_bank_gate_up": "moe.routed_bank_gate_up",
            "routed_experts": "moe.routed_experts",
            "softmax": "elementwise.softmax",
            "sparse_experts": "moe.sparse_experts",
            "sparse_experts_combine": "moe.sparse_experts_combine",
            "sparse_experts_dispatch": "moe.sparse_experts_dispatch",
            "sparse_experts_down": "moe.sparse_experts_down",
            "sparse_experts_gate_up": "moe.sparse_experts_gate_up",
            "staged_routing": "moe.staged_routing",
            "swiglu_block_scaled_matmul": "quantized.swiglu_block_scaled_matmul",
            "update_paged_attention_kv_cache": "attention.update_paged_attention_kv_cache",
            "update_paged_attention_kv_cache_pair": "attention.update_paged_attention_kv_cache_pair",
            "vectorized_rms_norm": "norm.vectorized_rms_norm",
        }),
        ("targets.nvidia", {
            "block_fp8": "ops.quantized.block_fp8",
            "delta_rule": "ops.recurrent.delta_rule",
            "dense_lhs_staging": "ops.matmul.dense_lhs_staging",
            "dense_matmul": "ops.matmul.dense_matmul",
            "dsa_paged_attention": "ops.attention.dsa_paged_attention",
            "gdn": "ops.recurrent.gdn",
            "kda_input_projection": "ops.recurrent.kda_input_projection",
            "matmul_glu": "ops.quantized.matmul_glu",
            "mhc": "ops.residual.mhc",
            "mla": "ops.attention.mla",
            "packed_qkv": "ops.matmul.packed_qkv",
            "partitioned_block_scaled_linear": "ops.quantized.partitioned_block_scaled_linear",
            "partitioned_linear": "ops.matmul.partitioned_linear",
            "routed_bank_down": "ops.moe.routed_bank_down",
            "shared_expert_and_inject": "ops.quantized.swiglu_block_scaled_matmul",
            "sparse_experts": "ops.moe.sparse_experts",
            "sparse_experts_ordered": "ops.moe.sparse_experts_ordered",
            "split_k_dense_glu": "ops.matmul.split_k_dense_glu",
            "split_n_gemv": "ops.matmul.split_n_gemv",
        }),
        ("passes", {
            "form_dense_linear": "graph.matmul.form_dense_linear",
            "form_dense_routing": "graph.moe.form_dense_routing",
            "form_dsa_attention": "graph.attention.form_dsa_attention",
            "form_hc_pre": "graph.residual.form_hc_pre",
            "form_hyper_inject": "graph.residual.form_hyper_inject",
            "form_parallel_ple": "graph.recurrent.form_parallel_ple",
            "form_qkv_rope_with_cache": "graph.attention.form_qkv_rope_with_cache",
            "fuse_shared_expert_and_inject": "graph.residual.fuse_shared_expert_and_inject",
            "fuse_sm120_gdn_q8": "graph.recurrent.fuse_sm120_gdn_q8",
            "fuse_sm120_gqa_decode": "graph.attention.fuse_sm120_gqa_decode",
            "gated_delta_net": "graph.recurrent.gated_delta_net",
            "insert_iq4_q8_preparation": "graph.quantized.insert_iq4_q8_preparation",
            "interleaved_projection": "graph.matmul.interleaved_projection",
            "norm_stats": "graph.norm.norm_stats",
            "packed_qkv_combine": "graph.matmul.packed_qkv_combine",
            "routed_bank_down": "graph.moe.routed_bank_down",
            "routed_bank_gate_up": "graph.moe.routed_bank_gate_up",
        }),
    )
    for old, new in relocations.items()
})

# A few compiler modules were split across multiple destinations.
_SPLIT_EXPORTS = {
    "flagmega.codegen.triton.iq4_q8_renderer": dict.fromkeys(
        ("register", "q8_program_options", "_dispatch", "_dispatch_validate"),
        "flagmega.codegen.triton.renderers.quantized.iq4_q8_dispatch",
    ),
    "flagmega.codegen.triton.iq4_streaming_renderer": {
        "interleaved": "flagmega.codegen.triton.renderers.matmul.interleaved_projection_renderer",
    },
    "flagmega.codegen.triton.renderers.misc": {
        "Mapping": "collections.abc",
        **dict.fromkeys(
            ("_local_domain", "_next_power_of_two"),
            "flagmega.codegen.triton.renderers.common",
        ),
        **dict.fromkeys(
            ("_canonical_writer_active", "_chip_local_owner_group", "_mesh_coordinate"),
            "flagmega.codegen.triton.renderers.distributed.boxing",
        ),
        "_greedy_sample_call": "flagmega.codegen.triton.renderers.sampling.greedy_sample",
        **dict.fromkeys(
            ("_ple_short_conv_call", "_ple_group_call", "_ple_grouped_gate_call",
             "_ple_gated_norm_call", "_ple_gate_call"),
            "flagmega.codegen.triton.renderers.recurrent.ple",
        ),
    },
    "flagmega.codegen.triton.candidates.simple": {
        **dict.fromkeys(("Candidate", "TensorType"), "flagmega.ir"),
        **dict.fromkeys(
            ("ELEMENTWISE_OP_NAMES", "configured_vector_schedule", "vectorization_contract"),
            "flagmega.codegen.triton.abi.vectorization",
        ),
        "is_fully_sharded_across_placement": "flagmega.ir.distributed_type",
        **dict.fromkeys(("_proposal", "_default_proposal"), "flagmega.codegen.triton.candidates.core"),
        **dict.fromkeys(
            ("ElementwiseCandidateProvider", "_elementwise_semantic_op", "_elementwise_vector_schedule"),
            "flagmega.codegen.triton.candidates.elementwise.elementwise",
        ),
        **dict.fromkeys(
            ("HcPreCandidateProvider", "HyperInjectCandidateProvider"),
            "flagmega.codegen.triton.candidates.residual.hyper_connections",
        ),
        "EmbeddingCandidateProvider": "flagmega.codegen.triton.candidates.embedding.embedding",
        "GreedySampleCandidateProvider": "flagmega.codegen.triton.candidates.sampling.greedy_sample",
        **dict.fromkeys(
            ("RmsNormCandidateProvider", "_rms_vector_schedule"),
            "flagmega.codegen.triton.candidates.norm.rms_norm",
        ),
        **dict.fromkeys(
            ("GdnCandidateProvider", "_configure_gdn", "_gdn_applicable"),
            "flagmega.codegen.triton.candidates.recurrent.gdn",
        ),
    },
    "flagmega.codegen.triton.candidates.routing": {
        "ClassVar": "typing",
        "_NamedFamilyCandidateProvider": "flagmega.codegen.triton.candidates.core",
        "KdaCandidateProvider": "flagmega.codegen.triton.candidates.recurrent.kda",
        "MhcCandidateProvider": "flagmega.codegen.triton.candidates.residual.mhc",
    },
    "flagmega.codegen.triton.candidates.shared_expert_and_inject": {
        "GatedResidualInjectCandidateProvider": "flagmega.codegen.triton.candidates.residual.gated_residual_inject",
    },
    "flagmega.targets.nvidia.shared_expert_and_inject": {
        "INJECT_IMPLEMENTATIONS": "flagmega.targets.nvidia.ops.residual.gated_residual_inject",
    },
}
_LEGACY_ALL = {
    "flagmega.codegen.triton.candidates.simple": (
        "BlockFp8CandidateProvider",
        "ElementwiseCandidateProvider",
        "EmbeddingCandidateProvider",
        "GdnCandidateProvider",
        "GreedySampleCandidateProvider",
        "MatmulGluCandidateProvider",
        "RmsNormCandidateProvider",
    ),
    "flagmega.codegen.triton.renderers.sparse_experts": (
        "routed_bank_down_call",
        "routed_bank_gate_up_call",
        "routing_call",
        "sparse_experts_down_call",
        "sparse_experts_gate_up_call",
        "sparse_experts_routes_call",
    ),
}
_SPEC_ATTRIBUTES = {"__name__", "__spec__", "__package__", "__loader__", "__path__"}
_LEGACY_PACKAGES = {name.rpartition(".")[0] for name in RELOCATED_MODULE_ALIASES}
_LEGACY_SPARSE_EXPERTS = "flagmega.codegen.triton.sparse_experts"


def rewrite_relocated_from_imports(
    source: bytes, replacements: Mapping[str, str],
) -> tuple[bytes, dict[str, str]]:
    """Rewrite absolute from-import module names, preserving all other source bytes."""
    for original, replacement in replacements.items():
        if (RELOCATED_MODULE_ALIASES.get(original) != replacement
                and RELOCATED_MODULE_ALIASES.get(replacement) != original):
            raise ValueError(f"unreviewed kernel import relocation: {original} -> {replacement}")

    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    used = {}
    # Rewrite in reverse source order to keep earlier AST offsets valid.
    imports = sorted(
        (node for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
         and node.level == 0 and node.module in replacements),
        key=lambda node: (node.lineno, node.col_offset),
        reverse=True,
    )
    for node in imports:
        original = node.module
        replacement = replacements[original]
        relocation = f"{original} -> {replacement}"
        try:
            original_module = import_module(original)
            replacement_module = import_module(replacement)
        except ImportError as error:
            raise ValueError(f"cannot load kernel import relocation {relocation}: {error}") from error
        for alias in node.names:
            name = alias.name
            if name == "*":
                raise ValueError(f"kernel import relocation disallows wildcard imports from {original}")
            try:
                original_value = getattr(original_module, name)
                replacement_value = getattr(replacement_module, name)
            except AttributeError as error:
                raise ValueError(f"missing symbol {name!r} in kernel import relocation {relocation}: {error}") from error
            if original_value is not replacement_value:
                raise ValueError(f"symbol {name!r} differs in kernel import relocation {relocation}")
        line = lines[node.lineno - 1]
        start = node.col_offset
        prefix = f"from {original} import ".encode()
        if not line[start:].startswith(prefix):
            raise ValueError(f"kernel import relocation requires a literal from-import for {original}")
        module_start = start + len(b"from ")
        lines[node.lineno - 1] = line[:module_start] + replacement.encode() + line[module_start + len(original):]
        used[original] = replacement
    return b"".join(lines), used


def _legacy_api(module_name, canonical):
    if module_name == "flagmega.codegen.triton.iq4_streaming_renderer":
        def register():
            from flagmega.codegen.triton.renderers.matmul.interleaved_projection_renderer import interleaved

            return canonical.register(interleaved)

        def encode_default(raw):
            from flagmega.codegen.triton.renderers.matmul.interleaved_projection_renderer import interleaved_projection_call

            return canonical.encode_default(raw, interleaved_call=interleaved_projection_call)

        return register, encode_default

    if module_name == "flagmega.passes.insert_iq4_q8_preparation":
        class InsertIQ4Q8Preparation(canonical.InsertIQ4Q8Preparation):
            def __init__(self, *, share_same_source=False, projection_shapes=None, qualified_only=False):
                self.qualified_only = qualified_only
                qualified_variant = None
                if qualified_only:
                    from flagmega.codegen.triton.renderers.quantized.iq4_q8_sm120 import variant

                    qualified_variant = variant
                super().__init__(share_same_source=share_same_source, projection_shapes=projection_shapes,
                                 qualified_variant=qualified_variant)

        def insert_iq4_q8_preparation(module, target=None):
            from flagmega.stages import _insert_iq4_q8_preparation

            return _insert_iq4_q8_preparation(module, target)

        return InsertIQ4Q8Preparation, insert_iq4_q8_preparation

    return ()


class _RelocatedModuleLoader(Loader):
    def __init__(self, target_name, package_loader=None):
        self.target_name = target_name
        self.package_loader = package_loader

    def create_module(self, spec):
        # The import machinery initializes the alias's import metadata.
        return None

    def exec_module(self, module):
        if self.package_loader is not None:
            self.package_loader.exec_module(module)
        target = import_module(self.target_name)
        attributes = {name: value for name, value in vars(target).items() if name not in _SPEC_ATTRIBUTES}
        if self.package_loader is not None:
            for name, value in vars(module).items():
                if isinstance(value, ModuleType) and value.__name__ == f"{module.__name__}.{name}":
                    attributes.pop(name, None)
        module.__dict__.update(attributes)
        legacy_exports = _legacy_api(module.__name__, target)
        split_exports = _SPLIT_EXPORTS.get(module.__name__, {})
        for export in legacy_exports:
            export.__module__ = module.__name__
            export.__qualname__ = export.__name__
            module.__dict__[export.__name__] = export
        if module.__name__ in _LEGACY_ALL:
            module.__all__ = list(_LEGACY_ALL[module.__name__])
        elif "__all__" in attributes or self.package_loader is not None or split_exports:
            # Use the target's exports for package aliases and advertise lazy split exports.
            target_exports = (attributes["__all__"] if "__all__" in attributes
                              else (name for name in attributes if not name.startswith("_")))
            module.__all__ = list(dict.fromkeys((
                *target_exports,
                *(export.__name__ for export in legacy_exports if not export.__name__.startswith("_")),
                *(name for name in split_exports if not name.startswith("_")),
            )))

        def __getattr__(name):
            destination = split_exports.get(name)
            return getattr(import_module(destination) if destination else target, name)

        module.__getattr__ = __getattr__


def register_shadowed_module_aliases(package_name: str) -> None:
    """Allow explicit legacy imports while preserving the package's callable exports."""
    for old, new in _SHADOWED_MODULE_RELOCATIONS[package_name.removeprefix("flagmega.")].items():
        name = f"{package_name}.{old}"
        if name not in sys.modules:
            loader = _RelocatedModuleLoader(f"{package_name}.{new}")
            module = module_from_spec(ModuleSpec(name, loader))
            loader.exec_module(module)
            sys.modules[name] = module


class _RelocatedModuleFinder(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        target_name = RELOCATED_MODULE_ALIASES.get(fullname)
        if target_name is None:
            if fullname == _LEGACY_SPARSE_EXPERTS:
                # The old package was empty. Its children have individual relocations.
                return ModuleSpec(fullname, loader=None, is_package=True)
            return None
        if target_name.startswith(fullname + "."):
            # The old module name is also a real package containing the relocated module.
            spec = PathFinder.find_spec(fullname, path)
            if spec is not None and spec.submodule_search_locations is not None:
                spec.loader = _RelocatedModuleLoader(target_name, spec.loader)
                return spec
        return ModuleSpec(
            fullname, _RelocatedModuleLoader(target_name), is_package=fullname in _LEGACY_PACKAGES,
        )


def install_relocation_finder() -> None:
    if not any(isinstance(finder, _RelocatedModuleFinder) for finder in sys.meta_path):
        sys.meta_path.insert(0, _RelocatedModuleFinder())
