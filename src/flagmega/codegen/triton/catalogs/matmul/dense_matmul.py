# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Optional ordered BF16 MMA schedules with CTA-private Shared staging."""

from flagmega.codegen.triton.implementation import TritonImplementation


def packed_mma_accumulator_implementations():
    """Expose the FP32 accumulator without an intermediate BF16 store.

    ``accumulation_splits`` partitions complete K tiles, then merges the FP32
    partials in ascending order. A profile may request this algorithm explicitly;
    it is not a cross-CTA or cross-chip reduction.
    """
    return (
        TritonImplementation(
            "tir.dense_matmul.packed_k_major_mma_accumulator",
            "dense_matmul",
            "packed_k_major_mma_accumulator",
            {"block_k": 128, "tile_n": 16, "compute_num_warps": 8, "accumulation_splits": 1,
             "weight_load_layout": "coalesced"},
            {
                "supports_local_row_loop": True,
                "input_kind": "packed",
                "epilogue": "none",
                "vectorization_kind": "output_axis",
                "distribution_kind": "canonical",
                "packed_layout": "k_major_n8_k16",
                "required_input_dtype": "bfloat16",
                "requires_unpartitioned_reduction": True,
                "supports_masked_tiles": True,
            },
            requires=("mma_v3",),
            facts={"portable_triton": False, "ordered_mma_accumulation": True},
        ),
    )


def packed_mma_prefetch_implementations():
    """Keep K32 MMA accumulation while batching global operand fetches."""
    return (
        TritonImplementation(
            "tir.dense_matmul.packed_k_major_mma_prefetch",
            "dense_matmul",
            "packed_k_major_mma_prefetch",
            {"block_k": 32, "tile_n": 16, "compute_num_warps": 8, "prefetch_elements": 16384, "prefetch_max_k": 2048},
            {
                "supports_local_row_loop": True,
                "input_kind": "packed",
                "epilogue": "none",
                "vectorization_kind": "output_axis",
                "distribution_kind": "canonical",
                "packed_layout": "k_major_n8_k16",
                "required_input_dtype": "bfloat16",
                "required_output_dtype": "bfloat16",
                "required_weight_dtype": "bfloat16",
                "requires_unpartitioned_reduction": True,
                "supports_masked_tiles": True,
            },
            requires=("mma_v3",),
            facts={"portable_triton": False, "ordered_mma_accumulation": True},
        ),
    )


def packed_mma_norm_stats_implementations():
    """Preserve ordered projection stores inside a multirow RMS epilogue."""
    return (
        TritonImplementation(
            "tir.dense_matmul.packed_k_major_mma_norm_stats", "dense_matmul", "packed_k_major_mma_norm_stats",
            {"block_k": 128, "tile_n": 16, "compute_num_warps": 8,
             "accumulation_splits": 1, "weight_load_layout": "coalesced"},
            {"supports_local_row_loop": True, "input_kind": "packed", "epilogue": "residual_norm_stats",
             "vectorization_kind": "output_axis", "distribution_kind": "canonical",
             "packed_layout": "k_major_n8_k16", "required_input_dtype": "bfloat16",
             "requires_unpartitioned_reduction": True, "supports_masked_tiles": True,
             "statistics_kind": "local_shard"},
            requires=("mma_v3",),
            facts={"ordered_mma_accumulation": True, "owner_local_stats": True, "internal_grid_barriers": 0},
        ),
    )


def ordered_mma_glu_implementations():
    """Fuse two ordered projections while retaining their BF16 stores."""
    return tuple(TritonImplementation(
        "tir.dense_matmul_glu.ordered_mma_" + kind, "dense_matmul_glu", "ordered_mma",
        {"block_k": 128, "tile_n": 16, "compute_num_warps": 8, "accumulation_splits": 1},
        {"input_kind": kind, "fusion": "none", **({"packed_layout": "k_major_n8_k16"} if kind == "packed" else {})},
        requires=("mma_v3",), facts={"ordered_mma_accumulation": True},
    ) for kind in ("logical", "packed"))


def packed_projection_argmax_implementations():
    """SM90 descriptor pipelines with a full staged activation row."""
    from flagmega.dialects.hardware.nvidia.sm90.ops.shared_layout import NVMMA_SHARED_ALIGNMENT_BYTES
    from flagmega.ir import (
        TIRSharedWorkspaceDescriptor,
        TIRTransferPipelineChannel,
        TIRTransferPipelineContract,
        tensor_type,
    )

    return tuple(
        TritonImplementation(
            f"tir.dense_matmul.packed_projection_argmax_tn{tile_n}_bk{block_k}_c{capacity}",
            "dense_matmul", "packed_tensor_descriptor_smem_pipeline_gemv",
            {
                "block_k": block_k, "tile_n": tile_n, "num_stages": capacity,
                "reduction_group": 128, "consumer_warps": 8, "worker_width": 32,
                "producer_warps": 1, "producer_registers": 24, "descriptor_kind": "table",
                "lhs_stage_extent": 2048, "lhs_copy_tile": 2048,
            },
            {
                "input_kind": "packed", "epilogue": "cast_logits_argmax", "vectorization_kind": "output_axis",
                "distribution_kind": "canonical", "packed_layout": "k_major_n8_k16",
                "requires_full_reduction_tiles": True, "requires_affine_local_tiles": True,
                "requires_unpartitioned_reduction": True, "supports_masked_output_tiles": True,
                "required_input_dtype": "bfloat16", "required_weight_dtype": "bfloat16",
            },
            requires=("tma", "warp_specialize", "cooperative_grid", "grid_sync"),
            facts={"host_tensor_descriptor": True, "host_tensor_descriptor_table": True,
                   "transfer_pipeline": True, "internal_grid_barriers": 1, "required_codegen_backend": "triton"},
            shared_workspaces=(
                TIRSharedWorkspaceDescriptor(
                    "weight_stage", tensor_type("bfloat16", (capacity, block_k // 16, tile_n // 8, 2, 64)),
                    NVMMA_SHARED_ALIGNMENT_BYTES, matrix_compatible=True,
                ),
                TIRSharedWorkspaceDescriptor("lhs_stage", tensor_type("bfloat16", (1, 2048)),
                                             NVMMA_SHARED_ALIGNMENT_BYTES, matrix_compatible=True),
            ),
            transfer_pipeline=TIRTransferPipelineContract(
                (TIRTransferPipelineChannel("weight", source_argument_indices=(1,), shared_workspace_indices=(0,),
                                            source_alignment_bytes=16),),
                capacity=capacity, consumer_shared_workspace_indices=(1,),
            ),
        )
        for tile_n, block_k, capacity in ((16, 1024, 4), (64, 512, 3), (32, 512, 4))
    )
