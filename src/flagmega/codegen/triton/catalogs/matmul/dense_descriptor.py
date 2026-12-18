# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Packed dense implementations with descriptor-backed transfer pipelines."""

from flagmega.codegen.triton.catalogs.specification import _implementation
from flagmega.ir import tensor_type
from flagmega.ir.tir import TIRSharedWorkspaceDescriptor, TIRTransferPipelineChannel, TIRTransferPipelineContract


def dense_descriptor_implementations():
    return (
        _implementation(
            "tir.dense_matmul.packed_tensor_descriptor_smem_pipeline_gemv",
            "dense_matmul",
            "packed_tensor_descriptor_smem_pipeline_gemv",
            {
                "block_k": 1024,
                "tile_n": 16,
                "num_stages": 3,
                "reduction_group": 32,
                "consumer_warps": 8,
                "worker_width": 32,
                "producer_warps": 1,
                "producer_registers": 24,
            },
            contract={
                "input_kind": "packed",
                "epilogue": "none",
                "vectorization_kind": "output_axis",
                "distribution_kind": "canonical",
                "packed_layout": "k_major_n8_k16",
                "requires_full_reduction_tiles": True,
                "requires_contiguous_local_tiles": True,
            },
            requires=("tma", "warp_specialize"),
            facts={
                "host_tensor_descriptor": True,
                "transfer_pipeline": True,
            },
            shared_workspaces=(TIRSharedWorkspaceDescriptor(
                "weight_stage",
                tensor_type("bfloat16", (4, 64, 2, 2, 64)),
                128,
                matrix_compatible=True,
            ), ),
            transfer_pipeline=TIRTransferPipelineContract(
                (TIRTransferPipelineChannel(
                    "weight",
                    source_argument_indices=(1, ),
                    shared_workspace_indices=(0, ),
                    source_alignment_bytes=16,
                ), ),
                capacity=4,
            ),
        ),
        _implementation(
            "tir.dense_matmul."
            "packed_tensor_descriptor_table_smem_pipeline_gemv",
            "dense_matmul",
            "packed_tensor_descriptor_smem_pipeline_gemv",
            {
                "block_k": 1024,
                "tile_n": 16,
                "num_stages": 3,
                "reduction_group": 32,
                "consumer_warps": 8,
                "worker_width": 32,
                "producer_warps": 1,
                "producer_registers": 24,
                "descriptor_kind": "table",
            },
            contract={
                "input_kind": "packed",
                "epilogue": "none",
                "vectorization_kind": "output_axis",
                "distribution_kind": "canonical",
                "packed_layout": "k_major_n8_k16",
                "requires_full_reduction_tiles": True,
                "requires_affine_local_tiles": True,
            },
            requires=("tma", "warp_specialize"),
            facts={
                "host_tensor_descriptor": True,
                "host_tensor_descriptor_table": True,
                "transfer_pipeline": True,
            },
            shared_workspaces=(TIRSharedWorkspaceDescriptor(
                "weight_stage",
                tensor_type("bfloat16", (4, 64, 2, 2, 64)),
                128,
                matrix_compatible=True,
            ), ),
            transfer_pipeline=TIRTransferPipelineContract(
                (TIRTransferPipelineChannel(
                    "weight",
                    source_argument_indices=(1, ),
                    shared_workspace_indices=(0, ),
                    source_alignment_bytes=16,
                ), ),
                capacity=4,
            ),
        ),
        _implementation(
            "tir.dense_matmul."
            "packed_tensor_descriptor_table_smem_pipeline_gemv_tn64_bk512",
            "dense_matmul",
            "packed_tensor_descriptor_smem_pipeline_gemv",
            {
                "block_k": 512,
                "tile_n": 64,
                "num_stages": 3,
                "reduction_group": 32,
                "consumer_warps": 8,
                "worker_width": 32,
                "producer_warps": 1,
                "producer_registers": 24,
                "descriptor_kind": "table",
            },
            contract={
                "input_kind": "packed",
                "epilogue": "none",
                "vectorization_kind": "output_axis",
                "distribution_kind": "canonical",
                "packed_layout": "k_major_n8_k16",
                "requires_full_reduction_tiles": True,
                "requires_affine_local_tiles": True,
                "supports_masked_output_tiles": True,
            },
            requires=("tma", "warp_specialize"),
            facts={
                "host_tensor_descriptor": True,
                "host_tensor_descriptor_table": True,
                "transfer_pipeline": True,
            },
            shared_workspaces=(TIRSharedWorkspaceDescriptor(
                "weight_stage",
                tensor_type("bfloat16", (2, 32, 8, 2, 64)),
                128,
                matrix_compatible=True,
            ), ),
            transfer_pipeline=TIRTransferPipelineContract(
                (TIRTransferPipelineChannel(
                    "weight",
                    source_argument_indices=(1, ),
                    shared_workspace_indices=(0, ),
                    source_alignment_bytes=16,
                ), ),
                capacity=2,
            ),
        ),
        _implementation(
            "tir.dense_matmul.packed_tensor_descriptor_smem_pipeline_gemv_norm_stats",
            "dense_matmul",
            "packed_tensor_descriptor_smem_pipeline_gemv_norm_stats",
            {
                "block_k": 1024,
                "tile_n": 16,
                "num_stages": 3,
                "reduction_group": 128,
                "reduction_unroll": 4,
                "consumer_warps": 8,
                "worker_width": 32,
                "producer_warps": 1,
                "producer_registers": 24,
            },
            contract={
                "input_kind": "packed",
                "epilogue": "residual_norm_stats",
                "vectorization_kind": "output_axis",
                "distribution_kind": "canonical",
                "packed_layout": "k_major_n8_k16",
                "requires_full_reduction_tiles": True,
                "requires_contiguous_local_tiles": True,
                "statistics_kind": "owner_partial",
            },
            requires=("tma", "warp_specialize"),
            facts={
                "host_tensor_descriptor": True,
                "transfer_pipeline": True,
                "owner_local_stats": True,
                "internal_grid_barriers": 0,
            },
            shared_workspaces=(
                TIRSharedWorkspaceDescriptor(
                    "weight_stage",
                    # Compiler loop stages and logical pipe capacity are
                    # independent schedule choices. The four-slot profile is
                    # retained; TLE also supports non-power-of-two capacities.
                    tensor_type("bfloat16", (4, 64, 2, 2, 64)),
                    128,
                    matrix_compatible=True,
                ), ),
            transfer_pipeline=TIRTransferPipelineContract(
                (TIRTransferPipelineChannel(
                    "weight",
                    source_argument_indices=(1, ),
                    shared_workspace_indices=(0, ),
                    source_alignment_bytes=16,
                ), ),
                capacity=4,
            ),
        ),
        _implementation(
            "tir.dense_matmul."
            "packed_tensor_descriptor_table_smem_pipeline_gemv_norm_stats",
            "dense_matmul",
            "packed_tensor_descriptor_smem_pipeline_gemv_norm_stats",
            {
                "block_k": 1024,
                "tile_n": 16,
                "num_stages": 3,
                "reduction_group": 128,
                "reduction_unroll": 4,
                "consumer_warps": 8,
                "worker_width": 32,
                "producer_warps": 1,
                "producer_registers": 24,
                "descriptor_kind": "table",
            },
            contract={
                "input_kind": "packed",
                "epilogue": "residual_norm_stats",
                "vectorization_kind": "output_axis",
                "distribution_kind": "canonical",
                "packed_layout": "k_major_n8_k16",
                "requires_full_reduction_tiles": True,
                "requires_affine_local_tiles": True,
                "statistics_kind": "owner_partial",
            },
            requires=("tma", "warp_specialize"),
            facts={
                "host_tensor_descriptor": True,
                "host_tensor_descriptor_table": True,
                "transfer_pipeline": True,
                "owner_local_stats": True,
                "internal_grid_barriers": 0,
            },
            shared_workspaces=(TIRSharedWorkspaceDescriptor(
                "weight_stage",
                tensor_type("bfloat16", (4, 64, 2, 2, 64)),
                128,
                matrix_compatible=True,
            ), ),
            transfer_pipeline=TIRTransferPipelineContract(
                (TIRTransferPipelineChannel(
                    "weight",
                    source_argument_indices=(1, ),
                    shared_workspace_indices=(0, ),
                    source_alignment_bytes=16,
                ), ),
                capacity=4,
            ),
        ),
        _implementation(
            "tir.dense_matmul."
            "packed_tensor_descriptor_table_smem_pipeline_gemv_norm_stats_lhs8192",
            "dense_matmul",
            "packed_tensor_descriptor_smem_pipeline_gemv_norm_stats",
            {
                "block_k": 1024,
                "tile_n": 16,
                "num_stages": 3,
                "reduction_group": 128,
                "reduction_unroll": 4,
                "consumer_warps": 8,
                "worker_width": 32,
                "producer_warps": 1,
                "producer_registers": 24,
                "descriptor_kind": "table",
                "lhs_stage_extent": 8192,
                "lhs_copy_tile": 1024,
            },
            contract={
                "input_kind": "packed",
                "epilogue": "residual_norm_stats",
                "vectorization_kind": "output_axis",
                "distribution_kind": "canonical",
                "packed_layout": "k_major_n8_k16",
                "requires_full_reduction_tiles": True,
                "requires_affine_local_tiles": True,
                "statistics_kind": "owner_partial",
            },
            requires=("tma", "warp_specialize"),
            facts={
                "host_tensor_descriptor": True,
                "host_tensor_descriptor_table": True,
                "transfer_pipeline": True,
                "owner_local_stats": True,
                "internal_grid_barriers": 0,
                "stages_local_lhs": True,
            },
            shared_workspaces=(
                TIRSharedWorkspaceDescriptor(
                    "weight_stage",
                    tensor_type("bfloat16", (4, 64, 2, 2, 64)),
                    128,
                    matrix_compatible=True,
                ),
                TIRSharedWorkspaceDescriptor(
                    "lhs_stage",
                    tensor_type("bfloat16", (1, 8192)),
                    128,
                    matrix_compatible=True,
                ),
            ),
            transfer_pipeline=TIRTransferPipelineContract(
                (TIRTransferPipelineChannel(
                    "weight",
                    source_argument_indices=(1, ),
                    shared_workspace_indices=(0, ),
                    source_alignment_bytes=16,
                ), ),
                capacity=4,
                consumer_shared_workspace_indices=(1, ),
            ),
        ),
    )
