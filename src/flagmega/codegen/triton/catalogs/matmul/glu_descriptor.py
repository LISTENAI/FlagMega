# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Dense GLU implementations with staged tensor descriptors."""

from flagmega.codegen.triton.catalogs.specification import _implementation
from flagmega.ir import tensor_type
from flagmega.ir.tir import TIRSharedWorkspaceDescriptor, TIRTransferPipelineChannel, TIRTransferPipelineContract


def glu_descriptor_implementations():
    return (
        _implementation(
            "tir.dense_matmul_glu."
            "packed_tensor_descriptor_smem_pipeline_full_lhs_gemv",
            "dense_matmul_glu",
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
                "lhs_stage_extent": 2048,
            },
            contract={
                "input_kind": "packed",
                "fusion": "none",
                "packed_layout": "k_major_n8_k16",
                "requires_full_reduction_tiles": True,
                "requires_contiguous_local_tiles": True,
                "supports_masked_output_tiles": True,
                "required_local_reduction_extent": 2048,
            },
            requires=("tma", "warp_specialize"),
            facts={
                "host_tensor_descriptor": True,
                "transfer_pipeline": True,
                "complete_consumer_lhs_stage": True,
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
                    tensor_type("bfloat16", (1, 2048)),
                    128,
                    matrix_compatible=True,
                ),
            ),
            transfer_pipeline=TIRTransferPipelineContract(
                (TIRTransferPipelineChannel(
                    "weight",
                    source_argument_indices=(1, 2),
                    shared_workspace_indices=(0, ),
                    source_alignment_bytes=16,
                ), ),
                consumer_shared_workspace_indices=(1, ),
                capacity=4,
            ),
        ),
        _implementation(
            "tir.dense_matmul_glu."
            "packed_tensor_descriptor_smem_pipeline_full_lhs_inline_gemv",
            "dense_matmul_glu",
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
                "lhs_stage_extent": 2048,
            },
            contract={
                "input_kind": "packed",
                "fusion": "none",
                "packed_layout": "k_major_n8_k16",
                "requires_full_reduction_tiles": True,
                "requires_contiguous_local_tiles": True,
                "supports_masked_output_tiles": True,
                "required_local_reduction_extent": 2048,
            },
            requires=("tma", "warp_specialize"),
            facts={
                "host_tensor_descriptor": True,
                "transfer_pipeline": True,
                "complete_consumer_lhs_stage": True,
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
                    tensor_type("bfloat16", (1, 2048)),
                    128,
                    matrix_compatible=True,
                ),
            ),
            transfer_pipeline=TIRTransferPipelineContract(
                (TIRTransferPipelineChannel(
                    "weight",
                    source_argument_indices=(1, 2),
                    shared_workspace_indices=(0, ),
                    source_alignment_bytes=16,
                ), ),
                consumer_shared_workspace_indices=(1, ),
                capacity=4,
            ),
        ),
        _implementation(
            "tir.dense_matmul_glu.packed_tensor_descriptor_smem_pipeline_gemv",
            "dense_matmul_glu",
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
                "fusion": "none",
                "packed_layout": "k_major_n8_k16",
                "requires_full_reduction_tiles": True,
                "requires_contiguous_local_tiles": True,
                "supports_masked_output_tiles": True,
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
                    source_argument_indices=(1, 2),
                    shared_workspace_indices=(0, ),
                    source_alignment_bytes=16,
                ), ),
                capacity=4,
            ),
        ),
        _implementation(
            "tir.dense_matmul_glu."
            "packed_tensor_descriptor_smem_pipeline_inline_gemv",
            "dense_matmul_glu",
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
                "fusion": "none",
                "packed_layout": "k_major_n8_k16",
                "requires_full_reduction_tiles": True,
                "requires_contiguous_local_tiles": True,
                "supports_masked_output_tiles": True,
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
                    source_argument_indices=(1, 2),
                    shared_workspace_indices=(0, ),
                    source_alignment_bytes=16,
                ), ),
                capacity=4,
            ),
        ),
        _implementation(
            "tir.dense_matmul_glu."
            "packed_tensor_descriptor_paired_smem_pipeline_inline_gemv",
            "dense_matmul_glu",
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
                "paired_weight_fields": True,
            },
            contract={
                "input_kind": "packed",
                "fusion": "none",
                "packed_layout": "k_major_n8_k16",
                "requires_full_reduction_tiles": True,
                "requires_contiguous_local_tiles": True,
                "supports_masked_output_tiles": True,
            },
            requires=("tma", "warp_specialize"),
            facts={
                "host_tensor_descriptor": True,
                "transfer_pipeline": True,
                "paired_weight_transfer": True,
            },
            shared_workspaces=(
                TIRSharedWorkspaceDescriptor(
                    "gate_stage",
                    tensor_type("bfloat16", (2, 64, 2, 2, 64)),
                    128,
                    matrix_compatible=True,
                ),
                TIRSharedWorkspaceDescriptor(
                    "up_stage",
                    tensor_type("bfloat16", (2, 64, 2, 2, 64)),
                    128,
                    matrix_compatible=True,
                ),
            ),
            transfer_pipeline=TIRTransferPipelineContract(
                (TIRTransferPipelineChannel(
                    "weight",
                    source_argument_indices=(1, 2),
                    shared_workspace_indices=(0, 1),
                    source_alignment_bytes=16,
                ), ),
                capacity=2,
            ),
        ),
    )
