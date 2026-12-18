# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Logical dense GEMV, MMA and split-K implementations."""

from flagmega.codegen.triton.catalogs.specification import _implementation
from flagmega.ir import tensor_type
from flagmega.ir.tir import (
    TIRAuxiliaryConsumerContract,
    TIRSharedWorkspaceDescriptor,
    TIRTransferPipelineChannel,
    TIRTransferPipelineContract,
)


def dense_logical_implementations():
    return (
        _implementation(
            "tir.dense_matmul.scalar_gemv",
            "dense_matmul",
            "gemv",
            {"block_k": 128, "tile_n": 1},
            contract={
                "supports_local_row_loop": True,
                "input_kind": "logical",
                "epilogue": "none",
                "vectorization_kind": "scalar",
                "distribution_kind": "canonical",
            },
            facts={"portable_triton": True},
        ),
        _implementation(
            "tir.dense_matmul.gemv",
            "dense_matmul",
            "gemv",
            {"block_k": 128, "tile_n": 16},
            contract={
                "supports_local_row_loop": True,
                "input_kind": "logical",
                "epilogue": "none",
                "vectorization_kind": "output_axis",
                "distribution_kind": "canonical",
            },
            facts={"portable_triton": True},
        ),
        _implementation(
            "tir.dense_matmul.tensor_descriptor_gemv",
            "dense_matmul",
            "tensor_descriptor_gemv",
            {"block_k": 128, "tile_n": 16},
            contract={
                "supports_local_row_loop": True,
                "input_kind": "logical",
                "epilogue": "none",
                "vectorization_kind": "output_axis",
                "distribution_kind": "canonical",
                "requires_full_reduction_tiles": True,
                "requires_contiguous_local_tiles": True,
            },
            requires=("tma", ),
            facts={"host_tensor_descriptor": True},
        ),
        _implementation(
            "tir.dense_matmul.tensor_descriptor_smem_pipeline_gemv",
            "dense_matmul",
            "tensor_descriptor_smem_pipeline_gemv",
            {
                "block_k": 128,
                "tile_n": 16,
                "num_stages": 2,
                "producer_warps": 1,
                "producer_registers": 32,
            },
            contract={
                "input_kind": "logical",
                "epilogue": "none",
                "vectorization_kind": "output_axis",
                "distribution_kind": "canonical",
                "transpose_b": True,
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
                tensor_type("bfloat16", (2, 16, 128)),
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
            "tir.dense_matmul.tensor_descriptor_smem_pipeline_aux_gemv",
            "dense_matmul",
            "tensor_descriptor_smem_pipeline_aux_gemv",
            {
                "block_k": 128,
                "tile_n": 16,
                "num_stages": 2,
                "producer_warps": 1,
                "producer_registers": 32,
                "auxiliary_consumer_warps": 4,
                "auxiliary_consumer_registers": 160,
            },
            contract={
                "input_kind": "logical",
                "epilogue": "none",
                "vectorization_kind": "output_axis",
                "distribution_kind": "canonical",
                "transpose_b": True,
                "requires_full_reduction_tiles": True,
                "requires_contiguous_local_tiles": True,
            },
            requires=("tma", "warp_specialize"),
            facts={
                "host_tensor_descriptor": True,
                "transfer_pipeline": True,
                "auxiliary_consumer": True,
            },
            shared_workspaces=(TIRSharedWorkspaceDescriptor(
                "weight_stage",
                tensor_type("bfloat16", (2, 16, 128)),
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
                auxiliary_consumer=TIRAuxiliaryConsumerContract(channel_indices=(0, ), ),
                capacity=2,
            ),
        ),
        _implementation(
            "tir.dense_matmul.split_k_gemv",
            "dense_matmul",
            "split_k_gemv",
            {
                "block_k": 1024,
                "split_k_block_k": 64,
                "tile_n": 16,
            },
            contract={
                "supports_local_row_loop": True,
                "input_kind": "logical",
                "epilogue": "none",
                "vectorization_kind": "output_axis",
                "distribution_kind": "reduction_split",
                "requires_full_reduction_tiles": True,
            },
            facts={
                "chip_visible_partial_owners": True,
                "portable_triton": True,
            },
        ),
        _implementation(
            "tir.dense_matmul.split_k_packed_k_major_gemv",
            "dense_matmul",
            "split_k_packed_k_major_gemv",
            {
                "block_k": 1024,
                "split_k_block_k": 64,
                "tile_n": 16,
            },
            contract={
                "supports_local_row_loop": True,
                "input_kind": "packed",
                "epilogue": "none",
                "packed_layout": "k_major_n8_k16",
                "vectorization_kind": "output_axis",
                "distribution_kind": "reduction_split",
                "supports_masked_tiles": True,
            },
            facts={
                "chip_visible_partial_owners": True,
                "portable_triton": True,
            },
        ),
        _implementation(
            "tir.dense_matmul.split_k_n_packed_k_major_gemv",
            "dense_matmul",
            "split_k_n_packed_k_major_gemv",
            {
                "block_k": 256,
                "split_k_block_k": 64,
                "tile_n": 16,
            },
            contract={
                "supports_local_row_loop": True,
                "input_kind": "packed",
                "epilogue": "none",
                "packed_layout": "k_major_n8_k16",
                "vectorization_kind": "output_axis",
                "distribution_kind": "output_reduction_split",
                "supports_masked_tiles": True,
            },
            facts={
                "chip_visible_partial_owners": True,
                "portable_triton": True,
            },
        ),
        _implementation(
            "tir.dense_matmul.mma",
            "dense_matmul",
            "mma",
            {"block_k": 32, "tile_n": 128},
            contract={
                "supports_local_row_loop": False,
                "supports_local_row_tile": True,
                "input_kind": "logical",
                "epilogue": "none",
                "vectorization_kind": "output_axis",
                "distribution_kind": "canonical",
            },
            requires=("wmma", ),
            facts={"portable_triton": True},
        ),
        _implementation(
            "tir.dense_matmul.mma_scalar",
            "dense_matmul",
            "mma",
            {"block_k": 32, "tile_n": 128},
            contract={
                "supports_local_row_loop": False,
                "supports_local_row_tile": True,
                "input_kind": "logical",
                "epilogue": "none",
                "vectorization_kind": "scalar",
                "distribution_kind": "canonical",
            },
            requires=("wmma", ),
            facts={"portable_triton": True},
        ),
    )
