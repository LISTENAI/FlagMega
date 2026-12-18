# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Matmul implementation descriptors for the portable catalog."""

from flagmega.codegen.triton.catalogs.specification import _implementation
from flagmega.ir import tensor_type
from flagmega.ir.tir import TIRSharedWorkspaceDescriptor, TIRTransferPipelineChannel, TIRTransferPipelineContract


def _rms_glu_pipeline(fusion, block_k, capacity):
    tile_n = 16
    lhs_extent = 2048
    weight_shape = (capacity, block_k // 16, tile_n // 8, 2, 64)
    return _implementation(
        f"tir.dense_matmul_glu.{fusion}_tma_bk{block_k}_c{capacity}",
        "dense_matmul_glu",
        "packed_tensor_descriptor_smem_pipeline_gemv",
        {
            "block_k": block_k,
            "tile_n": tile_n,
            "num_stages": capacity + 1,
            "reduction_group": 128,
            "consumer_warps": 8,
            "worker_width": 32,
            "producer_warps": 1,
            "producer_registers": 24,
            "paired_weight_fields": True,
            "descriptor_kind": "table",
            "lhs_stage_extent": lhs_extent,
        },
        contract={
            "input_kind": "packed",
            "fusion": fusion,
            "packed_layout": "k_major_n8_k16",
            "requires_full_reduction_tiles": True,
            "requires_contiguous_local_tiles": True,
            "supports_masked_output_tiles": True,
            "required_local_reduction_extent": lhs_extent,
            "norm_math_modes": ("fast",),
        },
        requires=("tma", "warp_specialize"),
        facts={
            "host_tensor_descriptor": True,
            "host_tensor_descriptor_table": True,
            "transfer_pipeline": True,
            "complete_consumer_lhs_stage": True,
            "paired_weight_transfer": True,
        },
        shared_workspaces=(
            TIRSharedWorkspaceDescriptor("gate_stage", tensor_type("bfloat16", weight_shape), 128,
                                         matrix_compatible=True),
            TIRSharedWorkspaceDescriptor("up_stage", tensor_type("bfloat16", weight_shape), 128,
                                         matrix_compatible=True),
            TIRSharedWorkspaceDescriptor("lhs_stage", tensor_type("bfloat16", (1, lhs_extent)), 128,
                                         matrix_compatible=True),
        ),
        transfer_pipeline=TIRTransferPipelineContract(
            (TIRTransferPipelineChannel(
                "weight",
                source_argument_indices=(3, 4),
                shared_workspace_indices=(0, 1),
                source_alignment_bytes=16,
            ),),
            consumer_shared_workspace_indices=(2,),
            capacity=capacity,
        ),
    )


def rms_glu_pipelines():
    return tuple(
        _rms_glu_pipeline(fusion, block_k, capacity)
        for fusion in ("explicit_rms", "explicit_partial_rms")
        for block_k, capacity in ((512, 3), (512, 4), (1024, 2), (1024, 3))
    )


def glu_tile_implementations(rms_glu):
    return (
        *rms_glu,
        _implementation(
            "tir.dense_matmul_glu."
            "packed_tensor_descriptor_table_paired_smem_pipeline_inline_gemv",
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
                "descriptor_kind": "table",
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
                "host_tensor_descriptor_table": True,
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
        _implementation(
            "tir.dense_matmul_glu."
            "packed_tensor_descriptor_paired_smem_pipeline_full_lhs_gemv",
            "dense_matmul_glu",
            "packed_tensor_descriptor_smem_pipeline_gemv",
            {
                "block_k": 1024,
                "tile_n": 16,
                "num_stages": 4,
                "reduction_group": 32,
                "consumer_warps": 8,
                "worker_width": 32,
                "producer_warps": 1,
                "producer_registers": 24,
                "lhs_stage_extent": 2048,
                "paired_weight_fields": True,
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
                    shared_workspace_indices=(0, 1),
                    source_alignment_bytes=16,
                ), ),
                consumer_shared_workspace_indices=(2, ),
                capacity=2,
            ),
        ),
        _implementation(
            "tir.dense_matmul_glu.gemv_tn16",
            "dense_matmul_glu",
            "gemv",
            {"block_k": 128, "tile_n": 16},
            contract={"input_kind": "logical", "fusion": "none"},
            facts={"portable_triton": True},
        ),
        _implementation(
            "tir.dense_matmul_glu.gemv_tn32",
            "dense_matmul_glu",
            "gemv",
            {"block_k": 256, "tile_n": 32},
            contract={"input_kind": "logical", "fusion": "none"},
            facts={"portable_triton": True},
        ),
        _implementation(
            "tir.dense_matmul_glu.gemv_tn64",
            "dense_matmul_glu",
            "gemv",
            {"block_k": 128, "tile_n": 64},
            contract={"input_kind": "logical", "fusion": "none"},
            facts={"portable_triton": True},
        ),
        _implementation(
            "tir.dense_matmul_glu.packed_k_major_gemv_tn16",
            "dense_matmul_glu",
            "packed_k_major_gemv",
            {"block_k": 128, "tile_n": 16},
            contract={
                "input_kind": "packed",
                "fusion": "none",
                "packed_layout": "k_major_n8_k16",
            },
            facts={"portable_triton": True},
        ),
        _implementation(
            "tir.dense_matmul_glu.packed_k_major_gemv_tn32",
            "dense_matmul_glu",
            "packed_k_major_gemv",
            {"block_k": 256, "tile_n": 32},
            contract={
                "input_kind": "packed",
                "fusion": "none",
                "packed_layout": "k_major_n8_k16",
            },
            facts={"portable_triton": True},
        ),
        _implementation(
            "tir.dense_matmul_glu.packed_k_major_gemv_tn64",
            "dense_matmul_glu",
            "packed_k_major_gemv",
            {"block_k": 128, "tile_n": 64, "compute_num_warps": 16},
            contract={
                "input_kind": "packed",
                "fusion": "none",
                "packed_layout": "k_major_n8_k16",
            },
            facts={"portable_triton": True},
        ),
        _implementation(
            "tir.dense_matmul_glu.packed_k_major_gemv_tn128",
            "dense_matmul_glu",
            "packed_k_major_gemv",
            {"block_k": 128, "tile_n": 128},
            contract={
                "input_kind": "packed",
                "fusion": "none",
                "packed_layout": "k_major_n8_k16",
            },
            facts={"portable_triton": True},
        ),
        _implementation(
            "tir.dense_matmul_glu.packed_k_major_gemv_tn256",
            "dense_matmul_glu",
            "packed_k_major_gemv",
            {"block_k": 128, "tile_n": 256},
            contract={
                "input_kind": "packed",
                "fusion": "none",
                "packed_layout": "k_major_n8_k16",
            },
            facts={"portable_triton": True},
        ),
    )
