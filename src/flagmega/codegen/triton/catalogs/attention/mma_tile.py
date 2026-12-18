# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Attention implementation descriptors for the portable catalog."""

from flagmega.codegen.triton.catalogs.specification import _implementation
from flagmega.ir import tensor_type
from flagmega.ir.tir import TIRSharedWorkspaceDescriptor, TIRTransferPipelineChannel, TIRTransferPipelineContract


def mma_tile_implementations():
    return (
        *(_implementation(
            f"tir.paged_attention_partial.mma_tma_smem_pipeline{suffix}",
            "paged_attention_partial",
            "mma_tma_smem_pipeline",
            {
                "block_m": 1,
                "block_n": block_n,
                "block_k": head_dim,
                "num_stages": 2,
                "consumer_warps": 8,
                "worker_width": 32,
                "producer_warps": 1,
                "producer_registers": 24,
            },
            contract={
                "mode": "decode",
                "required_query_dtype": "bfloat16",
                "required_cache_dtype": "bfloat16",
                "required_query_lanes": (8, ),
                "required_cache_lanes": (8, ),
                "required_local_query_tokens": 1,
                # The m16n8k16 tile carries the whole GQA group, so any
                # owner-local head count that is a whole sub-block of one KV
                # group is served by this implementation's single KV stream.
                "requires_local_query_heads_within_one_kv_group": True,
                "required_scalar_head_dim": head_dim,
            },
            requires=("tma", "warp_specialize", "mma_v3"),
            facts={
                "host_tensor_descriptor": True,
                "transfer_pipeline": True,
                "matrix_primitive": "m16n8k16.bf16",
            },
            shared_workspaces=(
                TIRSharedWorkspaceDescriptor(
                    "key_stage",
                    tensor_type("bfloat16", (2, 1, 1, block_n, 1, head_dim)),
                    128,
                    matrix_compatible=True,
                ),
                TIRSharedWorkspaceDescriptor(
                    "value_stage",
                    tensor_type("bfloat16", (2, 1, 1, block_n, 1, head_dim)),
                    128,
                    matrix_compatible=True,
                ),
            ),
            transfer_pipeline=TIRTransferPipelineContract(
                (
                    TIRTransferPipelineChannel(
                        "key",
                        source_argument_indices=(1, ),
                        shared_workspace_indices=(0, ),
                        source_alignment_bytes=16,
                        source_field_path=("kv_caches",),
                    ),
                    TIRTransferPipelineChannel(
                        "value",
                        source_argument_indices=(1, ),
                        shared_workspace_indices=(1, ),
                        source_alignment_bytes=16,
                        source_field_path=("kv_caches",),
                    ),
                ),
                capacity=2,
            ),
        ) for suffix, head_dim, block_n in (("", 128, 64), ("_d64", 64, 32))),
    )
