# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Target-independent FTT representation operations."""

from flagmega.dialects.ftt.ops.add_norm_stats import AddNormStats, can_materialize_sum_partial
from flagmega.dialects.ftt.ops.gather_reduce_add_norm_apply import GatherReduceAddNormApply
from flagmega.dialects.ftt.ops.gather_reduce_norm_apply import GatherReduceNormApply
from flagmega.dialects.ftt.ops.gather_reduce_qkv_rope_with_cache import GatherReduceQKVRoPEWithCache
from flagmega.dialects.ftt.ops.matmul_norm_stats import MatMulNormStats
from flagmega.dialects.ftt.ops.packed_matmul import PackedMatMul
from flagmega.dialects.ftt.ops.packed_projection_argmax import PackedProjectionArgmax
from flagmega.dialects.ftt.ops.packed_qkv_cache_front import PackedQKVCacheFront
from flagmega.dialects.ftt.ops.packed_qkv_parallel_linear import PackedQKVParallelLinear
from flagmega.dialects.ftt.ops.packed_qkv_parallel_linear_combine import (
    PackedQKVParallelLinearCombine,
    can_materialize_packed_qkv,
)
from flagmega.dialects.ftt.ops.paged_attention_combine import PagedAttentionCombine
from flagmega.dialects.ftt.ops.paged_attention_gated_combine import PagedAttentionGatedCombine
from flagmega.dialects.ftt.ops.paged_attention_partial import PagedAttentionPartial
from flagmega.dialects.ftt.ops.paged_attention_split import PagedAttentionSplit
from flagmega.dialects.ftt.ops.partial_rms_packed_dense_matmul_glu import PartialRmsPackedDenseMatMulGlu
from flagmega.dialects.ftt.ops.rms_packed_dense_matmul_glu import RmsPackedDenseMatMulGlu
from flagmega.dialects.ftt.ops.sparse_experts import DispatchedExpertsGateUp, SparseExpertsDownCombine
from flagmega.dialects.ftt.ops.split_k_dense_glu import SplitKDenseGluEpilogue, SplitKDenseGluProjection
from flagmega.dialects.ftt.ops.vectorized_add_norm_stats import VectorizedAddNormStats
from flagmega.dialects.ftt.ops.vectorized_cast import VectorizedCast
from flagmega.dialects.ftt.ops.vectorized_rope import VectorizedRoPE

__all__ = [
    "SplitKDenseGluProjection",
    "SplitKDenseGluEpilogue",
    "RmsPackedDenseMatMulGlu",
    "PartialRmsPackedDenseMatMulGlu",
    "DispatchedExpertsGateUp",
    "SparseExpertsDownCombine",
    "GatherReduceAddNormApply",
    "GatherReduceNormApply",
    "GatherReduceQKVRoPEWithCache",
    "AddNormStats",
    "MatMulNormStats",
    "PackedMatMul",
    "PackedQKVCacheFront",
    "PackedProjectionArgmax",
    "PackedQKVParallelLinear",
    "PackedQKVParallelLinearCombine",
    "PagedAttentionCombine",
    "PagedAttentionGatedCombine",
    "PagedAttentionPartial",
    "PagedAttentionSplit",
    "VectorizedCast",
    "VectorizedAddNormStats",
    "VectorizedRoPE",
    "can_materialize_sum_partial",
    "can_materialize_packed_qkv",
]
