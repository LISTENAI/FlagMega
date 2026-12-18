# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compatibility exports for the split implementation."""

from flagmega.passes.distributed.providers.attention import _PACKED_QKV_OBJECTIVE as _PACKED_QKV_OBJECTIVE
from flagmega.passes.distributed.providers.attention import EmbeddingCandidateProvider as EmbeddingCandidateProvider
from flagmega.passes.distributed.providers.attention import (
    PackedQKVParallelLinearCandidateProvider as PackedQKVParallelLinearCandidateProvider,
)
from flagmega.passes.distributed.providers.attention import (
    PackedQKVParallelLinearCombineCandidateProvider as PackedQKVParallelLinearCombineCandidateProvider,
)
from flagmega.passes.distributed.providers.attention import (
    _have_coupled_qkv_output_policies as _have_coupled_qkv_output_policies,
)
from flagmega.passes.distributed.providers.attention import _packed_qkv_combine_cost as _packed_qkv_combine_cost
from flagmega.passes.distributed.providers.attention import _packed_qkv_local_shape_cost as _packed_qkv_local_shape_cost
from flagmega.passes.distributed.providers.attention import (
    _packed_qkv_materialized_type as _packed_qkv_materialized_type,
)
from flagmega.passes.distributed.providers.attention import _qkv_tail_types as _qkv_tail_types
from flagmega.passes.distributed.providers.attention import _same_tuple_tensors as _same_tuple_tensors
from flagmega.passes.distributed.providers.attention import _target_qkv_cost as _target_qkv_cost
from flagmega.passes.distributed.providers.core import _axis_divides as _axis_divides
from flagmega.passes.distributed.providers.core import _can_split as _can_split
from flagmega.passes.distributed.providers.core import _candidate_id as _candidate_id
from flagmega.passes.distributed.providers.core import _cost_candidate as _cost_candidate
from flagmega.passes.distributed.providers.core import _ir_type_bytes as _ir_type_bytes
from flagmega.passes.distributed.providers.core import _matmul_work as _matmul_work
from flagmega.passes.distributed.providers.core import _mesh_axis_combinations as _mesh_axis_combinations
from flagmega.passes.distributed.providers.core import _replicated as _replicated
from flagmega.passes.distributed.providers.core import _shard_count as _shard_count
from flagmega.passes.distributed.providers.core import _tensor_bytes as _tensor_bytes
from flagmega.passes.distributed.providers.elementwise import BinaryCandidateProvider as BinaryCandidateProvider
from flagmega.passes.distributed.providers.elementwise import BroadcastCandidateProvider as BroadcastCandidateProvider
from flagmega.passes.distributed.providers.matmul import MatMulCandidateProvider as MatMulCandidateProvider
from flagmega.passes.distributed.providers.matmul import MatMulGluCandidateProvider as MatMulGluCandidateProvider
from flagmega.passes.distributed.providers.matmul import (
    _is_scale_group_aligned_reduction as _is_scale_group_aligned_reduction,
)
from flagmega.passes.distributed.providers.moe import (
    GatedBlockScaledMatMulCandidateProvider as GatedBlockScaledMatMulCandidateProvider,
)
from flagmega.passes.distributed.providers.moe import (
    PartitionedSparseExpertsDownCandidateProvider as PartitionedSparseExpertsDownCandidateProvider,
)
from flagmega.passes.distributed.providers.moe import RoutedBankDownCandidateProvider as RoutedBankDownCandidateProvider
from flagmega.passes.distributed.providers.moe import (
    RoutedBankGateUpCandidateProvider as RoutedBankGateUpCandidateProvider,
)
from flagmega.passes.distributed.providers.moe import (
    SparseExpertsCombineCandidateProvider as SparseExpertsCombineCandidateProvider,
)
from flagmega.passes.distributed.providers.moe import (
    SparseExpertsDispatchCandidateProvider as SparseExpertsDispatchCandidateProvider,
)
from flagmega.passes.distributed.providers.moe import (
    SparseExpertsDownCandidateProvider as SparseExpertsDownCandidateProvider,
)
from flagmega.passes.distributed.providers.moe import (
    SparseExpertsGateUpCandidateProvider as SparseExpertsGateUpCandidateProvider,
)
from flagmega.passes.distributed.providers.norm import AddNormStatsCandidateProvider as AddNormStatsCandidateProvider
from flagmega.passes.distributed.providers.norm import BindNormStatsCandidateProvider as BindNormStatsCandidateProvider
from flagmega.passes.distributed.providers.norm import (
    GatedNormApplyCandidateProvider as GatedNormApplyCandidateProvider,
)
from flagmega.passes.distributed.providers.norm import NormApplyCandidateProvider as NormApplyCandidateProvider
from flagmega.passes.distributed.providers.norm import NormStatsCandidateProvider as NormStatsCandidateProvider
from flagmega.passes.distributed.providers.recurrent import (
    GdnConvolutionCandidateProvider as GdnConvolutionCandidateProvider,
)
from flagmega.passes.distributed.providers.recurrent import (
    GdnRecurrentCandidateProvider as GdnRecurrentCandidateProvider,
)
from flagmega.passes.distributed.providers.recurrent import (
    _gdn_direct_partial_candidates as _gdn_direct_partial_candidates,
)
from flagmega.passes.distributed.providers.recurrent import _gdn_ragged_split_types as _gdn_ragged_split_types

__all__ = [
    "BinaryCandidateProvider",
    "BroadcastCandidateProvider",
    "EmbeddingCandidateProvider",
    "GdnConvolutionCandidateProvider",
    "GdnRecurrentCandidateProvider",
    "MatMulCandidateProvider",
    "MatMulGluCandidateProvider",
]
