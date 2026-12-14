# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""AutoDistributed public pass namespace."""

from flagmega.passes.auto_distributed.auto_distributed import AutoDistributedPass
from flagmega.passes.auto_distributed.candidates import (
    DistributedCandidate,
    DistributedCandidateContext,
    DistributedCandidateProvider,
    DistributedCandidateProviderRegistry,
    DistributedCandidateTuple,
    DistributedCandidateProviderBase,
)
from flagmega.passes.auto_distributed.materializer import DistributedMaterializer
from flagmega.passes.auto_distributed.packed_matmul_provider import PackedMatMulCandidateProvider
from flagmega.passes.auto_distributed.inference_providers import (
    TypeInferenceCandidateProvider,
)
from flagmega.passes.auto_distributed.norm_providers import (
    BindNormStatsCandidateProvider,
    AddNormStatsCandidateProvider,
    GatedNormApplyCandidateProvider,
    NormApplyCandidateProvider,
    NormStatsCandidateProvider,
)
from flagmega.passes.auto_distributed.operation_cost import (
    DistributedOperationCostModel,
)
from flagmega.passes.auto_distributed.paged_attention_providers import (
    PagedAttentionCombineCandidateProvider,
    PagedAttentionPartialCandidateProvider,
)
from flagmega.passes.auto_distributed.reshard import (
    DistributedReshardPlan,
    DistributedReshardPlanner,
    can_box,
    reshard_plan_cost,
    reshard_step_cost,
)
from flagmega.passes.auto_distributed.reshard_decomposition import (
    get_partial_reduce_scatter_intermediates,
)
from flagmega.passes.auto_distributed.reshard_cost import (
    DistributedReshardCostModel,
)
from flagmega.passes.auto_distributed.realization import (
    CanonicalStorageReshardRealizationPolicy,
    DistributedReshardRealization,
    DistributedReshardRealizationContext,
    DistributedReshardRealizationPolicy,
    DistributedReshardSourceKind,
    DistributedReshardUsageKind,
    FttDistributedReshardRealizationPolicy,
    PyFttDistributedReshardRealizationPolicy,
)
from flagmega.passes.auto_distributed.qkv_rope_with_cache_provider import (
    QKVRoPEWithCacheCandidateProvider,
)
from flagmega.passes.auto_distributed.search import (
    CandidateBucket,
    ReshardSite,
    SearchGraph,
    SearchResult,
    build_search_graph,
    function_boundary_id,
    graph_dot,
    solve_search_graph,
)
from flagmega.passes.auto_distributed.policy import FttDistributionPolicy, lower_vectorization_contracts

__all__ = [
    "PackedMatMulCandidateProvider",
    "AutoDistributedPass",
    "BindNormStatsCandidateProvider",
    "AddNormStatsCandidateProvider",
    "CandidateBucket",
    "CanonicalStorageReshardRealizationPolicy",
    "ReshardSite",
    "DistributedCandidate",
    "DistributedCandidateContext",
    "DistributedCandidateProvider",
    "DistributedCandidateProviderRegistry",
    "DistributedCandidateTuple",
    "DistributedCandidateProviderBase",
    "DistributedMaterializer",
    "DistributedOperationCostModel",
    "TypeInferenceCandidateProvider",
    "FttDistributionPolicy",
    "GatedNormApplyCandidateProvider",
    "NormApplyCandidateProvider",
    "NormStatsCandidateProvider",
    "PagedAttentionCombineCandidateProvider",
    "PagedAttentionPartialCandidateProvider",
    "DistributedReshardPlan",
    "DistributedReshardPlanner",
    "DistributedReshardCostModel",
    "DistributedReshardRealization",
    "DistributedReshardRealizationContext",
    "DistributedReshardRealizationPolicy",
    "DistributedReshardSourceKind",
    "DistributedReshardUsageKind",
    "FttDistributedReshardRealizationPolicy",
    "PyFttDistributedReshardRealizationPolicy",
    "QKVRoPEWithCacheCandidateProvider",
    "SearchGraph",
    "SearchResult",
    "build_search_graph",
    "can_box",
    "get_partial_reduce_scatter_intermediates",
    "function_boundary_id",
    "graph_dot",
    "lower_vectorization_contracts",
    "reshard_plan_cost",
    "reshard_step_cost",
    "solve_search_graph",
]
