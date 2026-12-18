# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""AutoDistributed public pass namespace."""

from flagmega.passes.distributed.cost.operation_cost import DistributedOperationCostModel
from flagmega.passes.distributed.cost.reshard_cost import DistributedReshardCostModel
from flagmega.passes.distributed.materialize.materializer import DistributedMaterializer
from flagmega.passes.distributed.materialize.realization import (
    CanonicalStorageReshardRealizationPolicy,
    DistributedReshardRealization,
    DistributedReshardRealizationContext,
    DistributedReshardRealizationPolicy,
    DistributedReshardSourceKind,
    DistributedReshardUsageKind,
    FttDistributedReshardRealizationPolicy,
    PyFttDistributedReshardRealizationPolicy,
)
from flagmega.passes.distributed.materialize.reshard import (
    DistributedReshardPlan,
    DistributedReshardPlanner,
    can_box,
    reshard_plan_cost,
    reshard_step_cost,
)
from flagmega.passes.distributed.materialize.reshard_decomposition import get_partial_reduce_scatter_intermediates
from flagmega.passes.distributed.pass_driver import AutoDistributedPass
from flagmega.passes.distributed.policy import FttDistributionPolicy, lower_vectorization_contracts
from flagmega.passes.distributed.providers.attention import (
    PagedAttentionCombineCandidateProvider,
    PagedAttentionPartialCandidateProvider,
    QKVRoPEWithCacheCandidateProvider,
)
from flagmega.passes.distributed.providers.core import TypeInferenceCandidateProvider
from flagmega.passes.distributed.providers.matmul import PackedMatMulCandidateProvider
from flagmega.passes.distributed.providers.norm import (
    AddNormStatsCandidateProvider,
    BindNormStatsCandidateProvider,
    GatedNormApplyCandidateProvider,
    NormApplyCandidateProvider,
    NormStatsCandidateProvider,
)
from flagmega.passes.distributed.search.candidates import (
    DistributedCandidate,
    DistributedCandidateContext,
    DistributedCandidateProvider,
    DistributedCandidateProviderBase,
    DistributedCandidateProviderRegistry,
    DistributedCandidateTuple,
)
from flagmega.passes.distributed.search.search import (
    CandidateBucket,
    ReshardSite,
    SearchGraph,
    SearchResult,
    build_search_graph,
    function_boundary_id,
    graph_dot,
    solve_search_graph,
)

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
