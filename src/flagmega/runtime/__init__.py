# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Generated artifact runtime namespace."""

from flagmega.runtime.core.lifecycle import RuntimeModule, RuntimeState
from flagmega.runtime.core.loader import load
from flagmega.runtime.core.module import (
    CompositeModelState,
    GatedDeltaNetState,
    GeneratedTirCallGraphModule,
    GeneratedTirCompositeModelModule,
    GeneratedTirGatedDeltaNetModule,
    GeneratedTirPagedAttentionLayerModule,
    GeneratedTirPagedAttentionModelModule,
    GeneratedTirSingleTensorModule,
    create_tir_runtime,
)
from flagmega.runtime.core.prepared import PreparedKernel, ResourceContract, prepare_jit_kernel
from flagmega.runtime.core.registry import RuntimePackageRegistry, RuntimePackageSpec, package_registry
from flagmega.runtime.entries.tensor_descriptor import TensorDescriptorCache
from flagmega.runtime.memory.shared_readonly import SharedReadonlyPool
from flagmega.runtime.profiling.workspace_diagnostics import (
    WorkspaceViewSpec,
    materialize_memory_pool_views,
    materialize_workspace_views,
    memory_pool_view_specs,
    workspace_view_specs,
)
from flagmega.runtime.programs.call_graph_runtime import BaseCallGraphRuntime
from flagmega.runtime.programs.multi_bucket_runtime import MultiBucketCallGraphRuntime
from flagmega.runtime.programs.speculative import SpeculativeStep, longest_greedy_prefix, speculative_step
from flagmega.runtime.states import (
    DsaIndexerState,
    DsaIndexerStateConfig,
    GatedDeltaNetStateConfig,
    KdaState,
    KdaStateConfig,
    PagedAttentionState,
    PagedAttentionStateConfig,
    create_dsa_indexer_state,
    create_gdn_state,
    create_kda_state,
    create_paged_attention_state,
)

__all__ = [
    "SpeculativeStep",
    "longest_greedy_prefix",
    "speculative_step",
    "CompositeModelState",
    "BaseCallGraphRuntime",
    "MultiBucketCallGraphRuntime",
    "PagedAttentionState",
    "PagedAttentionStateConfig",
    "create_paged_attention_state",
    "GeneratedTirCallGraphModule",
    "GeneratedTirCompositeModelModule",
    "GeneratedTirGatedDeltaNetModule",
    "GeneratedTirPagedAttentionLayerModule",
    "GeneratedTirPagedAttentionModelModule",
    "GeneratedTirSingleTensorModule",
    "PreparedKernel",
    "SharedReadonlyPool",
    "GatedDeltaNetState",
    "GatedDeltaNetStateConfig",
    "create_gdn_state",
    "KdaState",
    "KdaStateConfig",
    "create_kda_state",
    "DsaIndexerState",
    "DsaIndexerStateConfig",
    "create_dsa_indexer_state",
    "create_tir_runtime",
    "ResourceContract",
    "RuntimePackageRegistry",
    "RuntimePackageSpec",
    "RuntimeModule",
    "RuntimeState",
    "TensorDescriptorCache",
    "WorkspaceViewSpec",
    "load",
    "materialize_memory_pool_views",
    "materialize_workspace_views",
    "memory_pool_view_specs",
    "package_registry",
    "prepare_jit_kernel",
    "workspace_view_specs",
]
