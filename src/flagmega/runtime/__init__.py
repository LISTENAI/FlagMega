# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Generated artifact runtime namespace."""

from flagmega.runtime.prepared import PreparedKernel, ResourceContract, prepare_jit_kernel
from flagmega.runtime.shared_readonly import SharedReadonlyPool
from flagmega.runtime.loader import load
from flagmega.runtime.speculative import SpeculativeStep, longest_greedy_prefix, speculative_step
from flagmega.runtime.lifecycle import RuntimeModule, RuntimeState
from flagmega.ir.ops.nn.recurrent._kda_state import KdaState, KdaStateConfig, create_kda_state
from flagmega.ir.ops.nn.attention._dsa_indexer_state import DsaIndexerState, DsaIndexerStateConfig, create_dsa_indexer_state
from flagmega.runtime.module import (
    GeneratedAddModule,
    GeneratedElementwiseModule,
    CompositeModelState,
    GeneratedTirCallGraphModule,
    GeneratedTirCompositeModelModule,
    GeneratedTirGatedDeltaNetModule,
    GeneratedTirPagedAttentionLayerModule,
    GeneratedTirPagedAttentionModelModule,
    GeneratedTirSingleTensorModule,
    GatedDeltaNetState,
    create_tir_runtime,
)
from flagmega.runtime.registry import RuntimePackageRegistry, RuntimePackageSpec, package_registry
from flagmega.runtime.workspace_diagnostics import (
    WorkspaceViewSpec,
    materialize_memory_pool_views,
    materialize_workspace_views,
    memory_pool_view_specs,
    workspace_view_specs,
)
from flagmega.runtime.tensor_descriptor import TensorDescriptorCache

__all__ = [
    "SpeculativeStep",
    "longest_greedy_prefix",
    "speculative_step",
    "GeneratedAddModule",
    "GeneratedElementwiseModule",
    "CompositeModelState",
    "GeneratedTirCallGraphModule",
    "GeneratedTirCompositeModelModule",
    "GeneratedTirGatedDeltaNetModule",
    "GeneratedTirPagedAttentionLayerModule",
    "GeneratedTirPagedAttentionModelModule",
    "GeneratedTirSingleTensorModule",
    "PreparedKernel",
    "SharedReadonlyPool",
    "GatedDeltaNetState",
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
