# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Target services consumed by the compiler and generic passes."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from flagmega.contracts.pass_api import PipelinePassRegistryProtocol
from flagmega.ir.core.model import IRModule, Node, SelectionPoint, canonical_attributes
from flagmega.ir.schemas.decode_geometry import entry_token_dimension
from flagmega.ir.schemas.pinned_readonly import PinnedReadonlyPlan
from flagmega.ir.types.chip_sharding import ChipShardingSignature
from flagmega.ir.types.dim_expr import Dimension
from flagmega.ir.types.distributed_type import Placement


class TargetCapability(Protocol):
    @property
    def schema(self) -> str: ...
    @property
    def max_shared_memory_bytes(self) -> int: ...
    @property
    def features(self) -> frozenset[str]: ...

    def supports(self, requirements: Sequence[str]) -> bool: ...
    def to_snapshot(self) -> dict[str, object]: ...


class ImplementationCatalog(Protocol):
    @property
    def name(self) -> str: ...
    @property
    def backend_name(self) -> str: ...
    @property
    def implementations(self) -> tuple[Any, ...]: ...

    def find(self, family: str, **filters: object) -> tuple[Any, ...]: ...
    def implementation(self, impl_id: str) -> Any | None: ...


class TargetMachine(Protocol):
    name: str
    policy_version: str
    codegen_platform: str
    codegen_architecture: str
    capability: TargetCapability
    topology: Any
    forms_interleaved_projection: bool

    def paged_attention_split_plan(
        self, module: IRModule, domains: tuple[Placement, ...]
    ) -> tuple[int, int] | None: ...
    def annotate_workspaces(self, node: Node, candidates: tuple[Any, ...], module: IRModule, *,
                            mesh_hierarchy: Any) -> tuple[Any, ...]: ...


class TargetExecutionDomainPolicy(Protocol):
    def supports_ordinary_decode(self, module: IRModule) -> bool: ...
    def prepare_ordinary_decode_graph(self, module: IRModule) -> IRModule: ...
    def supports_ordinary_dense_decode(self, module: IRModule) -> bool: ...


@dataclass(frozen=True)
class ModuleProfile:
    scope: str | None
    token_dimension: Dimension | None
    hidden_size: int | None
    layer: int | None
    kernel_program_kind: str | None
    has_kernel_program_partition: bool
    ops: frozenset[str]
    metadata_flags: Mapping[str, object]
    module: IRModule = field(repr=False, compare=False)

    @classmethod
    def from_module(cls, module: IRModule) -> ModuleProfile:
        metadata = module.metadata
        return cls(
            scope=metadata.get("scope"),
            token_dimension=entry_token_dimension(module), hidden_size=metadata.get("hidden_size"),
            layer=metadata.get("layer"), kernel_program_kind=metadata.get("kernel_program_kind"),
            has_kernel_program_partition=bool(metadata.get("kernel_program_partition")),
            ops=frozenset(node.op for node in module.nodes),
            metadata_flags=canonical_attributes(metadata), module=module,
        )


@dataclass(frozen=True)
class TargetBuildContext:
    target_name: str
    topology: Any = None
    placement: Placement | None = None
    bufferize_opt_level: str | None = None
    heterogeneous_protocol: str | None = None
    codegen_backend: str | None = None
    module_profile: ModuleProfile | None = None
    catalog_provider: Callable[[str, str], ImplementationCatalog | None] | None = None
    execution_policy: str | None = None
    worker_count: int | None = None
    weight_quantization: str | None = None


class Target(Protocol):
    name: str
    policy_version: str
    codegen_platform: str
    codegen_architecture: str
    machine: TargetMachine
    capability: TargetCapability
    options: Any

    def implementation_catalog(self, backend_name: str | None = None) -> ImplementationCatalog | None: ...

    @property
    def supports_symbolic_checkpoints(self) -> bool: ...

    @property
    def specializes_buckets_before_fusion(self) -> bool: ...

    @property
    def execution_domain_policy(self) -> TargetExecutionDomainPolicy | None: ...

    def register_post_decompose_passes(self, registry: PipelinePassRegistryProtocol) -> None: ...
    def register_pre_vectorize_passes(self, registry: PipelinePassRegistryProtocol) -> None: ...
    def register_post_auto_distributed_passes(self, registry: PipelinePassRegistryProtocol) -> None: ...
    def register_pre_tir_proposal_passes(self, registry: PipelinePassRegistryProtocol) -> None: ...
    def register_package_planning_passes(self, registry: PipelinePassRegistryProtocol) -> None: ...

    def run_extension_stage(self, name: str, module: IRModule) -> IRModule: ...
    def prepare_distribution_domains(self, module: IRModule) -> IRModule: ...
    def prepare_before_hoist(self, module: IRModule) -> IRModule: ...
    def prepare_pre_vectorize(self, module: IRModule) -> IRModule: ...
    def prepare_constant_cse(self, module: IRModule) -> IRModule: ...
    def prepare_pre_tir_proposal(self, module: IRModule) -> IRModule: ...
    def canonicalize_tir_weights(self, module: IRModule, *, final: bool = False) -> IRModule: ...
    def fuse_target_distributed_ops(self, module: IRModule) -> IRModule: ...
    def plan_execution_programs(self, module: IRModule, kernels: Sequence[Node]) -> IRModule: ...

    def pre_post_ops_rules(self) -> tuple: ...

    def propose_vectorization(self, module: IRModule) -> IRModule: ...

    def apply_vectorization(self, module: IRModule) -> IRModule: ...

    def register_auto_vectorize_rules(self, registry: Any) -> None: ...

    def register_pack_propagation_rules(self, registry: Any) -> None: ...

    def propose_distribution(
        self, module: IRModule, *,
        locked_constant_chip_sbps: Mapping[str, ChipShardingSignature] | None = None,
    ) -> IRModule: ...

    def plan_storage_alignments(self, module: IRModule) -> IRModule: ...

    def apply_distribution(
        self, module: IRModule, *,
        locked_constant_chip_sbps: Mapping[str, ChipShardingSignature] | None = None,
    ) -> IRModule: ...

    def auto_distribute(
        self, module: IRModule, *,
        locked_constant_chip_sbps: Mapping[str, ChipShardingSignature] | None = None,
    ) -> IRModule: ...

    def distributed_placements(self, module: IRModule) -> tuple[Placement, ...]: ...

    def register_auto_distributed_candidate_providers(
        self, registry: Any,
    ) -> None: ...

    def distributed_reshard_realization_policy(self) -> Any: ...

    def distributed_reshard_cost_model(self) -> Any: ...

    def distributed_operation_cost_model(self) -> Any: ...

    def propose_packing(self, module: IRModule) -> IRModule: ...

    def apply_packing(self, module: IRModule) -> IRModule: ...

    def register_post_auto_packing_passes(self, registry: PipelinePassRegistryProtocol) -> None: ...

    def register_pre_bufferization_passes(self, registry: PipelinePassRegistryProtocol) -> None: ...

    def register_post_synchronization_passes(self, registry: PipelinePassRegistryProtocol) -> None: ...

    def propose_tir(self, module: IRModule) -> IRModule: ...

    def lower_to_tir(self, module: IRModule) -> IRModule: ...

    def propose_microkernels(self, module: IRModule) -> IRModule: ...

    def select_microkernels(self, module: IRModule) -> IRModule: ...

    def plan_launch(self, module: IRModule, kernel_nodes: Sequence[Node]) -> dict[str, object]: ...

    def plan_codegen_package(self, module: IRModule, kernel_nodes: Sequence[Node]) -> dict[str, object]: ...

    def bufferize(
        self, module: IRModule, *, pinned_readonly_plan: PinnedReadonlyPlan | None = None,
    ) -> IRModule: ...

    def with_bufferize_opt_level(self, level: str) -> Target: ...

    def with_placement(self, placement: Placement) -> Target: ...

    def with_topology(self, topology: Any) -> Target: ...

    def plan_function_memory(self, module: IRModule) -> IRModule: ...

    def plan_memory_synchronization(self, module: IRModule) -> IRModule: ...

    def add_default_selections(
        self,
        module: IRModule,
        points: tuple[SelectionPoint, ...],
        rationale: str,
        *,
        policy_version: str | None = None,
    ) -> IRModule: ...

    def verify(self, module: IRModule) -> None: ...


_target_implementation_catalog_loader: Callable[[str], ImplementationCatalog | None] | None = None


def register_target_implementation_catalog_loader(
    loader: Callable[[str], ImplementationCatalog | None],
) -> None:
    """Register the host-owned lookup used to restore catalog defaults on resume."""
    global _target_implementation_catalog_loader
    _target_implementation_catalog_loader = loader


def resolve_target_implementation_catalog(target_name: str) -> ImplementationCatalog | None:
    """Resolve a target's current implementation catalog through the host seam."""
    if _target_implementation_catalog_loader is None:
        return None
    return _target_implementation_catalog_loader(target_name)
