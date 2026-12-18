# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""TIR code generation services used by the built-in target composition."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Protocol

from flagmega.contracts.target import ImplementationCatalog, Target
from flagmega.ir.core.model import Candidate, IRModule, Node


class TirSelectionPolicy(Protocol):
    def propose(self, module: IRModule, target: Target) -> IRModule: ...


class TirLoweringPolicy(Protocol):
    def lower(self, module: IRModule, target: Target) -> IRModule: ...


class MicrokernelSelectionPolicy(Protocol):
    def propose(self, module: IRModule, target: Target) -> IRModule: ...
    def apply(self, module: IRModule, target: Target) -> IRModule: ...


class WorkspaceAnnotator(Protocol):
    def __call__(
        self, node: Node, candidates: tuple[Candidate, ...], module: IRModule, *,
        mesh_hierarchy: tuple[int, ...],
    ) -> tuple[Candidate, ...]: ...


@dataclass(frozen=True)
class TirBackendServices:
    portable_catalog: Callable[[], ImplementationCatalog]
    ordinary_catalog: Callable[[], ImplementationCatalog]
    catalogs: Mapping[str, Callable[..., ImplementationCatalog]]
    selection: Callable[[WorkspaceAnnotator], TirSelectionPolicy]
    lowering: Callable[[], TirLoweringPolicy]
    microkernel_selection: Callable[[], MicrokernelSelectionPolicy]
    rebind_selection: Callable[[TirSelectionPolicy, WorkspaceAnnotator, WorkspaceAnnotator], TirSelectionPolicy]
    selection_policies: Mapping[str, Callable[..., TirSelectionPolicy]]
    geometry_providers: Mapping[str, Callable]
    annotate_workspaces: Callable
    fusion_rules: Callable[[], tuple]


    def catalog(self, profile: str, *args, **kwargs) -> ImplementationCatalog:
        return self.catalogs[profile](*args, **kwargs)

    def selection_policy(self, profile: str, *args, **kwargs) -> TirSelectionPolicy:
        return self.selection_policies[profile](*args, **kwargs)

    def launch_geometries(self, profile: str, *args, **kwargs):
        return self.geometry_providers[profile](*args, **kwargs)


_default_loader: Callable[[], TirBackendServices] | None = None


def register_default_tir_backend(loader: Callable[[], TirBackendServices]) -> None:
    global _default_loader
    _default_loader = loader


def default_tir_backend() -> TirBackendServices:
    if _default_loader is None:
        raise RuntimeError("No default TIR backend services are registered.")
    return _default_loader()
