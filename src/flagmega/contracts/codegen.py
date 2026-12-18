# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Code generator interface for compiler hosts and artifact consumers."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from flagmega.ir.core.model import IRModule
from flagmega.ir.tir.kernels.kernel_definition import KernelDefinition


@dataclass(frozen=True)
class ArtifactSectionSpec:
    name: str
    kind: str
    relative_path: str
    required: bool = True


@dataclass(frozen=True)
class CodegenRenderRequest:
    module: IRModule
    destination: Path
    target_name: str
    capability_snapshot: Mapping[str, object]
    backend_options: Mapping[str, object]
    dumper: Any = None


class CodegenBackend(Protocol):
    name: str
    package_kind: str
    source_section_kind: str

    def validate_options(self, backend_options: Mapping[str, object], *,
                         target: str, emit_executable: bool) -> None: ...
    def supports_expert_bank(self, target: str) -> bool: ...
    def plan_package(self, module: IRModule, target: Any, kernels: Sequence[Any]) -> IRModule: ...
    def render_artifact(
        self, request: CodegenRenderRequest
    ) -> tuple[dict[str, object], tuple[ArtifactSectionSpec, ...]]: ...
    def required_sections(self, manifest: Mapping[str, object]) -> dict[str, str]: ...
    def verify_manifest_codegen(self, artifact: Path, manifest: Mapping[str, object],
                                sections_by_name: Mapping[str, Any]) -> None: ...
    def refresh_artifact(self, artifact: Path, manifest: Mapping[str, object], module: IRModule, *,
                         dumper: Any = None,
                         kernel_rewrite: Callable[[IRModule], Sequence[KernelDefinition]] | None = None,
                         ) -> tuple[dict[str, object], tuple[ArtifactSectionSpec, ...]]: ...
    def dump_schedules(self, module: IRModule, dumper: Any) -> None: ...


class ExecutionPackageBackend(Protocol):
    """Optional ABI emission for backends that use the shared execution package."""

    def describe_package_abi(self, module: IRModule) -> Mapping[str, object] | None: ...


class ArtifactModuleVerifier(Protocol):
    """Optional verification against the authoritative, already verified IR."""

    def verify_artifact_module(self, artifact: Path, manifest: Mapping[str, object], module: IRModule) -> None: ...


class ArtifactRefreshValidator(Protocol):
    """Optional refresh admission check before any rewrite or publication."""

    def validate_refresh(self, manifest: Mapping[str, object]) -> None: ...


_source_package_loader: Callable[[], Any] | None = None
_backend_registry_loader: Callable[[], Any] | None = None


def register_codegen_loaders(*, source_package: Callable[[], Any], backend_registry: Callable[[], Any]) -> None:
    global _source_package_loader, _backend_registry_loader
    _source_package_loader = source_package
    _backend_registry_loader = backend_registry


def load_source_package_services() -> Any:
    if _source_package_loader is None:
        raise RuntimeError("No execution package source encoders are registered.")
    return _source_package_loader()


def load_codegen_backend_registry() -> Any:
    if _backend_registry_loader is None:
        raise RuntimeError("No execution package backend registry is registered.")
    return _backend_registry_loader()



_capability_snapshot_loader: Callable[[str], Mapping[str, object] | None] | None = None


def register_capability_snapshot_loader(loader: Callable[[str], Mapping[str, object] | None]) -> None:
    global _capability_snapshot_loader
    _capability_snapshot_loader = loader


def resolve_capability_snapshot(architecture: str) -> Mapping[str, object] | None:
    return None if _capability_snapshot_loader is None else _capability_snapshot_loader(architecture)


_native_program_lowerer: Callable | None = None


def register_native_program_lowerer(lowerer: Callable) -> None:
    global _native_program_lowerer
    _native_program_lowerer = lowerer


def lower_native_program(module: IRModule, function, request):
    if _native_program_lowerer is None:
        raise RuntimeError("No native program lowerer is registered.")
    return _native_program_lowerer(module, function, request)
