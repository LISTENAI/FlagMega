# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Assembly and target construction for compiler sessions."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import cache
from importlib import import_module

from flagmega.codegen.registry import CodegenBackendRegistry
from flagmega.contracts.codegen import CodegenBackend
from flagmega.contracts.target import ImplementationCatalog, ModuleProfile, Target, TargetBuildContext
from flagmega.diagnostics import DiagnosticSession
from flagmega.dialects import BUILTIN_DIALECTS, DialectSpec
from flagmega.errors import StageError
from flagmega.hosting.session import CompileSession
from flagmega.importer.core.registry import ModelImporterRegistry, ModelImporterSpec
from flagmega.ir import IRModule
from flagmega.options import CompileOptions
from flagmega.passes.core.pipeline import PIPELINE_GROUPS, PipelineGroup
from flagmega.stages import Stage, StageRegistry, builtin_stages
from flagmega.targets import get_target, target_names
from flagmega.targets.core import topology as device_topology
from flagmega.targets.ftt.pyftt import PyFttTarget


@dataclass(frozen=True)
class TargetRegistration:
    name: str
    factory: Callable[[TargetBuildContext], Target]


class CompilerHost:
    def __init__(self, *, pipeline_groups: tuple[PipelineGroup, ...] = PIPELINE_GROUPS) -> None:
        self.pipeline_groups = pipeline_groups
        self.dialects: dict[str, DialectSpec] = {}
        self.importers = ModelImporterRegistry()
        self.stages = StageRegistry()
        self.targets: dict[str, TargetRegistration] = {}
        self.codegen_backends = CodegenBackendRegistry()
        self.topology_presets: dict[str, object] = {}
        self.catalog_provider: Callable[[str, str], ImplementationCatalog | None] | None = None

    @classmethod
    def create_default(cls) -> CompilerHost:
        from flagmega.codegen.cpp.backend import CppCodegenBackend
        from flagmega.codegen.triton.backend import TritonCodegenBackend
        from flagmega.importer.core.model import register_builtin_importers

        host = cls()
        for dialect in BUILTIN_DIALECTS:
            host.register_dialect(dialect)
        register_builtin_importers(host.importers)
        host.stages = builtin_stages.copy()
        for name in target_names():
            host.register_target(name, _build_registered_target)
        host.register_codegen_backend(TritonCodegenBackend())
        host.register_codegen_backend(CppCodegenBackend())
        for name in device_topology.topology_preset_names():
            host.register_topology(name, device_topology.resolve_device_topology(name))
        return host

    def register_dialect(self, spec: DialectSpec) -> None:
        if spec.name in self.dialects:
            raise ValueError(f"Dialect {spec.name!r} is already registered.")
        import_module(spec.ops_module)
        if spec.rules_module is not None:
            import_module(spec.rules_module)
        self.dialects[spec.name] = spec

    def register_importer(self, spec: ModelImporterSpec) -> None:
        self.importers.register(spec)

    def register_stage(self, stage: Stage) -> None:
        self.stages.register(stage)

    def register_target(self, name: str, factory: Callable[[TargetBuildContext], Target]) -> None:
        if name in self.targets:
            raise ValueError(f"Target {name!r} is already registered.")
        self.targets[name] = TargetRegistration(name, factory)

    def register_codegen_backend(self, backend: CodegenBackend) -> None:
        self.codegen_backends.register(backend)

    def register_topology(self, name: str, topology: object) -> None:
        if name == "auto" or name in self.topology_presets:
            raise ValueError(f"Topology {name!r} is already registered or reserved.")
        self.topology_presets[name] = topology

    def create_session(self, options: CompileOptions, module: IRModule | None = None) -> CompileSession:
        if options.effective_dump_flags and options.work_dir is None:
            raise StageError("Dump flags require CompileOptions.work_dir (CLI: --work-dir).")
        topology = options.topology
        if topology is not None and topology != "auto":
            try:
                topology = self.topology_presets[topology]
            except KeyError as error:
                raise ValueError(
                    f"topology must be 'auto' or a registered preset ({', '.join(sorted(self.topology_presets))})."
                ) from error
        registration = self.targets.get(options.target)
        if registration is None:
            raise ValueError(f"Unknown FlagMega target {options.target!r}; available: {sorted(self.targets)}")
        context = TargetBuildContext(
            target_name=options.target, topology=topology, placement=options.placement,
            bufferize_opt_level=options.bufferize_opt_level, heterogeneous_protocol=options.heterogeneous_protocol,
            codegen_backend=options.codegen_backend, catalog_provider=self.catalog_provider,
            module_profile=None if module is None else ModuleProfile.from_module(module),
            execution_policy=options.execution_policy, worker_count=options.worker_count,
            weight_quantization=options.weight_quantization,
        )
        target = registration.factory(context)
        backend = self.codegen_backends.resolve_optional(
            options.codegen_backend or getattr(target, "codegen_backend", None)
        )
        return CompileSession(
            self, options, target,
            backend, DiagnosticSession(options.work_dir, dump_flags=options.effective_dump_flags),
        )


@cache
def default_compiler_host() -> CompilerHost:
    return CompilerHost.create_default()


def _build_registered_target(context: TargetBuildContext) -> Target:
    base = get_target(context.target_name)
    topology = context.topology
    if topology is not None:
        if not hasattr(base, "with_topology"):
            raise StageError(f"Target {base.name!r} does not support explicit device topologies.")
        if topology == "auto":
            topology = device_topology.detect_device_topology_for_target(base)
        topology = device_topology.resolve_device_topology(topology, expected_platform=base.codegen_platform)
    if context.placement is not None and not hasattr(base, "with_placement"):
        raise StageError(f"Target {base.name!r} does not support explicit placements.")
    if context.heterogeneous_protocol is not None:
        raise StageError(f"Target {base.name!r} has no heterogeneous planning contract.")
    if context.execution_policy is not None or context.worker_count is not None:
        configure = getattr(base, "with_execution_policy", None)
        if configure is None:
            raise StageError(f"Target {base.name!r} does not support explicit execution policies.")
        base = configure(context.execution_policy or base.default_execution_policy,
                         worker_count=context.worker_count)
    if context.weight_quantization is not None:
        configure = getattr(base, "with_weight_quantization", None)
        if configure is None:
            raise StageError(f"Target {base.name!r} does not support weight quantization.")
        base = configure(context.weight_quantization)

    options = None
    if context.placement is not None:
        options = replace(base.options, placements=(context.placement,))
    parameters = dict(options=options, codegen_backend=context.codegen_backend,
                      bufferize_opt_level=context.bufferize_opt_level)
    # Carry the execution policy resolved above through the rebuild: a PyFtt
    # target without for_profile (CPU) would otherwise reset to its default.
    if hasattr(base, "execution_policy"):
        parameters["execution_policy"] = base.execution_policy
        parameters["worker_count"] = base.worker_count
    if hasattr(base, "weight_quantization"):
        parameters["weight_quantization"] = base.weight_quantization
    if topology is not None:
        parameters["topology"] = topology
    if hasattr(base, "for_profile"):
        parameters["module_profile"] = context.module_profile
    elif not isinstance(base, PyFttTarget):
        return base
    if context.catalog_provider is not None:
        catalog = context.catalog_provider(context.target_name, context.codegen_backend or "triton")
        if catalog is not None:
            parameters["triton_implementation_model"] = catalog
    return type(base)(**parameters)



def builtin_tir_backend_services():
    from flagmega.codegen.triton.backend import builtin_tir_backend_services as services

    return services()


def builtin_capability_snapshot(architecture):
    """Resolve the physical ABI for legacy IR that predates capability snapshots."""
    for name in target_names():
        target = get_target(name)
        if target.codegen_architecture == architecture:
            return target.capability.to_snapshot()
    return None
