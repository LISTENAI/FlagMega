# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Render a bufferized TIR function graph as Triton source."""

from __future__ import annotations

from dataclasses import replace

from flagmega.abi.package.conventions import pool_function_arguments_for_module
from flagmega.abi.package.dim_format import emit_host_grid
from flagmega.abi.package.package_descriptor import (
    TIR_PACKAGE_DESCRIPTOR_SCHEMA,
    describe_execution_package,
)
from flagmega.abi.package.package_descriptor import _verify_package_call_closure as _verify_package_call_closure
from flagmega.abi.package.runtime_binding import runtime_dimension_arguments
from flagmega.codegen.source_package import (
    _attach_greedy_sample_workspace_slots as _attach_greedy_sample_workspace_slots,
)
from flagmega.codegen.source_package import (
    _attach_grid_barrier_axis_groups as _attach_grid_barrier_axis_groups,
)
from flagmega.codegen.source_package import (
    _dependency_barrier_requirement as _dependency_barrier_requirement,
)
from flagmega.codegen.source_package import (
    _descriptor_instance_name as _descriptor_instance_name,
)
from flagmega.codegen.source_package import (
    _device_window_storage as _device_window_storage,
)
from flagmega.codegen.source_package import (
    _execution_events as _execution_events,
)
from flagmega.codegen.source_package import (
    _expand_entry_events as _expand_entry_events,
)
from flagmega.codegen.source_package import (
    _host_tensor_descriptor_specs as _host_tensor_descriptor_specs,
)
from flagmega.codegen.source_package import (
    _instantiate_descriptor_requests as _instantiate_descriptor_requests,
)
from flagmega.codegen.source_package import (
    _kernel_source_event as _kernel_source_event,
)
from flagmega.codegen.source_package import (
    _local_mesh as _local_mesh,
)
from flagmega.codegen.source_package import (
    _merge_barrier_requirements as _merge_barrier_requirements,
)
from flagmega.codegen.source_package import (
    _merge_host_tensor_descriptor_specs as _merge_host_tensor_descriptor_specs,
)
from flagmega.codegen.source_package import (
    _mesh_context as _mesh_context,
)
from flagmega.codegen.source_package import (
    _shared_template_context as _shared_template_context,
)
from flagmega.codegen.source_package import (
    _substitute as _substitute,
)
from flagmega.codegen.source_package import (
    _trip_scoped_stage_calls as _trip_scoped_stage_calls,
)
from flagmega.codegen.source_package import (
    default_source_services,
    project_source_package,
)
from flagmega.codegen.triton.layout.platforms.amd.uniform_parameters import (
    add_uniform_parameter_prologue,
    skipped_symbols,
)
from flagmega.codegen.triton.templates import KernelTemplateSpec, TritonTemplateRegistry, module_template_target
from flagmega.contracts.target import resolve_target_implementation_catalog
from flagmega.ir import IRModule


def describe_tir_package(
    module: IRModule, *, pool_function_arguments: bool = True,
    specialize_readonly_layout: bool = False,
    triton_trace=None,
    readonly_layout_policy=None,
) -> dict[str, object]:
    """Derive source-generation facts from executable TIR contracts."""
    platform, architecture = module_template_target(module)
    pool_function_arguments = pool_function_arguments and pool_function_arguments_for_module(module)
    abi = describe_execution_package(module, pool_function_arguments=pool_function_arguments)
    registry = TritonTemplateRegistry()

    def resolve_templates(specs, platform, architecture):
        return tuple(registry.resolve(KernelTemplateSpec(str(spec["kernel"]), str(spec["variant"]),
                                                         platform, architecture)) for spec in specs)

    def counter_contract(platform, architecture):
        count = int(registry.counter_slots(platform, architecture))
        return count, frozenset(registry.counter_families(platform, architecture)) if count else frozenset()

    services = replace(default_source_services(), counter_contract=counter_contract)
    descriptor = project_source_package(
        module, abi, services=services, resolve_templates=resolve_templates,
        descriptor_schema=TIR_PACKAGE_DESCRIPTOR_SCHEMA, pool_function_arguments=pool_function_arguments,
        implementation_parameter_defaults=_implementation_parameter_defaults(module),
        template_target=(platform, architecture), specialize_readonly_layout=specialize_readonly_layout,
        triton_trace=triton_trace, readonly_layout_policy=readonly_layout_policy,
    )
    if (platform == "iluvatar" and descriptor.get("kernel_program_schema") == "flagmega.kernel-programs/v6-structured"
            and "qsa_rank_workspace" in descriptor.get("pool_arguments", {})
            and not runtime_dimension_arguments(descriptor.get("runtime_binding", {}))):
        from flagmega.abi.programs.sequence_launch import SequenceLaunchPlan

        descriptor["sequence_launch_plan"] = SequenceLaunchPlan.derive(descriptor).to_data()
    return descriptor


def _implementation_parameter_defaults(module: IRModule) -> dict[str, dict[str, object]]:
    """Resolve current catalog defaults for calls in an editable TIR checkpoint.

    Older checkpoints can lack implementation parameters added after they were
    written. The selected implementation identity and target name are already
    stored in TIR, so current catalog defaults can fill those gaps during
    source projection while parameters explicitly stored in the checkpoint
    retain precedence. A missing implementation ID is a compatibility no-op.
    Custom catalogs cannot be recovered from a target name alone. Unknown
    targets return no defaults, while target construction failures propagate.
    """
    target_name = module.metadata.get("target")
    if not isinstance(target_name, str) or not target_name:
        return {}
    model = resolve_target_implementation_catalog(target_name)
    if model is None:
        # Synthetic and externally registered TIR may not name a target with a
        # Triton catalog. Such packages keep parameters provided by their calls.
        return {}
    return {
        implementation.id: dict(implementation.parameters)
        for implementation in model.implementations
    }


def prepare_tir_package(
    descriptor: dict[str, object], renderer_version: str
) -> dict[str, object]:
    """Render each namespace once for both the complete and split sources."""
    if not descriptor.get("programs"):
        return descriptor
    context = {
        **descriptor,
        "renderer_version": renderer_version,
        "entry_template": "entrypoints/call_graph.py.jinja",
    }
    registry = TritonTemplateRegistry()
    mesh_contexts = any("mesh_context" in program for program in descriptor["programs"])
    programs = []
    for program in descriptor["programs"]:
        if program.get("entry_alias") or program.get("rendered_source"):
            programs.append(program)
            continue
        if mesh_contexts:
            local = {**context, **program, **program.get("mesh_context", {}), "programs": ()}
        else:
            # Match the explicit namespace bindings in programs.py.jinja.
            inherited = ("symbol", "num_warps", "entry_events", "render_calls", "device_functions",
                         "signature", "signature_arguments", "typed_signature_arguments",
                         "scalar_arguments", "device_context_abi")
            local = {**context, "programs": (),
                     **{name: program[name] if name in program else context[name] for name in inherited},
                     "pipeline_schedule": program.get("pipeline_schedule"),
                     "unspecialized_pointer_arguments": program.get("unspecialized_pointer_arguments", ()),
                     "scoped_entry_arguments": program.get("scoped_entry_arguments", ()),
                     "entry_inline_function": program.get("entry_inline_function"),
                     "tasks_per_owner": program.get("tasks_per_owner", 1)}
        programs.append({**program, "rendered_source": registry.render("module.py.jinja", local)})
    return {**descriptor, "programs": programs}



def render_tir_package(
    descriptor: dict[str, object], renderer_version: str
) -> str:
    context = {
        **descriptor,
        "renderer_version": renderer_version,
        "entry_template": "entrypoints/call_graph.py.jinja",
    }
    programs = descriptor.get('programs', ())
    if programs:
        # Each outlined entry has its own complete template namespace and
        # schedule transformations. Assembling already rendered namespaces
        # must not run those transformations again on the package descriptor.
        if any(not p.get('rendered_source') and not p.get('entry_alias') for p in programs):
            context['programs'] = prepare_tir_package(descriptor, renderer_version)['programs']
        source = TritonTemplateRegistry().render("programs.py.jinja", context)
    else:
        source = TritonTemplateRegistry().render("module.py.jinja", context)
    if descriptor.get("amd_uniform_parameters"):
        source = add_uniform_parameter_prologue(source, skipped_symbols(descriptor.get("render_calls") or ()))
    if symbols := runtime_dimension_arguments(descriptor.get("runtime_binding", {})):
        for launch in descriptor.get("kernels", ()):
            if launch.get("program_kind") == "ordinary" and "dynamic_grid_expressions" in launch:
                source += "\n" + emit_host_grid(launch["symbol"], launch["dynamic_grid_expressions"], symbols)
    return source



__all__ = [
    "TIR_PACKAGE_DESCRIPTOR_SCHEMA",
    "describe_tir_package",
    "render_tir_package",
]
