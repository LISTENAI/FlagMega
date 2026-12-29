# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""FlagMega: an editable, staged model compiler for FlagTree."""

from flagmega._version import __version__


def _load_source_package_services():
    from flagmega.codegen.triton.programs.source_services import builtin_source_services

    return builtin_source_services()


def _load_codegen_backend_registry():
    from flagmega.hosting import default_compiler_host

    return default_compiler_host().codegen_backends


from flagmega.contracts.codegen import register_codegen_loaders as _register_codegen_loaders

_register_codegen_loaders(source_package=_load_source_package_services, backend_registry=_load_codegen_backend_registry)


def _load_target_implementation_catalog(target_name):
    from flagmega.targets import get_target, target_names

    # Bootstrap failures belong to the target configuration and must remain
    # visible to callers. The public registry listing distinguishes an
    # unknown name without catching errors from target construction or lookup.
    if target_name not in target_names():
        return None
    return get_target(target_name).implementation_catalog("triton")


from flagmega.contracts.target import (
    register_target_implementation_catalog_loader as _register_target_implementation_catalog_loader,
)

_register_target_implementation_catalog_loader(_load_target_implementation_catalog)


def _load_capability_snapshot(architecture):
    from flagmega.hosting.compiler_host import builtin_capability_snapshot

    return builtin_capability_snapshot(architecture)


from flagmega.contracts.codegen import register_capability_snapshot_loader as _register_capability_snapshot_loader

_register_capability_snapshot_loader(_load_capability_snapshot)


def _load_tir_backend_services():
    from flagmega.hosting.compiler_host import builtin_tir_backend_services

    return builtin_tir_backend_services()


from flagmega.contracts.tir_backend import register_default_tir_backend as _register_default_tir_backend

_register_default_tir_backend(_load_tir_backend_services)


def _bootstrap_builtin_launch_recipes() -> None:
    from flagmega.abi.formats.iq4_xs_q8_1.launch_recipes import register_iq4_q8_launch_recipes

    register_iq4_q8_launch_recipes()


from flagmega.ir.schemas.launch_recipe import (
    register_launch_recipe_bootstrapper as _register_launch_recipe_bootstrapper,
)

_register_launch_recipe_bootstrapper(_bootstrap_builtin_launch_recipes)


def _bootstrap_builtin_dialect_ops() -> None:
    from flagmega.dialects import register_builtin_dialect_ops
    from flagmega.dialects.hardware.nvidia.sm90.ops.quantization import sm90_bf16_quantize
    from flagmega.ir.ops.core import register_evaluation_helper

    register_builtin_dialect_ops()
    register_evaluation_helper("reciprocal_fp8_quantize", sm90_bf16_quantize)


from flagmega.ir.ops.core import register_dialect_ops_bootstrapper as _register_dialect_ops_bootstrapper

_register_dialect_ops_bootstrapper(_bootstrap_builtin_dialect_ops)


def _pack_physical(*args, **kwargs):
    from flagmega.abi.states.tensor_pack import pack_physical

    return pack_physical(*args, **kwargs)


def _unpack_physical(*args, **kwargs):
    from flagmega.abi.states.tensor_pack import unpack_physical

    return unpack_physical(*args, **kwargs)


from flagmega.ir.ops.core import register_evaluation_helper as _register_evaluation_helper

_register_evaluation_helper("pack_physical", _pack_physical)
_register_evaluation_helper("unpack_physical", _unpack_physical)

def _load_reference_evaluator() -> None:
    from flagmega.evaluator.providers import default_evaluate_registry
    from flagmega.ir.ops.core import set_evaluate_dispatcher

    set_evaluate_dispatcher(default_evaluate_registry)


from flagmega.ir.ops.core import register_evaluator_loader as _register_evaluator_loader

_register_evaluator_loader(_load_reference_evaluator)


def _load_builtin_ftt_rules():
    from flagmega.dialects.ftt.services import create_ftt_rule_services

    return create_ftt_rule_services()


from flagmega.contracts.ftt_rules import register_ftt_rule_loader as _register_ftt_rule_loader

_register_ftt_rule_loader(_load_builtin_ftt_rules)

from flagmega.ir import (
    SCHEDULE_GEOMETRY_SCHEMA,
    STAGED_TASK_LAUNCH_SCHEMA,
    IRBuilder,
    IRModule,
    ScheduleGeometry,
    StagedTaskLaunchRecipe,
    emit_module,
    load_module,
    verify_module,
)


def _load_default_runtime_host():
    from flagmega.hosting.runtime_host import default_runtime_host

    return default_runtime_host()


from flagmega.contracts.runtime import register_runtime_host_loader as _register_runtime_host_loader

_register_runtime_host_loader(_load_default_runtime_host)


_LAZY_EXPORTS = {
    "CompileOptions": "flagmega.options",
    "CompileResult": "flagmega.compiler",
    "Compiler": "flagmega.compiler",
    "DumpFlags": "flagmega.diagnostics",
    "RunOptions": "flagmega.options",
    "load": "flagmega.runtime",
    "load_artifact": "flagmega.artifacts",
    "write_artifact": "flagmega.artifacts",
}


def __getattr__(name):
    from importlib import import_module

    module = _LAZY_EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module), name)
    globals()[name] = value
    return value


def _plan_buffers(module, **options):
    from flagmega.passes.tir.bufferize import plan_buffers

    return plan_buffers(module, **options)


from flagmega.ir.tir import register_buffer_planner as _register_buffer_planner

_register_buffer_planner(_plan_buffers)


__all__ = [
    "CompileOptions",
    "CompileResult",
    "Compiler",
    "DumpFlags",
    "IRBuilder",
    "IRModule",
    "RunOptions",
    "SCHEDULE_GEOMETRY_SCHEMA",
    "STAGED_TASK_LAUNCH_SCHEMA",
    "ScheduleGeometry",
    "StagedTaskLaunchRecipe",
    "__version__",
    "emit_module",
    "load",
    "load_artifact",
    "load_module",
    "verify_module",
    "write_artifact",
]



def _lower_native_program(module, function, request):
    from flagmega.passes.tir.lowering.lower_transfer_pipeline_regions import native_program_function

    return native_program_function(module, function, request)


from flagmega.contracts.codegen import register_native_program_lowerer as _register_native_program_lowerer

_register_native_program_lowerer(_lower_native_program)
