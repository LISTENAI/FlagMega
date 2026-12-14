# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""FlagMega: an editable, staged model compiler for FlagTree."""

from flagmega._module_relocations import install_relocation_finder as _install_relocation_finder

_install_relocation_finder()

from flagmega._version import __version__
from flagmega.artifacts import load_artifact, write_artifact
from flagmega.compiler import CompileResult, Compiler
from flagmega.diagnostics import DumpFlags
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
from flagmega.options import CompileOptions, RunOptions
from flagmega.runtime import load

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
