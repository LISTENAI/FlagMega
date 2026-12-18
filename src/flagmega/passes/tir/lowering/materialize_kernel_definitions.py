# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Intern selected kernel contracts without executable function boundaries."""

from __future__ import annotations

from dataclasses import dataclass

from flagmega.abi.programs.kernel_materialization import _existing_kernel_identity as _existing_kernel_identity
from flagmega.abi.programs.kernel_materialization import _implementation_memory_effect as _implementation_memory_effect
from flagmega.abi.programs.kernel_materialization import _inplace_alias_candidates as _inplace_alias_candidates
from flagmega.abi.programs.kernel_materialization import _kernel_definition as _kernel_definition
from flagmega.abi.programs.kernel_materialization import _native_formal_alignment as _native_formal_alignment
from flagmega.abi.programs.kernel_materialization import _parameter_info as _parameter_info
from flagmega.abi.programs.kernel_materialization import _parameter_role as _parameter_role
from flagmega.abi.programs.kernel_materialization import _physical_memory_effect as _physical_memory_effect
from flagmega.abi.programs.kernel_materialization import _result_fields as _result_fields
from flagmega.abi.programs.kernel_materialization import _result_memory_effect as _result_memory_effect
from flagmega.abi.programs.kernel_materialization import _unique_parameter_names as _unique_parameter_names
from flagmega.abi.programs.kernel_materialization import _workspace_requirement as _workspace_requirement
from flagmega.abi.programs.kernel_materialization import (
    materialize_kernel_definitions as materialize_kernel_definitions,
)
from flagmega.ir.core.model import IRModule


@dataclass(frozen=True)
class MaterializeKernelDefinitionsPass:
    name: str = "MaterializeKernelDefinitions"
    preserves: frozenset[str] = frozenset()

    def run(self, module: IRModule) -> IRModule:
        return materialize_kernel_definitions(module)


__all__ = ["MaterializeKernelDefinitionsPass", "materialize_kernel_definitions"]
