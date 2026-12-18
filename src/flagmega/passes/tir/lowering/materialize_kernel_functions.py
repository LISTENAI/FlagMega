# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compatibility imports for existing Python checkpoints and pass clients.

Normal lowering now creates kernel definitions, not per-op PrimFunctions.
"""

from flagmega.passes.tir.lowering.materialize_kernel_definitions import (
    MaterializeKernelDefinitionsPass as MaterializeKernelPrimFunctionsPass,
)
from flagmega.passes.tir.lowering.materialize_kernel_definitions import (
    materialize_kernel_definitions as materialize_kernel_prim_functions,
)

__all__ = ["MaterializeKernelPrimFunctionsPass", "materialize_kernel_prim_functions"]
