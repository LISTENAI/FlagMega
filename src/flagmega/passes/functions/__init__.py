# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Function-boundary transformations shared by middle-end stages."""


from flagmega.passes.functions.analysis.graph import (
    callee_first_functions,
    function_nodes,
    reusable_function_node_ids,
    static_function_invocation_counts,
    static_node_invocation_counts,
)
from flagmega.passes.functions.eliminate_unused_functions import remove_unused_functions
from flagmega.passes.functions.form_function_add_norm_stats import FormAddNormStatsPass, form_add_norm_stats
from flagmega.passes.functions.propagate_distributed_boundary_layout import (
    propagate_post_auto_distributed_function_boundary_layouts,
)
from flagmega.passes.functions.propagate_function_boundary_layout import propagate_function_boundary_layouts
from flagmega.passes.functions.propagate_post_boundary_pack import post_function_boundary_pack_propagation

from .absorb_bank_transforms import absorb_bank_parameter_transforms
from .hoist_call_invariants import hoist_call_invariant_expressions
from .lift_constant_expressions import lift_constant_parameter_expressions
from .lift_parameter_transforms import lift_parameter_constant_transforms
from .outline_stages import FunctionStage, outline_function_stages
from .sink_norm_stats_boxing import sink_norm_stats_boxing_across_function_boundaries
from .thread_norm_stats import thread_norm_stats_across_function_boundaries

__all__ = [
    "FunctionStage",
    "outline_function_stages",
    "callee_first_functions",
    "FormAddNormStatsPass",
    "form_add_norm_stats",
    "function_nodes",
    "propagate_function_boundary_layouts",
    "post_function_boundary_pack_propagation",
    "remove_unused_functions",
    "propagate_post_auto_distributed_function_boundary_layouts",
    "reusable_function_node_ids",
    "static_function_invocation_counts",
    "static_node_invocation_counts",
    "absorb_bank_parameter_transforms",
    "lift_parameter_constant_transforms",
    "lift_constant_parameter_expressions",
    "hoist_call_invariant_expressions",
    "thread_norm_stats_across_function_boundaries",
    "sink_norm_stats_boxing_across_function_boundaries",
]
