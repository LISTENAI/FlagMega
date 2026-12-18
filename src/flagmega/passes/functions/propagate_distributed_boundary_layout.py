# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compatibility exports for the split implementation."""

from flagmega.passes.functions.boundary_layout.analysis import (
    _IDENTITY_VARIANT_PENALTY as _IDENTITY_VARIANT_PENALTY,
)
from flagmega.passes.functions.boundary_layout.analysis import (
    _LOCAL_TRANSFORM_COST_SCALE as _LOCAL_TRANSFORM_COST_SCALE,
)
from flagmega.passes.functions.boundary_layout.analysis import (
    _collect_candidate_layouts as _collect_candidate_layouts,
)
from flagmega.passes.functions.boundary_layout.analysis import (
    _discover_caller_output_demand as _discover_caller_output_demand,
)
from flagmega.passes.functions.boundary_layout.analysis import (
    _discover_internal_layout as _discover_internal_layout,
)
from flagmega.passes.functions.boundary_layout.analysis import (
    _estimate_variant_cost as _estimate_variant_cost,
)
from flagmega.passes.functions.boundary_layout.analysis import (
    _layout_key as _layout_key,
)
from flagmega.passes.functions.boundary_layout.analysis import (
    _positive_env_float as _positive_env_float,
)
from flagmega.passes.functions.boundary_layout.analysis import (
    _positive_env_int as _positive_env_int,
)
from flagmega.passes.functions.boundary_layout.analysis import (
    _sanitize_name as _sanitize_name,
)
from flagmega.passes.functions.boundary_layout.analysis import (
    _select_layouts as _select_layouts,
)
from flagmega.passes.functions.boundary_layout.rewrite import (
    _MAX_PLANNING_ITERATIONS as _MAX_PLANNING_ITERATIONS,
)
from flagmega.passes.functions.boundary_layout.rewrite import (
    _fresh_id as _fresh_id,
)
from flagmega.passes.functions.boundary_layout.rewrite import (
    _make_adapter_node as _make_adapter_node,
)
from flagmega.passes.functions.boundary_layout.rewrite import (
    _make_compatibility_view as _make_compatibility_view,
)
from flagmega.passes.functions.boundary_layout.rewrite import (
    _narrow_snapshot_owner_demand as _narrow_snapshot_owner_demand,
)
from flagmega.passes.functions.boundary_layout.rewrite import (
    _propagate_one_iteration as _propagate_one_iteration,
)
from flagmega.passes.functions.boundary_layout.rewrite import (
    _resolve as _resolve,
)
from flagmega.passes.functions.boundary_layout.rewrite import (
    _result_type_after_layout as _result_type_after_layout,
)
from flagmega.passes.functions.boundary_layout.rewrite import (
    propagate_post_auto_distributed_function_boundary_layouts,
)
from flagmega.passes.functions.boundary_layout.verify import (
    _DISTRIBUTED_ADAPTERS as _DISTRIBUTED_ADAPTERS,
)
from flagmega.passes.functions.boundary_layout.verify import (
    _all_value_consumers_match as _all_value_consumers_match,
)
from flagmega.passes.functions.boundary_layout.verify import (
    _calls_by_callee as _calls_by_callee,
)
from flagmega.passes.functions.boundary_layout.verify import (
    _can_produce_boxing_target as _can_produce_boxing_target,
)
from flagmega.passes.functions.boundary_layout.verify import (
    _classify as _classify,
)
from flagmega.passes.functions.boundary_layout.verify import (
    _classify_types as _classify_types,
)
from flagmega.passes.functions.boundary_layout.verify import (
    _filter_inapplicable_layout as _filter_inapplicable_layout,
)
from flagmega.passes.functions.boundary_layout.verify import (
    _FunctionLayout as _FunctionLayout,
)
from flagmega.passes.functions.boundary_layout.verify import (
    _has_partial as _has_partial,
)
from flagmega.passes.functions.boundary_layout.verify import (
    _InputLayout as _InputLayout,
)
from flagmega.passes.functions.boundary_layout.verify import (
    _is_materializing_collective as _is_materializing_collective,
)
from flagmega.passes.functions.boundary_layout.verify import (
    _needs_logical_projection as _needs_logical_projection,
)
from flagmega.passes.functions.boundary_layout.verify import (
    _OutputLayout as _OutputLayout,
)
from flagmega.passes.functions.boundary_layout.verify import (
    _realization_op as _realization_op,
)
from flagmega.passes.functions.boundary_layout.verify import (
    _source_kind as _source_kind,
)
from flagmega.passes.functions.boundary_layout.verify import (
    _user_map as _user_map,
)

__all__ = ["propagate_post_auto_distributed_function_boundary_layouts"]
