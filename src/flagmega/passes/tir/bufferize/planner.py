# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compatibility exports for the split implementation."""

from flagmega.passes.tir.bufferize.allocators.arena import _align_up as _align_up
from flagmega.passes.tir.bufferize.allocators.arena import _component_nbytes as _component_nbytes
from flagmega.passes.tir.bufferize.allocators.arena import _component_shape as _component_shape
from flagmega.passes.tir.bufferize.allocators.arena import _dense_strides as _dense_strides
from flagmega.passes.tir.bufferize.allocators.arena import _is_scalar_constant as _is_scalar_constant
from flagmega.passes.tir.bufferize.allocators.arena import _physical_nbytes as _physical_nbytes
from flagmega.passes.tir.bufferize.allocators.arena import (
    _place_shared_pipeline_workspaces as _place_shared_pipeline_workspaces,
)
from flagmega.passes.tir.bufferize.analysis.liveness import _canonical_global_values as _canonical_global_values
from flagmega.passes.tir.bufferize.analysis.liveness import _descriptor_matches_type as _descriptor_matches_type
from flagmega.passes.tir.bufferize.analysis.liveness import _distributed_storage_kind as _distributed_storage_kind
from flagmega.passes.tir.bufferize.analysis.liveness import _field_binding as _field_binding
from flagmega.passes.tir.bufferize.analysis.liveness import _finite_dimension as _finite_dimension
from flagmega.passes.tir.bufferize.analysis.liveness import (
    _function_argument_leaf_requirements as _function_argument_leaf_requirements,
)
from flagmega.passes.tir.bufferize.analysis.liveness import _leaf_types as _leaf_types
from flagmega.passes.tir.bufferize.analysis.liveness import _maximum_shape as _maximum_shape
from flagmega.passes.tir.bufferize.analysis.liveness import (
    _metadata_only_structural_values as _metadata_only_structural_values,
)
from flagmega.passes.tir.bufferize.analysis.liveness import _tensor_type as _tensor_type
from flagmega.passes.tir.bufferize.analysis.liveness import _top_level_leaf_indices as _top_level_leaf_indices
from flagmega.passes.tir.bufferize.plan_builder import (
    BufferizationOptions as BufferizationOptions,
)
from flagmega.passes.tir.bufferize.plan_builder import (
    BufferPlanner as BufferPlanner,
)
from flagmega.passes.tir.bufferize.plan_builder import (
    _is_parameter_bank as _is_parameter_bank,
)
from flagmega.passes.tir.bufferize.plan_builder import (
    plan_buffers as plan_buffers,
)

__all__ = ["BufferPlanner", "BufferizationOptions", "plan_buffers"]
