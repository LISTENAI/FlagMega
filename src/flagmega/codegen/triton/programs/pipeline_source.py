# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compatibility exports for the split implementation."""

from flagmega.codegen.triton.programs.pipeline_schedule_builder import (
    _PipelineSourceBuilder as _PipelineSourceBuilder,
)
from flagmega.codegen.triton.programs.pipeline_source_emit import (
    _compact_duplicate_function_actuals as _compact_duplicate_function_actuals,
)
from flagmega.codegen.triton.programs.pipeline_source_emit import (
    build_pipeline_source_schedule as build_pipeline_source_schedule,
)
from flagmega.codegen.triton.programs.pipeline_transfer_emit import (
    KernelEventFactory as KernelEventFactory,
)
from flagmega.codegen.triton.programs.pipeline_transfer_emit import (
    _append_deferred_releases as _append_deferred_releases,
)
from flagmega.codegen.triton.programs.pipeline_transfer_emit import (
    _bind_reused_ring as _bind_reused_ring,
)
from flagmega.codegen.triton.programs.pipeline_transfer_emit import (
    _collect_trip_closes as _collect_trip_closes,
)
from flagmega.codegen.triton.programs.pipeline_transfer_emit import (
    _Context as _Context,
)
from flagmega.codegen.triton.programs.pipeline_transfer_emit import (
    _elide_redundant_source_barriers as _elide_redundant_source_barriers,
)
from flagmega.codegen.triton.programs.pipeline_transfer_emit import (
    _execution_shared_buffers as _execution_shared_buffers,
)
from flagmega.codegen.triton.programs.pipeline_transfer_emit import (
    _fixed_context_across_calls as _fixed_context_across_calls,
)
from flagmega.codegen.triton.programs.pipeline_transfer_emit import (
    _handoff_index as _handoff_index,
)
from flagmega.codegen.triton.programs.pipeline_transfer_emit import (
    _identifier as _identifier,
)
from flagmega.codegen.triton.programs.pipeline_transfer_emit import (
    _induction_formal as _induction_formal,
)
from flagmega.codegen.triton.programs.pipeline_transfer_emit import (
    _issue_historical_attention_tiles as _issue_historical_attention_tiles,
)
from flagmega.codegen.triton.programs.pipeline_transfer_emit import (
    _join_arguments as _join_arguments,
)
from flagmega.codegen.triton.programs.pipeline_transfer_emit import (
    _post_loop_closes as _post_loop_closes,
)
from flagmega.codegen.triton.programs.pipeline_transfer_emit import (
    _reuse_entry_handoffs as _reuse_entry_handoffs,
)
from flagmega.codegen.triton.programs.pipeline_transfer_emit import (
    _reuse_straight_line_resources as _reuse_straight_line_resources,
)
from flagmega.codegen.triton.programs.pipeline_transfer_emit import (
    _same_bf16_ring as _same_bf16_ring,
)
from flagmega.codegen.triton.programs.pipeline_transfer_emit import (
    _split_drains as _split_drains,
)
from flagmega.codegen.triton.programs.pipeline_transfer_emit import (
    _stage_commits_per_trip as _stage_commits_per_trip,
)
from flagmega.codegen.triton.programs.pipeline_transfer_emit import (
    _static_bound as _static_bound,
)
from flagmega.codegen.triton.programs.pipeline_transfer_emit import (
    _substitute as _substitute,
)
from flagmega.codegen.triton.programs.pipeline_transfer_emit import (
    _top_level_region as _top_level_region,
)
from flagmega.codegen.triton.programs.pipeline_transfer_emit import (
    _trip_count as _trip_count,
)
from flagmega.codegen.triton.programs.pipeline_transfer_emit import (
    _triton_dtype as _triton_dtype,
)
from flagmega.codegen.triton.programs.pipeline_transfer_emit import (
    _workspace_geometry as _workspace_geometry,
)
from flagmega.codegen.triton.programs.pipeline_transfer_emit import (
    _wrap_around_priming as _wrap_around_priming,
)
from flagmega.codegen.triton.programs.pipeline_transfer_emit import (
    function_call_storage_roots as function_call_storage_roots,
)
from flagmega.codegen.triton.programs.pipeline_transfer_emit import (
    source_signature_probe as source_signature_probe,
)

__all__ = [
    "build_pipeline_source_schedule",
    "function_call_storage_roots",
]
