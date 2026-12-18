# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Legality analysis for projection/residual/RMS-stat epilogue fusion.

The analysis deliberately describes dataflow, not model layer names. A target
may offer a fused TIR candidate only when the projected tensor reaches exactly
one residual add (possibly through storage-view adapters), and that add feeds
exactly one RMSNorm source edge.  Other readers of the materialized residual
remain legal because the fused epilogue still publishes the add result.
"""

from flagmega.ir.fusion.projection_residual_norm import ProjectionResidualNormMatch as ProjectionResidualNormMatch
from flagmega.ir.fusion.projection_residual_norm import _is_add as _is_add
from flagmega.ir.fusion.projection_residual_norm import _is_rms_consumer as _is_rms_consumer
from flagmega.ir.fusion.projection_residual_norm import _loop_carried_norm_consumer as _loop_carried_norm_consumer
from flagmega.ir.fusion.projection_residual_norm import (
    _norms_reachable_through_adapters as _norms_reachable_through_adapters,
)
from flagmega.ir.fusion.projection_residual_norm import _projection_value as _projection_value
from flagmega.ir.fusion.projection_residual_norm import _single_data_user as _single_data_user
from flagmega.ir.fusion.projection_residual_norm import (
    find_projection_residual_norm_matches as find_projection_residual_norm_matches,
)
