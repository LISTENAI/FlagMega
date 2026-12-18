# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Legality analysis for projection/cast/argmax epilogue fusion."""

from flagmega.ir.fusion.projection_logits_argmax import ProjectionLogitsArgmaxMatch as ProjectionLogitsArgmaxMatch
from flagmega.ir.fusion.projection_logits_argmax import (
    find_projection_logits_argmax_matches as find_projection_logits_argmax_matches,
)
from flagmega.ir.fusion.projection_logits_argmax import is_projection_view as is_projection_view
from flagmega.ir.fusion.projection_logits_argmax import scalar_row as scalar_row
