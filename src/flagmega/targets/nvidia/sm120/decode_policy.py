# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Decode geometry contracts used at import and target selection."""

from __future__ import annotations

from collections.abc import Mapping

from flagmega.ir.schemas.decode_geometry import has_ordinary_decode_geometry


def supports_sm120_ordinary_decode(metadata: Mapping[str, object]) -> bool:
    """Identify imported decode geometries eligible for SM120 ordinary programs."""
    return has_ordinary_decode_geometry(metadata, token_counts=range(1, 7), hidden_multiple=256)
