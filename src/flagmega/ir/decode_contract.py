# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Decode geometry contracts used at import and target selection."""

from __future__ import annotations

from collections.abc import Mapping

def supports_sm120_ordinary_decode(metadata: Mapping[str, object]) -> bool:
    """Identify imported decode geometries eligible for SM120 ordinary programs."""
    tokens = metadata.get("tokens_per_call")
    if type(tokens) is not int or tokens not in range(1, 7):
        return False
    scope, mode = metadata.get("scope"), metadata.get("mode")
    if not ((scope, mode) == ("text-decoder", "decode-1")
            or (scope == "mtp-draft" and mode in ("mtp-1", "mtp-kv-sync"))):
        return False
    hidden = metadata.get("hidden_size")
    return type(hidden) is int and hidden > 0 and hidden % 256 == 0


__all__ = ["supports_sm120_ordinary_decode"]
