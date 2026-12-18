# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Generic imported decode geometry predicates."""

from __future__ import annotations

from collections.abc import Mapping


def has_ordinary_decode_geometry(
    metadata: Mapping[str, object], *, token_counts: range, hidden_multiple: int,
) -> bool:
    """Check the declared decode scope, token count and hidden width."""
    tokens = metadata.get("tokens_per_call")
    if type(tokens) is not int or tokens not in token_counts:
        return False
    scope, mode = metadata.get("scope"), metadata.get("mode")
    if not ((scope, mode) == ("text-decoder", "decode-1")
            or (scope == "mtp-draft" and mode in ("mtp-1", "mtp-kv-sync"))):
        return False
    hidden = metadata.get("hidden_size")
    return type(hidden) is int and hidden > 0 and hidden % hidden_multiple == 0
