# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""UTC timestamps shared by the optimization workflow.

Every recorded time is a second-precision UTC ISO-8601 string with a ``Z``
suffix, so ``events.jsonl`` is diffable and ``run.json`` is stable across
machines.  Durations are always derived, never stored.
"""

from __future__ import annotations

from datetime import datetime, timezone

from flagmega.optimize.errors import StateError


def utcnow() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def parse_time(text: str) -> datetime:
    if not isinstance(text, str) or not text.strip():
        raise StateError(f"invalid timestamp {text!r}")
    candidate = text.strip()
    if candidate.endswith("Z"):
        candidate = candidate[:-1] + "+00:00"
    try:
        stamp = datetime.fromisoformat(candidate)
    except ValueError as error:
        raise StateError(f"invalid timestamp {text!r}: {error}") from error
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    return stamp.astimezone(timezone.utc)


def hours_between(start: str | None, end: str | None) -> float:
    """Hours from ``start`` to ``end``; 0.0 when either is unknown."""

    if not start or not end:
        return 0.0
    return (parse_time(end) - parse_time(start)).total_seconds() / 3600.0
