# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare two static analysis documents by finding identity and program metrics."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from flagmega.analyze.model import ANALYSIS_SCHEMA
from flagmega.errors import FlagMegaError

ANALYSIS_DIFF_SCHEMA = "flagmega.analysis-diff/v1"

_METRICS = {
    "cubin": (
        "registers", "stack_frame_bytes", "local_loads", "local_stores", "shared_memory_bytes",
        "theoretical_occupancy_waves", "ld_global_128", "tma_bulk_loads", "pdl_wait_count",
        "pdl_launch_dependents_count", "bar_sync_count", "instruction_count",
    ),
    "ttgir": ("convert_layout_count", "num_warps"),
    "artifact": ("launches", "num_warps", "maxnreg"),
}


def _subject(document: Mapping[str, Any], side: str) -> Mapping[str, Any]:
    if not isinstance(document, Mapping) or document.get("schema") != ANALYSIS_SCHEMA:
        raise FlagMegaError(f"{side} must have schema {ANALYSIS_SCHEMA!r}.")
    subject = document.get("subject")
    if not isinstance(subject, Mapping) or subject.get("kind") not in tuple(_METRICS):
        raise FlagMegaError(f"{side} must describe an artifact, ttgir, or cubin subject.")
    return subject


def _records(value: Any, key: str) -> Sequence[Mapping[str, Any]]:
    if not isinstance(value, (list, tuple)) or any(
        not isinstance(row, Mapping) or not isinstance(row.get(key), str) or not row[key] for row in value
    ):
        raise FlagMegaError(f"Expected analysis records with a non-empty {key!r}.")
    return value


def _programs(document: Mapping[str, Any], kind: str) -> dict[tuple[str, int], Mapping[str, Any]]:
    facts = document.get("facts")
    if not isinstance(facts, Mapping):
        raise FlagMegaError("Expected an analysis facts object.")
    container, identity = ("kernels", "entry_symbol") if kind == "artifact" else ("programs", "symbol")
    counts: dict[str, int] = defaultdict(int)
    programs = {}
    for row in _records(facts.get(container), identity):
        name = row[identity]
        counts[name] += 1
        programs[name, counts[name]] = row
    return programs


def _metric_delta(before: Any, after: Any) -> dict[str, Any]:
    return {
        "lhs": before,
        "rhs": after,
        "delta": after - before if type(before) in (int, float) and type(after) in (int, float) else None,
    }


def _program_deltas(lhs: Mapping[str, Any], rhs: Mapping[str, Any], kind: str) -> list[dict[str, Any]]:
    left, right = _programs(lhs, kind), _programs(rhs, kind)
    changes = []
    for key in sorted(left.keys() | right.keys()):
        before, after = left.get(key, {}), right.get(key, {})
        metrics = {
            name: _metric_delta(before.get(name), after.get(name))
            for name in _METRICS[kind] if before.get(name) != after.get(name)
        }
        status = "added" if key not in left else "removed" if key not in right else "changed"
        if metrics or status != "changed":
            changes.append({"symbol": key[0], "specialization": key[1], "status": status, "metrics": metrics})
    return changes


def diff_analysis_documents(lhs: Mapping[str, Any], rhs: Mapping[str, Any]) -> dict[str, Any]:
    """Compare documents for the same analysis subject kind."""

    left, right = _subject(lhs, "lhs"), _subject(rhs, "rhs")
    kind = left["kind"]
    if kind != right["kind"]:
        raise FlagMegaError("Analysis documents must have matching subject kinds.")
    before = {row["fingerprint"]: row for row in _records(lhs.get("findings"), "fingerprint")}
    after = {row["fingerprint"]: row for row in _records(rhs.get("findings"), "fingerprint")}
    return {
        "schema": ANALYSIS_DIFF_SCHEMA, "kind": kind, "lhs": dict(left), "rhs": dict(right),
        "findings": {
            "added": [after[key] for key in sorted(after.keys() - before.keys())],
            "removed": [before[key] for key in sorted(before.keys() - after.keys())],
            "unchanged_count": len(before.keys() & after.keys()),
        },
        "program_deltas": _program_deltas(lhs, rhs, kind),
    }


def _metric_rows(row: Mapping[str, Any]) -> list[str]:
    symbol = row["symbol"] + (f" #{row['specialization']}" if row["specialization"] > 1 else "")
    prefix = f"| `{symbol}` | {row['status']} |"
    return [
        f"{prefix} `{metric}` | {values['lhs']} | {values['rhs']} | {values['delta']} |"
        for metric, values in row["metrics"].items()
    ] or [f"{prefix} — | — | — | — |"]


def render_diff_report(diff: Mapping[str, Any]) -> str:
    """Render changed metrics and added or removed findings."""

    lines = [f"# Analysis diff ({diff['kind']})", ""]
    if diff["program_deltas"]:
        lines.extend([
            "| Program | Status | Metric | Before | After | Delta |",
            "| --- | --- | --- | --- | --- | --- |",
        ])
        for row in diff["program_deltas"]:
            lines.extend(_metric_rows(row))
        lines.append("")
    else:
        lines.extend(["No program metric changes.", ""])
    findings = diff["findings"]
    lines.append(f"Unchanged findings: {findings['unchanged_count']}")
    for change in ("added", "removed"):
        lines.extend(["", f"## {change.capitalize()} findings ({len(findings[change])})", ""])
        for finding in findings[change]:
            symbol = finding.get("location", {}).get("entry_symbol", "")
            lines.append(f"- `{finding.get('rule', '')}` `{symbol}` `{finding['fingerprint']}`")
    return "\n".join(lines) + "\n"
