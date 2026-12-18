# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Build a compact, read-only handoff for optimization experts and executors."""

from __future__ import annotations

import json
from collections.abc import Mapping
from hashlib import sha256
from pathlib import Path
from typing import Any

from flagmega.analyze import collect_cubin_facts
from flagmega.errors import ArtifactError
from flagmega.lint.sources import find_repo_root
from flagmega.optimize import artifacts, brief, gates
from flagmega.optimize import profile as profile_mod
from flagmega.optimize import state as state_mod
from flagmega.optimize.errors import StateError, TaskError
from flagmega.optimize.workflow.schemas import render_schema, schema_document
from flagmega.optimize.workflow.summary import clip
from flagmega.query import build_codebase_graph, query_kernel

CONTEXT_ROLES = ("graph-expert", "kernel-expert", "executor")
_MAX_ROWS = 20
_CUBIN_FIELDS = (
    "symbol", "target", "registers", "stack_frame_bytes", "local_loads", "local_stores",
    "shared_memory_bytes", "num_warps", "theoretical_occupancy_waves", "ld_global_128", "tma_bulk_loads",
    "pdl_wait_count", "pdl_launch_dependents_count",
)


def _row(item: Mapping[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    return {key: clip(value, 140) if isinstance(value := item.get(key), str) else value for key in keys}


def _snapshot(state: Mapping[str, Any], work_dir: str | Path) -> dict[str, Any]:
    current = brief.build(work_dir)
    snapshot = _row(current, ("task", "phase", "stage", "loop", "unit", "target", "best", "sota_e2e", "ratio"))
    baseline = (state.get("measurements") or {}).get("baseline") or {}
    snapshot["baseline"] = baseline.get("value")
    target, reference = snapshot["target"], snapshot["best"]
    snapshot["gap_reference"] = "best" if reference is not None else None
    if reference is None and gates.valid_reference(baseline):
        reference = baseline["value"]
        snapshot["gap_reference"] = "baseline"
    direction = gates.policy_of(state)["direction"]
    snapshot["gap_to_goal"] = (
        (target - reference if direction == "higher" else reference - target)
        if target is not None and reference is not None else None
    )
    return snapshot


def _hotspots(profile: Mapping[str, Any]) -> list[dict]:
    names = profile.get("hotspots") or []
    rows = {}
    if profile.get("path"):
        try:
            raw = Path(profile["path"]).read_bytes()
            if sha256(raw).hexdigest() == profile.get("sha256"):
                data = profile_mod.normalize_profile(json.loads(raw))
                rows = {row["name"]: row for row in data["operators"]}
        except (OSError, ValueError, StateError):
            pass
    return [
        _row(rows.get(name, {"name": name}), ("name", "calls", "device_ms", "percent"))
        for name in names[:_MAX_ROWS]
    ]


def _findings(state: Mapping[str, Any]) -> list[dict]:
    return [
        {
            **_row(item, ("rule", "fingerprint")),
            "entry_symbol": clip(str(item.get("location", {}).get("entry_symbol", "")), 140),
            "evidence": clip(json.dumps(item.get("evidence", {}), sort_keys=True, ensure_ascii=False), 240),
        }
        for item in state_mod._open_findings(state)[:_MAX_ROWS]
    ]


def _history(state: Mapping[str, Any]) -> list[dict]:
    choose = max if gates.policy_of(state)["direction"] == "higher" else min
    values: dict[str, float] = {}
    for candidate in (state.get("measurements") or {}).get("candidates", []):
        if gates.valid_reference(candidate):
            loop, value = candidate["loop"], candidate["value"]
            values[loop] = choose(values.get(loop, value), value)
    return [
        _row({**item, "value": values.get(item["loop"])}, ("loop", "outcome", "value", "best_after", "rationale"))
        for item in state.get("history", [])
    ]


def _current_artifact(state: Mapping[str, Any], profile: Mapping[str, Any]) -> Path | None:
    loop = state.get("loop") or {}
    record = ((state.get("artifacts") or {}).get("loops") or {}).get(loop.get("id"), {})
    if (path := record.get("path") or profile.get("artifact_path")) and (Path(path) / "artifact.json").is_file():
        return Path(path)
    try:
        return artifacts.resolve_best_artifact(state)[0]
    except TaskError:
        return None


def _source_map(work_dir, name, artifact):
    root = find_repo_root(Path(work_dir))
    chain = query_kernel(build_codebase_graph(root), root, name, artifact=artifact)
    generated = [
        {key: row[key] for key in ("entry_symbol", "source_path", "line_start", "line_end")}
        for row in chain.pop("generated")[:8]
    ]
    return {
        "name": clip(chain.pop("name")), "artifact": chain.pop("artifact"), "generated": generated,
        **{key: [{"path": row["path"], "line": row["line"]} for row in rows[:8]]
           for key, rows in chain.items() if rows},
    }


def build_context_pack(
    work_dir: str | Path, *, role: str, kernel: str | None = None, artifact: str | Path | None = None,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Collect the run snapshot and role-specific context without changing the run."""

    if role not in CONTEXT_ROLES:
        raise TaskError(f"unknown context role {role!r}")
    state = state_mod.load_state(work_dir)
    if state is None:
        raise TaskError("no active run state; freeze a task with opt init --apply")
    profile = state.get("profile") or {}
    resolved = artifact if artifact is not None else _current_artifact(state, profile)
    data = {
        "role": role, "snapshot": _snapshot(state, work_dir),
        "history": _history(state), "hotspots": _hotspots(profile),
        "findings": _findings(state), "artifact": str(Path(resolved).resolve()) if resolved else None,
        "output_schema": schema_document("plan" if role == "graph-expert" else "result"),
    }
    try:
        if cache_dir is not None:
            # Only the artifact's identity and launch metadata are needed here.
            facts = collect_cubin_facts(cache_dir, artifact=resolved, verify_rdata_payload=False)
            data["cubin"] = [_row(program.to_data(), _CUBIN_FIELDS) for program in facts.programs[:_MAX_ROWS]]
            data["cubin_total"] = len(facts.programs)
        if kernel is not None:
            data["source_map"] = _source_map(work_dir, kernel, resolved)
    except (ArtifactError, OSError, ValueError, SyntaxError) as error:
        raise TaskError(str(error)) from error
    return data


def _table(rows: list[dict]) -> list[str]:
    if not rows:
        return ["None recorded."]
    fields = tuple(rows[0])
    return [
        "| " + " | ".join(key.replace("_", " ") for key in fields) + " |",
        "| " + " | ".join("---" for _ in fields) + " |",
        *("| " + " | ".join(_cell(row.get(key)) for key in fields) + " |" for row in rows),
    ]


def _cell(value: Any) -> str:
    return "—" if value is None else " ".join(str(value).split()).replace("|", r"\|")


def _source_lines(chain: Mapping[str, Any]) -> list[str]:
    lines = []
    for row in chain.get("generated", []):
        if row["source_path"]:
            lines.append(f"- generated `{row['source_path']}:{row['line_start']}` through line {row['line_end']}")
    for key, rows in chain.items():
        if key in {"name", "artifact", "generated"}:
            continue
        lines.append(f"- {key.replace('_', ' ')} " + ", ".join(f"`{row['path']}:{row['line']}`" for row in rows))
    return lines


def render_context_pack(pack: Mapping[str, Any]) -> str:
    snapshot = pack["snapshot"]
    lines = [f"# Optimization context for {pack['role']}", "", *_table([snapshot])]
    sections = [("Loop history", "history"), ("Profiled hotspots", "hotspots"), ("Open findings", "findings")]
    if "cubin" in pack:
        sections.append((f"Cubin programs ({len(pack['cubin'])} of {pack['cubin_total']})", "cubin"))
    for title, key in sections:
        lines.extend(["", f"## {title}", "", *_table(pack[key])])
    if "source_map" in pack:
        lines.extend(["", "## Kernel source map", "", *_source_lines(pack["source_map"])])
    lines.extend(["", "## Expected output", "", render_schema(pack["output_schema"])])
    return "\n".join(lines) + "\n"
