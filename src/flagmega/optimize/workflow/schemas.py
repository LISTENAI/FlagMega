# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compact examples and read-only validation for optimization documents."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from flagmega.optimize import kernel_trace, profile, task
from flagmega.optimize import state as state_mod
from flagmega.optimize.errors import TaskError

SCHEMA_KINDS = ("plan", "result", "profile", "task", "kernel-trace")
VALIDATION_KINDS = ("plan", "result")
_RESULT_STATUSES = ("succeeded", "failed", "cancelled")
_MAX_RESULT_FIELD = 16 * 1024


def _examples() -> dict[str, tuple[dict[str, Any], list[str]]]:
    pin = {"path": "/absolute/artifact", "sha256": "<64 hex characters>"}
    trace_clock = {"source": "<device events>", "resolution_ns": 1}
    return {
        "plan": (
            {"kernels": [{"id": "<kernel>", "covers": ["<hotspot>"], "spec": {}}],
             "unplanned": {}, "findings": {}},
            [
                "kernels is a non-empty list with unique ids. Cover each hotspot or give a reason in unplanned.",
                "During S1 add sota (a verified per-op measurement id or object) or no_sota and no_sota_reason.",
                "Map each open fingerprint to {disposition: fix} or {disposition: accept, rationale: ...}.",
            ],
        ),
        "result": (
            {"status": "succeeded", "summary": "<one short paragraph>", "verdict": "<optional>",
             "artifact": "<optional path>", "metrics": {}, "files_changed": [], "error": ""},
            [
                "status is succeeded, failed, or cancelled. A successful Codex job must report succeeded.",
                "summary is a non-empty string. Keep individual fields within 16 KiB.",
                "metrics is an object and files_changed is a list of paths. Omit unused optional fields.",
            ],
        ),
        "profile": (
            {"schema": profile.PROFILE_SCHEMA, "artifact": pin, "device": {"model": "<device>"},
             "command": ["<capture argv>"], "job": {"id": "<job>"}, "steps": 2, "warmup": 0,
             "control": {"unprofiled": {"runs": []}, "profiled": {"runs": []}},
             "operators": [{"name": "<operator>", "calls": 1, "device_ms": "<measured time>"}]},
            [
                "Generate with opt profile capture in a job. Use an absolute artifact path and its manifest digest.",
                "Each control window contains steps positive timings in ms. Operator device_ms is nonnegative.",
                "The tool derives percentages and hotspots, and records the graph trace needed at PROFILE.",
            ],
        ),
        "kernel-trace": (
            {"schema": kernel_trace.KERNEL_TRACE_SCHEMA, "schema_version": 1, "synthetic": False,
             "title": "<trace title>", "kernel": "<planned kernel>", "programs": ["<program>"],
             "artifact": pin, "device": {"model": "<device>"}, "created_at": "<UTC timestamp>",
             "invocation": "<invocation>", "clock": trace_clock, "window_ns": [0, "<last launch end>"],
             "panels": [{
                 "label": "<planned kernel>", "invocation": "<invocation>", "scope": "one decode step",
                 "timebase": {**trace_clock, "alignment": "validated_common"},
                 "lanes": [{"id": "<program>", "label": "<program>", "scope": "launch to completion",
                            "kind": "hardware", "status": "captured", "intervals": [{
                                "id": "i0001", "label": "launch 1", "kind": "unknown",
                                "evidence": "inflight_envelope", "start_ns": 0, "end_ns": "<last launch end>",
                            }]}],
             }]},
            [
                "Generate with opt kernel trace in a job. The single panel has one captured lane per program.",
                "Intervals are measured launch envelopes on a validated common device-event timebase.",
                "The window starts at the first launch and ends at the last launch's end.",
            ],
        ),
    }


def schema_document(kind: str) -> dict[str, Any]:
    """Return a canonical skeleton and its required constraints."""

    if kind == "task":
        template = task._read_yaml(task.EXAMPLE_FILE)
        constraints = [
            "Create the draft with opt init. Resolve every ASK and USER_SUPPLIED before --apply.",
            "Keep the measured workload, device, precision and metric boundary fixed in the frozen task.",
        ]
    else:
        try:
            template, constraints = _examples()[kind]
        except KeyError as error:
            raise TaskError(f"unknown document kind {kind!r}") from error
    return {"kind": kind, "template": template, "constraints": constraints}


def render_schema(document: dict[str, Any]) -> str:
    template = document["template"]
    lines = ["{"]
    for index, (key, value) in enumerate(template.items()):
        comma = "," if index + 1 < len(template) else ""
        lines.append(f"  {json.dumps(key)}: {json.dumps(value, ensure_ascii=False)}{comma}")
    lines.extend(["}", "", *(f"- {constraint}" for constraint in document["constraints"])])
    return "\n".join(lines)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise TaskError(message)


def _text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _plan_kernel(item: Any, index: int) -> str:
    field = f"plan.kernels[{index}]"
    _require(isinstance(item, dict), f"{field} must be an object")
    unknown = sorted(set(item) - state_mod._PLAN_KERNEL_KEYS)
    _require(not unknown, f"{field} has unknown key(s): {', '.join(unknown)}")
    name = item.get("id")
    _require(_text(name) and bool(state_mod._IDENTIFIER.fullmatch(name.strip())), f"{field}.id is invalid")
    covers = item.get("covers", [])
    _require(isinstance(covers, list) and all(map(_text, covers)), f"{field}.covers must list hotspot names")
    no_sota, sota, reason = item.get("no_sota", False), item.get("sota"), item.get("no_sota_reason")
    _require(type(no_sota) is bool, f"{field}.no_sota must be true or false")
    _require(not no_sota or sota is None, f"{field} cannot set both no_sota and sota")
    _require(sota is None or _text(sota) or isinstance(sota, dict), f"{field}.sota must be an id or an object")
    _require(not no_sota or _text(reason), f"{field}.no_sota needs no_sota_reason")
    _require(no_sota or not reason, f"{field}.no_sota_reason requires no_sota")
    return name.strip()


def _validate_plan(data: dict[str, Any]) -> None:
    kernels = data.get("kernels")
    _require(isinstance(kernels, list) and bool(kernels), "plan.kernels must be a non-empty list")
    names = [_plan_kernel(item, index) for index, item in enumerate(kernels)]
    _require(len(set(names)) == len(names), "plan.kernels must have unique ids")
    unplanned = data.get("unplanned", {})
    _require(isinstance(unplanned, dict) and all(_text(k) and _text(v) for k, v in unplanned.items()),
             "plan.unplanned must map hotspot names to reasons")
    findings = data.get("findings", {})
    _require(isinstance(findings, dict), "plan.findings must map fingerprints to dispositions")
    for fingerprint, item in findings.items():
        _require(bool(re.fullmatch(r"[0-9a-f]{64}", fingerprint)), f"invalid finding fingerprint {fingerprint!r}")
        action = item.get("disposition") if isinstance(item, dict) else None
        _require(action in ("fix", "accept"), f"plan.findings[{fingerprint}] needs a fix or accept disposition")
        _require(action != "accept" or _text(item.get("rationale")),
                 f"plan.findings[{fingerprint}] needs a rationale to accept")


def _validate_result(data: dict[str, Any]) -> list[str]:
    _require(data.get("status") in _RESULT_STATUSES, f"result.status must be one of {', '.join(_RESULT_STATUSES)}")
    _require(_text(data.get("summary")), "result.summary must be a non-empty string")
    fields = {"metrics": (dict,), "artifact": (str, dict), "files_changed": (list,), "error": (str, dict)}
    for name, kinds in fields.items():
        value = data.get(name)
        types = " or ".join(t.__name__ for t in kinds)
        _require(value is None or isinstance(value, kinds), f"result.{name} must be {types}")
    _require(all(map(_text, data.get("files_changed") or [])), "result.files_changed must list non-empty paths")
    return [
        f"result.{name} exceeds 16 KiB; put full output in a separate log file"
        for name, value in sorted(data.items())
        if len(json.dumps(value, ensure_ascii=False).encode()) > _MAX_RESULT_FIELD
    ]


def validate_document(kind: str, path: str | Path, work_dir: str | Path | None = None) -> dict[str, Any]:
    """Check a document, optionally dry-running the state machine for a plan."""

    if kind not in VALIDATION_KINDS:
        raise TaskError(f"unknown validation kind {kind!r}")
    source = Path(path).resolve()
    try:
        data = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise TaskError(f"cannot read {source}: {error}") from error
    _require(isinstance(data, dict), f"{kind} must be a JSON object")
    warnings = []
    checked_state = False
    if kind == "plan":
        _validate_plan(data)
        state = state_mod.load_state(work_dir) if work_dir is not None else None
        if state is not None:
            state_mod.transition(state, {"type": "record_plan", "plan": data})
            checked_state = True
    else:
        warnings = _validate_result(data)
    return {"kind": kind, "path": str(source), "valid": True, "checked_state": checked_state, "warnings": warnings}
