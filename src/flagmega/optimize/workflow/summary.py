# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Bounded job receipts for orchestrator handoffs."""

from __future__ import annotations

import json
from collections import Counter, deque
from collections.abc import Mapping
from itertools import islice
from pathlib import Path
from typing import Any

from flagmega.optimize import brief, clock, jobs
from flagmega.optimize import state as state_mod
from flagmega.optimize.errors import StateError, TaskError

_STRING_LIMIT = 400
_RESULT_LIMIT = 8 * 1024
_RESULT_FIELDS = ("status", "summary", "verdict", "artifact", "metrics", "files_changed", "error")
_TOKEN_FIELDS = ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_output_tokens")
_OMIT = {"prompt", "prompts", "log", "logs", "last_message", "stdout", "stderr", "argv", "raw", "transcript"}


def clip(text: str, limit: int = _STRING_LIMIT) -> str:
    return text if len(text) <= limit else text[:limit - 1] + "…"


def _project(value: Any, depth: int = 0) -> Any:
    if isinstance(value, str):
        return clip(value)
    if isinstance(value, (dict, list)) and depth >= 3:
        return "…" if value else value
    if isinstance(value, dict):
        pairs = ((key, item) for key, item in value.items() if key.casefold() not in _OMIT)
        return {clip(key): _project(item, depth + 1) for key, item in islice(pairs, 24)}
    if isinstance(value, list):
        return [_project(item, depth + 1) for item in value[:24]]
    return value


def _result_projection(result: Mapping[str, Any]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for key in _RESULT_FIELDS:
        if key not in result:
            continue
        output[key] = _project(result[key])
        if len(json.dumps(output, ensure_ascii=True)) > _RESULT_LIMIT:
            output[key] = "…"
            if len(json.dumps(output, ensure_ascii=True)) > _RESULT_LIMIT:
                output.pop(key)
    return output


def _log_summary(path: Path, *, failed: bool, codex: bool) -> tuple[str | None, dict[str, int], list[str]]:
    usage: Counter[str] = Counter()
    tail: deque[str] = deque(maxlen=15)
    thread = None
    if not codex and not failed:
        return thread, {}, []
    for line, event in jobs.log_records(path):
        if codex and event:
            thread = thread or jobs._thread_from_event(event)
            if event.get("type") == "turn.completed" and isinstance(tokens := event.get("usage"), dict):
                for key in _TOKEN_FIELDS:
                    count = tokens.get(key)
                    if type(count) is int and count >= 0:
                        usage[key] += count
        if failed:
            # JSONL events may contain complete prompts, commands and tool output.
            if event is not None:
                tail.append(clip(str(event.get("type") or "JSON event")))
            elif line.startswith("{"):
                tail.append("… (unparsed JSON event)")
            else:
                tail.append(clip(line))
    return thread, dict(usage), list(tail)


def _elapsed(data: Mapping[str, Any]) -> float | None:
    start, end = data.get("started_at") or data.get("created_at"), data.get("finished_at")
    if start and end:
        try:
            return (clock.parse_time(end) - clock.parse_time(start)).total_seconds()
        except StateError:
            return None
    value = data.get("elapsed_s")
    return value if type(value) in (int, float) else None


def summarize_job(
    work_dir: str | Path, job_id: str, *, state: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Read the job's receipts and keep only compact, actionable fields."""

    if not jobs.valid_job_id(job_id):
        raise TaskError(f"invalid job id {job_id!r}")
    directory = jobs.job_dir(work_dir, job_id)
    state = state_mod.load_state(work_dir) if state is None else state
    record = ((state or {}).get("jobs") or {}).get(job_id) or {}
    command = jobs._read_json(directory / "command.json") or {}
    done = jobs._read_json(directory / "done.json") or {}
    meta = {**command, **record, **done}
    if not meta:
        raise TaskError(f"unknown job {job_id!r}")
    action = meta.get("action")
    status = meta.get("status", "running")
    thread, usage, tail = _log_summary(directory / "log.txt", failed=status != "succeeded", codex=action == "codex")
    result = jobs._read_json(directory / "result.json") or {}
    identifier = done.get("codex_thread_id") if action == "codex" else None
    return {
        "job_id": job_id, "action": _project(action), "label": _project(meta.get("label")),
        "status": _project(status), "exit_code": _project(meta.get("exit_code")), "elapsed_s": _elapsed(meta),
        "worktree": _project(meta.get("worktree")), "codex_thread_id": _project(identifier or thread),
        "token_usage": usage, "result_summary": _result_projection(result), "error_tail": tail,
    }


def render_job_summary(summary: Mapping[str, Any]) -> list[str]:
    line = " ".join(str(summary[key] or "") for key in ("job_id", "action", "status")).strip()
    if summary["exit_code"] is not None:
        line += f" (exit {summary['exit_code']})"
    if summary["elapsed_s"] is not None:
        line += f" in {summary['elapsed_s']:g}s"
    lines = [f"job {line}"]
    result = summary["result_summary"]
    if result.get("summary"):
        lines.append("  " + " ".join(str(result["summary"]).split()))
    if result.get("error"):
        lines.append("  " + clip(" ".join(str(result["error"]).split())))
    if summary["codex_thread_id"]:
        lines.append(f"  Codex thread {summary['codex_thread_id']}")
    if summary["token_usage"]:
        usage = ", ".join(f"{value} {key.replace('_', ' ')}" for key, value in summary["token_usage"].items())
        lines.append(f"  {usage}")
    return lines


def with_wait_brief(work_dir: Path, report: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Attach the job receipts and the current brief to a completed wait."""

    state = state_mod.load_state(work_dir) or {}
    summaries = [summarize_job(work_dir, job["id"], state=state) for job in report["jobs"]]
    current = brief.build(work_dir)
    lines = [line for summary in summaries for line in render_job_summary(summary)]
    rows = [{**job, "error": clip(job["error"]), "result": clip(job["result"])} for job in report["jobs"]]
    data = {**report, "jobs": rows, "job_summaries": summaries, "brief": current}
    return data, [*lines, *brief.render(current).splitlines()]
