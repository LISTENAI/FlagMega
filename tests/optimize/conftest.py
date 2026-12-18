# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Shared fixtures for the ``flagmega opt`` CPU tests."""

from __future__ import annotations

import copy
import hashlib
import json
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
import yaml

from flagmega.optimize import figures as figures_mod
from flagmega.optimize import hook as hook_mod
from flagmega.optimize import jobs as jobs_mod
from flagmega.optimize import profile as profile_mod
from flagmega.optimize import resources as resources_mod
from flagmega.optimize import state as state_mod
from flagmega.optimize import task as task_mod

BASE = datetime(2026, 1, 1, tzinfo=timezone.utc)
E2E_BOUNDARY = "end-to-end decode step, 128 generated tokens"
KERNEL_BOUNDARY = "attention decode kernel, batch 1, bf16, kernel time only"
HARDWARE = "NVIDIA GeForce RTX 5090"
#: A stand-in for the sha256 of a loop's artifact.json in state-level tests;
#: the CLI tests hash a real artifact.
FAKE_DIGEST = hashlib.sha256(b"artifact.json").hexdigest()


def at(hours: float = 0.0) -> str:
    return (BASE + timedelta(hours=hours)).isoformat().replace("+00:00", "Z")


def task_document(**overrides: Any) -> dict[str, Any]:
    document: dict[str, Any] = {
        "schema": task_mod.TASK_SCHEMA,
        "task": "demo",
        "work_dir": ".",
        "model": {"checkpoint": "/trusted/model", "precision": "fp8"},
        "device": {"vendor": "nvidia", "model": "RTX 5090", "count": 1},
        "workload": {"mode": "decode", "batch": 1, "prompt_len": 0, "gen_len": 128},
        "metric": {
            "name": "tokens_per_s",
            "direction": "higher",
            "unit": "tokens/s",
            "boundary": E2E_BOUNDARY,
        },
        "goal": {
            "target": 30.0,
            "sota": {"e2e_stack": "auto", "per_op_oracle": True, "ratio": 0.95},
        },
        "sota": {"allow_network": True, "candidates": [{"name": "vllm", "repo": "auto"}]},
        "budgets": {
            "stage1_hours": 24,
            "stage2_hours": 72,
            "max_big_loops": 12,
            "max_attempts_per_kernel": 4,
            "no_gain_rounds": 3,
            "max_parallel_jobs": 2,
            "noise_pct": 2.0,
        },
        "acceptance": {"numerics": "exact_or_spec_tolerance", "verifier": "async"},
        "stop": {"target_metric": 30.0, "no_gain_rounds": 3, "max_hours": 96},
    }
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(document.get(key), dict):
            document[key] = {**document[key], **value}
        else:
            document[key] = value
    return copy.deepcopy(document)


def make_measurement(**values: Any) -> dict[str, Any]:
    """A measurement whose value is the median of three runs around it."""

    document: dict[str, Any] = {
        "id": "m-1",
        "kind": "candidate",
        "metric": "tokens_per_s",
        "value": 20.0,
        "unit": "tokens/s",
        "boundary": E2E_BOUNDARY,
        "hardware": HARDWARE,
        "status": "verified",
    }
    document.update(values)
    if "runs" not in document:
        value = document["value"]
        document["runs"] = (
            [value * 0.999, value, value * 1.001] if isinstance(value, (int, float)) else [value]
        )
    if document["kind"] in ("candidate", "kernel_result") and "numerics" not in document:
        document["numerics"] = "pass"
    return document


def record_bench_job(
    work: Path,
    runs: list[float],
    *,
    runs_ms: list[float] | None = None,
    timed: bool = True,
    numerics: str | None = None,
    job_id: str | None = None,
    now: str | None = None,
) -> str:
    """Record one succeeded job whose ``runs.json`` holds ``runs``.

    A verified measurement cites this job, so the state machine can check the
    recorded runs against the raw file instead of trusting the command line.
    Unless ``timed`` is false the job also records one raw time per run; by
    default the time is chosen so the derived throughput equals the recorded
    value, which keeps a figure test that does not care about timing readable.
    """
    state = state_mod.load_state(work) or {}
    job_id = job_id or f"job-{len(state.get('jobs') or {}) + 1}"
    directory = jobs_mod.job_dir(work, job_id)
    directory.mkdir(parents=True, exist_ok=True)
    document: dict[str, Any] = {"command": "bench", "runs": list(runs), "unit": "tokens/s"}
    if timed:
        if runs_ms is not None:
            document["runs_ms"] = [float(item) for item in runs_ms]
        elif all(isinstance(value, (int, float)) and float(value) > 0 for value in runs):
            document["runs_ms"] = [1000.0 / float(value) for value in runs]
    (directory / "runs.json").write_text(json.dumps(document), encoding="utf-8")
    result: dict[str, Any] = {"status": "succeeded", "summary": "test benchmark"}
    if numerics is not None:
        result["numerics"] = numerics
    (directory / "result.json").write_text(json.dumps(result), encoding="utf-8")
    (directory / "done.json").write_text(
        json.dumps(
            {
                "schema": jobs_mod.DONE_SCHEMA,
                "job_id": job_id,
                "status": "succeeded",
                "exit_code": 0,
                "finished_at": now or "2026-01-01T00:00:00Z",
            }
        ),
        encoding="utf-8",
    )
    state_mod.apply_event(
        work,
        {
            "type": "record_job",
            "job_id": job_id,
            "action": "command",
            "label": "bench",
            "job_file": str(directory),
            "pid": 2**31 - 1,
        },
        now=now,
    )
    state_mod.apply_event(
        work,
        {"type": "job_finished", "job_id": job_id, "status": "succeeded", "exit_code": 0},
        now=now,
    )
    return job_id


def make_graph_trace(
    directory: Path,
    *,
    artifact_path: str,
    artifact_sha256: str,
    device: str,
    names: list[str],
    now: str | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Write a ``flagmega.graph-trace/v1`` file beside a profile, like capture does."""

    from flagmega.runtime.profiling.graph_trace import GRAPH_TRACE_FILENAME, GRAPH_TRACE_SCHEMA

    window = 10_000_000  # 10 ms: one profile step's device time
    share = window // max(len(names), 1)
    launches = [
        {
            "name": name,
            "start_ns": index * share,
            "end_ns": (index + 1) * share if index + 1 < len(names) else window,
        }
        for index, name in enumerate(names)
    ]
    document: dict[str, Any] = {
        "schema": GRAPH_TRACE_SCHEMA,
        "created_at": now or "2026-01-01T00:00:00Z",
        "artifact": {"path": artifact_path, "sha256": artifact_sha256},
        "device": {"model": device},
        "step": 1,
        "steps": 1,
        "clock": {"source": "CUDA events (test)", "resolution_ns": 500},
        "window_ns": [0, window],
        "launches": launches,
    }
    path = directory / GRAPH_TRACE_FILENAME
    path.write_bytes((json.dumps(document, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    return path, document


def graph_pin(path: Path, trace: dict[str, Any], *, sha256: str | None = None) -> dict[str, Any]:
    """The ``profile.graph`` pin capture records for the trace file."""

    return {
        "path": str(path),
        "sha256": sha256 or hashlib.sha256(path.read_bytes()).hexdigest(),
        "step": trace["step"],
        "steps": trace["steps"],
        "launches": len(trace["launches"]),
        "window_ns": list(trace["window_ns"]),
        "clock": dict(trace["clock"]),
    }


def make_kernel_trace(
    directory: Path,
    *,
    job_id: str,
    kernel: str,
    programs: list[str] | tuple[str, ...],
    artifact_path: str,
    job_dir: str | Path | None = None,
    artifact_sha256: str | None = None,
    device: str = HARDWARE,
    now: str | None = None,
    launches: list[int] | tuple[int, ...] | None = None,
) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    """Write a ``flagmega.kernel-trace/v1`` document like ``opt kernel trace`` does.

    ``directory`` is the output directory and, by default, the job directory the
    pin cites.  ``launches`` gives the number of back-to-back launches per
    program (one by default); each launch lasts 1 ms so the rebased window is
    easy to check.
    """

    from flagmega.optimize import kernel_trace as kernel_trace_mod
    from flagmega.runtime.profiling.graph_trace import GRAPH_TRACE_SCHEMA

    artifact = Path(artifact_path)
    if artifact_sha256 is None:
        manifest = artifact / "artifact.json"
        artifact_sha256 = (
            hashlib.sha256(manifest.read_bytes()).hexdigest() if manifest.is_file() else FAKE_DIGEST
        )
    names = [str(name) for name in programs]
    counts = list(launches) if launches is not None else [1] * len(names)
    if len(counts) != len(names):
        raise ValueError("launches must hold one count per program")
    raw: list[dict[str, Any]] = []
    cursor = 0
    for name, count in zip(names, counts):
        for _ in range(int(count)):
            raw.append({"name": name, "start_ns": cursor, "end_ns": cursor + 1_000_000})
            cursor += 1_000_000
    trace: dict[str, Any] = {
        "schema": GRAPH_TRACE_SCHEMA,
        "created_at": now or "2026-01-01T00:00:00Z",
        "artifact": {"path": str(artifact), "sha256": artifact_sha256},
        "device": {"model": device},
        "step": 1,
        "steps": 1,
        "clock": {"source": "CUDA events (test)", "resolution_ns": 500},
        "window_ns": [0, cursor],
        "launches": raw,
    }
    document = kernel_trace_mod.build_document(trace, kernel=kernel, programs=names)
    path = Path(directory) / kernel_trace_mod.KERNEL_TRACE_FILENAME
    pin = kernel_trace_mod.write_document(
        document,
        path,
        job={"id": job_id, "dir": str(job_dir) if job_dir is not None else str(Path(directory))},
    )
    return path, document, pin


def record_profile_job(
    work: Path,
    *,
    artifact: Path,
    digest: str,
    hotspots: list[str] | tuple[str, ...] = ("attn",),
    steps: int = 4,
    overhead_pct: float = 5.0,
    device: str = HARDWARE,
    ttgir: Path | None = None,
    job_id: str | None = None,
    now: str | None = None,
    graph: bool = True,
    graph_sha256: str | None = None,
    graph_artifact_sha256: str | None = None,
) -> tuple[str, Path]:
    """Record a succeeded capture job with a ``flagmega.profile/v1`` file in it.

    Pass ``job_id`` to write the document into a job that already exists,
    ``ttgir`` to pin an evidence directory at ``<job>/profile/ttgir``, and
    ``graph=False`` to omit the device timeline the way an older capture would.
    """

    if job_id is None:
        job_id = record_bench_job(work, [10.0, 10.0], now=now)
    directory = jobs_mod.job_dir(work, job_id)
    path = directory / "profile" / "profile.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    names = [str(name) for name in hotspots] or ["attn"]
    payload: dict[str, Any] = {
        "schema": profile_mod.PROFILE_SCHEMA,
        "created_at": now or "2026-01-01T00:00:00Z",
        "artifact": {"path": str(artifact), "sha256": digest},
        "device": {"model": device},
        "command": ["flagmega", "opt", "profile", "capture"],
        "job": {"id": job_id, "dir": str(directory)},
        "steps": steps,
        "warmup": 2,
        "top": 10,
        "threshold": 90.0,
        "control": {
            "unprofiled": {"runs": [10.0] * steps},
            "profiled": {"runs": [10.0 * (1.0 + overhead_pct / 100.0)] * steps},
        },
        "operators": [
            {"name": name, "calls": steps, "device_ms": 10.0 / len(names)}
            for name in names
        ],
    }
    if ttgir is not None:
        shutil.copytree(ttgir, path.parent / "ttgir", dirs_exist_ok=True)
        payload["ttgir"] = json.loads((ttgir / "manifest.json").read_text(encoding="utf-8"))
    if graph:
        trace_path, trace = make_graph_trace(
            path.parent,
            artifact_path=str(artifact),
            artifact_sha256=graph_artifact_sha256 or digest,
            device=device,
            names=names,
            now=now or "2026-01-01T00:00:00Z",
        )
        payload["graph"] = graph_pin(trace_path, trace, sha256=graph_sha256)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return job_id, path


class Harness:
    """Drive the state machine from a test without touching the CLI."""

    at = staticmethod(at)

    def __init__(self, work: Path, manifest: dict[str, Any]) -> None:
        self.work = work
        self.manifest = manifest
        self.state = state_mod.ensure_state(work, now=at(0))
        self._sequence = 0

    def next_id(self, prefix: str) -> str:
        self._sequence += 1
        return f"{prefix}-{self._sequence}"

    def apply(self, event: dict[str, Any], hours: float = 0.0) -> dict[str, Any]:
        self.state = state_mod.apply_event(self.work, event, now=at(hours))
        return self.state

    def job(
        self,
        runs: list[float],
        *,
        runs_ms: list[float] | None = None,
        timed: bool = True,
        numerics: str | None = None,
        hours: float = 0.0,
    ) -> str:
        """Record a succeeded job whose ``runs.json`` holds ``runs`` and its raw times."""

        return record_bench_job(
            self.work, runs, runs_ms=runs_ms, timed=timed, numerics=numerics, now=at(hours)
        )

    def _e2e(self, kind: str, values: dict[str, Any], hours: float = 0.0) -> dict[str, Any]:
        metric = self.manifest["metric"]
        values = dict(values)
        runs_ms = values.pop("runs_ms", None)
        timed = values.pop("timed", True)
        values.setdefault("metric", metric["name"])
        values.setdefault("unit", metric["unit"])
        values.setdefault("boundary", metric["boundary"])
        measurement = make_measurement(kind=kind, **values)
        if "job" not in measurement:
            measurement["job"] = self.job(
                measurement["runs"],
                runs_ms=runs_ms,
                timed=timed,
                numerics=measurement.get("numerics"),
                hours=hours,
            )
        return measurement

    def baseline(self, hours: float = 0.0, **values: Any) -> dict[str, Any]:
        artifact_dir = self.work / "artifact"
        artifact_dir.mkdir(parents=True, exist_ok=True)
        (artifact_dir / "artifact.json").write_bytes(b"artifact.json")
        values.setdefault("id", "baseline-1")
        values.setdefault("value", 20.0)
        values.setdefault("artifact_sha256", FAKE_DIGEST)
        return self.apply(
            {"type": "record_measurement", "measurement": self._e2e("baseline", values, hours)}, hours
        )

    def sota_e2e(self, hours: float = 0.0, **values: Any) -> dict[str, Any]:
        values.setdefault("id", "sota-e2e-1")
        values.setdefault("value", 40.0)
        return self.apply(
            {"type": "record_measurement", "measurement": self._e2e("sota_e2e", values, hours)}, hours
        )

    def candidate(self, value: float, hours: float = 0.0, **values: Any) -> dict[str, Any]:
        values.setdefault("id", f"cand-{len(self.state['measurements']['candidates']) + 1}")
        values["value"] = value
        return self.apply(
            {"type": "record_measurement", "measurement": self._e2e("candidate", values, hours)}, hours
        )

    def plan_kernel(
        self,
        kernel: str,
        *,
        sota_value: float = 1.0,
        spec: str = "v1",
        no_sota: bool = False,
        note: str = "",
        covers: list[str] | None = None,
    ) -> dict[str, Any]:
        entry: dict[str, Any] = {"id": kernel, "spec": spec, "note": note}
        if covers is not None:
            entry["covers"] = covers
        if no_sota:
            entry["no_sota"] = True
            entry["no_sota_reason"] = "searched vllm, sglang, tensorrt-llm, llama.cpp: no fused equivalent"
        else:
            entry["sota"] = make_measurement(
                id=f"sota-{kernel}",
                kind="sota_per_op",
                kernel=kernel,
                metric="latency_ms",
                unit="ms",
                direction="lower",
                boundary=KERNEL_BOUNDARY,
                value=sota_value,
                runs=[sota_value, sota_value],
            )
        return entry

    def ensure_attempt(self, kernel: str, hours: float = 0.0) -> None:
        record = (self.state.get("kernels") or {}).get(kernel) or {}
        loop = self.state.get("loop") or {}
        if record and (record.get("attempts_loop") != loop.get("id") or not record.get("attempts")):
            self.attempt(kernel, hours)

    def kernel_result(
        self,
        kernel: str,
        value: float,
        hours: float = 0.0,
        *,
        attempt: bool = True,
        **values: Any,
    ) -> dict[str, Any]:
        """Record a kernel result, opening an attempt first unless ``attempt`` is false."""

        if attempt:
            self.ensure_attempt(kernel, hours)
        values.setdefault("id", self.next_id(f"{kernel}-result"))
        values.setdefault("metric", "latency_ms")
        values.setdefault("unit", "ms")
        values.setdefault("direction", "lower")
        values.setdefault("boundary", KERNEL_BOUNDARY)
        values["value"] = value
        measurement = make_measurement(kind="kernel_result", kernel=kernel, **values)
        if "job" not in measurement:
            measurement["job"] = self.job(
                measurement["runs"], numerics=measurement.get("numerics"), hours=hours
            )
        return self.apply(
            {
                "type": "record_measurement",
                "measurement": measurement,
            },
            hours,
        )

    def start(self, hours: float = 0.0) -> dict[str, Any]:
        return self.apply({"type": "start_loop"}, hours)

    def begin(self, hours: float = 0.0) -> dict[str, Any]:
        """Leave BASELINE once the s0 gate passes."""

        return self.apply({"type": "start_stage1"}, hours)

    def profile(
        self,
        hours: float = 0.0,
        hotspots: list[str] | tuple[str, ...] = (),
        *,
        steps: int = 4,
        overhead_pct: float = 10.0,
        device: str = "NVIDIA GeForce RTX 5090",
        artifact_sha256: str = FAKE_DIGEST,
        artifact_path: str | None = None,
        graph: bool = True,
        graph_sha256: str | None = None,
        graph_artifact_sha256: str | None = None,
    ) -> dict[str, Any]:
        """A tool-shaped profile: a succeeded job, its receipt, and its file."""

        names = [str(name) for name in hotspots] or ["attn"]
        job_id = self.job([10.0, 10.0], hours=hours)
        directory = self.work / ".local" / "optimize" / "jobs" / job_id
        output = directory / "profile"
        output.mkdir(parents=True, exist_ok=True)
        path = output / "profile.json"
        resolved = artifact_path or str(self.work / "artifact")
        document = {
            "schema": profile_mod.PROFILE_SCHEMA,
            "created_at": at(hours),
            "artifact": {
                "path": resolved,
                "sha256": artifact_sha256,
            },
            "device": {"model": device},
            "command": ["flagmega", "opt", "profile", "capture"],
            "job": {"id": job_id, "dir": str(directory)},
            "steps": steps,
            "warmup": 2,
            "top": 10,
            "threshold": 90.0,
            "control": {
                "unprofiled": {"runs": [10.0] * steps},
                "profiled": {"runs": [10.0 * (1.0 + overhead_pct / 100.0)] * steps},
            },
            "operators": [
                {"name": name, "calls": steps, "device_ms": 10.0 / len(names)}
                for name in names
            ],
        }
        if graph:
            trace_path, trace = make_graph_trace(
                output,
                artifact_path=resolved,
                artifact_sha256=graph_artifact_sha256 or artifact_sha256,
                device=device,
                names=names,
                now=at(hours),
            )
            document["graph"] = graph_pin(trace_path, trace, sha256=graph_sha256)
        path.write_text(json.dumps(document), encoding="utf-8")
        return self.apply(
            {
                "type": "record_profile",
                "profile": document,
                "path": str(path),
                "job": job_id,
            },
            hours,
        )

    def analysis(
        self,
        findings: list[dict[str, Any]] | None = None,
        *,
        subject: str = "artifact",
        hours: float = 0.0,
        artifact_sha256: str | None = None,
    ) -> dict[str, Any]:
        """Record a clean (or given) analysis against the frozen ruleset."""

        from flagmega.analyze.engine import build_ruleset, select_packs
        from flagmega.analyze.model import finding_fingerprint

        records = (self.state.get("analysis") or {}).get("ruleset") or {}
        ruleset = records.get(subject) or build_ruleset(select_packs(subject=subject))
        digest = artifact_sha256 or (self.state["measurements"].get("baseline") or {}).get(
            "artifact_sha256") or FAKE_DIGEST
        prepared = []
        for item in findings or []:
            row = dict(item)
            if "fingerprint" not in row:
                row["fingerprint"] = finding_fingerprint(
                    row["rule"], row["location"], row["evidence"])
            prepared.append(row)
        return self.apply(
            {
                "type": "record_analysis",
                "subject": subject,
                "ruleset": ruleset,
                "document_sha256": "a" * 64,
                "artifact_sha256": digest,
                "findings": prepared,
            },
            hours,
        )

    def plan(
        self,
        kernels: list[dict[str, Any]],
        hours: float = 0.0,
        unplanned: dict[str, str] | None = None,
        **extra: Any,
    ) -> dict[str, Any]:
        for entry in kernels:
            sota = entry.get("sota")
            if isinstance(sota, dict) and "job" not in sota:
                sota["job"] = self.job(sota.get("runs") or [], hours=hours)
        plan: dict[str, Any] = {"kernels": kernels, **extra}
        if unplanned is not None:
            plan["unplanned"] = unplanned
        return self.apply({"type": "record_plan", "plan": plan}, hours)

    def advance(self, to: str, hours: float = 0.0) -> dict[str, Any]:
        return self.apply({"type": "advance_stage", "to": to}, hours)

    def attempt(self, kernel: str, hours: float = 0.0) -> dict[str, Any]:
        return self.apply({"type": "start_attempt", "kernel": kernel}, hours)

    def artifact(
        self, verified: bool = True, hours: float = 0.0, digest: str = FAKE_DIGEST, **qualification: Any,
    ) -> dict[str, Any]:
        return self.apply(
            {
                "type": "record_artifact",
                "path": str(self.work / "artifact"),
                "artifact_sha256": digest,
                "verify_exit_code": 0 if verified else 50,
                "verified": verified,
                "generalization": {"ok": True, "summary": "ok"},
                "architecture": {"ok": True, "summary": "ok"},
                **qualification,
            },
            hours,
        )

    def close(self, outcome: str, rationale: str = "recorded reason", hours: float = 0.0) -> dict[str, Any]:
        # `opt decide` refreshes the figures before a loop may close.
        self.figures(hours)
        return self.apply({"type": "close_loop", "outcome": outcome, "rationale": rationale}, hours)

    def block(self, question: str, options: list[str], hours: float = 0.0) -> dict[str, Any]:
        return self.apply({"type": "block", "question": question, "options": options}, hours)

    def unblock(self, answer: str, hours: float = 0.0, **extra: Any) -> dict[str, Any]:
        return self.apply({"type": "unblock", "answer": answer, **extra}, hours)

    def finish(self, reason: str, hours: float = 0.0) -> dict[str, Any]:
        return self.apply({"type": "finish", "reason": reason}, hours)

    def report(self, path: str = "report.md", hours: float = 0.0) -> dict[str, Any]:
        # `opt report` records the file, then refreshes the figures.
        result = self.apply({"type": "record_report", "path": path}, hours)
        self.figures(hours)
        return result

    def figures(self, hours: float = 0.0) -> dict[str, Any]:
        """Collect the run's figures the way `opt figures collect` does."""

        report = figures_mod.collect(self.work)
        self.state = state_mod.load_state(self.work) or self.state
        return report

    def to_kernel_loops(
        self,
        kernels: list[dict[str, Any]] | None = None,
        *,
        hours: float = 0.0,
    ) -> dict[str, Any]:
        """Start a loop and stop at KERNEL_LOOPS with ``kernels`` planned."""

        planned = kernels if kernels is not None else [self.plan_kernel("k")]
        self.start(hours)
        self.profile(hours, hotspots=[str(entry["id"]) for entry in planned])
        self.advance("GRAPH_PLAN", hours)
        self.analysis(hours=hours)
        self.plan(planned, hours)
        self.advance("KERNEL_LOOPS", hours)
        return self.state

    def kernel_trace(
        self,
        kernel: str,
        programs: list[str] | tuple[str, ...] | None = None,
        hours: float = 0.0,
        *,
        job_id: str | None = None,
        artifact_sha256: str = FAKE_DIGEST,
        device: str = HARDWARE,
        launches: list[int] | tuple[int, ...] | None = None,
    ) -> dict[str, Any]:
        """Record a pinned kernel trace for ``kernel``, produced by a succeeded job."""

        record = (self.state.get("kernels") or {}).get(kernel) or {}
        if programs is None:
            names = [str(item) for item in record.get("covers") or [kernel]]
        else:
            names = [str(item) for item in programs]
        if job_id is None:
            job_id = self.job([1.0, 1.0], hours=hours)
        directory = self.work / ".local" / "optimize" / "jobs" / job_id
        _, _, pin = make_kernel_trace(
            directory,
            job_id=job_id,
            kernel=kernel,
            programs=names,
            artifact_path=str(self.work / "artifact"),
            artifact_sha256=artifact_sha256,
            device=device,
            now=at(hours),
            launches=launches,
        )
        return self.apply({"type": "record_kernel_trace", "kernel": kernel, "trace": pin}, hours)

    def integrate(self, hours: float = 0.0) -> dict[str, Any]:
        """Pin a trace for every accepted kernel that lacks one, then advance."""

        from flagmega.optimize import gates as gates_mod

        for row in gates_mod.kernel_rows(self.state):
            if row["ok"] and not ((self.state.get("kernels") or {}).get(row["id"]) or {}).get("trace"):
                self.kernel_trace(row["id"], hours=hours)
        return self.advance("INTEGRATE", hours)

    def loop(
        self,
        *,
        kernel: str = "k_attn",
        sota_ms: float = 1.0,
        best_ms: float | None = 1.0,
        value: float = 38.0,
        spec: str = "v1",
        no_sota: bool = False,
        status: str = "verified",
        hours: float = 0.0,
        **candidate_values: Any,
    ) -> dict[str, Any]:
        """Drive one committed loop from PROFILE to DECIDE."""

        self.to_kernel_loops(
            [self.plan_kernel(kernel, sota_value=sota_ms, spec=spec, no_sota=no_sota)], hours=hours
        )
        if not no_sota and best_ms is not None:
            self.kernel_result(kernel, best_ms, hours)
        self.integrate(hours)
        self.artifact(hours=hours)
        self.advance("VERIFY_MEASURE", hours)
        self.candidate(value, hours, status=status, **candidate_values)
        self.advance("DECIDE", hours)
        return self.state


@pytest.fixture(autouse=True)
def lease_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Keep GPU leases inside the test's tmp dir instead of the host-wide default.

    A work directory exported by the developer's shell must not steer discovery.
    """

    path = tmp_path / "leases"
    monkeypatch.setenv(resources_mod.LEASE_DIR_ENV, str(path))
    monkeypatch.delenv(hook_mod.WORK_ENV, raising=False)
    monkeypatch.delenv("CLAUDE_PROJECT_DIR", raising=False)
    monkeypatch.delenv(hook_mod.PYTHON_ENV, raising=False)
    return path


@pytest.fixture
def harness(tmp_path: Path):
    booted = {"count": 0}

    def _boot(**overrides: Any) -> Harness:
        booted["count"] += 1
        work = tmp_path / f"run{booted['count']}"
        manifest = task_document(**overrides)
        path = work / ".local" / "optimize" / "task.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(manifest, sort_keys=True), encoding="utf-8")
        task_mod.freeze_task(work)
        return Harness(work, manifest)

    return _boot


@pytest.fixture
def manifest():
    return task_document


@pytest.fixture
def measure():
    return make_measurement


@pytest.fixture
def when():
    return at


@pytest.fixture(scope="session")
def built_artifact(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A real verified executable artifact with generated kernels; tests never modify it."""

    from flagmega.artifacts import write_artifact
    from tests.codegen.triton.test_program_source_cache import compile_pair

    root = tmp_path_factory.mktemp("opt-artifact")
    return write_artifact(
        compile_pair("tir.dense_matmul.packed_k_major_mma"),
        root / "artifact",
        target="nvidia-sm90",
        emit_executable=True,
    )
