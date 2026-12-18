# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""The run state machine behind ``flagmega opt``.

``optimize/state/events.jsonl`` is the append-only history and the source of
truth; ``run.json`` is a snapshot of it.  Every mutation goes through
:func:`apply_event`, which takes an exclusive ``flock``, refuses transitions
that are illegal for the recorded phase and stage, appends and fsyncs the
event, and only then rewrites the snapshot.  A snapshot that lags the log is
repaired by replaying the missing events, so a crash between the two writes
loses nothing and never leaves a transition without its event.
"""

from __future__ import annotations

import copy
import fcntl
import hashlib
import json
import logging
import math
import os
import re
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Mapping, MutableMapping, cast

from flagmega.optimize import clock, evidence, gates, hook
from flagmega.optimize import kernel_trace as kernel_trace_mod
from flagmega.optimize import profile as profile_mod
from flagmega.optimize.errors import DecisionRequired, StateError, TaskError
from flagmega.optimize.task import (
    atomic_write_text,
    freeze_task,
    frozen_path,
    load_frozen,
    load_task,
    optimize_dir,
    task_path,
    task_sha256,
)

STATE_SCHEMA = "flagmega.optimize.run/v2"
EVENT_SCHEMA = "flagmega.optimize.event/v1"
_LOG = logging.getLogger(__name__)

PHASES = ("BASELINE", "S1", "S2", "BLOCKED_USER", "DONE")
STAGES = ("PROFILE", "GRAPH_PLAN", "KERNEL_LOOPS", "INTEGRATE", "VERIFY_MEASURE", "DECIDE")
MEASUREMENT_KINDS = ("baseline", "sota_e2e", "candidate", "sota_per_op", "kernel_result")
MEASUREMENT_STATUSES = ("provisional", "verified", "disputed")
KERNEL_STATUSES = ("open", "qualified", "measured", "no_sota")
JOB_STATUSES = ("running", "succeeded", "failed", "cancelled")
STOP_VERDICTS = ("target_met", "no_gain", "budget")

_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")

_MEASUREMENT_KEYS = {
    "id",
    "kind",
    "metric",
    "value",
    "statistic",
    "unit",
    "boundary",
    "hardware",
    "software",
    "precision",
    "workload",
    "runs",
    "runs_document",
    "runs_ms",
    "status",
    "at",
    "note",
    "candidate_id",
    "kernel",
    "numerics",
    "job",
    "verified_by",
    "verified_at",
    "direction",
    "artifact_sha256",
}

_PLAN_KERNEL_KEYS = {"id", "note", "sota", "no_sota", "no_sota_reason", "spec", "covers"}

#: Events a paused run still accepts: the answer itself, bookkeeping for jobs
#: that were already running, and the asynchronous verifier.
_BLOCKED_EVENTS = {
    "unblock",
    "waive_gate",
    "finish",
    "record_job",
    "job_launched",
    "job_finished",
    "verify_measurement",
    "record_gate",
}
_DONE_EVENTS = {
    "record_report",
    "record_profile",
    "record_job",
    "job_launched",
    "job_finished",
    "record_gate",
    "publish_artifact",
}


# ---------------------------------------------------------------------------
# small validators

def _require(condition: bool, message: str) -> None:
    if not condition:
        raise StateError(message)


def _nonempty(value: Any, name: str) -> str:
    _require(isinstance(value, str) and bool(value.strip()), f"{name} must be a non-empty string")
    return value.strip()


def _identifier(value: Any, name: str) -> str:
    text = _nonempty(value, name)
    _require(bool(_IDENTIFIER.match(text)), f"{name} must match {_IDENTIFIER.pattern}")
    return text


def _flag(value: Any, name: str) -> bool:
    _require(type(value) is bool, f"{name} must be true or false")
    return bool(value)


def _number(value: Any, name: str) -> float:
    _require(
        type(value) in (int, float) and math.isfinite(value),
        f"{name} must be a finite number",
    )
    return float(value)


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    _require(isinstance(value, Mapping), f"{name} must be a mapping")
    return value


def _string_list(value: Any, name: str) -> list[str]:
    _require(isinstance(value, list), f"{name} must be a list")
    return [_nonempty(item, f"{name}[]") for item in value]


# ---------------------------------------------------------------------------
# filesystem layout

def state_dir(work_dir: str | Path) -> Path:
    return optimize_dir(work_dir) / "state"


def state_path(work_dir: str | Path) -> Path:
    return state_dir(work_dir) / "run.json"


def events_path(work_dir: str | Path) -> Path:
    return state_dir(work_dir) / "events.jsonl"


def lock_path(work_dir: str | Path) -> Path:
    return state_dir(work_dir) / "lock"


@contextmanager
def _locked(work_dir: str | Path) -> Iterator[None]:
    while True:
        path = lock_path(work_dir)
        try:
            # Never recreate a legacy run that has just been moved.
            legacy = Path(work_dir) / hook.WORK_DIR_NAME
            path.parent.mkdir(parents=path.parent.parent != legacy, exist_ok=True)
            handle = path.open("a", encoding="utf-8")
        except FileNotFoundError:
            if path != lock_path(work_dir):
                continue
            raise
        with handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            # A waiter may have opened the same lock before migrate-layout moved it.
            if path == lock_path(work_dir):
                yield
                return


# ---------------------------------------------------------------------------
# state construction

def new_state(task: Mapping[str, Any], now: str | None = None, work_dir: str | Path | None = None) -> dict[str, Any]:
    at = now or clock.utcnow()
    budgets = task["budgets"]
    policy = {
        "metric": task["metric"]["name"],
        "unit": task["metric"]["unit"],
        "boundary": task["metric"]["boundary"],
        "precision": task["model"]["precision"],
        "direction": task["metric"]["direction"],
        "ratio": float(task["goal"]["sota"]["ratio"]),
        "target": task["stop"].get("target_metric"),
        "noise_pct": float(budgets.get("noise_pct", 2.0)),
        "stage1_hours": float(budgets["stage1_hours"]),
        "stage2_hours": float(budgets["stage2_hours"]),
        "max_big_loops": int(budgets["max_big_loops"]),
        "max_attempts_per_kernel": int(budgets["max_attempts_per_kernel"]),
        "max_parallel_jobs": int(budgets.get("max_parallel_jobs", 2)),
        "no_gain_rounds": int(task["stop"]["no_gain_rounds"]),
        "max_hours": float(task["stop"]["max_hours"]),
        "verifier": task["acceptance"]["verifier"],
        "device": dict(task["device"]),
        "workload": dict(task["workload"]),
    }
    return {
        "schema": STATE_SCHEMA,
        "task": task["task"],
        "task_sha256": task_sha256(task),
        "work_dir": str(Path(work_dir).resolve()) if work_dir is not None else None,
        "revision": 0,
        "created_at": at,
        "updated_at": at,
        "phase": "BASELINE",
        "stage": None,
        "loop": None,
        "loop_seq": 0,
        "blocked_from": None,
        "policy": policy,
        "budget": {
            "big_loops": 0,
            "s1_loops": 0,
            "s2_loops": 0,
            "no_gain_rounds": 0,
            "stage1_started_at": None,
            "stage2_started_at": None,
            "stage1_extra_hours": 0.0,
            "stage2_extra_hours": 0.0,
            "paused_hours": 0.0,
            "paused_s1_hours": 0.0,
            "paused_s2_hours": 0.0,
        },
        "measurements": {
            "baseline": None,
            "sota_e2e": None,
            "best": None,
            "top": None,
            "candidates": [],
        },
        "kernels": {},
        "kernel_archive": {},
        "plan": None,
        "profile": None,
        "analysis": {
            "selection": copy.deepcopy(dict(task.get("analysis") or {})),
            "ruleset": {},
            "records": {},
            "findings": {},
        },
        "gates": {},
        "diagnostics": {},
        "waivers": {},
        "trace_waivers": [],
        "jobs": {},
        "questions": [],
        "history": [],
        "artifacts": {"loops": {}},
        "report": None,
        "stop_reason": None,
        "stop_kind": None,
    }


# ---------------------------------------------------------------------------
# measurements

def _measurement_ids(state: Mapping[str, Any]) -> set[str]:
    ids: set[str] = set()
    measurements = state.get("measurements") or {}
    for kind in ("baseline", "sota_e2e"):
        item = measurements.get(kind)
        if isinstance(item, Mapping):
            ids.add(str(item.get("id")))
    for item in measurements.get("candidates") or []:
        ids.add(str(item.get("id")))
    records = [
        *(state.get("kernels") or {}).values(),
        *(state.get("kernel_archive") or {}).values(),
    ]
    for record in records:
        if isinstance(record.get("sota"), Mapping):
            ids.add(str(record["sota"].get("id")))
        for item in record.get("results") or []:
            ids.add(str(item.get("id")))
    return ids


def _job_evidence(
    state: Mapping[str, Any],
    measurement: Mapping[str, Any],
    loop_id: str | None = None,
) -> list[float] | None:
    """A verified measurement must cite the succeeded job that produced it.

    The worker's ``done.json`` is the completion receipt, ``runs.json`` is the
    raw record, and a ``result.json`` numerical verdict must agree.  The job
    must also belong to the loop whose artifact or kernel it proves.
    """

    job_id = str(measurement.get("job") or "").strip()
    _require(
        bool(job_id),
        "a verified measurement must cite the job that produced it (`--job`); "
        "dispatch the timing run first",
    )
    jobs = state.get("jobs") or {}
    _require(job_id in jobs, f"measurement cites job {job_id!r}, which was never recorded")
    job = jobs[job_id]
    _require(
        job.get("status") == "succeeded",
        f"job {job_id!r} ended as {job.get('status')!r}; a verified measurement needs a succeeded job",
    )
    if loop_id is not None:
        _require(
            job.get("loop") == loop_id,
            f"job {job_id!r} was dispatched in loop {job.get('loop')!r}, not in loop {loop_id!r}",
        )
    directory_text = str(job.get("job_file") or "").strip()
    _require(bool(directory_text), f"job {job_id!r} recorded no job directory; its runs cannot be checked")
    directory = Path(directory_text)

    receipt_path = directory / "done.json"
    _require(receipt_path.is_file(), f"{receipt_path}: the worker receipt is missing")
    try:
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise StateError(f"{receipt_path}: cannot read the worker receipt: {error}") from error
    _require(isinstance(receipt, Mapping), f"{receipt_path}: the worker receipt must be an object")
    _require(
        receipt.get("job_id") == job_id,
        f"{receipt_path}: it names job {receipt.get('job_id')!r}, not {job_id!r}",
    )
    _require(
        receipt.get("status") == "succeeded",
        f"{receipt_path}: the worker ended as {receipt.get('status')!r}",
    )
    _require(
        receipt.get("exit_code") == 0,
        f"{receipt_path}: the worker exited {receipt.get('exit_code')!r}",
    )

    runs_document = measurement.get("runs_document")
    runs_path = directory / "runs.json"
    if runs_document is not None:
        relative = Path(runs_document)
        runs_path = (directory / relative).resolve()
        _require(
            not relative.is_absolute() and ".." not in relative.parts
            and runs_path.is_relative_to(directory.resolve()),
            "measurement.runs_document must be a relative path inside the cited job directory",
        )
    _require(runs_path.is_file(), f"{runs_path}: the worker recorded no {runs_document or 'runs.json'}")
    try:
        document = json.loads(runs_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise StateError(f"{runs_path}: cannot read the job's runs: {error}") from error
    raw = document.get("runs") if isinstance(document, Mapping) else None
    if not isinstance(raw, list):
        raise StateError(f"{runs_path}: runs must be a list of timing runs")
    _require(
        len(raw) == len(measurement["runs"]),
        f"{runs_path}: the job recorded {len(raw)} run(s); "
        f"the measurement has {len(measurement['runs'])}",
    )
    for index, (recorded, claimed) in enumerate(zip(raw, measurement["runs"])):
        _require(
            gates.same_value(_number(recorded, f"{runs_path}:runs[{index}]"), claimed),
            f"{runs_path}: run {index + 1} is {recorded}, not {claimed:g}",
        )
    timings: list[float] | None = None
    recorded_timings = document.get("runs_ms")
    if recorded_timings is not None:
        _require(
            isinstance(recorded_timings, list),
            f"{runs_path}: runs_ms must be a list of per-run times in ms",
        )
        _require(
            len(recorded_timings) == len(raw),
            f"{runs_path}: runs_ms must list one timing per run; "
            f"it has {len(recorded_timings)}, the runs {len(raw)}",
        )
        timings = []
        for index, item in enumerate(recorded_timings):
            value = _number(item, f"{runs_path}:runs_ms[{index + 1}]")
            _require(
                value > 0,
                f"{runs_path}: runs_ms[{index + 1}] must be a positive finite number, got {item!r}",
            )
            timings.append(value)
    environment = document.get("environment")
    gpu = environment.get("gpu") if isinstance(environment, Mapping) else None
    if isinstance(gpu, str) and gpu.strip():
        _require(
            gates.hardware_ok({"hardware": gpu}, gates.policy_of(state)),
            f"{runs_path}: the job ran on {gpu!r}, not the task device",
        )

    if "numerics" in measurement:
        result_path = directory / "result.json"
        _require(result_path.is_file(), f"{result_path}: this measurement needs the job's numerical verdict")
        try:
            result = json.loads(result_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise StateError(f"{result_path}: cannot read the job's result: {error}") from error
        _require(isinstance(result, Mapping), f"{result_path}: the result must be an object")
        _require("numerics" in result, f"{result_path}: the job recorded no numerical verdict")
        _require(
            result.get("numerics") == measurement["numerics"],
            f"{result_path}: the job reported numerics {result.get('numerics')!r}, "
            f"not {measurement['numerics']!r}",
        )
    return timings


def _measurement_records(state: Mapping[str, Any]):
    """Every measurement the state holds, including the derived ``best`` copies."""

    measurements = state.get("measurements") or {}
    for key in ("baseline", "sota_e2e", "best", "top"):
        item = measurements.get(key)
        if isinstance(item, Mapping):
            yield item
    for item in measurements.get("candidates") or []:
        if isinstance(item, Mapping):
            yield item
    for record in [
        *(state.get("kernels") or {}).values(),
        *((state.get("kernel_archive") or {}).values()),
    ]:
        if not isinstance(record, Mapping):
            continue
        if isinstance(record.get("sota"), Mapping):
            yield record["sota"]
        for item in record.get("results") or []:
            if isinstance(item, Mapping):
                yield item


def attach_timing_evidence(state: dict[str, Any]) -> dict[str, Any]:
    """Attach the job's raw timings to every verified measurement that lacks them.

    A measurement recorded before the state kept per-run times still cites the
    job that produced it; the collector re-reads that job's ``runs.json`` once
    and pins the values in the figure snapshot, so a throughput figure never
    depends on a number typed in after the fact.
    """

    for measurement in _measurement_records(state):
        if measurement.get("status") != "verified" or "runs_ms" in measurement:
            continue
        if not str(measurement.get("job") or "").strip():
            continue
        kind = measurement.get("kind")
        loop_id = measurement.get("loop") if kind in ("candidate", "kernel_result", "sota_per_op") else None
        timings = _job_evidence(state, measurement, loop_id)
        if timings is not None:
            cast(MutableMapping[str, Any], measurement)["runs_ms"] = timings
    return state


def normalize_measurement(
    state: Mapping[str, Any],
    raw: Any,
    now: str | None = None,
) -> dict[str, Any]:
    """Validate one measurement and return the subset the workflow keeps.

    The comparison ``value`` is always the declared ``statistic`` (median by
    default) of the recorded ``runs``; a supplied value must agree with it.
    """

    at = now or clock.utcnow()
    document = _mapping(raw, "measurement")
    unknown = sorted(set(document) - _MEASUREMENT_KEYS)
    _require(not unknown, f"measurement has unknown key(s): {', '.join(unknown)}")

    measurement: dict[str, Any] = {
        "id": _identifier(document.get("id"), "measurement.id"),
        "kind": _nonempty(document.get("kind"), "measurement.kind"),
        "metric": _nonempty(document.get("metric"), "measurement.metric"),
        "unit": _nonempty(document.get("unit"), "measurement.unit"),
        "boundary": _nonempty(document.get("boundary"), "measurement.boundary"),
        "hardware": _nonempty(document.get("hardware"), "measurement.hardware"),
        "status": _nonempty(document.get("status"), "measurement.status"),
        "at": str(document.get("at") or at),
    }
    kind = measurement["kind"]
    _require(kind in MEASUREMENT_KINDS, f"measurement.kind must be one of {', '.join(MEASUREMENT_KINDS)}")
    _require(
        measurement["status"] in MEASUREMENT_STATUSES,
        f"measurement.status must be one of {', '.join(MEASUREMENT_STATUSES)}",
    )

    runs = document.get("runs")
    _require(isinstance(runs, list) and bool(runs), "measurement.runs must be a non-empty list of timing runs")
    measurement["runs"] = [_number(item, "measurement.runs[]") for item in cast(list, runs)]
    statistic = str(document.get("statistic") or "median")
    _require(statistic in gates.STATISTICS, f"measurement.statistic must be one of {', '.join(gates.STATISTICS)}")
    measurement["statistic"] = statistic
    derived = gates.summarize(measurement["runs"], statistic)
    if "value" in document:
        value = _number(document.get("value"), "measurement.value")
        _require(
            gates.same_value(value, derived),
            f"measurement.value {value:g} is not the {statistic} of its runs ({derived:g})",
        )
    measurement["value"] = derived
    if "runs_ms" in document:
        timings = document["runs_ms"]
        _require(isinstance(timings, list), "measurement.runs_ms must be a list of per-run times in ms")
        _require(
            len(timings) == len(measurement["runs"]),
            "measurement.runs_ms must list one timing per run",
        )
        measurement["runs_ms"] = [_number(item, "measurement.runs_ms[]") for item in timings]
        _require(all(item > 0 for item in measurement["runs_ms"]), "measurement.runs_ms must be positive")
    if measurement["status"] == "verified":
        _require(
            len(measurement["runs"]) >= gates.MIN_RUNS,
            f"a verified measurement needs at least {gates.MIN_RUNS} runs",
        )

    policy = gates.policy_of(state)
    if "direction" in document:
        _require(document["direction"] in ("higher", "lower"), "measurement.direction must be higher or lower")
        measurement["direction"] = document["direction"]

    if kind in gates.E2E_KINDS:
        _require(
            measurement["metric"] == policy["metric"],
            f"measurement.metric {measurement['metric']!r} does not match the task metric {policy['metric']!r}",
        )
        _require(
            measurement["unit"] == policy["unit"],
            f"measurement.unit {measurement['unit']!r} does not match the task unit {policy['unit']!r}",
        )
        _require(
            measurement["boundary"] == policy["boundary"],
            f"measurement.boundary {measurement['boundary']!r} does not match the task boundary "
            f"{policy['boundary']!r}",
        )
        _require(
            measurement.get("direction", policy["direction"]) == policy["direction"],
            f"measurement.direction must match the task direction {policy['direction']!r}",
        )
        measurement["direction"] = policy["direction"]
    else:
        _require(
            "direction" in measurement,
            "a per-operator measurement must state its direction (lower for latency)",
        )

    if kind in ("candidate", "kernel_result"):
        numerics = document.get("numerics")
        _require(numerics in ("pass", "fail"), "candidate and kernel measurements must set numerics to pass or fail")
        measurement["numerics"] = numerics
    elif "numerics" in document:
        _require(document["numerics"] in ("pass", "fail"), "measurement.numerics must be pass or fail")
        measurement["numerics"] = document["numerics"]

    if kind in gates.KERNEL_KINDS:
        measurement["kernel"] = _identifier(document.get("kernel"), "measurement.kernel")
    elif "kernel" in document:
        measurement["kernel"] = _identifier(document["kernel"], "measurement.kernel")

    for key in ("software", "precision", "workload", "note", "candidate_id", "job", "verified_by"):
        if key in document:
            measurement[key] = _nonempty(document[key], f"measurement.{key}")
    if "runs_document" in document:
        _require("job" in measurement, "measurement.runs_document requires a cited job (`--job`)")
        measurement["runs_document"] = _nonempty(document["runs_document"], "measurement.runs_document")
    if "verified_at" in document:
        measurement["verified_at"] = _nonempty(document["verified_at"], "measurement.verified_at")
    if "artifact_sha256" in document:
        digest = _nonempty(document["artifact_sha256"], "measurement.artifact_sha256")
        _require(bool(_SHA256.match(digest)), "measurement.artifact_sha256 must be a sha256 hex digest")
        measurement["artifact_sha256"] = digest

    if measurement["status"] == "disputed":
        _require("note" in measurement, "a disputed measurement needs a note explaining the dispute")
    if measurement["status"] == "verified":
        loop_id = None
        if kind in ("candidate", "kernel_result", "sota_per_op"):
            loop_id = str((state.get("loop") or {}).get("id") or "")
        if kind == "sota_per_op" and state.get("phase") == "S2":
            job = (state.get("jobs") or {}).get(measurement.get("job")) or {}
            job_loop = job.get("loop")
            if job_loop and job_loop != loop_id and any(
                entry.get("loop") == job_loop for entry in state.get("history") or []
            ):
                loop_id = job_loop
                measurement["loop"] = job_loop
        timings = _job_evidence(state, measurement, loop_id)
        if timings is not None:
            measurement["runs_ms"] = timings
        else:
            measurement.pop("runs_ms", None)
    elif "job" in measurement:
        _require(
            measurement["job"] in (state.get("jobs") or {}),
            f"measurement cites job {measurement['job']!r}, which was never recorded",
        )
    return measurement


def _beats(direction: str, candidate: Mapping[str, Any], current: Mapping[str, Any] | None) -> bool:
    if current is None:
        return True
    if direction == "higher":
        return float(candidate["value"]) > float(current["value"])
    return float(candidate["value"]) < float(current["value"])


def _shippable(state: Mapping[str, Any], measurement: Mapping[str, Any]) -> bool:
    return gates.promotable(measurement) and gates.artifact_verified(gates.artifact_for(state, measurement))


def _recompute_best(state: dict[str, Any]) -> None:
    """``best`` moves only on a gain above the noise; ``top`` is the raw maximum."""

    policy = gates.policy_of(state)
    best: Mapping[str, Any] | None = None
    top: Mapping[str, Any] | None = None
    for measurement in state["measurements"]["candidates"]:
        if not _shippable(state, measurement):
            continue
        if _beats(policy["direction"], measurement, top):
            top = measurement
        if best is None or gates.gain_ok(policy["direction"], best["value"], measurement["value"], policy["noise_pct"]):
            best = measurement
    state["measurements"]["best"] = dict(best) if best is not None else None
    state["measurements"]["top"] = dict(top) if top is not None else None


def _recompute_kernel(state: dict[str, Any], kernel_id: str) -> None:
    """Re-derive a kernel's best from every eligible result, then its status."""

    policy = gates.policy_of(state)
    record = (state.get("kernels") or {}).get(kernel_id)
    if record is None:
        record = (state.get("kernel_archive") or {})[kernel_id]
    sota = record.get("sota")
    best: Mapping[str, Any] | None = None
    for result in record.get("results") or []:
        if not gates.promotable(result) or not gates.hardware_ok(result, policy):
            continue
        if isinstance(sota, Mapping) and gates.comparison_mismatch(result, sota) is not None:
            continue
        if _beats(str(result.get("direction")), result, best):
            best = result
    if best is None:
        # Keep the most recent result visible so the gate can explain why it
        # does not count (unit or boundary mismatch, failed numerics, ...).
        best = next(
            (item for item in reversed(record.get("results") or []) if gates.promotable(item)),
            None,
        )
    record["best"] = dict(best) if best is not None else None
    results = record.get("results") or []
    record["latest"] = dict(results[-1]) if results else None
    record["status"] = gates.kernel_row(state, kernel_id, record)["status"]


def _require_loop(state: Mapping[str, Any]) -> Mapping[str, Any]:
    loop = state.get("loop")
    if not isinstance(loop, Mapping):
        raise StateError("no active loop; start one first")
    return loop


def _record_measurement(state: dict[str, Any], event: Mapping[str, Any], now: str) -> None:
    measurement = normalize_measurement(state, event.get("measurement"), now)
    kind = measurement["kind"]
    phase = state.get("phase")
    _require(
        measurement["id"] not in _measurement_ids(state),
        f"measurement {measurement['id']!r} is already recorded; use `opt verify-measurement` to change it",
    )

    if kind == "baseline":
        _require(phase == "BASELINE", "the baseline is recorded before stage 1 starts")
        state["measurements"]["baseline"] = measurement
        return
    if kind == "sota_e2e":
        _require(phase in ("BASELINE", "S1"), "the SOTA e2e reference is recorded before stage 2")
        state["measurements"]["sota_e2e"] = measurement
        return

    if kind == "candidate":
        loop = _require_loop(state)
        _require(
            state.get("stage") == "VERIFY_MEASURE",
            "end-to-end candidates are measured at the VERIFY_MEASURE stage, against this loop's artifact",
        )
        artifact = gates.loop_artifact(state, loop["id"])
        _require(gates.artifact_verified(artifact), "this loop has no verified artifact to measure")
        digest = cast(Mapping[str, Any], artifact)["artifact_sha256"]
        _require(
            measurement.get("artifact_sha256", digest) == digest,
            "the candidate names a different artifact than the one verified for this loop",
        )
        measurement["artifact_sha256"] = digest
        measurement["loop"] = loop["id"]
        state["measurements"]["candidates"].append(measurement)
        cast(MutableMapping[str, Any], loop)["candidates"].append(measurement["id"])
        _recompute_best(state)
        return

    kernel_id = measurement["kernel"]
    _require(kernel_id in state["kernels"], f"kernel {kernel_id!r} is not part of the current plan")
    record = state["kernels"][kernel_id]

    if kind == "sota_per_op":
        _require(
            state.get("stage") in ("GRAPH_PLAN", "KERNEL_LOOPS"),
            "a per-operator SOTA is pinned during GRAPH_PLAN or KERNEL_LOOPS",
        )
        _require(record.get("sota") is None, f"kernel {kernel_id!r} already has a SOTA measurement")
        _require(not record.get("no_sota"), f"kernel {kernel_id!r} is planned as no_sota; replan to pin a SOTA")
        _require(measurement["status"] != "provisional", "a pinned SOTA must be verified")
        record["sota"] = measurement
        _recompute_kernel(state, kernel_id)
        return

    _require(state.get("stage") == "KERNEL_LOOPS", "kernel results are recorded during KERNEL_LOOPS")
    loop = _require_loop(state)
    _require(
        record.get("attempts_loop") == loop["id"] and int(record.get("attempts", 0)) > 0,
        f"start an attempt for kernel {kernel_id!r} first: `flagmega opt loop attempt --kernel {kernel_id}`",
    )
    measurement["loop"] = loop["id"]
    measurement["attempt"] = int(record["attempts"])
    record.setdefault("results", []).append(measurement)
    _recompute_kernel(state, kernel_id)


# ---------------------------------------------------------------------------
# loop lifecycle

_NEXT_STAGE = {
    "PROFILE": "GRAPH_PLAN",
    "GRAPH_PLAN": "KERNEL_LOOPS",
    "KERNEL_LOOPS": "INTEGRATE",
    "INTEGRATE": "VERIFY_MEASURE",
    "VERIFY_MEASURE": "DECIDE",
    "DECIDE": None,
}

#: Analysis subjects, in the order ``opt analyze`` records them.
_ANALYSIS_SUBJECTS = ("artifact", "ttgir")
_FINDING_SEVERITIES = ("warning", "error")


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _analysis_state(state: Mapping[str, Any]) -> MutableMapping[str, Any]:
    """The analysis store, created lazily for runs whose snapshot predates it."""

    mutable = cast(MutableMapping[str, Any], state)
    analysis = cast(MutableMapping[str, Any], mutable.setdefault("analysis", {}))
    analysis.setdefault("selection", {})
    analysis.setdefault("ruleset", {})
    analysis.setdefault("records", {})
    analysis.setdefault("findings", {})
    return analysis


def _resolve_rulesets(selection: Mapping[str, Any]) -> dict[str, Any]:
    """Turn a task's ``analysis`` selection into one frozen ruleset per subject.

    ``packs`` narrows the registered packs; ``rules`` names exact rules.  A
    subject left without any selected pack or rule is disabled (``None``), so
    the run neither requires nor records an analysis of it.
    """

    from flagmega.analyze.engine import build_ruleset, registered_packs, select_packs

    packs = {pack.name: pack for pack in registered_packs()}
    requested_packs = [str(name) for name in selection.get("packs") or []]
    requested_rules = [str(name) for name in selection.get("rules") or []]
    rulesets: dict[str, Any] = {}
    for subject in _ANALYSIS_SUBJECTS:
        subject_packs = [
            name for name in requested_packs
            if name in packs and packs[name].subject == subject
        ]
        subject_rules = [
            name for name in requested_rules
            if any(
                rule.name == name
                for pack in packs.values()
                if pack.subject == subject
                for rule in pack.rules
            )
        ]
        if (requested_packs and not subject_packs) or (requested_rules and not subject_rules):
            rulesets[subject] = None
            continue
        rulesets[subject] = build_ruleset(
            select_packs(packs=subject_packs, rules=subject_rules, subject=subject)
        )
    return rulesets


def _frozen_rulesets(state: Mapping[str, Any]) -> Mapping[str, Any]:
    """The rulesets frozen at ``start_stage1``; recomputed for older runs."""

    analysis = _analysis_state(state)
    ruleset = analysis.get("ruleset") or {}
    if not ruleset:
        ruleset = _resolve_rulesets(analysis.get("selection") or {})
        analysis["ruleset"] = ruleset
    return ruleset


def _required_subjects(state: Mapping[str, Any]) -> list[str]:
    """Subjects this loop must analyze before its plan or its measurement.

    The artifact subject is always required when the ruleset selects it; the
    TTGIR subject only when the loop's profile pinned TTGIR evidence to read.
    """

    ruleset = _frozen_rulesets(state)
    required: list[str] = []
    if ruleset.get("artifact") is not None:
        required.append("artifact")
    profile = state.get("profile") or {}
    if ruleset.get("ttgir") is not None and profile.get("ttgir_evidence"):
        required.append("ttgir")
    return required


def _analysis_record_problems(state: Mapping[str, Any], digest: str | None) -> list[str]:
    """Why the recorded analyses do not describe ``digest`` (empty when they do)."""

    if digest is None:
        return ["no artifact is known yet: record the baseline with --artifact-sha256"]
    analysis = _analysis_state(state)
    records = analysis.get("records") or {}
    problems: list[str] = []
    for subject in _required_subjects(state):
        record = records.get(subject)
        if not isinstance(record, Mapping):
            problems.append(f"no {subject} analysis is recorded")
            continue
        recorded = str(record.get("artifact_sha256") or "")
        if recorded != digest:
            problems.append(
                f"the {subject} analysis is stale: it covers artifact {recorded[:12]}, "
                f"not {digest[:12]}"
            )
    return problems


def _open_findings(state: Mapping[str, Any]) -> list[MutableMapping[str, Any]]:
    """Findings of required subjects that still need a fix, an acceptance or a waiver."""

    analysis = _analysis_state(state)
    required = set(_required_subjects(state))
    return [
        item
        for item in (analysis.get("findings") or {}).values()
        if item.get("status") in ("open", "stale") and item.get("subject") in required
    ]


def analysis_rulesets(state: Mapping[str, Any]) -> Mapping[str, Any]:
    """The rulesets frozen when stage 1 started, keyed by subject."""

    return _frozen_rulesets(state)


def analysis_problems(state: Mapping[str, Any], digest: str | None) -> list[str]:
    """Why the recorded analyses do not describe ``digest`` (empty when they do)."""

    return _analysis_record_problems(state, digest)


def open_findings(state: Mapping[str, Any]) -> list[MutableMapping[str, Any]]:
    """Findings of required subjects that still need a disposition or a waiver."""

    return _open_findings(state)


def best_artifact_digest(state: Mapping[str, Any]) -> str | None:
    """The artifact a new loop would profile, as the run recorded it."""

    return _best_known_artifact_digest(state)


def analysis_artifact_digest(state: Mapping[str, Any]) -> str | None:
    """The artifact to analyze at the current stage of the loop."""

    if state.get("stage") in ("INTEGRATE", "VERIFY_MEASURE", "DECIDE"):
        record = gates.artifact_latest(state)
        if record is not None and gates.artifact_verified(record):
            digest = record["artifact_sha256"]
            if _SHA256.fullmatch(digest):
                return digest
    return _best_known_artifact_digest(state)


#: State keys that never change what a figure shows: the revision counter and
#: the timestamp are bookkeeping, so hashing them would make every collection
#: invalidate itself.
_FIGURE_NEUTRAL = frozenset({"revision", "updated_at"})


def figures_digest(state: Mapping[str, Any]) -> str:
    """Digest of everything the run's figures are derived from.

    The collector is deterministic, so two states with the same digest render
    the same sources.  Comparing this digest is how ``figures_problems`` knows
    whether a dashboard still describes the run, without caring how many
    bookkeeping events (including collecting again) happened in between.
    """

    document = {key: value for key, value in state.items() if key not in _FIGURE_NEUTRAL}
    payload = json.dumps(document, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def figures_manifest(state: Mapping[str, Any]) -> Path | None:
    """The collector's manifest for this run, or ``None`` when the run predates the path."""

    root = str(state.get("work_dir") or "")
    if not root:
        return None
    return optimize_dir(root) / "figures" / "HEAD.json"


def figures_problems(state: Mapping[str, Any]) -> list[str]:
    """Why the recorded figures do not describe this state (empty when they do)."""

    manifest = figures_manifest(state)
    if manifest is None:
        return ["the run state does not name its directory; collect the figures again"]
    if not manifest.is_file():
        return ["no figures were collected for this run"]
    try:
        record = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return [f"the figures manifest {manifest} is unreadable"]
    if not isinstance(record, Mapping):
        return [f"the figures manifest {manifest} is not an object"]
    problems: list[str] = []
    if str(record.get("digest") or "") != figures_digest(state):
        problems.append("the figures are stale: the run changed after they were collected")
    dashboard = str(record.get("dashboard") or "")
    if not dashboard or not Path(dashboard).is_file():
        problems.append(f"the figures dashboard {dashboard or '-'} is missing")
    return problems


def analysis_current(state: Mapping[str, Any]) -> tuple[bool, list[str]]:
    """Whether every required subject holds an analysis of the current artifact."""

    problems = _analysis_record_problems(state, _best_known_artifact_digest(state))
    return not problems, problems


def analysis_ready(state: Mapping[str, Any]) -> tuple[bool, list[str]]:
    """Whether the loop holds a current analysis of every required subject."""

    problems = _analysis_record_problems(state, _best_known_artifact_digest(state))
    if not problems and _open_findings(state):
        open_items = _open_findings(state)
        names = ", ".join(sorted({str(item.get("rule")) for item in open_items}))
        problems.append(f"{len(open_items)} open finding(s) need a plan disposition: {names}")
    return not problems, problems


def _start_stage1(state: dict[str, Any], _event: Mapping[str, Any], now: str) -> None:
    _require(
        state.get("phase") == "BASELINE",
        f"stage 1 starts from BASELINE, state is {state.get('phase')!r}",
    )
    gate = gates.evaluate(state, "s0", now)
    state["gates"]["s0"] = gate
    _require(gate["pass"], "baseline gate failed: " + gate["summary"])
    analysis = _analysis_state(state)
    analysis["ruleset"] = _resolve_rulesets(analysis.get("selection") or {})
    analysis["records"] = {}
    analysis["findings"] = {}
    state["phase"] = "S1"


def _start_loop(state: dict[str, Any], _event: Mapping[str, Any], now: str) -> None:
    phase = state.get("phase")
    _require(phase in ("S1", "S2"), f"cannot start a loop in phase {phase!r}")
    _require(state.get("loop") is None, "a loop is already active; close it before starting another")
    _require(state.get("stage") is None, "a stage is already active; close the loop first")

    policy = gates.policy_of(state)
    budget = state["budget"]
    baseline = state["measurements"].get("baseline")

    if phase == "S1":
        _require(gates.valid_reference(baseline), "record a verified baseline before starting S1")
        limit = policy["stage1_hours"] + float(budget.get("stage1_extra_hours", 0.0) or 0.0)
        elapsed = gates.active_hours(state, now, "S1")
        if budget.get("stage1_started_at") and elapsed > limit:
            raise DecisionRequired(
                f"stage 1 time budget is exhausted ({elapsed:.1f}h of {limit:.1f}h); "
                "ask the user before extending it"
            )
    else:
        recorded = (state.get("gates") or {}).get("s1") or {}
        _require(recorded.get("pass") is True, "S2 requires a passing s1 gate recorded at DECIDE")

    _require(
        int(budget.get("big_loops", 0)) < policy["max_big_loops"],
        f"all {policy['max_big_loops']} big loops are used; finish the run",
    )
    if phase == "S2":
        reasons = gates.budget_reasons(state, now)
        if reasons:
            raise DecisionRequired("the stage 2 budget is exhausted: " + "; ".join(reasons))

    sequence = int(state.get("loop_seq", 0)) + 1
    loop_id = f"g{sequence:03d}"
    best = state["measurements"].get("best")
    anchor: Mapping[str, Any] | None = best if gates.promotable(best) else None
    if anchor is None and gates.valid_reference(baseline):
        anchor = baseline
    state["loop"] = {
        "id": loop_id,
        "phase": phase,
        "started_at": now,
        "baseline_best": float(anchor["value"]) if anchor is not None else None,
        "baseline_best_id": anchor.get("id") if anchor is not None else None,
        "candidates": [],
        "replans": 0,
    }
    state["loop_seq"] = sequence
    state["stage"] = "PROFILE"
    state["profile"] = None
    state["plan"] = None
    budget["big_loops"] = int(budget.get("big_loops", 0)) + 1
    key = "s1_loops" if phase == "S1" else "s2_loops"
    budget[key] = int(budget.get(key, 0)) + 1
    if phase == "S1" and budget.get("stage1_started_at") is None:
        budget["stage1_started_at"] = now
    if phase == "S2" and budget.get("stage2_started_at") is None:
        budget["stage2_started_at"] = now


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _loop_order(loop_id: str) -> tuple[int, str]:
    suffix = loop_id[1:] if loop_id.startswith("g") else loop_id
    try:
        return (int(suffix), loop_id)
    except ValueError:
        return (-1, loop_id)


def _best_known_artifact_digest(state: Mapping[str, Any]) -> str | None:
    """Return the best-scoring verified artifact for a new loop to profile.

    The latest verified build can score lower than an earlier one after a
    regression, so prefer the top measurement when it has an artifact digest.
    """

    measurements = state.get("measurements") or {}
    top = measurements.get("top")
    if isinstance(top, Mapping):
        digest = top.get("artifact_sha256")
        if isinstance(digest, str) and _SHA256.fullmatch(digest):
            return digest

    artifacts = (state.get("artifacts") or {}).get("loops") or {}
    verified = [
        cast(Mapping[str, Any], record).get("artifact_sha256")
        for _, record in sorted(artifacts.items(), key=lambda item: _loop_order(item[0]))
        if isinstance(record, Mapping)
        and record.get("verified")
        and isinstance(record.get("artifact_sha256"), str)
    ]
    if verified:
        return str(verified[-1])
    baseline = measurements.get("baseline")
    if isinstance(baseline, Mapping):
        digest = baseline.get("artifact_sha256")
        if isinstance(digest, str) and bool(_SHA256.match(digest)):
            return digest
    return None


def _job_receipt(
    state: Mapping[str, Any],
    job_id: str,
    *,
    loop_id: str | None = None,
    subject: str = "profile",
) -> Path:
    """The worker receipt proves a job succeeded; return its directory."""

    jobs = state.get("jobs") or {}
    _require(job_id in jobs, f"the {subject} cites job {job_id!r}, which was never recorded")
    job = jobs[job_id]
    _require(
        job.get("status") == "succeeded",
        f"job {job_id!r} ended as {job.get('status')!r}; a {subject} needs a succeeded job",
    )
    if loop_id is not None:
        _require(
            job.get("loop") == loop_id,
            f"job {job_id!r} was dispatched in loop {job.get('loop')!r}, not in loop {loop_id!r}",
        )
    directory_text = str(job.get("job_file") or "").strip()
    _require(
        bool(directory_text),
        f"job {job_id!r} recorded no job directory; its {subject} cannot be checked",
    )
    directory = Path(directory_text)
    receipt_path = directory / "done.json"
    _require(receipt_path.is_file(), f"{receipt_path}: the worker receipt is missing")
    try:
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise StateError(f"{receipt_path}: cannot read the worker receipt: {error}") from error
    _require(isinstance(receipt, Mapping), f"{receipt_path}: the worker receipt must be an object")
    _require(
        receipt.get("job_id") == job_id,
        f"{receipt_path}: it names job {receipt.get('job_id')!r}, not {job_id!r}",
    )
    _require(
        receipt.get("status") == "succeeded",
        f"{receipt_path}: the worker ended as {receipt.get('status')!r}",
    )
    _require(
        receipt.get("exit_code") == 0,
        f"{receipt_path}: the worker exited {receipt.get('exit_code')!r}",
    )
    return directory


def _record_profile(state: dict[str, Any], event: Mapping[str, Any], now: str) -> None:
    """Record the tool-owned profile and bind it to its job and artifact.

    The profile drives the plan, so it must be produced by a succeeded job,
    written inside that job's directory, captured from the artifact the run
    currently believes is best, and measured against an unprofiled control.
    """

    in_done = state.get("phase") == "DONE"
    _require(
        state.get("stage") == "PROFILE" or in_done,
        "profile results are recorded at the PROFILE stage (or in DONE for the final best artifact)",
    )
    final_digest = None
    if in_done:
        receipt_loop: str | None = None
        best = (state.get("measurements") or {}).get("best")
        loop_id = str((best or {}).get("loop") or "final") if isinstance(best, Mapping) else "final"
        if isinstance(best, Mapping) and gates.promotable(best):
            digest = best.get("artifact_sha256")
            if isinstance(digest, str) and _SHA256.fullmatch(digest):
                final_digest = digest
    else:
        loop = _require_loop(state)
        loop_id = str(loop["id"])
        receipt_loop = loop_id
    document = profile_mod.normalize_profile(event.get("profile"))

    job_id = _identifier(event.get("job") or document["job"]["id"], "job")
    _require(
        document["job"]["id"] == job_id,
        f"the profile names job {document['job']['id']!r}, not {job_id!r}",
    )
    job_directory = _job_receipt(state, job_id, loop_id=receipt_loop)

    path_text = _nonempty(event.get("path"), "path")
    path = Path(path_text)
    _require(path.is_absolute(), "the profile path must be absolute")
    _require(path.is_file(), f"{path}: the profile file is missing")
    _require(
        path.resolve().is_relative_to(job_directory.resolve()),
        f"{path}: the profile must be written inside job {job_id}'s directory "
        f"{job_directory}, so the receipt proves it came from that job",
    )

    expected = final_digest or _best_known_artifact_digest(state)
    _require(
        expected is not None,
        "no artifact is known yet: record the baseline with --artifact-sha256 "
        "or close a loop with a verified artifact before profiling",
    )
    artifact = document["artifact"]
    _require(
        artifact["sha256"] == expected,
        f"the profile names artifact {artifact['sha256'][:12]}, but the current best "
        f"artifact is {expected[:12]}; profile the artifact this loop would ship",
    )
    manifest = Path(artifact["path"]) / "artifact.json"
    _require(manifest.is_file(), f"{manifest}: the profiled artifact is missing")
    actual = _sha256_file(manifest)
    _require(
        actual == expected,
        f"{manifest}: its sha256 is {actual[:12]}, not {expected[:12]}; "
        "the artifact changed since capture",
    )

    _require(
        gates.hardware_ok({"hardware": document["device"]["model"]}, gates.policy_of(state)),
        f"the profile ran on {document['device']['model']!r}, which does not name the "
        f"task device {gates.policy_of(state)['device'].get('model')!r}",
    )
    overhead = float(document["control"]["overhead_pct"])
    _require(
        overhead <= profile_mod.MAX_OVERHEAD_PCT,
        f"profiling slowed the workload by {overhead:.1f}% (limit "
        f"{profile_mod.MAX_OVERHEAD_PCT:.0f}%); capture again with more warmup "
        "or fewer steps so the profile reflects the real workload",
    )
    graph_evidence = None
    if document.get("graph") is not None:
        # The timeline is evidence only when the file is the hashed one the
        # capture wrote inside this job, for the same build, with the same
        # clock and window the document pins.
        profile_mod.verify_graph_trace(
            document["graph"], job_directory=job_directory, artifact=artifact
        )
        graph_evidence = str(Path(document["graph"]["path"]).resolve())

    state["profile"] = {
        "at": now,
        "path": str(path.resolve()),
        "sha256": _sha256_file(path),
        "captured_at": document["created_at"],
        "summary": document["summary"],
        "hotspots": list(document["hotspots"]),
        "artifact_sha256": artifact["sha256"],
        "artifact_path": artifact["path"],
        "device": document["device"]["model"],
        "job": job_id,
        "loop": loop_id,
        "steps": document["steps"],
        "warmup": document["warmup"],
        "top": document["top"],
        "threshold": document["threshold"],
        "overhead_pct": overhead,
        "ttgir_evidence": (
            str(path.parent / "ttgir") if document.get("ttgir") else None
        ),
        "graph_evidence": graph_evidence,
    }


def _record_analysis(state: dict[str, Any], event: Mapping[str, Any], now: str) -> None:
    """Record one subject's analysis and move its findings through their lifecycle.

    A re-analysis of the same subject opens what it still reports and resolves
    what disappeared, so a finding marks a defect, not a build.  A waived
    finding stays waived across rebuilds until the user says otherwise.
    """

    stage = state.get("stage")
    _require(
        stage in ("GRAPH_PLAN", "INTEGRATE"),
        "analysis is recorded at GRAPH_PLAN or INTEGRATE; advance the loop there first",
    )
    loop = _require_loop(state)
    analysis = _analysis_state(state)
    subject = _nonempty(event.get("subject"), "subject")
    _require(subject in _ANALYSIS_SUBJECTS, f"subject must be one of {', '.join(_ANALYSIS_SUBJECTS)}")
    pinned = _frozen_rulesets(state).get(subject)
    _require(
        pinned is not None,
        f"the task disables {subject!r} analysis; change task.analysis and start a new run",
    )
    given = _mapping(event.get("ruleset"), "ruleset")
    _require(
        _canonical_json(given) == _canonical_json(pinned),
        "the analysis ruleset does not match the ruleset frozen at start_stage1; "
        "re-run `flagmega opt analyze` with this run's task",
    )
    digest = _nonempty(event.get("artifact_sha256"), "artifact_sha256")
    _require(bool(_SHA256.match(digest)), "artifact_sha256 must be a sha256 hex digest")
    expected = analysis_artifact_digest(state)
    _require(
        expected is not None,
        "no artifact is known yet: record the baseline with --artifact-sha256 before analyzing",
    )
    _require(
        digest == expected,
        f"the analysis names artifact {digest[:12]}, but the current artifact is "
        f"{expected[:12]}; analyze the artifact this loop would ship",
    )
    document_sha = _nonempty(event.get("document_sha256"), "document_sha256")
    _require(bool(_SHA256.match(document_sha)), "document_sha256 must be a sha256 hex digest")
    raw = event.get("findings")
    _require(isinstance(raw, list), "findings must be a list")

    from flagmega.analyze.model import finding_fingerprint

    findings = analysis["findings"]
    seen: list[str] = []
    for index, entry in enumerate(raw):
        item = _mapping(entry, f"findings[{index}]")
        rule = _nonempty(item.get("rule"), f"findings[{index}].rule")
        severity = _nonempty(item.get("severity"), f"findings[{index}].severity")
        _require(
            severity in _FINDING_SEVERITIES,
            f"findings[{index}].severity must be one of {', '.join(_FINDING_SEVERITIES)}",
        )
        location = _mapping(item.get("location"), f"findings[{index}].location")
        evidence = _mapping(item.get("evidence"), f"findings[{index}].evidence")
        fingerprint = finding_fingerprint(rule, location, evidence)
        stated = item.get("fingerprint")
        if stated is not None:
            _require(
                stated == fingerprint,
                f"findings[{index}]: fingerprint does not match its rule, location and evidence",
            )
        _require(fingerprint not in seen, f"findings[{index}]: duplicate finding {fingerprint}")
        seen.append(fingerprint)
        previous = findings.get(fingerprint) or {}
        status = "waived" if previous.get("status") == "waived" else "open"
        record = {
            "rule": rule,
            "severity": severity,
            "location": dict(location),
            "evidence": dict(evidence),
            "fingerprint": fingerprint,
            "subject": subject,
            "status": status,
            "first_seen": previous.get("first_seen") or now,
            "last_seen": now,
            "loop": str(loop["id"]),
            "reported": int(previous.get("reported", 0) or 0) + 1,
        }
        if status == "waived" and previous.get("rationale"):
            record["rationale"] = previous["rationale"]
        findings[fingerprint] = record

    for fingerprint, item in findings.items():
        if (
            item.get("subject") == subject
            and fingerprint not in seen
            and item.get("status") in ("open", "stale")
        ):
            item["status"] = "resolved"
            item["resolved_at"] = now

    by_severity = {name: 0 for name in _FINDING_SEVERITIES}
    for fingerprint in seen:
        by_severity[findings[fingerprint]["severity"]] += 1
    analysis["records"][subject] = {
        "at": now,
        "loop": str(loop["id"]),
        "artifact_sha256": digest,
        "document_sha256": document_sha,
        "ruleset": copy.deepcopy(dict(pinned)),
        "summary": {"total": len(seen), "by_severity": by_severity},
        "findings": seen,
    }


def _plan_sota(
    state: dict[str, Any],
    kernel_id: str,
    item: Mapping[str, Any],
    index: int,
    now: str,
) -> tuple[Mapping[str, Any] | None, bool, str]:
    phase = state.get("phase")
    no_sota = _flag(item.get("no_sota", False), f"plan.kernels[{index}].no_sota")
    raw_sota = item.get("sota")
    reason = str(item.get("no_sota_reason") or "").strip()
    _require(
        not (no_sota and raw_sota is not None),
        f"kernel {kernel_id!r}: a kernel cannot both pin a SOTA and claim no_sota",
    )
    if no_sota:
        _require(
            bool(reason),
            f"kernel {kernel_id!r}: no_sota needs no_sota_reason naming the stacks that were searched",
        )
    else:
        _require(not reason, f"kernel {kernel_id!r}: no_sota_reason is only valid with no_sota")
    if phase == "S1":
        _require(
            raw_sota is not None or no_sota,
            f"kernel {kernel_id!r}: pin a SOTA measurement or set no_sota with a reason",
        )
    sota: Mapping[str, Any] | None = None
    if isinstance(raw_sota, str):
        measurement_id = raw_sota.strip()
        existing = next((
            measurement for measurement in _measurement_records(state)
            if measurement.get("id") == measurement_id
        ), None)
        _require(existing is not None, f"SOTA measurement {measurement_id!r} is not recorded")
        assert existing is not None
        _require(existing.get("kind") == "sota_per_op", f"measurement {measurement_id!r} must be sota_per_op")
        _require(existing.get("kernel") == kernel_id, f"kernel {kernel_id!r}: sota names {existing.get('kernel')!r}")
        _require(existing.get("status") == "verified", f"kernel {kernel_id!r}: SOTA must be verified or no_sota")
        sota = copy.deepcopy(dict(existing))
        if sota.get("job"):
            job = (state.get("jobs") or {}).get(sota["job"]) or {}
            loop_id = sota.get("loop") or job.get("loop")
            if phase == "S1":
                loop_id = _require_loop(state)["id"]
            _job_evidence(state, sota, loop_id)
            if loop_id:
                sota["loop"] = loop_id
    elif raw_sota is not None:
        document = _mapping(raw_sota, f"plan.kernels[{index}].sota")
        _require(
            document.get("kind") == "sota_per_op",
            f"kernel {kernel_id!r}: sota must be a sota_per_op measurement",
        )
        sota = normalize_measurement(state, document, now)
        _require(sota["kernel"] == kernel_id, f"kernel {kernel_id!r}: sota names {sota['kernel']!r}")
        _require(sota["status"] == "verified", f"kernel {kernel_id!r}: SOTA must be verified or no_sota")
    return sota, no_sota, reason


def _apply_plan_dispositions(state: dict[str, Any], plan: Mapping[str, Any], now: str) -> None:
    """Turn the plan's ``findings`` map into fix/accept decisions.

    Every open finding of a required subject needs a disposition.  ``accept``
    waives it with the rationale the report will cite; ``fix`` keeps it open so
    the INTEGRATE gate still demands a re-analysis that no longer reports it.
    Error findings cannot be accepted by the agent: they stop the plan until
    the user waives them or they are fixed.
    """

    dispositions = plan.get("findings", {})
    _require(
        isinstance(dispositions, Mapping),
        "plan.findings must map a finding fingerprint to its disposition",
    )
    open_items = {str(item.get("fingerprint")): item for item in _open_findings(state)}
    unknown = sorted(str(fingerprint) for fingerprint in dispositions if fingerprint not in open_items)
    _require(
        not unknown,
        "plan.findings names finding(s) that are not open: " + ", ".join(unknown),
    )
    errors = [item for item in open_items.values() if item.get("severity") == "error"]
    if errors:
        raise DecisionRequired(
            "the analysis reports "
            + str(len(errors))
            + " error finding(s): "
            + ", ".join(f"{item['rule']} at {item['location']}" for item in errors)
            + "; fix them and re-analyze, or ask the user to waive them"
        )
    for fingerprint, item in open_items.items():
        spec = dispositions.get(fingerprint)
        _require(
            spec is not None,
            f"open finding {fingerprint} ({item.get('rule')}) needs a plan disposition: "
            "fix it, or accept it with a rationale",
        )
        document = _mapping(spec, f"plan.findings[{fingerprint}]")
        action = _nonempty(document.get("disposition"), f"plan.findings[{fingerprint}].disposition")
        _require(
            action in ("fix", "accept"),
            f"plan.findings[{fingerprint}].disposition must be fix or accept",
        )
        if action == "accept":
            rationale = _nonempty(document.get("rationale"), f"plan.findings[{fingerprint}].rationale")
            item["status"] = "waived"
            item["rationale"] = rationale
            item["disposition"] = {"kind": "accept", "at": now, "rationale": rationale}
        else:
            item["disposition"] = {"kind": "fix", "at": now}


def _record_plan(state: dict[str, Any], event: Mapping[str, Any], now: str) -> None:
    _require(state.get("stage") == "GRAPH_PLAN", "a plan is recorded at the GRAPH_PLAN stage")
    loop = _require_loop(state)
    plan = _mapping(event.get("plan"), "plan")
    problems = _analysis_record_problems(state, _best_known_artifact_digest(state))
    _require(
        not problems,
        "the plan needs a current analysis of the profiled artifact: "
        + "; ".join(problems)
        + ". Run `flagmega opt analyze` before planning.",
    )
    _apply_plan_dispositions(state, plan, now)
    kernels = plan.get("kernels")
    if not isinstance(kernels, list) or not kernels:
        raise StateError("plan.kernels must be a non-empty list")
    unplanned = plan.get("unplanned", {})
    _require(isinstance(unplanned, Mapping), "plan.unplanned must map a hotspot to the reason it is not planned")
    for hotspot, reason in unplanned.items():
        _nonempty(reason, f"plan.unplanned[{hotspot!r}]")

    previous_kernels = dict(state.get("kernels") or {})
    archive = state.setdefault("kernel_archive", {})
    for kernel_id, record in previous_kernels.items():
        archive[kernel_id] = record

    fresh: dict[str, Any] = {}
    covered: set[str] = set()
    for index, entry in enumerate(kernels):
        item = _mapping(entry, f"plan.kernels[{index}]")
        unknown = sorted(set(item) - _PLAN_KERNEL_KEYS)
        _require(not unknown, f"plan.kernels[{index}] has unknown key(s): {', '.join(unknown)}")
        kernel_id = _identifier(item.get("id"), f"plan.kernels[{index}].id")
        _require(kernel_id not in fresh, f"duplicate kernel id {kernel_id!r}")
        covers = _string_list(item.get("covers", []), f"plan.kernels[{index}].covers")
        covered.update([kernel_id, *covers])

        sota, no_sota, reason = _plan_sota(state, kernel_id, item, index, now)
        if sota is not None and not sota.get("loop"):
            sota = {**sota, "loop": loop["id"]}
        spec = item.get("spec")
        spec_sha = json.dumps(spec, sort_keys=True, separators=(",", ":")) if spec is not None else None
        previous = archive.get(kernel_id) or {}
        same_spec = spec_sha is not None and previous.get("spec_sha") == spec_sha
        same_loop = previous.get("attempts_loop") == loop["id"]
        record = {
            "id": kernel_id,
            "note": str(item.get("note") or ""),
            "sota": dict(sota) if sota is not None else None,
            "no_sota": no_sota,
            "no_sota_reason": reason,
            "covers": covers,
            "results": list(previous.get("results") or []) if same_spec else [],
            "best": None,
            "latest": None,
            "attempts": int(previous.get("attempts", 0)) if same_spec and same_loop else 0,
            "attempts_loop": loop["id"],
            "spec": spec,
            "spec_sha": spec_sha,
            "status": "open",
        }
        fresh[kernel_id] = record

    hotspots = (state.get("profile") or {}).get("hotspots") or []
    missing = [hotspot for hotspot in hotspots if hotspot not in covered and hotspot not in unplanned]
    _require(
        not missing,
        "the plan does not cover profiled hotspot(s) "
        + ", ".join(missing)
        + "; list them in a kernel's covers or in plan.unplanned with a reason",
    )

    state["kernels"] = fresh
    for kernel_id in fresh:
        archive.pop(kernel_id, None)
        _recompute_kernel(state, kernel_id)
    state["plan"] = {
        "at": now,
        "document": dict(plan),
        "kernels": [str(item["id"]) for item in kernels],
    }


def _replan(state: dict[str, Any], event: Mapping[str, Any], now: str) -> None:
    loop = cast(MutableMapping[str, Any], _require_loop(state))
    _require(state.get("stage") == "KERNEL_LOOPS", "a replan returns from KERNEL_LOOPS to GRAPH_PLAN")
    reason = _nonempty(event.get("reason"), "reason")
    loop["replans"] = int(loop.get("replans", 0)) + 1
    loop.setdefault("replan_reasons", []).append({"at": now, "reason": reason})
    state["stage"] = "GRAPH_PLAN"
    state["plan"] = None


def _start_attempt(state: dict[str, Any], event: Mapping[str, Any], now: str) -> None:
    loop = _require_loop(state)
    _require(state.get("stage") == "KERNEL_LOOPS", "kernel attempts start at the KERNEL_LOOPS stage")
    kernel_id = _identifier(event.get("kernel"), "kernel")
    _require(kernel_id in state["kernels"], f"kernel {kernel_id!r} is not part of the current plan")
    record = state["kernels"][kernel_id]
    if record.get("attempts_loop") != loop["id"]:
        record["attempts"] = 0
        record["attempts_loop"] = loop["id"]
    status = record.get("status")
    _require(status in ("open", "no_sota"), f"kernel {kernel_id!r} is already {status}")
    limit = int(gates.policy_of(state)["max_attempts_per_kernel"])
    _require(
        int(record.get("attempts", 0)) < limit,
        f"kernel {kernel_id!r} used all {limit} attempts; replan or ask the user",
    )
    record["attempts"] = int(record.get("attempts", 0)) + 1


def _advance_stage(state: dict[str, Any], event: Mapping[str, Any], now: str) -> None:
    loop = _require_loop(state)
    current = str(state.get("stage") or "")
    _require(current in STAGES, f"no active stage to advance from ({current!r})")
    target = _nonempty(event.get("to"), "to")
    expected = _NEXT_STAGE.get(current)
    _require(
        expected is not None and target == expected,
        f"cannot advance {current} to {target}; the only legal next stage is {expected}",
    )

    evidence.require(
        f"advance from {current} to {target}", evidence.for_advance(state, target)
    )
    state["stage"] = target


def _archive_loop(state: dict[str, Any], outcome: str, rationale: str, now: str, gained: bool | None) -> None:
    loop = state.get("loop")
    if not isinstance(loop, Mapping):
        return
    best = state["measurements"].get("best")
    state["history"].append(
        {
            "loop": loop.get("id"),
            "phase": loop.get("phase"),
            "outcome": outcome,
            "gained": gained,
            "best_before": loop.get("baseline_best"),
            "best_after": float(best["value"]) if gates.promotable(best) else None,
            "rationale": rationale,
            "at": now,
        }
    )


def _close_loop(state: dict[str, Any], event: Mapping[str, Any], now: str) -> None:
    _require_loop(state)
    _require(state.get("stage") == "DECIDE", "a loop is closed from the DECIDE stage")
    phase = state.get("phase")
    outcome = _nonempty(event.get("outcome"), "outcome")
    rationale = _nonempty(event.get("rationale"), "rationale")

    decision = gates.decide(state, now)
    _require(
        outcome == decision["outcome"],
        f"outcome {outcome!r} contradicts the recorded state ({decision['outcome']!r}): {decision['rationale']}",
    )
    evidence.require("close the loop", evidence.for_close_loop(state))
    counters = decision["counters"]
    state["budget"]["no_gain_rounds"] = int(counters.get("no_gain_rounds", 0))

    if phase == "S1":
        state["gates"]["s1"] = decision["gate"]

    _archive_loop(state, outcome, rationale, now, bool(counters.get("gained")))
    state["loop"] = None
    state["stage"] = None

    if outcome == "s1_pass":
        state["phase"] = "S2"
    elif outcome == "s1_blocked":
        state["phase"] = "S1"
        _block(
            state,
            {
                "question": (
                    "S1 did not reach the gate. Extend stage 1 and run another loop, "
                    "waive specific failing checks, or stop and report."
                ),
                "options": ["extend stage 1", "waive failing checks", "stop and report"],
                "source": "decide",
                "detail": decision["rationale"],
            },
            now,
        )
    elif outcome in ("s2_done", "s2_stalled", "s2_budget"):
        state["gates"]["s2"] = decision["gate"]
        integrity = [
            entry
            for entry in decision["gate"]["checks"]
            if entry["id"] in gates.INTEGRITY_CHECKS and not entry["ok"]
        ]
        if outcome != "s2_done" and integrity:
            # The stop condition fired, but the evidence is incomplete. Finishing
            # here would freeze a failed gate in DONE, where it can no longer be
            # resolved: ask the user to stop explicitly or keep working.
            _block(
                state,
                {
                    "question": (
                        "The stop condition fired, but verification is incomplete: "
                        + "; ".join(f"{entry['id']}: {entry['detail']}" for entry in integrity)
                        + ". Stop and report, or add time and resolve the failing checks?"
                    ),
                    "options": ["stop and report", "add time and resolve the checks"],
                    "source": "decide",
                    "detail": decision["rationale"],
                },
                now,
            )
        else:
            state["phase"] = "DONE"
            verdict = {"s2_done": "target_met", "s2_stalled": "no_gain", "s2_budget": "budget"}[outcome]
            state["stop_reason"] = verdict
            state["stop_kind"] = verdict
    elif outcome == "continue":
        state["phase"] = phase
    else:
        raise StateError(f"unknown outcome {outcome!r}")


# ---------------------------------------------------------------------------
# questions, waivers, stopping

def _next_question_id(state: Mapping[str, Any]) -> str:
    return f"q{len(state.get('questions') or []) + 1:03d}"


def _open_question(state: Mapping[str, Any]) -> MutableMapping[str, Any] | None:
    for item in reversed(state.get("questions") or []):
        if "answer" not in item:
            return cast(MutableMapping[str, Any], item)
    return None


def _block(state: dict[str, Any], event: Mapping[str, Any], now: str) -> None:
    phase = state.get("phase")
    _require(phase in ("S1", "S2"), f"cannot block in phase {phase!r}")
    question = _nonempty(event.get("question"), "question")
    options = event.get("options", [])
    identifier = _next_question_id(state)
    state["questions"].append(
        {
            "id": identifier,
            "at": now,
            "phase": phase,
            "stage": state.get("stage"),
            "text": question,
            "options": _string_list(options, "options"),
            "source": str(event.get("source") or "orchestrator"),
            "detail": str(event.get("detail") or ""),
        }
    )
    state["blocked_from"] = {"phase": phase, "stage": state.get("stage"), "at": now, "question": identifier}
    state["phase"] = "BLOCKED_USER"


def _record_waiver(state: dict[str, Any], event: Mapping[str, Any], now: str, answer: str) -> None:
    """Grant the user's waiver of named, currently failing checks of the paused phase's gate."""

    origin = state.get("blocked_from") or {}
    paused = str(origin.get("phase") or "").lower()
    stage = str(event.get("gate") or paused).lower()
    _require(stage in gates.WAIVABLE_GATES, f"gate must be one of {', '.join(gates.WAIVABLE_GATES)}")
    _require(stage == paused, f"the paused phase is {origin.get('phase')}; only its gate can be waived")
    checks = event.get("checks")
    _require(isinstance(checks, list) and bool(checks), "checks must name at least one failing check")
    names = list(dict.fromkeys(_string_list(checks, "checks")))
    _require("all" not in names, "waive named checks; 'all' is not accepted")
    fixed = [name for name in names if name in gates.UNWAIVABLE_CHECKS]
    _require(
        not fixed,
        f"{', '.join(fixed)} cannot be waived: shipping needs a verified best and artifact measured on "
        "the task device, and completion is decided by the target or a stop rule",
    )
    failing = gates.failing_checks(state, stage, now)
    unknown = [name for name in names if name not in failing]
    _require(
        not unknown,
        f"{', '.join(unknown)} is not a failing {stage} check; failing: {', '.join(failing) or 'none'}",
    )
    question = _open_question(state)
    _require(question is not None, "no open question records the user's decision")
    reason = _nonempty(event.get("reason") or answer, "reason")
    grants = state["waivers"].setdefault(stage, [])
    for name in names:
        grant: dict[str, Any] = {
            "check": name,
            "at": now,
            "reason": reason,
            "question": cast(Mapping[str, Any], question)["id"],
        }
        if name == "kernels":
            grant["kernels"] = gates.failing_kernel_ids(state, stage)
        grants.append(grant)


def _waive_findings(state: dict[str, Any], waivers: Mapping[str, Any], now: str) -> None:
    """The user's answer to an error finding: waive named fingerprints with a reason."""

    findings = _analysis_state(state).get("findings") or {}
    question = _open_question(state)
    _require(question is not None, "no open question records the user's decision")
    _require(isinstance(waivers, Mapping) and bool(waivers), "waive_findings must name at least one finding")
    for fingerprint, reason in waivers.items():
        item = findings.get(fingerprint)
        _require(item is not None, f"waive_findings names unknown finding {fingerprint!r}")
        _require(
            item.get("status") in ("open", "stale"),
            f"finding {fingerprint} is {item.get('status')!r}, not open",
        )
        item["status"] = "waived"
        item["rationale"] = _nonempty(reason, f"waive_findings[{fingerprint}]")
        item["waived_at"] = now
        item["waived_question"] = cast(Mapping[str, Any], question)["id"]


def _waive_traces(state: dict[str, Any], payload: Mapping[str, Any], now: str, answer: str) -> None:
    """The user's answer to a missing kernel trace: waive named accepted kernels.

    Only the user may skip the swimlane, because the rule is about what ships.
    The grant is scoped to the loop it was given in and to the kernels that
    are accepted and missing a trace at that moment.
    """

    origin = state.get("blocked_from") or {}
    _require(
        state.get("phase") == "BLOCKED_USER",
        "a waiver records the user's answer; ask first with `opt block`",
    )
    _require(
        origin.get("stage") == "KERNEL_LOOPS",
        "a kernel trace is waived while the run is blocked at KERNEL_LOOPS",
    )
    loop = state.get("loop")
    _require(isinstance(loop, Mapping), "no active loop records the kernel traces")
    kernels = payload.get("kernels")
    _require(isinstance(kernels, list) and bool(kernels), "kernels must name at least one kernel")
    names = list(dict.fromkeys(_string_list(kernels, "kernels")))
    rows = {row["id"]: row for row in gates.kernel_rows(state)}
    for kernel_id in names:
        row = rows.get(kernel_id)
        _require(row is not None, f"kernel {kernel_id!r} is not part of the current plan")
        _require(
            row["ok"],
            f"kernel {kernel_id!r} is not accepted; only an accepted kernel needs a trace",
        )
        record = (state.get("kernels") or {}).get(kernel_id) or {}
        ready, _ = gates.kernel_trace_ready(state, kernel_id, record)
        _require(not ready, f"kernel {kernel_id!r} already pins a trace; nothing to waive")
    reason = _nonempty(payload.get("reason") or answer, "reason")
    question = _open_question(state)
    _require(question is not None, "no open question records the user's decision")
    state.setdefault("trace_waivers", []).append(
        {
            "kernels": names,
            "loop": str(loop["id"]),
            "at": now,
            "reason": reason,
            "question": cast(Mapping[str, Any], question)["id"],
        }
    )


def _waive_gate(state: dict[str, Any], event: Mapping[str, Any], now: str) -> None:
    _require(
        state.get("phase") == "BLOCKED_USER",
        "a waiver records the user's answer; ask first with `opt block`",
    )
    _record_waiver(state, event, now, "")


def _unblock(state: dict[str, Any], event: Mapping[str, Any], now: str) -> None:
    _require(state.get("phase") == "BLOCKED_USER", "the run is not blocked on a question")
    origin = state.get("blocked_from") or {}
    _require(origin.get("phase") in ("S1", "S2"), "blocked state lost its origin phase")
    answer = _nonempty(event.get("answer"), "answer")

    if "waive" in event:
        _record_waiver(state, _mapping(event["waive"], "waive"), now, answer)
    if "waive_findings" in event:
        _waive_findings(state, _mapping(event["waive_findings"], "waive_findings"), now)
    if "waive_traces" in event:
        _waive_traces(state, _mapping(event["waive_traces"], "waive_traces"), now, answer)

    restart = event.get("restart_loop")
    if restart is None:
        restart = origin.get("stage") == "DECIDE"
    restart = _flag(restart, "restart_loop")

    question = _open_question(state)
    _require(question is not None, "no open question to answer")
    cast(MutableMapping[str, Any], question)["answer"] = answer
    cast(MutableMapping[str, Any], question)["answered_at"] = now

    for key in ("stage1_extra_hours", "stage2_extra_hours"):
        if key in event:
            hours = _number(event[key], key)
            _require(hours >= 0, f"{key} must be >= 0")
            state["budget"][key] = float(state["budget"].get(key, 0.0) or 0.0) + hours

    paused = clock.hours_between(origin.get("at"), now)
    budget = state["budget"]
    budget["paused_hours"] = float(budget.get("paused_hours", 0.0) or 0.0) + paused
    phase_key = f"paused_{str(origin['phase']).lower()}_hours"
    budget[phase_key] = float(budget.get(phase_key, 0.0) or 0.0) + paused

    if restart and isinstance(state.get("loop"), Mapping):
        _archive_loop(state, "abandoned", f"user answer: {answer}", now, None)
        state["loop"] = None
    state["stage"] = None if restart else origin.get("stage")
    state["phase"] = origin["phase"]
    state["blocked_from"] = None

    # A waiver that answers a failed S1 decision moves the run on when the
    # waived gate now passes; the gate is recorded as the S1 receipt.
    answered = cast(Mapping[str, Any], question)["id"]
    if (
        state["phase"] == "S1"
        and state.get("loop") is None
        and any(grant.get("question") == answered for grant in gates.waiver_grants(state, "s1"))
    ):
        gate = gates.evaluate(state, "s1", now)
        if gate["pass"]:
            state["gates"]["s1"] = gate
            state["phase"] = "S2"


def _finish(state: dict[str, Any], event: Mapping[str, Any], now: str) -> None:
    _require(state.get("phase") != "DONE", "the run is already finished")
    reason = _nonempty(event.get("reason"), "reason")
    _require(
        reason not in STOP_VERDICTS,
        f"{reason!r} is a gate verdict; a manual stop records why the user stopped the run",
    )
    if state.get("phase") == "BLOCKED_USER":
        question = _open_question(state)
        if question is not None:
            question["answer"] = reason
            question["answered_at"] = now
        state["blocked_from"] = None
    _archive_loop(state, "finished", reason, now, None)
    state["phase"] = "DONE"
    state["stage"] = None
    state["loop"] = None
    state["stop_reason"] = reason
    state["stop_kind"] = "manual"


def _record_report(state: dict[str, Any], event: Mapping[str, Any], now: str) -> None:
    _require(state.get("phase") == "DONE", "a report is recorded after the run is finished")
    evidence.require("record the report", evidence.for_report(state))
    state["report"] = {
        "path": _nonempty(event.get("path"), "path"),
        "sha256": str(event.get("sha256") or ""),
        "verdict": gates.verdict(state),
        "at": now,
    }


def _record_kernel_trace(state: dict[str, Any], event: Mapping[str, Any], now: str) -> None:
    """Pin the recorded swimlane of one accepted kernel's programs.

    The trace is evidence, so it is accepted only from a succeeded job of this
    loop, written inside that job's directory, taken from the artifact the
    kernel's best result came from, and pinned by the bytes the verifier reads.
    """

    _require(
        state.get("stage") == "KERNEL_LOOPS",
        "kernel traces are recorded at the KERNEL_LOOPS stage",
    )
    loop = _require_loop(state)
    kernel_id = _nonempty(event.get("kernel"), "kernel")
    record = (state.get("kernels") or {}).get(kernel_id)
    _require(record is not None, f"kernel {kernel_id!r} is not part of the current plan")
    pin = kernel_trace_mod.normalize_pin(event.get("trace"))
    _require(
        pin["kernel"] == kernel_id,
        f"the kernel trace names kernel {pin['kernel']!r}, not {kernel_id!r}",
    )

    job_id = pin["job"]["id"]
    job_directory = _job_receipt(
        state, job_id, loop_id=str(loop["id"]), subject="kernel trace"
    )
    _require(
        Path(pin["job"]["dir"]).resolve() == job_directory.resolve(),
        f"the kernel trace cites job directory {pin['job']['dir']}, not {job_directory}",
    )
    document = kernel_trace_mod.verify_kernel_trace(
        pin, job_directory=job_directory, kernel=kernel_id
    )
    policy = gates.policy_of(state)
    _require(
        gates.hardware_ok({"hardware": document["device"]["model"]}, policy),
        f"the kernel trace was recorded on {document['device']['model']!r}, not the task device",
    )
    covered = [str(item) for item in record.get("covers") or []]
    missing_programs = [
        name for name in covered
        if not any(prog == name or prog.startswith(f"{name}_") for prog in pin["programs"])
    ]
    _require(
        not missing_programs,
        f"the kernel trace does not time program(s) the plan assigns to {kernel_id!r}: "
        f"{', '.join(missing_programs)}",
    )

    manifest = Path(document["artifact"]["path"]) / "artifact.json"
    _require(manifest.is_file(), f"{manifest}: the traced artifact manifest is missing")
    actual = _sha256_file(manifest)
    _require(
        actual == pin["artifact"]["sha256"],
        f"{manifest}: its sha256 is {actual[:12]}, not the pinned "
        f"{pin['artifact']['sha256'][:12]}; the kernel trace recorded a different artifact",
    )
    best = record.get("best")
    if isinstance(best, Mapping):
        measured = best.get("artifact_sha256")
        if isinstance(measured, str) and measured:
            _require(
                measured == pin["artifact"]["sha256"],
                f"the kernel trace describes artifact {pin['artifact']['sha256'][:12]}, "
                f"but the kernel's best result was measured on {measured[:12]}",
            )
    record["trace"] = pin


def _record_artifact(state: dict[str, Any], event: Mapping[str, Any], now: str) -> None:
    loop = _require_loop(state)
    _require(state.get("stage") == "INTEGRATE", "an artifact is recorded at the INTEGRATE stage")
    path = _nonempty(event.get("path"), "path")
    digest = _nonempty(event.get("artifact_sha256"), "artifact_sha256")
    _require(bool(_SHA256.match(digest)), "artifact_sha256 must be the sha256 of artifact.json")
    exit_status = event.get("verify_exit_code")
    _require(type(exit_status) is int, "verify_exit_code must be the exit code of `flagmega artifact verify`")
    verified = _flag(event.get("verified"), "verified")
    _require(verified == (exit_status == 0), "verified must match the verify exit code")
    record = {
        "path": path,
        "artifact_sha256": digest,
        "verified": verified,
        "verify_exit_code": exit_status,
        "verify_report": str(event.get("verify_report") or ""),
        "loop": loop["id"],
        "at": now,
    }
    if "generalization" in event:
        evidence = event["generalization"]
        _require(isinstance(evidence, Mapping), "generalization evidence must be an object")
        _flag(evidence.get("ok"), "generalization.ok")
        record["generalization"] = copy.deepcopy(dict(evidence))
    state["artifacts"]["loops"][loop["id"]] = record


def _publish_artifact(state: dict[str, Any], event: Mapping[str, Any], now: str) -> None:
    entry = _nonempty(event.get("entry"), "entry")
    output = _nonempty(event.get("output"), "output")
    artifact_path = _nonempty(event.get("artifact_path"), "artifact_path")
    digest = _nonempty(event.get("artifact_sha256"), "artifact_sha256")
    _require(bool(_SHA256.match(digest)), "artifact_sha256 must be the sha256 of artifact.json")
    files = event.get("files")
    _require(isinstance(files, Mapping) and bool(files), "published artifact entry must list at least one file")
    published = state.setdefault("artifacts", {}).setdefault("published", {})
    published[entry] = {
        "entry": entry,
        "output": output,
        "artifact_path": artifact_path,
        "artifact_sha256": digest,
        "files": {str(k): str(v) for k, v in sorted(files.items())},
        "at": now,
    }


def _record_gate(state: dict[str, Any], event: Mapping[str, Any], now: str) -> None:
    """Store a diagnostic evaluation; transition receipts live in ``gates``."""

    stage = str(event.get("stage") or "").lower()
    _require(stage in gates.GATE_STAGES, f"stage must be one of {', '.join(gates.GATE_STAGES)}")
    state["diagnostics"][stage] = gates.evaluate(state, stage, now)


def _running_jobs(state: Mapping[str, Any]) -> list[str]:
    return [job_id for job_id, record in (state.get("jobs") or {}).items() if record.get("status") == "running"]


def _set_parallel_jobs(state: dict[str, Any], event: Mapping[str, Any], now: str) -> None:
    limit = event.get("max_parallel_jobs")
    _require(type(limit) is int and limit >= 1, "max_parallel_jobs must be an integer >= 1")
    reason = _nonempty(event.get("reason"), "reason")
    state.setdefault("policy", {})["max_parallel_jobs"] = limit
    state.setdefault("budget", {}).setdefault("scaling", []).append(
        {"at": now, "max_parallel_jobs": limit, "reason": reason}
    )


def _record_job(state: dict[str, Any], event: Mapping[str, Any], now: str) -> None:
    job_id = _identifier(event.get("job_id"), "job_id")
    _require(job_id not in state["jobs"], f"job {job_id!r} is already recorded")
    limit = int(gates.policy_of(state)["max_parallel_jobs"])
    running = _running_jobs(state)
    _require(
        len(running) < limit,
        f"{len(running)} job(s) already running ({', '.join(sorted(running))}); "
        f"max_parallel_jobs is {limit}; `opt wait --any` first",
    )
    pid = event.get("pid")
    _require(pid is None or type(pid) is int, "pid must be an integer")
    state["jobs"][job_id] = {
        "id": job_id,
        "action": _nonempty(event.get("action"), "action"),
        "status": "running",
        "started_at": str(event.get("started_at") or now),
        "loop": (state.get("loop") or {}).get("id"),
        "pid": pid,
        "start_ticks": None,
        "job_file": str(event.get("job_file") or ""),
        "log": str(event.get("log") or ""),
        "worktree": str(event.get("worktree") or ""),
        "label": str(event.get("label") or ""),
    }


def _job_launched(state: dict[str, Any], event: Mapping[str, Any], now: str) -> None:
    job_id = _identifier(event.get("job_id"), "job_id")
    _require(job_id in state["jobs"], f"job {job_id!r} was never recorded")
    record = state["jobs"][job_id]
    _require(record.get("status") == "running", f"job {job_id!r} already ended as {record.get('status')}")
    pid = event.get("pid")
    _require(type(pid) is int and pid > 0, "pid must be a positive integer")
    ticks = event.get("start_ticks")
    _require(ticks is None or type(ticks) is int, "start_ticks must be an integer")
    record["pid"] = pid
    record["start_ticks"] = ticks
    record["launched_at"] = now


def _job_finished(state: dict[str, Any], event: Mapping[str, Any], now: str) -> None:
    job_id = _identifier(event.get("job_id"), "job_id")
    _require(job_id in state["jobs"], f"job {job_id!r} was never recorded")
    status = _nonempty(event.get("status"), "status")
    _require(status in ("succeeded", "failed", "cancelled"), f"unknown job status {status!r}")
    record = state["jobs"][job_id]
    _require(record.get("status") == "running", f"job {job_id!r} already ended as {record.get('status')}")
    record["status"] = status
    record["finished_at"] = str(event.get("finished_at") or now)
    record["exit_code"] = event.get("exit_code")
    record["error"] = str(event.get("error") or "")
    record["result"] = str(event.get("result") or "")
    if isinstance(event.get("gpus"), list):
        record["gpus"] = [dict(item) for item in event["gpus"] if isinstance(item, Mapping)]


def _verify_measurement(state: dict[str, Any], event: Mapping[str, Any], now: str) -> None:
    measurement_id = _identifier(event.get("id"), "id")
    status = _nonempty(event.get("status"), "status")
    _require(status in ("verified", "disputed"), "verification status must be verified or disputed")
    note = str(event.get("note") or "")
    _require(status != "disputed" or bool(note.strip()), "a dispute needs a note")
    verified_by = str(event.get("verified_by") or "").strip()
    if status == "verified" and verified_by:
        jobs = state.get("jobs") or {}
        _require(verified_by in jobs, f"verified_by names job {verified_by!r}, which was never recorded")
        _require(
            jobs[verified_by].get("status") == "succeeded",
            f"verified_by job {verified_by!r} ended as {jobs[verified_by].get('status')!r}; "
            "the verifier must finish before its verdict is recorded",
        )

    targets: list[MutableMapping[str, Any]] = []
    kernel_ids: set[str] = set()
    for kind in ("baseline", "sota_e2e"):
        candidate = state["measurements"].get(kind)
        if isinstance(candidate, Mapping) and candidate.get("id") == measurement_id:
            targets.append(cast(MutableMapping[str, Any], candidate))
    for candidate in state["measurements"]["candidates"]:
        if candidate.get("id") == measurement_id:
            targets.append(cast(MutableMapping[str, Any], candidate))
    for kernel_id, record in [
        *(state["kernels"] or {}).items(),
        *((state.get("kernel_archive") or {}).items()),
    ]:
        found = False
        if isinstance(record.get("sota"), Mapping) and record["sota"].get("id") == measurement_id:
            targets.append(cast(MutableMapping[str, Any], record["sota"]))
            found = True
        for candidate in record.get("results") or []:
            if candidate.get("id") == measurement_id:
                targets.append(cast(MutableMapping[str, Any], candidate))
                found = True
        if found:
            kernel_ids.add(kernel_id)
    if not targets:
        raise StateError(f"measurement {measurement_id!r} is not recorded")

    for target in targets:
        if status == "verified":
            _require(
                gates.runs_consistent(target),
                f"measurement {measurement_id!r} cannot be verified: it needs at least "
                f"{gates.MIN_RUNS} runs whose {target.get('statistic', 'median')} is its value",
            )
            loop_id = (
                target.get("loop")
                if target.get("kind") in ("candidate", "kernel_result", "sota_per_op")
                else None
            )
            timings = _job_evidence(state, target, loop_id)
            if timings is not None:
                target["runs_ms"] = timings
        target["status"] = status
        target["verified_by"] = str(event.get("verified_by") or "verifier")
        target["verified_at"] = now
        if note:
            target["note"] = note
    _recompute_best(state)
    for kernel_id in kernel_ids:
        _recompute_kernel(state, kernel_id)


# ---------------------------------------------------------------------------
# transitions

def _noop(state: dict[str, Any], event: Mapping[str, Any], now: str) -> None:
    return None


_HANDLERS = {
    "task_frozen": _noop,
    "start_stage1": _start_stage1,
    "record_measurement": _record_measurement,
    "record_profile": _record_profile,
    "record_analysis": _record_analysis,
    "record_plan": _record_plan,
    "replan": _replan,
    "start_loop": _start_loop,
    "start_attempt": _start_attempt,
    "advance_stage": _advance_stage,
    "close_loop": _close_loop,
    "block": _block,
    "unblock": _unblock,
    "waive_gate": _waive_gate,
    "finish": _finish,
    "record_report": _record_report,
    "record_kernel_trace": _record_kernel_trace,
    "record_artifact": _record_artifact,
    "publish_artifact": _publish_artifact,
    "record_gate": _record_gate,
    "set_parallel_jobs": _set_parallel_jobs,
    "record_job": _record_job,
    "job_launched": _job_launched,
    "job_finished": _job_finished,
    "verify_measurement": _verify_measurement,
}


def transition(
    state: Mapping[str, Any],
    event: Mapping[str, Any],
    now: str | None = None,
) -> dict[str, Any]:
    """Return the state after ``event``; raise ``StateError`` when illegal."""

    at = now or clock.utcnow()
    document = _mapping(event, "event")
    kind = _nonempty(document.get("type"), "event.type")
    handler = _HANDLERS.get(kind)
    if handler is None:
        raise StateError(f"unknown event type {kind!r}")
    phase = state.get("phase")
    if phase == "BLOCKED_USER" and kind not in _BLOCKED_EVENTS:
        origin = state.get("blocked_from") or {}
        raise StateError(
            f"the run is waiting on the user ({origin.get('question', 'open question')}); "
            "answer it with `opt unblock --answer ...` before any workflow step"
        )
    if phase == "DONE" and kind not in _DONE_EVENTS:
        raise StateError(f"the run is finished; {kind} is not accepted")
    new = copy.deepcopy(dict(state))
    handler(new, document, at)
    new["updated_at"] = at
    return new


# ---------------------------------------------------------------------------
# persistence

def read_events(work_dir: str | Path) -> list[dict[str, Any]]:
    path = events_path(work_dir)
    if not path.is_file():
        return []
    records = []
    for number, line in enumerate(path.read_text(encoding="utf-8").split("\n"), start=1):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as error:
            raise StateError(f"{path}:{number}: corrupt event record: {error}") from error
    return records


def _replay(state: dict[str, Any], events: list[dict[str, Any]]) -> dict[str, Any]:
    """Apply logged events the snapshot has not seen yet."""

    revision = int(state.get("revision", 0))
    for record in events:
        if int(record.get("revision", -1)) <= revision:
            continue
        _require(
            int(record["revision"]) == revision + 1,
            f"event log skips from revision {revision} to {record['revision']}",
        )
        state = transition(state, record["event"], record["at"])
        revision += 1
        state["revision"] = revision
    return state


def _read_snapshot(work_dir: str | Path) -> dict[str, Any] | None:
    path = state_path(work_dir)
    if not path.is_file():
        return None
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise StateError(f"{path}: cannot read run state: {error}") from error
    _require(
        isinstance(state, dict) and state.get("schema") == STATE_SCHEMA,
        f"{path}: not a {STATE_SCHEMA} run state",
    )
    return state


def load_state(work_dir: str | Path) -> dict[str, Any] | None:
    """The current run state, including events the snapshot has not caught up on."""

    state = _read_snapshot(work_dir)
    if state is None:
        return None
    return _replay(state, read_events(work_dir))


def _write_project_pointer(work_dir: str | Path) -> None:
    """Publish the frozen run's location independently of its evidence."""

    try:
        if not frozen_path(work_dir).is_file():
            return
        work = Path(work_dir).resolve()
        for project in (work, *work.parents):
            if (project / ".git").is_dir():
                break
        else:
            return
        pointer = project / hook.POINTER_FILE
        pointer.parent.mkdir(parents=True, exist_ok=True)
        payload = {"schema": hook.POINTER_SCHEMA, "work_dir": str(work)}
        # Different runs in one project hold different state locks.
        temporary = tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=pointer.parent, prefix=f".{pointer.name}.", delete=False,
        )
        try:
            with temporary:
                json.dump(payload, temporary)
                temporary.write("\n")
            os.replace(temporary.name, pointer)
        finally:
            Path(temporary.name).unlink(missing_ok=True)
    except OSError as error:
        _LOG.warning("cannot publish the project pointer for %s: %s", work_dir, error)


def _save_state(work_dir: str | Path, state: Mapping[str, Any]) -> None:
    atomic_write_text(
        state_path(work_dir),
        json.dumps(state, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
    )
    _write_project_pointer(work_dir)


def _append_event(
    work_dir: str | Path,
    event: Mapping[str, Any],
    revision: int,
    at: str,
) -> None:
    path = events_path(work_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"schema": EVENT_SCHEMA, "revision": revision, "at": at, "event": dict(event)}
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _ensure_state_locked(work_dir: str | Path, now: str) -> dict[str, Any]:
    task = load_frozen(work_dir)
    digest = task_sha256(task)
    snapshot = _read_snapshot(work_dir)
    if snapshot is not None:
        current = _replay(snapshot, read_events(work_dir))
        if current.get("task_sha256") != digest:
            raise StateError(
                "the frozen task contract changed after this run started "
                f"({str(current.get('task_sha256'))[:12]} -> {digest[:12]}); "
                "start a new run or restore the frozen contract"
            )
        if not current.get("work_dir"):
            # Runs created before the state named its directory are migrated in
            # place: the figure boundary resolves the figures from this path.
            current["work_dir"] = str(Path(work_dir).resolve())
            _save_state(work_dir, current)
        if current.get("revision") != snapshot.get("revision"):
            _save_state(work_dir, current)
        return current
    state = new_state(task, now, work_dir)
    _append_event(work_dir, {"type": "task_frozen", "sha256": digest}, state["revision"], now)
    _save_state(work_dir, state)
    return state


def ensure_state(work_dir: str | Path, now: str | None = None) -> dict[str, Any]:
    """Load the run state, creating it from the frozen contract on first use."""

    at = now or clock.utcnow()
    with _locked(work_dir):
        return _ensure_state_locked(work_dir, at)


def apply_event(
    work_dir: str | Path,
    event: Mapping[str, Any],
    now: str | None = None,
) -> dict[str, Any]:
    """Record one event and return the new state snapshot.

    The event is appended and fsynced before the snapshot is rewritten.
    """

    at = now or clock.utcnow()
    with _locked(work_dir):
        return _apply_event_locked(work_dir, event, at)


def _apply_event_locked(
    work_dir: str | Path, event: Mapping[str, Any], at: str,
) -> dict[str, Any]:
    state = _ensure_state_locked(work_dir, at)
    new = transition(state, event, at)
    new["revision"] = int(state.get("revision", 0)) + 1
    _append_event(work_dir, event, new["revision"], at)
    _save_state(work_dir, new)
    return new


def freeze_contract(work_dir: str | Path) -> dict[str, Any]:
    """Freeze ``task.yaml`` unless that would change the contract of a live run."""

    with _locked(work_dir):
        snapshot = _read_snapshot(work_dir)
        if snapshot is not None:
            draft = load_task(task_path(work_dir))
            digest = task_sha256(draft)
            if digest != snapshot.get("task_sha256"):
                raise TaskError(
                    "a run already uses the frozen contract "
                    f"{str(snapshot.get('task_sha256'))[:12]}; the draft ({digest[:12]}) would change it. "
                    "Start a new work directory for a new contract."
                )
            if frozen_path(work_dir).is_file():
                task = load_frozen(work_dir)
                _write_project_pointer(work_dir)
                return task
        task = freeze_task(work_dir)
        _write_project_pointer(work_dir)
        return task
