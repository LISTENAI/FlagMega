# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Per-kernel swimlanes from one recorded decode step.

An accepted kernel is a delivered improvement, so the run must pin where the
kernel's time goes instead of describing it.  ``opt kernel trace`` runs the
artifact on the leased device, times one untimed step at every prepared launch
(the same recorder the profile's graph trace uses), filters the launches down
to the programs the reported kernel covers, and writes the result as a
``flagmega.kernel-trace/v1`` swimlane document inside the dispatched job.

The document is the evidence: one panel, one ``hardware`` lane per program, and
one interval per launch whose extent is the launch lifetime on the device
clock.  It is pinned by sha256 in the run state, verified again every time the
INTEGRATE boundary or ``figures collect`` reads it, and redrawn only from the
pinned bytes, so a hand-edited swimlane cannot pass for a recorded one.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from flagmega.optimize.errors import StateError
from flagmega.optimize.render import swimlane

KERNEL_TRACE_SCHEMA = "flagmega.kernel-trace/v1"
KERNEL_TRACE_FILENAME = "kernel-trace.json"
DEFAULT_WARMUP = 2

_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_TRACE_KEYS = {
    "schema",
    "schema_version",
    "synthetic",
    "title",
    "kernel",
    "programs",
    "artifact",
    "device",
    "created_at",
    "invocation",
    "clock",
    "window_ns",
    "panels",
}
_PIN_KEYS = {
    "path",
    "sha256",
    "kernel",
    "artifact",
    "programs",
    "window_ns",
    "launches",
    "captured_at",
    "job",
}


# ---------------------------------------------------------------------------
# small validators


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise StateError(message)


def _mapping(value: Any, field: str) -> dict[str, Any]:
    _require(isinstance(value, Mapping), f"{field} must be an object")
    return dict(value)  # type: ignore[arg-type]


def _nonempty(value: Any, field: str) -> str:
    _require(isinstance(value, str) and bool(value.strip()), f"{field} must be a nonempty string")
    return str(value).strip()


def _integer(value: Any, field: str) -> int:
    _require(type(value) is int, f"{field} must be an integer")
    return int(value)  # type: ignore[arg-type]


def _programs(value: Any, field: str) -> list[str]:
    _require(
        isinstance(value, Sequence) and not isinstance(value, (str, bytes)),
        f"{field} must be a list of program names",
    )
    names = [_nonempty(item, f"{field}[]") for item in value]
    _require(bool(names), f"{field} must name at least one program")
    _require(len(set(names)) == len(names), f"{field} must be unique")
    return names


def _artifact(value: Any, field: str) -> dict[str, str]:
    artifact = _mapping(value, field)
    path = _nonempty(artifact.get("path"), f"{field}.path")
    _require(Path(path).is_absolute(), f"{field}.path must be an absolute path")
    digest = _nonempty(artifact.get("sha256"), f"{field}.sha256")
    _require(bool(_SHA256.match(digest)), f"{field}.sha256 must be a sha256 hex digest")
    return {"path": path, "sha256": digest}


def _clock(value: Any, field: str) -> dict[str, Any]:
    clock = _mapping(value, field)
    _require(
        set(clock) == {"source", "resolution_ns"},
        f"{field} must hold exactly source and resolution_ns",
    )
    source = _nonempty(clock.get("source"), f"{field}.source")
    resolution = _integer(clock.get("resolution_ns"), f"{field}.resolution_ns")
    _require(resolution > 0, f"{field}.resolution_ns must be positive")
    return {"source": source, "resolution_ns": resolution}


def _window(value: Any, field: str) -> list[int]:
    _require(
        isinstance(value, list) and len(value) == 2,
        f"{field} must be two integer timestamps",
    )
    start = _integer(value[0], field)
    end = _integer(value[1], field)
    _require(start == 0 and end > 0, f"{field} must start at zero and span positive time")
    return [start, end]


def _unknown(document: Mapping[str, Any], allowed: set[str], field: str) -> None:
    extra = sorted(set(document) - allowed)
    _require(not extra, f"{field} has unknown keys: {', '.join(extra)}")


# ---------------------------------------------------------------------------
# building the document


def build_document(
    trace: Any,
    *,
    kernel: str,
    programs: Sequence[str],
    invocation: str | None = None,
    step_label: str = "decode step",
) -> dict[str, Any]:
    """Rebase one recorded step onto the launches of ``programs``.

    ``trace`` is a ``flagmega.graph-trace/v1`` document, already validated by
    the recorder.  Every requested program must have launched in that step;
    the panel's window starts at the earliest selected launch, so the drawn
    timeline is the kernel's own share of the step.
    """

    from flagmega.runtime.profiling.graph_trace import normalize_trace

    trace = normalize_trace(trace, error_cls=StateError)
    kernel = _nonempty(kernel, "kernel")
    names = _programs(list(programs), "programs")
    invocation = _nonempty(invocation, "invocation") if invocation is not None else f"step-{trace['step']}"

    spans: dict[str, list[tuple[int, int]]] = {name: [] for name in names}
    for launch in trace["launches"]:
        name = str(launch["name"])
        if name in spans:
            spans[name].append((int(launch["start_ns"]), int(launch["end_ns"])))
    missing = [name for name in names if not spans[name]]
    _require(
        not missing,
        f"program(s) {', '.join(missing)} never launched in the traced step; "
        "name programs from the artifact's launch graph",
    )

    starts = [start for items in spans.values() for start, _ in items]
    ends = [end for items in spans.values() for _, end in items]
    origin = min(starts)
    finish = max(ends)
    _require(finish > origin, "the selected programs span no device time")

    lanes = []
    counter = 0
    for name in names:
        intervals = []
        for start, end in sorted(spans[name]):
            counter += 1
            intervals.append(
                {
                    "id": f"i{counter:04d}",
                    "label": f"launch {len(intervals) + 1}",
                    "kind": "unknown",
                    "evidence": "inflight_envelope",
                    "start_ns": start - origin,
                    "end_ns": end - origin,
                }
            )
        lanes.append(
            {
                "id": name,
                "label": name,
                "scope": "launch to completion on the device timeline",
                "kind": "hardware",
                "status": "captured",
                "intervals": intervals,
            }
        )

    clock = _clock(trace["clock"], "kernel trace.clock")
    document = {
        "schema": KERNEL_TRACE_SCHEMA,
        "schema_version": 1,
        "synthetic": False,
        "title": f"Kernel {kernel}: program lifetimes over one {step_label}",
        "kernel": kernel,
        "programs": names,
        "artifact": _artifact(trace["artifact"], "kernel trace.artifact"),
        "device": dict(trace["device"]),
        "created_at": trace["created_at"],
        "invocation": invocation,
        "clock": clock,
        "window_ns": [0, finish - origin],
        "panels": [
            {
                "label": kernel,
                "invocation": invocation,
                "scope": f"one {step_label}, device timeline",
                "timebase": {**clock, "alignment": "validated_common"},
                "lanes": lanes,
            }
        ],
    }
    return normalize_kernel_trace(document)


def normalize_kernel_trace(document: Any) -> dict[str, Any]:
    """Validate a ``flagmega.kernel-trace/v1`` document and return it canonical.

    Used wherever the evidence is read back, so a hand-edited file cannot pass
    for what the recorder wrote: the document is always a real recording
    (``synthetic`` false), exactly one panel, one ``hardware`` lane per named
    program in order, and launch-lifetime intervals inside the window.
    """

    document = _mapping(document, "kernel trace")
    _require(
        document.get("schema") == KERNEL_TRACE_SCHEMA,
        f"kernel trace.schema must be {KERNEL_TRACE_SCHEMA!r}",
    )
    try:
        swimlane.validate(document)
    except ValueError as error:
        raise StateError(f"kernel trace: {error}") from error
    _unknown(document, _TRACE_KEYS, "kernel trace")
    _require(
        document.get("synthetic") is False,
        "a recorded kernel trace must not be synthetic",
    )

    kernel = _nonempty(document.get("kernel"), "kernel trace.kernel")
    names = _programs(document.get("programs"), "kernel trace.programs")
    artifact = _artifact(document.get("artifact"), "kernel trace.artifact")
    device = _mapping(document.get("device"), "kernel trace.device")
    model = _nonempty(device.get("model"), "kernel trace.device.model")
    created_at = _nonempty(document.get("created_at"), "kernel trace.created_at")
    invocation = _nonempty(document.get("invocation"), "kernel trace.invocation")
    clock = _clock(document.get("clock"), "kernel trace.clock")
    window = _window(document.get("window_ns"), "kernel trace.window_ns")

    panels = document.get("panels")
    _require(
        isinstance(panels, list) and len(panels) == 1,
        "kernel trace.panels must hold exactly one panel",
    )
    panel = panels[0]
    _require(panel.get("label") == kernel, "kernel trace.panels[0].label must name the kernel")
    _require(
        panel.get("invocation") == invocation,
        "kernel trace.panels[0].invocation must match the document",
    )
    _require(
        panel.get("timebase") == {**clock, "alignment": "validated_common"},
        "kernel trace.panels[0].timebase must name the recorded clock as validated_common",
    )
    lanes = panel.get("lanes")
    _require(isinstance(lanes, list), "kernel trace.panels[0].lanes must be a list")
    _require(
        [lane.get("id") for lane in lanes] == names,
        "kernel trace.panels[0].lanes must name the traced programs in order",
    )

    ends: list[int] = []
    starts: list[int] = []
    for lane in lanes:
        _require(
            lane.get("kind") == "hardware" and lane.get("status") == "captured",
            f"program {lane.get('id')!r} must be a captured hardware lane",
        )
        intervals = lane.get("intervals")
        _require(
            isinstance(intervals, list) and bool(intervals),
            f"program {lane.get('id')!r} recorded no launch",
        )
        for interval in intervals:
            _require(
                interval.get("kind") == "unknown" and interval.get("evidence") == "inflight_envelope",
                "a launch lifetime is an in-flight envelope, not observed activity",
            )
            start = _integer(interval.get("start_ns"), "kernel trace interval.start_ns")
            end = _integer(interval.get("end_ns"), "kernel trace interval.end_ns")
            _require(
                window[0] <= start <= end <= window[1],
                "every interval must lie inside the kernel trace window",
            )
            starts.append(start)
            ends.append(end)
    _require(min(starts) == 0, "kernel trace.window_ns must start at the first launch")
    _require(
        window[1] == max(ends),
        "kernel trace.window_ns must end at the last program's end",
    )

    return {
        "schema": KERNEL_TRACE_SCHEMA,
        "schema_version": 1,
        "synthetic": False,
        "title": str(document["title"]),
        "kernel": kernel,
        "programs": names,
        "artifact": artifact,
        "device": {"model": model},
        "created_at": created_at,
        "invocation": invocation,
        "clock": clock,
        "window_ns": window,
        "panels": [
            {
                "label": kernel,
                "invocation": invocation,
                "scope": str(panel["scope"]),
                "timebase": {**clock, "alignment": "validated_common"},
                "lanes": [
                    {
                        "id": str(lane["id"]),
                        "label": str(lane["label"]),
                        "scope": str(lane["scope"]),
                        "kind": "hardware",
                        "status": "captured",
                        "intervals": [
                            {
                                "id": str(interval["id"]),
                                "label": str(interval["label"]),
                                "kind": "unknown",
                                "evidence": "inflight_envelope",
                                "start_ns": int(interval["start_ns"]),
                                "end_ns": int(interval["end_ns"]),
                            }
                            for interval in lane["intervals"]
                        ],
                    }
                    for lane in lanes
                ],
            }
        ],
    }


# ---------------------------------------------------------------------------
# the pin


def normalize_pin(value: Any) -> dict[str, Any]:
    """Validate the state's pin for one trace file and return it canonical."""

    pin = _mapping(value, "trace")
    _unknown(pin, _PIN_KEYS, "trace")
    path = _nonempty(pin.get("path"), "trace.path")
    _require(Path(path).is_absolute(), "trace.path must be an absolute path")
    digest = _nonempty(pin.get("sha256"), "trace.sha256")
    _require(bool(_SHA256.match(digest)), "trace.sha256 must be a sha256 hex digest")
    kernel = _nonempty(pin.get("kernel"), "trace.kernel")
    artifact = _artifact(pin.get("artifact"), "trace.artifact")
    programs = _programs(pin.get("programs"), "trace.programs")
    window = _window(pin.get("window_ns"), "trace.window_ns")
    launches = _integer(pin.get("launches"), "trace.launches")
    _require(launches >= 1, "trace.launches must count at least one launch")
    captured_at = _nonempty(pin.get("captured_at"), "trace.captured_at")
    job = _mapping(pin.get("job"), "trace.job")
    _require(set(job) == {"id", "dir"}, "trace.job must hold exactly id and dir")
    job_id = _nonempty(job.get("id"), "trace.job.id")
    job_dir = _nonempty(job.get("dir"), "trace.job.dir")
    _require(Path(job_dir).is_absolute(), "trace.job.dir must be an absolute path")
    return {
        "path": path,
        "sha256": digest,
        "kernel": kernel,
        "artifact": artifact,
        "programs": programs,
        "window_ns": window,
        "launches": launches,
        "captured_at": captured_at,
        "job": {"id": job_id, "dir": job_dir},
    }


def write_document(
    document: Mapping[str, Any],
    path: str | Path,
    *,
    job: Mapping[str, Any],
) -> dict[str, Any]:
    """Write ``document`` canonically and return the pin that records its bytes."""

    normalized = normalize_kernel_trace(document)
    data = (json.dumps(normalized, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return pin_document(target, job=job)


def pin_document(path: str | Path, *, job: Mapping[str, Any]) -> dict[str, Any]:
    """Return the pin of an already-written trace file, hashing its bytes.

    ``opt kernel trace`` writes the document inside the dispatched job, where
    it cannot record evidence about a job that is still running.  The
    orchestrator pins the file afterwards with ``opt kernel record``, which
    re-reads the bytes here so the recorded sha256 is the one the verifier
    hashes.  An invalid document is refused by the same normalizer the
    capture used.
    """

    target = Path(path)
    try:
        data = target.read_bytes()
    except OSError as error:
        raise StateError(f"{target}: cannot read the kernel trace: {error}") from error
    try:
        document = normalize_kernel_trace(json.loads(data.decode("utf-8")))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise StateError(f"{target}: the kernel trace is not JSON: {error}") from error
    launches = sum(
        len(lane["intervals"]) for panel in document["panels"] for lane in panel["lanes"]
    )
    return normalize_pin(
        {
            "path": str(target.absolute()),
            "sha256": hashlib.sha256(data).hexdigest(),
            "kernel": document["kernel"],
            "artifact": document["artifact"],
            "programs": document["programs"],
            "window_ns": document["window_ns"],
            "launches": launches,
            "captured_at": document["created_at"],
            "job": {"id": str(job.get("id") or ""), "dir": str(job.get("dir") or "")},
        }
    )


# ---------------------------------------------------------------------------
# capture


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def capture(
    *,
    kernel: str,
    programs: Sequence[str],
    artifact: str | Path,
    inputs: Sequence[str | Path],
    output: str | Path | None = None,
    device: str | None = None,
    warmup: int = DEFAULT_WARMUP,
    job_id: str | None = None,
    job_dir: str | Path | None = None,
    invocation: str | None = None,
    step_label: str = "decode step",
    now: str | None = None,
    backend: Any = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Time one decode step and pin ``kernel``'s program lifetimes inside the job.

    The capture must run inside a dispatched job, writes below that job's
    directory, and records the artifact manifest's digest, so the state can
    prove both the producer and the build the swimlane describes.
    """

    kernel = _nonempty(kernel, "kernel")
    names = _programs(list(programs), "programs")
    warmup = _integer(warmup, "warmup")
    _require(warmup >= 0, "warmup must not be negative")

    job_id = (job_id or os.environ.get("FLAGMEGA_JOB_ID") or "").strip()
    job_dir_text = (
        str(job_dir) if job_dir is not None else (os.environ.get("FLAGMEGA_JOB_DIR") or "")
    ).strip()
    _require(
        bool(job_id and job_dir_text),
        "kernel trace capture must run inside a dispatched job "
        "(`flagmega opt dispatch --gpu auto -- ...`) so the trace cites the job that produced it",
    )
    job_directory = Path(job_dir_text).resolve()
    output_directory = Path(output).resolve() if output is not None else job_directory / "kernel-trace"
    _require(
        output_directory.is_relative_to(job_directory),
        f"kernel trace capture must write inside the job directory {job_directory}, "
        f"not {output_directory}; the recorder proves the job wrote the file",
    )

    artifact_directory = Path(artifact).resolve()
    manifest = artifact_directory / "artifact.json"
    _require(
        manifest.is_file(),
        f"{manifest}: kernel trace capture needs an executable artifact directory "
        "(`flagmega compile ... --emit-executable --output <dir>`)",
    )
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()

    input_paths = [Path(path) for path in inputs]
    _require(bool(input_paths), "kernel trace capture needs at least one --input tensor")

    from flagmega.optimize.profile import _TorchBackend, capture_device

    device = capture_device(device)
    if backend is None:
        backend = _TorchBackend(device)
    runner = backend.runner(artifact_directory, tuple(str(path) for path in input_paths), device)
    recorder: Any = None
    try:
        runner.reset()
        for _ in range(warmup):
            runner.step()
        backend.synchronize()

        from flagmega.runtime.profiling import graph_trace as graph_trace_mod

        recorder = graph_trace_mod.GraphTrace(backend.graph_clock())
        with recorder:
            runner.reset()
            recorder.begin_step()
            runner.step()
            recorder.end_step()
    finally:
        runner.close()

    assert recorder is not None
    created_at = now or _now()
    try:
        trace = recorder.document(
            artifact={"path": str(artifact_directory), "sha256": digest},
            device=backend.device_info(),
            created_at=created_at,
        )
    except graph_trace_mod.GraphTraceError as error:
        raise StateError(f"kernel trace: {error}") from error
    document = build_document(
        trace, kernel=kernel, programs=names, invocation=invocation
    )
    output_directory.mkdir(parents=True, exist_ok=True)
    pin = write_document(
        document,
        output_directory / KERNEL_TRACE_FILENAME,
        job={"id": job_id, "dir": str(job_directory)},
    )
    return document, pin


# ---------------------------------------------------------------------------
# verification


def verify_kernel_trace(
    pin: Any,
    *,
    job_directory: str | Path,
    kernel: str,
    artifact: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Re-check the pinned file and return its normalized document.

    The pin is only as good as the bytes it names, so verification re-hashes
    the file, re-validates the document, and checks that the pin, the file, and
    the caller all describe the same kernel, artifact, window, and launches.
    """

    pin = normalize_pin(pin)
    path = Path(pin["path"])
    directory = Path(job_directory).resolve()
    _require(
        path.resolve().is_relative_to(directory),
        f"{path}: the kernel trace must be written inside the job directory {directory}",
    )
    _require(path.is_file(), f"{path}: the pinned kernel trace is missing")
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    _require(
        actual == pin["sha256"],
        f"{path}: its sha256 is {actual[:12]}, not {pin['sha256'][:12]}; "
        "the kernel trace changed since capture",
    )
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise StateError(f"{path}: the pinned kernel trace is not JSON: {error}") from error
    document = normalize_kernel_trace(document)

    _require(pin["kernel"] == kernel, f"the kernel trace names kernel {pin['kernel']!r}, not {kernel!r}")
    _require(document["kernel"] == kernel, f"{path}: the document names kernel {document['kernel']!r}")
    _require(document["programs"] == pin["programs"], f"{path}: the program list changed since capture")
    _require(document["window_ns"] == pin["window_ns"], f"{path}: the window changed since capture")
    _require(document["created_at"] == pin["captured_at"], f"{path}: the capture time changed")
    launches = sum(
        len(lane["intervals"]) for panel in document["panels"] for lane in panel["lanes"]
    )
    _require(launches == pin["launches"], f"{path}: it holds {launches} launches, not {pin['launches']}")
    _require(
        document["artifact"] == pin["artifact"],
        f"{path}: the artifact pin changed since capture",
    )
    if artifact is not None:
        recorded = document["artifact"]
        _require(
            Path(recorded["path"]).resolve() == Path(str(artifact.get("path") or "")).resolve()
            and recorded["sha256"] == artifact.get("sha256"),
            f"{path}: the kernel trace recorded a different artifact "
            f"({recorded['sha256'][:12]}) than the one it is compared with",
        )
    return document
