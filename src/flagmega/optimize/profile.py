# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Tool-owned profiling for the optimization workflow.

A profile decides where whole loops of work go, so the tool owns the default
capture, the operator table, the derived hotspots, and the provenance around
them.  Agents may add kernel-level instrumentation on top, but the document
they hand to ``flagmega opt profile`` must satisfy this schema and carry the
job that produced it.

The capture core is deliberately backend-injectable: tests drive it without
CUDA, and ``flagmega opt profile capture`` supplies the torch backend.
"""

from __future__ import annotations

import base64
import gc
import hashlib
import importlib
import json
import math
import os
import re
import sys
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager, nullcontext, redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any

from flagmega.optimize.errors import StateError
from flagmega.optimize.task import atomic_write_text
from flagmega.runtime.core.device_backend import device_namespace, prepare_device_io, torch_stream

PROFILE_SCHEMA = "flagmega.profile/v1"
PROFILE_FILENAME = "profile.json"
TRACE_FILENAME = "trace.json"

MIN_STEPS = 2
MAX_OVERHEAD_PCT = 200.0
DEFAULT_STEPS = 20
DEFAULT_WARMUP = 5
DEFAULT_TOP = 20
DEFAULT_THRESHOLD_PCT = 90.0

_SHA256 = re.compile(r"^[0-9a-f]{64}$")

_TOP_KEYS = {
    "schema",
    "created_at",
    "artifact",
    "device",
    "environment",
    "command",
    "job",
    "inputs",
    "steps",
    "warmup",
    "top",
    "threshold",
    "control",
    "operators",
    "total_device_ms",
    "hotspots",
    "summary",
    "trace",
    "ttgir",
    "graph",
}
_ARTIFACT_KEYS = {"path", "sha256"}
_DEVICE_KEYS = {"model", "uuid", "driver", "torch", "cuda", "npu", "cann", "triton", "capability"}
_JOB_KEYS = {"id", "dir", "label"}
_CONTROL_KEYS = {"unprofiled", "profiled", "overhead_pct"}
_RUNS_KEYS = {"runs", "median_ms", "steps"}
_OPERATOR_KEYS = {"name", "calls", "device_ms", "percent"}
_GRAPH_KEYS = {"path", "sha256", "step", "steps", "launches", "window_ns", "clock"}
_GRAPH_CLOCK_KEYS = {"source", "resolution_ns"}


# ---------------------------------------------------------------------------
# small validators, kept local so ``state`` can import this module


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise StateError(message)


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    _require(isinstance(value, Mapping), f"{name} must be an object")
    return value


def _nonempty(value: Any, name: str) -> str:
    _require(isinstance(value, str), f"{name} must be a string")
    text = value.strip()
    _require(bool(text), f"{name} must not be empty")
    return text


def _integer(value: Any, name: str) -> int:
    _require(type(value) is int, f"{name} must be an integer")
    return value


def _number(value: Any, name: str) -> float:
    _require(isinstance(value, (int, float)) and not isinstance(value, bool), f"{name} must be a number")
    number = float(value)
    _require(math.isfinite(number), f"{name} must be finite")
    return number


def _strings(value: Any, name: str) -> list[str]:
    _require(isinstance(value, list) and bool(value), f"{name} must be a non-empty list of strings")
    return [_nonempty(item, f"{name}[{index}]") for index, item in enumerate(value)]


def _unknown(document: Mapping[str, Any], allowed: set[str], name: str) -> None:
    extra = sorted(set(document) - allowed)
    _require(not extra, f"{name} has unknown field(s): {', '.join(extra)}")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


# ---------------------------------------------------------------------------
# derivation


def derive_hotspots(
    operators: Sequence[Mapping[str, Any]],
    *,
    top: int = DEFAULT_TOP,
    threshold: float = DEFAULT_THRESHOLD_PCT,
) -> list[str]:
    """The operators worth planning, from device time alone.

    Walk the descending table until ``threshold`` percent of device time is
    covered or ``top`` rows have been taken.  A tie breaks by name so two
    captures of the same workload name the same list.
    """

    _require(top >= 1, "profile.top must be at least 1")
    _require(0 < threshold <= 100, "profile.threshold must be in (0, 100]")
    total = sum(float(operator.get("device_ms", 0.0)) for operator in operators)
    if total <= 0:
        return []
    ordered = sorted(operators, key=lambda operator: (-float(operator["device_ms"]), str(operator["name"])))
    chosen: list[str] = []
    covered = 0.0
    for operator in ordered:
        chosen.append(str(operator["name"]))
        covered += float(operator["device_ms"])
        if covered / total * 100 >= threshold or len(chosen) >= top:
            break
    return chosen


def _summarize(
    operators: Sequence[Mapping[str, Any]],
    hotspots: Sequence[str],
    total: float,
) -> str:
    top = operators[0]
    selected = set(hotspots)
    covered = sum(float(operator["device_ms"]) for operator in operators if operator["name"] in selected)
    coverage = covered / total * 100
    return (
        f"{total:.3f} ms of device time across {len(operators)} operator(s); "
        f"{len(hotspots)} hotspot(s) cover {coverage:.1f}%; "
        f"top: {top['name']} ({top['percent']:.1f}%)"
    )


# ---------------------------------------------------------------------------
# validation


def normalize_profile(document: Any) -> dict[str, Any]:
    """Validate a ``flagmega.profile/v1`` document and derive its table.

    Derived fields (percentages, medians, overhead, hotspots, and the summary)
    are recomputed from the raw samples and the operator rows.  A stored value
    that disagrees with the derivation is ignored, so an agent-authored list
    can never become the plan's hotspot list.
    """

    document = _mapping(document, "profile")
    _unknown(document, _TOP_KEYS, "profile")
    _require(
        document.get("schema") == PROFILE_SCHEMA,
        f"profile.schema must be {PROFILE_SCHEMA!r}",
    )

    created_at = document.get("created_at")
    created_at = _now() if created_at is None else _nonempty(created_at, "profile.created_at")

    artifact = _mapping(document.get("artifact"), "profile.artifact")
    _unknown(artifact, _ARTIFACT_KEYS, "profile.artifact")
    artifact_path = _nonempty(artifact.get("path"), "profile.artifact.path")
    _require(
        Path(artifact_path).is_absolute(),
        "profile.artifact.path must be an absolute path so the artifact can be re-hashed",
    )
    digest = _nonempty(artifact.get("sha256"), "profile.artifact.sha256")
    _require(bool(_SHA256.match(digest)), "profile.artifact.sha256 must be a sha256 hex digest")

    device = _mapping(document.get("device"), "profile.device")
    _unknown(device, _DEVICE_KEYS, "profile.device")
    canonical_device = {"model": _nonempty(device.get("model"), "profile.device.model")}
    for key in sorted(_DEVICE_KEYS - {"model"}):
        if key in device:
            canonical_device[key] = _nonempty(device[key], f"profile.device.{key}")

    command = _strings(document.get("command"), "profile.command")

    job = _mapping(document.get("job"), "profile.job")
    _unknown(job, _JOB_KEYS, "profile.job")
    canonical_job = {"id": _nonempty(job.get("id"), "profile.job.id")}
    for key in ("dir", "label"):
        if key in job:
            canonical_job[key] = _nonempty(job[key], f"profile.job.{key}")

    inputs: list[str] | None = None
    if document.get("inputs") is not None:
        inputs = _strings(document.get("inputs"), "profile.inputs")

    steps = _integer(document.get("steps"), "profile.steps")
    _require(
        steps >= MIN_STEPS,
        f"profile.steps must be at least {MIN_STEPS}; one sample cannot separate signal from noise",
    )
    warmup = _integer(document.get("warmup", 0), "profile.warmup")
    _require(warmup >= 0, "profile.warmup must not be negative")
    top = _integer(document.get("top", DEFAULT_TOP), "profile.top")
    _require(top >= 1, "profile.top must be at least 1")
    threshold = _number(document.get("threshold", DEFAULT_THRESHOLD_PCT), "profile.threshold")
    _require(0 < threshold <= 100, "profile.threshold must be in (0, 100]")

    control = _mapping(document.get("control"), "profile.control")
    _unknown(control, _CONTROL_KEYS, "profile.control")
    unprofiled = _runs(control.get("unprofiled"), "profile.control.unprofiled", steps)
    profiled = _runs(control.get("profiled"), "profile.control.profiled", steps)
    overhead_pct = (profiled["median_ms"] / unprofiled["median_ms"] - 1.0) * 100.0
    _require(
        math.isfinite(overhead_pct),
        "profile.control overhead is not finite; the control runs are unusable",
    )

    raw_operators = document.get("operators")
    _require(
        isinstance(raw_operators, list) and bool(raw_operators),
        "profile.operators must be a non-empty list from the profiler",
    )
    operators: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, raw in enumerate(raw_operators):
        row = _mapping(raw, f"profile.operators[{index}]")
        _unknown(row, _OPERATOR_KEYS, f"profile.operators[{index}]")
        name = _nonempty(row.get("name"), f"profile.operators[{index}].name")
        _require(name not in seen, f"profile.operators has a duplicate operator {name!r}")
        seen.add(name)
        calls = _integer(row.get("calls"), f"profile.operators[{index}].calls")
        _require(calls >= 1, f"profile.operators[{index}].calls must be at least 1")
        device_ms = _number(row.get("device_ms"), f"profile.operators[{index}].device_ms")
        _require(device_ms >= 0, f"profile.operators[{index}].device_ms must not be negative")
        operators.append({"name": name, "calls": calls, "device_ms": device_ms})
    total = sum(row["device_ms"] for row in operators)
    _require(total > 0, "profile.operators sum to zero device time; the profiler saw no work")
    operators.sort(key=lambda row: (-row["device_ms"], row["name"]))
    for row in operators:
        row["percent"] = round(row["device_ms"] / total * 100.0, 6)
    hotspots = derive_hotspots(operators, top=top, threshold=threshold)
    summary = _summarize(operators, hotspots, total)

    canonical: dict[str, Any] = {
        "schema": PROFILE_SCHEMA,
        "created_at": created_at,
        "artifact": {"path": artifact_path, "sha256": digest},
        "device": canonical_device,
        "command": command,
        "job": canonical_job,
        "steps": steps,
        "warmup": warmup,
        "top": top,
        "threshold": threshold,
        "control": {
            "unprofiled": unprofiled,
            "profiled": profiled,
            "overhead_pct": overhead_pct,
        },
        "operators": operators,
        "total_device_ms": total,
        "hotspots": hotspots,
        "summary": summary,
    }
    if inputs is not None:
        canonical["inputs"] = inputs
    if "environment" in document:
        canonical["environment"] = dict(_mapping(document["environment"], "profile.environment"))
    if document.get("trace") is not None:
        canonical["trace"] = _nonempty(document.get("trace"), "profile.trace")
    if document.get("ttgir") is not None:
        ttgir = document["ttgir"]
        if not isinstance(ttgir, dict):
            raise StateError("profile.ttgir must be an object")
        canonical["ttgir"] = ttgir
    if document.get("graph") is not None:
        canonical["graph"] = _graph_pin(document["graph"])
    return canonical


def _graph_pin(value: Any) -> dict[str, Any]:
    """The pinned device timeline a capture records beside the profile.

    The section is a pin, not the trace: the launches live in the hashed file,
    so the profile stays small and the evidence cannot be edited in place.
    """

    document = _mapping(value, "profile.graph")
    _unknown(document, _GRAPH_KEYS, "profile.graph")
    path = _nonempty(document.get("path"), "profile.graph.path")
    _require(Path(path).is_absolute(), "profile.graph.path must be an absolute path")
    digest = _nonempty(document.get("sha256"), "profile.graph.sha256")
    _require(bool(_SHA256.match(digest)), "profile.graph.sha256 must be a sha256 hex digest")
    step = _integer(document.get("step"), "profile.graph.step")
    steps = _integer(document.get("steps"), "profile.graph.steps")
    _require(1 <= step <= steps, "profile.graph.step must be within 1..steps")
    launches = _integer(document.get("launches"), "profile.graph.launches")
    _require(launches >= 1, "profile.graph.launches must be at least 1; a trace needs program work")
    window = document.get("window_ns")
    _require(
        isinstance(window, list) and len(window) == 2
        and all(type(item) is int for item in window) and 0 <= window[0] < window[1],
        "profile.graph.window_ns must be two increasing integer timestamps",
    )
    clock = _mapping(document.get("clock"), "profile.graph.clock")
    _unknown(clock, _GRAPH_CLOCK_KEYS, "profile.graph.clock")
    source = _nonempty(clock.get("source"), "profile.graph.clock.source")
    resolution = _integer(clock.get("resolution_ns"), "profile.graph.clock.resolution_ns")
    _require(resolution > 0, "profile.graph.clock.resolution_ns must be positive")
    return {
        "path": path,
        "sha256": digest,
        "step": step,
        "steps": steps,
        "launches": launches,
        "window_ns": list(window),
        "clock": {"source": source, "resolution_ns": resolution},
    }


def verify_graph_trace(
    pin: Mapping[str, Any],
    *,
    job_directory: Path,
    artifact: Mapping[str, Any],
) -> dict[str, Any]:
    """Read a pinned ``graph-trace.json`` and refuse one that is not this build's.

    The pin is recorded by ``capture`` and hashed; a file edited after capture,
    written outside the job, or recorded from another artifact cannot stand in
    for the evidence the graph plan reasons about.
    """

    from flagmega.runtime.profiling.graph_trace import normalize_trace

    path = Path(str(pin["path"]))
    _require(path.is_absolute(), "profile.graph.path must be absolute")
    _require(
        path.resolve().is_relative_to(job_directory.resolve()),
        f"{path}: the graph trace must be written inside the job directory {job_directory}",
    )
    _require(path.is_file(), f"{path}: the pinned graph trace is missing")
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    _require(
        actual == pin["sha256"],
        f"{path}: its sha256 is {actual[:12]}, not {str(pin['sha256'])[:12]}; "
        "the graph trace changed since capture",
    )
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise StateError(f"{path}: the pinned graph trace is not JSON: {error}") from error
    document = normalize_trace(document, error_cls=StateError)
    recorded = document["artifact"]
    _require(
        Path(str(recorded["path"])).resolve() == Path(str(artifact["path"])).resolve()
        and recorded["sha256"] == artifact["sha256"],
        f"{path}: the graph trace recorded a different artifact "
        f"({str(recorded['sha256'])[:12]}) than the profile ({str(artifact['sha256'])[:12]}); "
        "capture writes both from the same build",
    )
    _require(
        document["clock"]["source"] == pin["clock"]["source"]
        and document["clock"]["resolution_ns"] == pin["clock"]["resolution_ns"],
        f"{path}: its clock disagrees with the profile's recorded clock",
    )
    _require(
        document["window_ns"] == pin["window_ns"]
        and len(document["launches"]) == pin["launches"],
        f"{path}: its window or launch count disagrees with the profile",
    )
    return document


def _runs(value: Any, name: str, steps: int) -> dict[str, Any]:
    document = _mapping(value, name)
    _unknown(document, _RUNS_KEYS, name)
    runs = document.get("runs")
    if not isinstance(runs, list):
        raise StateError(f"{name}.runs must be a list of {steps} sample(s)")
    _require(
        len(runs) == steps,
        f"{name} records {len(runs)} run(s); profile.steps is {steps}",
    )
    samples = []
    for index, raw in enumerate(runs):
        sample = _number(raw, f"{name}.runs[{index}]")
        _require(sample > 0, f"{name}.runs[{index}] must be positive")
        samples.append(sample)
    if "steps" in document:
        recorded = _integer(document.get("steps"), f"{name}.steps")
        _require(recorded == steps, f"{name}.steps is {recorded}; profile.steps is {steps}")
    return {"runs": samples, "steps": steps, "median_ms": median(samples)}


# ---------------------------------------------------------------------------
# capture


def _step_with_compiled_kernels(runner: Any) -> dict[str, Any]:
    """Observe prepared specializations during one untimed step."""

    from flagmega.runtime.core.prepared import PreparedKernel

    kernels: dict[str, Any] = {}
    original = PreparedKernel.launch

    def launch(kernel: Any, *arguments: Any, stream: Any = None, **options: Any) -> None:
        original(kernel, *arguments, stream=stream, **options)
        compiled = kernel.compiled_kernel
        kernels.setdefault(compiled.name, compiled)

    PreparedKernel.launch = launch
    try:
        runner.step()
    finally:
        PreparedKernel.launch = original
    return kernels


def _cached_ttgir(compiled: Any, cache_dir: str | None) -> bytes | None:
    ttgir = getattr(compiled, "asm", {}).get("ttgir")
    if isinstance(ttgir, str) and ttgir:
        return ttgir.encode("utf-8")
    key = getattr(compiled, "hash", "")
    if not cache_dir or not isinstance(key, str) or not _SHA256.fullmatch(key):
        return None
    # Triton's file cache encodes the full specialization hash in base32.
    # A symbol alone can also name a stale or differently tuned kernel.
    directory = base64.b32encode(bytes.fromhex(key)).decode("ascii").rstrip("=")
    path = Path(cache_dir) / directory / f"{compiled.name[:150]}.ttgir"
    try:
        return path.read_bytes()
    except OSError:
        return None


def _reuse_ttgir(manifest: Path, dump_dir: Path, kernels: Mapping[str, Any]) -> set[str]:
    """Fill gaps left by cache hits and return the symbols still missing."""

    from flagmega.analyze.ttgir import _TARGET_RE, _program_symbols, triton_target

    document = json.loads(manifest.read_bytes())
    dumped = {path.stem for path in dump_dir.rglob("*.ttgir")}
    missing = set(_program_symbols(document)) - dumped
    target = triton_target(str(document.get("target", "")))
    cache_dir = os.environ.get("TRITON_CACHE_DIR")
    recovered = set()
    for symbol in sorted(missing.intersection(kernels)):
        data = _cached_ttgir(kernels[symbol], cache_dir)
        if data is None:
            continue
        try:
            match = _TARGET_RE.search(data.decode("utf-8"))
        except UnicodeDecodeError:
            continue
        if match is None or (target is not None and match.group(1) != target):
            continue
        path = dump_dir / "prepared" / f"{symbol}.ttgir"
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(data)
        recovered.add(symbol)
    return missing - recovered


def capture_device(device: str | None, work_dir: str | Path | None = None) -> str:
    """Resolve an omitted PyTorch device from the active optimization task."""
    if device is not None:
        return device

    from flagmega.optimize import jobs
    from flagmega.optimize.task import discover_work_dir

    root = work_dir or os.environ.get("FLAGMEGA_WORK_DIR") or discover_work_dir(Path.cwd())
    hardware = jobs.task_device(root) if root is not None else {}
    if hardware.get("vendor") == "espressif":
        raise StateError("Capture on ESP32-P4 with a dispatched board harness and record its profile or trace.")
    if hardware.get("vendor") == "spacemit":
        board = hardware.get("model") or "SpacemiT"
        raise StateError(
            f"Capture on {board} with a dispatched remote board harness and record its profile or trace."
        )
    return "npu:0" if hardware.get("vendor") == "ascend" else "cuda:0"


def capture(
    *,
    artifact: str | Path,
    inputs: Sequence[str | Path],
    output: str | Path | None = None,
    device: str | None = None,
    steps: int = DEFAULT_STEPS,
    warmup: int = DEFAULT_WARMUP,
    top: int = DEFAULT_TOP,
    threshold: float = DEFAULT_THRESHOLD_PCT,
    trace: bool = False,
    job_id: str | None = None,
    job_dir: str | Path | None = None,
    command: Sequence[str] | None = None,
    now: str | None = None,
    backend: Any = None,
    dump_ttgir: bool = False,
    graph: bool = True,
) -> dict[str, Any]:
    """Capture the default workload profile for one artifact.

    The capture runs four windows against fresh runtime state: ``warmup``
    untimed steps, ``steps`` unprofiled control steps, ``steps`` profiled
    steps, and one step inside the graph-trace recorder.  The control window is
    what makes ``CPU overhead acceptable`` a measured claim instead of an
    assumption; the trace window times every program boundary on the device
    clock, so the graph plan reasons about a timeline the tool recorded.
    """

    steps = _integer(steps, "steps")
    _require(
        steps >= MIN_STEPS,
        f"profile capture needs at least {MIN_STEPS} steps; one sample cannot separate signal from noise",
    )
    warmup = _integer(warmup, "warmup")
    _require(warmup >= 0, "warmup must not be negative")
    top = _integer(top, "top")
    _require(top >= 1, "top must be at least 1")
    threshold = _number(threshold, "threshold")
    _require(0 < threshold <= 100, "threshold must be in (0, 100]")

    job_id = (job_id or os.environ.get("FLAGMEGA_JOB_ID") or "").strip()
    job_dir_text = (
        str(job_dir) if job_dir is not None else (os.environ.get("FLAGMEGA_JOB_DIR") or "")
    ).strip()
    _require(
        bool(job_id and job_dir_text),
        "profile capture must run inside a dispatched job (`flagmega opt dispatch --gpu auto -- ...`) "
        "so the profile cites the job that produced it",
    )
    job_directory = Path(job_dir_text).resolve()
    output_directory = Path(output).resolve() if output is not None else job_directory / "profile"
    _require(
        output_directory.is_relative_to(job_directory),
        f"profile capture must write inside the job directory {job_directory}, "
        f"not {output_directory}; the recorder proves the job wrote the file",
    )

    artifact_directory = Path(artifact).resolve()
    manifest = artifact_directory / "artifact.json"
    _require(
        manifest.is_file(),
        f"{manifest}: profile capture needs an executable artifact directory "
        "(`flagmega compile ... --emit-executable --output <dir>`)",
    )
    manifest_bytes = manifest.read_bytes()
    digest = hashlib.sha256(manifest_bytes).hexdigest()
    if dump_ttgir:
        from flagmega.analyze.ttgir import supports_ttgir

        dump_ttgir = supports_ttgir(str(json.loads(manifest_bytes).get("target", "")))

    input_paths = [Path(path) for path in inputs]
    _require(bool(input_paths), "profile capture needs at least one --input tensor")

    device = capture_device(device)
    backend = backend or _TorchBackend(device)
    with ExitStack() as cleanup_stack:
        dump_directory: Path | None = None
        previous_env: dict[str, str | None] = {}
        if dump_ttgir:
            dump_directory = Path(cleanup_stack.enter_context(TemporaryDirectory(prefix="flagmega-ttgir-raw-")))
            for key, value in {
                "TRITON_KERNEL_DUMP": "1",
                "TRITON_DUMP_DIR": str(dump_directory),
            }.items():
                previous_env[key] = os.environ.get(key)
                os.environ[key] = value
        return _capture_with_dump_dir(
            artifact_directory=artifact_directory,
            manifest=manifest,
            digest=digest,
            input_paths=input_paths,
            output_directory=output_directory,
            job_directory=job_directory,
            job_id=job_id,
            device=device,
            steps=steps,
            warmup=warmup,
            top=top,
            threshold=threshold,
            trace=trace,
            dump_ttgir=dump_ttgir,
            graph=graph,
            command=command,
            backend=backend,
            now=now,
            dump_directory=dump_directory,
            previous_env=previous_env,
        )


def _capture_with_dump_dir(
    *,
    artifact_directory: Path,
    manifest: Path,
    digest: str,
    input_paths: list[Path],
    output_directory: Path,
    job_directory: Path,
    job_id: str,
    device: str,
    steps: int,
    warmup: int,
    top: int,
    threshold: float,
    trace: bool,
    dump_ttgir: bool,
    graph: bool,
    command: Sequence[str] | None,
    backend: Any,
    now: str | None,
    dump_directory: Path | None,
    previous_env: dict[str, str | None],
) -> dict[str, Any]:
    runner_args = (artifact_directory, tuple(str(path) for path in input_paths), device)
    runner: Any = None
    compiled_kernels: dict[str, Any] = {}
    recorder: Any = None
    graph_trace: Any = None
    rows: list[Any] = []
    try:
        runner = backend.runner(*runner_args)
        runner.reset()
        for index in range(warmup):
            if index == 0 and dump_directory is not None:
                compiled_kernels = _step_with_compiled_kernels(runner)
                continue
            runner.step()
        backend.synchronize()

        profiler = backend.profiler()
        control_runs, profiled_runs, profiler = _profile_windows(
            backend, runner, profiler, steps, eager=isinstance(profiler, _EventProfiler),
        )

        output_directory.mkdir(parents=True, exist_ok=True)
        rows = _profiler_rows(profiler)
        rows, control_runs, profiled_runs, profiler = _recover_operator_profile_rows(
            rows, steps, backend, runner, control_runs, profiled_runs, profiler,
        )
        if trace:
            backend.export_trace(profiler, output_directory / TRACE_FILENAME)
        if graph:
            # One untimed step on a fresh state: the same work the measured
            # windows run, timed at every program boundary instead of summed.
            from flagmega.runtime.profiling import graph_trace as graph_trace_mod

            graph_trace = graph_trace_mod
            recorder = graph_trace_mod.GraphTrace(backend.graph_clock())
            with recorder:
                runner.reset()
                recorder.begin_step()
                runner.step()
                recorder.end_step()
        if dump_directory is not None:
            if warmup == 0:
                runner.reset()
                compiled_kernels = _step_with_compiled_kernels(runner)
                backend.synchronize()
            missing = _reuse_ttgir(manifest, dump_directory, compiled_kernels)
            compiled_kernels.clear()
            if missing:
                # A fresh runner rebuilds the JIT functions. Resetting the
                # existing runner can still hit Triton's in-process cache.
                backend.synchronize()
                runner.close()
                runner = None
                previous_env["TRITON_ALWAYS_COMPILE"] = os.environ.get("TRITON_ALWAYS_COMPILE")
                os.environ["TRITON_ALWAYS_COMPILE"] = "1"
                runner = backend.runner(*runner_args)
                runner.reset()
                runner.step()
                backend.synchronize()
    finally:
        try:
            if runner is not None:
                runner.close()
        finally:
            for key, value in previous_env.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

    _require(
        bool(rows),
        "the profiler saw no device work; "
        "check --device, the artifact's target, and the input tensor",
    )
    device_info = backend.device_info()
    created_at = now or _now()
    graph_document = _capture_graph_document(recorder, artifact_directory, digest, device_info, created_at, graph_trace)
    payload: dict[str, Any] = {
        "schema": PROFILE_SCHEMA,
        "created_at": created_at,
        "artifact": {"path": str(artifact_directory), "sha256": digest},
        "device": device_info,
        "command": list(command) if command is not None else list(sys.argv),
        "job": {"id": job_id, "dir": str(job_directory)},
        "inputs": [str(path) for path in input_paths],
        "steps": steps,
        "warmup": warmup,
        "top": top,
        "threshold": threshold,
        "control": {
            "unprofiled": {"runs": control_runs, "steps": steps},
            "profiled": {"runs": profiled_runs, "steps": steps},
        },
        "operators": rows,
    }
    if dump_ttgir:
        from flagmega.analyze.ttgir import collect_ttgir_evidence, write_ttgir_evidence

        assert dump_directory is not None
        evidence = collect_ttgir_evidence(artifact_directory, dump_directory)
        payload["ttgir"] = write_ttgir_evidence(
            evidence, output_directory / "ttgir", dump_dir=dump_directory)
    if trace:
        payload["trace"] = TRACE_FILENAME
    if graph_document is not None:
        assert graph_trace is not None
        data = (json.dumps(graph_document, indent=2, sort_keys=True) + "\n").encode("utf-8")
        trace_path = output_directory / graph_trace.GRAPH_TRACE_FILENAME
        trace_path.write_bytes(data)
        payload["graph"] = {
            "path": str(trace_path),
            "sha256": hashlib.sha256(data).hexdigest(),
            "step": graph_document["step"],
            "steps": graph_document["steps"],
            "launches": len(graph_document["launches"]),
            "window_ns": list(graph_document["window_ns"]),
            "clock": dict(graph_document["clock"]),
        }
    document = normalize_profile(payload)
    atomic_write_text(
        output_directory / PROFILE_FILENAME,
        json.dumps(document, indent=2, sort_keys=True) + "\n",
    )
    return document


def _recover_operator_profile_rows(rows, steps, backend, runner, control_runs, profiled_runs, profiler):
    if _rows_underattributed(rows, profiled_runs, steps):
        # Native profilers may miss kernels inside device graph replays.
        if not isinstance(profiler, _EventProfiler):
            control_runs, profiled_runs, profiler = _profile_windows(
                backend, runner, backend.profiler(), steps, eager=True,
            )
            rows = _profiler_rows(profiler)
        event_profiler = getattr(backend, "event_profiler", None)
        if event_profiler is not None and _rows_underattributed(rows, profiled_runs, steps):
            control_runs, profiled_runs, profiler = _profile_windows(
                backend, runner, event_profiler(), steps, eager=True,
            )
            rows = _profiler_rows(profiler)
    return rows, control_runs, profiled_runs, profiler


def _capture_graph_document(recorder, artifact_directory, digest, device_info, created_at, graph_trace):
    if recorder is not None:
        try:
            return recorder.document(
                artifact={"path": str(artifact_directory), "sha256": digest},
                device=device_info,
                created_at=created_at,
            )
        except graph_trace.GraphTraceError as error:
            raise StateError(f"graph trace: {error}") from error
    return None


@contextmanager
def _disable_graph_replay() -> Iterator[None]:
    key = "FLAGMEGA_DISABLE_DEVICE_GRAPH"
    previous = os.environ.get(key)
    os.environ[key] = "1"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous


def _profile_windows(
    backend: Any, runner: Any, profiler: Any, steps: int, *, eager: bool,
) -> tuple[list[float], list[float], Any]:
    # Use the same execution mode for the control and profiled windows.
    with _disable_graph_replay() if eager else nullcontext():
        runner.reset()
        control_runs = [_timed_step(backend, runner) for _ in range(steps)]
        runner.reset()
        with profiler as active:
            profiled_runs = [_timed_step(backend, runner) for _ in range(steps)]
        backend.synchronize()
    return control_runs, profiled_runs, active


def _timed_step(backend: Any, runner: Any) -> float:
    backend.synchronize()
    started = backend.clock()
    runner.step()
    backend.synchronize()
    return (backend.clock() - started) * 1000.0


def _rows_underattributed(
    rows: Sequence[Mapping[str, Any]], profiled_runs: Sequence[float], steps: int,
) -> bool:
    if not rows:
        return True
    if not profiled_runs or not all(math.isfinite(run) and run > 0 for run in profiled_runs):
        return False
    attributed_ms = sum(float(row.get("device_ms", 0.0)) for row in rows)
    return attributed_ms < 0.05 * (median(profiled_runs) * max(steps, 1))


def _profiler_rows(profiler: Any) -> list[dict[str, Any]]:
    """Merge profiler rows into the device-time table the schema records."""

    merged: dict[str, dict[str, Any]] = {}
    for row in profiler.key_averages():
        name = str(getattr(row, "key", "") or "").strip()
        if not name:
            continue
        microseconds = getattr(row, "self_device_time_total", None)
        if microseconds is None:
            microseconds = getattr(row, "self_npu_time_total", None)
        if microseconds is None:
            microseconds = getattr(row, "self_cuda_time_total", 0.0)
        try:
            microseconds = float(microseconds)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(microseconds) or microseconds <= 0:
            continue
        calls = getattr(row, "count", 1)
        try:
            calls = max(int(calls), 1)
        except (TypeError, ValueError):
            calls = 1
        entry = merged.setdefault(name, {"name": name, "calls": 0, "device_ms": 0.0})
        entry["calls"] += calls
        entry["device_ms"] += microseconds / 1000.0
    return list(merged.values())


# ---------------------------------------------------------------------------
# torch backend


class _TorchBackend:
    def __init__(self, device: str) -> None:
        try:
            import torch
        except ImportError as error:  # pragma: no cover - torch ships with FlagTree
            raise StateError("profile capture requires PyTorch") from error
        self.torch = torch
        try:
            self.namespace = device_namespace(torch, device)
        except ImportError as error:
            kind = str(device).partition(":")[0]
            extension = {"npu": "torch_npu", "gcu": "torch_gcu"}.get(kind, "the accelerator extension")
            raise StateError(f"profile capture requires {extension}") from error
        self.device = torch.device(device)
        if self.namespace is None:
            raise StateError(f"profile capture needs a CUDA, NPU, or GCU device, got {device!r}")
        if not self.namespace.is_available():
            raise StateError(
                f"profile capture needs a visible {self.device.type.upper()} device; "
                "dispatch the capture with --gpu"
            )

    def runner(self, artifact: Path, inputs: tuple[str, ...], device: str) -> _ArtifactRunner:
        return _ArtifactRunner(self.torch, artifact, inputs, device)

    def profiler(self) -> Any:
        if self.device.type == "npu":
            try:
                from torch_npu import profiler
            except ImportError:
                return self.event_profiler()
            with redirect_stdout(sys.stderr):
                native = profiler.profile(
                    activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
                    record_shapes=False,
                )
            return _NpuProfiler(native)


        from torch.profiler import ProfilerActivity, profile

        return profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            record_shapes=False,
        )

    def synchronize(self) -> None:
        self.namespace.synchronize(self.device)

    def clock(self) -> float:
        return time.perf_counter()

    def device_info(self) -> dict[str, str]:
        torch = self.torch
        properties = self.namespace.get_device_properties(self.device)
        info = {"model": properties.name, "torch": str(torch.__version__)}
        if self.device.type == "npu":
            npu = importlib.import_module("torch_npu")
            info["npu"] = str(npu.__version__)
            cube = getattr(properties, "cube_core_num", None)
            vector = getattr(properties, "vector_core_num", None)
            if cube is not None and vector is not None:
                info["capability"] = f"c220-{cube}aic-{vector}aiv"
            try:
                from triton.backends.ascend.utils import get_cann_version
            except ImportError:
                pass
            else:
                cann = get_cann_version()
                if cann:
                    info["cann"] = ".".join(map(str, cann))
        else:
            major, minor = getattr(properties, "major", None), getattr(properties, "minor", None)
            if major is not None and minor is not None:
                info["capability"] = f"{major}.{minor}"
            if torch.version.cuda:
                info["cuda"] = str(torch.version.cuda)
        identifier = getattr(properties, "uuid", None)
        if identifier:
            info["uuid"] = str(identifier)
        try:
            import triton
        except ImportError:  # pragma: no cover - FlagTree provides triton
            pass
        else:
            info["triton"] = str(getattr(triton, "__version__", ""))
        return {key: value for key, value in info.items() if value}

    def export_trace(self, profiler: Any, path: Path) -> None:
        export = getattr(profiler, "export", None)
        if export is not None:
            export(path)
        else:
            profiler.export_chrome_trace(str(path))

    def event_profiler(self) -> _EventProfiler:
        return _EventProfiler(self.torch, self.device)

    def graph_clock(self) -> Any:
        from flagmega.runtime.profiling import graph_trace

        return graph_trace.TorchEventClock(self.torch, self.device)


def _npu_kernel_event(event: Mapping[str, Any]) -> bool:
    # CANN 9.0 exports hardware tasks without a category. Host API events
    # lack a kernel task type even when the API name mentions a launch.
    task_type = event.get("args", {}).get("Task Type", "")
    return (
        event.get("ph") == "X" and bool(event.get("name")) and "dur" in event
        and (event.get("cat") == "kernel" or str(task_type).startswith("KERNEL_"))
    )


class _NpuProfiler:
    """Read kernel durations from torch_npu's exported device timeline."""

    def __init__(self, profiler: Any) -> None:
        self.profiler = profiler
        self._trace = b"{}"
        self._directory: TemporaryDirectory | None = None

    def __enter__(self) -> _NpuProfiler:
        self._directory = TemporaryDirectory()
        key = "ASCEND_WORK_PATH"
        previous = os.environ.get(key)
        os.environ[key] = self._directory.name
        try:
            with redirect_stdout(sys.stderr):
                self.profiler.__enter__()
        except BaseException:
            self._directory.cleanup()
            raise
        finally:
            if previous is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = previous
        return self

    def __exit__(self, *exc: Any) -> bool:
        assert self._directory is not None
        directory, self._directory = self._directory, None
        with directory as scratch, redirect_stdout(sys.stderr):
            self.profiler.__exit__(*exc)
            if exc[0] is None:
                path = Path(scratch) / TRACE_FILENAME
                self.profiler.export_chrome_trace(str(path))
                if path.is_file():
                    self._trace = path.read_bytes()
        return False

    def key_averages(self) -> list[Any]:
        document = json.loads(self._trace)
        events = document if isinstance(document, list) else document.get("traceEvents", [])
        return [
            SimpleNamespace(key=event["name"], count=1, self_device_time_total=event["dur"])
            for event in events
            if _npu_kernel_event(event)
        ]

    def export(self, path: Path) -> None:
        path.write_bytes(self._trace)


class _EventProfiler:
    """Per-launch device-event profile for hosts without profiler attribution.

    Some driver/wheel combinations reject CUPTI with
    ``CUPTI_ERROR_INVALID_DEVICE`` even though the kernels run.  Device events
    need no profiler privilege, so this records one start/end pair around each
    prepared kernel launch and merges the elapsed times by kernel name.  The
    document is the same operator table the profiler path derives.
    """

    def __init__(self, torch: Any, device: Any = None) -> None:
        self.device = device
        self.namespace = device_namespace(torch, device)
        self.records: list[tuple[str, Any, Any, float]] = []
        self._original: Any = None

    def __enter__(self) -> _EventProfiler:
        from flagmega.runtime.core.prepared import PreparedKernel

        self._original = PreparedKernel.launch
        profiler = self
        original = self._original

        def launch(kernel: Any, *arguments: Any, stream: Any = None, **options: Any) -> None:
            target = profiler._stream(stream)
            start = profiler.namespace.Event(enable_timing=True)
            end = profiler.namespace.Event(enable_timing=True)
            start.record(target)
            original(kernel, *arguments, stream=stream, **options)
            end.record(target)
            name = str(getattr(getattr(kernel, "compiled_kernel", None), "name", "kernel"))
            profiler.records.append((name, start, end, time.perf_counter()))

        PreparedKernel.launch = launch
        return self

    def __exit__(self, *exc: Any) -> bool:
        from flagmega.runtime.core.prepared import PreparedKernel

        if self._original is not None:
            PreparedKernel.launch = self._original
        return False

    def _stream(self, stream: Any) -> Any:
        return torch_stream(self.namespace, self.device, stream)

    def key_averages(self) -> list[Any]:
        args = () if self.device is None else (self.device,)
        self.namespace.synchronize(*args)
        merged: dict[str, list[float]] = {}
        for name, start, end, _ in self.records:
            entry = merged.setdefault(name, [0.0, 0.0])
            entry[0] += float(start.elapsed_time(end))
            entry[1] += 1
        return [
            SimpleNamespace(key=name, count=int(entry[1]), self_device_time_total=entry[0] * 1000.0)
            for name, entry in merged.items()
        ]

    def export(self, path: Path) -> None:
        args = () if self.device is None else (self.device,)
        self.namespace.synchronize(*args)
        base = self.records[0][3] if self.records else 0.0
        events = [
            {
                "name": name,
                "ph": "X",
                "ts": (stamp - base) * 1_000_000.0,
                "dur": float(start.elapsed_time(end)) * 1000.0,
                "pid": 0,
                "tid": 0,
            }
            for name, start, end, stamp in self.records
        ]
        path.write_text(json.dumps({"traceEvents": events}) + "\n", encoding="utf-8")


def _slot_key(slot: Mapping[str, object], index: int) -> str:
    """The canonical key binding a value to one ``prepare`` slot."""

    for field in ("buffer", "name"):
        text = str(slot.get(field, "") or "")
        if text:
            return text
    return str(index)


def _slot_label(slot: Mapping[str, object], index: int) -> str:
    """The human-facing name of one ``prepare`` slot."""

    for field in ("name", "buffer"):
        text = str(slot.get(field, "") or "")
        if text:
            return text
    return str(index)


_LOGITS_TOKEN_STATE_KINDS = (
    "logits_token_state",
    "composite_logits_token_state",
    "qwen4_logits_token_state",
    "host_staged_logits_token_state",
)


class _ArtifactRunner:
    """Run one artifact step at a time, mirroring ``flagmega artifact run``.

    The artifact ABI is the one the CLI already executes.  Keep the two step
    contracts in sync when a new result kind is added.
    """

    def __init__(self, torch: Any, artifact: Path, inputs: tuple[str, ...], device: str) -> None:
        from flagmega.runtime import load as load_runtime

        self.torch = torch
        self.device = device
        # Inputs are deserialized before load_runtime reaches the HAL, so the
        # accelerator extension must be initialized here first (e.g. torch_gcu
        # registers the torch.load hooks for map_location="gcu:N").
        prepare_device_io(torch, device)
        self.inputs = [torch.load(path, map_location=device, weights_only=True) for path in inputs]
        self.runtime = load_runtime(str(artifact), device=device)
        self.stateful = hasattr(self.runtime, "create_state")
        self.result_kind = getattr(self.runtime, "result_kind", None)
        self._prefill_mode = bool(
            self.stateful
            and hasattr(self.runtime, "prefill_into")
            and self.inputs
            and hasattr(self.inputs[0], "ndim")
            and self.inputs[0].ndim == 1
            and int(self.inputs[0].numel()) > 1
        )
        self._prefill_inputs = (
            [tensor.detach().cpu() for tensor in self.inputs] if self._prefill_mode else None
        )
        self.arguments: tuple[Any, ...] | None = None
        if not self.stateful:
            self.arguments = self._stateless_arguments()
            self.result_kind = "tensor"
        elif len(self.inputs) not in (1,):
            # A stateful runtime may take one reusable input or one per step;
            # the caller's step count is enforced by the cursor below.
            _require(
                len(self.inputs) >= MIN_STEPS,
                "a stateful artifact takes one reusable input tensor or one per step",
            )
            _require(
                self.result_kind in ("tensor_state", *_LOGITS_TOKEN_STATE_KINDS),
                f"stateful runtime has unsupported result contract {self.result_kind!r}",
            )
        self.state: Any = None
        self.outputs: Any = None
        self._prepared = False
        self._cursor = 0

    def reset(self) -> None:
        self._cursor = 0
        self._prepared = False
        if not self.stateful:
            return
        reset_state = getattr(self.runtime, "reset_state", None)
        if self.state is not None and reset_state is not None:
            reset_state(self.state)
        else:
            self.state = None
            self.outputs = None
            self.state = self.runtime.create_state()
        if self.result_kind in _LOGITS_TOKEN_STATE_KINDS:
            if self.outputs is None:
                self.outputs = self.runtime.create_outputs()
            if not self._prefill_mode:
                self.runtime.prepare(
                    self._input(),
                    self.state,
                    logits=self.outputs[0],
                    next_token=self.outputs[1],
                )
        elif self.result_kind == "tensor_state":
            self.outputs = self.runtime.create_outputs()
            self.runtime.prepare(self._input(), self.state, output=self.outputs)
        else:  # pragma: no cover - guarded in __init__
            raise StateError(f"stateful runtime has unsupported result contract {self.result_kind!r}")
        self._prepared = True

    def step(self) -> None:
        if not self.stateful:
            if not self._prepared:
                self.runtime.prepare(*self.arguments)
                self._prepared = True
            run = getattr(self.runtime, "run", None)
            if run is not None:
                run(*self.arguments)
            else:
                # Full-model call-graph artifacts publish ``prepare`` and
                # ``run_into`` only; the external buffers are the ABI.
                self.runtime.run_into(*self.arguments)
            return
        if self._prefill_mode:
            assert self._prefill_inputs is not None
            reset_state = getattr(self.runtime, "reset_state", None)
            if getattr(self.state, "length", 0) and reset_state is not None:
                reset_state(self.state)
            index = min(self._cursor, len(self._prefill_inputs) - 1)
            self._cursor += 1
            self.runtime.prefill_into(
                self.outputs[0], self.outputs[1], self._prefill_inputs[index], self.state
            )
            return
        if self.result_kind in _LOGITS_TOKEN_STATE_KINDS:
            self.runtime.run_into(self.outputs[0], self.outputs[1], self._input(), self.state)
        else:
            self.runtime.run_into(self.outputs, self._input(), self.state)

    def close(self) -> None:
        close = getattr(self.runtime, "close", None)
        if close is not None:
            close(synchronize=False)
        self.state = None
        self.outputs = None
        self.arguments = None
        self.runtime = None
        gc.collect()
        namespace = device_namespace(self.torch, self.device)
        if namespace is not None and hasattr(namespace, "empty_cache"):
            namespace.empty_cache()

    def _stateless_arguments(self) -> tuple[Any, ...]:
        """Bind the loaded files to the runtime's published input slots.

        A stateless runtime declares the caller-owned values its ``prepare``
        takes positionally (``prepare_arguments``): the raw call-graph ABI
        publishes every external buffer, entry outputs included, while a
        narrow adapter publishes only its entry inputs and allocates the
        output itself.  Bind by that contract, never by the wider buffer
        list.  Accepted shapes: one file per slot, one sequence bundle in
        slot order, or one mapping keyed by slot buffer id or name.
        """

        slots = self._input_slots()
        if not slots:
            _require(
                len(self.inputs) == 1,
                "a stateless artifact that publishes no input slots takes one input file",
            )
            return (self.inputs[0],)
        names = self._slot_names(slots)
        arity = len(slots)
        if len(self.inputs) > 1:
            _require(
                len(self.inputs) == arity,
                f"the artifact takes {arity} input value(s) ({names}); "
                f"got {len(self.inputs)} --input file(s)",
            )
            return tuple(self.inputs)
        item = self.inputs[0]
        if isinstance(item, Mapping):
            return self._named_arguments(item, slots)
        if isinstance(item, (tuple, list)):
            _require(
                len(item) == arity,
                f"the artifact takes {arity} input value(s) ({names}); "
                f"the bundle has {len(item)}",
            )
            return tuple(item)
        _require(
            arity == 1,
            f"the artifact takes {arity} input value(s) ({names}); "
            "pass one --input per value or a single .pt bundle",
        )
        return (item,)

    def _input_slots(self) -> tuple[Mapping[str, object], ...]:
        """The values ``prepare`` takes, falling back to the published buffers."""

        slots = getattr(self.runtime, "prepare_arguments", None)
        if slots is None:
            slots = getattr(self.runtime, "external_arguments", None)
        return tuple(slots or ())

    def _slot_names(self, slots: Sequence[Mapping[str, object]]) -> str:
        names = [_slot_label(slot, index) for index, slot in enumerate(slots)]
        if len(set(names)) < len(names):
            names = [_slot_key(slot, index) for index, slot in enumerate(slots)]
        return ", ".join(names)

    def _named_arguments(
        self, bundle: Mapping[Any, Any], slots: Sequence[Mapping[str, object]]
    ) -> tuple[Any, ...]:
        keys = [_slot_key(slot, index) for index, slot in enumerate(slots)]
        known = set(keys)
        aliases: dict[str, str] = {}
        for slot, key in zip(slots, keys, strict=True):
            name = str(slot.get("name", "") or "")
            if name and name not in known:
                aliases.setdefault(name, key)
        published = {
            str(argument.get("buffer"))
            for argument in getattr(self.runtime, "external_arguments", ()) or ()
        }
        values: dict[str, Any] = {}
        for key, value in bundle.items():
            text = str(key)
            slot = text if text in known else aliases.get(text)
            if slot is None:
                if text in published:
                    raise StateError(
                        f"external buffer {text!r} is not an input this artifact binds; "
                        f"its entry input(s): {', '.join(keys)}"
                    )
                raise StateError(
                    f"unknown external buffer {text!r}; the artifact publishes: {', '.join(keys)}"
                )
            _require(slot not in values, f"external buffer {slot!r} is bound twice")
            values[slot] = value
        missing = [key for key in keys if key not in values]
        _require(
            not missing,
            f"the input bundle is missing external buffers: {', '.join(missing)}",
        )
        return tuple(values[key] for key in keys)

    def _input(self) -> Any:
        index = min(self._cursor, len(self.inputs) - 1)
        self._cursor += 1
        return self.inputs[index]
