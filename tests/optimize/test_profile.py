# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""The tool-owned profile document: derivation, validation, and capture.

A profile decides where whole loops of work go, so the tool derives the
hotspot table itself instead of trusting an agent-authored list.  These tests
pin the schema (``flagmega.profile/v1``), the derivation, and the capture
contract without needing a GPU: the capture core accepts an injected backend.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from flagmega.optimize import profile
from flagmega.optimize.errors import StateError


def write_artifact(root: Path, payload: bytes = b"artifact.json") -> tuple[str, str]:
    root.mkdir(parents=True, exist_ok=True)
    (root / "artifact.json").write_bytes(payload)
    return str(root), hashlib.sha256(payload).hexdigest()


def raw_document(tmp_path: Path, **overrides: Any) -> dict[str, Any]:
    steps = int(overrides.pop("steps", 4))
    artifact_path, digest = write_artifact(tmp_path / "artifact")
    operators = overrides.pop(
        "operators",
        [
            {"name": "aten::mm", "calls": steps, "device_ms": 6.0},
            {"name": "aten::add", "calls": steps, "device_ms": 4.0},
        ],
    )
    document: dict[str, Any] = {
        "schema": profile.PROFILE_SCHEMA,
        "created_at": "2026-01-01T00:00:00Z",
        "artifact": {"path": artifact_path, "sha256": digest},
        "device": {"model": "NVIDIA GeForce RTX 5090", "uuid": "GPU-1"},
        "command": ["flagmega", "opt", "profile", "capture"],
        "job": {"id": "job-1", "dir": str(tmp_path / "jobs" / "job-1")},
        "steps": steps,
        "warmup": 2,
        "top": 10,
        "threshold": 90.0,
        "control": {
            "unprofiled": {"runs": [10.0] * steps},
            "profiled": {"runs": [11.0] * steps},
        },
        "operators": operators,
    }
    document.update(overrides)
    return document


# ---------------------------------------------------------------------------
# derivation


def test_hotspots_follow_device_time_until_the_threshold() -> None:
    operators = [
        {"name": "a", "calls": 1, "device_ms": 50.0},
        {"name": "b", "calls": 1, "device_ms": 30.0},
        {"name": "c", "calls": 1, "device_ms": 15.0},
        {"name": "d", "calls": 1, "device_ms": 5.0},
    ]
    assert profile.derive_hotspots(operators, top=10, threshold=90.0) == ["a", "b", "c"]
    assert profile.derive_hotspots(operators, top=2, threshold=90.0) == ["a", "b"]
    assert profile.derive_hotspots(operators, top=1, threshold=50.0) == ["a"]


def test_hotspots_break_ties_by_name_and_never_return_empty_for_work() -> None:
    operators = [
        {"name": "b", "calls": 1, "device_ms": 1.0},
        {"name": "a", "calls": 1, "device_ms": 1.0},
    ]
    assert profile.derive_hotspots(operators, top=1, threshold=99.0) == ["a"]
    assert profile.derive_hotspots(operators, top=10, threshold=99.0) == ["a", "b"]
    assert profile.derive_hotspots([], top=10, threshold=90.0) == []


# ---------------------------------------------------------------------------
# validation


def test_normalize_derives_the_table_it_records(tmp_path: Path) -> None:
    normalized = profile.normalize_profile(raw_document(tmp_path))
    assert normalized["schema"] == profile.PROFILE_SCHEMA
    assert normalized["total_device_ms"] == pytest.approx(10.0)
    assert [row["name"] for row in normalized["operators"]] == ["aten::mm", "aten::add"]
    assert [row["percent"] for row in normalized["operators"]] == pytest.approx([60.0, 40.0])
    assert normalized["hotspots"] == ["aten::mm", "aten::add"]
    assert normalized["control"]["unprofiled"]["median_ms"] == pytest.approx(10.0)
    assert normalized["control"]["profiled"]["median_ms"] == pytest.approx(11.0)
    assert normalized["control"]["overhead_pct"] == pytest.approx(10.0)
    assert "aten::mm" in normalized["summary"]
    assert "top:" in normalized["summary"]


def test_normalize_recomputes_derived_fields_instead_of_trusting_them(tmp_path: Path) -> None:
    document = raw_document(
        tmp_path,
        hotspots=["aten::add"],
        total_device_ms=1.0,
        summary="an agent wrote this",
        operators=[
            {"name": "aten::mm", "calls": 1, "device_ms": 6.0, "percent": 99.0},
            {"name": "aten::add", "calls": 1, "device_ms": 4.0, "percent": 1.0},
        ],
    )
    document["control"]["profiled"]["median_ms"] = 0.0
    document["control"]["overhead_pct"] = 999.0

    normalized = profile.normalize_profile(document)
    assert normalized["total_device_ms"] == pytest.approx(10.0)
    assert normalized["hotspots"] == ["aten::mm", "aten::add"]
    assert normalized["control"]["overhead_pct"] == pytest.approx(10.0)
    assert normalized["summary"] != "an agent wrote this"


def test_normalize_computes_overhead_from_the_sample_medians(tmp_path: Path) -> None:
    document = raw_document(
        tmp_path,
        steps=3,
        control={
            "unprofiled": {"runs": [10.0, 10.0, 10.0]},
            "profiled": {"runs": [12.0, 13.0, 11.0]},
        },
        operators=[{"name": "aten::mm", "calls": 3, "device_ms": 10.0}],
        top=10,
        threshold=90.0,
    )
    normalized = profile.normalize_profile(document)
    assert normalized["control"]["profiled"]["median_ms"] == pytest.approx(12.0)
    assert normalized["control"]["overhead_pct"] == pytest.approx(20.0)


def test_normalize_rejects_a_foreign_schema(tmp_path: Path) -> None:
    with pytest.raises(StateError, match="schema"):
        profile.normalize_profile(raw_document(tmp_path, schema="flagmega.profile/v0"))


def test_normalize_requires_an_absolute_artifact_path(tmp_path: Path) -> None:
    document = raw_document(tmp_path)
    document["artifact"]["path"] = "artifact"
    with pytest.raises(StateError, match="absolute"):
        profile.normalize_profile(document)


def test_normalize_requires_a_sha256_digest(tmp_path: Path) -> None:
    document = raw_document(tmp_path)
    document["artifact"]["sha256"] = "not-a-digest"
    with pytest.raises(StateError, match="sha256"):
        profile.normalize_profile(document)


def test_normalize_requires_at_least_two_steps(tmp_path: Path) -> None:
    with pytest.raises(StateError, match="steps"):
        profile.normalize_profile(raw_document(tmp_path, steps=1))


def test_normalize_requires_control_samples_for_every_step(tmp_path: Path) -> None:
    document = raw_document(tmp_path, steps=4)
    document["control"]["unprofiled"]["runs"] = [10.0, 10.0]
    with pytest.raises(StateError, match="4"):
        profile.normalize_profile(document)


def test_normalize_rejects_a_non_positive_control_run(tmp_path: Path) -> None:
    document = raw_document(tmp_path)
    document["control"]["profiled"]["runs"][1] = 0.0
    with pytest.raises(StateError, match="positive"):
        profile.normalize_profile(document)


def test_normalize_requires_operator_rows(tmp_path: Path) -> None:
    with pytest.raises(StateError, match="operators"):
        profile.normalize_profile(raw_document(tmp_path, operators=[]))


def test_normalize_rejects_duplicate_operator_names(tmp_path: Path) -> None:
    document = raw_document(
        tmp_path,
        operators=[
            {"name": "aten::mm", "calls": 1, "device_ms": 1.0},
            {"name": "aten::mm", "calls": 1, "device_ms": 2.0},
        ],
    )
    with pytest.raises(StateError, match="duplicate"):
        profile.normalize_profile(document)


def test_normalize_rejects_a_negative_operator_time(tmp_path: Path) -> None:
    document = raw_document(
        tmp_path,
        operators=[{"name": "aten::mm", "calls": 1, "device_ms": -1.0}],
    )
    with pytest.raises(StateError, match="device_ms"):
        profile.normalize_profile(document)


def test_normalize_rejects_unknown_fields(tmp_path: Path) -> None:
    document = raw_document(tmp_path)
    document["advice"] = "profile the attention kernel first"
    with pytest.raises(StateError, match="unknown"):
        profile.normalize_profile(document)


def test_normalize_requires_a_job_id(tmp_path: Path) -> None:
    document = raw_document(tmp_path)
    document["job"] = {"dir": "/tmp"}
    with pytest.raises(StateError, match="job"):
        profile.normalize_profile(document)


def graph_section(tmp_path: Path, **overrides: Any) -> dict[str, Any]:
    section: dict[str, Any] = {
        "path": str(tmp_path / "graph-trace.json"),
        "sha256": "a" * 64,
        "step": 1,
        "steps": 1,
        "launches": 3,
        "window_ns": [0, 1000],
        "clock": {"source": "CUDA events", "resolution_ns": 500},
    }
    section.update(overrides)
    return section


def test_normalize_canonicalizes_the_graph_pin(tmp_path: Path) -> None:
    document = raw_document(tmp_path, graph=graph_section(tmp_path))

    normalized = profile.normalize_profile(document)
    assert normalized["graph"] == graph_section(tmp_path)


def test_normalize_requires_an_absolute_graph_path(tmp_path: Path) -> None:
    document = raw_document(tmp_path, graph=graph_section(tmp_path, path="graph-trace.json"))
    with pytest.raises(StateError, match="absolute"):
        profile.normalize_profile(document)


def test_normalize_requires_a_positive_graph_window(tmp_path: Path) -> None:
    document = raw_document(tmp_path, graph=graph_section(tmp_path, window_ns=[5, 5]))
    with pytest.raises(StateError, match="window_ns"):
        profile.normalize_profile(document)


def test_normalize_rejects_a_graph_pin_without_program_work(tmp_path: Path) -> None:
    document = raw_document(tmp_path, graph=graph_section(tmp_path, launches=0))
    with pytest.raises(StateError, match="launches"):
        profile.normalize_profile(document)


# ---------------------------------------------------------------------------
# capture


class FakeGraphClock:
    """A monotonic device clock: one tick per event, read in milliseconds."""

    source = "test clock"
    resolution_ns = 1

    def __init__(self) -> None:
        self.ticks = 0

    def record(self, stream: Any = None) -> float:
        self.ticks += 1
        return float(self.ticks)

    def elapsed_ns(self, anchor: float, event: float) -> int:
        return int(round((event - anchor) * 1e6))

    def synchronize(self) -> None:
        return None


@pytest.fixture(autouse=True)
def _no_real_launch(monkeypatch: pytest.MonkeyPatch) -> None:
    """The fake runner launches programs; the boundary underneath must not run one."""

    from flagmega.runtime.core.prepared import PreparedKernel

    monkeypatch.setattr(PreparedKernel, "launch", lambda self, *arguments, stream=None: None)


class FakeBackend:
    """The capture core without torch, CUDA, or a real artifact runtime."""

    def __init__(self, rows: list[Any], durations: list[float]) -> None:
        self.rows = rows
        self._clock = iter(durations)
        self.info: dict[str, Any] = {
            "model": "NVIDIA GeForce RTX 5090",
            "uuid": "GPU-abc",
            "torch": "2.9.0",
            "cuda": "12.8",
            "triton": "3.4.0",
            "capability": "10.0",
        }
        self.kernels = ["aten::mm", "aten::add"]
        self.resets = 0
        self.steps = 0
        self.profiled = 0
        self.closed = False
        self.trace_paths: list[Path] = []

    def runner(self, artifact: Path, inputs: tuple[str, ...], device: str) -> Any:
        backend = self

        class Runner:
            def reset(self) -> None:
                backend.resets += 1

            def step(self) -> None:
                from flagmega.runtime.core.prepared import PreparedKernel

                backend.steps += 1
                for name in backend.kernels:
                    PreparedKernel.launch(SimpleNamespace(compiled_kernel=SimpleNamespace(name=name)))

            def close(self) -> None:
                backend.closed = True

        return Runner()

    def profiler(self) -> Any:
        backend = self

        class Profiler:
            def __enter__(self) -> "Profiler":
                backend.profiled += 1
                return self

            def __exit__(self, *exc: Any) -> bool:
                return False

            def key_averages(self) -> list[Any]:
                return backend.rows

        return Profiler()

    def synchronize(self) -> None:
        return None

    def clock(self) -> float:
        return next(self._clock)

    def device_info(self) -> dict[str, Any]:
        return dict(self.info)

    def export_trace(self, profiler: Any, path: Path) -> None:
        self.trace_paths.append(path)
        path.write_text("{}", encoding="utf-8")

    def graph_clock(self) -> FakeGraphClock:
        return FakeGraphClock()


def durations(steps: int, control_ms: float = 10.0, profiled_ms: float = 12.0) -> list[float]:
    values: list[float] = []
    for milliseconds in [control_ms] * steps + [profiled_ms] * steps:
        values += [0.0, milliseconds / 1000.0]
    return values


def capture(tmp_path: Path, backend: FakeBackend, **overrides: Any) -> dict[str, Any]:
    job_dir = tmp_path / "jobs" / "job-1"
    job_dir.mkdir(parents=True, exist_ok=True)
    artifact_path, _ = write_artifact(tmp_path / "artifact")
    arguments: dict[str, Any] = {
        "artifact": Path(artifact_path),
        "inputs": ("input.pt",),
        "output": job_dir / "profile",
        "device": "cuda:0",
        "steps": 4,
        "warmup": 2,
        "top": 10,
        "threshold": 90.0,
        "job_id": "job-1",
        "job_dir": str(job_dir),
        "now": "2026-01-01T00:00:00Z",
        "command": ["flagmega", "opt", "profile", "capture"],
        "backend": backend,
    }
    arguments.update(overrides)
    return profile.capture(**arguments)


def fake_backend(steps: int = 4) -> FakeBackend:
    rows = [
        SimpleNamespace(key="aten::mm", count=steps, self_device_time_total=80_000.0),
        SimpleNamespace(key="aten::add", count=steps, self_device_time_total=20_000.0),
        SimpleNamespace(key="cpu_only", count=steps, self_device_time_total=0.0),
    ]
    return FakeBackend(rows, durations(steps))


def test_capture_profiles_warmup_control_and_the_profiled_window(tmp_path: Path) -> None:
    backend = fake_backend()
    document = capture(tmp_path, backend)

    assert backend.resets == 4  # warmup, control, profiled, graph trace
    assert backend.steps == 2 + 2 * 4 + 1
    assert backend.profiled == 1
    assert document["steps"] == 4
    assert document["warmup"] == 2
    assert document["control"]["unprofiled"]["median_ms"] == pytest.approx(10.0)
    assert document["control"]["profiled"]["median_ms"] == pytest.approx(12.0)
    assert document["control"]["overhead_pct"] == pytest.approx(20.0)
    assert document["total_device_ms"] == pytest.approx(100.0)
    assert document["hotspots"] == ["aten::mm", "aten::add"]
    assert [row["name"] for row in document["operators"]] == ["aten::mm", "aten::add"]
    assert document["device"]["model"] == "NVIDIA GeForce RTX 5090"
    assert document["job"]["id"] == "job-1"
    assert document["created_at"] == "2026-01-01T00:00:00Z"
    assert document["command"] == ["flagmega", "opt", "profile", "capture"]
    assert "trace" not in document
    assert "graph" in document

    path = tmp_path / "jobs" / "job-1" / "profile" / "profile.json"
    assert json.loads(path.read_text(encoding="utf-8")) == document
    assert profile.normalize_profile(document)["hotspots"] == document["hotspots"]


def test_capture_pins_a_device_timeline_of_one_step(tmp_path: Path) -> None:
    from flagmega.runtime.profiling.graph_trace import GRAPH_TRACE_SCHEMA

    backend = fake_backend()
    document = capture(tmp_path, backend)

    graph = document["graph"]
    trace_path = Path(graph["path"])
    assert trace_path == tmp_path / "jobs" / "job-1" / "profile" / "graph-trace.json"
    trace = json.loads(trace_path.read_text(encoding="utf-8"))
    assert trace["schema"] == GRAPH_TRACE_SCHEMA
    assert trace["artifact"] == document["artifact"]
    assert trace["device"] == document["device"]
    assert trace["steps"] == 1
    assert [item["name"] for item in trace["launches"]] == ["aten::mm", "aten::add"]
    assert graph["launches"] == 2
    assert graph["window_ns"] == trace["window_ns"]
    assert graph["sha256"] == hashlib.sha256(trace_path.read_bytes()).hexdigest()
    assert profile.normalize_profile(document)["graph"] == graph


def test_capture_skips_the_graph_trace_when_disabled(tmp_path: Path) -> None:
    backend = fake_backend()
    document = capture(tmp_path, backend, graph=False)

    assert "graph" not in document
    assert backend.resets == 3
    assert not (tmp_path / "jobs" / "job-1" / "profile" / "graph-trace.json").exists()


def test_capture_refuses_a_trace_window_without_program_work(tmp_path: Path) -> None:
    backend = fake_backend()
    backend.kernels = []

    with pytest.raises(StateError, match="launched no program"):
        capture(tmp_path, backend)


def test_capture_exports_a_trace_only_when_asked(tmp_path: Path) -> None:
    backend = fake_backend()
    document = capture(tmp_path, backend, trace=True)
    assert backend.trace_paths == [tmp_path / "jobs" / "job-1" / "profile" / "trace.json"]
    assert document["trace"] == "trace.json"
    assert backend.trace_paths[0].is_file()


def test_capture_refuses_an_output_outside_the_job_directory(tmp_path: Path) -> None:
    backend = fake_backend()
    with pytest.raises(StateError, match="job directory"):
        capture(tmp_path, backend, output=tmp_path / "elsewhere")


def test_capture_refuses_fewer_than_two_steps(tmp_path: Path) -> None:
    backend = fake_backend(steps=1)
    with pytest.raises(StateError, match="steps"):
        capture(tmp_path, backend, steps=1)


def test_capture_refuses_an_artifact_without_a_manifest(tmp_path: Path) -> None:
    backend = fake_backend()
    with pytest.raises(StateError, match="artifact.json"):
        capture(tmp_path, backend, artifact=tmp_path / "missing")


def test_capture_refuses_to_guess_a_job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FLAGMEGA_JOB_ID", raising=False)
    monkeypatch.delenv("FLAGMEGA_JOB_DIR", raising=False)
    backend = fake_backend()
    with pytest.raises(StateError, match="dispatch"):
        capture(tmp_path, backend, job_id=None, job_dir=None)


def test_capture_reads_the_job_and_output_from_the_worker_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job_dir = tmp_path / "jobs" / "job-7"
    job_dir.mkdir(parents=True)
    artifact_path, _ = write_artifact(tmp_path / "artifact")
    monkeypatch.setenv("FLAGMEGA_JOB_ID", "job-7")
    monkeypatch.setenv("FLAGMEGA_JOB_DIR", str(job_dir))

    document = profile.capture(
        artifact=Path(artifact_path),
        inputs=("input.pt",),
        device="cuda:0",
        steps=4,
        warmup=1,
        top=10,
        threshold=90.0,
        now="2026-01-01T00:00:00Z",
        command=["flagmega", "opt", "profile", "capture"],
        backend=fake_backend(),
    )
    assert document["job"]["id"] == "job-7"
    assert (job_dir / "profile" / "profile.json").is_file()


# ---------------------------------------------------------------------------
# artifact runner input contract

_ARGUMENTS = [
    {"buffer": "input_ids", "name": "input_ids", "role": "parameter", "value": "input_ids"},
    {"buffer": "gdn_state.convolution", "name": "gdn_state_0", "role": "parameter", "value": "gdn_state"},
    {"buffer": "logits.reshard929", "name": "logits_reshard929", "role": "result", "value": "logits.reshard929"},
]


class FakeTorch:
    def __init__(self, documents: dict[str, Any]) -> None:
        self.documents = documents
        self.loaded: list[str] = []

    def load(self, path: str, **_: Any) -> Any:
        self.loaded.append(str(path))
        return self.documents[str(path)]


class RecordingRuntime:
    """A stateless runtime that publishes its input slots and external buffers."""

    def __init__(self, arguments: list[dict[str, str]]) -> None:
        self.prepare_arguments = tuple(arguments)
        self.external_arguments = tuple(arguments)
        self.prepared: list[tuple[Any, ...]] = []
        self.closed = False

    def prepare(self, *values: Any) -> None:
        self.prepared.append(values)

    def close(self, *, synchronize: bool = True) -> None:
        self.closed = True


class RunRuntime(RecordingRuntime):
    def __init__(self, arguments: list[dict[str, str]]) -> None:
        super().__init__(arguments)
        self.ran: list[tuple[Any, ...]] = []

    def run(self, *values: Any) -> str:
        self.ran.append(values)
        return "output"


class RunIntoRuntime(RecordingRuntime):
    def __init__(self, arguments: list[dict[str, str]]) -> None:
        super().__init__(arguments)
        self.runs_into: list[tuple[Any, ...]] = []

    def run_into(self, *values: Any) -> None:
        self.runs_into.append(values)


class TensorInputRuntime(RecordingRuntime):
    """A stateless adapter whose ``prepare`` takes entry tensor inputs only.

    The adapter allocates its output, so the published external buffers are
    wider than the input contract: the last buffer belongs to the output.
    """

    def __init__(self, arguments: list[dict[str, str]]) -> None:
        super().__init__(arguments)
        self.prepare_arguments = tuple(arguments[:-1])
        self.external_arguments = tuple(arguments)
        self.ran: list[tuple[Any, ...]] = []

    def run(self, *values: Any) -> str:
        self.ran.append(values)
        return "output"


def artifact_runner(
    monkeypatch: pytest.MonkeyPatch, runtime: Any, documents: dict[str, Any]
) -> Any:
    monkeypatch.setattr("flagmega.runtime.load", lambda path, device=None: runtime)
    return profile._ArtifactRunner(FakeTorch(documents), Path("artifact"), tuple(documents), "cuda:0")


def test_artifact_runner_binds_a_named_bundle_in_argument_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    values = [object(), object(), object()]
    runtime = RunIntoRuntime(_ARGUMENTS)
    bundle = {
        "logits.reshard929": values[2],
        "input_ids": values[0],
        "gdn_state_0": values[1],  # the alias, not the buffer id
    }
    runner = artifact_runner(monkeypatch, runtime, {"bundle.pt": bundle})
    runner.step()
    runner.step()
    assert runtime.prepared == [tuple(values)]
    assert runtime.runs_into == [tuple(values), tuple(values)]


def test_artifact_runner_accepts_a_positional_bundle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    values = [object(), object(), object()]
    runtime = RunIntoRuntime(_ARGUMENTS)
    runner = artifact_runner(monkeypatch, runtime, {"bundle.pt": tuple(values)})
    runner.step()
    assert runtime.prepared == [tuple(values)]
    assert runtime.runs_into == [tuple(values)]


def test_artifact_runner_keeps_the_single_tensor_run_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    value = object()
    runtime = RunRuntime([_ARGUMENTS[0]])
    runner = artifact_runner(monkeypatch, runtime, {"input.pt": value})
    runner.step()
    runner.step()
    assert runtime.prepared == [(value,)]
    assert runtime.ran == [(value,), (value,)]


def test_artifact_runner_initializes_gcu_before_loading_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagmega.runtime.core import device_backend

    events: list[tuple[Any, ...]] = []

    def initialize_gcu_runtime(torch: Any) -> None:
        events.append(("initialize_gcu",))

    monkeypatch.setattr(device_backend, "initialize_gcu_runtime", initialize_gcu_runtime)
    runtime = RunRuntime([_ARGUMENTS[0]])
    monkeypatch.setattr("flagmega.runtime.load", lambda path, device=None: runtime)

    class OrderTorch(FakeTorch):
        def load(self, path: str, **kwargs: Any) -> Any:
            events.append(("load", str(path), kwargs.get("map_location")))
            return super().load(path, **kwargs)

    profile._ArtifactRunner(OrderTorch({"input.pt": object()}), Path("artifact"), ("input.pt",), "gcu:0")
    assert events == [("initialize_gcu",), ("load", "input.pt", "gcu:0")]


def test_artifact_runner_profiles_the_qwen4_logits_token_state_abi(monkeypatch):
    token_input, state, logits, next_token = object(), object(), object(), object()
    prepared, ran = [], []
    runtime = SimpleNamespace(
        result_kind="qwen4_logits_token_state",
        create_state=lambda: state,
        create_outputs=lambda: (logits, next_token),
        prepare=lambda *args, **kwargs: prepared.append((args, kwargs)),
        run_into=lambda *args: ran.append(args),
    )
    runner = artifact_runner(monkeypatch, runtime, {"input.pt": token_input})
    runner.reset()
    runner.step()
    assert prepared == [((token_input, state), {"logits": logits, "next_token": next_token})]
    assert ran == [(logits, next_token, token_input, state)]


def test_artifact_runner_resets_host_staged_buffers_in_place(monkeypatch):
    token, state, logits, next_token = object(), object(), object(), object()
    calls = []

    def allocate():
        calls.append("allocate")
        return state

    runtime = SimpleNamespace(
        result_kind="host_staged_logits_token_state",
        create_state=allocate,
        reset_state=lambda value: calls.append(("reset", value)),
        create_outputs=lambda: (logits, next_token),
        prepare=lambda ids, value, **kw: calls.append((ids, value, kw)),
    )
    runner = artifact_runner(monkeypatch, runtime, {"input.pt": token})
    runner.reset()
    runner.reset()
    prepare = (token, state, {"logits": logits, "next_token": next_token})
    assert calls == ["allocate", prepare, ("reset", state), prepare]


def test_artifact_runner_refuses_a_bundle_missing_an_argument(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = RunIntoRuntime(_ARGUMENTS)
    with pytest.raises(StateError, match=r"gdn_state\.convolution"):
        artifact_runner(monkeypatch, runtime, {"bundle.pt": {"input_ids": object()}})


def test_artifact_runner_refuses_a_bundle_with_an_unknown_argument(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = RunIntoRuntime(_ARGUMENTS)
    with pytest.raises(StateError, match="unknown"):
        artifact_runner(monkeypatch, runtime, {"bundle.pt": {"input_ids": object(), "bogus": object()}})


def test_artifact_runner_refuses_a_bundle_bound_twice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = RunIntoRuntime(_ARGUMENTS)
    bundle = {
        "input_ids": object(),
        "gdn_state.convolution": object(),
        "gdn_state_0": object(),  # the same buffer under its published name
    }
    with pytest.raises(StateError, match="bound twice"):
        artifact_runner(monkeypatch, runtime, {"bundle.pt": bundle})


def test_artifact_runner_refuses_a_tuple_of_the_wrong_length(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = RunIntoRuntime(_ARGUMENTS)
    with pytest.raises(StateError, match="takes 3 input value"):
        artifact_runner(monkeypatch, runtime, {"bundle.pt": (object(),)})


def test_artifact_runner_refuses_one_tensor_for_a_multi_buffer_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = RunIntoRuntime(_ARGUMENTS)
    with pytest.raises(StateError, match="takes 3 input value"):
        artifact_runner(monkeypatch, runtime, {"input.pt": object()})


def test_artifact_runner_binds_one_file_per_input_slot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    values = [object(), object(), object()]
    runtime = RunIntoRuntime(_ARGUMENTS)
    runner = artifact_runner(
        monkeypatch,
        runtime,
        {"0.pt": values[0], "1.pt": values[1], "2.pt": values[2]},
    )
    runner.step()
    assert runtime.prepared == [tuple(values)]
    assert runtime.runs_into == [tuple(values)]


def test_artifact_runner_refuses_the_wrong_number_of_input_files(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = RunIntoRuntime(_ARGUMENTS)
    with pytest.raises(StateError, match=r"takes 3 input value.*got 2"):
        artifact_runner(monkeypatch, runtime, {"0.pt": object(), "1.pt": object()})


def test_artifact_runner_binds_entry_inputs_not_published_outputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Two entry inputs but three published buffers (the last is the output).
    values = [object(), object()]
    runtime = TensorInputRuntime(_ARGUMENTS)
    runner = artifact_runner(
        monkeypatch, runtime, {"left.pt": values[0], "right.pt": values[1]}
    )
    runner.step()
    assert runtime.prepared == [tuple(values)]
    assert runtime.ran == [tuple(values)]


def test_artifact_runner_refuses_a_bundle_that_matches_buffers_but_not_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = TensorInputRuntime(_ARGUMENTS)
    with pytest.raises(StateError, match="takes 2 input value"):
        artifact_runner(
            monkeypatch, runtime, {"bundle.pt": (object(), object(), object())}
        )


def test_artifact_runner_refuses_one_tensor_for_a_multi_input_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = TensorInputRuntime(_ARGUMENTS)
    with pytest.raises(StateError, match="takes 2 input value"):
        artifact_runner(monkeypatch, runtime, {"input.pt": object()})


def test_artifact_runner_binds_a_named_bundle_by_input_slot_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    values = [object(), object()]
    runtime = TensorInputRuntime(_ARGUMENTS)
    runner = artifact_runner(
        monkeypatch,
        runtime,
        {"bundle.pt": {"input_ids": values[0], "gdn_state_0": values[1]}},
    )
    runner.step()
    assert runtime.prepared == [tuple(values)]
    assert runtime.ran == [tuple(values)]


class FakeProfiler:
    def __init__(self, rows: list[Any]) -> None:
        self.rows = rows
        self.exported: list[Path] = []

    def __enter__(self) -> "FakeProfiler":
        return self

    def __exit__(self, *exc: Any) -> bool:
        return False

    def key_averages(self) -> list[Any]:
        return self.rows

    def export(self, path: Path) -> None:
        self.exported.append(path)
        path.write_text("{}", encoding="utf-8")


class FakeBackendWithEventProfiler(FakeBackend):
    def __init__(self, samples: list[float], native_rows: list[list[Any]], event_rows: list[Any]) -> None:
        super().__init__([], samples)
        self.native_rows = iter(native_rows)
        self.event_rows = event_rows
        self.event_profilers: list[FakeProfiler] = []

    def profiler(self) -> FakeProfiler:
        return FakeProfiler(next(self.native_rows))

    def event_profiler(self) -> FakeProfiler:
        profiler = FakeProfiler(self.event_rows)
        self.event_profilers.append(profiler)
        return profiler


@pytest.mark.parametrize(
    ("wrapper_present", "eager_attributes_kernels"),
    [(False, False), (True, True), (True, False)],
    ids=["empty-native-profile", "eager-native-recovery", "eager-event-fallback"],
)
def test_underattributed_native_profile_retries_with_matched_eager_windows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    wrapper_present: bool,
    eager_attributes_kernels: bool,
) -> None:
    steps = 4
    graph_flag = "FLAGMEGA_DISABLE_DEVICE_GRAPH"
    monkeypatch.setenv(graph_flag, "0")
    wrapper_rows = []
    if wrapper_present:
        wrapper_rows.append(SimpleNamespace(key="fill_wrapper", count=steps, self_device_time_total=10.0))
    kernel_rows = [
        SimpleNamespace(key="streamk", count=steps, self_device_time_total=90_000.0),
        SimpleNamespace(key="attn", count=steps, self_device_time_total=10_000.0),
    ]
    samples = durations(steps, control_ms=100.0, profiled_ms=100.0)
    samples += durations(steps, control_ms=50.0, profiled_ms=55.0)
    if not eager_attributes_kernels:
        samples += durations(steps, control_ms=60.0, profiled_ms=72.0)
    eager_rows = kernel_rows if eager_attributes_kernels else wrapper_rows
    backend = FakeBackendWithEventProfiler(samples, [wrapper_rows, eager_rows], kernel_rows)
    read_time = backend.clock
    graph_flags = []

    def clock():
        graph_flags.append(os.environ[graph_flag])
        return read_time()

    monkeypatch.setattr(backend, "clock", clock)
    document = capture(tmp_path, backend, device="npu:0")
    assert [row["name"] for row in document["operators"]] == ["streamk", "attn"]
    expected_fallbacks = 0 if eager_attributes_kernels else 1
    assert len(backend.event_profilers) == expected_fallbacks
    assert graph_flags == ["0"] * (4 * steps) + ["1"] * (4 * steps * (1 + expected_fallbacks))
    assert os.environ[graph_flag] == "0"
    control_ms, profiled_ms, overhead_pct = (
        (50.0, 55.0, 10.0) if eager_attributes_kernels else (60.0, 72.0, 20.0)
    )
    assert document["control"]["unprofiled"]["runs"] == [control_ms] * steps
    assert document["control"]["profiled"]["runs"] == [profiled_ms] * steps
    assert document["control"]["overhead_pct"] == pytest.approx(overhead_pct)


def test_event_profiler_merges_launches_by_kernel_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagmega.runtime.core.prepared import PreparedKernel

    class Event:
        def __init__(self, milliseconds: float) -> None:
            self.milliseconds = milliseconds

        def record(self, stream: Any) -> None:
            return None

        def elapsed_time(self, other: "Event") -> float:
            return other.milliseconds - self.milliseconds

    class FakeCuda:
        def __init__(self) -> None:
            self.times = iter([0.0, 1.0, 10.0, 20.0, 30.0, 40.0])

        def Event(self, enable_timing: bool = False) -> Event:
            return Event(next(self.times))

        def current_stream(self) -> str:
            return "stream"

        def synchronize(self) -> None:
            return None

    class FakeTorchEventProfiler:
        def __init__(self) -> None:
            self.cuda = FakeCuda()

    class Compiled:
        def __init__(self, name: str) -> None:
            self.name = name

    class Kernel:
        def __init__(self, name: str) -> None:
            self.compiled_kernel = Compiled(name)

    def fake_launch(self: Any, *arguments: Any, stream: Any = None) -> None:
        return None

    monkeypatch.setattr(PreparedKernel, "launch", fake_launch)
    profiler = profile._EventProfiler(FakeTorchEventProfiler())
    with profiler:
        PreparedKernel.launch(Kernel("a"))
        PreparedKernel.launch(Kernel("b"))
        PreparedKernel.launch(Kernel("a"))
    rows = {row.key: (row.count, row.self_device_time_total) for row in profiler.key_averages()}
    assert rows == {"a": (2, 11_000.0), "b": (1, 10_000.0)}


def test_capture_pins_ttgir_evidence_and_restores_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    from flagmega.analyze.ttgir import TTGIR_SCHEMA

    job_dir = tmp_path / "jobs" / "job-1"
    job_dir.mkdir(parents=True, exist_ok=True)
    artifact = tmp_path / "evidence-artifact"
    artifact.mkdir()
    (artifact / "artifact.json").write_text(
        json.dumps(
            {
                "status": "executable",
                "target": "nvidia-sm120",
                "codegen": {"kernels": [{"entry_symbol": "program_0", "symbol": "program_0"}]},
            }
        )
    )
    for key in ("TRITON_KERNEL_DUMP", "TRITON_DUMP_DIR", "TRITON_ALWAYS_COMPILE"):
        monkeypatch.delenv(key, raising=False)
    backend = fake_backend()

    original_runner = backend.runner

    def dumping_runner(artifact_path: Path, inputs: tuple[str, ...], device: str) -> Any:
        runner = original_runner(artifact_path, inputs, device)
        underlying = runner.step

        def step() -> None:
            underlying()
            root = Path(os.environ["TRITON_DUMP_DIR"]) / "KEY"
            root.mkdir(parents=True, exist_ok=True)
            (root / "program_0.ttgir").write_text(
                'module attributes {"ttg.num-warps" = 4 : i32, ttg.target = "cuda:120"} {}\n'
            )

        runner.step = step
        return runner

    backend.runner = dumping_runner

    document = capture(tmp_path, backend, artifact=Path(artifact), dump_ttgir=True)

    assert document["ttgir"]["schema"] == TTGIR_SCHEMA
    assert [entry["symbol"] for entry in document["ttgir"]["entries"]] == ["program_0"]
    assert (job_dir / "profile" / "ttgir" / "manifest.json").is_file()
    for key in ("TRITON_KERNEL_DUMP", "TRITON_DUMP_DIR", "TRITON_ALWAYS_COMPILE"):
        assert key not in os.environ


@pytest.mark.parametrize("warm_source", ["asm", "cache", "wrong-target", "missing"])
def test_capture_recompiles_only_when_verified_ttgir_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, warm_source: str
) -> None:
    from flagmega.runtime.core.prepared import PreparedKernel

    ttgir = 'module attributes {"ttg.num-warps" = 4 : i32, ttg.target = "cuda:120"} {}\n'
    artifact, _ = write_artifact(tmp_path / "evidence-artifact", json.dumps({
        "status": "executable",
        "target": "nvidia-sm120",
        "codegen": {"kernels": [{"entry_symbol": name} for name in ("program_0", "program_1")]},
    }).encode())
    cache = tmp_path / "triton-cache"
    monkeypatch.setenv("TRITON_CACHE_DIR", str(cache))
    monkeypatch.setenv("TRITON_ALWAYS_COMPILE", "0")
    compiled_hash = "ab" * 32
    specialization = cache / base64.b32encode(bytes.fromhex(compiled_hash)).decode().rstrip("=")
    if warm_source in ("cache", "wrong-target"):
        specialization.mkdir(parents=True)
        (specialization / "program_1.ttgir").write_text(
            ttgir if warm_source == "cache" else ttgir.replace("cuda:120", "cuda:90"),
            encoding="utf-8",
        )
    unrelated = cache / "another-specialization"
    unrelated.mkdir(parents=True)
    (unrelated / "program_1.ttgir").write_text(ttgir.replace("4 : i32", "8 : i32"), encoding="utf-8")

    backend = fake_backend()
    original_runner = backend.runner
    forced_steps = []
    runner_modes = []

    def ttgir_runner(artifact_path: Path, inputs: tuple[str, ...], device: str) -> Any:
        force = os.environ["TRITON_ALWAYS_COMPILE"] == "1"
        runner_modes.append(force)
        runner = original_runner(artifact_path, inputs, device)

        def step() -> None:
            if force:
                forced_steps.append(True)
                root = Path(os.environ["TRITON_DUMP_DIR"]) / "cold"
                root.mkdir(parents=True, exist_ok=True)
                (root / "program_1.ttgir").write_text(ttgir, encoding="utf-8")
            for name in ("program_0", "program_1"):
                asm = {"ttgir": ttgir} if name == "program_0" or warm_source == "asm" else {}
                compiled = SimpleNamespace(name=name, asm=asm, hash=compiled_hash)
                PreparedKernel.launch(SimpleNamespace(compiled_kernel=compiled))

        runner.step = step
        return runner

    backend.runner = ttgir_runner
    document = capture(tmp_path, backend, artifact=artifact, dump_ttgir=True,
                       warmup=0, graph=False)

    needs_fallback = warm_source in ("wrong-target", "missing")
    assert runner_modes == ([False, True] if needs_fallback else [False])
    assert len(forced_steps) == int(needs_fallback)
    assert os.environ["TRITON_ALWAYS_COMPILE"] == "0"
    evidence = document["ttgir"]
    assert [entry["symbol"] for entry in evidence["entries"]] == ["program_0", "program_1"]
    assert evidence["manifest_sha256"] == document["artifact"]["sha256"]
    evidence_dir = tmp_path / "jobs" / "job-1" / "profile" / "ttgir"
    for entry in evidence["entries"]:
        assert entry["sha256"] == hashlib.sha256(ttgir.encode()).hexdigest()
        assert (evidence_dir / entry["path"]).read_bytes() == ttgir.encode()


def test_npu_device_info_does_not_require_cuda_capability(monkeypatch):
    import sys
    from types import SimpleNamespace

    properties = SimpleNamespace(
        name="Ascend910_9382", major=None, minor=None, cube_core_num=24,
        vector_core_num=48, uuid="npu-uuid",
    )
    npu = SimpleNamespace(is_available=lambda: True, get_device_properties=lambda device: properties)
    torch = SimpleNamespace(
        npu=npu, device=lambda name: SimpleNamespace(type="npu"),
        version=SimpleNamespace(cuda=None), __version__="2.7.1",
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(__version__="2.7.1.post8"))
    info = profile._TorchBackend("npu:0").device_info()
    assert info["model"] == "Ascend910_9382"
    assert info["capability"] == "c220-24aic-48aiv"
    assert info["npu"] == "2.7.1.post8"


def test_ascend_profile_skips_ttgir_without_opt_out(tmp_path, monkeypatch):
    from flagmega.analyze.ttgir import triton_target

    job_dir = tmp_path / "jobs" / "job-1"
    job_dir.mkdir(parents=True)
    artifact = tmp_path / "artifact"
    artifact.mkdir()
    (artifact / "artifact.json").write_text(json.dumps({"status": "executable", "target": "ascend-910"}))
    inputs = tmp_path / "input.pt"
    inputs.touch()
    monkeypatch.delenv("TRITON_KERNEL_DUMP", raising=False)
    document = profile.capture(
        artifact=artifact, inputs=[str(inputs)], job_id="job-1", job_dir=job_dir,
        backend=fake_backend(), graph=False, dump_ttgir=True, device="npu:0", steps=4,
    )
    assert "ttgir" not in document
    assert not (job_dir / "profile" / "ttgir").exists()
    assert triton_target("ascend-910") == "npu"


def test_capture_device_uses_frozen_ascend_task_and_keeps_explicit_override(harness, monkeypatch):
    h = harness(device={"vendor": "ascend", "model": "Ascend910_9382"})
    monkeypatch.setenv("FLAGMEGA_WORK_DIR", str(h.work))
    assert profile.capture_device(None) == "npu:0"
    assert profile.capture_device("cuda:1") == "cuda:1"


def test_artifact_runner_uses_prefill_into_for_multi_token_prompt(tmp_path, monkeypatch):
    import torch

    import flagmega.runtime as runtime_mod

    prompt = torch.arange(8, dtype=torch.int64)
    prompt_path = tmp_path / "prompt.pt"
    torch.save(prompt, prompt_path)

    calls: list[str] = []

    class FakeState:
        def __init__(self) -> None:
            self.length = 0

    class FakeRuntime:
        result_kind = "host_staged_logits_token_state"

        def create_state(self):
            calls.append("create_state")
            return FakeState()

        def create_outputs(self):
            calls.append("create_outputs")
            return ("logits", "next_token")

        def reset_state(self, state):
            calls.append(f"reset:{state.length}")
            state.length = 0

        def prepare(self, *args, **kwargs):
            raise AssertionError("prepare() must not be called for multi-token prefill")

        def run_into(self, *args, **kwargs):
            raise AssertionError("run_into() must not be called for multi-token prefill")

        def prefill_into(self, logits, next_token, tokens, state):
            assert logits == "logits" and next_token == "next_token"
            assert tokens.device.type == "cpu" and tokens.numel() == 8
            state.length += int(tokens.numel())
            calls.append(f"prefill:{state.length}")

    monkeypatch.setattr(runtime_mod, "load", lambda *_args, **_kwargs: FakeRuntime())
    runner = profile._ArtifactRunner(torch, tmp_path / "art", (str(prompt_path),), "cpu")
    runner.reset()
    runner.step()
    runner.step()

    assert calls == ["create_state", "create_outputs", "prefill:8", "reset:8", "prefill:8"]
