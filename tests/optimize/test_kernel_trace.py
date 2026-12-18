# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Per-kernel swimlanes: the tool records one decode step's program lifetimes.

An accepted kernel is a delivered improvement, so the run must show where its
time goes.  ``opt kernel trace`` times one step at every program boundary,
writes ``kernel-trace.json`` inside the dispatched job, pins its bytes, and the
INTEGRATE boundary refuses to pass for an accepted kernel without it.  Only the
user may waive the trace, and only from the blocked-at-KERNEL_LOOPS flow.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import flagmega.cli as cli
from flagmega.optimize import figures
from flagmega.optimize import gates
from flagmega.optimize import kernel_trace
from flagmega.optimize import state as state_mod
from flagmega.optimize.errors import EvidenceMissing, StateError
from flagmega.runtime.profiling.graph_trace import GRAPH_TRACE_SCHEMA

from .conftest import HARDWARE, at, make_kernel_trace


# ---------------------------------------------------------------------------
# building the evidence document


def graph_trace(launches: list[tuple[str, int, int]]) -> dict[str, Any]:
    """A raw ``flagmega.graph-trace/v1`` document with the given launches."""

    return {
        "schema": GRAPH_TRACE_SCHEMA,
        "created_at": "2026-01-01T00:00:00Z",
        "artifact": {"path": "/artifacts/a", "sha256": "a" * 64},
        "device": {"model": HARDWARE},
        "step": 1,
        "steps": 1,
        "clock": {"source": "CUDA events (test)", "resolution_ns": 500},
        "window_ns": [0, max(end for _, _, end in launches)],
        "launches": [
            {"name": name, "start_ns": start, "end_ns": end} for name, start, end in launches
        ],
    }


def test_build_rebases_the_window_to_the_selected_programs() -> None:
    raw = graph_trace([("attn", 0, 1_000_000), ("mlp", 2_000_000, 4_000_000)])
    document = kernel_trace.build_document(raw, kernel="attn", programs=["attn", "mlp"])

    assert document["schema"] == kernel_trace.KERNEL_TRACE_SCHEMA
    assert document["synthetic"] is False
    assert document["kernel"] == "attn"
    assert document["programs"] == ["attn", "mlp"]
    assert document["window_ns"] == [0, 4_000_000]
    [panel] = document["panels"]
    assert panel["label"] == "attn"
    assert panel["timebase"]["alignment"] == "validated_common"
    assert [lane["id"] for lane in panel["lanes"]] == ["attn", "mlp"]
    assert [lane["kind"] for lane in panel["lanes"]] == ["hardware", "hardware"]
    assert [
        (item["start_ns"], item["end_ns"]) for item in panel["lanes"][1]["intervals"]
    ] == [(2_000_000, 4_000_000)]


def test_build_times_every_launch_of_a_repeated_program() -> None:
    raw = graph_trace(
        [("attn", 0, 1_000_000), ("attn", 2_000_000, 3_000_000), ("mlp", 4_000_000, 5_000_000)]
    )
    document = kernel_trace.build_document(raw, kernel="attn", programs=["attn"])

    [lane] = document["panels"][0]["lanes"]
    assert [lane["intervals"][index]["label"] for index in range(2)] == ["launch 1", "launch 2"]
    assert document["window_ns"] == [0, 3_000_000]


def test_build_refuses_a_program_that_never_launched() -> None:
    raw = graph_trace([("attn", 0, 1_000_000)])
    with pytest.raises(StateError, match="never launched"):
        kernel_trace.build_document(raw, kernel="attn", programs=["attn", "mlp"])


def test_build_refuses_empty_programs() -> None:
    with pytest.raises(StateError, match="at least one program"):
        kernel_trace.build_document(graph_trace([("attn", 0, 1_000_000)]), kernel="attn", programs=[])


def valid_document() -> dict[str, Any]:
    raw = graph_trace([("attn", 0, 1_000_000), ("mlp", 2_000_000, 4_000_000)])
    return kernel_trace.build_document(raw, kernel="attn", programs=["attn", "mlp"])


def test_normalize_refuses_a_synthetic_document() -> None:
    document = valid_document()
    document["synthetic"] = True
    with pytest.raises(StateError, match="synthetic"):
        kernel_trace.normalize_kernel_trace(document)


def test_normalize_refuses_an_interval_outside_the_window() -> None:
    document = valid_document()
    document["panels"][0]["lanes"][1]["intervals"][0]["end_ns"] = 9_000_000
    with pytest.raises(StateError, match="window"):
        kernel_trace.normalize_kernel_trace(document)


def test_normalize_refuses_an_observed_activity_claim() -> None:
    document = valid_document()
    document["panels"][0]["lanes"][0]["intervals"][0]["evidence"] = "observed_activity"
    with pytest.raises(StateError, match="in-flight envelope"):
        kernel_trace.normalize_kernel_trace(document)


def test_normalize_refuses_duplicate_programs() -> None:
    document = valid_document()
    document["programs"] = ["attn", "attn"]
    with pytest.raises(StateError, match="unique"):
        kernel_trace.normalize_kernel_trace(document)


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
    from flagmega.runtime.core.prepared import PreparedKernel

    monkeypatch.setattr(PreparedKernel, "launch", lambda self, *arguments, stream=None: None)


class FakeBackend:
    """The capture core without torch, CUDA, or a real artifact runtime."""

    def __init__(self, kernels: tuple[str, ...] = ("attn", "mlp")) -> None:
        self.kernels = list(kernels)
        self.info: dict[str, Any] = {"model": HARDWARE, "uuid": "GPU-abc"}
        self.resets = 0
        self.steps = 0
        self.closed = False

    def runner(self, artifact: Path, inputs: tuple[str, ...], device: str) -> Any:
        backend = self

        class Runner:
            def reset(self) -> None:
                backend.resets += 1

            def step(self) -> None:
                from flagmega.runtime.core.prepared import PreparedKernel

                backend.steps += 1
                for name in backend.kernels:
                    PreparedKernel.launch(
                        SimpleNamespace(compiled_kernel=SimpleNamespace(name=name))
                    )

            def close(self) -> None:
                backend.closed = True

        return Runner()

    def synchronize(self) -> None:
        return None

    def graph_clock(self) -> FakeGraphClock:
        return FakeGraphClock()

    def device_info(self) -> dict[str, Any]:
        return dict(self.info)


def capture(
    tmp_path: Path,
    backend: FakeBackend,
    *,
    make_artifact: bool = True,
    **overrides: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    job_dir = tmp_path / "jobs" / "job-1"
    job_dir.mkdir(parents=True, exist_ok=True)
    artifact = tmp_path / "artifact"
    if make_artifact:
        artifact.mkdir(parents=True, exist_ok=True)
        (artifact / "artifact.json").write_bytes(b"artifact.json")
    arguments: dict[str, Any] = {
        "artifact": artifact,
        "inputs": ("input.pt",),
        "kernel": "attn",
        "programs": ["attn", "mlp"],
        "output": job_dir / "kernel-trace",
        "device": "cuda:0",
        "warmup": 2,
        "job_id": "job-1",
        "job_dir": str(job_dir),
        "now": "2026-01-01T00:00:00Z",
        "backend": backend,
    }
    arguments.update(overrides)
    return kernel_trace.capture(**arguments)


def test_capture_writes_the_document_and_pin_inside_the_job(tmp_path: Path) -> None:
    backend = FakeBackend()
    document, pin = capture(tmp_path, backend)

    job_dir = (tmp_path / "jobs" / "job-1").resolve()
    path = Path(pin["path"])
    assert path.is_file()
    assert path.is_relative_to(job_dir)
    assert path.name == kernel_trace.KERNEL_TRACE_FILENAME
    assert pin["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert pin["kernel"] == "attn"
    assert pin["programs"] == ["attn", "mlp"]
    assert pin["launches"] == 2
    assert pin["window_ns"] == [0, 3_000_000]
    assert pin["job"] == {"id": "job-1", "dir": str(job_dir)}
    assert pin["artifact"] == {
        "path": str((tmp_path / "artifact").resolve()),
        "sha256": hashlib.sha256(b"artifact.json").hexdigest(),
    }
    assert document["device"]["model"] == HARDWARE

    # Warmup runs on fresh state, then the recorded step starts fresh again;
    # the recorded step is untimed.
    assert backend.resets == 2
    assert backend.steps == 3
    assert backend.closed is True


def test_capture_refuses_to_run_outside_a_dispatched_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("FLAGMEGA_JOB_ID", raising=False)
    monkeypatch.delenv("FLAGMEGA_JOB_DIR", raising=False)
    with pytest.raises(StateError, match="dispatched job"):
        capture(tmp_path, FakeBackend(), job_id=None, job_dir=None)


def test_capture_refuses_an_output_outside_the_job(tmp_path: Path) -> None:
    with pytest.raises(StateError, match="inside the job directory"):
        capture(tmp_path, FakeBackend(), output=tmp_path / "elsewhere")


def test_capture_needs_an_executable_artifact(tmp_path: Path) -> None:
    with pytest.raises(StateError, match="artifact"):
        capture(tmp_path, FakeBackend(), make_artifact=False)


# ---------------------------------------------------------------------------
# verification


def captured(tmp_path: Path) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    document, pin = capture(tmp_path, FakeBackend())
    return Path(pin["path"]), document, pin


def test_verify_refuses_a_trace_changed_since_capture(tmp_path: Path) -> None:
    path, _, pin = captured(tmp_path)
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(StateError, match="changed since capture"):
        kernel_trace.verify_kernel_trace(
            pin, job_directory=tmp_path / "jobs" / "job-1", kernel="attn"
        )


def test_verify_refuses_a_trace_outside_the_job(tmp_path: Path) -> None:
    artifact = tmp_path / "artifact"
    artifact.mkdir()
    (artifact / "artifact.json").write_bytes(b"artifact.json")
    outside = tmp_path / "outside"
    _, _, pin = make_kernel_trace(
        outside,
        job_id="job-1",
        kernel="attn",
        programs=["attn"],
        artifact_path=str(artifact),
        job_dir=outside,
    )
    with pytest.raises(StateError, match="inside the job directory"):
        kernel_trace.verify_kernel_trace(
            pin, job_directory=tmp_path / "jobs" / "job-1", kernel="attn"
        )


def test_verify_refuses_a_different_artifact(tmp_path: Path) -> None:
    _, _, pin = captured(tmp_path)
    with pytest.raises(StateError, match="different artifact"):
        kernel_trace.verify_kernel_trace(
            pin,
            job_directory=tmp_path / "jobs" / "job-1",
            kernel="attn",
            artifact={"path": pin["artifact"]["path"], "sha256": "b" * 64},
        )


def test_verify_refuses_a_kernel_mismatch(tmp_path: Path) -> None:
    _, _, pin = captured(tmp_path)
    with pytest.raises(StateError, match="names kernel"):
        kernel_trace.verify_kernel_trace(
            pin, job_directory=tmp_path / "jobs" / "job-1", kernel="mlp"
        )


# ---------------------------------------------------------------------------
# the state machine and the INTEGRATE boundary


def test_state_records_a_kernel_trace(harness: Any) -> None:
    h = harness()
    h.baseline()
    h.begin()
    h.to_kernel_loops([h.plan_kernel("k", covers=["attn", "mlp"])])
    h.kernel_result("k", 0.9)

    state = h.kernel_trace("k")

    record = state["kernels"]["k"]["trace"]
    assert record["kernel"] == "k"
    assert record["programs"] == ["attn", "mlp"]
    assert Path(record["path"]).is_file()


def test_state_refuses_a_trace_before_kernel_loops(harness: Any) -> None:
    h = harness()
    h.baseline()
    h.begin()
    h.start()
    h.profile()
    job_id = h.job([1.0, 1.0])
    directory = h.work / ".local" / "optimize" / "jobs" / job_id
    _, _, pin = make_kernel_trace(
        directory,
        job_id=job_id,
        kernel="k",
        programs=["attn"],
        artifact_path=str(h.work / "artifact"),
        job_dir=directory,
        now=at(0),
    )
    with pytest.raises(StateError, match="KERNEL_LOOPS"):
        h.apply({"type": "record_kernel_trace", "kernel": "k", "trace": pin})


def test_state_refuses_a_trace_that_cites_an_unrecorded_job(harness: Any) -> None:
    h = harness()
    h.baseline()
    h.begin()
    h.to_kernel_loops()
    h.kernel_result("k", 0.9)

    with pytest.raises(StateError, match="never recorded"):
        h.kernel_trace("k", job_id="ghost")


def test_state_refuses_a_trace_of_another_artifact(harness: Any) -> None:
    h = harness()
    h.baseline()
    h.begin()
    h.to_kernel_loops()
    h.kernel_result("k", 0.9)

    with pytest.raises(StateError, match="different artifact"):
        h.kernel_trace("k", artifact_sha256="b" * 64)


def test_integrate_refuses_without_a_trace_and_names_the_command(harness: Any) -> None:
    h = harness()
    h.baseline()
    h.begin()
    h.to_kernel_loops()
    h.kernel_result("k", 0.9)

    with pytest.raises(EvidenceMissing) as caught:
        h.advance("INTEGRATE")

    assert [item.subject for item in caught.value.requirements] == ["traces"]
    [traces] = caught.value.requirements
    assert traces.gap.startswith("k:")
    assert "opt kernel trace" in traces.remedy

    h.kernel_trace("k")
    h.advance("INTEGRATE")
    assert h.state["stage"] == "INTEGRATE"


def test_a_tampered_trace_reopens_the_integrate_boundary(harness: Any) -> None:
    h = harness()
    h.baseline()
    h.begin()
    h.to_kernel_loops()
    h.kernel_result("k", 0.9)
    h.kernel_trace("k")
    path = Path(h.state["kernels"]["k"]["trace"]["path"])
    path.write_bytes(path.read_bytes() + b" ")

    with pytest.raises(EvidenceMissing) as caught:
        h.advance("INTEGRATE")

    [traces] = caught.value.requirements
    assert "changed since capture" in traces.gap


def test_an_open_kernel_does_not_need_a_trace(harness: Any) -> None:
    h = harness()
    h.baseline()
    h.begin()
    h.to_kernel_loops([h.plan_kernel("k"), h.plan_kernel("q")])
    h.kernel_result("k", 0.9)

    assert gates.accepted_kernel_ids(h.state) == ["k"]
    assert list(gates.missing_kernel_traces(h.state)) == ["k"]

    h.kernel_trace("k")

    with pytest.raises(EvidenceMissing) as caught:
        h.advance("INTEGRATE")
    assert [item.subject for item in caught.value.requirements] == ["kernels"]


def test_the_user_can_waive_a_missing_trace(harness: Any) -> None:
    h = harness()
    h.baseline()
    h.begin()
    h.to_kernel_loops()
    h.kernel_result("k", 0.9)
    h.block("No profiler can run here; waive the kernel trace?", ["waive", "capture"])

    state = h.unblock(
        "waive it",
        waive_traces={"kernels": ["k"], "reason": "the leased host cannot run a device clock"},
    )

    assert state["phase"] == "S1"
    assert state["trace_waivers"] == [
        {
            "kernels": ["k"],
            "loop": "g001",
            "at": at(0),
            "reason": "the leased host cannot run a device clock",
            "question": state["trace_waivers"][0]["question"],
        }
    ]
    h.advance("INTEGRATE")
    assert h.state["stage"] == "INTEGRATE"


def test_a_waiver_requires_a_missing_trace(harness: Any) -> None:
    h = harness()
    h.baseline()
    h.begin()
    h.to_kernel_loops()
    h.kernel_result("k", 0.9)
    h.kernel_trace("k")
    h.block("Nothing is missing; still waive?", ["waive", "capture"])

    with pytest.raises(StateError, match="already pins a trace"):
        h.unblock("waive it", waive_traces={"kernels": ["k"], "reason": "not needed"})


def test_a_state_without_the_waiver_list_still_records_one(harness: Any) -> None:
    """A run recorded before the swimlane gate existed has no ``trace_waivers``."""

    h = harness()
    h.baseline()
    h.begin()
    h.to_kernel_loops()
    h.kernel_result("k", 0.9)
    h.block("No profiler can run here; waive the kernel trace?", ["waive", "capture"])

    state = state_mod.load_state(h.work)
    del state["trace_waivers"]
    updated = state_mod.transition(
        state,
        {
            "type": "unblock",
            "answer": "waive it",
            "waive_traces": {"kernels": ["k"], "reason": "this run predates the swimlane gate"},
        },
        at(0),
    )

    assert updated["trace_waivers"][0]["kernels"] == ["k"]


def test_a_waiver_is_scoped_to_the_loop_and_the_missing_set() -> None:
    missing = {"k": "no pinned kernel trace"}
    state: dict[str, Any] = {
        "loop": {"id": "g002"},
        "trace_waivers": [{"loop": "g001", "kernels": ["k"]}],
    }
    assert not gates.traces_waived(state, missing)
    state["loop"]["id"] = "g001"
    assert gates.traces_waived(state, missing)
    assert not gates.traces_waived(state, {"q": "no pinned kernel trace"})
    assert not gates.traces_waived(state, {})


# ---------------------------------------------------------------------------
# the derived swimlane


def _source(h: Any, name: str) -> tuple[Path, dict[str, Any]]:
    report = figures.collect(h.work)
    source = Path(next(item["source"] for item in report["figures"] if item["name"] == name))
    return source, json.loads(source.read_text(encoding="utf-8"))


def test_collect_draws_the_swimlane_from_the_pinned_trace(harness: Any) -> None:
    h = harness()
    h.baseline()
    h.begin()
    h.loop()

    source_path, source = _source(h, "kernel-swimlane-k_attn")
    record = state_mod.load_state(h.work)["kernels"]["k_attn"]["trace"]

    assert source["kernel"] == "k_attn"
    assert source["programs"] == record["programs"]
    assert source["window_ns"] == record["window_ns"]
    assert source["synthetic"] is False
    [panel] = source["panels"]
    assert [lane["id"] for lane in panel["lanes"]] == record["programs"]
    [pin] = source["provenance"]
    copied = (source_path.parent / pin["path"]).resolve()
    assert copied.read_bytes() == Path(record["path"]).read_bytes()
    assert pin["sha256"] == hashlib.sha256(copied.read_bytes()).hexdigest()
    assert (figures.figures_dir(h.work) / "kernel-swimlane-k_attn.svg").is_file()
    assert cli.main(["opt", "figures", "render", "--source", str(source_path),
                     "--output", str(h.work / "redraw.svg")]) == 0


def test_collect_draws_no_swimlane_without_a_trace(harness: Any) -> None:
    h = harness()
    h.baseline()
    h.begin()
    h.to_kernel_loops()

    names = {item["name"] for item in figures.collect(h.work)["figures"]}
    assert "kernel-swimlane-k" not in names


def test_render_refuses_edited_swimlane_panels(harness: Any, capsys: pytest.CaptureFixture[str]) -> None:
    h = harness()
    h.baseline()
    h.begin()
    h.loop()
    source_path, source = _source(h, "kernel-swimlane-k_attn")
    source["panels"][0]["label"] = "hand edited"
    source_path.write_text(json.dumps(source), encoding="utf-8")

    assert cli.main(["opt", "figures", "render", "--source", str(source_path)]) == 40
    assert "differs from the pinned kernel trace" in capsys.readouterr().err


def test_render_refuses_a_missing_pinned_trace(harness: Any, capsys: pytest.CaptureFixture[str]) -> None:
    h = harness()
    h.baseline()
    h.begin()
    h.loop()
    source_path, source = _source(h, "kernel-swimlane-k_attn")
    (source_path.parent / source["provenance"][0]["path"]).resolve().unlink()

    assert cli.main(["opt", "figures", "render", "--source", str(source_path)]) == 40
    assert "missing" in capsys.readouterr().err


def test_publish_carries_the_trace_data_file(harness: Any, tmp_path: Path) -> None:
    h = harness()
    h.baseline()
    h.begin()
    h.loop()

    target = tmp_path / "bundle"
    figures.publish(h.work, target)

    copied = target / "data" / "kernel-trace-k_attn.json"
    assert copied.is_file()
    source_path = target / "sources" / "kernel-swimlane-k_attn.json"
    assert cli.main(["opt", "figures", "render", "--source", str(source_path),
                     "--output", str(tmp_path / "redraw.svg")]) == 0
    assert (tmp_path / "redraw.svg").read_bytes() == (target / "kernel-swimlane-k_attn.svg").read_bytes()


# ---------------------------------------------------------------------------
# the CLI


def test_the_cli_captures_and_records_a_kernel_trace(
    harness: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    h = harness()
    h.baseline()
    h.begin()
    h.to_kernel_loops([h.plan_kernel("k", covers=["attn", "mlp"])])
    h.kernel_result("k", 0.9)
    job_id = h.job([1.0, 1.0])
    job_dir = h.work / ".local" / "optimize" / "jobs" / job_id
    monkeypatch.setenv("FLAGMEGA_JOB_ID", job_id)
    monkeypatch.setenv("FLAGMEGA_JOB_DIR", str(job_dir))
    seen: dict[str, Any] = {}

    def fake_capture(**arguments: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        seen.update(arguments)
        output = Path(arguments["output"]) if arguments["output"] else job_dir / "kernel-trace"
        document, pin = make_kernel_trace(
            output,
            job_id=job_id,
            kernel=str(arguments["kernel"]),
            programs=arguments["programs"],
            artifact_path=str(h.work / "artifact"),
            job_dir=job_dir,
            now=at(0),
        )[1:]
        return document, pin

    monkeypatch.setattr(kernel_trace, "capture", fake_capture)
    input_path = tmp_path / "input.pt"
    input_path.write_bytes(b"tensor")

    code = cli.main(
        ["opt", "kernel", "trace", "--work-dir", str(h.work), "--kernel", "k",
         "--artifact", str(h.work / "artifact"), "--input", str(input_path), "--json"]
    )
    payload = json.loads(capsys.readouterr().out)

    assert code == 0
    assert payload["trace"]["kernel"] == "k"
    assert seen["programs"] == ["attn", "mlp"]
    # The capture runs inside the job, so it writes but cannot record.
    state = state_mod.load_state(h.work)
    assert state["kernels"]["k"].get("trace") is None

    code = cli.main(
        ["opt", "kernel", "record", "--work-dir", str(h.work),
         "--file", payload["pin"]["path"], "--job", job_id, "--json"]
    )
    recorded = json.loads(capsys.readouterr().out)

    assert code == 0
    assert recorded["pin"]["programs"] == ["attn", "mlp"]
    state = state_mod.load_state(h.work)
    assert state["kernels"]["k"]["trace"]["programs"] == ["attn", "mlp"]


def test_the_cli_refuses_a_kernel_outside_the_plan(harness: Any, capsys: pytest.CaptureFixture[str]) -> None:
    h = harness()
    h.baseline()
    h.begin()
    h.to_kernel_loops()

    code = cli.main(
        ["opt", "kernel", "trace", "--work-dir", str(h.work), "--kernel", "nope",
         "--artifact", str(h.work / "artifact"), "--input", "input.pt"]
    )

    assert code == 10
    assert "not part of the current plan" in capsys.readouterr().err


def test_the_cli_waives_a_trace(harness: Any, capsys: pytest.CaptureFixture[str]) -> None:
    h = harness()
    h.baseline()
    h.begin()
    h.to_kernel_loops()
    h.kernel_result("k", 0.9)
    h.block("No profiler can run here; waive the kernel trace?", ["waive", "capture"])

    code = cli.main(
        ["opt", "unblock", "--work-dir", str(h.work), "--answer", "waive it",
         "--waive-trace", "k", "--json"]
    )
    capsys.readouterr()

    assert code == 0
    state = state_mod.load_state(h.work)
    assert state["trace_waivers"][0]["kernels"] == ["k"]
