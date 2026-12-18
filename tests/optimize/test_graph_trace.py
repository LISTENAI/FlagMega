# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""The device graph trace: timestamps at every program boundary, pinned and gated.

A graph plan is only as good as the timeline it reasons about, so the tool
records one itself: ``opt profile capture`` wraps every prepared launch of one
step in a CUDA event pair, writes ``graph-trace.json`` beside the profile, pins
it by sha256, and refuses to leave PROFILE without it.  ``figures collect``
derives the timeline from that pinned evidence, never from a pasted trace.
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
from flagmega.optimize import state as state_mod
from flagmega.optimize.errors import EvidenceMissing, StateError
from flagmega.optimize.render import workspace as renderer
from flagmega.runtime.profiling import graph_trace

# ---------------------------------------------------------------------------
# the recorder


class FakeClock:
    """A device clock whose events are plain millisecond floats."""

    def __init__(self, times: list[float]) -> None:
        self.times = iter(times)
        self.source = "test clock"
        self.resolution_ns = 1

    def record(self, stream: Any = None) -> float:
        return next(self.times)

    def elapsed_ns(self, anchor: float, event: float) -> int:
        return int(round((event - anchor) * 1e6))

    def stream(self, stream: Any) -> Any:
        return stream

    def synchronize(self) -> None:
        return None


def _kernel(name: str) -> Any:
    return SimpleNamespace(compiled_kernel=SimpleNamespace(name=name))


@pytest.fixture(autouse=True)
def _launch_boundary(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stand in for the compiled launcher so the recorder runs without CUDA."""

    from flagmega.runtime.core.prepared import PreparedKernel

    monkeypatch.setattr(PreparedKernel, "launch", lambda self, *arguments, stream=None: None)


def test_the_recorder_times_every_launch_at_its_program_boundary() -> None:
    from flagmega.runtime.core.prepared import PreparedKernel

    # Step 1: anchor 0, attn [1, 3], mlp [4, 5].  Step 2: anchor 10, attn [11, 13].
    clock = FakeClock([0.0, 1.0, 3.0, 4.0, 5.0, 10.0, 11.0, 13.0])
    recorder = graph_trace.GraphTrace(clock)
    with recorder:
        recorder.begin_step()
        PreparedKernel.launch(_kernel("attn"))
        PreparedKernel.launch(_kernel("mlp"))
        recorder.end_step()
        recorder.begin_step()
        PreparedKernel.launch(_kernel("attn"))
        recorder.end_step()

    document = recorder.document(
        artifact={"path": "/artifacts/a", "sha256": "a" * 64},
        device={"model": "NVIDIA GeForce RTX 5090"},
        created_at="2026-01-01T00:00:00Z",
    )

    assert document["schema"] == graph_trace.GRAPH_TRACE_SCHEMA
    assert document["created_at"] == "2026-01-01T00:00:00Z"
    assert document["artifact"] == {"path": "/artifacts/a", "sha256": "a" * 64}
    assert document["device"] == {"model": "NVIDIA GeForce RTX 5090"}
    assert document["step"] == 2
    assert document["steps"] == 2
    # The last step alone is recorded, rebased so its first launch starts at zero.
    assert [(item["name"], item["start_ns"], item["end_ns"]) for item in document["launches"]] == [
        ("attn", 0, 2_000_000)
    ]
    assert document["window_ns"] == [0, 2_000_000]
    assert document["clock"] == {"source": "test clock", "resolution_ns": 1}


def test_launches_outside_a_step_are_passed_through_unrecorded() -> None:
    from flagmega.runtime.core.prepared import PreparedKernel

    clock = FakeClock([0.0, 1.0, 2.0])
    recorder = graph_trace.GraphTrace(clock)
    with recorder:
        PreparedKernel.launch(_kernel("warmup"))  # before any step began
        recorder.begin_step()
        PreparedKernel.launch(_kernel("attn"))
        recorder.end_step()

    document = recorder.document(artifact={"path": "/a", "sha256": "a" * 64}, device={"model": "gpu"},
                                 created_at="now")

    assert [item["name"] for item in document["launches"]] == ["attn"]


def test_the_recorder_refuses_a_step_without_program_work() -> None:
    recorder = graph_trace.GraphTrace(FakeClock([0.0]))
    with recorder:
        recorder.begin_step()
        recorder.end_step()

    with pytest.raises(graph_trace.GraphTraceError, match="launched no program"):
        recorder.document(artifact={"path": "/a", "sha256": "a" * 64}, device={"model": "gpu"},
                          created_at="now")


def test_the_recorder_refuses_a_document_while_a_step_is_open() -> None:
    recorder = graph_trace.GraphTrace(FakeClock([0.0]))
    with recorder:
        recorder.begin_step()
        with pytest.raises(graph_trace.GraphTraceError, match="open"):
            recorder.document(artifact={"path": "/a", "sha256": "a" * 64}, device={"model": "gpu"},
                              created_at="now")
        recorder.end_step()


def test_the_recorder_restores_the_launch_boundary_on_exit() -> None:
    from flagmega.runtime.core.prepared import PreparedKernel

    original = PreparedKernel.launch
    with graph_trace.GraphTrace(FakeClock([])):
        assert PreparedKernel.launch is not original
    assert PreparedKernel.launch is original


# ---------------------------------------------------------------------------
# the pinned evidence and the boundary


def _profile_record(h) -> dict[str, Any]:
    return state_mod.load_state(h.work)["profile"]


def test_recording_a_profile_binds_its_pinned_graph_trace(harness) -> None:
    h = harness()
    h.baseline()
    h.begin()
    h.start()
    h.profile()

    record = _profile_record(h)
    trace_path = Path(record["graph_evidence"])
    assert trace_path.is_file()
    assert trace_path.name == graph_trace.GRAPH_TRACE_FILENAME
    assert trace_path.is_relative_to(h.work / ".local" / "optimize" / "jobs" / record["job"])
    document = json.loads(trace_path.read_text(encoding="utf-8"))
    assert document["schema"] == graph_trace.GRAPH_TRACE_SCHEMA
    assert document["launches"]


def test_a_profile_without_a_trace_cannot_leave_the_profile_stage(harness) -> None:
    h = harness()
    h.baseline()
    h.begin()
    h.start()
    h.profile(graph=False)

    with pytest.raises(EvidenceMissing) as caught:
        h.advance("GRAPH_PLAN")

    (graph,) = [item for item in caught.value.requirements if item.subject == "graph"]
    assert not graph.satisfied
    assert "no pinned graph trace" in graph.gap
    assert "opt profile capture" in graph.remedy
    assert state_mod.load_state(h.work)["stage"] == "PROFILE"

    h.profile()
    h.advance("GRAPH_PLAN")
    assert h.state["stage"] == "GRAPH_PLAN"


def test_a_missing_trace_file_reopens_the_boundary(harness) -> None:
    h = harness()
    h.baseline()
    h.begin()
    h.start()
    h.profile()
    Path(_profile_record(h)["graph_evidence"]).unlink()

    with pytest.raises(EvidenceMissing) as caught:
        h.advance("GRAPH_PLAN")

    (graph,) = [item for item in caught.value.requirements if item.subject == "graph"]
    assert "missing" in graph.gap


def test_recording_refuses_a_graph_trace_that_changed_since_capture(harness) -> None:
    h = harness()
    h.baseline()
    h.begin()
    h.start()

    with pytest.raises(StateError, match="changed since capture"):
        h.profile(graph_sha256="0" * 64)


def test_recording_refuses_a_trace_of_a_different_artifact(harness) -> None:
    h = harness()
    h.baseline()
    h.begin()
    h.start()

    with pytest.raises(StateError, match="different artifact"):
        h.profile(graph_artifact_sha256="b" * 64)


def test_check_advance_names_the_missing_graph_trace(harness, capsys) -> None:
    h = harness()
    h.baseline()
    h.begin()
    h.start()
    h.profile(graph=False)

    code = cli.main(
        ["opt", "check", "--action", "advance", "--payload", '{"to": "GRAPH_PLAN"}',
         "--work-dir", str(h.work), "--json"]
    )
    out = capsys.readouterr().out
    payload = json.loads(out)

    assert code == 1
    assert payload["accepted"] is False
    assert payload["missing"] == ["graph"]
    assert payload["requirements"][0]["gap"]


# ---------------------------------------------------------------------------
# the derived timeline


def _sources(h) -> dict[str, dict[str, Any]]:
    report = figures.collect(h.work)
    return {
        item["name"]: json.loads(Path(item["source"]).read_text(encoding="utf-8"))
        for item in report["figures"]
    }


def test_collect_draws_the_timeline_from_the_pinned_trace(harness) -> None:
    h = harness()
    h.baseline()
    h.begin()
    h.start()
    h.profile(hotspots=("mlp", "attn"))

    source = _sources(h)["graph-trace"]
    record = _profile_record(h)
    trace = json.loads(Path(record["graph_evidence"]).read_text(encoding="utf-8"))

    assert source["kind"] == "timeline"
    assert source["synthetic"] is False
    assert source["unit"] == "ns"
    assert source["scope"] == "whole_model"
    assert source["window_ns"] == trace["window_ns"]
    assert source["invocation"] == f"loop-{record['loop']}-step-{trace['step']}"
    assert source["timebase"]["alignment"] == "validated_common"
    assert [row["status"] for row in source["rows"]] == ["captured", "captured"]
    assert {row["label"].split(" (")[0] for row in source["rows"]} == {"mlp", "attn"}
    assert all(
        interval["start_ns"] <= interval["end_ns"] for row in source["rows"] for interval in row["intervals"]
    )

    # The renderer validates every pin and interval before it draws.
    sources = figures.figures_dir(h.work) / "sources"
    assert renderer.validate(source, sources / "graph-trace.json") is None
    copied = (sources / ".." / "data" / "graph-trace.json").resolve()
    assert copied.read_bytes() == Path(record["graph_evidence"]).read_bytes()
    assert any(pin["path"] == "../data/graph-trace.json" for pin in source["provenance"])
    assert any(item["name"] == "graph-trace" and item["svg"].endswith("graph-trace.svg")
               for item in figures.collect(h.work)["figures"])


def test_collect_draws_no_timeline_without_a_pinned_trace(harness) -> None:
    h = harness()
    h.baseline()

    assert "graph-trace" not in _sources(h)


def test_publish_carries_the_trace_data_file(harness, tmp_path) -> None:
    h = harness()
    h.baseline()
    h.begin()
    h.start()
    h.profile()

    target = tmp_path / "bundle"
    figures.publish(h.work, target)

    copied = target / "data" / "graph-trace.json"
    assert copied.is_file()
    source_path = target / "sources" / "graph-trace.json"
    source = json.loads(source_path.read_text(encoding="utf-8"))
    assert renderer.validate(source, source_path) is None


def test_the_trace_records_the_same_artifact_pin_the_profile_does(harness) -> None:
    h = harness()
    h.baseline()
    h.begin()
    h.start()
    h.profile()

    record = _profile_record(h)
    trace = json.loads(Path(record["graph_evidence"]).read_text(encoding="utf-8"))
    sha = hashlib.sha256((h.work / "artifact" / "artifact.json").read_bytes()).hexdigest()

    assert trace["artifact"] == {"path": str(h.work / "artifact"), "sha256": sha}
