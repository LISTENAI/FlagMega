# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Device timestamps at every program boundary of one decode step.

A graph plan needs a timeline of the programs an artifact actually launches.
CUPTI attribution can be unavailable on a host even though the kernels run
(``CUPTI_ERROR_INVALID_DEVICE`` on a driver/wheel mismatch), so the tool times
each prepared launch with a pair of CUDA events instead: the boundary is the
program's own start and end on its stream, which needs no profiler privilege.

``opt profile capture`` runs one untimed step inside the recorder and pins the
result as ``graph-trace.json`` beside the profile.  The recorder patches
``PreparedKernel.launch``, so a program launched through any artifact path is
recorded where it really runs; a launch outside ``begin_step``/``end_step``
(warmup, preparation) passes through unrecorded.

The module imports nothing from torch or triton: the clock is injected, so the
schema and the recorder are testable on a CPU host.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

GRAPH_TRACE_SCHEMA = "flagmega.graph-trace/v1"
GRAPH_TRACE_FILENAME = "graph-trace.json"


class GraphTraceError(RuntimeError):
    """The recorder cannot produce a trace that means anything."""


class GraphTrace:
    """Time every prepared launch of one step on the injected device clock."""

    def __init__(self, clock: Any) -> None:
        self.clock = clock
        self.steps = 0
        self._original: Any = None
        self._anchor: Any = None
        self._launches: list[tuple[str, Any, Any]] = []
        self._completed: tuple[Any, list[tuple[str, Any, Any]]] | None = None

    # -- the launch boundary ------------------------------------------------

    def __enter__(self) -> "GraphTrace":
        from flagmega.runtime.prepared import PreparedKernel

        self._original = PreparedKernel.launch
        recorder = self
        original = self._original

        def launch(kernel: Any, *arguments: Any, stream: Any = None) -> Any:
            if recorder._anchor is None:
                return original(kernel, *arguments, stream=stream)
            start = recorder.clock.record(stream)
            original(kernel, *arguments, stream=stream)
            end = recorder.clock.record(stream)
            name = str(getattr(getattr(kernel, "compiled_kernel", None), "name", "kernel"))
            recorder._launches.append((name, start, end))
            return None

        PreparedKernel.launch = launch
        return self

    def __exit__(self, *exc: Any) -> bool:
        from flagmega.runtime.prepared import PreparedKernel

        if self._original is not None:
            PreparedKernel.launch = self._original
        return False

    # -- one step -----------------------------------------------------------

    def begin_step(self) -> None:
        if self._anchor is not None:
            raise GraphTraceError("a step is already open; end_step() before beginning another")
        self._anchor = self.clock.record()
        self._launches = []

    def end_step(self) -> None:
        if self._anchor is None:
            raise GraphTraceError("no step is open; begin_step() first")
        self._completed = (self._anchor, self._launches)
        self.steps += 1
        self._anchor = None
        self._launches = []

    # -- the document -------------------------------------------------------

    def document(
        self,
        *,
        artifact: Mapping[str, Any],
        device: Mapping[str, Any],
        created_at: str,
    ) -> dict[str, Any]:
        """The last completed step as a ``flagmega.graph-trace/v1`` document.

        Times are rebased so the earliest program start is zero: the window is
        the step's device span, not an absolute clock reading.
        """

        if self._anchor is not None:
            raise GraphTraceError(
                "a step is still open; call end_step() before reading the trace"
            )
        if self._completed is None:
            raise GraphTraceError("the recorder traced no step; begin_step() runs before end_step()")
        anchor, launches = self._completed
        if not launches:
            raise GraphTraceError(
                "the traced step launched no program; the recorder wraps prepared launches, "
                "so run one step of the executable artifact inside it"
            )
        self.clock.synchronize()
        relative: list[tuple[str, int, int]] = []
        for name, start, end in launches:
            begin = self.clock.elapsed_ns(anchor, start)
            finish = self.clock.elapsed_ns(anchor, end)
            if finish < begin:
                raise GraphTraceError(
                    f"program {name!r} ended before it started; the device clock is not monotonic"
                )
            relative.append((name, begin, finish))
        origin = min(begin for _, begin, _ in relative)
        recorded = [
            {"name": name, "start_ns": begin - origin, "end_ns": finish - origin}
            for name, begin, finish in relative
        ]
        window = [0, max(item["end_ns"] for item in recorded)]
        if window[1] <= 0:
            raise GraphTraceError(
                "the traced step has a zero-length window; the device clock recorded no duration"
            )
        source = str(getattr(self.clock, "source", "") or "").strip()
        if not source:
            raise GraphTraceError("the device clock must name its source")
        resolution = getattr(self.clock, "resolution_ns", None)
        if type(resolution) is not int or resolution <= 0:
            raise GraphTraceError("the device clock must declare a positive integer resolution_ns")
        return {
            "schema": GRAPH_TRACE_SCHEMA,
            "created_at": created_at,
            "artifact": dict(artifact),
            "device": dict(device),
            "step": self.steps,
            "steps": self.steps,
            "clock": {"source": source, "resolution_ns": resolution},
            "window_ns": window,
            "launches": recorded,
        }


class TorchEventClock:
    """CUDA event pairs: device timestamps without a profiler.

    ``cudaEventElapsedTime`` reports with a resolution of roughly 0.5 us, so
    the declared resolution is 500 ns; the document states it instead of
    pretending to nanosecond precision.
    """

    resolution_ns = 500

    def __init__(self, torch: Any, device: Any = None) -> None:
        self.torch = torch
        properties = torch.cuda.get_device_properties(
            torch.cuda.current_device() if device is None else device
        )
        self.source = f"CUDA events on {properties.name}"

    def record(self, stream: Any = None) -> Any:
        event = self.torch.cuda.Event(enable_timing=True)
        event.record(self._stream(stream))
        return event

    def elapsed_ns(self, anchor: Any, event: Any) -> int:
        return int(round(float(anchor.elapsed_time(event)) * 1_000_000.0))

    def synchronize(self) -> None:
        self.torch.cuda.synchronize()

    def _stream(self, stream: Any) -> Any:
        if stream is None:
            return self.torch.cuda.current_stream()
        if hasattr(stream, "record_event"):
            return stream
        return self.torch.cuda.ExternalStream(int(stream))


def normalize_trace(
    document: Any,
    *,
    error_cls: type[Exception] = GraphTraceError,
) -> dict[str, Any]:
    """Validate a ``flagmega.graph-trace/v1`` document and return it canonical.

    Used where a trace is read back — recording the profile and drawing the
    timeline — so a hand-edited file cannot pass for recorded evidence.
    """

    def refuse(condition: bool, message: str) -> None:
        if not condition:
            raise error_cls(message)

    refuse(isinstance(document, Mapping), "graph trace must be an object")
    refuse(
        document.get("schema") == GRAPH_TRACE_SCHEMA,
        f"graph trace schema must be {GRAPH_TRACE_SCHEMA!r}",
    )
    created_at = document.get("created_at")
    refuse(isinstance(created_at, str) and bool(created_at.strip()),
           "graph trace.created_at must be a nonempty string")
    artifact = document.get("artifact")
    refuse(
        isinstance(artifact, Mapping)
        and isinstance(artifact.get("path"), str) and bool(artifact["path"].strip())
        and isinstance(artifact.get("sha256"), str) and len(artifact["sha256"]) == 64,
        "graph trace.artifact must name the profiled artifact path and sha256",
    )
    device = document.get("device")
    refuse(isinstance(device, Mapping), "graph trace.device must be an object")
    step = document.get("step")
    steps = document.get("steps")
    refuse(
        type(step) is int and type(steps) is int and 1 <= step <= steps,
        "graph trace.step must be the recorded step's index within steps",
    )
    clock = document.get("clock")
    refuse(
        isinstance(clock, Mapping)
        and isinstance(clock.get("source"), str) and bool(clock["source"].strip())
        and type(clock.get("resolution_ns")) is int and clock["resolution_ns"] > 0,
        "graph trace.clock must name its source and a positive integer resolution_ns",
    )
    window = document.get("window_ns")
    refuse(
        isinstance(window, list) and len(window) == 2
        and all(type(item) is int for item in window) and 0 <= window[0] < window[1],
        "graph trace.window_ns must be two increasing integer timestamps",
    )
    launches = document.get("launches")
    refuse(
        isinstance(launches, Sequence) and not isinstance(launches, (str, bytes)) and bool(launches),
        "graph trace.launches must be a nonempty list from the recorder",
    )
    for index, item in enumerate(launches):
        refuse(
            isinstance(item, Mapping)
            and isinstance(item.get("name"), str) and bool(item["name"].strip())
            and type(item.get("start_ns")) is int and type(item.get("end_ns")) is int
            and window[0] <= item["start_ns"] <= item["end_ns"] <= window[1],
            f"graph trace.launches[{index}] must name a program with ordered times inside the window",
        )
    return dict(document)
