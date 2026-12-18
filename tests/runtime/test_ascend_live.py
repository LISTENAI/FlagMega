# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Live runtime checks on an explicitly leased Ascend device."""

import os

import pytest


pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
        reason="requires a visible Ascend device",
    ),
]


def test_ascend_triton_graph():
    import torch
    import torch_npu  # noqa: F401
    import triton
    import triton.language as tl

    @triton.jit
    def increment(x, y, block: tl.constexpr):
        offsets = tl.program_id(0) * block + tl.arange(0, block)
        tl.store(y + offsets, tl.load(x + offsets) + 1)

    from flagmega.runtime.profiling.graph_trace import TorchEventClock

    device = "npu:0"
    x = torch.arange(1024, device=device, dtype=torch.float32)
    y = torch.empty_like(x)
    compiled = increment[(4,)](x, y, 256)
    torch.npu.synchronize(device)
    eager = y.cpu()

    graph = torch.npu.NPUGraph()
    stream = torch.npu.Stream(device=device)
    with torch.npu.graph(graph, stream=stream):
        increment[(4,)](x, y, 256)
    x.add_(2)
    stream.wait_stream(torch.npu.current_stream(device))
    clock = TorchEventClock(torch, device)
    with torch.npu.stream(stream):
        start = clock.record(stream.npu_stream)
        graph.replay()
    end = clock.record(stream)
    clock.synchronize()
    assert clock.elapsed_ns(start, end) > 0
    assert torch.equal(y.cpu(), eager + 2)
    print("Triton graph metadata:", compiled.metadata.target,
          "mix_mode:", compiled.metadata.mix_mode, "shared:", compiled.metadata.shared,
          "n_regs:", getattr(compiled, "n_regs", None), "n_spills:", getattr(compiled, "n_spills", None))


def test_ascend_event_clock_resolution():
    from math import gcd

    import torch
    import torch_npu  # noqa: F401

    from flagmega.runtime.profiling.graph_trace import TorchEventClock

    device = "npu:0"
    clock = TorchEventClock(torch, device)
    stream = torch.npu.Stream(device=device)
    events = [clock.record(stream) for _ in range(257)]
    clock.synchronize()
    durations = [clock.elapsed_ns(start, end) for start, end in zip(events, events[1:])]
    positive = [duration for duration in durations if duration > 0]
    assert positive
    quantum = gcd(*positive)
    print(f"NPU event clock ({device}): {len(positive)} positive intervals, "
          f"shortest {min(positive)} ns, measured quantum {quantum} ns")
    assert quantum == clock.resolution_ns


@pytest.fixture
def ascend_workload():
    import torch
    import torch_npu  # noqa: F401
    import triton
    import triton.language as tl

    from flagmega.runtime.core.module import _resource_contract, _validate_artifact_device
    from flagmega.runtime.hal.nvidia.launch import compilation_options
    from flagmega.runtime.core.prepared import prepare_jit_kernel

    @triton.jit
    def add_rows(x, row, y, block: tl.constexpr):
        offsets = tl.program_id(0) * block + tl.arange(0, block)
        tl.store(y + offsets, tl.load(x + offsets) + tl.load(row + offsets % block))

    @triton.jit
    def double_rows(x, y, block: tl.constexpr):
        offsets = tl.program_id(0) * block + tl.arange(0, block)
        tl.store(y + offsets, tl.load(x + offsets) * 2)

    device = "npu:0"
    _validate_artifact_device(torch, device, "ascend-910")
    block = 4096
    grid = (1024,)
    x = torch.full((grid[0] * block,), 2, device=device, dtype=torch.float32)
    y, temp = torch.empty_like(x), torch.empty_like(x)
    row = torch.ones(block, device=device, dtype=torch.float32)
    contract = _resource_contract({"num_warps": 4}, "ascend-910", device=device)
    options = compilation_options(contract, "ascend-910")
    add = prepare_jit_kernel(
        add_rows, (x, row, temp, block), (0, 1, 2), grid=grid, contract=contract,
        allocation_device=device, **options,
    )
    double = prepare_jit_kernel(
        double_rows, (temp, y, block), (0, 1), grid=grid, contract=contract,
        allocation_device=device, **options,
    )
    return torch, device, x, row, temp, y, add, double


def test_ascend_host_staging_graph(ascend_workload, monkeypatch):
    from collections import OrderedDict
    from types import SimpleNamespace

    from flagmega.runtime.memory.host_staging import GeneratedHostStagedDecodeModule

    torch, device, x, row, temp, y, add, double = ascend_workload
    runtime = object.__new__(GeneratedHostStagedDecodeModule)
    runtime._device = device
    runtime._staging_device = True
    runtime._staging_cuda = False
    runtime._graph_compatible = True
    runtime._graph_stream = None
    runtime._cuda_graphs = OrderedDict()
    runtime._seen_cuda_graph_keys = OrderedDict()
    runtime._program_dag = None
    runtime._needs_device_dptr = False
    runtime._require_prepared = lambda: None
    runtime._validate_step = lambda *args: int(x[0].item())
    runtime._reference_tensors = lambda state: (row,)
    runtime._binding_values = lambda x, state, y, next_token: (x, y, next_token)

    pinned = torch.empty(row.shape, dtype=row.dtype, pin_memory=True)

    def gather_into(token, context, buffer):
        pinned.fill_(token + 2)

    runtime._staged_rows = runtime._tables = ((SimpleNamespace(gather_into=gather_into), {}),)

    def launch(values, stream=None):
        src, output, token_output = values
        add.launch(src, row, temp, stream=stream)
        double.launch(temp, output, stream=stream)
        token_output.copy_(output[:1], non_blocking=True)

    runtime._launch_bound_eager = launch
    state = SimpleNamespace(
        history=(), next_history=(), context=[0], length=0,
        graph_input_ids=torch.empty_like(x), graph_next_token=torch.empty_like(y[:1]),
        rows=(row,), pinned_rows=(pinned,), pinned_bytes=(None,),
        staging_complete=torch.npu.Event(),
    )
    token_output = torch.empty_like(y[:1])
    eager = {}
    with monkeypatch.context() as env:
        env.setenv("FLAGMEGA_DISABLE_DEVICE_GRAPH", "1")
        for token in (1, 3):
            x.fill_(token)
            runtime.run_into(y, token_output, x, state)
            eager[token] = (y.cpu(), token_output.cpu())
    for key in ("FLAGMEGA_DISABLE_DEVICE_GRAPH", "FLAGMEGA_DISABLE_CUDA_GRAPH"):
        monkeypatch.delenv(key, raising=False)
    for index, token in enumerate((1, 3, 1)):
        expected_y, expected_token = eager[token]
        x.fill_(token)
        runtime.run_into(y, token_output, x, state)
        assert torch.equal(y.cpu(), expected_y)
        assert torch.equal(token_output.cpu(), expected_token)
        assert torch.all(expected_y == 4 * token + 4).item()
        assert len(runtime._cuda_graphs) == min(index, 1)
    assert len(runtime._cuda_graphs) == 1
    runtime._clear_cuda_graphs()


def test_ascend_profile_and_kernel_trace(ascend_workload, tmp_path, monkeypatch):
    import json
    from contextlib import nullcontext
    from types import SimpleNamespace

    from flagmega.optimize import kernel_trace, profile
    from flagmega.runtime.profiling import graph_trace

    torch, device, x, row, temp, y, add, double = ascend_workload

    class Runner:
        def step(self):
            add.launch(x, row, temp)
            double.launch(temp, y)

        def reset(self):
            pass

        def close(self):
            pass

    backend = profile._TorchBackend(device)
    resolution = graph_trace.TorchEventClock(torch, device).resolution_ns
    runner = Runner()
    runner.step()
    backend.synchronize()
    assert torch.all(y == 6).item()
    monkeypatch.setattr(backend, "runner", lambda *args: runner)

    artifact = tmp_path / "artifact"
    artifact.mkdir()
    (artifact / "artifact.json").write_text(json.dumps({"target": "ascend-910", "status": "executable"}))
    input_path = tmp_path / "input.pt"
    torch.save(x.cpu(), input_path)
    kwargs = {
        "artifact": artifact, "inputs": [input_path], "device": device, "backend": backend,
        "job_id": "ascend-live", "job_dir": tmp_path, "warmup": 5,
    }
    actual = []
    for method in ("native", "events"):
        if method == "events":
            monkeypatch.setattr(
                backend, "profiler", lambda: nullcontext(SimpleNamespace(key_averages=lambda: []))
            )
        document = profile.capture(
            **kwargs, output=tmp_path / method, steps=8, trace=True, dump_ttgir=True,
        )
        normalized = profile.normalize_profile(document)
        assert normalized == document
        print(f"{method} profile:", json.dumps({
            "device": document["device"], "control": document["control"],
            "operators": document["operators"],
        }))
        exported = json.loads((tmp_path / method / profile.TRACE_FILENAME).read_text())
        trace_events = exported if isinstance(exported, list) else exported["traceEvents"]
        device_events = [
            event for event in trace_events
            if event.get("args", {}).get("Task Type", "").startswith("KERNEL_")
            or event.get("cat") == "kernel"
        ]
        assert len(device_events) == (16 if method == "native" else 0)
        actual.append(set(row["name"].split("_", 1)[0] for row in document["operators"]))
        assert len(document["operators"]) == 2
        assert all(row["calls"] == 8 and row["device_ms"] > 0 for row in document["operators"])
        assert document["control"]["overhead_pct"] <= profile.MAX_OVERHEAD_PCT
        assert "ttgir" not in document
        trace = graph_trace.normalize_trace(json.loads((tmp_path / method / "graph-trace.json").read_text()))
        assert trace["clock"]["resolution_ns"] == resolution
        assert [launch["name"] for launch in trace["launches"]] == ["add_rows", "double_rows"]
        assert all(launch["end_ns"] > launch["start_ns"] for launch in trace["launches"])
        print(f"{method} graph:", json.dumps(trace["launches"]))
    assert actual == [{"add", "double"}, {"add", "double"}]
    trace, _ = kernel_trace.capture(**kwargs, kernel="rows", programs=["add_rows", "double_rows"])
    assert kernel_trace.normalize_kernel_trace(trace) == trace
    assert trace["clock"]["resolution_ns"] == resolution
    print("kernel trace:", json.dumps(trace))
