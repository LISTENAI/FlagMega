# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import sys
from collections import OrderedDict
from contextlib import contextmanager, nullcontext
from itertools import cycle
from types import SimpleNamespace

import pytest

from flagmega.runtime.profiling import graph_trace
from flagmega.runtime.memory import host_staging
from flagmega.runtime.hal.nvidia.launch import compilation_options


def test_ascend_launch_options_omit_ptx_options():
    contract = SimpleNamespace(compute_num_warps=4, resident_blocks_per_sm=2)
    assert "ptx_options" not in compilation_options(contract, "ascend-910")


def test_device_backend_loads_torch_npu_before_parsing_device(monkeypatch):
    from flagmega.runtime.core import device_backend as _device_backend

    torch = SimpleNamespace()
    npu = SimpleNamespace()

    def device(value):
        assert torch.npu is npu
        return SimpleNamespace(type=value.partition(":")[0])

    def load(name):
        assert name == "torch_npu"
        torch.npu = npu

    torch.device = device
    monkeypatch.setattr(_device_backend.importlib, "import_module", load)
    assert _device_backend.device_namespace(torch, "npu:0") is npu
    assert _device_backend.stream_handle(SimpleNamespace(npu_stream=13)) == 13


def test_npu_event_clock_uses_selected_device_and_external_stream():
    calls = []
    event = SimpleNamespace(
        record=lambda stream: calls.append(("record", stream)),
        elapsed_time=lambda end: 0.002,
    )
    npu = SimpleNamespace(
        get_device_properties=lambda device: SimpleNamespace(name="Ascend910_9382"),
        Event=lambda *, enable_timing: event,
        ExternalStream=lambda ptr, *, device: (ptr, device),
        current_stream=lambda device: SimpleNamespace(npu_stream=17),
        synchronize=lambda device: calls.append(("sync", device)),
    )
    torch = SimpleNamespace(npu=npu, device=lambda name: SimpleNamespace(type="npu"))
    clock = graph_trace.TorchEventClock(torch, "npu:1")
    assert clock.source == "NPU events on Ascend910_9382"
    assert clock.resolution_ns == 1
    assert clock.elapsed_ns(event, clock.record(13)) == 2000
    clock.synchronize()
    assert calls == [("record", (13, "npu:1")), ("sync", "npu:1")]


def test_npu_event_clock_calibrates_once_per_model_and_versions(monkeypatch):
    name, cann, quantum = "AscendTest", "9.0.1", 32
    probes = []
    timestamp = 0

    class Event:
        def __init__(self, *, enable_timing):
            assert enable_timing

        def record(self, stream):
            nonlocal timestamp
            self.timestamp = timestamp
            timestamp += next(stream.intervals) * quantum

        def elapsed_time(self, end):
            return (end.timestamp - self.timestamp) / 1_000_000

    def make_stream(*, device):
        return SimpleNamespace(
            record_event=lambda: None,
            intervals=cycle((0, 2, 3)),
            synchronize=lambda: probes.append(device),
        )

    npu = SimpleNamespace(
        get_device_properties=lambda device: SimpleNamespace(name=name),
        utils=SimpleNamespace(get_cann_version=lambda: cann),
        Event=Event,
        Stream=make_stream,
    )
    extension = SimpleNamespace(npu=npu, __version__="2.9.0")
    monkeypatch.setitem(sys.modules, "torch_npu", extension)
    torch = SimpleNamespace(npu=npu)

    assert graph_trace.TorchEventClock(torch, "npu:1").resolution_ns == 32
    assert graph_trace.TorchEventClock(torch, "npu:0").resolution_ns == 32
    cann, quantum = "9.1.0", 25
    assert graph_trace.TorchEventClock(torch, "npu:0").resolution_ns == 25
    name, quantum = "AscendTest2", 40
    assert graph_trace.TorchEventClock(torch, "npu:0").resolution_ns == 40
    extension.__version__, quantum = "2.10.0", 16
    assert graph_trace.TorchEventClock(torch, "npu:0").resolution_ns == 16
    assert probes == ["npu:1", "npu:0", "npu:0", "npu:0"]


@pytest.mark.parametrize("mode", ["capture", "capture_error", "FLAGMEGA_DISABLE_DEVICE_GRAPH", "FLAGMEGA_DISABLE_CUDA_GRAPH"])
def test_host_staging_npu_graph_or_eager(monkeypatch, mode):
    for key in ("FLAGMEGA_DISABLE_DEVICE_GRAPH", "FLAGMEGA_DISABLE_CUDA_GRAPH"):
        monkeypatch.delenv(key, raising=False)
    if mode.startswith("FLAGMEGA_"):
        monkeypatch.setenv(mode, "1")
    calls = []
    stream = SimpleNamespace(npu_stream=13, wait_stream=lambda other: None, synchronize=lambda: None)

    @contextmanager
    def graph(graph, *, stream):
        calls.append("capture")
        if mode == "capture_error":
            raise RuntimeError("ACL stream capture unsupported operation")
        yield

    @contextmanager
    def stream_context(stream):
        yield

    npu = SimpleNamespace(
        is_current_stream_capturing=lambda: False,
        device=lambda device: nullcontext(),
        Stream=lambda *, device: stream,
        current_stream=lambda *, device: stream,
        stream=stream_context,
        NPUGraph=lambda: SimpleNamespace(replay=lambda: calls.append("replay")),
        graph=graph,
    )
    torch = SimpleNamespace(npu=npu, device=lambda name: SimpleNamespace(type="npu"))
    monkeypatch.setattr(host_staging, "_torch", lambda: torch)

    runtime = object.__new__(host_staging.GeneratedHostStagedDecodeModule)
    runtime._device = "npu:0"
    runtime._graph_compatible = True
    runtime._program_dag = None
    runtime._needs_device_dptr = False
    runtime._graph_stream = None
    runtime._cuda_graphs = OrderedDict()
    runtime._seen_cuda_graph_keys = OrderedDict()
    runtime._require_prepared = lambda: None
    runtime._validate_step = lambda *args: 7
    runtime._stage_rows = lambda *args: None
    runtime._copy_rows = lambda *args: None
    runtime._binding_values = lambda *args: ()
    runtime._reference_tensors = lambda *args: ()
    runtime._launch_bound_eager = lambda values, stream=None: calls.append(stream)

    tensor = SimpleNamespace(data_ptr=lambda: 1, copy_=lambda *args, **kwargs: None)
    state = SimpleNamespace(
        history=(), next_history=(), graph_input_ids=tensor, graph_next_token=tensor,
        context=[0], length=0,
    )
    runtime.run_into(tensor, tensor, tensor, state)
    assert calls == [None]
    assert state.length == 1

    runtime.run_into(tensor, tensor, tensor, state)
    if mode == "capture_error":
        assert calls == [None, "capture", None]
        assert not runtime._can_use_cuda_graph()
    elif mode == "capture":
        assert calls == [None, "capture", 13, "replay"]
    else:
        assert calls == [None, None]
    assert state.length == 2
    assert state.context == [7]



def test_ascend_compiled_metadata_does_not_require_gpu_resource_fields():
    from flagmega.errors import RuntimeContractError
    from flagmega.runtime.core.module import _resource_contract
    from flagmega.runtime.core.prepared import prepare_compiled_kernel

    target = SimpleNamespace(backend="npu")
    metadata = SimpleNamespace(target=target, num_warps=None, shared=None, required_ub_bits=96)
    compiled = SimpleNamespace(name="vector_kernel", metadata=metadata, run=object())
    contract = _resource_contract({"num_warps": 32}, "ascend-910")
    prepared = prepare_compiled_kernel(compiled, (), (), grid=(1,), contract=contract)
    assert prepared.resource_report["required_ub_bytes"] == 12
    target.backend = "cuda"
    with pytest.raises(RuntimeContractError, match="requires an NPU kernel"):
        prepare_compiled_kernel(compiled, (), (), grid=(1,), contract=contract)


@pytest.mark.parametrize("barrier", [None, "", "{malformed", '{"schema":"tle.flags32/v1","domain":[1],"grid":[1,1,1]}'])
def test_ascend_rejects_gpu_barrier_metadata_without_cooperative_flag(barrier):
    from flagmega.errors import RuntimeContractError
    from flagmega.runtime.core.module import _resource_contract
    from flagmega.runtime.core.prepared import prepare_compiled_kernel

    metadata = SimpleNamespace(
        target=SimpleNamespace(backend="npu"), tle_flags_launch_contract=barrier,
    )
    compiled = SimpleNamespace(metadata=metadata, run=object())
    contract = _resource_contract({"num_warps": 4}, "ascend-910")
    with pytest.raises(RuntimeContractError, match="tle_flags_launch_contract"):
        prepare_compiled_kernel(compiled, (), (), grid=(1,), contract=contract)


def test_artifact_run_resolves_npu_local_rank(monkeypatch):
    from flagmega.cli import _artifact_run_device
    from flagmega.errors import RuntimeContractError

    torch = SimpleNamespace(npu=SimpleNamespace(device_count=lambda: 2))
    monkeypatch.setenv("RANK", "3")
    monkeypatch.setenv("LOCAL_RANK", "1")
    assert _artifact_run_device("npu:0", torch) == "npu:1"
    monkeypatch.setenv("LOCAL_RANK", "2")
    assert _artifact_run_device("npu:1", torch) == "npu:1"
    with pytest.raises(RuntimeContractError, match="outside the visible NPU device range"):
        _artifact_run_device("npu:0", torch)


def test_stream_resolution_handles_torch_npu_without_external_stream():
    from flagmega.errors import RuntimeContractError
    from flagmega.runtime.core.device_backend import torch_stream

    current = SimpleNamespace(npu_stream=17, record_event=object())
    default = SimpleNamespace(npu_stream=19, record_event=object())
    namespace = SimpleNamespace(
        current_stream=lambda device: current,
        default_stream=lambda device: default,
    )
    assert torch_stream(namespace, "npu:0", 17) is current
    assert torch_stream(namespace, "npu:0", 19) is default
    assert torch_stream(namespace, "npu:0", current) is current
    with pytest.raises(RuntimeContractError, match="cannot wrap an external stream handle"):
        torch_stream(namespace, "npu:0", 23)


def test_ascend_uses_single_stage_without_explicit_pipeline():
    contract = SimpleNamespace(compute_num_warps=4)
    assert compilation_options(contract, "ascend-910")["num_stages"] == 1
    assert compilation_options(contract, "ascend-910", num_stages=3)["num_stages"] == 3


@pytest.mark.parametrize("explicit", [{}, {"num_stages": 3}])
def test_ascend_direct_jit_prepare_preserves_pipeline_override(explicit):
    from flagmega.runtime.core.module import _resource_contract
    from flagmega.runtime.core.prepared import prepare_jit_kernel

    calls = []
    compiled = SimpleNamespace(metadata=SimpleNamespace(target=SimpleNamespace(backend="npu")), run=object())

    def warmup(*args, **options):
        calls.append(options)
        return compiled

    kernel = SimpleNamespace(run=warmup)
    contract = _resource_contract({"num_warps": 4}, "ascend-910")
    prepare_jit_kernel(kernel, (), (), grid=(1,), contract=contract, **explicit)
    assert calls[0]["num_stages"] == explicit.get("num_stages", 1)
