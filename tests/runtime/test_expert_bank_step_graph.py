# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CUDA graph capture for mapped expert-bank invocations."""

from collections import OrderedDict
from threading import RLock
from unittest.mock import Mock, call

import pytest
import torch
import triton
import triton.language as tl
from triton.experimental.tle import language as tle

from flagmega.runtime.backends.triton.runtime import TritonCallGraphRuntime
from flagmega.runtime.core.prepared import PreparedKernel
from flagmega.runtime.core.prepared import ResourceContract, prepare_jit_kernel


def bank_runtime():
    runtime = TritonCallGraphRuntime.__new__(TritonCallGraphRuntime)
    runtime._device = "cuda:0"
    runtime._expert_bank = object()
    runtime._bank_lock = RLock()
    runtime._bank_stream = torch.cuda.Stream(device=runtime._device)
    runtime._bank_gather_schedule = ()
    runtime._step_graph_lock = RLock()
    runtime._step_graphs = OrderedDict()
    runtime._seen_step_graph_keys = OrderedDict()
    runtime._step_graph_compatible = True
    runtime.graph_replay_count = 0
    runtime._program_dag = None
    runtime._runtime_dim_names = {}
    runtime._require_prepared = lambda: None
    runtime._validate_external_arguments = lambda args: None
    return runtime


def test_bank_enqueue_binds_each_invocations_runtime_dimensions():
    runtime = TritonCallGraphRuntime.__new__(TritonCallGraphRuntime)
    runtime._expert_bank = object()
    runtime._prepared = ()
    runtime._require_prepared = lambda: None
    runtime._materialize_dynamic_tensor_descriptors = lambda arguments: ()
    runtime._runtime_dims_for_arguments = lambda arguments: {"tokens": arguments[0].shape[0]}
    runtime._launch_prepared = Mock()

    for length in (32, 128):
        arguments = (torch.zeros(length, dtype=torch.int32),)
        runtime._enqueue_external(arguments, stream=23)
        runtime._launch_prepared.assert_called_once_with(
            arguments, stream=23, dynamic_descriptors=(), runtime_dims={"tokens": length},
        )
        runtime._launch_prepared.reset_mock()


@pytest.mark.parametrize("tokens", [None, 1, 8, 9, 16])
def test_bank_launch_joins_shared_and_gather_streams(tokens):
    runtime = TritonCallGraphRuntime.__new__(TritonCallGraphRuntime)
    trace = Mock()
    compute, gather, shared = trace.compute, trace.gather, trace.shared
    compute.cuda_stream, gather.cuda_stream, shared.cuda_stream = 0, 1, 2
    runtime._program_dag = None
    runtime._bank_stream = compute
    runtime._bank_gather_stream, runtime._bank_shared_stream = gather, shared
    runtime._bank_gather_events = trace.gather_fork, trace.gather_done
    runtime._bank_shared_events = trace.shared_fork, trace.shared_done
    runtime._bank_gather_schedule = (
        (0, False, False), (2, False, False), (1, True, False),
        (0, False, False), (0, False, True), (0, False, False),
    )
    runtime._bank_shared_schedule = (
        (True, False), (False, False), (False, False), (False, False), (False, False), (False, True),
    )
    runtime._prepared = (trace.router, trace.shared_expert, trace.copy, trace.resident, trace.cold, trace.inject)

    runtime._runtime_dim_names = ("tokens",)
    runtime._runtime_grids = (
        lambda dims: ((dims["tokens"] + 7) // 8 * 1536, 1, 1),
        lambda dims: ((dims["tokens"] + 7) // 8 * 32, 1, 1),
        None, None, None, None,
    )
    dims = {"tokens": tokens} if tokens is not None else None
    runtime._launch_prepared(("workspace",), stream=0, runtime_dims=dims)

    args = ("workspace",) if tokens is None else ("workspace", tokens)
    router_grid, shared_grid = ({}, {}) if dims is None else (
        {"grid": runtime._runtime_grids[0](dims)},
        {"grid": runtime._runtime_grids[1](dims)},
    )
    assert trace.mock_calls == [
        call.shared_fork.record(compute), call.shared.wait_event(trace.shared_fork),
        call.router.launch(*args, stream=0, **router_grid), call.shared_expert.launch(*args, stream=2, **shared_grid),
        call.gather_fork.record(compute), call.gather.wait_event(trace.gather_fork),
        call.copy.launch(*args, stream=1), call.resident.launch(*args, stream=0),
        call.gather_done.record(gather), call.compute.wait_event(trace.gather_done),
        call.cold.launch(*args, stream=0),
        call.shared_done.record(shared), call.compute.wait_event(trace.shared_done),
        call.inject.launch(*args, stream=0),
    ]


def test_compact_cold_stream_waits_for_quantization_and_joins_after_down():
    from flagmega.abi.programs.routed_experts import compact_grouped_streams

    trace = Mock()
    runtime = TritonCallGraphRuntime.__new__(TritonCallGraphRuntime)
    compute, gather = trace.compute, trace.gather
    compute.cuda_stream, gather.cuda_stream = 0, 1
    runtime._bank_stream, runtime._bank_gather_stream = compute, gather
    runtime._bank_shared_stream = None
    runtime._bank_shared_schedule = ()
    runtime._bank_gather_events = trace.fork, trace.join
    runtime._bank_gather_input_ready = trace.inputs
    schedule = [compact_grouped_streams({"compact_overlap_cold": True}, phase) for phase in range(10)]
    runtime._bank_gather_schedule = tuple(
        (item.get("stream_index", 0), item.get("fork_gather", False), item.get("join_gather", False))
        for item in schedule
    )
    runtime._bank_gather_input_publishers = {
        index for index, item in enumerate(schedule) if item.get("publish_gather_inputs")
    }
    runtime._prepared = (
        trace.plan, trace.copy, trace.quantize, trace.hot_gate, trace.hot_quantize,
        trace.hot_down, trace.cold_gate, trace.cold_quantize, trace.cold_down, trace.combine,
    )
    runtime._launch_prepared_gather(range(10), (), None)
    assert trace.mock_calls == [
        call.plan.launch(stream=0),
        call.fork.record(compute), call.gather.wait_event(trace.fork), call.copy.launch(stream=1),
        call.quantize.launch(stream=0), call.inputs.record(compute), call.gather.wait_event(trace.inputs),
        call.hot_gate.launch(stream=0), call.hot_quantize.launch(stream=0), call.hot_down.launch(stream=0),
        call.cold_gate.launch(stream=1), call.cold_quantize.launch(stream=1), call.cold_down.launch(stream=1),
        call.join.record(gather), call.compute.wait_event(trace.join), call.combine.launch(stream=0),
    ]


@pytest.mark.parametrize("overlap", [False, True])
def test_cpu_promotion_stream_joins_after_all_layers(overlap):
    trace = Mock()
    runtime = TritonCallGraphRuntime.__new__(TritonCallGraphRuntime)
    runtime._program_dag = None
    runtime._bank_stream, runtime._bank_gather_stream = trace.compute, trace.gather
    trace.compute.cuda_stream, trace.gather.cuda_stream = 0, 1
    runtime._bank_shared_stream = None
    runtime._bank_shared_schedule = ()
    runtime._bank_gather_events = trace.ready, trace.done
    group = ((1, True, False), (1, False, False), (1, False, True)) if overlap else (
        (1, True, False), (0, False, True), (0, False, False),
    )
    runtime._bank_gather_schedule = (*group, *group, (0, False, False))
    runtime._prepared = (None,) * 6 + (trace.final,)
    runtime._small_t_cpu_entries = {
        0: trace.copy0, 1: trace.combine0, 2: None, 3: trace.copy1, 4: trace.combine1, 5: None,
    }

    grids = ((36, 1, 1),) * 6 + (None,)
    runtime._launch_prepared_gather(range(7), (), grids)

    assert trace.mock_calls == [
        call.ready.record(trace.compute), call.gather.wait_event(trace.ready),
        call.copy0.launch(stream=1), call.combine0.launch(stream=0),
        call.ready.record(trace.compute), call.gather.wait_event(trace.ready),
        call.copy1.launch(stream=1), call.combine1.launch(stream=0),
        call.final.launch(stream=0), call.done.record(trace.gather), call.compute.wait_event(trace.done),
    ]

def test_bank_width_captures_reuse_the_runtime_pool(monkeypatch):
    from contextlib import contextmanager

    pool = (4, 2)
    captures = []
    replay = Mock()
    runtime = TritonCallGraphRuntime.__new__(TritonCallGraphRuntime)
    runtime._graph_pool = pool
    runtime._bank_stream = Mock(cuda_stream=5)
    runtime._step_graphs = {}
    runtime._seen_step_graph_keys = OrderedDict()
    runtime._step_graph_enabled = lambda: True
    runtime._bank_graph_key = lambda torch, stream, arguments: arguments
    runtime._materialize_dynamic_tensor_descriptors = lambda arguments: ()
    runtime._enqueue_bank_eager = Mock()
    runtime._enqueue_external = Mock()
    runtime._replay_bank_graph_entry = replay

    @contextmanager
    def graph(instance, **options):
        captures.append(options)
        yield

    monkeypatch.setattr(torch.cuda, "CUDAGraph", Mock())
    monkeypatch.setattr(torch.cuda, "graph", graph)
    for width in (1, 8, 2):
        assert runtime._replay_bank_step_graph((width,))
        assert runtime._replay_bank_step_graph((width,))
    assert captures == [{"stream": runtime._bank_stream, "pool": pool}] * 3
    assert replay.call_count == 3


@pytest.mark.gpu
def test_bank_step_graph_reuses_each_active_token_count():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    runtime = bank_runtime()
    runtime._runtime_dim_names = {"tokens": "tokens"}
    runtime.runtime_binding = {"dim_bounds": {"tokens": [1, 16]}}
    runtime._runtime_dims_for_arguments = lambda args: {"tokens": args[0].numel()}
    runtime._materialize_dynamic_tensor_descriptors = lambda args: ()
    source = torch.arange(16, device=runtime._device, dtype=torch.int32)
    output = torch.empty_like(source)
    runtime._function_offset_affine = ((source[:1], torch.ones_like(source[:1]), "tokens"),)
    runtime._function_offset_last_dims = [None]
    offsets = torch.empty_like(source[:1])
    runtime._function_offset_values = (offsets,)

    def enqueue(args, *, stream=None, dynamic_descriptors=None):
        runtime._sync_function_offset_tables({"tokens": args[0].numel()})
        torch.add(args[0], offsets, out=args[1])

    runtime._enqueue_external = enqueue
    for _ in range(3):
        for size in (1, 8, 16):
            runtime._launch_external((source[:size], output[:size]))
            assert torch.equal(output[:size], source[:size] + size)
    assert len(runtime._step_graphs) == 3
    assert runtime.graph_replay_count == 6
    assert {key[0] for key in runtime._step_graphs} == {(("tokens", size),) for size in (1, 8, 16)}


@pytest.mark.gpu
def test_bank_step_graph_ping_pong_and_eager_overrides(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    runtime = bank_runtime()
    descriptor = torch.tensor([1], device=runtime._device)
    runtime._materialize_dynamic_tensor_descriptors = lambda args: (descriptor,)
    enqueued = []

    def enqueue(args, *, stream=None, dynamic_descriptors=None):
        assert stream == runtime._bank_stream.cuda_stream
        enqueued.append(torch.cuda.is_current_stream_capturing())
        source, destination = args
        torch.add(source, (dynamic_descriptors or (descriptor,))[0], out=destination)

    runtime._enqueue_external = enqueue
    a = torch.zeros_like(descriptor)
    b = torch.empty_like(a)
    for _ in range(3):
        runtime._launch_external((a, b))
        runtime._launch_external((b, a))
    assert a.item() == 6
    assert enqueued == [False, False, True, True]
    assert len(runtime._step_graphs) == 2
    for (stream, _), entry in runtime._step_graphs.items():
        assert stream == runtime._bank_stream.cuda_stream
        assert entry.bindings[-1] is descriptor

    runtime._launch_external((a, b), capture_graph=False)
    with monkeypatch.context() as patch:
        patch.setenv("FLAGMEGA_DISABLE_CUDA_GRAPH", "1")
        runtime._launch_external((b, a))
    with monkeypatch.context() as patch:
        patch.setattr(PreparedKernel, "launch", lambda *args, **kwargs: None)
        runtime._launch_external((a, b))
    assert b.item() == 9
    assert enqueued[-3:] == [False, False, False]

    extra = [torch.empty_like(a) for _ in range(8)]
    for output in extra:
        runtime._launch_external((a, output))
        runtime._launch_external((a, output))
    assert len(runtime._step_graphs) == 8
    assert all(entry.bindings[1] is not a and entry.bindings[1] is not b
               for entry in runtime._step_graphs.values())
    runtime._clear_step_graphs()
    assert not runtime._step_graphs and not runtime._seen_step_graph_keys
    assert extra[-1].item() == 9


@triton.jit
def _cooperative_step(source, destination, workspace, MESH: tl.constexpr):
    pid = tl.program_id(0)
    tl.store(workspace + pid, tl.load(source + pid) + 1)
    tle.distributed_barrier(MESH)
    tl.store(destination + pid, tl.load(workspace + ((pid + 1) % 32)))


@pytest.mark.gpu
def test_bank_step_graph_replays_cooperative_grid():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires NVIDIA SM120")
    runtime = bank_runtime()
    a = torch.arange(32, device=runtime._device, dtype=torch.int32)
    b = torch.empty_like(a)
    workspace = torch.empty_like(a)
    mesh = tle.device_mesh({"block": [("block_y", 4), ("block_x", 8)]})
    kernel = prepare_jit_kernel(
        _cooperative_step, (a, b, workspace, mesh), (0, 1), grid=(32, 1, 1),
        contract=ResourceContract(compute_num_warps=4, resident_blocks_per_sm=1, requires_grid_wide_sync=True),
        launch_cooperative_grid=True, num_warps=4,
    )
    runtime._prepared = (kernel,)
    runtime._materialize_dynamic_tensor_descriptors = lambda args: ()
    assert kernel._global_scratch is not None
    assert runtime._step_graph_kernel_compatible(kernel)
    for _ in range(4):
        runtime._launch_external((a, b))
        runtime._launch_external((b, a))
    assert a.tolist() == [((pid + 8) % 32) + 8 for pid in range(32)]
    assert len(runtime._step_graphs) == 2
    runtime._clear_step_graphs()
