# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CUDA graph capture for mapped expert-bank invocations."""

from collections import OrderedDict
from threading import RLock
from unittest.mock import Mock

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
    runtime._program_dag = None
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
    for (stream, _), (_, owners, _) in runtime._step_graphs.items():
        assert stream == runtime._bank_stream.cuda_stream
        assert owners[-1] is descriptor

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
    assert all(owners[1] is not a and owners[1] is not b
               for _, owners, _ in runtime._step_graphs.values())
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
