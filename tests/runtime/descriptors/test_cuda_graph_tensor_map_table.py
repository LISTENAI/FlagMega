# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""A CUDA graph keeps its externally backed device tensor map alive."""

from types import SimpleNamespace
from weakref import ref

import pytest

from flagmega.runtime.programs import call_graph_runtime
from flagmega.runtime import GeneratedTirCallGraphModule
from flagmega.runtime.core import module as runtime_module
from tests.devices import is_nvidia_sm90

from .helpers import table_spec


@pytest.mark.gpu
def test_cuda_graph_replays_external_tensor_map_bindings_on_sm90(monkeypatch):
    import torch
    import triton
    import triton.experimental.tle.language as tle
    import triton.language as tl

    if not is_nvidia_sm90(0):
        pytest.skip("cuda:0 requires NVIDIA SM90")

    @triton.jit
    def read_weight(weight, output, table):
        tile = tle.gpu.alloc([8, 8], dtype=tl.float16, scope=tle.gpu.smem)
        tle.gpu.tensor_map_fenceproxy_acquire(table)
        descriptor = tle.gpu.reinterpret_tensor_map(table, tile)
        tle.gpu.copy(descriptor, tile, [8, 8], [0, 0])
        rows = tl.arange(0, 8)[:, None]
        cols = tl.arange(0, 8)[None, :]
        values = tl.load(tle.gpu.local_ptr(tile, (rows, cols), [8, 8]))
        tl.store(output + rows * 8 + cols, values)

    @triton.jit
    def bump_output(weight, output, table):
        offsets = tl.arange(0, 64)
        tl.store(output + offsets, tl.load(output + offsets) + 1)

    monkeypatch.setattr(call_graph_runtime, "verify_buffer_plan", lambda _: object())
    monkeypatch.delenv("FLAGMEGA_DISABLE_CUDA_GRAPH", raising=False)
    spec = table_spec(
        source="weight", dtype="float16", block_shape=(8, 8),
        entries=({"offset_bytes": 0, "shape": (8, 8), "strides": (8, 1), "source_shape_axes": ((), ())},),
    )
    names = ("weight", "output")
    runtime = GeneratedTirCallGraphModule(
        artifact=None,
        manifest={"target": "nvidia-sm90", "codegen": {
            "runtime_binding": {
                "arguments": tuple({"name": name, "buffer": name} for name in names),
                "pools": (),
                "signature": names,
            },
            "host_tensor_descriptor_specs": (spec,),
            "signature_arguments": (*names, spec["name"]),
            "symbol": "read_weight",
            "dynamic_argument_indices": (0, 1, 2),
            "num_warps": 4,
            "kernels": ({"dynamic_argument_indices": (0, 1, 2), "grid": (1, 1, 1)},) * 2,
        }},
        ir_module=SimpleNamespace(metadata={}),
        kernel=(read_weight, bump_output),
    )
    runtime._mark_loaded("cuda:0")
    original = runtime._tensor_descriptors._materialize_table
    tables = {}

    def track_table(slot, storage, spec, sources):
        assert not torch.cuda.is_current_stream_capturing(), "Tensor map materialization ran inside CUDA capture"
        table = original(slot, storage, spec, sources)
        tables[storage.data_ptr()] = ref(table)
        return table

    monkeypatch.setattr(runtime._tensor_descriptors, "_materialize_table", track_table)
    a = torch.arange(64, device="cuda:0", dtype=torch.float16).reshape(8, 8)
    b = a + 16
    output = torch.empty_like(a)
    runtime.prepare(a, output)
    assert runtime._step_graph_compatible
    try:
        # Both bindings run eagerly first. Capturing A after B then forces
        # a cache miss, and capturing B replaces the cache's reference to A.
        for weight in (a, b, a, b):
            runtime.run_into(weight, output)
            torch.testing.assert_close(output, weight + 1, rtol=0, atol=0)
        assert len(runtime._step_graphs) == 2
        assert tables[a.data_ptr()]() is not None
        graphs = {id(graph) for graph, _, _ in runtime._step_graphs.values()}
        a.add_(8)
        runtime.run_into(a, output)
        torch.testing.assert_close(output, a + 1, rtol=0, atol=0)
        assert {id(graph) for graph, _, _ in runtime._step_graphs.values()} == graphs
    finally:
        runtime.close()
