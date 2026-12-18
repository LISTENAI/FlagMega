# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.runtime.test_self_contained_host_staging_and_dag import _artifact_cli, host_staged_artifact


def test_read_next_token_reuses_completed_host_copy_until_input_mutation():
    import torch
    from flagmega.runtime.memory.host_staging import GeneratedHostStagedDecodeModule

    runtime = object.__new__(GeneratedHostStagedDecodeModule)
    runtime._bank_stream = Mock()
    token = torch.tensor([11], dtype=torch.int32)
    state = SimpleNamespace(
        staged_token=(token, token.data_ptr(), token._version), staged_token_value=None,
        pinned_next_token=torch.tensor([17], dtype=torch.int32),
    )
    assert runtime.read_next_token(token, state) == 17
    assert runtime.read_next_token(token, state) == 17
    runtime._bank_stream.synchronize.assert_called_once_with()
    token.fill_(19)
    assert runtime.read_next_token(token, state) == 19
    assert runtime.read_next_token(torch.tensor([23], dtype=torch.int32), state) == 23
    runtime._bank_stream.synchronize.assert_called_once_with()


def test_host_lookup_gathers_into_caller_memory(tmp_path, monkeypatch):
    from flagmega.runtime.memory.host_staging import ArtifactHostLookupTable

    source = tmp_path / "rows"
    source.write_bytes(bytes(range(16)))
    table = ArtifactHostLookupTable(
        (source,), {"shards": [{"source": 0, "offset": 0, "row_end": 4}], "row_bytes": 4,
                    "host_shape": [1, 1], "host_dtype": "float32",
                    "multipliers": [1, 1], "sizes": [4], "offsets": [0]},
        eos=0, heads_per_ngram=1,
    )
    reads = []
    read = table._read

    def record_read(shard, relative, nbytes):
        reads.append(relative)
        return read(shard, relative, nbytes)

    monkeypatch.setattr(table, "_read", record_read)
    data = bytearray(4)
    with memoryview(data) as out:
        table.gather_into(1, (0,), out)
        assert data == bytes(range(4, 8))
        table.gather_into(2, (0,), out)
        assert data == bytes(range(8, 12))
        table.gather_into(1, (0,), out)
        assert data == bytes(range(4, 8))
    assert reads == [4, 8]
    table.close()
    table.close()


@pytest.mark.gpu
def test_host_graph_replays_one_step_and_profiles_kernels(monkeypatch):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (9, 0):
        pytest.skip("CUDA SM90 is required")
    artifact = os.environ.get("FLAGMEGA_TEST_GRAPH_ARTIFACT")
    if artifact is None:
        pytest.skip("Set FLAGMEGA_TEST_GRAPH_ARTIFACT to a host-staged artifact with capture-safe kernels")
    _artifact_cli("artifact", "verify", artifact)
    from flagmega.runtime import load
    from flagmega.runtime.core.prepared import PreparedKernel

    def snapshot(state, logits, token):
        return tuple(t.cpu().clone() for t in (
            logits, token, state.gdn.convolution, state.gdn.recurrent,
            state.paged.seq_lens, state.paged.slot_mapping,
            state.index.seq_lens, state.index.slot_mapping, *state.history,
        ))

    with load(artifact, device="cuda:0") as runtime:
        inputs = [torch.tensor([i], device="cuda:0", dtype=torch.int32) for i in (1, 2, 0, 2)]
        expected = []
        monkeypatch.setenv("FLAGMEGA_DISABLE_CUDA_GRAPH", "1")
        state = runtime.create_state()
        logits, token = runtime.create_outputs()
        runtime.prepare(inputs[0], state, logits=logits, next_token=token)
        for ids in inputs:
            runtime.run_into(logits, token, ids, state)
            expected.append(snapshot(state, logits, token))
        monkeypatch.delenv("FLAGMEGA_DISABLE_CUDA_GRAPH")
        state = runtime.create_state()
        runtime.prepare(inputs[0], state)
        fresh_outputs = [runtime.run(ids, state)[:2] for ids in inputs]
        assert not runtime._cuda_graphs
        for (logits, token), (expected_logits, expected_token, *_) in zip(fresh_outputs, expected, strict=True):
            assert torch.equal(logits.cpu(), expected_logits)
            assert torch.equal(token.cpu(), expected_token)

        for _ in range(2):
            state = runtime.create_state()
            outputs = [runtime.create_outputs() for _ in range(2)]
            runtime.prepare(inputs[0], state, logits=outputs[0][0], next_token=outputs[0][1])
            assert runtime._can_use_cuda_graph()
            for step, ids in enumerate(inputs):
                logits, token = outputs[step % 2]
                runtime.run_into(logits, token, ids, state)
                assert state.length == step + 1
                for actual, ref in zip(snapshot(state, logits, token), expected[step], strict=True):
                    assert torch.equal(actual, ref)
                if step < 2:
                    assert not runtime._cuda_graphs
            assert len(runtime._cuda_graphs) == 2

        state = runtime.create_state()
        runtime.prepare(inputs[0], state, logits=logits, next_token=token)
        for ids in inputs[:2]:
            runtime.run_into(logits, token, ids, state)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as profile:
            runtime.run_into(logits, token, inputs[2], state)
            torch.cuda.synchronize()
        assert any("flagmega_main_program" in event.name for event in profile.events())
        launch = PreparedKernel.launch
        monkeypatch.setattr(PreparedKernel, "launch", lambda self, *a, **k: launch(self, *a, **k))
        assert not runtime._can_use_cuda_graph()


@pytest.mark.gpu
def test_host_graph_bypasses_grid_synchronization(host_staged_artifact):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (9, 0):
        pytest.skip("CUDA SM90 is required")
    from flagmega.runtime import load

    with load(host_staged_artifact[1], device="cuda:0") as runtime:
        state = runtime.create_state()
        ids = torch.zeros(1, dtype=torch.int32, device="cuda:0")
        logits, token = runtime.create_outputs()
        runtime.prepare(ids, state, logits=logits, next_token=token)
        assert any(kernel.contract.requires_grid_wide_sync for kernel in runtime._prepared)
        assert not runtime._can_use_cuda_graph()
        runtime.run_into(logits, token, ids, state)
        assert not runtime._cuda_graphs
        assert state.length == 1
