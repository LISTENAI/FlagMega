# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import ast
import json
import os
from pathlib import Path

import pytest


@pytest.fixture
def benchmark(monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("gguf")
    directory = (
        Path(__file__).resolve().parents[2]
        / "examples/04-qwen4-35b-a3b/ascend-910-q4_0/benchmark/kernels"
    )
    monkeypatch.syspath_prepend(str(directory))
    import bench_s2_g004_unit4_gdn_staging

    return bench_s2_g004_unit4_gdn_staging


@pytest.fixture
def npu():
    if not os.environ.get("ASCEND_RT_VISIBLE_DEVICES"):
        pytest.skip("requires a leased Ascend device")
    pytest.importorskip("torch_npu")
    import torch

    return torch


def test_host_lookup_eager_shards_bit_exact(benchmark, tmp_path):
    import torch
    from flagmega.runtime.memory.host_staging import ArtifactHostLookupTable
    from flagmega.errors import RuntimeContractError

    paths, descriptor, values = benchmark.table_fixture(tmp_path)
    table = ArtifactHostLookupTable(paths, descriptor, eos=0, heads_per_ngram=8)
    try:
        for path in paths:
            path.unlink()
        for token, context in [(0, [0, 1]), (2, [1, 0]), (256, [17, 11]), (1, [0, 0])]:
            expected = values[_rows(descriptor, token, context)]
            out = bytearray(expected.numel() * expected.element_size())
            table.gather_into(token, context, out)
            assert out == expected.numpy().tobytes()
            assert torch.equal(table.gather(token, context), expected)
    finally:
        table.close()
    # A source which disappears or cannot be opened still reports the normal
    # runtime contract error at gather time.
    missing = ArtifactHostLookupTable(paths, descriptor, eos=0, heads_per_ngram=8)
    try:
        with pytest.raises(RuntimeContractError, match="Cannot read host staging row"):
            missing.gather(2, [1, 0])
    finally:
        missing.close()


def _rows(descriptor, token, context):
    mixed = (token * descriptor["multipliers"][0]) & ((1 << 64) - 1)
    result = []
    previous_tokens = list(reversed(context))
    if 0 in previous_tokens:
        eos_index = previous_tokens.index(0)
        previous_tokens[eos_index:] = [0] * (len(previous_tokens) - eos_index)
    for order, previous in enumerate(previous_tokens, 1):
        mixed ^= (previous * descriptor["multipliers"][order]) & ((1 << 64) - 1)
        signed = mixed if mixed < 1 << 63 else mixed - (1 << 64)
        for head in range(8 * (order - 1), 8 * order):
            result.append(signed % descriptor["sizes"][head] + descriptor["offsets"][head])
    return result


def test_ascend_gdn_split_geometry():
    from flagmega.codegen.triton.implementation import ascend_gdn_v_split_geometry

    assert ascend_gdn_v_split_geometry(32, 128, 48) == (3, 40, 1, 64)
    assert ascend_gdn_v_split_geometry(24, 96, 48) == (2, 48, 0, 64)
    assert ascend_gdn_v_split_geometry(32, 128, 40) is None
    assert ascend_gdn_v_split_geometry(48, 128, 48) is None


@pytest.mark.full_model
@pytest.mark.parametrize(("tokens", "candidate", "grids"), [
    (1, None, [32]),
    (1, "tir.gdn_recurrent.ascend_split_v_prepare", [32, 48, 32]),
    (3, None, [32]),
])
def test_ascend_c220_gdn_programs(benchmark, tmp_path, capsys, tokens, candidate, grids):
    from flagmega.cli import main

    workload = tmp_path / "workload"
    benchmark.make_workload(workload, tokens=tokens)
    selections = (("tir.recurrent", candidate),) if candidate else ()
    artifact = benchmark.compile_artifact(workload, tmp_path / "gdn", selections=selections)
    launches = json.loads((artifact / "artifact.json").read_text())["codegen"]["kernels"]
    recurrent = [launch for launch in launches if launch["calls"] == ["recurrent"]]
    assert [launch["grid"] for launch in recurrent] == [[grid, 1, 1] for grid in grids]
    assert all(launch["requires_grid_wide_sync"] is False for launch in recurrent)
    sources = [(artifact / "program_sources" / f"{launch['entry_symbol']}.py").read_text()
               for launch in recurrent]
    for source in sources:
        ast.parse(source)
        assert "sync_block_all" not in source and "volatile=True" not in source
    assert ("packed_rows = tl.load" in sources[0]) == (tokens == 1)
    assert main(["analyze", "--artifact", str(artifact), "--json"]) == 0
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["analysis"]["findings"] == []


@pytest.mark.gpu
@pytest.mark.parametrize("candidate", [None, "tir.gdn_recurrent.ascend_split_v_prepare"])
def test_ascend_c220_gdn_convolution_and_recurrence(benchmark, npu, tmp_path, candidate):
    workload = tmp_path / "workload"
    benchmark.make_workload(workload)
    selections = (("tir.recurrent", candidate),) if candidate else ()
    artifact = benchmark.compile_artifact(workload, tmp_path / "gdn", selections=selections)
    errors = benchmark.graph_worker(workload, artifact, check=True)
    assert set(errors) == {"conv_output", "recurrent_output", "state_convolution", "state_recurrent"}
    assert max(errors.values()) <= 5e-4


@pytest.mark.gpu
def test_host_staged_npu_graph_ping_pong_and_replay(benchmark, npu, tmp_path, monkeypatch):
    torch = npu
    for key in ("FLAGMEGA_DISABLE_CUDA_GRAPH", "FLAGMEGA_DISABLE_DEVICE_GRAPH"):
        monkeypatch.delenv(key, raising=False)
    runtime, table, values = benchmark.host_workload(tmp_path)
    state = runtime.create_state()
    logits, out = runtime.create_outputs()
    input_ids = torch.empty_like(out)
    gather_into = table.gather_into
    buffers = []

    def gather(token, context, buffer):
        buffers.append(buffer)
        gather_into(token, context, buffer)

    table.gather_into = gather
    try:
        context, history = [0, 0], 0
        for i, token in enumerate((1, 8, 0, 200, 10, 43)):
            input_ids.fill_(token)
            # Move the caller across streams and check graph hits with changing
            # external output addresses and both history bindings.
            out = torch.empty_like(out)
            caller = torch.npu.current_stream()
            stream = torch.npu.Stream()
            stream.wait_stream(caller)
            with torch.npu.stream(stream):
                runtime.run_into(logits, out, input_ids, state)
                history += token + int(values[_rows(table._descriptor, token, context)[0], 0])
                assert out.item() == history % 257
                assert logits.item() == history
            caller.wait_stream(stream)
            context = [context[-1], token]
            assert state.context == context
            assert state.length == i + 1
            # Each history binding runs eagerly once before graph capture.
            assert len(runtime._cuda_graphs) == min(max(i - 1, 0), 2)
        assert buffers[0] is not buffers[1]
        assert all(buffer is buffers[i % 2] for i, buffer in enumerate(buffers))
    finally:
        runtime._clear_cuda_graphs()
        table.close()
