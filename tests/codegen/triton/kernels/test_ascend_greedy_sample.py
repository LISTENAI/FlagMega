# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os

import pytest

from flagmega import cli as flagmega_cli
from flagmega import ir
from flagmega.ir.schemas.execution_mesh import ExecutionMesh


TWO_PHASE = "tir.greedy_sample.ascend_two_phase_greedy_argmax"
LOCAL = "tir.greedy_sample.local_argmax"


def write_greedy_graph(path, vocab, *, batch=1, dtype="float32"):
    class Graph(ir.Module):
        def forward(self):
            logits = self.input("logits", ir.tensor_type(dtype, (batch, vocab)))
            token = ir.F.nn.greedy_sample(
                logits,
                name="sample",
                metadata={
                    "execution_mesh": ExecutionMesh.fixed((1,)).to_data(),
                    "kernel_program_kind": "ordinary",
                },
            )
            self.function("main", (logits,), (token,))

    graph = Graph(dialect="high_level", stage="imported", entry="main").build()
    ir.emit_module(graph, path)


def flagmega(*args):
    argv = [*map(str, args), "--json"]
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = flagmega_cli.main(argv)
    assert rc == 0, (argv, out.getvalue(), err.getvalue())
    return json.loads(out.getvalue())


def compile_greedy(tmp_path, vocab, *, topology="ascend-910c-24aic", batch=1, dtype="float32"):
    graph = tmp_path / "greedy.py"
    write_greedy_graph(graph, vocab, batch=batch, dtype=dtype)
    artifact = tmp_path / "artifact"
    flagmega(
        "compile", "--input", graph, "--output", artifact, "--emit-executable",
        "--target", "ascend-910", "--topology", topology, "--codegen-backend", "triton",
    )
    final = artifact / "ir/final.py"
    flagmega("verify", final, "--expect-stage", "bufferized_tir", "--expect-dialect", "bufferized_tir")
    manifest = flagmega("artifact", "verify", artifact)["artifact"]
    return artifact, manifest


@pytest.mark.parametrize(("vocab", "topology", "workers"), [
    (16, "ascend-910c-24aic", 1),
    (64, "ascend-910c-24aic", 1),
    (128, "ascend-910c-24aic", 1),
    (4096, "ascend-910c-24aic", 1),
    (32000, "ascend-910c-24aic", 8),
    (248320, "ascend-910c-24aic", 48),
    (248320, "ascend-910b-20aic", 40),
])
def test_ascend_greedy_sample_artifact(tmp_path, vocab, topology, workers):
    _, manifest = compile_greedy(tmp_path, vocab, topology=topology)
    selected, = manifest["selections"]
    assert selected["candidate_id"] == (TWO_PHASE if workers > 1 else LOCAL)
    kernels = manifest["codegen"]["kernels"]
    assert [kernel["grid"] for kernel in kernels] == (
        [[workers, 1, 1], [1, 1, 1]] if workers > 1 else [[1, 1, 1]]
    )
    assert all(kernel["program_kind"] == "ordinary" and not kernel["requires_grid_wide_sync"]
               for kernel in kernels)
    if workers > 1:
        assert kernels[0]["entry_symbol"] == kernels[1]["entry_symbol"] + "_partials"
        call, = manifest["codegen"]["runtime_binding"]["call_abi"]["kernel_calls"]
        scratch = {binding["formal"]: binding["buffers"][0]["abi"] for binding in call["workspaces"]}
        assert {name: (abi["dtype"], abi["local_capacity_shape"]) for name, abi in scratch.items()} == {
            "partial_max": ("float32", [1, workers]),
            "partial_index": ("int32", [1, workers]),
        }


@pytest.mark.gpu
@pytest.mark.parametrize(("vocab", "dtype"), [(64, "float32"), (4097, "bfloat16"), (32000, "float32"), (420001, "float32")])
def test_ascend_greedy_sample_lowest_index_under_npu_graph(tmp_path, vocab, dtype):
    if not os.environ.get("ASCEND_RT_VISIBLE_DEVICES"):
        pytest.skip("Ascend device visibility must be set for live tests")
    import torch

    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU is required")
    from flagmega.runtime import load

    device = "npu:0"
    batch = 3
    artifact, _ = compile_greedy(tmp_path, vocab, batch=batch, dtype=dtype)
    logits = torch.full((batch, vocab), -torch.inf, dtype=getattr(torch, dtype))
    logits[0, 3] = logits[0, -1] = -0.25
    logits[1, 0] = torch.inf
    logits[1, 5] = logits[1, -1] = torch.nan
    expected = torch.tensor([3, 5, 0], dtype=torch.int32)
    assert torch.equal(logits.argmax(dim=-1).to(torch.int32), expected)
    device_logits = logits.to(device)
    with load(artifact, device=device) as runtime:
        output = runtime.create_outputs()
        runtime.prepare(device_logits, output=output)
        runtime.run_into(output, device_logits)
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            runtime.run_into(output, device_logits)
        graph.replay()
        actual = output.cpu()
        assert actual.dtype == torch.int32 and torch.equal(actual, expected)
