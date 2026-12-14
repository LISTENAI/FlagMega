# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Collective and single-owner argmax with torch.argmax as the oracle."""

from contextlib import closing
import json

import pytest

from flagmega import ir as fm
from flagmega.artifacts import load_artifact, write_artifact
from flagmega.compiler import Compiler
from flagmega.runtime import load
from tests.codegen.triton.ttgir_checks import assert_no_layout_changes
from tests.devices import is_nvidia_sm90
from .test_phase_boundaries import compile_single_owner_argmax


@pytest.mark.parametrize("hierarchy,policy,vocab,batch,batch_policy", [
    ((2, 4), fm.SBP.broadcast(), 37, 1, fm.SBP.broadcast()),
    ((2, 4), fm.SBP.split_contiguous((0, 1), 8), 64, 1, fm.SBP.broadcast()),
    ((2, 4), fm.SBP.split_block_cyclic((0, 1), 3), 37, 1, fm.SBP.broadcast()),
    ((2, 2, 2), fm.SBP.split_block_cyclic((0, 2), 4), 3, 1, fm.SBP.broadcast()),
    ((2, 4), fm.SBP.split_block_cyclic((0, 1), 8), 8195, 1, fm.SBP.broadcast()),
    ((2, 4), fm.SBP.split_block_cyclic((0, 1), 3), 37, 3, fm.SBP.broadcast()),
    ((2, 4), fm.SBP.split_contiguous((1, ), 8), 32, 4, fm.SBP.split_contiguous((0, ), 2)),
    ((2, 2, 2), fm.SBP.split_block_cyclic((0, 2), 3), 37, 3, fm.SBP.split_block_cyclic((1, ), 2)),
])
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.gpu
def test_argmax_partition_tail_ties_infinities_and_nan(tmp_path, hierarchy, policy, vocab, batch, batch_policy, dtype):
    torch = pytest.importorskip("torch")
    if not is_nvidia_sm90():
        pytest.skip("SM90 CUDA is required by the current executable target")
    placement = fm.Placement(hierarchy, "abc"[:len(hierarchy)], "b" * len(hierarchy))
    logical = fm.tensor_type(dtype, (batch, vocab))
    distributed = fm.DistributedType(logical, (batch_policy, policy), placement)

    class Graph(fm.Module):

        def forward(self):
            value = self.input("logits", logical)
            local = fm.F.distributed.force_boxing(value, distributed)
            token = fm.F.nn.greedy_sample(local, name="sample")
            self.function("main", (value, ), (fm.F.distributed.force_boxing(token, fm.tensor_type("int32",
                                                                                                  (batch, ))), ))

    module = Compiler().compile(
        Graph(
            dialect="distributed",
            stage="frozen_constants",
            entry="main",
            metadata={"auto_distribution": {"placement": placement.to_data()}},
        ).build()).module
    artifact = write_artifact(module, tmp_path / "argmax", target="nvidia-sm90", emit_executable=True)
    runtime = load(artifact, device="cuda:0")
    value = torch.empty((batch, vocab), dtype=getattr(torch, dtype), device="cuda")
    output = runtime.create_outputs()
    runtime.prepare(value, output=output)
    cases = [
        torch.arange(batch * vocab, device="cuda").remainder(11).to(value.dtype).reshape_as(value),
        torch.full_like(value, -float("inf")),
        torch.full_like(value, float("inf")),
        torch.full_like(value, float("nan")),
    ]
    for special in [17., float("inf"), float("nan")]:
        sample = torch.zeros_like(value)
        for row in range(batch):
            sample[row, [row % vocab, vocab - 1]] = special
        cases.append(sample)
    for sample in cases:
        value.copy_(sample)
        output.fill_(-9)
        runtime.run_into(output, value)
        torch.cuda.synchronize()
        torch.testing.assert_close(output, value.argmax(-1).int(), rtol=0, atol=0)


@pytest.mark.parametrize("batch,dtype", [(1, "float32"), (1, "bfloat16"), (3, "float32")])
@pytest.mark.gpu
def test_phased_argmax_tail_ties_infinities_and_nan(tmp_path, batch, dtype):
    torch = pytest.importorskip("torch")
    if not is_nvidia_sm90():
        pytest.skip("SM90 CUDA is required by the current executable target")

    shape = (batch, 248320)
    module = compile_single_owner_argmax(shape, dtype)
    artifact = write_artifact(module, tmp_path / "argmax", target="nvidia-sm90", emit_executable=True)
    load_artifact(artifact)
    kernels = json.loads((artifact / "artifact.json").read_text())["codegen"]["kernels"]
    assert [kernel["grid"] for kernel in kernels] == [[122, 1, 1], [1, 1, 1]]

    value = torch.empty(shape, dtype=getattr(torch, dtype), device="cuda")
    generator = torch.Generator(device="cuda").manual_seed(533)
    cases = [torch.randn(shape, dtype=value.dtype, device="cuda", generator=generator)]
    cases.extend(torch.full_like(value, special) for special in (-float("inf"), float("inf"), float("nan")))
    for special in (17., float("inf"), float("nan")):
        sample = torch.zeros_like(value)
        for row in range(batch):
            sample[row, [row, 2048 + row, shape[1] - 1]] = special
        cases.append(sample)
    tail = torch.zeros_like(value)
    tail[:, -1] = float("inf")
    cases.append(tail)

    with closing(load(artifact, device="cuda:0")) as runtime:
        output = runtime.create_outputs()
        runtime.prepare(value, output=output)
        for sample in cases:
            value.copy_(sample)
            output.fill_(-9)
            runtime.run_into(output, value)
            torch.testing.assert_close(output, value.argmax(-1).int(), rtol=0, atol=0)

        partials, finalize = runtime._prepared
        for kernel in (partials, finalize):
            assert_no_layout_changes(kernel.compiled_kernel.asm["ttgir"])
            assert kernel.resource_report["spill_bytes"] == 0
        assert finalize.compiled_kernel.metadata.shared == 0
        assert "bar.sync" not in finalize.compiled_kernel.asm["ptx"]
