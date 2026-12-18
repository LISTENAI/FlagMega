# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Packed BF16 operands retain Tensor Core accumulation through codegen."""

from tests.compiler_host import compiler_for_target

import ast
from dataclasses import replace

import pytest
import torch
from flagmega import ir as fm
from flagmega.artifacts import write_artifact
from flagmega.compiler import Compiler
from flagmega.importer import DirectoryCheckpoint
from flagmega.passes.distributed import AutoDistributedPass, solve_search_graph
from flagmega.passes.distributed.materialize.materializer import distribution_selection_state
from flagmega.passes.distributed.search.proposal_analysis import remember_proposal
from flagmega.runtime import load
from flagmega.runtime.core.module import GeneratedTirCallGraphModule
from flagmega.selection import apply_plan, override_plan
from flagmega.targets import NvidiaSm90Target
from tests.devices import is_nvidia_sm90


def compile_packed_projection(compiler, module):
    proposed = compiler.compile(module, stop_after="propose-packing").module
    choices = [(point.id, candidate.id) for point in proposed.selection_points if point.kind == "packing"
               for candidate in point.candidates if candidate.id == "packing.k_major_n8_k16"]
    assert len(choices) == 1
    return compiler.compile(apply_plan(proposed, override_plan(proposed, choices))).module


class CanonicalTarget(NvidiaSm90Target):
    """Exercise the canonical kernel with an explicit legal distribution."""

    def propose_distribution(self, module):
        graph = AutoDistributedPass._build_graph(module, self)

        def broadcast(value):
            return (not isinstance(value, fm.DistributedType)
                    or (value.partial is None and value.exclusive is None and all(p == fm.SBP.broadcast()
                                                                                  for p in value.axis_policies)))

        fixed = {}
        for name, bucket in graph.bucket_map.items():
            if module.node_map[name].op != "ftt.packed_matmul":
                continue
            matches = [
                c for c in bucket.candidates if broadcast(c.return_type) and all(broadcast(t) for t in c.input_types)
            ]
            assert len(matches) == 1
            fixed[name] = matches[0].id
        solved = solve_search_graph(graph, fixed_selections=fixed)
        points, records = distribution_selection_state(solved, policy=self.distribution_policy.identity)
        old = {p.id for p in module.selection_points if p.kind == "distribution"}
        result = fm.verify_module(
            replace(module, selection_points=tuple(p for p in module.selection_points if p.id not in old) + points,
                    selections=tuple(r for r in module.selections if r.point_id not in old) + records))
        remember_proposal(result, graph, self)
        return result


@pytest.mark.parametrize("m,k,n,large", [(1, 48, 24, False), (2, 256, 72, False), (1, 4096, 1024, False),
                                         (1, 4096, 16, True)])
@pytest.mark.gpu
def test_packed_bf16_mma_matches_cuda_projection(tmp_path, m, k, n, large):
    if not is_nvidia_sm90():
        pytest.skip("SM90 CUDA is required")
    from safetensors.torch import save_file

    class Graph(fm.Module):

        def forward(self):
            x = self.input("x", fm.tensor_type("bfloat16", (m, k)), id="x")
            w = self.weight("weight", fm.tensor_type("bfloat16", (n, k)), source="model.safetensors", key="weight",
                            id="weight")
            y = fm.F.math.matmul(x, w, transpose_b=True)
            self.function("main", (x, ), (y, ))

    torch.manual_seed(129)
    weight = torch.full((n, k), 1e17).bfloat16() if large else torch.randn(n, k).bfloat16()
    value = (torch.full((m, k), 1e17).bfloat16() if large else torch.randn(m, k).bfloat16()).cuda()
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text("{}\n")
    save_file({"weight": weight}, checkpoint / "model.safetensors")
    base = NvidiaSm90Target().triton_implementation_model
    identity = "tir.dense_matmul.packed_k_major_mma"
    assert identity in {i.id for i in base.implementations}
    defaults = tuple(value for value in base.preferences["dense_matmul"] if value != identity)
    model = replace(base, preferences={**base.preferences, "dense_matmul": (identity, *defaults)})
    compiler = compiler_for_target(CanonicalTarget(triton_implementation_model=model))
    result = compile_packed_projection(compiler, Graph(dialect="high_level", stage="imported", entry="main").build())
    artifact = write_artifact(result, tmp_path / "artifact", target="nvidia-sm90",
                              checkpoint=DirectoryCheckpoint(checkpoint), emit_executable=True)
    source = (artifact / "generated_kernels.py").read_text()
    assert "# flagmega-kernel: dense_matmul/packed_k_major_mma" in source
    assert "# flagmega-kernel: pack/" not in source
    projection, = [
        function for function in ast.parse(source).body if isinstance(function, ast.FunctionDef) and any(
            isinstance(node, ast.Name) and node.id == "dense_activation_matrix" for node in ast.walk(function))
    ]
    # Entry scheduling values must not span an inlined projection body.
    assert any(
        isinstance(decorator, ast.Call) and any(
            keyword.arg == "noinline" and isinstance(keyword.value, ast.Constant) and keyword.value.value is True
            for keyword in decorator.keywords)
        for decorator in projection.decorator_list)
    runtime = load(artifact, device="cuda:0")
    try:
        output = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
        args = tuple(output if s["role"] == "result" else value for s in runtime.external_arguments)
        GeneratedTirCallGraphModule.prepare(runtime, *args)
        GeneratedTirCallGraphModule.run_into(runtime, *args)
        torch.testing.assert_close(output, value @ weight.cuda().T, rtol=0, atol=0)
        assert runtime.resource_report["spill_bytes"] == 0
    finally:
        runtime.close()
