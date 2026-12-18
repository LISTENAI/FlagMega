# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from tests.compiler_host import compiler_for_target

import pytest

from flagmega import ir as fm
from flagmega.codegen.triton import render_triton_package
from flagmega.codegen.triton.templates import TritonTemplateRegistry
from flagmega.codegen.triton.tir_package import _mesh_context
from flagmega.compiler import CompileOptions, Compiler
from flagmega.ir.schemas.execution_mesh import ExecutionMesh
from flagmega.targets import H800_SXM_132SM, RTX_5060TI_36SM, RTX_5090_170SM
from flagmega.targets.nvidia.sm90.target import NvidiaSm90Target


@pytest.mark.parametrize("hierarchy", [(2, 4), (2, 2, 2)])
def test_argmax_phases_keep_grid_scratch_in_entry(
    hierarchy,
    assert_entry_owned_phase_schedule,
):
    mesh = _mesh_context({
        "hierarchy": hierarchy,
        "hierarchy_levels": "b" * len(hierarchy),
        "name": "abc"[:len(hierarchy)],
    })
    source = TritonTemplateRegistry().render(
        "kernels/sampling/greedy_sample/_function.py.jinja",
        {
            **mesh,
            "distributed_entry":
            True,
            "render_calls": ({
                "symbol": "sample",
                "signature": "logits, maximum, index, result",
                "family": "greedy_sample",
                "variant": "distributed_argmax",
                "execution_kind": "collective",
                "internal_grid_barriers": 1,
                "vocab_size": 64,
                "tile": 8,
                "local_capacity": 8,
                "batch_capacity": 1,
                "result_capacity": 1,
                "partial_batch_logical": "0",
                "result_logical_batch": "0",
                "result_offset": "0",
                "result_active": "True",
                "result_writer": "shard_index == 0",
                "active": "True",
                "logits": "logits",
                "logits_offset": "shard_index * 8 + vocab_offsets",
                "logical_index": "shard_index * 8 + vocab_offsets",
                "partial_max": "maximum",
                "partial_index": "index",
                "partial_owner_count": mesh["mesh_size"],
                "partial_owner_index": "shard_index",
                "result": "result",
            }, ),
        },
    )
    assert_entry_owned_phase_schedule(source, "sample")


def compile_single_owner_argmax(shape, dtype="float32", topology=H800_SXM_132SM, *, placement=None):
    class Graph(fm.Module):
        def forward(self):
            logits = self.input("logits", fm.tensor_type(dtype, shape))
            sample = fm.F.nn.greedy_sample(
                logits, name="sample", metadata={
                    "execution_mesh": ExecutionMesh.fixed((1,)).to_data(),
                    "kernel_program_kind": "ordinary",
                },
            )
            self.function("main", (logits,), (sample,))

    graph = Graph(dialect="high_level", stage="imported", entry="main").build()
    compiler = Compiler(CompileOptions(target="nvidia-sm90"))
    target = NvidiaSm90Target(topology=topology)
    compiler = compiler_for_target((target.with_placement(placement) if placement is not None else target), compiler.options)
    return compiler.compile(graph).module


@pytest.mark.parametrize("vocab", [2048, 4096])
def test_small_single_owner_argmax_uses_an_ordinary_launch(tmp_path, vocab):
    module = compile_single_owner_argmax((1, vocab))
    package = render_triton_package(module, tmp_path)
    kernel, = package["kernels"]
    assert kernel["program_kind"] == "ordinary"
    assert kernel["grid"] == [1, 1, 1]
    assert kernel["requires_grid_wide_sync"] is False


@pytest.mark.parametrize("shape,topology,ctas", [
    ((1, 248320), RTX_5060TI_36SM, 31),
    ((1, 248320), H800_SXM_132SM, 122),
    ((1, 248320), RTX_5090_170SM, 122),
    ((2, 16384), H800_SXM_132SM, 16),
])
def test_large_single_owner_argmax_uses_two_ordinary_launches(tmp_path, shape, topology, ctas):
    module = compile_single_owner_argmax(shape, topology=topology)
    package = render_triton_package(module, tmp_path)
    partials, finalize = package["kernels"]
    assert finalize["entry_symbol"] == "flagmega_main_program_0"
    assert partials["entry_symbol"] == finalize["entry_symbol"] + "_partials"
    assert [kernel["grid"] for kernel in (partials, finalize)] == [[ctas, 1, 1], [1, 1, 1]]
    assert [kernel["num_warps"] for kernel in (partials, finalize)] == [4, 1]
    assert all(kernel["program_kind"] == "ordinary" and kernel["requires_grid_wide_sync"] is False
               for kernel in (partials, finalize))


def test_large_single_owner_argmax_with_one_workspace_slot(tmp_path):
    module = compile_single_owner_argmax((1, 248320), placement=fm.Placement((1,), "x", "b"))
    kernel, = render_triton_package(module, tmp_path)["kernels"]
    assert kernel["grid"] == [1, 1, 1]
    assert kernel["requires_grid_wide_sync"] is False
