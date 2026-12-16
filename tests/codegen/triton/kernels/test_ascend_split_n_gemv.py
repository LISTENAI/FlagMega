# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from itertools import product

import pytest

from flagmega import ir
from flagmega.artifacts import write_artifact
from flagmega.compiler import CompileOptions, Compiler
from flagmega.selection import apply_plan, override_plan
from tests.ir.ops.primitive_helpers import primitive_module


def _projection(n, k):
    graph = primitive_module(
        ir.get_definition("math.matmul"),
        (ir.tensor_type("float32", (1, k)), ir.tensor_type("float32", (n, k))),
        transpose_b=True,
        output_data_type="float32",
    )
    return replace(graph, stage="decomposed")


def test_ascend_split_n_candidates_and_default():
    compiler = Compiler(CompileOptions(target="ascend-910"))
    proposed = compiler.compile(_projection(256, 2048), stop_after="propose-tir").module
    point, = proposed.selection_points
    tiles = set(product((4, 8, 16), (256, 512)))
    assert {candidate.id for candidate in point.candidates} == {
        f"tir.dense_matmul.ascend_split_n_gemv_tn{tile}_bk{block}" for tile, block in tiles
    }
    assert {candidate.parameters["compute_num_warps"] for candidate in point.candidates} == {4}
    assert point.default_candidate == "tir.dense_matmul.ascend_split_n_gemv_tn8_bk512"
    module = compiler.compile(proposed).module
    program, = module.metadata["kernel_program_partition"]
    assert program["program_kind"] == "ordinary"
    assert program["execution_mesh"]["kind"] == "dynamic"
    assert program["grid"] == (32, 1, 1)
    assert program["launch_recipe"]["work_size"] == 256


@pytest.mark.parametrize("block", [256, 512])
def test_ascend_split_n_renders_vector_offsets_and_tails(tmp_path, block):
    n, k, tile = 23, 263, 8
    compiler = Compiler(CompileOptions(target="ascend-910"))
    proposed = compiler.compile(_projection(n, k), stop_after="propose-tir").module
    point, = proposed.selection_points
    candidate = f"tir.dense_matmul.ascend_split_n_gemv_tn{tile}_bk{block}"
    module = compiler.compile(apply_plan(proposed, override_plan(proposed, [(point.id, candidate)]))).module
    program, = module.metadata["kernel_program_partition"]
    assert program["grid"] == (3, 1, 1)
    artifact = write_artifact(module, tmp_path / "artifact", target="ascend-910", emit_executable=True)
    source = (artifact / "generated_kernels.py").read_text()
    assert "dense_matmul/split_n_gemv platform=ascend architecture=c220" in source
    assert "_fm_base_n = tl.program_id(0) * 8" in source
    assert "((_fm_n[:, None])) * 263 + ((_fm_k[None, :])) * 1" in source
    assert "(_fm_n < 23)" in source
    assert "(_fm_k < 263)" in source
    assert "_fm_n_mask[:, None] & _fm_k_mask[None, :]" in source
    assert "tl.fma(_fm_w, _fm_x[None, :], _fm_acc)" in source
    assert "tl.sum(_fm_acc, axis=1)" in source
    if block == 256:
        assert "for _fm_block in tl.range(0, 2):" in source
    else:
        assert "for _fm_block" not in source
