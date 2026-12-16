# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
from runpy import run_path
import sys

import pytest

from flagmega import ir


BENCHMARK = Path(__file__).resolve().parents[2] / (
    "examples/04-qwen4-35b-a3b/ascend-910-q4_0/benchmark/kernels/bench_s2_unit3_moe.py"
)
BENCH = run_path(str(BENCHMARK))


@pytest.mark.parametrize("formed", [False, True])
def test_ascend_shared_expert_patterns(tmp_path, formed):
    graph = replace(BENCH["build_graph"](formed=formed), stage="routed_expert_banks_fused")
    source = ir.emit_module(graph, tmp_path / "input.py")
    output = tmp_path / "fused.py"
    command = BENCH["command"]
    cli = [sys.executable, "-m", "flagmega"]
    command([*cli, "stage", "fuse-shared-expert-and-inject", "--input", source,
             "--output", output, "--target", "ascend-910", "--json"], tmp_path / "stage.json")
    command([*cli, "verify", output, "--expect-stage", "shared_expert_and_inject_fused",
             "--expect-dialect", "high_level", "--json"], tmp_path / "verify.json")
    fused = ir.load_module(output)
    assert {node.op for node in fused.nodes} >= {
        "nn.swiglu_block_scaled_matmul", "nn.gated_residual_inject",
    }
    assert not {"math.sigmoid", "math.add", "nn.hyper_inject"} & {node.op for node in fused.nodes}


@pytest.fixture(scope="module")
def fused_artifact(tmp_path_factory):
    return BENCH["compile_block"](tmp_path_factory.mktemp("ascend-moe-fused"))


def test_ascend_shared_expert_artifact(fused_artifact, tmp_path):
    report = tmp_path / "analyze.json"
    BENCH["command"]([sys.executable, "-m", "flagmega", "analyze", "--artifact", fused_artifact, "--json"], report)
    analysis = json.loads(report.read_text().splitlines()[-1])["analysis"]
    assert not {"kernel/standalone-reduce", "kernel/standalone-elementwise"} & {
        finding["rule"] for finding in analysis["findings"]
    }
    kernels = analysis["facts"]["kernels"]
    assert [kernel["calls"][0]["semantic_op"] for kernel in kernels] == [
        "nn.swiglu_block_scaled_matmul", "nn.swiglu_block_scaled_matmul", "nn.gated_residual_inject",
        "nn.router_staged_topk", "nn.router_staged_topk",
    ]
    partials, = (kernel for kernel in kernels[:2] if kernel["entry_symbol"].endswith("_partials"))
    finalize, = (kernel for kernel in kernels[:2] if kernel is not partials)
    assert partials["grid"] == kernels[2]["grid"] == [48, 1, 1]
    assert finalize["grid"] == [8, 1, 1]
    assert sorted(kernel["grid"] for kernel in kernels[3:]) == [[1, 1, 1], [16, 1, 1]]
    assert all(not kernel["requires_grid_wide_sync"] for kernel in kernels)
    source = fused_artifact / "ir" / "final.py"
    module = ir.load_module(source)
    planar = [node for node in module.nodes if "planar_q4_0_layout" in node.metadata]
    assert sorted((node.metadata["planar_q4_0_layout"], node.metadata["planar_q4_0_tile_n"])
                  for node in planar) == [
        ("tiled_transposed", 32), ("tiled_transposed_f16_codes", 64), ("tiled_transposed_f16_codes", 64),
    ]
    recipes = {recipe.id for recipe in module.constant_recipes}
    assert all(node.metadata.get("constant_recipe") in recipes for node in planar)


@pytest.mark.gpu
def test_ascend_shared_expert_npugraph(tmp_path):
    pytest.importorskip("torch_npu")
    import torch

    if not torch.npu.is_available():
        pytest.skip("Requires an Ascend NPU.")
    with ThreadPoolExecutor(max_workers=2) as executor:
        baseline = executor.submit(BENCH["compile_block"], tmp_path / "unfused", baseline=True)
        fused = executor.submit(BENCH["compile_block"], tmp_path / "fused")
        cases = BENCH["check"](baseline.result(), fused.result())
    assert all(case["max_abs_error"] <= 5e-4 and case["routing_indices_exact"] for case in cases)
