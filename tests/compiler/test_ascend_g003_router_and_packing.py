# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
import runpy

import pytest


_SCRIPT = (Path(__file__).resolve().parents[2] / "examples/04-qwen4-35b-a3b/ascend-910-q4_0"
           / "benchmark/kernels/bench_s2_g003_unit2_pack_router.py")


@pytest.fixture(scope="module")
def composite(tmp_path_factory):
    pytest.importorskip("gguf")
    work = tmp_path_factory.mktemp("ascend-pack-router")
    job = work / "optimize" / "jobs" / "regression"
    job.mkdir(parents=True)
    bench = runpy.run_path(str(_SCRIPT))
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("FLAGMEGA_JOB_DIR", str(job))
        bench["fixture"](work)
        baseline = bench["build"](work, "baseline")
        candidate = bench["build"](work, "candidate")
    return bench, baseline, candidate


def test_router_fusion_and_horizontal_projection_packing(composite):
    _, (_, baseline, _), (artifact, candidate, analysis) = composite
    assert not analysis["findings"]
    before, after = (manifest["codegen"] for manifest in (baseline, candidate))
    assert len(after["kernels"]) == len(before["kernels"]) - 3

    def calls(codegen, family):
        return [call for call in codegen["runtime_binding"]["call_abi"]["kernel_calls"]
                if call["family"] == family]

    baseline_router, = calls(before, "staged_routing")
    router, = calls(after, "staged_routing")
    assert baseline_router["variant"] == "vector_topk"
    assert router["variant"] == "router_topk"
    projection, topk = (kernel for kernel in after["kernels"] if router["call"] in kernel["calls"])
    assert projection["grid"] == [16, 1, 1]
    assert topk["grid"] == [1, 1, 1]
    assert not any(kernel["requires_grid_wide_sync"] for kernel in (projection, topk))
    assert set(binding["formal"] for binding in router["workspaces"]) == {"router_logits", "router_flags"}
    assert len(calls(before, "dense_matmul")) == 3
    assert len(calls(after, "dense_matmul")) == 1
    assert len(calls(before, "block_fp8")) == 3
    assert len(calls(after, "block_fp8")) == 1

    script = (artifact / "ir" / "final.script").read_text()
    subspans = [line for line in script.splitlines() if "T.BufferSubspan" in line]
    assert len(subspans) == 5
    for offset, width in ((0, 128), (128, 512), (0, 8192), (8192, 512), (8704, 512)):
        assert any(f"Offsets: [0, {offset}], Shape: [1, {width}]" in line for line in subspans)


@pytest.mark.gpu
def test_npu_graph_parity(composite):
    import torch

    pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or torch.npu.get_device_name(0) != "Ascend910_9382":
        pytest.skip("Requires Ascend910_9382")
    benchmark, (baseline, _, _), (candidate, _, _) = composite
    error, _ = benchmark["check_parity"]({"baseline": baseline, "candidate": candidate})
    assert error <= benchmark["ATOL"]
