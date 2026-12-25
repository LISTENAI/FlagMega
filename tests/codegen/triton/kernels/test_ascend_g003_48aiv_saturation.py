# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import json
import os
from pathlib import Path
import runpy

import pytest

BENCHMARK = (
    Path(__file__).resolve().parents[4]
    / "examples/04-qwen4-35b-a3b/ascend-910-q4_0/benchmark/kernels/bench_s2_g003_unit4_48aiv.py"
)


@pytest.fixture(scope="module")
def composite(tmp_path_factory):
    pytest.importorskip("gguf")
    pytest.importorskip("safetensors")
    bench = runpy.run_path(str(BENCHMARK))
    root = tmp_path_factory.mktemp("ascend-g003")
    workload = root / "workload"
    bench["make_workload"](workload, bench["SWEEP_PROJECTIONS"], experts=8)
    artifact = bench["compile_artifact"](
        workload, root / "compiled", verify_all_stages=bool(os.environ.get("FLAGMEGA_JOB_DIR")),
        selections=(("tir.gdn", "tir.gdn_recurrent.ascend_contiguous_v64"),),
    )
    return bench, workload, artifact


@pytest.mark.full_model
def test_ascend_routed_down_and_wide_projection_launches(composite):
    _, _, artifact = composite
    manifest = json.loads((artifact / "artifact.json").read_text())
    kernels = manifest["codegen"]["kernels"]

    def grids(call):
        return [kernel["grid"] for kernel in kernels if call in kernel["calls"]]

    assert grids("down") == [[48, 1, 1], [16, 1, 1]]
    assert grids("gate_up") == [[48, 1, 1], [32, 1, 1]]
    assert grids("gdn") == [[32, 1, 1]]
    source = (artifact / "generated_kernels.py").read_text()
    assert "for v_start in tl.static_range(0, 128, 64):" in source
    for n, k, partials, reduction in (
        (8192, 2048, 48, 16), (9216, 2048, 144, 18), (2048, 4096, 48, 4)
    ):
        assert grids(f"q4_{n}x{k}") == [[partials, 1, 1], [reduction, 1, 1]]
    for n, k in ((260, 8192), (8192, 256), (96, 96)):
        grid, = grids(f"q4_{n}x{k}")
        assert 1 < grid[0] <= 48
    assert "_flagmega_planar_q4_k_major(" in source
    assert "_flagmega_planar_q4_matrix(" in source


@pytest.mark.gpu
def test_ascend_48aiv_composite_graph_parity(composite):
    pytest.importorskip("torch_npu")
    import torch

    if not torch.npu.is_available():
        pytest.skip("Ascend NPU is unavailable")
    bench, workload, artifact = composite
    errors = bench["graph_worker"](workload, artifact, check=True)
    assert set(errors) == {*json.loads((workload / "outputs.json").read_text()), "gdn_state"}
    assert max(errors.values()) <= 5e-4
