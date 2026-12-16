# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Check grouped-stream Q4_0 lowering and Ascend device numerics."""

from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path

import pytest


BENCHMARK = (
    Path(__file__).resolve().parents[2]
    / "examples/04-qwen4-35b-a3b/ascend-910-q4_0/benchmark/kernels/bench_s2_g003_unit3_hc_prologue.py"
)
SPEC = spec_from_file_location("ascend_hc_prologue_benchmark", BENCHMARK)
bench = module_from_spec(SPEC)
SPEC.loader.exec_module(bench)


@pytest.fixture(scope="module")
def prologue(tmp_path_factory):
    pytest.importorskip("gguf")
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)

    def build(label, **options):
        directory = tmp_path_factory.mktemp(label)
        job = directory / "optimize" / "jobs" / "regression"
        job.mkdir(parents=True)
        with pytest.MonkeyPatch.context() as env:
            env.setenv("FLAGMEGA_JOB_DIR", str(job))
            artifact = bench.compile_prologue(directory, residual=True, **options)
        return directory, artifact

    return build


@pytest.fixture(scope="module")
def fused_prologue(prologue):
    return prologue("hc-cofused", cofusion=True)


@pytest.fixture(scope="module")
def default_prologue(prologue):
    return prologue("hc-decoupled")


def test_ascend_hc_prologue_lowers_to_two_full_vector_grids(fused_prologue):
    from flagmega import ir

    directory, artifact = fused_prologue
    formed = ir.load_module(directory / "formed.py")
    ops = {node.op for node in formed.nodes}
    assert {"nn.hc_norm_down_gate", "nn.hc_up_collapse"} <= ops
    assert "math.block_scaled_matmul" not in ops
    assert "nn.hc_pre_collapse" not in ops
    down = next(node for node in formed.nodes if node.op == "nn.hc_norm_down_gate")
    up = next(node for node in formed.nodes if node.op == "nn.hc_up_collapse")
    assert down.attrs["weight_layout"] == "legacy"
    assert formed.node_map[down.inputs[3]].metadata["planar_q4_0_layout"] == "matrix"
    assert up.attrs["weight_layout"] == "tiled_transposed"
    assert formed.node_map[up.inputs[2]].metadata["planar_q4_0_tile_n"] == 64
    kernels = bench.manifest(artifact)["codegen"]["kernels"]
    assert [kernel["grid"] for kernel in kernels] == [[48, 1, 1], [48, 1, 1]]
    assert all(not kernel["requires_grid_wide_sync"] for kernel in kernels)
    assert "hc_pre_norm/norm_down_gate" in (artifact / "generated_kernels.py").read_text()
    assert "hc_pre_collapse/up_collapse" in (artifact / "generated_kernels.py").read_text()
    analysis = json.loads((directory / "analyze.json").read_text().splitlines()[-1])["analysis"]
    assert analysis["summary"]["by_severity"]["warning"] == 0


def test_ascend_hc_prologue_defaults_to_four_launches(default_prologue):
    from flagmega import ir

    directory, artifact = default_prologue
    formed = ir.load_module(directory / "formed.py")
    assert "hc_prologue_cofusion" not in formed.metadata
    ops = [node.op for node in formed.nodes]
    assert {"nn.hc_pre_norm", "nn.hc_pre_down_gate", "nn.hc_pre_collapse"} <= set(ops)
    assert ops.count("math.block_scaled_matmul") == 2
    assert not {"nn.hc_norm_down_gate", "nn.hc_up_collapse"} & set(ops)
    kernels = bench.manifest(artifact)["codegen"]["kernels"]
    assert len(kernels) == 4
    assert all(not kernel["requires_grid_wide_sync"] for kernel in kernels)
    analysis = json.loads((directory / "analyze.json").read_text().splitlines()[-1])["analysis"]
    assert analysis["findings"] == []


@pytest.mark.gpu
@pytest.mark.parametrize("prologue_fixture", ["fused_prologue", "default_prologue"])
def test_ascend_hc_prologue_npu_graph_parity(prologue_fixture, request):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or torch.npu.get_device_name(0) != "Ascend910_9382":
        pytest.skip("Ascend c220 device required")

    _, artifact = request.getfixturevalue(prologue_fixture)
    weights, streams = bench.fixture()
    residual = streams.roll(7, dims=-1) * 0.13
    expected = bench.reference(weights, streams, residual)
    errors = bench.parity((artifact,), streams, expected, residual)
    assert errors["reference_max_abs_err"] <= bench.MAX_ERROR
