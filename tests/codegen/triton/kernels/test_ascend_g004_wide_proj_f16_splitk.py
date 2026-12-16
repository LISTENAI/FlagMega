# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify the phased FP16-code projection and the existing HC and vocabulary paths."""

import os
from pathlib import Path
import runpy

import pytest


SCRIPT = (
    Path(__file__).resolve().parents[4]
    / "examples/04-qwen4-35b-a3b/ascend-910-q4_0/benchmark/kernels/bench_s2_g004_unit0_wide_proj.py"
)
BENCH = runpy.run_path(str(SCRIPT))
SHAPES = {
    **BENCH["SHAPES"], **BENCH["EDGE_CASES"],
    "hc_projection": (2048, 4096), "narrower_qkvz": (8192, 2048), "vocab": (65536, 256),
}
SPLITS = {"qkvz": 8, "qg_siblings": 8, "attention_output": 12, "narrower_qkvz": 3}


@pytest.fixture(scope="module")
def artifact(tmp_path_factory):
    pytest.importorskip("torch")
    pytest.importorskip("gguf")
    root = tmp_path_factory.mktemp("c220-wide-proj")
    workload = root / "workload"
    BENCH["make_workload"](workload, SHAPES)
    with pytest.MonkeyPatch.context() as env:
        if "FLAGMEGA_JOB_DIR" not in os.environ:
            job = root / "optimize/jobs/test"
            job.mkdir(parents=True)
            env.setenv("FLAGMEGA_JOB_DIR", str(job))
        return BENCH["compile_artifact"](workload, root / "candidate")


def test_wide_projections_split_k_without_prepare(artifact):
    manifest = BENCH["manifest"](artifact)
    kernels = manifest["codegen"]["kernels"]
    calls = {
        call["call"]: call for call in manifest["codegen"]["runtime_binding"]["call_abi"]["kernel_calls"]
    }
    for name, splits in SPLITS.items():
        launches = [kernel for kernel in kernels if name in kernel["calls"]]
        assert len(launches) == 2
        gemv, reduce = launches
        tiles = SHAPES[name][0] // 512
        assert not gemv["entry_symbol"].endswith(("_prepare", "_reduce"))
        assert reduce["entry_symbol"] == gemv["entry_symbol"] + "_reduce"
        assert gemv["grid"] == [tiles * splits, 1, 1]
        assert reduce["grid"] == [tiles, 1, 1]
        assert reduce["num_stages"] == 1
        assert not gemv["requires_grid_wide_sync"] and not reduce["requires_grid_wide_sync"]
        partials, = calls[name]["workspaces"]
        abi = partials["buffers"][0]["abi"]
        assert partials["formal"] == "partials"
        assert abi["logical_shape"] == [tiles, splits, 512]
        assert abi["scalar_dtype"] == "float32"
    prepare, gemv, reduce = [kernel for kernel in kernels if "vocab" in kernel["calls"]]
    assert prepare["entry_symbol"] == gemv["entry_symbol"] + "_prepare"
    assert reduce["entry_symbol"] == gemv["entry_symbol"] + "_reduce"
    gate, = [kernel for kernel in kernels if "hc_projection" in kernel["calls"]]
    assert gate["calls"] == ["hc_projection", "gate"]
    small, = [kernel for kernel in kernels if "small" in kernel["calls"]]
    assert small["grid"][0] <= 48


@pytest.mark.gpu
def test_wide_projections_npugraph_numerics(artifact):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or torch.npu.get_device_name(0) != "Ascend910_9382":
        pytest.skip("requires Ascend910_9382")
    errors = BENCH["check_artifact"](artifact, SHAPES)
    assert set(errors) == (SHAPES.keys() - {"hc_projection"}) | {"up", "inject"}
    assert max(errors.values()) <= BENCH["MAX_ABS_ERROR"]
