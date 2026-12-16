# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from runpy import run_path

import pytest

from flagmega import ir


SCRIPT = Path(__file__).resolve().parents[2] / (
    "examples/04-qwen4-35b-a3b/ascend-910-q4_0/benchmark/kernels/bench_s2_g004_unit2_shared_router.py"
)
BENCH = run_path(str(SCRIPT))


@pytest.fixture(scope="module")
def layer(tmp_path_factory):
    pytest.importorskip("gguf")
    work = tmp_path_factory.mktemp("ascend-g004")
    weights = BENCH["fixture"](work)
    return BENCH["build"](work, "candidate", verify_boundaries=False), weights


def layouts(artifact):
    return sorted((node.metadata["planar_q4_0_layout"], node.metadata.get("planar_q4_0_tile_n"))
                  for node in ir.load_module(artifact / "ir" / "final.py").nodes
                  if "planar_q4_0_layout" in node.metadata)


def test_split_k_shared_codes_and_stream_ordered_router(layer):
    (artifact, verified, analysis), _ = layer
    assert layouts(artifact) == sorted(
        [("tiled_transposed_f16_codes", 64)] * 2 + [("tiled_transposed", 32)]
    )
    schedule = BENCH["schedule"](verified)
    swiglu_symbols = [symbol for symbol, op in schedule if op == "swiglu_block_scaled_matmul"]
    router_symbols = [symbol for symbol, op in schedule if op == "router_topk"]
    assert len(router_symbols) == 2
    launches = {item["entry_symbol"]: item["grid"] for item in verified["codegen"]["kernels"]}
    assert [launches[symbol] for symbol in swiglu_symbols] == [[48, 1, 1], [8, 1, 1]]
    calls = verified["codegen"]["runtime_binding"]["call_abi"]["kernel_calls"]
    swiglu, = (call for call in calls if call["family"] == "swiglu_block_scaled_matmul")
    partials, = swiglu["workspaces"]
    assert partials["formal"] == "swiglu_partials"
    assert partials["buffers"][0]["abi"]["logical_shape"] == [2, 3, BENCH["HIDDEN"]]
    inject_symbols = [symbol for symbol, op in schedule if op == "gated_residual_inject"]
    assert [launches[symbol] for symbol in inject_symbols] == [[48, 1, 1]]
    assert [launches[symbol] for symbol in router_symbols] == [[16, 1, 1], [1, 1, 1]]
    for symbol in router_symbols:
        rendered = (artifact / "program_sources" / f"{symbol}.py").read_text()
        assert "volatile=True" not in rendered
    assert [kernel["calls"][0]["semantic_op"] for kernel in analysis["facts"]["kernels"]
            if kernel["entry_symbol"] in swiglu_symbols] == ["nn.swiglu_block_scaled_matmul"] * 2
    assert not analysis["findings"]
    assert all(not kernel["requires_grid_wide_sync"] for kernel in analysis["facts"]["kernels"])


def test_nonaligned_output_uses_matrix(tmp_path):
    pytest.importorskip("gguf")
    width = BENCH["WIDTH"] + 4
    hidden = BENCH["HIDDEN"] - 32
    BENCH["fixture"](tmp_path, width=width, hidden=hidden)
    artifact, _, analysis = BENCH["build"](tmp_path, "tail", width=width, hidden=hidden, verify_boundaries=False)
    assert layouts(artifact) == [("matrix", None)] * 3
    assert not analysis["findings"]


def test_wide_swiglu_uses_f16_codes(tmp_path):
    pytest.importorskip("gguf")
    hidden = 48 * 32
    BENCH["fixture"](tmp_path, hidden=hidden)
    artifact, _, analysis = BENCH["build"](tmp_path, "wide", hidden=hidden, verify_boundaries=False)
    assert layouts(artifact) == [("tiled_transposed_f16_codes", 32)] * 2 + [
        ("tiled_transposed_f16_codes", 64)]
    assert not analysis["findings"]


@pytest.mark.gpu
def test_shared_expert_and_router_numerics(layer):
    import os
    import torch

    pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or torch.npu.get_device_name(0) != "Ascend910_9382":
        pytest.skip("Requires Ascend910_9382.")
    baseline = os.environ.get("FLAGMEGA_G004_LAYER_ARTIFACT")
    (artifact, _, _), weights = layer
    if baseline is None:
        baseline = artifact
    else:
        baseline = Path(baseline)
        BENCH["verify"](artifact.parent, "reference", baseline)
    helper = baseline.parent / BENCH["HELPER_FILE"]
    errors = BENCH["check_parity"](baseline, artifact, weights, baseline_helper=helper if helper.is_file() else None)
    assert max(errors.values()) <= BENCH["ATOL"]
