# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Ascend projection and routed-bank artifact coverage."""

from dataclasses import replace
import json
import os
from pathlib import Path
import runpy

import pytest

from flagmega import ir
from flagmega.rules.neutral.helpers.utility import make_node

pytest.importorskip("torch")
pytest.importorskip("safetensors")

BENCHMARK = (
    Path(__file__).resolve().parents[4]
    / "examples/04-qwen4-35b-a3b/ascend-910-q4_0/benchmark/kernels/bench_s2_unit4_pipeline.py"
)
SUITE = runpy.run_path(str(BENCHMARK))
DENSE = (
    ("bf16_128", 128, "bfloat16", "bfloat16", True),
    ("bf16_512", 512, "bfloat16", "bfloat16", True),
    ("fp16_128", 128, "float16", "float16", True),
    ("fp16_512", 512, "float16", "float16", True),
    ("fp32_256", 256, "float32", "float32", False),
    ("bf16_odd", 23, "bfloat16", "bfloat16", True),
    *SUITE["DENSE"],
)


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory):
    root = tmp_path_factory.mktemp("ascend-proj-pipeline", numbered=False)
    workload = root / "workload"
    SUITE["make_workload"](workload, dense=DENSE, experts=12)
    artifact = SUITE["compile_artifact"](workload, root / "candidate")
    return workload, artifact


@pytest.mark.full_model
def test_ascend_s2_projection_and_routed_programs(artifacts):
    _, artifact = artifacts
    manifest = json.loads((artifact / "artifact.json").read_text())
    kernels = manifest["codegen"]["kernels"]

    def launches(call):
        return [kernel for kernel in kernels if call in kernel["calls"]]

    for name, *_ in DENSE:
        launch, = launches(name)
        assert launch["grid"] == [23 if name == "bf16_odd" else 32, 1, 1]
    for (n, k), blocks in zip(SUITE["PROJECTIONS"], ((48, 16), (48, 4), (33,), (16,)), strict=True):
        assert [launch["grid"] for launch in launches(f"q4_{n}x{k}")] == [
            [count, 1, 1] for count in blocks
        ]
    for name, reduction_blocks in (("gate_up", 32), ("down", 16)):
        partials, reduction = launches(name)
        assert partials["grid"] == [48, 1, 1]
        assert reduction["grid"] == [reduction_blocks, 1, 1]
        assert partials["num_stages"] == reduction["num_stages"] == 1
    selections = {record["candidate_id"] for record in manifest["selections"]}
    assert {"tir.block_fp8.ascend_wide_proj",
            "tir.dense_matmul.ascend_split_n_gemv_tn8_bk512",
            "tir.dense_matmul.ascend_rounded_gemv_tn4",
            "tir.dense_matmul.ascend_rounded_gemv_tn16",
            "tir.routed_bank_gate_up.q4_0_planar_buffered_split_k",
            "tir.routed_bank_down.q4_0_planar_buffered_per_route"} <= selections


@pytest.mark.gpu
def test_ascend_s2_npugraph_parity(artifacts):
    if not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").isdigit():
        pytest.skip("requires a dedicated Ascend device")
    pytest.importorskip("torch_npu")
    workload, artifact = artifacts
    errors = SUITE["graph_worker"](workload, artifact, check=True)
    assert set(errors) == {*(name for name, *_ in DENSE), *SUITE["ROUTED"],
                           *(f"q4_{n}x{k}" for n, k in SUITE["PROJECTIONS"])}
    assert max(errors.values()) <= SUITE["TOLERANCE"]


@pytest.fixture
def hc_down_gate_artifact(tmp_path):
    workload = tmp_path / "workload"
    SUITE["make_workload"](workload, projections=((260, 8192),), dense=(), routed=())
    paths = workload / "suite.py"
    module = ir.load_module(paths)
    down = module.node_map["q4_260x8192"]
    gate = make_node("nn.hc_pre_down_gate", "gate", (down,), {"up_rank": 256}, {})
    up, inject = (
        make_node("builtin.get_item", name, (gate,), {"index": index}, {})
        for index, name in enumerate(("up", "inject"))
    )
    main, = module.functions
    ir.emit_module(
        replace(module, nodes=(*module.nodes, gate, up, inject),
                functions=(replace(main, outputs=(up.id, inject.id)),)),
        paths,
    )
    return workload, SUITE["compile_artifact"](workload, tmp_path / "candidate")


@pytest.mark.full_model
def test_ascend_hc_down_gate_fuses_after_full_k(hc_down_gate_artifact):
    _, artifact = hc_down_gate_artifact
    manifest = json.loads((artifact / "artifact.json").read_text())
    launch, = manifest["codegen"]["kernels"]
    assert launch["grid"] == [33, 1, 1]
    assert launch["calls"] == ["q4_260x8192", "gate"]
    selected, = (
        record for record in manifest["selections"]
        if record["candidate_id"].startswith("tir.block_fp8.")
    )
    assert selected["candidate_id"] == "tir.block_fp8.ascend_wide_proj"


@pytest.mark.gpu
def test_ascend_hc_down_gate_npugraph_parity(hc_down_gate_artifact):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or torch.npu.get_device_name(0) != "Ascend910_9382":
        pytest.skip("Ascend c220 device required")

    from safetensors.torch import load_file
    from flagmega.ir.formats.quantized import native_linear
    from flagmega.runtime import load

    workload, artifact = hc_down_gate_artifact
    x = load_file(workload / "inputs.safetensors")["q4_260x8192_x"]
    packed = load_file(workload / "checkpoint" / SUITE["CHECKPOINT"])["q4_260x8192_w"]
    projected = native_linear(x, packed.view(torch.uint8), "Q4_0")
    expected = (
        torch.nn.functional.silu(projected[:, :256] * 0.25),
        2 * torch.sigmoid(projected[:, 256:] * 0.25),
    )
    device = "npu:0"
    outputs = tuple(torch.full(value.shape, float("nan"), device=device) for value in expected)
    with load(artifact, device=device) as runtime:
        activation = x.to(device)
        results = iter(outputs)
        args = tuple(activation if arg["role"] == "parameter" else next(results)
                     for arg in runtime.external_arguments)
        runtime.prepare(*args)
        runtime.run_into(*args)
        torch.npu.synchronize()
        eager = tuple(output.cpu() for output in outputs)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            runtime.run_into(*args)
        for output in outputs:
            output.fill_(float("nan"))
        graph.replay()
        torch.npu.synchronize()
        for output, eager_value, reference in zip(outputs, eager, expected, strict=True):
            torch.testing.assert_close(output.cpu(), eager_value, atol=0, rtol=0)
            torch.testing.assert_close(eager_value, reference, atol=1e-5, rtol=0)
