# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compiler and device coverage for the c220 routed bank byte layout."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import runpy
from types import SimpleNamespace

import pytest

from flagmega import ir
from flagmega.evaluator import DictWeightResolver, TorchEvaluator


torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
BENCHMARK = runpy.run_path(str(
    Path(__file__).resolve().parents[4] /
    "examples/04-qwen4-35b-a3b/ascend-910-q4_0/benchmark/kernels/bench_s2_g004_unit1_routed_kmajor.py"
))


CASES = [("gate_up", 512), ("down", 2048), ("gate_up", 20), ("down", 20)]


@pytest.fixture(scope="module")
def routed_cases(tmp_path_factory):
    root = tmp_path_factory.mktemp("routed-banks")

    def compile_case(case):
        part, rows = case
        shape = (12, rows, 2048 if part == "gate_up" else 512, 8)
        banks, (inputs,) = BENCHMARK["fixture"](part, shape)
        artifact, path = BENCHMARK["compile_artifact"](root / f"{part}-{rows}", part, shape, banks)
        return banks, inputs, artifact, ir.load_module(path)

    with ThreadPoolExecutor(max_workers=len(CASES)) as workers:
        return dict(zip(CASES, workers.map(compile_case, CASES), strict=True))


@pytest.mark.full_model
@pytest.mark.parametrize("part, rows", CASES)
def test_routed_bank_recipe(routed_cases, part, rows):
    banks, _, _, module = routed_cases[part, rows]
    call, = (node for node in module.nodes if
             (dispatch := ir.kernel_dispatch_for_call(module, node)) is not None
             and dispatch.semantic_op == f"nn.routed_bank_{part}")
    dispatch = ir.kernel_dispatch_for_call(module, call)
    assert dispatch.microkernel.parameters["planar_q4_0"] is True
    parameters = dispatch.microkernel.parameters
    tile = parameters.get("planar_q4_0_tile_n")
    fp16 = parameters.get("planar_q4_0_fp16_codes", False)
    recipes = {recipe.id: recipe for recipe in module.constant_recipes}
    for node_id, (name, weight) in zip(call.inputs[2:2 + len(banks)], banks.items(), strict=True):
        asset = module.node_map[node_id]
        assert asset.op == "builtin.const_asset"
        assert asset.metadata["planar_q4_0"] is True
        assert asset.metadata.get("planar_q4_0_tile_n") == tile
        expected = BENCHMARK["planar"](weight, tile, fp16)
        assert bool(asset.metadata.get("planar_q4_0_fp16_codes")) == fp16
        assert ir.logical_type(asset.type) == ir.tensor_type("uint8", expected.shape)
        recipe = recipes[asset.attrs["recipe"]]
        builder = ir.IRBuilder(dialect="high_level", stage="imported")
        for node in recipe.nodes:
            builder.node(op=node.op, type=node.type, id=node.id, inputs=node.inputs,
                         effect=node.effect, attrs=node.attrs, metadata=node.metadata)
        builder.function("main", (), (asset.attrs["output"],))
        evaluator = TorchEvaluator(DictWeightResolver({name: weight.view(torch.int32)}))
        actual, = evaluator.run(builder.build(entry="main"), {})
        assert torch.equal(actual, expected)


@pytest.mark.full_model
@pytest.mark.parametrize("part,rows", CASES[:2])
def test_routed_bank_uses_full_vector_grid(routed_cases, part, rows):
    _, _, artifact, _ = routed_cases[part, rows]
    kernels = json.loads((artifact / "artifact.json").read_text())["codegen"]["kernels"]
    projection, reduction = kernels
    assert projection["grid"] == [48, 1, 1]
    assert reduction["entry_symbol"] == f"{projection['entry_symbol']}_reduce"
    assert all(not kernel["requires_grid_wide_sync"] for kernel in kernels)
    assert not json.loads((artifact.parent / "analysis.json").read_text())["findings"]


def test_numpy_fp16_code_encoding():
    np = pytest.importorskip("numpy")
    from flagmega.ir.ops.tensors.encode_u8_as_f16 import EncodeU8AsF16

    values = np.arange(256, dtype=np.uint8).reshape(16, 16).T
    actual = EncodeU8AsF16.materialize_numpy(
        SimpleNamespace(attrs={}), (values,), SimpleNamespace(numpy=np))
    expected = values.astype(np.float16) + np.float16(256)
    assert np.array_equal(actual.view(np.uint16), expected.view(np.uint16))


@pytest.mark.gpu
@pytest.mark.parametrize("part, rows", CASES)
def test_routed_bank_npugraph_parity(routed_cases, part, rows):
    if not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").isdigit():
        pytest.skip("requires a leased Ascend c220 device")
    pytest.importorskip("torch_npu")
    from flagmega.runtime import load

    banks, inputs, artifact, _ = routed_cases[part, rows]
    runtime = load(artifact, device="npu:0")
    try:
        args = tuple(value.to("npu:0") for value in inputs.values())
        result = runtime.create_outputs()
        runtime.prepare(*args, output=result)
        runtime.run_into(result, *args)
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            runtime.run_into(result, *args)
        graph.replay()
        torch.npu.synchronize()
        BENCHMARK["max_error"](result, BENCHMARK["reference"](part, banks, inputs))
    finally:
        runtime.close()
