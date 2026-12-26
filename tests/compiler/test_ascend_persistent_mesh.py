# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import importlib
import json
from pathlib import Path
import sys

import pytest

from flagmega import ir
from flagmega.ir.tir.kernels.kernel_definition import replace_kernel_callables


@pytest.fixture(scope="module")
def bench():
    kernels = Path(__file__).resolve().parents[2] / (
        "examples/04-qwen4-35b-a3b/ascend-910-q4_0/benchmark/kernels"
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(kernels))
        return importlib.import_module("bench_s2_g003_unit1_persistent_mesh")


def _select_fp16_codes(bench, directory, source):
    cli = (sys.executable, "-m", "flagmega")
    bench.command(directory / "lower.json", *cli, "compile", "--input", source, "--output", directory / "lowered",
                  "--target", bench.TARGET, "--topology", bench.TOPOLOGY, "--placement", "x=1/b",
                  "--stop-after", "lower-tir", "--json")
    lowered = directory / "lowered/ir/final.py"
    bench.command(directory / "verify-lowered.json", *cli, "verify", lowered,
                  "--expect-stage", "selected_tir", "--expect-dialect", "semantic_tir", "--json")
    module = ir.load_module(lowered)
    ops = {"nn.swiglu_block_scaled_matmul", "nn.gated_residual_inject"}
    functions = (
        replace(function, attrs={**function.attrs, "planar_q4_0_layout": "tiled_transposed_f16_codes"})
        if ir.kernel_dispatch_of(function).semantic_op in ops else function
        for function in module.kernel_callable_map.values()
    )
    return ir.emit_module(replace_kernel_callables(module, functions), directory / "fp16.py")


@pytest.mark.full_model
@pytest.mark.parametrize(("n", "d", "layout"), (
    (128, 256, "tiled_transposed"),
    (128, 256, "tiled_transposed_f16_codes"),
    (20, 36, "matrix"),
))
def test_shared_expert_planar_layout_and_npugraph(tmp_path, bench, n, d, layout):
    torch = pytest.importorskip("torch")
    k = 96
    dependent = layout == "matrix"
    source, checkpoint = bench.make_workload(tmp_path, n=n, d=d, k=k, dependent=dependent)
    cli = (sys.executable, "-m", "flagmega")
    build = tmp_path / "build"
    if layout == "tiled_transposed_f16_codes":
        source = _select_fp16_codes(bench, tmp_path, source)
        bench.command(tmp_path / "verify-fp16.json", *cli, "verify", source,
                      "--expect-stage", "selected_tir", "--expect-dialect", "semantic_tir", "--json")
        artifact = bench.compile_artifact(build, cli, source, checkpoint, stage="selected_tir")
    else:
        artifact = bench.compile_artifact(build, cli, source, checkpoint)
    module = ir.load_module(artifact / "ir/final.py")
    weights = [node for node in module.nodes if node.metadata.get("planar_q4_0_layout")]
    assert len(weights) == 3
    expected_layouts = ["matrix", "matrix", layout] if layout == "tiled_transposed" else [layout] * 3
    assert sorted(node.metadata["planar_q4_0_layout"] for node in weights) == sorted(expected_layouts)
    expected_tiles = {"matrix": [0, 0, 0], "tiled_transposed": [0, 0, 32],
                      "tiled_transposed_f16_codes": [16, 16, 32]}[layout]
    assert sorted(node.metadata.get("planar_q4_0_tile_n", 0) for node in weights) == expected_tiles
    assert all(node.metadata.get("constant_recipe") for node in weights)

    manifest = json.loads((artifact / "artifact.json").read_text())["codegen"]
    kernels = manifest["kernels"]
    if dependent:
        producer = next(entry for entry in kernels if "gate_norm" in entry["calls"])
        consumer = next(entry for entry in kernels if "dependent_norm" in entry["calls"])
        assert kernels.index(producer) < kernels.index(consumer)
        assert "dependent_norm" not in producer["calls"]
    else:
        grouped, = [entry for entry in kernels if entry["calls"] == ["gate_norm", "up_norm"]]
        assert not grouped["requires_grid_wide_sync"]
        assert grouped["grid"] == [1, 1, 1]
        source = (artifact / "program_sources" / f'{grouped["entry_symbol"]}.py').read_text()
        assert "sync_block_all" not in source and "debug_barrier" not in source

    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Compiler and artifact verification passed. Replay requires an Ascend NPU.")
    torch.npu.set_device(0)
    numerics = bench.check({"candidate": artifact}, checkpoint, bench.fixture(n, d, k, replays=3),
                           dependent=dependent)
    assert numerics["max_abs_err"]["candidate"] <= 5e-4


@pytest.mark.full_model
def test_ascend_mixed_attention_is_standalone(tmp_path, bench):
    pytest.importorskip("torch")
    qsa = importlib.import_module("bench_s2_unit1_qsa")
    artifact = qsa.build_artifact(tmp_path)
    manifest = json.loads((artifact / "artifact.json").read_text())["codegen"]
    partial, = [entry for entry in manifest["kernels"] if entry["entry_symbol"].endswith("_gqa_split_kv_0_partial")]
    assert len(partial["calls"]) == 1
    source = (artifact / "program_sources" / f'{partial["entry_symbol"]}.py').read_text()
    assert "tl.dot(" in source
    assert "sync_block_all" not in source


@pytest.mark.full_model
@pytest.mark.parametrize("left_rows,right_rows", ((1, 4), (4, 4)))
def test_ascend_independent_gemv_tasks_share_launch(tmp_path, bench, left_rows, right_rows):
    from contextlib import ExitStack

    torch = pytest.importorskip("torch")
    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    x = builder.var("x", ir.tensor_type("float32", (1, 96)), id="x")
    inputs, outputs = [x], []
    data = {"x": torch.randn((3, 1, 96))}
    for name, rows in (("left", left_rows), ("right", right_rows)):
        weight = builder.var(name, ir.tensor_type("float32", (rows, 96)), id=name)
        inputs.append(weight)
        data[name] = torch.randn((3, rows, 96))
        prepared = ir.get_definition("math.matmul").prepare((x, weight), {"transpose_b": True, "round_product": True})
        outputs.append(builder.call("math.matmul", prepared.inputs, prepared.result_type, id=f"{name}_out",
                                    attrs=prepared.attrs, effect=prepared.effect,
                                    metadata={"kernel_num_warps": 4,
                                              "execution_mesh": ir.ExecutionMesh.fixed((1,)).to_data()}))
    builder.function("main", tuple(inputs), tuple(outputs))
    source = ir.emit_module(builder.build(entry="main"), tmp_path / "imported.py")
    (tmp_path / "config.json").write_text("{}\n")
    from safetensors.torch import save_file
    save_file({"unused": torch.zeros(1)}, tmp_path / "model.safetensors")
    artifact = bench.compile_artifact(tmp_path / "build", (sys.executable, "-m", "flagmega"), source, tmp_path)
    codegen = json.loads((artifact / "artifact.json").read_text())["codegen"]
    grouped, = codegen["kernels"]
    assert grouped["calls"] == ["left_out", "right_out"]
    assert grouped["grid"] == [4, 1, 1]
    assert not grouped["requires_grid_wide_sync"]
    source = (artifact / "program_sources" / f'{grouped["entry_symbol"]}.py').read_text()
    assert "sync_block_all" not in source and "debug_barrier" not in source
    assert ("if _flagmega_task_index < 1:" in source) == (left_rows == 1)

    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Compiler and artifact verification passed. Replay requires an Ascend NPU.")
    torch.npu.set_device(0)
    with ExitStack() as stack:
        graph, tensors, results = bench.prepare(artifact, data, stack)
        for i in range(3):
            for name, tensor in tensors.items():
                tensor.copy_(data[name][i])
            for result in results:
                result.fill_(float("nan"))
            graph.replay()
            for result, name in zip(results, ("left", "right"), strict=True):
                expected = data["x"][i] @ data[name][i].T
                torch.testing.assert_close(result.cpu(), expected, atol=5e-5, rtol=1e-5)
