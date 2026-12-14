# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import importlib.util
from pathlib import Path
import subprocess
import sys

import pytest

from flagmega import ir as fm
from flagmega.ir.ops.core import get_definition
from flagmega.ir.ops.nn.recurrent._gdn_state import GatedDeltaNetStateConfig
from flagmega.targets import NvidiaSm120Target


RECURRENT = "tir.gdn_recurrent.sm120_v4_split_v16"
CONVOLUTION = "tir.gdn_convolution.sm120_conv_l2"


def _graph():
    config = GatedDeltaNetStateConfig(1, 16, 48, 128, 128, 4, 5120)
    placement = fm.Placement((1,), "x", "b")
    builder = fm.IRBuilder(dialect="distributed", stage="frozen_constants")
    state = builder.var("state", config.ref_type, id="state")

    def var(name, dtype, shape):
        typ = fm.DistributedType(fm.tensor_type(dtype, shape), (fm.SBP.broadcast(),) * len(shape), placement)
        return builder.var(name, typ, id=name)

    qkv = var("qkv", "bfloat16", (1, 10240))
    weight = var("weight", "bfloat16", (10240, 4))
    z = var("z", "bfloat16", (1, 6144))
    x = var("x", "bfloat16", (1, 5120))
    wa = var("wa", "uint8", (48, 2720))
    wb = var("wb", "uint8", (48, 2720))
    decay = var("decay", "float32", (48,))
    dt = var("dt", "bfloat16", (48,))
    gamma = var("gamma", "bfloat16", (128,))
    conv_op = get_definition("nn.gdn_convolution")
    recurrent_op = get_definition("nn.gdn_recurrent_core")
    conv = builder.call(conv_op.op_name, (qkv, state, weight),
                        fm.TupleType((qkv.type, state.type)), attrs=conv_op.normalize_attrs({"conv_kernel_size": 4}),
                        effect=conv_op.infer_effect((), {}), id="conv")
    mixed = builder.call("builtin.get_item", (conv,), qkv.type, attrs={"index": 0}, id="mixed")
    convolved_state = builder.call("builtin.get_item", (conv,), state.type, attrs={"index": 1}, id="convolved_state")
    recurrent = builder.call(
        recurrent_op.op_name, (convolved_state, mixed, z, x, wb, wa, decay, dt, gamma),
        fm.TupleType((z.type, state.type)), attrs=recurrent_op.normalize_attrs(dict(
            num_key_heads=16, num_value_heads=48, key_head_dim=128, value_head_dim=128,
            epsilon=1e-6, value_head_order="tiled", a_weight_encoding="IQ4_XS", b_weight_encoding="IQ4_XS")),
        effect=recurrent_op.infer_effect((), {}), id="recurrent")
    builder.function("main", (state, qkv, weight, z, x, wa, wb, decay, dt, gamma), (conv, recurrent))
    return replace(builder.build(entry="main"),
                   metadata={"auto_distribution": {"placement": placement.to_data()}})


def test_sm120_gdn_candidates_and_launch_geometry():
    target = NvidiaSm120Target()
    module = target.propose_tir(_graph())
    points = {point.id: point for point in module.selection_points}
    for node, implementation in (("conv", CONVOLUTION), ("recurrent", RECURRENT)):
        selected = points[f"tir.{node}"]
        assert selected.default_candidate == implementation
        assert any(candidate.id == implementation for candidate in selected.candidates)
        launch = points[f"launch.{node}"]
        for option in ("warps-2", "warps-4", "warps-8", "maxnreg-48", "maxnreg-64", "maxnreg-80"):
            assert any(candidate.id == f"{implementation}.{option}" for candidate in launch.candidates)



@pytest.mark.gpu
def test_sm120_gdn_compiler_numerics(tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("Requires SM120 CUDA")
    from flagmega.runtime import load
    from flagmega.selection import emit_plan, load_plan

    def cli(*arguments):
        result = subprocess.run([sys.executable, "-m", "flagmega", *map(str, arguments), "--json"],
                                text=True, capture_output=True)
        assert result.returncode == 0, result.stdout + result.stderr

    graph, proposed, lowered = (tmp_path / name for name in ("input.py", "proposed.py", "lowered.py"))
    plan, artifact = tmp_path / "selection.py", tmp_path / "artifact"
    target = ("--target", "nvidia-sm120", "--placement", "x=1/b")
    fm.emit_module(_graph(), graph)
    cli("stage", "propose-tir", "--input", graph, "--output", proposed, *target)
    selections = []
    for point, candidate in (("tir.conv", CONVOLUTION), ("tir.recurrent", RECURRENT),
                             ("launch.recurrent", RECURRENT + ".warps-8")):
        cli("select", proposed, "--point", point, "--candidate", candidate, "--output", plan)
        selections.append(load_plan(plan))
    emit_plan(replace(selections[0], records=tuple(item.records[0] for item in selections)), plan)
    cli("stage", "lower-tir", "--input", proposed, "--decisions", plan, "--output", lowered, *target)
    cli("resume", "--input", lowered, "--output", artifact, "--emit-executable", *target)
    cli("verify", artifact / "ir/final.py", "--expect-stage", "bufferized_tir",
        "--expect-dialect", "bufferized_tir")
    cli("artifact", "verify", artifact)

    source = (Path(__file__).resolve().parents[4]
              / "examples/03-qwen3.8-27b/nvidia-rtx5060ti-iq4/benchmark/kernels/bench_gdn_layer_core.py")
    spec = importlib.util.spec_from_file_location("sm120_gdn_bench", source)
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    layer = bench.Layer(bench.SotaInputs(), bf16=True)
    expected = layer.ir_reference()
    conv = torch.empty_like(layer.current[None])
    external = {
        "state.convolution": layer.history[None],
        "state.recurrent": layer.state.reshape(1, 48, 128, 32, 4),
        "qkv": layer.current[None], "weight": layer.weight, "z": layer.z.reshape(1, -1),
        "x": layer.x[None], "wa": layer.wa, "wb": layer.wb, "decay": layer.decay,
        "dt": layer.dt, "gamma": layer.gamma, "conv.0": conv,
        "recurrent.0": layer.output.reshape(1, -1),
    }
    runtime = load(artifact, device="cuda:0")
    try:
        specs = runtime.codegen["kernels"]
        assert [tuple(item["grid"]) for item in specs] == [(80, 1, 1), (128, 1, 1), (48, 8, 1), (48, 1, 1)]
        assert [item["num_warps"] for item in specs] == [4, 4, 8, 1]
        assert all(not item["requires_grid_wide_sync"] for item in specs)
        arguments = tuple(external[spec["buffer"]] for spec in runtime.external_arguments)
        runtime.prepare(*arguments)
        runtime.run_into(*arguments)
        bench.numerical_gate(layer.outputs(), expected, 0.9999, 0.005)
    finally:
        runtime.close()
