# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Ordinary decode packing, runtime launches, and the SM90 TMA crossover."""

from tests.compiler_host import compiler_for_target

from contextlib import redirect_stderr, redirect_stdout
import io
import json

import pytest

from flagmega import cli as flagmega_cli
from flagmega import ir
from flagmega.compiler import Compiler
from flagmega.targets import NvidiaSm89Target, NvidiaSm90Target, NvidiaSm120Target


def _cli(*args):
    argv = [*map(str, args), "--json"]
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = flagmega_cli.main(argv)
    assert rc == 0, out.getvalue() + err.getvalue()
    return json.loads(out.getvalue())


def _dense_decode(tmp_path, dtype):
    import torch
    from safetensors.torch import save_file

    width = 128
    builder = ir.IRBuilder(dialect="high_level", stage="imported",
                           metadata={"scope": "text-decoder", "mode": "decode-1", "tokens_per_call": 1})
    activation_type = ir.tensor_type(dtype, (1, width))
    activation = builder.var("activation", activation_type, id="activation")
    names = ("projection_weight", "gate_weight", "up_weight")
    weights = [
        builder.weight(name, ir.tensor_type(dtype, (width, width)), source="model.safetensors", key=name, id=name)
        for name in names
    ]
    projection = builder.call("math.matmul", (activation, weights[0]), activation_type,
                              id="projection", attrs={"transpose_a": False, "transpose_b": True})
    glu = ir.get_definition("nn.dense_matmul_glu")
    output = builder.call("nn.dense_matmul_glu", (projection, *weights[1:]), activation_type,
                          id="glu", attrs=glu.ir_attrs(glu.normalize_attrs({})))
    builder.function("main", (activation,), (output,))
    source = ir.emit_module(builder.build(entry="main"), tmp_path / "imported.py")
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text("{}")
    eye = torch.eye(width, dtype=getattr(torch, dtype.value))
    save_file({name: eye.clone() for name in names}, checkpoint / "model.safetensors")
    return source, checkpoint


@pytest.mark.parametrize("dtype", (ir.DType.BFLOAT16, ir.DType.FLOAT16))
def test_every_ordinary_packing_candidate_can_resume(tmp_path, dtype):
    source, checkpoint = _dense_decode(tmp_path, dtype)
    # A one-block decode forces ordinary launches for this small test graph.
    target = ("--target", "nvidia-sm90", "--placement", "x=1/b")
    proposed = tmp_path / "proposed"
    _cli("compile", "--input", source, *target, "--stop-after", "propose-packing", "--output", proposed)
    proposal = proposed / "ir" / "final.py"
    _cli("verify", proposal, "--expect-stage", "packing_candidates", "--expect-dialect", "high_level")
    points = [point for point in _cli("candidates", proposal)["selection_points"]
              if point["kind"] == "packing" and point["owner"] in {"projection", "glu"}]
    assert {point["owner"] for point in points} == {"projection", "glu"}
    for index, point in enumerate(points):
        for alternative in point["alternatives"]:
            candidate = alternative["id"]
            plan = tmp_path / f"{index}-{candidate}.json"
            selected = tmp_path / f"{index}-{candidate}.py"
            _cli("select", proposal, "--point", point["id"], "--candidate", candidate,
                 "--rationale", "Check that this advertised layout lowers", "--output", plan)
            _cli("stage", "apply-packing", "--input", proposal, *target, "--decisions", plan, "--output", selected)
            _cli("verify", selected, "--expect-stage", "packed", "--expect-dialect", "high_level")
            artifact = tmp_path / f"{index}-{candidate}"
            _cli("resume", "--input", selected, *target, "--checkpoint", checkpoint,
                 "--emit-executable", "--output", artifact)
            _cli("artifact", "verify", artifact)
            assert candidate == "packing.logical"


@pytest.mark.gpu
def test_sm90_fresh_outputs_stay_eager_and_stable_outputs_replay(tmp_path):
    import torch

    from flagmega.runtime import load
    from tests.devices import require_nvidia_sm90

    require_nvidia_sm90()
    source, checkpoint = _dense_decode(tmp_path, ir.DType.FLOAT16)
    artifact = tmp_path / "artifact"
    _cli("compile", "--input", source, "--target", "nvidia-sm90", "--placement", "x=1/b",
         "--checkpoint", checkpoint, "--emit-executable", "--output", artifact)
    _cli("artifact", "verify", artifact)
    activation = torch.full((1, 128), 0.5, device="cuda:0", dtype=torch.float16)
    expected = torch.nn.functional.silu(activation.float()) * activation
    with load(artifact, device="cuda:0") as runtime:
        output = runtime.create_outputs()
        runtime.prepare(activation, output=output)
        assert runtime._step_graph_compatible
        fresh_outputs = [runtime.run(activation) for _ in range(3)]
        assert not runtime._step_graphs
        for fresh in fresh_outputs:
            torch.testing.assert_close(fresh.float(), expected, rtol=1e-3, atol=1e-4)

        runtime.run_into(output, activation)
        assert not runtime._step_graphs
        runtime.run_into(output, activation)
        (graph, _, _), = runtime._step_graphs.values()
        activation.fill_(2)
        output.zero_()
        runtime.run_into(output, activation)
        (replayed, _, _), = runtime._step_graphs.values()
        assert replayed is graph
        torch.testing.assert_close(output.float(), torch.nn.functional.silu(activation.float()) * activation,
                                   rtol=1e-3, atol=1e-4)


def _reusable_decode(dtype, *, weight_backing):
    width = 1024
    builder = ir.IRBuilder(dialect="high_level", stage="imported",
                           metadata={"scope": "text-decoder", "mode": "decode-1", "tokens_per_call": 1})
    activation_type = ir.tensor_type(dtype, (1, width))
    weight_type = ir.tensor_type(dtype, (width, width))
    activation = builder.var("activation", activation_type)
    if weight_backing == "direct":
        weight = builder.weight("weight", weight_type, source="memory", key="weight")
        layer_weight = weight
        extra_args = ()
        extra_params = ()
    else:
        layer_weight = builder.var("layer_weight", weight_type, metadata={"function_parameter": "layer"})
        weight = (builder.var("weight", weight_type) if weight_backing == "runtime"
                  else builder.weight("weight", weight_type, source="memory", key="weight"))
        extra_args = (weight,)
        extra_params = (layer_weight,)
    layer_input = builder.var("layer_input", activation_type, metadata={"function_parameter": "layer"})
    value = layer_input
    for index in range(3):
        value = builder.call("math.matmul", (value, layer_weight), activation_type,
                             attrs={"transpose_a": False, "transpose_b": True}, id=f"projection_{index}")
    builder.function("layer", (layer_input, *extra_params), (value,), attrs={"reusable": True})
    value = activation
    for index in range(16):
        value = builder.call("builtin.call", (value, *extra_args), activation_type,
                             attrs={"callee": "layer"}, id=f"layer_{index}")
    builder.function("main", (activation, weight) if weight_backing == "runtime" else (activation,), (value,))
    return builder.build(entry="main")


@pytest.mark.parametrize(("target_type", "dtype", "weight_backing", "one_block", "ordinary"), (
    (NvidiaSm90Target, ir.DType.BFLOAT16, "bound", False, False),
    (NvidiaSm90Target, ir.DType.BFLOAT16, "direct", False, False),
    (NvidiaSm90Target, ir.DType.BFLOAT16, "runtime", False, True),
    (NvidiaSm90Target, ir.DType.FLOAT16, "bound", False, True),
    (NvidiaSm90Target, ir.DType.BFLOAT16, "bound", True, True),
    (NvidiaSm89Target, ir.DType.BFLOAT16, "bound", False, True),
    (NvidiaSm120Target, ir.DType.BFLOAT16, "bound", True, True),
))
def test_reusable_decode_charges_hopper_for_losing_bf16_tma(target_type, dtype, weight_backing, one_block, ordinary):
    compiler = Compiler()
    target = target_type()
    compiler = compiler_for_target((target.with_placement(ir.Placement((1,), "x", "b")) if one_block else target), compiler.options)
    source = _reusable_decode(dtype, weight_backing=weight_backing)
    module = compiler.compile(source, stop_after="propose-vectorization").module
    ir.verify_module(module)
    assert bool(module.metadata.get("single_gpu_ordinary_decode")) is ordinary


@pytest.mark.parametrize("domain", (
    {"execution_mesh": ir.ExecutionMesh.fixed((4,)).to_data()},
    {"kernel_program_kind": "persistent"},
), ids=("multi-owner", "persistent"))
@pytest.mark.parametrize("resume", (False, True), ids=("compile", "resume"))
def test_sm90_paged_attention_keeps_explicit_domain(tmp_path, domain, resume):
    from dataclasses import replace

    from flagmega.ir.schemas.execution_mesh import node_execution_mesh
    from tests.compiler.test_unseen_bf16_fp16_generalization import _decode

    source = _decode(ir.DType.BFLOAT16, 896)
    target = ("--target", "nvidia-sm90", "--placement", "x=8/b")
    if resume:
        original = ir.emit_module(source, tmp_path / "original.py")
        proposed = tmp_path / "proposed"
        _cli("compile", "--input", original, *target, "--stop-after", "propose-vectorization", "--output", proposed)
        source = ir.load_module(proposed / "ir" / "final.py")
        assert source.metadata["single_gpu_ordinary_decode"]

    attention, = (node for node in source.nodes if node.op == "nn.paged_attention")
    source = replace(source, nodes=tuple(
        replace(node, metadata={**node.metadata, **domain}) if node.id == attention.id else node
        for node in source.nodes
    ))
    if resume:
        peer = replace(attention, id="ordinary_attention")
        main, = source.functions
        source = replace(source, nodes=(*source.nodes, peer),
                         functions=(replace(main, outputs=(*main.outputs, peer.id)),))
    edited = ir.emit_module(source, tmp_path / "edited.py")
    _cli("verify", edited, "--expect-stage", source.stage, "--expect-dialect", "high_level")
    output = tmp_path / "compiled"
    _cli("resume" if resume else "compile", "--input", edited, *target, "--output", output)
    _cli("artifact", "verify", output)
    result = ir.load_module(output / "ir" / "final.py")
    assert not result.metadata.get("single_gpu_ordinary_decode")
    partial = result.node_map[f"{attention.id}.partial"]
    assert partial.metadata["lowered_from"] == "ftt.paged_attention_partial"
    if "execution_mesh" in domain:
        assert node_execution_mesh(partial) == ir.ExecutionMesh.fixed((4,))
    else:
        assert partial.metadata["kernel_program_kind"] == "persistent"
    if resume:
        peer = result.node_map["ordinary_attention"]
        assert peer.metadata["lowered_from"] == "ftt.paged_attention_split"
        assert peer.metadata["kernel_program_kind"] == "ordinary"
