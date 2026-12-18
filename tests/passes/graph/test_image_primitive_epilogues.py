# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from flagmega import ir
from flagmega.ir.ops.nn.tensor.image_primitives import CausalConvFrame, RowNormalize


def test_image_primitive_epilogues_preserve_bfloat16_rounding():
    class Graph(ir.Module):
        def forward(self):
            x = self.input("x", ir.tensor_type("bfloat16", (5, 7, 16)))
            w = self.input("w", ir.tensor_type("bfloat16", (3, 3, 16, 16)))
            b = self.input("b", ir.tensor_type("bfloat16", (16,)))
            conv = ir.F.nn.causal_conv_frame(x, w, b, x, weight_layout="hwio")
            norm = ir.F.nn.row_normalize(conv, b, mode="l2_scaled", epsilon=1e-6, apply_silu=True)
            self.function("main", (x, w, b), (norm,))

    module = Graph(dialect="high_level", stage="imported", entry="main").build()
    conv, norm = (next(node for node in module.nodes if node.op == op)
                  for op in ("nn.causal_conv_frame", "nn.row_normalize"))
    generator = torch.Generator().manual_seed(22)
    x, w, b = [torch.randn(shape, generator=generator).bfloat16()
               for shape in ((5, 7, 16), (3, 3, 16, 16), (16,))]
    context = SimpleNamespace(torch=torch)
    result = CausalConvFrame.evaluate(conv, (x, w, b, x), context)
    reference = torch.nn.functional.conv2d(
        x.movedim(-1, 0)[None], w.permute(3, 2, 0, 1), b, padding=1)[0].movedim(0, -1)
    torch.testing.assert_close(result, (reference.float() + x.float()).bfloat16(), rtol=0, atol=0)
    normalized = RowNormalize.evaluate(norm, (result, b), context)
    reference = (result.float() / result.float().norm(dim=-1, keepdim=True).clamp_min(1e-6)).bfloat16()
    reference = ((reference * 4) * b).float()
    torch.testing.assert_close(normalized, (reference * reference.sigmoid()).bfloat16(), rtol=0, atol=0)


def test_pack_temporal_tap_and_fuse_only_unshared_epilogues():
    from flagmega.evaluator import DictWeightResolver, TorchEvaluator, materialize_constant_assets
    from flagmega.passes.core.constants import freeze_constant_islands
    from flagmega.passes.graph.tensor.prepare_image_primitives import prepare_image_primitives

    class Graph(ir.Module):
        def forward(self):
            f = ir.F
            x = self.input("x", ir.tensor_type("bfloat16", (3, 5, 16)), id="x")
            w = self.weight("w", ir.tensor_type("bfloat16", (16, 16, 3, 3, 3)), source="memory", key="w", id="w")
            b = f.builtin.splat_const(ir.tensor_type("bfloat16", (16,)), 0.1)
            norm = f.nn.row_normalize(x, b, mode="l2_scaled", epsilon=1e-6, name="norm")
            act = f.math.silu(norm, name="act")
            first = f.nn.causal_conv_frame(act, w, b, name="first")
            summed = f.math.add(x, first, name="sum")
            second = f.nn.causal_conv_frame(summed, w, b, name="second")
            dependent_skip = f.math.mul(second, x)
            third = f.math.add(second, dependent_skip, name="dependent_sum")
            self.function("main", (x,), (third,))

    source = Graph(dialect="high_level", stage="imported", entry="main").build()
    rewritten = prepare_image_primitives(source)
    assert rewritten.node_map["act"].attrs["apply_silu"] is True
    assert rewritten.node_map["sum"].inputs[-1] == "x"
    assert rewritten.node_map["sum"].attrs["weight_layout"] == "hwio"
    assert rewritten.node_map["sum"].inputs[1] == rewritten.node_map["second"].inputs[1]
    assert rewritten.node_map["dependent_sum"].op == "math.add"
    assert {"first", "norm"}.isdisjoint(rewritten.node_map)
    assert prepare_image_primitives(rewritten) == rewritten

    frozen = freeze_constant_islands(rewritten)
    generator = torch.Generator().manual_seed(79)
    w = torch.randn((16, 16, 3, 3, 3), generator=generator).bfloat16()
    x = torch.randn((3, 5, 16), generator=generator).bfloat16()
    weights = DictWeightResolver({"w": w})
    packed_id = frozen.node_map["sum"].inputs[1]
    torch.testing.assert_close(materialize_constant_assets(frozen, weights)[packed_id],
                               w[:, :, -1].permute(2, 3, 1, 0), atol=0, rtol=0)
    evaluator = TorchEvaluator(weights)
    baseline, = evaluator.run(source, {"x": x})
    actual, = evaluator.run(rewritten, {"x": x})
    torch.testing.assert_close(actual, baseline, atol=0, rtol=0)


@pytest.mark.parametrize("length,variant,tasks", [(33, "local", 66), (129, "sm120_chunked", 30)])
def test_wide_sm120_sequence_attention(tmp_path, capsys, length, variant, tasks):
    import json

    from flagmega import cli
    from flagmega.evaluator import DictWeightResolver, TorchEvaluator

    names = ("q", "k", "v")
    shapes = ((length, 2, 300), (65, 1, 300), (65, 1, 300))

    class Graph(ir.Module):
        def forward(self):
            inputs = tuple(self.input(name, ir.tensor_type("bfloat16", shape), id=name)
                           for name, shape in zip(names, shapes, strict=True))
            out = ir.F.nn.sequence_attention(*inputs, name="attention")
            self.function("main", inputs, (out,))

    mesh = ir.ExecutionMesh.fixed(1).to_data()
    source = Graph(dialect="high_level", stage="imported", entry="main",
                   metadata={"execution_mesh": mesh, "kernel_program_kind": "ordinary"}).build()
    checkpoint = ir.emit_module(source, tmp_path / "imported.py")
    artifact = tmp_path / "artifact"

    def run(*args):
        assert cli.main([*map(str, args), "--json"]) == 0
        return json.loads(capsys.readouterr().out)

    run("verify", checkpoint, "--expect-stage", "imported", "--expect-dialect", "high_level")
    run("compile", "--input", checkpoint, "--target", "nvidia-sm120", "--codegen-backend", "triton",
        "--emit-executable", "--output", artifact)
    run("verify", artifact / "ir/final.py", "--expect-stage", "bufferized_tir",
        "--expect-dialect", "bufferized_tir")
    verified = run("artifact", "verify", artifact)["artifact"]
    codegen = verified["codegen"]
    assert any(event.get("variant") == variant for event in codegen["entry_events"])
    assert codegen["kernels"][0]["grid"] == [tasks, 1, 1]

    generator = torch.Generator().manual_seed(13)
    inputs = {name: torch.randn(shape, generator=generator).bfloat16()
              for name, shape in zip(names, shapes, strict=True)}
    q, k, v = [value.transpose(0, 1).float() for value in inputs.values()]
    probabilities = ((q @ k.transpose(-1, -2)) / (300 ** 0.5)).softmax(-1)
    expected = (probabilities @ v).transpose(0, 1).bfloat16()
    actual, = TorchEvaluator(DictWeightResolver({})).run(source, inputs)
    torch.testing.assert_close(actual, expected, atol=0.004, rtol=0.012)


@pytest.mark.parametrize("rows", [255, 256, 4096])
@pytest.mark.parametrize("family,pointers,outputs,casts", [
    ("gated_residual_add", ("x", "update", "gate"), ("out",),
     ("product = product.to(tl.bfloat16)",)),
    ("gated_residual_norm_scale", ("x", "update", "gate", "scale"), ("res", "out"),
     ("product = product.to(tl.bfloat16)", "r = residual.to(tl.float32)", "norm = norm.to(tl.bfloat16)")),
    ("strided_swiglu", ("x", "up"), ("out",), ("activated = activated.to(tl.bfloat16)",)),
])
def test_fused_epilogue_intermediate_rounding(rows, family, pointers, outputs, casts):
    from flagmega.codegen.triton.renderers.tensor.static_tensor import fused_tensor_fields
    from flagmega.codegen.triton.templates import KernelTemplateSpec, TritonTemplateRegistry

    shape = (rows, 128)
    input_shapes = tuple((128,) if name in ("gate", "scale") else shape for name in pointers)
    fields = fused_tensor_fields(family, input_shapes, pointers, (shape,) * len(outputs),
                                 outputs, ("True",) * len(outputs), {"epsilon": 1e-6})
    call = dict(fields, family=family, symbol="kernel", signature="")
    rendered = TritonTemplateRegistry().render_kernel(
        KernelTemplateSpec(family, "local"),
        {"render_calls": [call], "tasks_per_owner": fields["tasks"], "single_owner_cta_tasks": True},
    )
    source = rendered.source
    round_intermediates = family != "strided_swiglu" or rows < 256
    for cast in casts:
        assert (cast in source) is round_intermediates
