# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest

from flagmega import ir
from flagmega.ir import F


def _module(value_expansion, *, width=8, convolution=False, residual_epilogue=False):
    class Graph(ir.Module):
        def forward(self):
            grouped = ir.tensor_type("float32", (1, 4, width))
            narrow = ir.tensor_type("float32", (1, width))
            key, query, scale = (self.input(x, grouped, id=x) for x in ("key", "query", "scale"))
            value = self.input("value", narrow, id="value")

            def norm(x):
                stats = F.nn.norm_stats(x, axis=-1, use_mean=False)
                affine = ir.tensor_type("float32", (width,))
                return F.math.mul(
                    F.nn.norm_apply(x, stats, F.builtin.splat_const(affine, 1.0),
                                    F.builtin.splat_const(affine, 0.0), axis=-1,
                                    epsilon=1e-5, use_mean=False),
                    scale,
                )

            dot = F.math.reduce_sum(F.math.mul(norm(key), norm(query)), axes=(-1,), keep_dims=False)
            gate = F.nn.ple_gate(F.math.mul(dot, F.builtin.splat_const(dot.type, width ** -0.5)))
            gate_view = F.tensors.broadcast_to(F.tensors.reshape(gate, (1, 4, 1)), shape=(1, 4, width))
            if value_expansion == "concat":
                value_view = F.tensors.reshape(F.tensors.concat(*((value,) * 4), axis=-1), (1, 4, width))
            else:
                value_view = F.tensors.broadcast_to(F.tensors.reshape(value, (1, 1, width)), shape=(1, 4, width))
            raw = F.tensors.reshape(F.math.mul(gate_view, value_view), (1, 4 * width))
            normalized = F.tensors.reshape(norm(F.tensors.reshape(raw, (1, 4, width))), (1, 4 * width))
            parameters = [key, query, scale, value]
            outputs = [raw, normalized]
            if convolution:
                history = self.input("history", ir.tensor_type("float32", (6, 4 * width)), id="history")
                weight = self.input("weight", ir.tensor_type("float32", (4 * width, 1, 3)), id="weight")
                if residual_epilogue:
                    residual = self.input("residual", raw.type, id="residual")
                    parameters.append(residual)
                conv = F.nn.ple_short_conv(normalized, history, weight, dilation=3)
                parameters.extend((history, weight))
                activated, updated = F.tensors.get_items(conv, 0, 1)
                if residual_epilogue:
                    activated = F.math.add(residual, F.math.add(raw, activated))
                outputs.extend((activated, updated))
            self.function("main", parameters, outputs)

    return Graph(dialect="high_level", stage="dense_routing_formed", entry="main").build()


@pytest.mark.parametrize("value_expansion", ["concat", "broadcast"])
def test_parallel_ple_formation(value_expansion):
    from flagmega.passes.graph.recurrent.form_parallel_ple import form_parallel_ple

    module = _module(value_expansion)
    formed = ir.verify_module(form_parallel_ple(module))
    assert formed.stage == module.stage
    assert sum(n.op == "nn.ple_grouped_gate" for n in formed.nodes) == 1
    assert sum(n.op == "nn.ple_gated_norm" for n in formed.nodes) == 1
    assert all(n.op not in {"nn.ple_gate", "nn.norm_apply"} for n in formed.nodes)


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_ple_short_conv_folds_residuals_in_order(dtype):
    torch = pytest.importorskip("torch")
    from flagmega.evaluator import DictWeightResolver, TorchEvaluator
    from flagmega.passes.graph.recurrent.form_parallel_ple import form_parallel_ple

    class Graph(ir.Module):
        def forward(self):
            narrow = ir.tensor_type(dtype, (1, 4))
            value, first, second = (self.input(name, narrow, id=name) for name in ("value", "first", "second"))
            history = self.input("history", ir.tensor_type(dtype, (2, 4)), id="history")
            weight = self.input("weight", ir.tensor_type(dtype, (4, 1, 3)), id="weight")
            conv = F.nn.ple_short_conv(value, history, weight, dilation=1, name="conv")
            activated, updated = F.tensors.get_items(conv, 0, 1)
            first_sum = F.math.add(first, activated, name="first_sum")
            result = F.math.add(second, first_sum, name="result")
            self.function("main", (value, first, second, history, weight), (result, updated))

    module = Graph(dialect="high_level", stage="dense_routing_formed", entry="main").build()
    formed = ir.verify_module(form_parallel_ple(module))
    conv = formed.node_map["conv"]
    assert conv.inputs == ("value", "history", "weight", "first", "second")
    assert formed.node_map["result"].inputs == (conv.id,)
    assert all(n.op != "math.add" for n in formed.nodes)
    assert form_parallel_ple(formed) == formed

    inputs = {
        "value": torch.ones(1, 4), "history": torch.zeros(2, 4),
        "weight": torch.ones(4, 1, 3), "first": torch.full((1, 4), 2.0**25),
        "second": torch.full((1, 4), -(2.0**25)),
    }
    inputs = {name: tensor.to(getattr(torch, dtype)) for name, tensor in inputs.items()}
    evaluator = TorchEvaluator(DictWeightResolver({}))
    expected = evaluator.run(module, inputs)
    actual = evaluator.run(formed, inputs)
    for result, reference in zip(actual, expected, strict=True):
        assert torch.equal(result.view(torch.uint8), reference.view(torch.uint8))
    assert torch.count_nonzero(actual[0]).item() == 0


@pytest.mark.gpu
def test_parallel_ple_kernel_parity(tmp_path):
    import json
    import subprocess
    import sys

    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (9, 0):
        pytest.skip("CUDA SM90 is required")
    from flagmega.evaluator import DictWeightResolver, TorchEvaluator
    from flagmega.runtime import load

    from flagmega.passes.graph.recurrent.form_parallel_ple import form_parallel_ple

    width = 2048
    module = _module("broadcast", width=width, convolution=True, residual_epilogue=True)
    checkpoint = tmp_path / "grouped.py"
    artifact = tmp_path / "artifact"
    ir.emit_module(form_parallel_ple(module), checkpoint)
    for args in (("verify", checkpoint, "--expect-stage", "dense_routing_formed", "--expect-dialect", "high_level"),
                 ("compile", "--input", checkpoint, "--target", "nvidia-sm90", "--emit-executable",
                  "--output", artifact),
                 ("artifact", "verify", artifact)):
        result = subprocess.run([sys.executable, "-m", "flagmega", *map(str, args), "--json"],
                                capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr
    analysis = subprocess.run([sys.executable, "-m", "flagmega", "analyze", "--artifact", str(artifact), "--json"],
                              capture_output=True, text=True)
    assert analysis.returncode == 0, analysis.stdout + analysis.stderr
    assert json.loads(analysis.stdout)["analysis"]["summary"]["total"] == 0, analysis.stdout

    torch.manual_seed(92)
    shapes = ((1, 4, width), (1, 4, width), (1, 4, width), (1, width),
              (1, 4 * width), (6, 4 * width), (4 * width, 1, 3))
    inputs = tuple(torch.randn(shape, device="cuda") for shape in shapes)
    names = ("key", "query", "scale", "value", "residual", "history", "weight")
    expected = TorchEvaluator(DictWeightResolver({})).run(module, dict(zip(names, inputs, strict=True)))
    with load(artifact, device="cuda:0") as runtime:
        outputs = tuple(torch.empty_like(value) for value in expected)
        runtime.prepare(*inputs, *outputs)
        runtime.run_into(*inputs, *outputs)
        for actual, ref in zip(outputs, expected, strict=True):
            torch.testing.assert_close(actual, ref, atol=1e-5, rtol=0)
        kernels = [getattr(kernel, "prepared", kernel) for kernel in runtime._prepared]
        for kernel in kernels:
            assert "ttg.convert_layout" not in kernel.compiled_kernel.asm["ttgir"]
            assert kernel.resource_report["spill_bytes"] == 0
