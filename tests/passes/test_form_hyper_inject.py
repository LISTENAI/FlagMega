# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from flagmega import ir as fm
from flagmega.codegen.triton import render_triton_package
from flagmega.compiler import Compiler
from flagmega.evaluator import DictWeightResolver, TorchEvaluator
from flagmega.ir.ops.nn.residual.hyper_inject import HyperInject
from flagmega.passes.graph.residual.form_hyper_inject import form_hyper_inject
from tests.codegen.triton.kernels.gdn_recurrent.recurrent_helpers import recurrent_case


def _example(rows=1):
    class Graph(fm.Module):
        def forward(self):
            def tensor(name, shape, dtype="float32"):
                return self.input(name, fm.tensor_type(dtype, shape), id=name)

            activation = tensor("activation", (rows, 256))
            weight = tensor("weight", (8, 136), "uint8")
            scale = tensor("scale", (8, 1))
            gate = tensor("gate", (rows, 4))
            value = tensor("value", (rows, 8))
            streams = tensor("streams", (rows, 32))
            projection = fm.F.math.block_scaled_matmul(
                activation, weight, scale, name="projection", weight_encoding="IQ4_XS", weight_block_n=1,
                weight_block_k=256, activation_quantization="ggml_q8_1_fp32",
            )

            def quadrants(v):
                products = []
                for i in range(4):
                    coefficient = fm.F.tensors.slice(gate, starts=(i,), ends=(i + 1,), axes=(-1,))
                    products.append(fm.F.math.mul(fm.F.tensors.broadcast_to(coefficient, shape=(rows, 8)), v))
                return fm.F.tensors.concat(*products, axis=-1)

            projected = fm.F.math.add(streams, quadrants(projection))
            injected = fm.F.math.add(quadrants(value), streams)
            repeated = fm.F.tensors.reshape(fm.F.tensors.concat(*(value,) * 4, axis=-1), (rows, 4, 8))
            self.function("main", (activation, weight, scale, gate, value, streams), (projected, injected, repeated))

    return Graph(dialect="high_level", stage="imported", entry="main",
                 metadata={}).build()


def test_fuses_projection_injection_and_repeated_concat():
    imported = _example()
    assert form_hyper_inject(imported) is imported
    decomposed = replace(imported, stage="decomposed")
    formed = form_hyper_inject(decomposed)
    assert formed.node_map["projection"].op == "nn.gated_block_scaled_matmul"
    assert sum(node.op == "nn.hyper_inject" for node in formed.nodes) == 1
    assert sum(node.op == "tensors.broadcast_to" for node in formed.nodes) == 1
    assert not any(node.op == "tensors.concat" for node in formed.nodes)
    metadata_free = form_hyper_inject(replace(decomposed, metadata={}))
    assert metadata_free.nodes == formed.nodes

    rng = torch.Generator().manual_seed(28)
    weight = torch.randint(0, 256, (8, 136), dtype=torch.uint8, generator=rng)
    weight[:, :2] = torch.tensor([0, 4], dtype=torch.uint8)
    values = {"weight": weight, "scale": torch.ones(8, 1)}
    for name, width in (("activation", 256), ("gate", 4), ("value", 8), ("streams", 32)):
        values[name] = torch.randn((1, width), generator=rng)
    evaluator = TorchEvaluator(DictWeightResolver({}))
    for actual, expected in zip(evaluator.run(formed, values), evaluator.run(imported, values), strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_hoists_attention_output_gate_before_qkvz_and_recurrent():
    _, recurrent_attrs, recurrent_types, _ = recurrent_case(tokens=1, dimension=64)

    class Graph(fm.Module):
        def forward(self):
            parameters = []

            def tensor(name, value_type):
                parameter = self.input(name, value_type, id=name)
                parameters.append(parameter)
                return parameter

            def project(name, source, rows):
                weight = tensor(f"{name}_weight", fm.tensor_type("uint8", (rows, 136)))
                scale = tensor(f"{name}_scale", fm.tensor_type("float32", (rows, 1)))
                return fm.F.math.block_scaled_matmul(
                    source, weight, scale, name=name, weight_encoding="IQ4_XS", weight_block_n=1,
                    weight_block_k=256, activation_quantization="ggml_q8_1_fp32",
                )

            activation = tensor("activation", fm.tensor_type("float32", (1, 256)))
            inputs = {name: tensor(name, value_type) for name, value_type in recurrent_types.items()
                      if name != "qkv"}
            attn_hc_down = project("attn_hc_down", activation, 260)
            mixed = fm.F.tensors.slice(attn_hc_down, starts=(0,), ends=(256,), axes=(-1,))
            qkvz = project("qkvz", mixed, 512)
            inputs["qkv"] = fm.F.tensors.cast(qkvz, dtype="bfloat16")
            recurrent = fm.F.nn.gated_delta_net_recurrent_core(**inputs, **recurrent_attrs, name="recurrent")
            recurrent_value = fm.F.tensors.cast(fm.F.tensors.get_item(recurrent, 0), dtype="float32")
            projection = project("attention_output", recurrent_value, 8)

            sliced = fm.F.tensors.slice(attn_hc_down, starts=(256,), ends=(260,), axes=(-1,), name="gate_slice")
            scale = fm.F.builtin.splat_const(sliced.type, 0.25, name="gate_input_scale")
            scaled = fm.F.math.mul(sliced, scale, name="gate_scaled")
            sigmoid = fm.F.math.sigmoid(scaled, name="gate_sigmoid")
            factor = fm.F.builtin.splat_const(sliced.type, 2, name="gate_output_scale")
            gate = fm.F.math.mul(sigmoid, factor, name="gate")
            products = []
            for i in range(4):
                coefficient = fm.F.tensors.slice(gate, starts=(i,), ends=(i + 1,), axes=(-1,))
                products.append(fm.F.math.mul(fm.F.tensors.broadcast_to(coefficient, shape=(1, 8)), projection))
            extra = fm.F.tensors.slice(recurrent_value, starts=(0,), ends=(4,), axes=(-1,))
            extra = fm.F.math.mul(extra, factor)
            self.function("main", tuple(parameters), (fm.F.tensors.concat(*products, axis=-1), extra))

    module = Graph(dialect="high_level", stage="decomposed", entry="main",
                   metadata={}).build()
    formed = form_hyper_inject(module)
    projection = formed.node_map["attention_output"]
    assert projection.op == "nn.gated_block_scaled_matmul"
    assert projection.inputs[-1] == "gate"
    order = [node.id for node in formed.nodes]
    start = order.index("attn_hc_down") + 1
    chain = ["gate_slice", "gate_input_scale", "gate_scaled", "gate_sigmoid", "gate"]
    assert order[start:start + len(chain)] == chain
    assert order.index("gate_output_scale") < start
    assert order.index("gate") < order.index("qkvz") < order.index("recurrent")

    compiler = Compiler()
    proposed = compiler.run_stage(replace(formed, stage="call_invariants_hoisted"), "propose-vectorization").module
    vectorized = compiler.run_stage(proposed, "apply-vectorization").module
    order = [node.id for node in vectorized.nodes]
    gate = vectorized.node_map["attention_output"].inputs[-1]
    assert order.index("attn_hc_down") < order.index(gate) < order.index("qkvz") < order.index("recurrent")


def test_hyper_inject_numpy_keeps_packed_stream_layout():
    streams = np.arange(64, dtype=np.float32).reshape(2, 8, 4)
    value = np.arange(16, dtype=np.float32).reshape(2, 2, 4)
    gate = np.arange(8, dtype=np.float32).reshape(2, 4) - 2
    result = HyperInject.materialize_numpy(SimpleNamespace(attrs={}), (streams, value, gate), SimpleNamespace(numpy=np))
    for quadrant in range(4):
        np.testing.assert_array_equal(result[:, quadrant * 2:(quadrant + 1) * 2],
                                      streams[:, quadrant * 2:(quadrant + 1) * 2] + value * gate[:, quadrant, None, None])


def test_hyper_inject_renders_separately_rounded_operations(tmp_path):
    class Injection(fm.Module):
        def forward(self):
            streams = self.input("streams", fm.tensor_type("float32", (1, 32)))
            value = self.input("value", fm.tensor_type("float32", (1, 8)))
            gate = self.input("gate", fm.tensor_type("float32", (1, 4)))
            self.function("main", (streams, value, gate), (fm.F.nn.hyper_inject(streams, value, gate),))

    module = Injection(dialect="high_level", stage="imported", entry="main").build()
    package = render_triton_package(Compiler().compile(module).module, tmp_path)
    source = (tmp_path / package["source"]).read_text()
    assert source.index('"mul.rn.f32 $0, $1, $2;"') < source.index('"add.rn.f32 $0, $1, $2;"')


@pytest.mark.parametrize("tokens,gates,width", [(2, 2, 13), (3, 8, 17), (fm.DimVar("tokens", 2, 2048), 4, 13)])
def test_hyper_inject_and_repeated_concat_follow_gate_shape(tokens, gates, width):
    class Graph(fm.Module):
        def forward(self):
            value = self.input("value", fm.tensor_type("float32", (tokens, width)))
            gate = self.input("gate", fm.tensor_type("float32", (tokens, gates)))
            stream = self.input("stream", fm.tensor_type("float32", (tokens, gates * width)))
            parts = []
            for i in range(gates):
                score = fm.F.tensors.slice(gate, starts=(i,), ends=(i + 1,), axes=(1,))
                parts.append(fm.F.math.mul(value, fm.F.tensors.broadcast_to(score, shape=(tokens, width))))
            injected = fm.F.math.add(stream, fm.F.tensors.concat(*parts, axis=1))
            repeated = fm.F.tensors.reshape(fm.F.tensors.concat(*(value,) * gates, axis=1),
                                             (tokens, gates, width))
            self.function("main", (value, gate, stream), (injected, repeated))

    source = Graph(dialect="high_level", stage="decomposed", entry="main", metadata={}).build()
    formed = form_hyper_inject(source)
    assert sum(node.op == "nn.hyper_inject" for node in formed.nodes) == 1
    assert sum(node.op == "tensors.broadcast_to" for node in formed.nodes) == 1
    assert not any(node.op == "tensors.concat" for node in formed.nodes)
    rng = torch.Generator().manual_seed(83)
    rows = 32 if isinstance(tokens, fm.DimVar) else tokens
    inputs = {name: torch.randn((rows, cols), generator=rng)
              for name, cols in (("value", width), ("gate", gates), ("stream", gates * width))}
    evaluator = TorchEvaluator(DictWeightResolver({}))
    for actual, expected in zip(evaluator.run(formed, inputs), evaluator.run(source, inputs), strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("rows", [8, fm.DimVar("small_t", 1, 16), fm.DimVar("prefill", 2, 2048)])
def test_forms_hyper_inject_for_batched_rows(rows):
    formed = form_hyper_inject(replace(_example(rows), stage="decomposed"))
    assert formed.node_map["projection"].op == "math.block_scaled_matmul"
    assert sum(node.op == "nn.hyper_inject" for node in formed.nodes) == 2
    assert all(node.op != "tensors.concat" for node in formed.nodes)
