# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import pytest
import torch

from flagmega import ir as fm
from flagmega.compiler import Compiler
from flagmega.evaluator import DictWeightResolver, TorchEvaluator
from flagmega.passes.graph.matmul import form_interleaved_projection as interleaved_projection


def projection_graph(k=256, heads=2, width=16):
    class Projection(fm.Module):
        def forward(self):
            rows = heads * 2 * width
            value = self.input("value", fm.tensor_type("float32", (1, k)), id="value")
            weight = self.input("weight", fm.tensor_type("uint8", (rows, k // 256 * 136)), id="weight")
            scale = self.input("scale", fm.tensor_type("float32", (rows, k // 256)), id="scale")
            projection = fm.F.math.block_scaled_matmul(
                value, weight, scale, weight_encoding="IQ4_XS", weight_block_n=1, weight_block_k=256,
                activation_quantization="ggml_q8_1_fp32", output_data_type="float32",
                name="projection", metadata={"execution_mesh": (1,)},
            )
            grouped = fm.F.tensors.reshape(projection, shape=(1, heads, 2, width))
            fields = [
                fm.F.tensors.reshape(
                    fm.F.tensors.slice(grouped, starts=(index,), ends=(index + 1,), axes=(2,)),
                    shape=(1, heads, width),
                )
                for index in range(2)
            ]
            self.function("main", (value, weight, scale), fields)

    return Projection(
        dialect="high_level", stage="imported", entry="main",
        metadata={},
    ).build()


def projection_inputs(k, rows):
    rng = torch.Generator().manual_seed(1980)
    weight = torch.randint(0, 256, (rows, k // 256, 136), dtype=torch.uint8, generator=rng)
    weight[..., :2] = torch.tensor([0, 4], dtype=torch.uint8)
    return {
        "value": torch.randn((1, k), generator=rng),
        "weight": weight.flatten(1),
        "scale": torch.ones((rows, k // 256)),
    }


def test_folds_q8_projection_before_vectorization():
    imported = projection_graph()
    assert imported.node_map["projection"].op == "math.block_scaled_matmul"
    assert interleaved_projection.form_interleaved_projection(imported) is imported
    decomposed = replace(imported, stage="decomposed")
    formed = interleaved_projection.form_interleaved_projection(decomposed, allow_q8_fp32=True)
    assert formed.node_map["projection"].op == "nn.interleaved_projection"
    assert not any(node.op == "tensors.slice" for node in formed.nodes)

    inputs = projection_inputs(256, 64)
    evaluator = TorchEvaluator(DictWeightResolver({}))
    for actual, expected in zip(evaluator.run(formed, inputs), evaluator.run(imported, inputs), strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    assert decomposed.metadata == {}


@pytest.mark.parametrize("heads,width,k", [(7, 11, 768), (17, 128, 2304)])
def test_interleaved_projection_stage_fuses_without_model_metadata(heads, width, k):
    decomposed = replace(projection_graph(k, heads, width), stage="decomposed", metadata={})
    formed = Compiler().run_stage(decomposed, "form-interleaved-projection").module
    assert formed.node_map["projection"].op == "nn.interleaved_projection"
    assert not any(node.op == "tensors.slice" for node in formed.nodes)
    inputs = projection_inputs(k, heads * 2 * width)
    evaluator = TorchEvaluator(DictWeightResolver({}))
    for actual, expected in zip(evaluator.run(formed, inputs), evaluator.run(decomposed, inputs), strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
