# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""The native Q6_K integer dot product is an explicit SM90 choice."""

import pytest
import torch

from flagmega import ir as fm
from flagmega.codegen.triton import render_triton_package
from flagmega.compiler import Compiler
from flagmega.evaluator import DictWeightResolver, TorchEvaluator
from flagmega.selection import apply_plan, override_plan
from tests.codegen.triton.kernels.block_fp8.test_dequantized_runtime import _artifact, _require_sm90, _run

CANDIDATE = "tir.block_fp8.q6_k_dp4a"


def _projection(precision="ggml_q8_1"):
    class Projection(fm.Module):
        def forward(self):
            value = self.input("value", fm.tensor_type("float32", (1, 512)), id="value")
            weight = self.input("weight", fm.tensor_type("uint8", (32, 420)), id="weight")
            scale = self.input("scale", fm.tensor_type("float32", (32, 2)), id="scale")
            result = fm.F.math.block_scaled_matmul(
                value, weight, scale, weight_encoding="Q6_K", weight_block_n=1, weight_block_k=256,
                activation_quantization=precision, name="projection", metadata={"execution_mesh": (1,)},
            )
            self.function("main", (value, weight, scale), (result,))

    return Projection(dialect="high_level", stage="imported", entry="main",
                      metadata={"tokens_per_call": 1}).build()


def test_explicit_q6_k_dp4a_keeps_native_task_geometry(tmp_path):
    compiler = Compiler()
    proposed = compiler.compile(_projection(), stop_after="propose-tir").module
    point = next(point for point in proposed.selection_points if point.id == "tir.projection")
    assert point.default_candidate == "tir.block_fp8.q6_k_dp4a_q8"
    assert "tir.block_fp8.simt" in {candidate.id for candidate in point.candidates}
    assert CANDIDATE in {candidate.id for candidate in point.candidates}
    selected = apply_plan(proposed, override_plan(proposed, ((point.id, CANDIDATE),)))
    packaged = render_triton_package(compiler.compile(selected).module, tmp_path)
    kernel, = packaged["kernels"]
    assert kernel["grid"] == [4, 1, 1]
    assert kernel["num_warps"] == 2
    assert kernel["requires_grid_wide_sync"] is False
    source = (tmp_path / packaged["source"]).read_text()
    assert "dp4a" in source


def test_q6_k_dp4a_requires_q8_1():
    proposed = Compiler().compile(_projection("ggml_q8_1_fp32"), stop_after="propose-tir").module
    point = next(point for point in proposed.selection_points if point.id == "tir.projection")
    assert CANDIDATE not in {candidate.id for candidate in point.candidates}


@pytest.mark.gpu
def test_q6_k_dp4a_uses_signed_codes_and_scales(tmp_path):
    _require_sm90()
    module = _projection()
    generator = torch.Generator().manual_seed(621)
    value = torch.randn((1, 512), generator=generator)
    value[:, :32] = 0
    weight = torch.randint(0, 256, (32, 2, 210), dtype=torch.uint8, generator=generator)
    weight[:, 0, 208:210] = torch.tensor([0, 36], dtype=torch.uint8)
    weight[:, 1, 208:210] = torch.tensor([0, 160], dtype=torch.uint8)
    values = {"value": value, "weight": weight.reshape(32, 420), "scale": torch.ones((32, 2))}
    expected, = TorchEvaluator(DictWeightResolver({})).run(module, values)
    storage = torch.empty(weight.numel() + 1, dtype=torch.uint8, device="cuda")
    unaligned = storage[1:].reshape(32, 420)
    unaligned.copy_(values["weight"])
    values["weight"] = unaligned
    actual = _run(_artifact(tmp_path, module, CANDIDATE), values, (1, 32), "float32")
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-4)
