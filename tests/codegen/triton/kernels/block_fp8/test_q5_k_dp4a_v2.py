# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""The warp-shuffle Q5_K GEMV preserves the DS4 and K128 boundaries."""

import pytest
import torch

from flagmega import ir as fm
from flagmega.codegen.triton import render_triton_package
from flagmega.compiler import Compiler
from flagmega.evaluator import DictWeightResolver, TorchEvaluator
from flagmega.selection import apply_plan, override_plan
from tests.codegen.triton.kernels.block_fp8.test_dequantized_runtime import _artifact, _require_sm90, _run
from tests.codegen.triton.kernels.block_fp8.test_native_q8_1 import _projection as affine_case

CANDIDATE = "tir.block_fp8.q5_k_dp4a_warp"
GEOMETRIES = [("", 16, 8), ("_t32w8", 32, 8), ("_t16w4", 16, 4), ("_t8w4", 8, 4)]
WIDTH = 64


def _projection(k, precision="ggml_q8_1_ds4"):
    class Projection(fm.Module):
        def forward(self):
            value = self.input("value", fm.tensor_type("float32", (1, k)), id="value")
            weight = self.input("weight", fm.tensor_type("uint8", (WIDTH, k // 256 * 176)), id="weight")
            scale = self.input("scale", fm.tensor_type("float32", (WIDTH, k // 256)), id="scale")
            result = fm.F.math.block_scaled_matmul(
                value, weight, scale, weight_encoding="Q5_K", weight_block_n=1, weight_block_k=256,
                activation_quantization=precision, name="projection", metadata={"execution_mesh": (1,)},
            )
            self.function("main", (value, weight, scale), (result,))

    return Projection(dialect="high_level", stage="imported", entry="main",
                      metadata={"tokens_per_call": 1}).build()


@pytest.mark.parametrize("k", [512, 2048])
@pytest.mark.parametrize(("suffix", "tile", "warps"), GEOMETRIES)
def test_q5_k_warp_geometry(tmp_path, k, suffix, tile, warps):
    compiler = Compiler()
    proposed = compiler.compile(_projection(k), stop_after="propose-tir").module
    candidate = CANDIDATE + suffix
    point = next(point for point in proposed.selection_points if point.id == "tir.projection")
    assert point.default_candidate.startswith("tir.block_fp8.q5_k_dp4a_v4")
    assert "tir.block_fp8.simt" in {candidate.id for candidate in point.candidates}
    assert candidate in {choice.id for choice in point.candidates}
    selected = apply_plan(proposed, override_plan(proposed, (
        (point.id, candidate), ("launch.projection", f"{candidate}.maxnreg-48"),
    )))
    packaged = render_triton_package(compiler.compile(selected).module, tmp_path)
    kernel, = packaged["kernels"]
    assert kernel["grid"] == [WIDTH // tile, 1, 1]
    assert kernel["num_warps"] == warps
    assert kernel["maxnreg"] == 48
    assert kernel["requires_grid_wide_sync"] is False
    assert "_flagmega_q5_k_dp4a_warp_tile(" in (tmp_path / packaged["source"]).read_text()


@pytest.mark.parametrize(("k", "precision"), [(256, "ggml_q8_1_ds4"), (512, "ggml_q8_1_fp32")])
def test_q5_k_warp_requires_k512_ds4(k, precision):
    proposed = Compiler().compile(_projection(k, precision), stop_after="propose-tir").module
    point = next(point for point in proposed.selection_points if point.id == "tir.projection")
    assert not any(choice.id.startswith(CANDIDATE) for choice in point.candidates)


@pytest.mark.gpu
@pytest.mark.parametrize("k", [512, 2048, 2560])
@pytest.mark.parametrize("suffix", [suffix for suffix, _, _ in GEOMETRIES])
def test_q5_k_warp_matches_evaluator_and_simt(tmp_path, k, suffix):
    _require_sm90()
    blocks = k // 256
    _, affine, _ = affine_case("Q5_K", "ggml_q8_1_ds4")
    generator = torch.Generator().manual_seed(529)
    value = torch.randn((1, k), generator=generator) + 1
    value[:, :256] = affine["value"]
    value[:, 256:288] = 0
    weight = torch.randint(0, 256, (WIDTH, blocks, 176), dtype=torch.uint8, generator=generator)
    weight[:, :, :4] = torch.tensor([0, 28, 0, 20], dtype=torch.uint8)
    weight[:8] = affine["weight"][:8, None, :]
    values = {"value": value, "weight": weight.reshape(WIDTH, -1), "scale": torch.ones((WIDTH, blocks))}
    module = _projection(k)
    expected, = TorchEvaluator(DictWeightResolver({})).run(module, values)
    baseline = _run(_artifact(tmp_path / "simt", module, "tir.block_fp8.simt"), values, (1, WIDTH), "float32")
    v2 = _artifact(tmp_path / "warp", module, CANDIDATE + suffix)
    storage = torch.empty(weight.numel() + 1, dtype=torch.uint8, device="cuda")
    unaligned = storage[1:].reshape_as(values["weight"])
    unaligned.copy_(values["weight"])
    assert unaligned.data_ptr() % 4 == 1
    for operand in (values["weight"], unaligned):
        actual = _run(v2, {**values, "weight": operand}, (1, WIDTH), "float32")
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(actual, baseline, rtol=0, atol=0)
