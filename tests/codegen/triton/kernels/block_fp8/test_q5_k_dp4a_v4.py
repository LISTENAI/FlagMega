# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Swizzled Q5_K GEMV preserves the DS4 and K128 reduction boundaries."""

import pytest
import torch

from flagmega import ir as fm
from flagmega.codegen.triton import render_triton_package
from flagmega.compiler import Compiler
from flagmega.evaluator import DictWeightResolver, TorchEvaluator
from flagmega.selection import apply_plan, override_plan
from tests.codegen.triton.kernels.block_fp8.test_dequantized_runtime import _artifact, _require_sm90, _run
from tests.codegen.triton.kernels.block_fp8.test_native_q8_1 import _projection as affine_case

CANDIDATE = "tir.block_fp8.q5_k_dp4a_v4"
WIDTH = 192
GEOMETRIES = [("", 24, 8), ("_t32w16", 32, 16), ("_t16w8", 16, 8),
              ("_t32w8", 32, 8), ("_t16w16", 16, 16)]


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
def test_q5_k_dp4a_v4_selection_and_lowering(tmp_path, k, suffix, tile, warps):
    candidate = CANDIDATE + suffix
    compiler = Compiler()
    proposed = compiler.compile(_projection(k), stop_after="propose-tir").module
    point = next(point for point in proposed.selection_points if point.id == "tir.projection")
    assert point.default_candidate.startswith("tir.block_fp8.q5_k_dp4a_v4")
    assert "tir.block_fp8.simt" in {candidate.id for candidate in point.candidates}
    assert candidate in {choice.id for choice in point.candidates}
    if suffix == "_t32w16":
        parameters = next(choice.parameters for choice in point.candidates if choice.id == candidate)
        assert parameters["dp4a_cache"] == ".cs"
        assert parameters["dp4a_vector_header"] is True
        assert parameters["dp4a_prefetch"] == "l1"
        assert parameters["dp4a_pipeline"] is True
    selected = apply_plan(proposed, override_plan(proposed, (
        (point.id, candidate), ("launch.projection", f"{candidate}.maxnreg-64"),
    )))
    packaged = render_triton_package(compiler.compile(selected).module, tmp_path)
    kernel, = packaged["kernels"]
    assert kernel["grid"] == [WIDTH // tile, 1, 1]
    assert kernel["num_warps"] == warps
    assert kernel["maxnreg"] == 64
    assert kernel["requires_grid_wide_sync"] is False
    source = (tmp_path / packaged["source"]).read_text()
    assert "_flagmega_q5_k_dp4a_v4_tile(" in source
    lines = [line.strip() for line in source.splitlines() if line.strip()]
    definition = next(i for i, line in enumerate(lines) if line.startswith("def _flagmega_main_call_0_projection("))
    assert lines[definition - 1] == "@triton.jit"


@pytest.mark.parametrize(("k", "precision"), [
    (256, "ggml_q8_1_ds4"), (2560, "ggml_q8_1_ds4"), (512, "ggml_q8_1_fp32"),
])
def test_q5_k_dp4a_v4_requires_supported_ds4_width(k, precision):
    proposed = Compiler().compile(_projection(k, precision), stop_after="propose-tir").module
    point = next(point for point in proposed.selection_points if point.id == "tir.projection")
    assert not any(candidate.id.startswith(CANDIDATE) for candidate in point.candidates)


@pytest.mark.gpu
@pytest.mark.parametrize("k", [512, 2048])
@pytest.mark.parametrize("suffix", ["", "_t32w16"])
def test_q5_k_dp4a_v4_matches_evaluator_and_simt(tmp_path, k, suffix):
    _require_sm90()
    blocks = k // 256
    _, affine, _ = affine_case("Q5_K", "ggml_q8_1_ds4")
    generator = torch.Generator().manual_seed(529)
    value = torch.randn((1, k), generator=generator) + 1
    value[:, :256] = affine["value"]
    value[:, 256:320] = 0
    # The rounded reciprocal of amax / 127 crosses a half-integer here.
    value[:, 288:290] = torch.tensor([4.985723, 4.4164867])
    weight = torch.randint(0, 256, (WIDTH, blocks, 176), dtype=torch.uint8, generator=generator)
    weight[:, :, :4] = torch.tensor([0, 28, 0, 20], dtype=torch.uint8)
    weight[:8] = affine["weight"][:8, None, :]
    values = {"value": value, "weight": weight.reshape(WIDTH, -1), "scale": torch.ones((WIDTH, blocks))}
    module = _projection(k)
    expected, = TorchEvaluator(DictWeightResolver({})).run(module, values)
    baseline = _run(_artifact(tmp_path / "simt", module, "tir.block_fp8.simt"), values, (1, WIDTH), "float32")
    artifact = _artifact(tmp_path / "direct", module, CANDIDATE + suffix)
    storage = torch.empty(weight.numel() + 1, dtype=torch.uint8, device="cuda")
    unaligned = storage[1:].reshape_as(values["weight"])
    unaligned.copy_(values["weight"])
    assert unaligned.data_ptr() % 16 == 1
    for operand in (values["weight"], unaligned):
        actual = _run(artifact, {**values, "weight": operand}, (1, WIDTH), "float32")
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(actual, baseline, rtol=1e-5, atol=1e-5)
