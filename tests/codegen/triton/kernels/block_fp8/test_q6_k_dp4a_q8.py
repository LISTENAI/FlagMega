# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""The prepared Q6_K variant owns two independent launches."""

import pytest
import torch

from flagmega import ir as fm
from flagmega.codegen.triton import render_triton_package
from flagmega.compiler import Compiler
from flagmega.evaluator import DictWeightResolver, TorchEvaluator
from flagmega.options import CompileOptions
from flagmega.selection import apply_plan, override_plan
from tests.codegen.triton.kernels.block_fp8.test_dequantized_runtime import _artifact, _run

CANDIDATE = "tir.block_fp8.q6_k_dp4a_q8"


def projection(k=512, n=32, *, paired=False):
    class Projection(fm.Module):
        def forward(self):
            value = self.input("value", fm.tensor_type("float32", (1, k)), id="value")
            weight = self.input("weight", fm.tensor_type("uint8", (n, k // 256 * 210)), id="weight")
            scale = self.input("scale", fm.tensor_type("float32", (n, k // 256)), id="scale")
            result = fm.F.math.block_scaled_matmul(
                value, weight, scale, weight_encoding="Q6_K", weight_block_n=1, weight_block_k=256,
                activation_quantization="ggml_q8_1", paired_swiglu=paired, name="projection",
                metadata={"execution_mesh": (1,)},
            )
            self.function("main", (value, weight, scale), (result,))

    return Projection(dialect="high_level", stage="imported", entry="main",
                      metadata={"tokens_per_call": 1}).build()


@pytest.mark.parametrize("warps,cap", [(4, 48), (4, 56), (4, 64), (2, 64), (2, 56), (8, 48)])
def test_prepared_q6_k_geometry(tmp_path, warps, cap):
    compiler = Compiler()
    proposed = compiler.compile(projection(), stop_after="propose-tir").module
    point = next(point for point in proposed.selection_points if point.id == "tir.projection")
    assert point.default_candidate == "tir.block_fp8.q6_k_dp4a_q8"
    assert "tir.block_fp8.simt" in {candidate.id for candidate in point.candidates}
    assert CANDIDATE in {candidate.id for candidate in point.candidates}
    geometry = f"{CANDIDATE}.warps-{warps}-maxnreg-{cap}"
    selected = apply_plan(proposed, override_plan(proposed, (
        (point.id, CANDIDATE), ("launch.projection", geometry),
    )))
    packaged = render_triton_package(compiler.compile(selected).module, tmp_path)
    prepare, gemv = packaged["kernels"]
    assert prepare["grid"] == gemv["grid"] == [4, 1, 1]
    assert prepare["num_warps"] == 4 and gemv["num_warps"] == warps
    assert gemv["maxnreg"] == cap
    assert all(kernel["requires_grid_wide_sync"] is False for kernel in (prepare, gemv))


@pytest.mark.gpu
@pytest.mark.parametrize(("k", "n", "offset", "paired"), [
    (512, 32, 0, False), (512, 32, 1, False), (2048, 256, 0, False), (2048, 256, 1, False),
    pytest.param(2048, 32, 0, True, id="paired-swiglu"),
])
def test_prepared_q6_k_parity(tmp_path, k, n, offset, paired):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((9, 0), (12, 0)):
        pytest.skip("CUDA SM90 or SM120 is required")
    target = "nvidia-sm120" if torch.cuda.get_device_capability() == (12, 0) else "nvidia-sm90"
    module = projection(k, n, paired=paired)
    generator = torch.Generator().manual_seed(621)
    value = torch.randn((1, k), generator=generator)
    value[:, :32] = 0
    weight = torch.randint(0, 256, (n, k // 256, 210), dtype=torch.uint8, generator=generator)
    weight[:, ::2, 208:210] = torch.tensor([0, 36], dtype=torch.uint8)
    weight[:, 1::2, 208:210] = torch.tensor([0, 160], dtype=torch.uint8)
    values = {"value": value, "weight": weight.reshape(n, -1), "scale": torch.ones((n, k // 256))}
    expected, = TorchEvaluator(DictWeightResolver({})).run(module, values)
    storage = torch.empty(weight.numel() + offset, dtype=torch.uint8, device="cuda")
    packed = storage[offset:].reshape(n, -1)
    packed.copy_(values["weight"])
    values["weight"] = packed
    options = CompileOptions(target=target, codegen_backend="triton")
    actual = _run(_artifact(tmp_path, module, CANDIDATE, options=options, target=target),
                  values, (1, n // 2 if paired else n), "float32")
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-4)
