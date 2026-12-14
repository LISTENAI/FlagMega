# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""GGUF projections apply the Q8_1 rounding to the activation operand."""

import numpy as np
import pytest
import torch

from flagmega import ir as fm
from flagmega.evaluator import DictWeightResolver, TorchEvaluator
from tests.codegen.triton.kernels.block_fp8.test_dequantized_runtime import _artifact, _require_sm90, _run
from tests.data.iq4 import packed_rows


def _projection(encoding, precision="ggml_q8_1"):
    if encoding == "Q5_K":
        # Zero weight codes isolate the affine minimum correction. Use a different
        # minimum in every group, including the ones split across header bytes.
        minima = np.array([1, 3, 5, 7, 23, 41, 53, 63], dtype=np.uint8)
        packed = np.zeros((32, 176), dtype=np.uint8)
        packed[:, 2:4] = np.frombuffer(np.float16(0.125).tobytes(), dtype=np.uint8)
        packed[:, 8:12] = minima[:4] | ((minima[4:] >> 4) << 6)
        packed[:, 12:16] = (minima[4:] & 15) << 4
        decoded = np.broadcast_to(np.repeat(-0.125 * minima, 32), (32, 256)).astype(np.float32)
    else:
        packed, decoded = packed_rows(encoding, rows=32, blocks=1)
    activation = np.arange(256, dtype=np.float32).reshape(1, -1) / 37.0 - 2.0
    activation[:, :32] = 0.0
    activation[:, 32:35] = [1.0, 0.5 / 127, -0.5 / 127]
    groups = activation.reshape(-1, 32)
    maximum = np.max(np.abs(groups), axis=1, keepdims=True)
    fp32 = precision == "ggml_q8_1_fp32"
    if fp32 or precision == "ggml_q8_1_ds4":
        inverse = np.float32(127) / np.where(maximum > 0, maximum, np.float32(1))
        scales = np.where(maximum > 0, np.float32(1) / inverse, np.float32(0))
        divided = groups * inverse
    else:
        scales = maximum / np.float32(127)
        divided = groups / np.where(scales > 0, scales, np.float32(1))
    magnitude = np.abs(divided)
    integer = np.floor(magnitude)
    codes = np.copysign(integer + (magnitude - integer >= 0.5), divided)
    narrow_scales = scales.astype(np.float16).astype(np.float32)
    if encoding == "Q5_K":
        sums = codes.sum(axis=1, keepdims=True) * scales
        narrow_sums = sums.astype(np.float16).astype(np.float32)
        wide = sums.T @ (-0.125 * minima)
        narrow = narrow_sums.T @ (-0.125 * minima)
        implicit = (codes * narrow_scales).sum(axis=1) @ (-0.125 * minima)
        assert np.max(np.abs(wide - narrow)) > 0.01
        assert np.max(np.abs(narrow - implicit)) > 0.01
        expected = np.broadcast_to(wide if fp32 else narrow, (1, 32)).copy().astype(np.float32)
    else:
        operand = (codes * (scales if fp32 else narrow_scales)).reshape(1, -1)
        expected = operand @ decoded.reshape(32, 256).T
        if fp32:
            narrow = (codes * narrow_scales).reshape(1, -1) @ decoded.reshape(32, 256).T
            assert np.max(np.abs(expected - narrow)) > 0.01
    assert np.max(np.abs(expected - activation @ decoded.reshape(32, 256).T)) > 0.01
    values = {"value": torch.from_numpy(activation), "weight": torch.from_numpy(packed),
              "scale": torch.ones((32, 1))}

    class Projection(fm.Module):
        def forward(self):
            operands = tuple(self.input(name, fm.tensor_type(str(t.dtype).removeprefix("torch."), t.shape), id=name)
                             for name, t in values.items())
            output = fm.F.math.block_scaled_matmul(*operands, weight_block_n=1, weight_block_k=256,
                                                   weight_encoding=encoding, activation_quantization=precision)
            self.function("main", operands, (output,))

    return Projection(dialect="high_level", stage="imported", entry="main").build(), values, torch.from_numpy(expected)


@pytest.mark.parametrize("encoding", ["IQ4_XS", "Q4_K"])
def test_native_q8_1_reference(encoding):
    module, values, expected = _projection(encoding)
    actual, = TorchEvaluator(DictWeightResolver({})).run(module, values)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("encoding", ["IQ4_XS", "Q4_K"])
@pytest.mark.gpu
def test_native_q8_1_simt(tmp_path, encoding):
    _require_sm90()
    module, values, expected = _projection(encoding)
    path = _artifact(tmp_path, module, "tir.block_fp8.simt")
    actual = _run(path, values, (1, 32), "float32")
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("encoding", ["IQ4_XS", "Q5_K"])
def test_native_q8_1_fp32_reference(encoding):
    module, values, expected = _projection(encoding, "ggml_q8_1_fp32")
    actual, = TorchEvaluator(DictWeightResolver({})).run(module, values)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("encoding", ["IQ4_XS", "Q5_K"])
@pytest.mark.gpu
def test_native_q8_1_fp32_simt(tmp_path, encoding):
    _require_sm90()
    module, values, expected = _projection(encoding, "ggml_q8_1_fp32")
    path = _artifact(tmp_path, module, "tir.block_fp8.simt")
    actual = _run(path, values, (1, 32), "float32")
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


def test_native_q8_1_ds4_reference():
    module, values, expected = _projection("Q5_K", "ggml_q8_1_ds4")
    actual, = TorchEvaluator(DictWeightResolver({})).run(module, values)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.gpu
def test_native_q8_1_ds4_simt(tmp_path):
    _require_sm90()
    module, values, expected = _projection("Q5_K", "ggml_q8_1_ds4")
    path = _artifact(tmp_path, module, "tir.block_fp8.simt")
    actual = _run(path, values, (1, 32), "float32")
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
