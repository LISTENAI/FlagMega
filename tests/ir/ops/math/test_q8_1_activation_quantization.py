# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""q8_1_rne activation quantization is a typed, hashed choice of native IQ4_XS projections."""

from math import ceil

import pytest

from flagmega import ir as fm
from flagmega.errors import CodegenError, IRSchemaError

torch = pytest.importorskip("torch")

N, K = 64, 512


def _module(encoding="IQ4_XS", quantization="q8_1_rne", build="projection", value_dtype="bfloat16"):
    from tests.codegen.triton.kernels.block_fp8.test_amd_native_gguf_gemv import _packed, _scale

    class Graph(fm.Module):

        def forward(self):
            value = self.input("value", fm.tensor_type(value_dtype, (1, K)), id="value")
            if build == "projection":
                weight, scale = _packed(self, "weight", encoding, N, K), _scale(self, "weight_scale", N, K)
                output = fm.F.math.block_scaled_matmul(value, weight, scale, weight_block_n=128, weight_block_k=128,
                                                       weight_encoding=encoding,
                                                       activation_quantization=quantization, name="projection")
                inputs = (value, weight, scale)
            else:
                gate, up = _packed(self, "gate", encoding, N, K), _packed(self, "up", encoding, N, K)
                gate_scale, up_scale = _scale(self, "gate_scale", N, K), _scale(self, "up_scale", N, K)
                output = fm.F.nn.matmul_glu(value, gate, up, gate_scale, up_scale, activation="silu",
                                            weight_block_n=128, weight_block_k=128, gate_weight_encoding=encoding,
                                            up_weight_encoding=encoding, activation_quantization=quantization,
                                            name="glu")
                inputs = (value, gate, up, gate_scale, up_scale)
            self.function("main", inputs, (output, ))

    return Graph(dialect="high_level", stage="imported", entry="main").build()


@pytest.mark.parametrize("build", ["projection", "glu"])
def test_q8_1_rne_is_a_typed_attribute_of_native_iq4_xs_projections(build):
    module = _module(build=build)
    node = next(node for node in module.nodes if node.op in ("math.block_scaled_matmul", "nn.matmul_glu"))
    assert node.attrs["activation_quantization"] == "q8_1_rne"
    # The choice is part of the semantic identity a checkpoint and artifact carry.
    assert module.semantic_hash != _module(build=build, quantization="dynamic_fp8").semantic_hash


@pytest.mark.parametrize("build", ["projection", "glu"])
@pytest.mark.parametrize("encoding", ["Q4_K"])
def test_q8_1_rne_requires_native_iq4_xs_weights(build, encoding):
    with pytest.raises(IRSchemaError, match="q8_1_rne activation quantization requires native IQ4_XS"):
        _module(encoding=encoding, build=build)


def test_q8_1_rne_requires_bf16_activations():
    with pytest.raises(IRSchemaError, match="q8_1_rne activation quantization requires scalar BF16"):
        _module(value_dtype="float32")


def test_fp8_weights_reject_q8_1_rne():
    from flagmega.ir.formats.block_scaled import normalize_block_scaled_precision

    with pytest.raises(IRSchemaError, match="requires native IQ4_XS"):
        normalize_block_scaled_precision({"activation_quantization": "q8_1_rne"}, "BlockScaledMatMul")


def _q8_1_reference(value):
    """Independent q8_1: per-32 amax / 127 as FP16, int8 round half to even."""
    x = value.double().reshape(-1, 32)
    maximum = x.abs().amax(1)
    q = torch.round(x * torch.where(maximum > 0, 127.0 / maximum, torch.zeros_like(maximum))[:, None])
    return (q * (maximum / 127.0).half().double()[:, None]).reshape(value.shape)


def test_q8_1_rne_reference_semantics_dot_the_round_tripped_activations():
    from flagmega.ir.formats.block_scaled import block_scaled_linear
    from tests.codegen.triton.test_gguf_native_quant import _packed_fixture

    packed, dequantized = _packed_fixture("IQ4_XS", rows=N, k=K)
    value = torch.randn(1, K, generator=torch.Generator().manual_seed(7)).bfloat16()
    scale = torch.ones(ceil(N / 128), ceil(K / 128))
    result = block_scaled_linear(value, torch.from_numpy(packed), scale, block_n=128, block_k=128,
                                 weight_encoding="IQ4_XS", activation_quantization="q8_1_rne",
                                 output_dtype=torch.float32)
    expected = _q8_1_reference(value) @ torch.from_numpy(dequantized).double().T
    torch.testing.assert_close(result.double(), expected, rtol=1e-5, atol=1e-5)
    plain = block_scaled_linear(value, torch.from_numpy(packed), scale, block_n=128, block_k=128,
                                weight_encoding="IQ4_XS", output_dtype=torch.float32)
    assert not torch.equal(result, plain)


@pytest.mark.parametrize("build", ["projection", "glu"])
def test_codegen_without_a_q8_template_rejects_a_q8_1_rne_call(tmp_path, build):
    # The default AMD templates dot float activations; they must not silently
    # implement a q8_1_rne call that way.
    from tests.codegen.triton.kernels.block_fp8.test_amd_native_gguf_gemv import _artifact

    with pytest.raises(CodegenError, match="requests q8_1_rne activations"):
        _artifact(tmp_path, build, _module(build=build), "amd-gfx1201")


def _q8_bytes(value):
    """The INT8 values the evaluator's round trip encodes, per element."""
    from flagmega.ir.formats.block_scaled import q8_1_rne_quant_dequant

    grouped = value.float().reshape(-1, 32)
    scale = (grouped.abs().amax(1, keepdim=True) / torch.full((grouped.shape[0], 1), 127.0)).half().float()
    return (q8_1_rne_quant_dequant(value).reshape(-1, 32) / scale).round()


def test_q8_1_rne_divides_correctly_rounded_at_a_half_integer_tie():
    # amax 1.0546875 and x 0.52734375: x * 127 / amax is exactly 63.5. A reciprocal-based
    # 127 / amax is one ulp low and gives 63; the correctly rounded quotient gives the tie,
    # which rounds half to even to 64.
    value = torch.zeros(32)
    value[0], value[1] = 1.0546875, 0.52734375
    assert _q8_bytes(value.bfloat16())[0, 1].item() == 64


def test_q8_1_rne_evaluator_matches_the_independent_reference_at_half_the_maximum():
    # x = amax / 2 puts every such product within an ulp of 63.5 (the RDNA GPU test's fixture).
    groups = torch.randn(544, 32, generator=torch.Generator().manual_seed(17)).bfloat16().float()
    groups[:, 1] = groups.abs().amax(1) / 2
    value = groups.flatten().bfloat16()
    x = value.float().reshape(-1, 32)
    maximum = x.abs().amax(1)
    inverse = torch.full_like(maximum, 127.0) / maximum
    expected = torch.round(x * inverse[:, None])
    assert torch.equal(_q8_bytes(value), expected)
