# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from flagmega.errors import IRSchemaError
from flagmega.evaluator.providers.nn.residual import (
    evaluate_gate_dot_rows,
    evaluate_gated_attention_rows,
    evaluate_query_norm_rope_rows,
)
from flagmega.ir import DType, TensorType, VectorType, tensor_type
from flagmega.ir.ops.nn.residual.token_rows import GateDotRows, GatedAttentionRows, QueryNormRopeRows

TOKENS, HEADS, WIDTH, LANES = 16, 8, 256, 8
VECTOR = TensorType(VectorType(DType.FLOAT32, (LANES,)), (TOKENS, HEADS, WIDTH // LANES))
PROJECTION = tensor_type("float32", (TOKENS, 2 * HEADS * WIDTH))


def _inputs(*types):
    return tuple(SimpleNamespace(id=str(index), type=value) for index, value in enumerate(types))


def _context(inputs):
    return SimpleNamespace(torch=torch, module=SimpleNamespace(node_map={node.id: node for node in inputs}))


def _evaluate(op, evaluator, inputs, attrs, arguments):
    node = SimpleNamespace(inputs=tuple(value.id for value in inputs), attrs=attrs, type=op.infer_type(inputs, attrs))
    return node.type, evaluator(op, node, arguments, _context(inputs))


def test_query_rows_equal_the_separate_norm_and_rotation():
    attrs = {"heads": HEADS, "lanes": LANES, "epsilon": 1e-6, "rotary_dim": 64}
    rotation = tensor_type("float32", (TOKENS, 1, 64))
    inputs = _inputs(PROJECTION, tensor_type("float32", (WIDTH,)), rotation, rotation)
    projection, scale = torch.randn(TOKENS, 2 * HEADS * WIDTH), torch.rand(WIDTH)
    angle = torch.rand(TOKENS, 1, 32).repeat(1, 1, 2)
    result_type, result = _evaluate(
        QueryNormRopeRows, evaluate_query_norm_rope_rows, inputs, attrs, (projection, scale, angle.cos(), angle.sin())
    )
    assert result_type == VECTOR
    query = projection.view(TOKENS, HEADS, 2, WIDTH)[:, :, 0]
    expected = query / (query.square().mean(-1, keepdim=True) + 1e-6).sqrt() * scale
    low, high = expected[..., :32].clone(), expected[..., 32:64].clone()
    cosine, sine = angle.cos()[..., :32], angle.sin()[..., :32]
    expected[..., :32], expected[..., 32:64] = low * cosine - high * sine, high * cosine + low * sine
    torch.testing.assert_close(result.reshape(TOKENS, HEADS, WIDTH), expected)


def test_gated_rows_take_the_gate_half():
    inputs = _inputs(VECTOR, PROJECTION)
    attention, projection = torch.randn(TOKENS, HEADS, WIDTH // LANES, LANES), torch.randn(TOKENS, 2 * HEADS * WIDTH)
    result_type, result = _evaluate(
        GatedAttentionRows, evaluate_gated_attention_rows, inputs, {}, (attention, projection)
    )
    assert result_type == tensor_type("float16", (TOKENS, HEADS * WIDTH))
    gate = projection.view(TOKENS, HEADS, 2, WIDTH)[:, :, 1].sigmoid()
    assert torch.equal(result, (attention.flatten(2) * gate).flatten(1).half())


def test_gate_dot_is_one_product_per_token():
    inputs = _inputs(tensor_type("float32", (TOKENS, 64)), tensor_type("float32", (1, 64)))
    value, weight = torch.randn(TOKENS, 64), torch.randn(1, 64)
    result_type, result = _evaluate(GateDotRows, evaluate_gate_dot_rows, inputs, {}, (value, weight))
    assert result_type == tensor_type("float32", (TOKENS, 1))
    torch.testing.assert_close(result, (value @ weight.T).sigmoid())
    with pytest.raises(IRSchemaError):
        GateDotRows.infer_type(_inputs(tensor_type("float32", (12, 64)), tensor_type("float32", (1, 64))), {})
    with pytest.raises(IRSchemaError):
        QueryNormRopeRows.normalize_attrs({"heads": 0, "lanes": 8, "epsilon": 1e-6, "rotary_dim": 64})


def test_form_token_rows_pass_fuses_valid_gate_dot_and_rejects_unaligned():
    import flagmega.ir as fm
    from flagmega.passes.graph.residual.form_token_rows import form_token_rows

    def _build_gate_dot(width: int, *, tokens: int = TOKENS, weight_dtype: str = "float32"):
        class M(fm.Module):
            def forward(self):
                x = self.input("x", fm.tensor_type("float32", (tokens, width)))
                w = self.input("w", fm.tensor_type(weight_dtype, (1, width)))
                q_w = self.input("q_w", fm.tensor_type("uint8", (64, width // 256 * 144)))
                q_s = self.input("q_s", fm.tensor_type("float32", (64, width // 256)))
                x_half = fm.F.tensors.cast(x, dtype="float16", name="x_half")
                proj = fm.F.math.block_scaled_matmul(
                    x_half, q_w, q_s,
                    weight_block_n=1,
                    weight_block_k=256,
                    weight_encoding="Q4_0X8",
                    activation_quantization="fp16_operands",
                    output_data_type="float32",
                    name="proj",
                )
                spread = fm.F.tensors.broadcast_to(w, shape=(tokens, width), name="spread")
                prod = fm.F.math.mul(x, spread if weight_dtype == "float32" else fm.F.tensors.cast(spread, dtype="float32"), name="prod")
                total = fm.F.math.reduce_sum(prod, axes=(-1,), keep_dims=True, name="total")
                gate = fm.F.math.sigmoid(total, name="gate")
                self.function("main", (x, w, q_w, q_s), (proj, gate))

        return M(dialect="high_level", stage="decomposed", entry="main").build()

    fused = form_token_rows(_build_gate_dot(256))
    assert any(node.op == "nn.gate_dot_rows" for node in fused.nodes)
    unfused = form_token_rows(_build_gate_dot(256, weight_dtype="bfloat16"))
    assert not any(node.op == "nn.gate_dot_rows" for node in unfused.nodes)
    # Fewer than 16 tokens must not fuse.
    too_short = form_token_rows(_build_gate_dot(256, tokens=8))
    assert not any(node.op == "nn.gate_dot_rows" for node in too_short.nodes)
    # Unaligned width (not a multiple of 256) must not fuse.
    class UnalignedWidth(fm.Module):
        def forward(self):
            x = self.input("x", fm.tensor_type("float32", (TOKENS, 128)))
            w = self.input("w", fm.tensor_type("float32", (1, 128)))
            spread = fm.F.tensors.broadcast_to(w, shape=(TOKENS, 128), name="spread")
            prod = fm.F.math.mul(x, spread, name="prod")
            total = fm.F.math.reduce_sum(prod, axes=(-1,), keep_dims=True, name="total")
            gate = fm.F.math.sigmoid(total, name="gate")
            self.function("main", (x, w), (gate,))

    unaligned = form_token_rows(UnalignedWidth(dialect="high_level", stage="decomposed", entry="main").build())
    assert not any(node.op == "nn.gate_dot_rows" for node in unaligned.nodes)


def test_decompose_rms_norm_rope_preserves_precision_and_guards_unsupported():
    import flagmega.ir as fm
    from flagmega.rules.neutral.fusion.decompose_rms_norm_rope import decompose_rms_norm_rope_rule

    rule = decompose_rms_norm_rope_rule()

    class NormRopeMod(fm.Module):
        def __init__(
            self,
            *,
            cos_dim: int,
            x_dtype: str = "bfloat16",
            norm_dtype: str = "float32",
            math_mode: str = "accurate",
            rotary_dim: int | None = 64,
            round_before_scale: bool = False,
            compute_profile: str = "default",
        ):
            super().__init__(dialect="high_level", stage="imported", entry="main")
            self._cos_dim = cos_dim
            self._x_dtype = x_dtype
            self._norm_dtype = norm_dtype
            self._math_mode = math_mode
            self._rotary_dim = rotary_dim
            self._round_before_scale = round_before_scale
            self._compute_profile = compute_profile

        def forward(self):
            x = self.input("x", fm.tensor_type(self._x_dtype, (1, 4, 128)))
            w = self.input("w", fm.tensor_type("float32", (128,)))
            cos = self.input("cos", fm.tensor_type("float32", (1, 1, self._cos_dim)))
            sin = self.input("sin", fm.tensor_type("float32", (1, 1, self._cos_dim)))
            y = fm.F.nn.rms_norm_rope(
                x, w, cos, sin,
                epsilon=1e-6, rotary_dim=self._rotary_dim, norm_dtype=self._norm_dtype,
                output_dtype="float32", math_mode=self._math_mode,
                round_before_scale=self._round_before_scale,
                compute_profile=self._compute_profile, name="y",
            )
            self.function("main", (x, w, cos, sin), (y,))

    # Full-width cos/sin with BF16 input + FP32 norm_dtype + accurate mode must preserve input_dtype and math_mode.
    mod = NormRopeMod(cos_dim=64).build()
    node = mod.node_map["y"]
    assert rule.matches(node, mod)
    rewritten = rule.rewrite(node, mod)
    norm_apply = next(n for n in rewritten.prefix_nodes if n.op == "nn.norm_apply")
    assert norm_apply.attrs.get("input_dtype") == "float32"
    assert norm_apply.attrs.get("math_mode") == "accurate"

    # Compact half-width rotary table must NOT match (with explicit rotary_dim or rotary_dim=None).
    compact_mod = NormRopeMod(cos_dim=32).build()
    assert not rule.matches(compact_mod.node_map["y"], compact_mod)
    compact_full_mod = NormRopeMod(cos_dim=64, rotary_dim=None).build()
    assert not rule.matches(compact_full_mod.node_map["y"], compact_full_mod)

    # float16 norm_dtype, cross-dtype round_before_scale, and invalid ggml_f32_v1 inputs must NOT match.
    fp16_mod = NormRopeMod(cos_dim=64, norm_dtype="float16").build()
    assert not rule.matches(fp16_mod.node_map["y"], fp16_mod)
    rbs_mod = NormRopeMod(cos_dim=64, round_before_scale=True).build()
    assert not rule.matches(rbs_mod.node_map["y"], rbs_mod)
    ggml_bf16 = NormRopeMod(cos_dim=64, compute_profile="ggml_f32_v1", math_mode="fast").build()
    assert not rule.matches(ggml_bf16.node_map["y"], ggml_bf16)
    ggml_acc = NormRopeMod(cos_dim=64, x_dtype="float32", compute_profile="ggml_f32_v1", math_mode="accurate").build()
    assert not rule.matches(ggml_acc.node_map["y"], ggml_acc)
