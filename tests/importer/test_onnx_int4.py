# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
import pytest

from flagmega.errors import ImporterError
from flagmega.importer.formats.onnx_int4 import OnnxInt4Checkpoint, _decode, pack_q4_0, read_initializers

np = pytest.importorskip("numpy")


def _varint(value):
    out = bytearray()
    while value > 127:
        out.append(value & 127 | 128)
        value >>= 7
    return bytes([*out, value])


def _field(number, payload):
    if isinstance(payload, int):
        return _varint(number << 3) + _varint(payload)
    payload = payload.encode() if isinstance(payload, str) else payload
    return _varint(number << 3 | 2) + _varint(len(payload)) + payload


def _model(*tensors):
    return _field(7, b"".join(_field(5, tensor) for tensor in tensors))


def _external(location, offset, length):
    return b"".join(_field(13, _field(1, key) + _field(2, str(value)))
                    for key, value in (("location", location), ("offset", offset), ("length", length)))


def test_initializers_are_located_inline_and_in_external_data(tmp_path):
    values = np.arange(6, dtype="<f4")
    (tmp_path / "model.data").write_bytes(b"\0" * 300 + values.tobytes())
    (tmp_path / "model.onnx").write_bytes(_model(
        _field(1, 300) + _field(1, 1) + _field(2, 2) + _field(8, "inline") + _field(9, bytes(range(200)) + b"\1" * 100),
        _field(1, _varint(2) + _varint(3)) + _field(2, 1) + _field(8, "external") + _external("model.data", 300, 24),
    ))
    found = read_initializers(tmp_path / "model.onnx")
    assert found["inline"].shape == (300, 1)
    assert found["inline"].array()[5, 0] == 5
    assert found["external"].array().tolist() == values.reshape(2, 3).tolist()


def test_external_data_must_stay_beside_the_model(tmp_path):
    (tmp_path / "model.onnx").write_bytes(_model(
        _field(1, 1) + _field(2, 2) + _field(8, "x") + _external("../secret", 0, 1)))
    with pytest.raises(ImporterError, match="outside"):
        read_initializers(tmp_path / "model.onnx")


def test_packed_blocks_decode_to_the_same_values_as_q4_0():
    rng = np.random.default_rng(0)
    codes = rng.integers(0, 256, (3, 4, 16), dtype=np.uint8)
    scales = rng.normal(size=(3, 4)).astype("<f2")
    blocks = pack_q4_0(codes, scales).reshape(3, 4, 18)
    scale = blocks[..., :2].copy().view("<f2").astype(np.float32)
    body = blocks[..., 2:]
    q4_0 = np.concatenate([body & 15, body >> 4], -1).astype(np.float32) - 8
    np.testing.assert_array_equal((q4_0 * scale).reshape(3, 128), _decode(codes, scales))


def test_only_the_complete_release_is_accepted(tmp_path):
    assert not OnnxInt4Checkpoint.accepts(tmp_path)
    for name in ("text.onnx", "embedding.onnx", "engram.onnx"):
        (tmp_path / name).touch()
    with pytest.raises(ImporterError, match="genai_config.json"):
        OnnxInt4Checkpoint(tmp_path)
    (tmp_path / "genai_config.json").touch()
    assert OnnxInt4Checkpoint.accepts(tmp_path)
    assert OnnxInt4Checkpoint.accepts(tmp_path / "text.onnx")


def _tensor_proto(name: str, array) -> bytes:
    import numpy as np

    dtype_map = {
        np.dtype("<f4"): 1,
        np.dtype("u1"): 2,
        np.dtype("<i8"): 7,
        np.dtype("<f2"): 10,
    }
    arr = np.ascontiguousarray(array)
    dims = b"".join(_field(1, int(d)) for d in arr.shape)
    return dims + _field(2, dtype_map[arr.dtype]) + _field(8, name) + _field(9, arr.tobytes())


def _build_synthetic_qwen4_onnx(root) -> None:
    import json

    hidden = 256
    vocab = 32
    layers = 2  # layer 0 = linear_attn + PLE, layer 1 = full QSA attn
    q_heads, kv_heads, head_dim = 4, 2, 64
    value_heads = 16
    state_size = 128
    key_width = 16 * state_size
    inner = value_heads * state_size
    experts = 8
    expert_ff = 256
    shared_ff = 256
    hc_count = 4
    hc_rank = 256
    index_heads, index_dim = 4, 64
    conv_k = 4
    ple_dim = 256
    ple_width = hc_count * hidden

    root.mkdir(parents=True, exist_ok=True)
    (root / "genai_config.json").write_text(
        json.dumps({
            "model": {
                "decoder": {
                    "num_hidden_layers": layers,
                    "hidden_size": hidden,
                    "num_attention_heads": q_heads,
                    "num_key_value_heads": kv_heads,
                    "head_size": head_dim,
                    "indexer_compress_ratio": 4,
                }
            }
        }),
        encoding="utf-8",
    )

    text_tensors: list[bytes] = []

    def add_q4(base: str, rows: int, cols: int, suffix: tuple[str, str] = (".weight_Q4", ".weight_scales")):
        groups = cols // 32
        text_tensors.append(_tensor_proto(base + suffix[0], np.zeros((rows, groups * 16), dtype=np.uint8)))
        text_tensors.append(_tensor_proto(base + suffix[1], np.ones((rows, groups), dtype="<f2")))

    def add_q4_bank(base: str, num_exp: int, rows: int, cols: int):
        groups = cols // 32
        text_tensors.append(_tensor_proto(base + ".weight_Q4", np.zeros((num_exp, rows, groups * 16), dtype=np.uint8)))
        text_tensors.append(_tensor_proto(base + ".weight_scales", np.ones((num_exp, rows, groups), dtype="<f2")))

    def add_f32(name: str, shape: tuple[int, ...]):
        text_tensors.append(_tensor_proto(name, np.ones(shape, dtype="<f4")))

    # Head & final HC
    add_q4("lm_head.MatMul", vocab, hidden)
    final = f"model.layers.{layers}.final_hyper_connection"
    add_q4(final + ".input_mix_weight_down.MatMul", hc_rank, hc_count * hidden)
    add_q4(final + ".input_mix_weight_up.MatMul", hc_count * hidden, hc_rank)
    add_f32(final + ".hc_norm.weight", (hc_count * hidden,))

    for layer in range(layers):
        p = f"model.layers.{layer}"
        if layer == 0:
            a = p + ".linear_attn."
            add_q4(a + "qkv_z_proj.MatMul", key_width * 2 + inner * 2, hidden)
            add_q4(a + "out_proj.MatMul", hidden, inner)
            add_f32(a + "a_b_proj.MatMul.weight", (hidden, value_heads * 2))
            add_f32(a + "A_log", (value_heads,))
            add_f32(a + "dt_bias", (value_heads,))
            add_f32(a + "conv1d.weight", (key_width * 2 + inner, 1, conv_k))
            add_f32(a + "norm.weight", (state_size,))
            ple = p + ".ple."
            add_q4(ple + "key_proj.MatMul", ple_width, ple_dim)
            add_q4(ple + "value_proj.MatMul", hidden, ple_dim)
            add_f32(ple + "key_norm_scale", (ple_width,))
            add_f32(ple + "query_norm_scale", (ple_width,))
            add_f32(ple + "conv_norm_scale", (ple_width,))
            add_f32(ple + "conv1d.weight", (ple_width, 1, conv_k))
        else:
            a = p + ".attn."
            q_w = q_heads * head_dim
            kv_w = kv_heads * head_dim
            add_q4(a + "qkv_proj.MatMul", q_w + 2 * kv_w, hidden)
            add_q4(a + "gate_proj.MatMul", q_w, hidden)
            add_q4(a + "o_proj.MatMul", hidden, q_w)
            add_f32(a + "q_norm.layernorm.weight", (head_dim,))
            add_f32(a + "k_norm.layernorm.weight", (head_dim,))
            add_q4(a + "indexer.index_qk_proj.MatMul", (index_heads + 1) * index_dim, hidden)
            add_f32(a + "indexer.q_norm.weight", (index_dim,))
            add_f32(a + "indexer.k_norm.weight", (index_dim,))

        add_q4(p + ".mlp.gate_up_proj.MatMul.input_1", 2 * shared_ff, hidden)
        add_q4(p + ".mlp.down_proj.MatMul", hidden, shared_ff)
        add_q4_bank(p + ".moe.experts.gate_up_proj", experts, 2 * expert_ff, hidden)
        add_q4_bank(p + ".moe.experts.down_proj", experts, hidden, expert_ff)
        add_q4(p + ".moe.router.MatMul", experts, hidden)
        add_q4(p + ".shared_expert_gate.MatMul", 1, hidden)
        for src in ("attn", "mlp"):
            hc = f"{p}.{src}_hyper_connection."
            add_q4(hc + "input_mix_down_block_inject.MatMul", hc_rank + hc_count, hc_count * hidden)
            add_q4(hc + "input_mix_weight_up.MatMul", hc_count * hidden, hc_rank)
            add_f32(hc + "hc_norm.weight", (hc_count * hidden,))

    (root / "text.onnx").write_bytes(_model(*text_tensors))
    (root / "embedding.onnx").write_bytes(_model(
        _tensor_proto("model.embed_tokens.weight", np.zeros((vocab, hidden), dtype="<f2")),
    ))
    (root / "engram.onnx").write_bytes(_model(
        _tensor_proto("model.ple.layer_multipliers", np.array([1, 3], dtype="<i8")),
        _tensor_proto("model.ple.head_offsets", np.array([0, 4], dtype="<i8")),
        _tensor_proto("model.ple.head_vocab_sizes", np.array([4, 4], dtype="<i8")),
        _tensor_proto("model.ple.eos_token_id", np.array([vocab - 1], dtype="<i8")),
        _tensor_proto("model.ple.ngram_embedding.weight", np.zeros((8, ple_dim // 2), dtype=np.uint8)),
        _tensor_proto("model.ple.ngram_embedding.weight_scale", np.array([1.0], dtype="<f4")),
    ))


def test_public_cli_import_supports_amd_qwen4_onnx_profile_and_rejects_incompatible(tmp_path, capsys):
    import hashlib
    import json
    from flagmega import cli as flagmega_cli

    ckpt = tmp_path / "qwen4-onnx"
    _build_synthetic_qwen4_onnx(ckpt)
    out_ir = tmp_path / "imported.py"
    rc = flagmega_cli.main([
        "import",
        "--model", str(ckpt),
        "--revision", "fixture-revision",
        "--full-model",
        "--context-tokens", "256",
        "--fixed-tokens", "1",
        "--output", str(out_ir),
        "--json",
    ])
    assert rc == 0
    assert out_ir.is_file()
    assert flagmega_cli.main(["verify", str(out_ir), "--expect-stage", "imported", "--json"]) == 0
    capsys.readouterr()
    assert flagmega_cli.main(["inspect", str(out_ir), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["metadata"]["checkpoint_provenance"] == {
        "format": "onnx-int4-gs32",
        "declared_revision": "fixture-revision",
        "genai_config_sha256": hashlib.sha256((ckpt / "genai_config.json").read_bytes()).hexdigest(),
    }

    # A .safetensors file co-located next to ONNX files must not be hijacked by OnnxInt4Checkpoint.accepts.
    st_file = ckpt / "model.safetensors"
    st_file.write_bytes(b"")
    assert OnnxInt4Checkpoint.accepts(ckpt) is True
    assert OnnxInt4Checkpoint.accepts(st_file) is False

    # Incompatible profile (missing Qwen4 decoder fields) must fail explicitly.
    bad = tmp_path / "bad-onnx"
    bad.mkdir()
    for name in ("text.onnx", "embedding.onnx", "engram.onnx"):
        (bad / name).write_bytes(_model())
    (bad / "genai_config.json").write_text(json.dumps({"model": {"type": "llama"}}), encoding="utf-8")
    with pytest.raises(ImporterError, match="AMD Qwen4 decoder profile"):
        OnnxInt4Checkpoint(bad)
    assert flagmega_cli.main([
        "import", "--model", str(bad), "--context-tokens", "256", "--output", str(tmp_path / "bad.py"), "--json",
    ]) != 0


def test_public_cli_import_rejects_a_fixed_step_larger_than_the_cache(tmp_path, capsys):
    from flagmega import cli as flagmega_cli

    checkpoint = tmp_path / "qwen4-onnx"
    _build_synthetic_qwen4_onnx(checkpoint)
    output = tmp_path / "oversized.py"
    assert flagmega_cli.main([
        "import", "--model", str(checkpoint), "--full-model",
        "--fixed-tokens", "512", "--context-tokens", "256",
        "--output", str(output), "--json",
    ]) != 0
    assert "exceeds the KV cache capacity" in capsys.readouterr().out
    assert not output.exists()
