# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
import pytest

from flagmega.evaluator.providers.nn.quantized import quantize_int8_blocks


@pytest.mark.parametrize("rounding, expected", [("hc8", 0), ("ggml_q8_0", 1)])
def test_subblock_32_rounding(rounding, expected):
    torch = pytest.importorskip("torch")
    values = torch.zeros((2, 1, 32))
    values[0, 0, :3] = torch.tensor([127.0, 0.5, -0.5])
    codes, scales = quantize_int8_blocks(values, torch.float16, rounding)
    assert codes[0, 0, :3].tolist() == [127, expected, -expected]
    assert scales.flatten().tolist() == [1, 0]
    assert torch.count_nonzero(codes[1]) == 0


def test_hc8_rounds_using_stored_scale():
    torch = pytest.importorskip("torch")
    values = torch.zeros((1, 1, 32), dtype=torch.bfloat16)
    values[0, 0, :2] = torch.tensor([1.0, 0.5])
    codes, _ = quantize_int8_blocks(values.float(), torch.float16, "hc8")
    assert codes.flatten()[:2].tolist() == [127, 64]


def test_hybrid_q6k_q8_projection_formats_and_lowering():
    from flagmega.importer.models.qwen4_moe.decoder import linear
    from flagmega.importer.models.qwen4_moe.importer import Qwen4MoeImporter
    from flagmega.ir import Module, tensor_type

    importer = Qwen4MoeImporter.__new__(Qwen4MoeImporter)
    importer.hybrid_q6k_q8 = importer.pack_dense = importer.int8_fp32_streams = True
    importer.pack_nvfp4 = False
    importer.int8_scale_dtype = "float16"
    small = tensor_type("bfloat16", (32, 2048))
    assert not importer.pack_projection("linear_attn.in_proj_a.weight", small)
    assert not importer.pack_projection("linear_attn.in_proj_b.weight", small)
    assert not importer.pack_projection("self_attn.indexer.index_qk_proj.weight", small)
    assert importer.int8_projection_groups("full_attention")[0] == (
        "self_attn.qkv_proj.weight", ("self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight"),
    )
    qkv = tensor_type("bfloat16", (9216, 2048))
    assert importer.projection_storage("self_attn.qkv_proj.weight", qkv) == (
        tensor_type("uint8", (9216, 1680)),
    )
    codes, scales = importer.projection_storage(
        "attn_hyper_connection.input_mix_weight_up.weight", tensor_type("bfloat16", (8192, 256)),
    )
    assert scales == tensor_type("float16", (8192, 8))

    class Projections(Module):
        def forward(self):
            x = self.input("x", tensor_type("float32", (1, 256)))
            packed = self.input("codes", codes), self.input("scales", scales)
            weight = self.input("small", tensor_type("bfloat16", (32, 256)),
                                metadata={"bf16_weight_fp32_gemv": True})
            self.function("main", (x, *packed, weight), (linear(x, packed), linear(x, weight)))

    module = Projections(dialect="high_level", stage="imported", entry="main").build()
    projection, small_projection = (module.node_map[key] for key in module.function_map["main"].outputs)
    assert projection.attrs["weight_block_k"] == 32
    assert small_projection.op == "nn.fp32_router_logits"
    assert module.node_map[small_projection.inputs[1]].type.dtype.value == "bfloat16"


def test_q8_0_host_cache_and_runtime(tmp_path, monkeypatch):
    import hashlib

    from flagmega.artifacts.host_q8_0 import snapshot_q8_0_table
    from flagmega.artifacts.host_staging import HOST_STAGING_SCHEMA, _validate_descriptor
    from flagmega.errors import ArtifactError
    from flagmega.runtime.memory.host_staging import ArtifactHostLookupTable, ArtifactHostTokenEmbedding

    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    source = tmp_path / "weights"
    rows = torch.zeros((2, 32), dtype=torch.bfloat16)
    rows[:, :3] = torch.tensor([127.0, 0.5, -0.5])
    source.write_bytes(rows.view(torch.uint8).numpy().tobytes())
    target = tmp_path / "host.bin"

    class Checkpoint:
        def source_file_digest(self, path):
            return hashlib.sha256(path.read_bytes()).hexdigest()

    monkeypatch.setenv("FLAGMEGA_HOST_Q8_CACHE_DIR", str(tmp_path / "cache"))
    inputs = [{"source": 0, "offset": 0, "nbytes": source.stat().st_size}]
    snapshot_q8_0_table(Checkpoint(), [source], inputs, 32, 68, "tokens.bin", target)
    assert target.samefile(tmp_path / "cache/tokens.bin")
    assert target.read_bytes()[:5] == bytes((0, 60, 127, 1, 255))
    embedding = {"source": 0, "offset": 0, "nbytes": 68, "host_shape": [1, 32], "rows_parameter_index": 4,
                 "padding_idx": 0, "encoding": "q8_0", "block_size": 32, "row_bytes": 34}
    desc = {"schema": HOST_STAGING_SCHEMA, "vocab_size": 2, "eos_token_id": 0, "ngram_size": 2,
            "ngram_heads": 1, "heads_per_ngram": 1, "sources": [{"nbytes": 68}], "tables": [],
            "token_embedding": embedding}
    _validate_descriptor(desc)
    with pytest.raises(ArtifactError, match="Invalid host token embedding"):
        _validate_descriptor({**desc, "token_embedding": {**embedding, "row_bytes": 32}})
    expected = bytes(torch.tensor([127, 1, -1] + [0] * 29, dtype=torch.bfloat16).view(torch.uint8).numpy())
    out = bytearray(64)
    token_table = ArtifactHostTokenEmbedding(target, embedding, 2, pin_memory=False)
    try:
        token_table.gather_into(1, (), out)
        assert out == expected
        token_table.gather_into(0, (), out)
        assert out == bytes(64)
    finally:
        token_table.close()
    table = {"source_dtype": "q8_0", "encoding": "q8_0", "block_size": 32, "host_shape": [1, 32],
             "host_dtype": "bfloat16", "row_bytes": 34, "multipliers": [1, 1], "sizes": [2], "offsets": [0],
             "rows_parameter_index": 4, "history_parameter_index": 5, "next_history_output_index": 5,
             "shards": [{"source": 0, "offset": 0, "nbytes": 68, "row_end": 2}]}
    _validate_descriptor({**desc, "token_embedding": None, "tables": [table]})
    lookup = ArtifactHostLookupTable([target], table, eos=0, heads_per_ngram=1)
    try:
        lookup.gather_into(1, (0,), out)
        assert out == expected
    finally:
        lookup.close()
