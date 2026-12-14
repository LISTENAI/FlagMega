# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Qwen4 split GGUF, sidecar binding, and native packed artifact ABI."""

import json

import numpy as np
import pytest

from flagmega import cli
from flagmega.artifacts import load_artifact
from flagmega.errors import ImporterError
from flagmega.importer.checkpoint import GGUFCheckpoint
from flagmega.importer.model import import_model
from flagmega.importer.qwen4_moe.config import Qwen4MoeConfig
from flagmega.importer.qwen4_moe.ple_staging import PleHostTable
from flagmega.ir import DType
from flagmega.ir.ops.math._quantized import decode_native_rows

gguf = pytest.importorskip("gguf")

from tests.qwen4.gguf_fixture import build_split_checkpoint

PREFIX = "model.language_model."


@pytest.fixture
def split_checkpoint(tmp_path):
    return build_split_checkpoint(tmp_path)


def test_qwen4_split_order_and_ple_binding(split_checkpoint):
    shards, sidecar, total = split_checkpoint
    checkpoint = GGUFCheckpoint(shards[2])
    assert checkpoint.config["gguf"]["architecture"] == "qwen4exp"
    assert len(checkpoint._raw) == total + 1
    assert checkpoint.path == shards[0]
    assert list(checkpoint._readers) == [*shards, sidecar]
    for layer, shard in enumerate(shards[1:]):
        base = f"{PREFIX}layers.{layer}."
        for part, encoding in (("gate", "IQ4_XS"), ("up", "IQ4_XS"), ("down", "Q5_K")):
            key = base + f"mlp.experts.{part}_proj"
            assert checkpoint.tensor_info(key).shape == (2, 256, 256)
            span = checkpoint.tensor_byte_range(key)
            assert span.path == shard
            assert span.quant_type == encoding
    ple = f"{PREFIX}layers.0.ple.ple_embedding.weight"
    assert checkpoint.tensor_byte_range(ple).path == sidecar
    assert f"{PREFIX}layers.1.ple.ple_embedding.weight" not in checkpoint.keys
    indexer = checkpoint.load_tensor(f"{PREFIX}layers.1.self_attn.indexer.k_proj.weight")
    assert indexer.shape == (64, 256)
    assert (indexer == 1).all()
    table = PleHostTable(checkpoint, Qwen4MoeConfig.parse(checkpoint.config), PREFIX, 0)
    try:
        rows = table.gather(0, [0, 0])
        source = checkpoint.tensor_byte_range(ple)
        with sidecar.open("rb") as file:
            file.seek(source.offset)
            first = file.read(table.row_bytes)
            file.seek(source.offset + 4 * table.row_bytes)
            second = file.read(table.row_bytes)
        assert rows.numpy().tobytes() == first + second
    finally:
        table.close()


def test_qwen4_wrong_shard_number_is_rejected(split_checkpoint):
    shards, _, _ = split_checkpoint
    shards[2].write_bytes(shards[1].read_bytes())
    with pytest.raises(ImporterError, match="expected split.no=2"):
        GGUFCheckpoint(shards[0])


@pytest.mark.parametrize("encoding", ["Q5_K", "IQ4_NL"])
def test_qwen4_native_block_decoding_matches_gguf(encoding):
    torch = pytest.importorskip("torch")
    kind = gguf.GGMLQuantizationType[encoding]
    block, size = gguf.GGML_QUANT_SIZES[kind]
    data = np.random.default_rng(22).integers(0, 256, (2, size * 3), dtype=np.uint8)
    blocks = data.reshape(-1, size)
    blocks[:, :2] = np.array([0.125], dtype="<f2").view(np.uint8)
    if encoding == "Q5_K":
        blocks[:, 2:4] = np.array([0.25], dtype="<f2").view(np.uint8)
    actual = decode_native_rows(torch.from_numpy(data), encoding, logical_k=3 * block)
    np.testing.assert_array_equal(actual.numpy(), gguf.dequantize(data, kind))


def test_qwen4_packed_experts_reach_verified_artifact(split_checkpoint, tmp_path, capsys, monkeypatch):
    shards, _, _ = split_checkpoint
    checkpoint = GGUFCheckpoint(shards[0])
    graph = import_model(checkpoint)
    assert graph.node_map["ple_rows_0"].type.dtype == DType.UINT8
    assert graph.node_map["token_embedding"].attrs["weight_encoding"] == "IQ4_XS"
    assert {node.attrs.get("weight_encoding") for node in graph.nodes
            if node.op == "math.block_scaled_matmul"} >= {"IQ4_XS", "Q5_K", "Q6_K"}

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.delenv("FLAGMEGA_JOB_DIR", raising=False)
    artifact = tmp_path / "artifact"
    code = cli.main(["compile", "--model", str(shards[0]), "--full-model", "--target", "nvidia-sm90",
                     "--emit-executable", "--no-rdata-cache", "--output", str(artifact), "--json"])
    output = capsys.readouterr()
    assert code == 0, output
    assert cli.main(["artifact", "verify", str(artifact), "--json"]) == 0
    manifest, module = load_artifact(artifact)
    assert manifest["status"] == "executable"
    entries = {entry["key"]: entry for entry in json.loads((artifact / "assets/rdata.index.json").read_text())["entries"]}
    packed_experts = {}
    with (artifact / "assets/rdata.bin").open("rb") as image:
        for recipe in module.constant_recipes:
            weights = [node for node in recipe.nodes if node.op == "builtin.weight"]
            if len(weights) != 1 or ".mlp.experts." not in weights[0].attrs["key"]:
                continue
            weight = weights[0]
            key = weight.attrs["key"]
            assert weight.type.dtype == DType.UINT8
            span = checkpoint.tensor_byte_range(key)
            for output in recipe.outputs:
                if output not in entries:
                    continue
                entry = entries[output]
                assert entry["nbytes"] == span.nbytes
                image.seek(entry["offset"])
                with span.path.open("rb") as source:
                    source.seek(span.offset)
                    assert image.read(span.nbytes) == source.read(span.nbytes)
                packed_experts[key] = span.quant_type
    assert len(packed_experts) == 6
    assert set(packed_experts.values()) == {"IQ4_XS", "Q5_K"}


def test_qwen4_packed_projections_select_q8_1_activations(split_checkpoint):
    shards, _, _ = split_checkpoint
    graph = import_model(GGUFCheckpoint(shards[0]))
    projections = [node for node in graph.nodes
                   if node.op == "math.block_scaled_matmul" and node.attrs.get("weight_encoding")]
    assert {node.attrs["weight_encoding"] for node in projections} == {"IQ4_XS", "Q5_K", "Q6_K"}
    expected = {"IQ4_XS": "ggml_q8_1_fp32", "Q5_K": "ggml_q8_1_ds4", "Q6_K": "ggml_q8_1"}
    assert all(node.attrs.get("activation_quantization") == expected[node.attrs["weight_encoding"]]
               for node in projections)


def test_qwen4_gguf_preserves_reference_activation_types(split_checkpoint):
    checkpoint = GGUFCheckpoint(split_checkpoint[0][0])
    graph = import_model(checkpoint)
    assert graph.node_map["token_embedding"].type.dtype == DType.FLOAT32
    convolution = dict(graph.node_map["gdn_state"].type.fields)["convolution"]
    assert convolution.dtype.elem_type == DType.FLOAT32
    kv_cache = dict(graph.node_map["paged_state"].type.fields)["kv_caches"]
    assert kv_cache.dtype.elem_type == DType.FLOAT16
