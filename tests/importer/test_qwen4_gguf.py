# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Qwen4 split GGUF, sidecar binding, and native packed artifact ABI."""

import json

import numpy as np
import pytest

from flagmega import cli
from flagmega.artifacts import load_artifact
from flagmega.errors import ImporterError
from flagmega.evaluator import DictWeightResolver, TorchEvaluator
from flagmega.importer.core.checkpoint import GGUFCheckpoint
from flagmega.importer.core.model import import_model
from flagmega.importer.models.qwen4_moe.config import Qwen4MoeConfig
from flagmega.importer.models.qwen4_moe.importer import Qwen4MoeImporter
from flagmega.importer.models.qwen4_moe.ple_staging import PleHostTable
from flagmega.ir import DType, load_module
from flagmega.ir.formats.quantized import decode_native_rows
from flagmega.runtime.states.gdn import create_gdn_state
from flagmega.runtime.states.paged_attention import create_paged_attention_state

gguf = pytest.importorskip("gguf")

from tests.integration.qwen4.gguf_fixture import build_split_checkpoint, write_shard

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


@pytest.mark.parametrize(("backbone", "sidecar_name"), [
    ("Q4_0", "ple-Qwen4-fixture-IQ4_NL.gguf"),
    ("Q8_0", "ple-Qwen4-fixture.gguf"),
    ("IQ4_XS", "ple-Qwen4-fixture-Q8_0.gguf"),
    ("Q4_K_M", "ple-Qwen4-fixture-IQ4_NL.gguf"),
])
def test_qwen4_discovers_ple_sidecar_for_backbone_suffix(tmp_path, backbone, sidecar_name):
    shards, sidecar, _ = build_split_checkpoint(tmp_path, stem=f"Qwen4-fixture-{backbone}")
    sidecar = sidecar.rename(tmp_path / sidecar_name)
    checkpoint = GGUFCheckpoint(shards[1])
    assert checkpoint.tensor_byte_range("per_layer_token_embd.weight").path == sidecar


def test_qwen4_rejects_missing_ple_sidecar(split_checkpoint):
    shards, sidecar, _ = split_checkpoint
    sidecar.rename(sidecar.with_name("ple-other-model-IQ4_NL.gguf"))
    with pytest.raises(ImporterError, match="Missing GGUF PLE sidecar"):
        GGUFCheckpoint(shards[0])


@pytest.mark.parametrize(("backbone", "ple_quant"), [("IQ4_XS", "IQ4_NL"), ("Q4_0", "Q4_0")])
def test_qwen4_prefers_exact_ple_sidecar(tmp_path, backbone, ple_quant):
    shards, sidecar, _ = build_split_checkpoint(tmp_path, stem=f"Qwen4-fixture-{backbone}", ple_quant=ple_quant)
    write_shard(tmp_path / "ple-Qwen4-fixture-F16.gguf",
                [("per_layer_token_embd.weight", np.zeros((8, 128), dtype=np.float16), None)])
    checkpoint = GGUFCheckpoint(shards[0])
    assert checkpoint.tensor_byte_range("per_layer_token_embd.weight").path == sidecar


def test_qwen4_rejects_ambiguous_ple_sidecars(split_checkpoint):
    shards, sidecar, _ = split_checkpoint
    sidecar = sidecar.rename(sidecar.with_name("ple-Qwen4-fixture-Q8_0.gguf"))
    second = sidecar.with_name("ple-Qwen4-fixture.gguf")
    second.write_bytes(sidecar.read_bytes())
    with pytest.raises(ImporterError, match="Ambiguous GGUF PLE sidecars") as error:
        GGUFCheckpoint(shards[0])
    assert sidecar.name in str(error.value)
    assert second.name in str(error.value)


@pytest.mark.parametrize("encoding", ["Q5_K", "IQ4_NL", "Q4_0", "Q8_0"])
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


@pytest.mark.parametrize("ple_quant", ["Q4_0", "Q8_0"])
def test_qwen4_imports_and_evaluates_mixed_q4_0_q8_0_gguf(tmp_path, capsys, ple_quant):
    torch = pytest.importorskip("torch")
    shards, sidecar, _ = build_split_checkpoint(tmp_path, finite_weights=True, stem="Qwen4-fixture-Q4_0",
                                                mixed_k32=True, ple_quant=ple_quant)
    imported = tmp_path / "imported.py"
    assert cli.main(["import", "--model", str(shards[0]), "--full-model",
                     "--output", str(imported), "--json"]) == 0, capsys.readouterr()
    assert cli.main(["verify", str(imported), "--expect-stage", "imported", "--expect-dialect", "high_level",
                     "--json"]) == 0, capsys.readouterr()
    graph = load_module(imported)
    assert graph.node_map["token_embedding"].attrs["weight_encoding"] == "Q4_0"
    assert graph.node_map["logits"].attrs["weight_encoding"] == "Q8_0"
    ple_embeddings = [node for node in graph.nodes if node.op == "nn.embedding" and node.id != "token_embedding"
                      and node.attrs.get("weight_encoding")]
    assert [node.attrs["weight_encoding"] for node in ple_embeddings] == [ple_quant]

    checkpoint = GGUFCheckpoint(shards[0])
    importer = Qwen4MoeImporter(checkpoint)
    weights = {}
    for node in graph.nodes:
        if node.op != "builtin.weight":
            continue
        key = node.attrs["key"]
        span = checkpoint.tensor_byte_range(key)
        if span is None:
            weights[key] = checkpoint.load_tensor(key)
        else:
            shape = checkpoint.tensor_info(key).physical_shape
            with span.path.open("rb") as file:
                file.seek(span.offset)
                weights[key] = torch.frombuffer(bytearray(file.read(span.nbytes)), dtype=torch.uint8).reshape(shape)

    config = importer.config
    source_ple = gguf.GGUFReader(sidecar).tensors[0]
    # Token 1 and EOS history give hash 3, with head offsets 0 and 4.
    expected_ple_rows = source_ple.data[[3, 7]]
    table = PleHostTable(checkpoint, config, PREFIX, 0)
    try:
        ple_rows = table.gather(1, [0, 0])
        np.testing.assert_array_equal(ple_rows.numpy(), expected_ple_rows)
        outputs, trace = TorchEvaluator(DictWeightResolver(weights)).run_with_trace(graph, {
            "input_ids": torch.tensor([1], dtype=torch.int32),
            "gated_delta_net_state": create_gdn_state(importer.gdn_config),
            "paged_attention_state": create_paged_attention_state(importer.paged_config),
            "qsa_index_state": create_paged_attention_state(importer.index_config),
            "ple_rows_0": ple_rows,
            "ple_history_0": torch.zeros(config.ple_history, config.hc_width),
        })
    finally:
        table.close()
    expected_ple = gguf.dequantize(expected_ple_rows, source_ple.tensor_type)
    np.testing.assert_array_equal(trace[ple_embeddings[0].id].numpy(), expected_ple)
    logits = outputs[0]
    assert logits.shape == (1, config.vocab_size)
    assert torch.isfinite(logits).all()
    embedding_key = PREFIX + "embed_tokens.weight"
    expected_embedding = gguf.dequantize(weights[embedding_key][1:2].numpy(), gguf.GGMLQuantizationType.Q4_0)
    np.testing.assert_array_equal(trace["token_embedding"].numpy(), expected_embedding)
    head = gguf.dequantize(weights["lm_head.weight"].numpy(), gguf.GGMLQuantizationType.Q8_0)
    hidden = trace[graph.node_map["logits"].inputs[0]]
    torch.testing.assert_close(logits, hidden @ torch.from_numpy(head).T, rtol=0, atol=0)


@pytest.mark.full_model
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


def test_imported_host_staging_matches_gguf_lookup(split_checkpoint):
    from flagmega.artifacts.host_staging import verify_host_staging_abi

    shards, sidecar, _ = split_checkpoint
    checkpoint = GGUFCheckpoint(shards[0])
    graph = import_model(checkpoint)
    staging = graph.metadata["host_staging_tables"]
    assert graph.metadata["ple_layer_ids"] == (1,)
    assert graph.metadata["model_prefix"] == PREFIX
    verify_host_staging_abi(graph, staging)
    assert [dict(source) for source in staging["sources"]] == [{"path": str(sidecar)}]
    [table] = staging["tables"]
    [shard] = table["shards"]
    key = f"{PREFIX}layers.0.ple.ple_embedding.weight"
    span = checkpoint.tensor_byte_range(key)
    assert shard["source"] == 0
    assert (shard["offset"], shard["nbytes"], shard["row_end"]) == (span.offset, span.nbytes, 8)
    assert (table["multipliers"], table["sizes"], table["offsets"]) == ((3, 5, 7), (4, 4), (0, 4))
    assert table["host_dtype"] == "uint8"
    assert table["host_shape"] == (2, 72)
    assert table["row_bytes"] == 72


@pytest.mark.full_model
def test_qwen4_cli_stops_and_resumes_with_host_staging(split_checkpoint, tmp_path, capsys):
    shards, _, _ = split_checkpoint
    target = "nvidia-sm90"
    stopped = tmp_path / "stopped"
    stopped_ir = stopped / "ir" / "final.py"
    resumed = tmp_path / "resumed"

    def command(*args):
        assert cli.main([*map(str, args), "--json"]) == 0
        report = json.loads(capsys.readouterr().out)
        assert report["schema"] == "flagmega.cli/v1" and report["ok"]
        return report

    report = command("compile", "--model", shards[0], "--full-model",
                     "--target", target, "--stop-after", "propose-distribution", "--output", stopped)
    boundary = report["module"]
    assert boundary["stage"] == "distribution_candidates"
    assert command("artifact", "verify", stopped)["artifact"]["rdata"] is None
    with stopped_ir.open("a", encoding="utf-8") as stream:
        stream.write("\n# Reviewed distribution candidates.\n")
    command("verify", stopped_ir, "--expect-stage", boundary["stage"], "--expect-dialect", boundary["dialect"])
    command("resume", "--input", stopped_ir, "--checkpoint", shards[0], "--target", target,
            "--emit-executable", "--no-rdata-cache", "--output", resumed)
    command("verify", resumed / "ir" / "final.py", "--expect-stage", "bufferized_tir", "--expect-dialect", "bufferized_tir")
    artifact = command("artifact", "verify", resumed)["artifact"]
    assert artifact["status"] == "executable"
    assert artifact["host_staging"]["schema"] == "flagmega.host-staging/v1"
