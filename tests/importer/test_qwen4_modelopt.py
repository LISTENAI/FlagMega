# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""ModelOpt Qwen4 checkpoint contracts."""

import json
from pathlib import Path
import struct
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from flagmega.importer.core.checkpoint import DirectoryCheckpoint
from flagmega.importer.models.qwen4_moe.ple_staging import PleHostTable

PREFIX = "model.language_model."
TABLE = PREFIX + "layers.0.ple.ple_embedding."
EMBEDDING = TABLE + "ngram_embedding"


def test_wave6_nvfp4_projection_policy():
    from flagmega.importer.models.qwen4_moe.importer import Qwen4MoeImporter
    from flagmega.ir import DType, tensor_type

    importer = Qwen4MoeImporter.__new__(Qwen4MoeImporter)
    importer.pack_nvfp4 = True
    importer.nvfp4_dense_policy = "attention_hc_all"
    importer.lm_head_encoding = "NVFP4"

    down = tensor_type("bfloat16", (256, 8192))
    up = tensor_type("bfloat16", (8192, 256))
    head = tensor_type("bfloat16", (248320, 2048))
    for name, weight, codes_width in (
        ("attn_hyper_connection.input_mix_weight_down.weight", down, 4096),
        ("mlp_hyper_connection.input_mix_weight_up.weight", up, 128),
        ("lm_head.weight", head, 1024),
    ):
        codes, scales = importer.projection_storage(name, weight)
        assert scales.dtype == DType.UINT8
        assert codes.shape[1].fixed_value == codes_width
    importer.lm_head_encoding = "INT8"
    assert importer.projection_storage("lm_head.weight", head)[1].dtype == DType.FLOAT32
    importer.lm_head_encoding = "Q6_K"
    packed_head, = importer.projection_storage("lm_head.weight", head)
    assert packed_head.dtype == DType.UINT8 and packed_head.shape[1].fixed_value == 1680


def test_q6_k_head_pack_preserves_rows_and_zero_blocks():
    from flagmega.ir.formats.quantized import decode_native_rows
    from flagmega.ir.ops.nn.quantized.pack_q6_k_weight import PackQ6KWeight

    weights = torch.randn((3, 512), generator=torch.Generator().manual_seed(42)).bfloat16() / 64
    weights[0, :256] = 0
    weights[1, :256] *= .01
    codes = PackQ6KWeight.evaluate(SimpleNamespace(attrs={}), (weights,), SimpleNamespace(torch=torch))
    assert codes.shape == (3, 420) and codes.dtype == torch.uint8
    decoded = decode_native_rows(codes, "Q6_K")
    assert not torch.count_nonzero(decoded[0, :256])
    assert ((decoded - weights.float()).norm(dim=1) / weights.float().norm(dim=1) < .03).all()


def test_q6_k_dense_policy_keeps_other_projections_int8():
    from flagmega.importer.models.qwen4_moe.importer import Qwen4MoeImporter
    from flagmega.ir import tensor_type

    importer = Qwen4MoeImporter.__new__(Qwen4MoeImporter)
    importer.pack_nvfp4 = False
    importer.pack_dense_q6_k = True
    importer.lm_head_encoding = "INT8"
    for name, n, k in (
        ("linear_attn.in_proj_qkvzba.weight", 12352, 2048),
        ("linear_attn.out_proj.weight", 2048, 4096),
        ("self_attn.qkv_index_proj.weight", 9856, 2048),
        ("self_attn.o_proj.weight", 2048, 4096),
    ):
        assert importer.projection_storage(name, tensor_type("bfloat16", (n, k))) == (
            tensor_type("uint8", (n, k // 256 * 210)),
        )
    for name in ("lm_head.weight", "mlp.shared_expert.down_proj.weight",
                 "attn_hyper_connection.input_mix_weight_up.weight"):
        assert len(importer.projection_storage(name, tensor_type("bfloat16", (2048, 2048)))) == 2


def write_quant_config(path, layers=1):
    path.joinpath("hf_quant_config.json").write_text(json.dumps({
        "producer": {"name": "modelopt"},
        "quantization": {
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {
                **{f"{PREFIX}layers.{i}.mlp.experts": {"quant_algo": "NVFP4", "group_size": 16}
                   for i in range(layers)},
                EMBEDDING: {"quant_algo": "FP8"},
            },
        },
    }))


@pytest.fixture
def fp8_ple(tmp_path):
    write_quant_config(tmp_path)
    tmp_path.joinpath("config.json").write_text("{}")
    values = {
        TABLE + "layer_multipliers": torch.tensor([1, 3, 5]),
        TABLE + "ngram_heads_vocab_sizes": torch.tensor([3, 3]),
        TABLE + "ngram_heads_offsets": torch.tensor([0, 3]),
    }
    for i, scale in enumerate((torch.tensor(0.25), torch.tensor([[0.5], [1.0], [2.0]]))):
        p = f"{EMBEDDING}.shard_{i}"
        values[p + ".weight"] = torch.tensor([[1., -2.], [3., -4.], [-0.5, 6.]]).to(torch.float8_e4m3fn)
        values[p + ".weight_scale"] = scale
    save_file(values, tmp_path / "model.safetensors")
    config = SimpleNamespace(
        vocab_size=8, eos_token_id=7, ngram_size=3, ngram_heads=2, heads_per_ngram=1,
        ple_embed_dim=4, split_ngram_parts=2,
    )
    return DirectoryCheckpoint(tmp_path), config


def test_fp8_ple_reads_scaled_rows_across_shards(fp8_ple):
    checkpoint, config = fp8_ple
    table = PleHostTable(checkpoint, config, PREFIX, 0)
    try:
        actual = table.gather(2, [0, 0])
        torch.testing.assert_close(actual, torch.tensor([[-0.125, 1.5, -1., 12.]], dtype=torch.bfloat16))
    finally:
        table.close()


def test_fp8_ple_reads_table_scale_across_shards(fp8_ple):
    from safetensors.torch import load_file

    original, config = fp8_ple
    path = original.root / "model.safetensors"
    tensors = load_file(path)
    for i in range(2):
        del tensors[f"{EMBEDDING}.shard_{i}.weight_scale"]
    tensors[EMBEDDING + ".weight_scale"] = torch.tensor([0.25])
    save_file(tensors, path)
    table = PleHostTable(DirectoryCheckpoint(original.root), config, PREFIX, 0)
    try:
        torch.testing.assert_close(table.gather(2, [0, 0]),
                                   torch.tensor([[-0.125, 1.5, -0.125, 1.5]], dtype=torch.bfloat16))
    finally:
        table.close()


@pytest.fixture
def modelopt_checkpoint(fp8_ple):
    from safetensors.torch import load_file
    from flagmega.importer.models.qwen4_moe.config import Qwen4MoeConfig

    checkpoint, _ = fp8_ple
    root = checkpoint.root
    write_quant_config(root, layers=2)
    text = dict(
        model_type="qwen4_moe_text", output_gate_type="sigmoid", hidden_size=256, vocab_size=256,
        num_hidden_layers=2, layer_types=["linear_attention", "full_attention"], num_attention_heads=4,
        num_key_value_heads=2, head_dim=64, linear_num_key_heads=2, linear_num_value_heads=4,
        linear_key_head_dim=64, linear_value_head_dim=64, linear_conv_kernel_dim=4, num_experts=3,
        num_experts_per_tok=2, moe_intermediate_size=32, shared_expert_intermediate_size=32,
        hc_count=2, hc_lowrank=32, indexer_n_heads=2, indexer_head_dim=64, indexer_compress_ratio=2,
        indexer_budget=8, ple_layer_ids=[1], ple_embed_dim=4, ple_conv_kernel_size=4, ngram_size=3,
        heads_per_ngram=1, split_ngram_parts=2, eos_token_id=7, pad_token_id=7,
    )
    config = dict(model_type="qwen4_moe", text_config=text, quantization_config={"quant_method": "modelopt"})
    root.joinpath("config.json").write_text(json.dumps(config))
    c = Qwen4MoeConfig.parse(config, modelopt=True)
    tensors = load_file(root / "model.safetensors")
    tensors[PREFIX + "embed_tokens.weight"] = torch.full((256, 256), 0.125, dtype=torch.bfloat16)
    tensors["lm_head.weight"] = torch.full((256, 256), 0.125, dtype=torch.bfloat16)
    for prefix, types in (
        (PREFIX, c.hc_types("hyper_connection_mixer", inject=False)),
        (PREFIX + "layers.0.", c.ple_types()),
        *((f"{PREFIX}layers.{i}.", c.weight_types(kind)) for i, kind in enumerate(c.layer_types)),
    ):
        for name, type_ in types.items():
            if not name.startswith("mlp.experts."):
                tensors[prefix + name] = torch.zeros(tuple(d.fixed_value for d in type_.shape), dtype=torch.bfloat16)
    for i in range(2):
        for expert in range(3):
            for part, (rows, width) in zip(("gate", "up", "down"), ((32, 256), (32, 256), (256, 32))):
                p = f"{PREFIX}layers.{i}.mlp.experts.{expert}.{part}_proj."
                tensors[p + "weight"] = torch.full((rows, width // 2), 0x21 + expert, dtype=torch.uint8)
                tensors[p + "weight_scale"] = torch.full((rows, width // 16), 0.25).to(torch.float8_e4m3fn)
                tensors[p + "weight_scale_2"] = torch.tensor(0.03125)
                if expert == 0:
                    tensors[p + "input_scale"] = torch.tensor([0.5])
    save_file(tensors, root / "model.safetensors")
    return root


def test_modelopt_import_preserves_dense_storage(modelopt_checkpoint):
    from flagmega.importer.core.model import import_model
    from flagmega.ir import DType
    from flagmega.ir.bufferization.memory_pool import ExpertBank

    graph = import_model(str(modelopt_checkpoint))
    bank = ExpertBank.from_data(graph.metadata["expert_bank"])
    assert bank.nvfp4.num_layers == 2
    assert bank.nvfp4.top_k == 2
    assert graph.node_map["w_lm_head_weight"].type.dtype == DType.BFLOAT16
    weights = [node for node in graph.nodes if node.op == "builtin.weight"]
    assert not any("experts." in node.attrs["key"] for node in weights)
    assert sum(node.op == "nn.routed_experts_nvfp4_down" for node in graph.nodes) == 2


def test_modelopt_fp32_int8_projections_keep_host_embedding_and_merge_hc_and_gdn(modelopt_checkpoint, monkeypatch):
    from flagmega.importer.core.model import import_model
    from flagmega.ir import DType

    monkeypatch.setenv("FLAGMEGA_QWEN4_PACK_DENSE_INT8", "1")
    monkeypatch.setenv("FLAGMEGA_QWEN4_INT8_FP32_STREAMS", "1")
    monkeypatch.setenv("FLAGMEGA_QWEN4_OVERLAP_GATHER", "1")
    monkeypatch.setenv("FLAGMEGA_QWEN4_DYNAMIC_EXPERT_SLOTS", "0")
    graph = import_model(str(modelopt_checkpoint))
    assert graph.metadata["sm120_nvfp4_overlap_gather"] is True
    assert graph.metadata["sm120_nvfp4_overlap_hits"] is True
    assert graph.metadata["nvfp4_dynamic_slots"] == 0
    assert graph.node_map["token_embedding_row"].type.dtype == DType.BFLOAT16
    assert graph.node_map["decode_linear_streams"].type.dtype == DType.FLOAT32
    assert graph.node_map["decode_linear_qkvzba"].type.dtype == DType.FLOAT32
    for kind in ("linear", "qsa"):
        for site in ("attn", "mlp"):
            projection = graph.node_map[f"decode_{kind}_{site}_hc_down"]
            assert graph.node_map[projection.inputs[1]].type.dtype == DType.UINT8
            assert graph.node_map[projection.inputs[2]].type.dtype == DType.FLOAT16
            assert projection.type.shape[-1].fixed_value == 34
            assert f"decode_{kind}_{site}_hc_inject_projection" not in graph.node_map


def test_modelopt_merges_same_input_int8_projections(modelopt_checkpoint, monkeypatch):
    from flagmega.importer.core.model import import_model

    monkeypatch.setenv("FLAGMEGA_QWEN4_PACK_DENSE_INT8", "1")
    monkeypatch.setenv("FLAGMEGA_QWEN4_FUSE_INT8_PROJECTIONS", "1")
    graph = import_model(str(modelopt_checkpoint))

    projections = {node.id: node for node in graph.nodes if node.op == "math.block_scaled_matmul"}
    for name in ("decode_linear_qkvz", "decode_qsa_qkv_index", "decode_linear_shared_gate_up",
                 "decode_qsa_shared_gate_up"):
        projection = projections[name]
        assert graph.node_map[projection.inputs[1]].type.dtype.value == "uint8"
        assert graph.node_map[projection.inputs[2]].type.dtype.value == "float32"
        assert projection.attrs["activation_quantization"] == "none"
    assert "decode_linear_qkv" not in projections
    assert "decode_qsa_qg" not in projections


@pytest.mark.parametrize("slots", [0, 8])
def test_modelopt_routes_and_plans_in_one_program(modelopt_checkpoint, monkeypatch, tmp_path, slots):
    from flagmega.codegen.triton.tir_package import describe_tir_package
    from flagmega.compiler import Compiler
    from flagmega.importer.core.model import import_model
    from flagmega.options import CompileOptions, parse_placement

    for feature in ("PACK_DENSE_INT8", "INT8_FP32_STREAMS", "OVERLAP_GATHER", "PREACTIVATE_NVFP4"):
        monkeypatch.setenv(f"FLAGMEGA_QWEN4_{feature}", "1")
    profile = tmp_path / "ranked.prof"
    profile.write_bytes(struct.pack("<5I4H", 1, 2, 3, 6, 2, 0, 2, 1, 1))
    monkeypatch.setenv("FLAGMEGA_QWEN4_EXPERT_PROFILE", str(profile))
    monkeypatch.setenv("FLAGMEGA_QWEN4_DYNAMIC_EXPERT_SLOTS", str(slots))
    graph = import_model(str(modelopt_checkpoint))
    options = CompileOptions(target="nvidia-sm120", topology="nvidia-rtx5060ti", placement=parse_placement("x=1/b"))
    package = describe_tir_package(Compiler(options).compile(graph).module)
    plans = [launch for launch in package["kernels"] if launch.get("expert_cache_phase") == "plan"]
    assert len(plans) == 2 and all(len(launch["calls"]) == 2 for launch in plans)
    programs = {program["symbol"]: program for program in package["programs"]}
    assert [programs[plan["entry_symbol"]]["render_calls"][0]["expert_cache_plan"]["layer"]
            for plan in plans] == [0, 1]
    for plan in plans:
        program = programs[plan["entry_symbol"]]
        assert "expert_offsets" in program["render_calls"][0]["arguments"]
        assert "expert_offsets" in program["entry_events"][0]["arguments"]
        assert program["render_calls"][0]["expert_cache_plan"]["slot_tile"] == (32 if slots else 0)
        assert program["render_calls"][0]["expert_cache_plan"]["ranked"] is bool(slots)
    assert not any(launch["entry_symbol"].endswith("_cache_plan") for launch in package["kernels"])


@pytest.mark.full_model
@pytest.mark.parametrize("pack_dense", [False, True])
def test_modelopt_compiles_verified_artifact(modelopt_checkpoint, tmp_path, monkeypatch, capsys, pack_dense):
    from flagmega import cli
    from flagmega.artifacts.host_staging import pack_host_staging
    from flagmega.ir import load_module
    from flagmega.runtime.memory.host_staging import ArtifactHostLookupTable, ArtifactHostTokenEmbedding

    monkeypatch.delenv("FLAGMEGA_JOB_DIR", raising=False)
    monkeypatch.setenv("FLAGMEGA_QWEN4_PACK_DENSE_INT8", "1" if pack_dense else "0")
    profile = tmp_path / "ranked.prof"
    profile.write_bytes(struct.pack("<5I2H", 1, 2, 3, 6, 1, 1, 2))
    monkeypatch.setenv("FLAGMEGA_QWEN4_EXPERT_PROFILE", str(profile))
    artifact = tmp_path / "artifact"
    assert cli.main(["compile", "--model", str(modelopt_checkpoint), "--full-model",
                     "--target", "nvidia-sm120", "--placement", "x=1/b", "--codegen-backend", "triton", "--emit-executable",
                     "--output", str(artifact), "--no-rdata-cache", "--json"]) == 0, capsys.readouterr()
    assert cli.main(["artifact", "verify", str(artifact), "--json"]) == 0, capsys.readouterr()
    manifest = json.loads((artifact / "artifact.json").read_text())
    pack = json.loads((artifact / manifest["expert_bank"]["packing_manifest"]).read_text())
    assert pack["layout"]["resident_ids"] == [[0, 1, 2], [0, 1, 2]]
    down_symbols = {entry["symbol"] for entry in manifest["codegen"]["program_sources"]
                    if "_routed_experts_nvfp4_down(" in (artifact / entry["source"]).read_text()}
    assert len(down_symbols) == 2
    assert all("VECTORIZED=True" in (artifact / entry["source"]).read_text()
               for entry in manifest["codegen"]["program_sources"] if entry["symbol"] in down_symbols)
    descriptor = manifest["host_staging"]
    sources = [artifact / source["path"] for source in descriptor["sources"]]
    identities = [(path.stat().st_ino, path.stat().st_ctime_ns) for path in sources]
    again, _ = pack_host_staging(load_module(artifact / "ir/final.py"), DirectoryCheckpoint(modelopt_checkpoint), artifact)
    assert again == descriptor
    assert [(path.stat().st_ino, path.stat().st_ctime_ns) for path in sources] == identities
    table = ArtifactHostLookupTable(sources, descriptor["tables"][0], eos=7, heads_per_ngram=1)
    try:
        torch.testing.assert_close(table.gather(2, [0, 0]),
                                   torch.tensor([[-0.125, 1.5, -1., 12.]], dtype=torch.bfloat16))
    finally:
        table.close()

    if pack_dense:
        embedding = descriptor["token_embedding"]
        table = ArtifactHostTokenEmbedding(sources[embedding["source"]], embedding, 256, pin_memory=False)
        row = torch.empty((1, 256), dtype=torch.bfloat16)
        try:
            output_bytes = memoryview(row.view(torch.uint8).numpy()).cast("B")
            table.gather_into(5, [0, 0], output_bytes)
            torch.testing.assert_close(row, torch.full_like(row, 0.125), rtol=0, atol=0)
            table.gather_into(7, [0, 0], output_bytes)
            torch.testing.assert_close(row, torch.zeros_like(row), rtol=0, atol=0)
        finally:
            table.close()
        entries = json.loads((artifact / "assets/rdata.index.json").read_text())["entries"]
        assert not any("embed_tokens" in str(entry) for entry in entries)
        assert any("lm_head.weight.codes" in str(entry) for entry in entries)
        assert any("lm_head.weight.scales" in str(entry) for entry in entries)
    else:
        assert "token_embedding" not in descriptor


def test_ranked_modelopt_bank_packs_global_top_experts(modelopt_checkpoint, tmp_path):
    from dataclasses import replace

    from flagmega.artifacts.source_layout import (
        nvfp4_bank, pack_modelopt_expert_bank, read_expert_bank_assets, validate_expert_bank_tables,
    )
    from flagmega.errors import ArtifactError, ImporterError
    from flagmega.importer.models.qwen4_moe.importer import Qwen4MoeImporter
    from flagmega.importer.models.qwen4_moe.modelopt import ranked_resident_experts

    profile = tmp_path / "experts.prof"
    ranked = [(1, 2), (1, 0), (1, 1), (0, 2), (0, 0), (0, 1)]
    profile.write_bytes(struct.pack("<5I", 1, 2, 3, 6, 6) +
                        b"".join(struct.pack("<HH", *pair) for pair in ranked) +
                        struct.pack("<6I", 4, 5, 3, 1, 2, 0))
    importer = Qwen4MoeImporter(modelopt_checkpoint)
    default_layout = importer.expert_bank.nvfp4
    selected = ranked_resident_experts(profile, 2, 3, 2)
    bank = nvfp4_bank(replace(default_layout, resident_count=None, resident_ids=selected))
    assert bank.nvfp4.total_resident_count == 2
    assert bank.nvfp4.resident_ids == ((), (0, 2))
    descriptor, _ = pack_modelopt_expert_bank(tmp_path, bank, importer.checkpoint, importer.model_prefix)
    paths, payloads = read_expert_bank_assets(tmp_path, descriptor, bank)
    manifest = json.loads((tmp_path / descriptor["packing_manifest"]).read_text())
    table, offsets = (payloads[name] for name in ("layer_desc", "expert_offsets"))
    assert list(struct.iter_unpack("<18q", table))[1][2:6] == (0, bank.resident_bytes, 3 * default_layout.slot_bytes,
                                                                default_layout.slot_bytes)
    assert list(struct.iter_unpack("<2q", offsets))[3:] == [(0, -1), (-1, 0), (default_layout.slot_bytes, -1)]
    resident_file = paths["resident_base"]
    resident = resident_file.read_bytes()
    assert (resident[0], resident[default_layout.slot_bytes]) == (0x21, 0x23)
    identity = (resident_file.stat().st_ino, resident_file.stat().st_ctime_ns)
    reused, _ = pack_modelopt_expert_bank(tmp_path, bank, importer.checkpoint, importer.model_prefix)
    assert reused == descriptor
    assert (resident_file.stat().st_ino, resident_file.stat().st_ctime_ns) == identity
    validate_expert_bank_tables(manifest, table, offsets)
    with pytest.raises(ArtifactError, match="differ from the verified layout"):
        validate_expert_bank_tables(manifest, table, offsets[::-1])
    profile.write_bytes(profile.read_bytes()[:-1])
    with pytest.raises(ImporterError, match="invalid inverse rank table"):
        ranked_resident_experts(profile, 2, 3, 2)


def test_wave2_import_stages_embedding_and_packs_projections(modelopt_checkpoint, monkeypatch):
    from flagmega.importer.core.model import import_model
    from flagmega.ir import DType

    monkeypatch.setenv("FLAGMEGA_QWEN4_PACK_DENSE_INT8", "1")
    graph = import_model(str(modelopt_checkpoint))
    assert graph.metadata["host_token_embedding"]["key"] == PREFIX + "embed_tokens.weight"
    assert all(node.attrs.get("key") != PREFIX + "embed_tokens.weight" for node in graph.nodes)
    assert graph.node_map["token_embedding_row"].type.dtype == DType.BFLOAT16
    packed = [node for node in graph.nodes if node.op == "math.block_scaled_matmul"]
    assert {node.type.dtype for node in packed} == {DType.BFLOAT16, DType.FLOAT32}
    assert all(graph.node_map[node.inputs[1]].type.dtype == DType.UINT8 for node in packed)
    assert all(node.attrs["activation_quantization"] == "none" for node in packed)
    recurrent = [node for node in graph.nodes if node.op == "nn.gdn_recurrent_core"]
    assert recurrent
    for node in recurrent:
        assert node.attrs["preprojected_gates"] is True
        assert all(graph.node_map[operand] in packed for operand in node.inputs[4:6])
    assert graph.node_map["w_model_language_model_layers_0_mlp_gate_weight"].type.dtype == DType.BFLOAT16


def test_int8_packing_preserves_sign_and_handles_partial_and_zero_blocks():
    from flagmega.evaluator import DictWeightResolver, TorchEvaluator
    from flagmega.ir import F, Module, tensor_type

    class Projection(Module):
        def forward(self):
            weight = self.weight("weight", tensor_type("bfloat16", (2, 5)), key="weight", source="memory")
            codes, scales = F.tensors.get_items(F.nn.pack_int8_weight(weight, block_k=4), 0, 1)
            activation = self.input("activation", tensor_type("bfloat16", (1, 5)), id="activation")
            logits = F.math.block_scaled_matmul(activation, codes, scales, weight_block_n=1, weight_block_k=4,
                                                activation_quantization="none", output_data_type="float32")
            self.function("main", (activation,), (codes, scales, logits))

    weight = torch.tensor([[-127., 63., 0., 4., -0.5], [0., 0., 0., 0., 0.]], dtype=torch.bfloat16)
    activation = torch.ones((1, 5), dtype=torch.bfloat16)
    graph = Projection(dialect="high_level", stage="imported", entry="main").build()
    codes, scales, logits = TorchEvaluator(DictWeightResolver({"weight": weight})).run(
        graph, {"activation": activation})
    assert codes.dtype == torch.uint8 and logits.dtype == torch.float32
    assert codes.view(torch.int8).tolist() == [[-127, 63, 0, 4, -127], [0, 0, 0, 0, 0]]
    torch.testing.assert_close(scales, torch.tensor([[1., 0.5 / 127], [1., 1.]]), rtol=0, atol=0)
    torch.testing.assert_close(logits, activation.float() @ weight.float().T, rtol=0, atol=0)


def test_sm120_schedules_wide_int8_logits_as_independent_tiles(tmp_path, capsys):
    from flagmega import cli
    from flagmega.ir import F, Module, emit_module, tensor_type

    class Head(Module):
        def forward(self):
            value = self.input("value", tensor_type("bfloat16", (1, 512)), id="value")
            codes = self.input("codes", tensor_type("uint8", (32768, 512)), id="codes")
            scales = self.input("scales", tensor_type("float32", (32768, 4)), id="scales")
            logits = F.math.block_scaled_matmul(value, codes, scales, weight_block_n=1, weight_block_k=128,
                                                activation_quantization="none", output_data_type="float32")
            self.function("main", (value, codes, scales), (logits,))

    graph = Head(dialect="high_level", stage="imported", entry="main", metadata={"tokens_per_call": 1}).build()
    checkpoint = tmp_path / "head.py"
    emit_module(graph, checkpoint)
    output = tmp_path / "head"
    assert cli.main(["compile", "--input", str(checkpoint), "--target", "nvidia-sm120",
                     "--topology", "nvidia-rtx5060ti", "--codegen-backend", "triton", "--emit-executable",
                     "--output", str(output), "--json"]) == 0, capsys.readouterr()
    assert cli.main(["artifact", "verify", str(output), "--json"]) == 0, capsys.readouterr()
    manifest = json.loads((output / "artifact.json").read_text())
    program, = manifest["metadata"]["kernel_program_partition"]
    assert program["program_kind"] == "ordinary"
    assert program["grid"] == [4096, 1, 1] and program["num_warps"] == 4
    source = (output / "generated_kernels.py").read_text()
    assert sum(line.lstrip().startswith("_flagmega_weight_only_int8_tile(") for line in source.splitlines()) == 1
    assert not any(line.lstrip().startswith("_flagmega_block_linear_local_tile(") for line in source.splitlines())
