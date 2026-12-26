# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""GGUF aliases, native storage, and safetensors coexistence contracts."""

import io
from types import SimpleNamespace

import numpy as np
import pytest

from flagmega.artifacts.rdata import _write_rdata_range
from flagmega.errors import ArtifactError, ImporterError
from flagmega.importer import GGUFCheckpoint, TensorByteRange, checkpoint_from_path
from flagmega.importer.models.qwen3_5.common import Qwen35Layer0Importer
from flagmega.compiler import Compiler
from flagmega.options import CompileOptions
from flagmega.artifacts import pack_rdata
from flagmega.targets import Sm120Capability

gguf = pytest.importorskip("gguf")
torch = pytest.importorskip("torch")


@pytest.fixture
def checkpoint(tmp_path):
    path = tmp_path / "qwen-iq4.gguf"
    writer = gguf.GGUFWriter(path, arch="qwen35")
    for key, value in (("embedding_length", 256), ("feed_forward_length", 512), ("block_count", 1),
                       ("ssm.inner_size", 256), ("ssm.group_count", 2), ("ssm.time_step_rank", 2), ("ssm.conv_kernel",
                                                                                                    4)):
        writer.add_uint32("qwen35." + key, value)
    rng = np.random.default_rng(42)

    def packed(name, rows, k, encoding):
        size = 136 if encoding == gguf.GGMLQuantizationType.IQ4_XS else 144
        values = rng.integers(0, 256, (rows, k // 256 * size), dtype=np.uint8)
        writer.add_tensor(name, values, raw_dtype=encoding)

    iq4 = gguf.GGMLQuantizationType.IQ4_XS
    q4 = gguf.GGMLQuantizationType.Q4_K
    packed("token_embd.weight", 256, 256, iq4)
    packed("blk.0.attn_qkv.weight", 768, 256, iq4)
    packed("blk.0.attn_gate.weight", 256, 256, q4)
    packed("blk.0.ssm_beta.weight", 2, 256, iq4)
    packed("blk.0.ssm_alpha.weight", 2, 256, q4)
    packed("blk.0.ssm_out.weight", 256, 256, iq4)
    packed("blk.0.ffn_gate.weight", 512, 256, q4)
    packed("blk.0.ffn_up.weight", 512, 256, q4)
    packed("blk.0.ffn_down.weight", 256, 512, iq4)
    for name, shape, value in (("attn_norm.weight", (256, ), 1.25), ("post_attention_norm.weight", (256, ),
                                                                     1.5), ("ssm_conv1d.weight", (768, 4), 0.25),
                               ("ssm_a", (2, ), -2.0), ("ssm_dt.bias", (2, ), 0.1), ("ssm_norm.weight", (128, ), 0.5)):
        writer.add_tensor("blk.0." + name, np.full(shape, value, dtype=np.float32))
    bf16_values = np.arange(32, dtype=np.float32).reshape(4, 8) / 8.0
    bf16_bits = bf16_values.flatten().view(np.uint32)
    bf16_bits = ((bf16_bits + 0x7FFF + ((bf16_bits >> 16) & 1)) >> 16).astype(np.uint16).reshape(4, 8)
    writer.add_tensor("blk.0.bf16_probe.weight", bf16_bits, raw_dtype=gguf.GGMLQuantizationType.BF16)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return GGUFCheckpoint(path)


def test_gguf_preserves_packed_storage_and_scalar_semantics(checkpoint):
    prefix = "model.language_model.layers.0.linear_attn."
    assert isinstance(checkpoint_from_path(checkpoint.path), GGUFCheckpoint)
    key = prefix + "in_proj_qkv.weight"
    assert checkpoint.tensor_info(key).shape == (768, 256)
    from flagmega.ir import DType
    assert checkpoint.tensor_info(key).dtype == DType.UINT8
    assert checkpoint.quantization_of(key) == "IQ4_XS"
    span = checkpoint.tensor_byte_range(key)
    assert span.nbytes == 768 * 136
    assert span.quant_type == "IQ4_XS"
    with pytest.raises(ImporterError, match="native quantized"):
        checkpoint.load_tensor(key)
    assert checkpoint.load_tensor(prefix + "conv1d.weight").shape == (768, 1, 4)
    torch.testing.assert_close(checkpoint.load_tensor(prefix + "A_log"),
                               torch.full((2, ), np.log(2), dtype=torch.float32))
    assert torch.all(checkpoint.load_tensor("blk.0.ssm_a") == -2)
    assert torch.all(checkpoint.load_tensor("model.language_model.layers.0.input_layernorm.weight") == 0.25)
    assert torch.all(checkpoint.load_tensor("blk.0.attn_norm.weight") == 1.25)


def test_gguf_bf16_scalar_load_decodes_byte_storage(checkpoint):
    key = "blk.0.bf16_probe.weight"
    assert checkpoint.tensor_info(key).shape == (4, 8)
    loaded = checkpoint.load_tensor(key)
    assert loaded.shape == (4, 8)
    values = np.arange(32, dtype=np.float32).reshape(4, 8) / 8.0
    expected = torch.from_numpy(values).to(torch.bfloat16).float()
    torch.testing.assert_close(loaded.float(), expected, rtol=0, atol=0)


def test_gguf_compile_copies_quantized_ranges_without_materializing(checkpoint, tmp_path):
    imported = Qwen35Layer0Importer(checkpoint).import_module()
    assert imported.node_map["gated_delta_net"].attrs["value_head_order"] == "tiled"
    module = Compiler(CompileOptions(target="nvidia-sm120")).compile(imported).module
    assets = tmp_path / "assets"
    index = pack_rdata(module, checkpoint, assets)
    copied = 0
    with checkpoint.path.open("rb") as original, (assets / "rdata.bin").open("rb") as packed:
        for recipe in module.constant_recipes:
            weights = [node for node in recipe.nodes if node.op == "builtin.weight"]
            if len(weights) != 1 or checkpoint.quantization_of(weights[0].attrs["key"]) is None:
                continue
            span = checkpoint.tensor_byte_range(weights[0].attrs["key"])
            entry = next(value for value in index["entries"] if value["key"] == recipe.outputs[0])
            original.seek(span.offset)
            packed.seek(entry["offset"])
            assert packed.read(span.nbytes) == original.read(span.nbytes)
            assert entry["nbytes"] == span.nbytes
            copied += 1
    assert copied == 9
    assert Sm120Capability.from_data(Sm120Capability().to_data()) == Sm120Capability()


def test_plain_checkpoint_byte_range_still_requires_exact_allocation(tmp_path):
    backing = tmp_path / "raw.bin"
    backing.write_bytes(b"abc")
    buffer = SimpleNamespace(weight_key="weight", nbytes=4)
    with pytest.raises(ArtifactError, match="IR requires 4"):
        _write_rdata_range(io.BytesIO(), buffer, TensorByteRange(backing, 0, 3))


@pytest.mark.full_model
def test_dense_gguf_imports_all_layers_with_exact_packed_storage(checkpoint, tmp_path):
    from math import prod
    from flagmega.importer.core.model import import_model
    from flagmega.ir import DType

    path = tmp_path / 'hybrid-iq4.gguf'
    writer = gguf.GGUFWriter(path, arch='qwen35')
    metadata = {
        'embedding_length': 256, 'feed_forward_length': 512, 'block_count': 4, 'ssm.inner_size': 256, 'ssm.group_count':
        2, 'ssm.time_step_rank': 2, 'ssm.conv_kernel': 4, 'attention.head_count': 4, 'attention.head_count_kv': 2,
        'attention.key_length': 64, 'rope.dimension_count': 16
    }
    for key, value in metadata.items():
        writer.add_uint32('qwen35.' + key, value)
    for name, tensor in checkpoint._raw.items():
        names = [name.replace('blk.0.', f'blk.{i}.') for i in range(3)] if name.startswith('blk.0.') else [name]
        for target in names:
            writer.add_tensor(target, tensor.data, raw_dtype=tensor.tensor_type)
    writer.add_tensor('output.weight', checkpoint._raw['token_embd.weight'].data,
                      raw_dtype=gguf.GGMLQuantizationType.IQ4_XS)
    writer.add_tensor('output_norm.weight', np.ones((256, ), dtype=np.float32))
    for part in ('attn_norm', 'post_attention_norm'):
        writer.add_tensor(f'blk.3.{part}.weight', np.ones((256, ), dtype=np.float32))
    for part in ('gate', 'up', 'down'):
        raw = checkpoint._raw[f'blk.0.ffn_{part}.weight']
        writer.add_tensor(f'blk.3.ffn_{part}.weight', raw.data, raw_dtype=raw.tensor_type)
    for part, n in (('q', 512), ('k', 128), ('v', 128), ('output', 256)):
        writer.add_tensor(f'blk.3.attn_{part}.weight', np.zeros((n, 136), dtype=np.uint8),
                          raw_dtype=gguf.GGMLQuantizationType.IQ4_XS)
    for part in ('q', 'k'):
        writer.add_tensor(f'blk.3.attn_{part}_norm.weight', np.ones((64, ), dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    source = GGUFCheckpoint(path)
    imported = import_model(source)
    assert imported.metadata['num_hidden_layers'] == 4
    assert imported.metadata['layer_types'][-1] == 'full_attention'
    assert len([n for n in imported.nodes if n.op == 'builtin.call']) == 4
    for node in imported.nodes:
        if node.op == 'builtin.weight' and source.quantization_of(node.attrs['key']) is not None:
            assert node.type.dtype == DType.UINT8
            assert prod(d.fixed_value for d in node.type.shape) == source.tensor_byte_range(node.attrs['key']).nbytes
    module = Compiler(CompileOptions(target='nvidia-sm120')).compile(imported).module
    index = pack_rdata(module, source, tmp_path / 'hybrid-assets')
    assert index['entries']
    logits = next(n for n in imported.nodes if n.id == 'logits')
    assert logits.type.dtype == DType.FLOAT32

    from flagmega.importer.models.qwen3_5.dense import Qwen35DenseImporter

    traced = Qwen35DenseImporter(source, _fixed_tokens=6, _expose_hidden=True, _expose_gdn_trace=True).import_module()
    outputs = next(f.outputs for f in traced.functions if f.name == "main")
    for layer in range(3):
        for name, width in (("qkv", 768), ("input", 256)):
            output = f"gdn_trace_{name}_{layer}"
            assert output in outputs
            assert tuple(d.fixed_value for d in traced.node_map[output].type.shape) == (6, width)


def test_dense_gguf_imports_mixed_q4_0_q8_0_weights(checkpoint, tmp_path):
    from flagmega.importer.core.model import import_model

    path = tmp_path / "mixed-Q4_0.gguf"
    writer = gguf.GGUFWriter(path, arch="qwen35")
    for key, value in {
        "embedding_length": 256, "feed_forward_length": 512, "block_count": 1,
        "ssm.inner_size": 256, "ssm.group_count": 2, "ssm.time_step_rank": 2, "ssm.conv_kernel": 4,
        "attention.head_count": 4, "attention.head_count_kv": 2, "attention.key_length": 64,
        "rope.dimension_count": 16,
    }.items():
        writer.add_uint32("qwen35." + key, value)
    for name, tensor in checkpoint._raw.items():
        if tensor.tensor_type.name in {"IQ4_XS", "Q4_K"}:
            encoding = gguf.GGMLQuantizationType.Q4_0 if name == "token_embd.weight" else gguf.GGMLQuantizationType.Q8_0
            width, rows = map(int, tensor.shape)
            block, size = gguf.GGML_QUANT_SIZES[encoding]
            writer.add_tensor(name, np.zeros((rows, width // block * size), dtype=np.uint8), raw_dtype=encoding)
        else:
            writer.add_tensor(name, tensor.data, raw_dtype=tensor.tensor_type)
    writer.add_tensor("output_norm.weight", np.ones(256, dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    graph = import_model(GGUFCheckpoint(path))
    assert graph.node_map["token_embedding"].attrs["weight_encoding"] == "Q4_0"
    assert graph.node_map["decode_linear_0_in_proj_qkv"].attrs["weight_encoding"] == "Q8_0"


def test_mtp_kv_sync_imports_only_the_shifted_attention_path(tmp_path):
    from flagmega.importer.models.qwen3_5.mtp import Qwen35MTPImporter

    path = tmp_path / "nextn.gguf"
    writer = gguf.GGUFWriter(path, arch="qwen35")
    for key, value in {
        "embedding_length": 256, "feed_forward_length": 512, "block_count": 2,
        "ssm.inner_size": 256, "ssm.group_count": 2, "ssm.time_step_rank": 2, "ssm.conv_kernel": 4,
        "attention.head_count": 4, "attention.head_count_kv": 2, "attention.key_length": 64,
        "rope.dimension_count": 16, "nextn_predict_layers": 1,
    }.items():
        writer.add_uint32("qwen35." + key, value)
    for key, (rows, width) in (
        ("token_embd.weight", (256, 256)), ("blk.0.attn_qkv.weight", (768, 256)),
        ("blk.1.nextn.eh_proj.weight", (256, 512)),
        ("blk.1.attn_q.weight", (512, 256)), ("blk.1.attn_k.weight", (128, 256)),
        ("blk.1.attn_v.weight", (128, 256)),
    ):
        writer.add_tensor(key, np.zeros((rows, width // 256 * 136), dtype=np.uint8),
                          raw_dtype=gguf.GGMLQuantizationType.IQ4_XS)
    for key, width in (
        ("nextn.enorm", 256), ("nextn.hnorm", 256), ("attn_norm", 256),
        ("attn_q_norm", 64), ("attn_k_norm", 64),
    ):
        writer.add_tensor(f"blk.1.{key}.weight", np.ones(width, dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    for rows in range(1, 7):
        module = Qwen35MTPImporter(path, num_tokens=rows, kv_sync=True).import_module()
        assert module.metadata["mtp_kv_only"] is True
        main = next(f for f in module.functions if f.name == "main")
        assert main.parameters == ("input_ids", "hidden_input", "paged_state")
        assert len(main.outputs) == 2
        assert module.node_map[main.outputs[0]].type.shape[0].fixed_value == rows
        assert sum(n.op == "nn.paged_attention" for n in module.nodes) == 0
        assert sum(n.op == "nn.update_paged_attention_kv_cache" for n in module.nodes) == 2
        assert not any("self_attn.q_proj." in n.attrs.get("key", "")
                       or "self_attn.q_norm." in n.attrs.get("key", "") for n in module.nodes)
        assert not {"logits", "next_token", "final_norm"} & module.node_map.keys()
