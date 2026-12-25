# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: MIT
"""Generate a small Qwen4 checkpoint with a GDN layer, QSA layer, and a PLE sidecar."""

from math import prod

import gguf
import numpy as np

STEM = "Qwen4-fixture-IQ4_XS"


def write_shard(path, tensors, *, number=None, total=None, metadata=None):
    writer = gguf.GGUFWriter(path, arch="qwen4exp")
    if number is not None:
        writer.add_uint16("split.no", number)
        writer.add_uint16("split.count", 3)
        writer.add_int32("split.tensors.count", total)
    for key, value in (metadata or {}).items():
        name = "qwen4exp." + key
        if isinstance(value, list):
            writer.add_array(name, value)
        else:
            writer.add_uint32(name, value)
    for name, values, encoding in tensors:
        writer.add_tensor(name, values, raw_dtype=encoding)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def build_split_checkpoint(
    tmp_path, *, finite_weights=False, random_seed=None, stem=STEM, mixed_k32=False, ple_quant=None, w4a16=False,
):
    rng = None if random_seed is None else np.random.default_rng(random_seed)
    experts = 2 if rng is None else 4
    metadata = {
        "embedding_length": 256, "block_count": 2, "attention.head_count": 4, "attention.head_count_kv": 2,
        "attention.key_length": 64, "rope.dimension_count": 16, "ssm.inner_size": 256, "ssm.state_size": 64,
        "ssm.group_count": 2, "ssm.time_step_rank": 4, "ssm.conv_kernel": 4, "expert_count": experts,
        "expert_used_count": 2, "expert_feed_forward_length": 256, "expert_shared_feed_forward_length": 256,
        "hyper_connection.count": 2, "hyper_connection.low_rank": 256, "attention.indexer.head_count": 2,
        "attention.indexer.key_length": 64, "attention.indexer.top_k": 8, "attention.compress_ratios": [0, 2],
        "ple.layers": [0], "ple.ngram_size": 3, "ple.heads_per_ngram": 1, "ple.conv_kernel": 4,
        "ple.eos_token_id": 0, "embedding_length_per_layer_input": 128, "ple.layer_multipliers": [3, 5, 7],
        "ple.head_offsets": [0, 4], "ple.head_vocab_sizes": [4, 4],
    }
    encodings = ("Q4_0", "Q8_0", "Q8_0") if mixed_k32 else ("IQ4_XS", "Q5_K", "Q6_K")
    default_encoding, down_encoding, head_encoding = (gguf.GGMLQuantizationType[name] for name in encodings)
    ple_encoding = gguf.GGMLQuantizationType[ple_quant or ("Q8_0" if mixed_k32 else "IQ4_NL")]

    def packed(name, *shape, encoding=default_encoding):
        block, size = gguf.GGML_QUANT_SIZES[encoding]
        dims = (*shape[:-1], shape[-1] // block * size)
        if rng is None:
            # Use nonuniform bytes so a wrong source shard or offset is observable.
            values = (np.arange(prod(dims), dtype=np.uint32) % 251).astype(np.uint8).reshape(dims)
            if finite_weights:
                values &= 0x1F
        else:
            values = rng.integers(0, 256, size=dims, dtype=np.uint8)
        if finite_weights or rng is not None:
            # Encode bounded finite scales in the GGML block headers.
            blocks = values.reshape(-1, size)
            scale = np.array([2**(-7 if w4a16 else -16)], dtype="<f2").view(np.uint8)
            if encoding.name == "Q6_K":
                blocks[:, -2:] = scale
            else:
                blocks[:, :2] = scale
            if encoding.name == "Q5_K":
                blocks[:, 2:4] = scale
        return name, values, encoding

    def dense(name, *shape, value=1.0):
        if rng is None:
            values = np.full(shape, value, dtype=np.float32)
        else:
            mean = value if name.endswith("norm.weight") or name.endswith("ssm_a") else 0.0
            values = rng.normal(mean, 0.02, size=shape).astype(np.float32)
        return name, values, None

    def bf16(name, rows, columns):
        values = dense(name, rows, columns)[1]
        encoding = gguf.GGMLQuantizationType.BF16
        return name, gguf.quantize(values, encoding), encoding

    first = [packed("token_embd.weight", 256, 256), packed("output.weight", 256, 256, encoding=head_encoding),
             dense("output_hc_norm.weight", 512), packed("output_hc_down.weight", 256, 512),
             packed("output_hc_up.weight", 512, 256)]
    layers = []
    for index in range(2):
        prefix = f"blk.{index}."
        tensors = [dense("ffn_gate_inp.weight", experts, 256), dense("ffn_gate_inp_shexp.weight", 1, 256)]
        for part in ("gate", "up", "down"):
            encoding = down_encoding if part == "down" else default_encoding
            tensors += [packed(f"ffn_{part}_exps.weight", experts, 256, 256, encoding=encoding),
                        packed(f"ffn_{part}_shexp.weight", 256, 256, encoding=encoding)]
        for part in ("attn", "ffn"):
            tensors += [dense(f"hc_{part}_norm.weight", 512),
                        packed(f"hc_{part}_down_inject.weight", 258, 512),
                        packed(f"hc_{part}_up.weight", 512, 256)]
        if index == 0:
            tensors += [packed("attn_qkv_gate.weight", 768, 256, encoding=down_encoding),
                        packed("ssm_beta_alpha.weight", 8, 256), dense("ssm_a", 4, value=-2.0),
                        dense("ssm_conv1d.weight", 512, 4), dense("ssm_dt.bias", 4),
                        dense("ssm_norm.weight", 64), packed("ssm_out.weight", 256, 256),
                        packed("ple_key.weight", 512, 256), packed("ple_value.weight", 256, 256),
                        dense("ple_conv1d.weight", 512, 4)]
            tensors.extend(dense(f"ple_norm_{name}.weight", 512) for name in ("key", "query", "conv"))
        else:
            tensors += [packed("attn_q.weight", 512, 256), packed("attn_k.weight", 128, 256),
                        packed("attn_v.weight", 128, 256, encoding=down_encoding), packed("attn_output.weight", 256, 256),
                        dense("attn_q_norm.weight", 64), dense("attn_k_norm.weight", 64),
                        bf16("indexer.q_proj.weight", 128, 256), bf16("indexer.k_proj.weight", 64, 256),
                        dense("indexer.q_norm.weight", 64), dense("indexer.k_norm.weight", 64)]
        layers.append([(prefix + key, values, encoding) for key, values, encoding in tensors])
    if w4a16:
        def native(row):
            name, values, codec = row
            if codec is None or codec.name == "BF16":
                return row
            block, size = gguf.GGML_QUANT_SIZES[codec]
            shape = (*values.shape[:-1], values.shape[-1] // size * block)
            if "_exps." in name or "_shexp." in name:
                return packed(name, *shape, encoding=gguf.GGMLQuantizationType.Q4_0)
            return bf16(name, *shape)
        first = list(map(native, first))
        layers = [list(map(native, layer)) for layer in layers]
        first.append(bf16("per_layer_token_embd.weight", 8, 128))
    shards = [tmp_path / f"{stem}-{i:05d}-of-00003.gguf" for i in range(1, 4)]
    total = len(first) + sum(map(len, layers))
    for number, tensors in enumerate([first, *layers]):
        write_shard(shards[number], tensors, number=number, total=total, metadata=metadata if number == 0 else None)
    if w4a16:
        return shards, None, total
    sidecar = tmp_path / f"ple-Qwen4-fixture-{ple_encoding.name}.gguf"
    write_shard(sidecar, [packed("per_layer_token_embd.weight", 8, 128, encoding=ple_encoding)])
    return shards, sidecar, total
