# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Generate a seeded, full-size Qwen4-35B-A3B GGUF decode checkpoint."""

from math import prod

import gguf
import numpy as np

LAYERS = 40
HIDDEN = 2048
VOCAB = 248320
EXPERTS = 256
EXPERT_WIDTH = 512
HC_WIDTH = 4 * HIDDEN
HC_RANK = 256
PLE_HEAD_SIZES = (
    10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
    10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339,
)
PLE_ROWS = 160003584
QSA_RATIOS = (0, 0, 0, 4) * (LAYERS // 4)
METADATA = {
    "block_count": LAYERS,
    "context_length": 1048576,
    "embedding_length": HIDDEN,
    "attention.head_count": 16,
    "attention.head_count_kv": 2,
    "attention.key_length": 256,
    "attention.value_length": 256,
    "attention.compress_ratios": QSA_RATIOS,
    "attention.indexer.head_count": 4,
    "attention.indexer.key_length": 128,
    "attention.indexer.top_k": 2048,
    "rope.dimension_count": 64,
    "ssm.inner_size": 4096,
    "ssm.state_size": 128,
    "ssm.group_count": 16,
    "ssm.time_step_rank": 32,
    "ssm.conv_kernel": 4,
    "expert_count": EXPERTS,
    "expert_used_count": 8,
    "expert_feed_forward_length": EXPERT_WIDTH,
    "expert_shared_feed_forward_length": EXPERT_WIDTH,
    "hyper_connection.count": 4,
    "hyper_connection.low_rank": HC_RANK,
    "ple.layers": (1,),
    "ple.ngram_size": 3,
    "ple.heads_per_ngram": 8,
    "ple.conv_kernel": 4,
    "ple.eos_token_id": 248044,
    "embedding_length_per_layer_input": 128,
    "ple.layer_multipliers": (23703573157769, 20109073645365, 8052911324071),
    "ple.head_offsets": tuple(sum(PLE_HEAD_SIZES[:head]) for head in range(len(PLE_HEAD_SIZES))),
    "ple.head_vocab_sizes": PLE_HEAD_SIZES,
}
PACKED_SCALES = {
    "IQ4_XS": (0, (2**-16,)),
    "IQ4_NL": (0, (2**-13,)),
    "Q4_0": (0, (2**-9,)),
    "Q5_K": (0, (2**-16, 2**-16)),
    "Q6_K": (-2, (2**-17,)),
    "Q8_0": (0, (2**-13,)),
}


def model_tensors(quant):
    mixed_k = quant == "IQ4_XS"
    projection = "Q5_K" if mixed_k else quant
    yield "token_embd.weight", (VOCAB, HIDDEN), quant if mixed_k else "Q8_0"
    yield "output.weight", (VOCAB, HIDDEN), "Q6_K" if mixed_k else quant
    yield "output_hc_norm.weight", (HC_WIDTH,), "F32"
    yield "output_hc_down.weight", (HC_RANK, HC_WIDTH), quant
    yield "output_hc_up.weight", (HC_WIDTH, HC_RANK), quant
    for layer, ratio in enumerate(QSA_RATIOS):
        prefix = f"blk.{layer}."
        yield prefix + "ffn_gate_inp.weight", (EXPERTS, HIDDEN), "F32"
        gate_shape = (1, HIDDEN) if mixed_k else (HIDDEN,)
        yield prefix + "ffn_gate_inp_shexp.weight", gate_shape, "F32"
        down = projection if layer < 5 else quant
        for part, shape, encoding in (
            ("gate", (EXPERT_WIDTH, HIDDEN), quant),
            ("up", (EXPERT_WIDTH, HIDDEN), quant),
            ("down", (HIDDEN, EXPERT_WIDTH), down),
        ):
            yield prefix + f"ffn_{part}_exps.weight", (EXPERTS, *shape), encoding
            yield prefix + f"ffn_{part}_shexp.weight", shape, encoding
        for part in ("attn", "ffn"):
            yield prefix + f"hc_{part}_norm.weight", (HC_WIDTH,), "F32"
            yield prefix + f"hc_{part}_down_inject.weight", (HC_RANK + 4, HC_WIDTH), down if part == "ffn" else quant
            yield prefix + f"hc_{part}_up.weight", (HC_WIDTH, HC_RANK), quant
        if ratio:
            attention = (
                ("attn_q.weight", (8192, HIDDEN), quant),
                ("attn_k.weight", (512, HIDDEN), quant),
                ("attn_v.weight", (512, HIDDEN), projection),
                ("attn_output.weight", (HIDDEN, 4096), quant),
                ("attn_q_norm.weight", (256,), "F32"),
                ("attn_k_norm.weight", (256,), "F32"),
                ("indexer.q_proj.weight", (512, HIDDEN), "BF16"),
                ("indexer.k_proj.weight", (128, HIDDEN), "BF16"),
                ("indexer.q_norm.weight", (128,), "F32"),
                ("indexer.k_norm.weight", (128,), "F32"),
            )
        else:
            attention = (
                ("attn_qkv_gate.weight", (12288, HIDDEN), projection),
                ("ssm_beta_alpha.weight", (64, HIDDEN), quant),
                ("ssm_a", (32,), "F32"),
                ("ssm_conv1d.weight", (8192, 4), "F32"),
                ("ssm_dt.bias", (32,), "F32"),
                ("ssm_norm.weight", (128,), "F32"),
                ("ssm_out.weight", (HIDDEN, 4096), quant),
            )
        for name, shape, encoding in attention:
            yield prefix + name, shape, encoding
        if layer in METADATA["ple.layers"]:
            yield prefix + "ple_key.weight", (HC_WIDTH, HIDDEN), quant
            yield prefix + "ple_value.weight", (HIDDEN, HIDDEN), quant
            yield prefix + "ple_conv1d.weight", (HC_WIDTH, 4), "F16"
            for name in ("key", "query", "conv"):
                yield prefix + f"ple_norm_{name}.weight", (HC_WIDTH,), "F32"


def write_checkpoint_file(path, tensors, rng, *, metadata=None):
    writer = gguf.GGUFWriter(path, arch="qwen4exp")
    for key, value in (metadata or {}).items():
        key = f"qwen4exp.{key}"
        if isinstance(value, tuple):
            subtype = gguf.GGUFValueType.UINT64 if max(value) > 2**32 - 1 else gguf.GGUFValueType.UINT32
            writer.add_key_value(key, value, gguf.GGUFValueType.ARRAY, subtype)
        else:
            writer.add_uint32(key, value)
    layouts = []
    for name, shape, encoding in tensors:
        quant = gguf.GGMLQuantizationType[encoding]
        block, size = gguf.GGML_QUANT_SIZES[quant]
        if shape[-1] % block:
            raise ValueError(f"{name} does not contain whole {encoding} rows.")
        nbytes = prod(shape) // block * size
        writer.add_tensor_info(name, shape, np.dtype(np.float32), nbytes, raw_dtype=quant)
        layouts.append((name, shape[-1], prod(shape) // shape[-1], encoding, quant, nbytes))
    try:
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_ti_data_to_file()
    finally:
        writer.close()

    with path.open("ab") as output:
        writer.write_padding(output, output.tell())
        for name, width, rows, encoding, quant, nbytes in layouts:
            start = output.tell()
            # Bound generation memory even for the 160M-row PLE sidecar.
            rows_per_chunk = max(1, (32 * 1024**2) // (width * 4))
            for offset in range(0, rows, rows_per_chunk):
                count = min(rows_per_chunk, rows - offset)
                if encoding in PACKED_SCALES:
                    block, size = gguf.GGML_QUANT_SIZES[quant]
                    values = rng.integers(0, 256, size=(count * (width // block), size), dtype=np.uint8)
                    header, scales = PACKED_SCALES[encoding]
                    scale_bytes = np.asarray(scales, dtype="<f2").view(np.uint8)
                    start_byte = header % size
                    values[:, start_byte:start_byte + scale_bytes.size] = scale_bytes
                else:
                    mean = -2.0 if name.endswith("ssm_a") else float("norm" in name)
                    values = rng.standard_normal((count, width), dtype=np.float32)
                    values *= 0.02
                    values += mean
                    values = gguf.quantize(values, quant)
                values.tofile(output)
            if output.tell() - start != nbytes:
                raise RuntimeError(f"Generated the wrong size for tensor {name}.")
            writer.write_padding(output, nbytes)


def generate_checkpoint(directory, quant, seed):
    directory.mkdir()
    rng = np.random.default_rng(seed)
    name = "Qwen4-35B-A3B-random"
    checkpoint = directory / f"{name}-{quant}.gguf"
    write_checkpoint_file(checkpoint, model_tensors(quant), rng, metadata=METADATA)
    ple_quant = "IQ4_NL" if quant == "IQ4_XS" else "Q8_0"
    write_checkpoint_file(
        directory / f"ple-{name}-{ple_quant}.gguf",
        [("per_layer_token_embd.weight", (PLE_ROWS, 128), ple_quant)],
        rng,
    )
    return checkpoint
