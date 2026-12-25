# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Read checkpoint-native n-gram rows into the Qwen4 decode input."""

import os
from bisect import bisect_right
from collections.abc import Sequence

from flagmega.errors import ImporterError
from flagmega.importer.models.qwen4_moe.modelopt import quantized_layers
from flagmega.io.modelopt_ranges import scalar_range, tensor_range
from flagmega.ir.formats.host_fp8 import dequantize_row
from flagmega.ir.schemas.host_staging import (
    HOST_STAGING_DIMENSIONS,
    NgramTableStorage,
    build_host_staging_metadata,
    read_ngram_table,
)
from flagmega.ir.schemas.host_staging import packed_ngram_row_bytes as _compat_packed_ngram_row_bytes

packed_ple_row_bytes = _compat_packed_ngram_row_bytes


def _read_ple_table(checkpoint, config, model_prefix, layer):
    prefix = f"{model_prefix}layers.{layer}.ple.ple_embedding."
    return read_ngram_table(
        checkpoint, prefix, ngram_size=config.ngram_size, heads=config.ngram_heads,
        embedding_width=config.ple_embed_dim, shard_count=config.split_ngram_parts,
        packed_key=prefix + "weight" if checkpoint.config.get("gguf") else None,
    )


def _ple_source_table(checkpoint, config, model_prefix, layer):
    prefix = f"{model_prefix}layers.{layer}.ple.ple_embedding."
    stem = prefix + "ngram_embedding"
    if checkpoint.config.get("gguf"):
        table = _read_ple_table(checkpoint, config, model_prefix, layer)
        info = checkpoint.raw_tensor_meta(prefix + "weight")
        if info.dtype_name == "float8_e4m3fn":
            return table, ((checkpoint.ple_scale_range(), False),)
        return table, ()
    if quantized_layers(checkpoint).get(stem) != {"quant_algo": "FP8"}:
        return _read_ple_table(checkpoint, config, model_prefix, layer), ()
    keys = frozenset(checkpoint.keys)
    width = config.ple_embed_dim // config.ngram_heads
    shared_key = stem + ".weight_scale"
    shared = scalar_range(checkpoint, shared_key) if shared_key in keys else None
    shards, scales = [], []
    end = 0
    for index in range(config.split_ngram_parts):
        key = f"{stem}.shard_{index}.weight"
        info = checkpoint.tensor_info(key)
        if len(info.shape) != 2 or info.shape[0] <= 0:
            raise ImporterError(f"Malformed Qwen4 PLE table shard {key!r}.")
        rows = info.shape[0]
        span = tensor_range(checkpoint, key, "float8_e4m3fn", (rows, width))
        scale_key = key + "_scale"
        if shared is not None and scale_key in keys:
            raise ImporterError(f"Qwen4 PLE table {stem!r} has both table and shard scales.")
        scales.append(shared or scalar_range(checkpoint, scale_key, rows=rows))
        end += rows
        shards.append((span, end))
    names = ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets")
    multipliers, sizes, offsets = (
        tuple(checkpoint.load_tensor(prefix + name, device="cpu").tolist()) for name in names
    )
    if (len(multipliers) != config.ngram_size or len(sizes) != config.ngram_heads or len(offsets) != config.ngram_heads
            or any(type(value) is not int for value in (*multipliers, *sizes, *offsets))
            or any(size <= 0 or offset < 0 or size + offset > end
                   for size, offset in zip(sizes, offsets, strict=True))):
        raise ImporterError("Qwen4 PLE n-gram metadata does not match its FP8 embedding table.")
    return NgramTableStorage(multipliers, sizes, offsets, width, tuple(shards)), tuple(scales)


def build_ple_host_staging_metadata(
    checkpoint, config, model_prefix: str, ple_layer_ids: Sequence[int], *, token_embedding=None, batched=False,
) -> dict[str, object]:
    """Describe checkpoint-backed rows in the same order as the decode ABI."""
    tables, scales = zip(*(
        _ple_source_table(checkpoint, config, model_prefix, layer - 1) for layer in ple_layer_ids
    ), strict=True) if ple_layer_ids else ((), ())
    dimensions = {name: int(getattr(config, name)) for name in HOST_STAGING_DIMENSIONS}
    packed = bool(checkpoint.config.get("gguf") and tables and tables[0].shards[0][0].quant_type) and not any(scales)
    metadata = build_host_staging_metadata(
        dimensions, tables, packed=packed, embedding_width=config.ple_embed_dim,
    )
    sources = metadata["sources"]
    indices = {source["path"]: index for index, source in enumerate(sources)}

    def span_record(span):
        path = str(span.path)
        if path not in indices:
            indices[path] = len(sources)
            sources.append({"path": path})
        return {"source": indices[path], "offset": span.offset, "nbytes": span.nbytes}

    for layer, table, table_scales in zip(ple_layer_ids, metadata["tables"], scales, strict=True):
        if checkpoint.config.get("gguf"):
            key = f"{model_prefix}layers.{layer - 1}.ple.ple_embedding.weight"
            encoding = checkpoint.tensor_info(key).quant_type
            if encoding:
                table["ggml_type"] = encoding
            if batched and encoding:
                table.update(host_dtype="float32", host_shape=[1, config.ple_embed_dim], encoding="gguf")
        if table_scales:
            table["source_dtype"] = "float8_e4m3fn"
            if checkpoint.config.get("gguf"):
                table["host_dtype"] = "float32"
                table["host_shape"] = [1, config.ple_embed_dim]
            for shard, (span, per_row) in zip(table["shards"], table_scales, strict=True):
                shard["weight_scale"] = {**span_record(span), "per_row": per_row}
    if token_embedding is not None:
        width = config.hidden_size
        key = token_embedding["key"]
        native = checkpoint.config.get("gguf")
        extra = {}
        if native:
            span = checkpoint.tensor_byte_range(key)
            info = checkpoint.tensor_info(key)
            row_bytes = width // 32 * 34
            if (info.quant_type != "Q8_0" or info.shape != (config.vocab_size, width) or width % 32
                    or span is None or span.nbytes != config.vocab_size * row_bytes):
                raise ImporterError("Host GGUF token embedding requires contiguous Q8_0 rows.")
            extra = {"encoding": "q8_0", "ggml_type": "Q8_0", "block_size": 32,
                     "row_bytes": row_bytes, "host_dtype": "float32"}
        else:
            span = tensor_range(checkpoint, key, "bfloat16", (config.vocab_size, width))
        metadata["token_embedding"] = {
            **extra,
            **span_record(span), "padding_idx": config.padding_idx, "host_shape": [1, width],
            "rows_parameter_index": 4 + 2 * len(tables),
        }
    return metadata


def ngram_rows(token, context, *, eos, multipliers, sizes, offsets, heads_per_ngram):
    """Return global row numbers using signed int64 hash arithmetic and EOS padding."""
    def int64(value):
        return (value + (1 << 63)) % (1 << 64) - (1 << 63)

    mixed = int64(token * multipliers[0])
    rows = []
    boundary = False
    for position, previous in enumerate(reversed(context), start=1):
        boundary = boundary or previous == eos
        mixed ^= int64((eos if boundary else previous) * multipliers[position])
        begin = (position - 1) * heads_per_ngram
        end = begin + heads_per_ngram
        rows.extend(mixed % sizes[i] + offsets[i] for i in range(begin, end))
    return rows


class PleHostTable:
    """Gather rows with byte-range reads from the original checkpoint."""

    def __init__(self, checkpoint, config, model_prefix, layer, *, pin_memory=False):
        import torch

        self.config = config
        self._files = {}
        table, self.scale_ranges = _ple_source_table(checkpoint, config, model_prefix, layer)
        self.multipliers, self.sizes, self.offsets = table.multipliers, table.sizes, table.offsets
        self.row_width = config.ple_embed_dim // config.ngram_heads
        self.row_bytes = table.row_bytes
        spans, ends = zip(*table.shards, strict=True)
        self.ranges, self.shard_ends = list(spans), ends
        self.host_dtype = "bfloat16"
        if checkpoint.config.get("gguf") and self.ranges[0].quant_type and not self.scale_ranges:
            self.host = torch.empty((config.ngram_heads, self.row_bytes), dtype=torch.uint8, pin_memory=pin_memory)
            self._host_bytes = memoryview(self.host.numpy()).cast("B")
        elif checkpoint.config.get("gguf") and self.scale_ranges:
            self.host_dtype = "float32"
            self.host = torch.empty((1, config.ple_embed_dim), dtype=torch.float32, pin_memory=pin_memory)
            self._host_bytes = memoryview(self.host.view(torch.uint8).numpy()).cast("B")
        else:
            self.host = torch.empty((1, config.ple_embed_dim), dtype=torch.bfloat16, pin_memory=pin_memory)
            self._host_bytes = memoryview(self.host.view(torch.uint8).numpy()).cast("B")

    def gather(self, token, context):
        if (len(context) != self.config.ngram_size - 1
                or any(type(value) is not int or not 0 <= value < self.config.vocab_size
                       for value in (*context, token))):
            raise ValueError("Qwen4 PLE requires a current token and a complete, valid token history.")
        rows = ngram_rows(token, context, eos=self.config.eos_token_id, multipliers=self.multipliers,
                          sizes=self.sizes, offsets=self.offsets, heads_per_ngram=self.config.heads_per_ngram)
        for head, row in enumerate(rows):
            shard = bisect_right(self.shard_ends, row)
            local = row - (self.shard_ends[shard - 1] if shard else 0)
            source = self.ranges[shard]
            payload = self._read(source, local * self.row_bytes, self.row_bytes)
            if self.scale_ranges:
                scale, per_row = self.scale_ranges[shard]
                payload = dequantize_row(payload, self._read(scale, local * 4 if per_row else 0, 4), self.host_dtype)
            self._host_bytes[head * len(payload):(head + 1) * len(payload)] = payload
        return self.host

    def _read(self, source, relative, size):
        if source.path not in self._files:
            self._files[source.path] = os.open(source.path, os.O_RDONLY)
        payload = os.pread(self._files[source.path], size, source.offset + relative)
        if len(payload) != size:
            raise ImporterError(f"Short PLE row read from {source.path}.")
        return payload

    def close(self):
        for fd in self._files.values():
            os.close(fd)
        self._files.clear()
