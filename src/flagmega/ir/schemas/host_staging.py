# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Build the IR metadata for n-gram lookup tables backed by checkpoint ranges."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from flagmega.errors import ImporterError
from flagmega.io.checkpoint_storage import CheckpointStorage, TensorByteRange
from flagmega.ir.formats.quantized import BLOCK_BYTES, block_elements

HOST_STAGING_DIMENSIONS = ("vocab_size", "eos_token_id", "ngram_size", "ngram_heads", "heads_per_ngram")
HOST_STAGING_INDEX_FIELDS = ("rows_parameter_index", "history_parameter_index", "next_history_output_index")


def host_staging_table_indices(index: int) -> dict[str, int]:
    return dict(zip(HOST_STAGING_INDEX_FIELDS, (4 + 2 * index, 5 + 2 * index, 5 + index), strict=True))


def packed_ngram_row_bytes(info, row_width: int) -> int:
    encoding = info.quant_type
    if encoding not in {"IQ4_NL", "Q4_0", "Q5_0", "Q8_0"}:
        raise ImporterError(f"Unsupported packed n-gram table storage {encoding!r} for {info.key!r}.")
    block = block_elements(encoding)
    row_bytes = row_width // block * BLOCK_BYTES[encoding]
    if (info.shape[1:] != (row_width,) or info.shape[0] <= 0 or row_width % block
            or info.physical_shape != (info.shape[0], row_bytes)):
        raise ImporterError(f"Malformed {encoding} n-gram table {info.key!r}.")
    return row_bytes


@dataclass(frozen=True)
class NgramTableStorage:
    multipliers: tuple[int, ...]
    sizes: tuple[int, ...]
    offsets: tuple[int, ...]
    row_bytes: int
    shards: tuple[tuple[TensorByteRange, int], ...]


def read_ngram_table(
    storage: CheckpointStorage, prefix: str, *,
    ngram_size: int, heads: int, embedding_width: int, shard_count: int, packed_key: str | None,
) -> NgramTableStorage:
    """Resolve and validate table ranges and their small indexing vectors."""
    row_width = embedding_width // heads
    if packed_key is not None:
        gguf = storage.config["gguf"]
        multipliers, sizes, offsets = (tuple(gguf[f"ple_{name}"]) for name in ("multipliers", "sizes", "offsets"))
        info = storage.raw_tensor_meta(packed_key)
        raw_width = {"bfloat16": 2, "float8_e4m3fn": 1}.get(info.dtype_name)
        if info.quant_type is None and raw_width is not None:
            if info.shape[1:] != (row_width,):
                raise ImporterError(f"Malformed {info.dtype_name} n-gram table {packed_key!r}.")
            row_bytes = row_width * raw_width
        else:
            row_bytes = packed_ngram_row_bytes(info, row_width)
        span = storage.tensor_byte_range(packed_key)
        if span is None or span.nbytes != info.shape[0] * row_bytes:
            raise ImporterError(f"Malformed n-gram byte range for {packed_key!r}.")
        shards = [(span, info.shape[0])]
    else:
        names = ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets")
        multipliers, sizes, offsets = (
            tuple(storage.load_tensor(prefix + name, device="cpu").tolist()) for name in names
        )
        row_bytes = row_width * 2
        shards = []
        row_end = 0
        for index in range(shard_count):
            key = f"{prefix}ngram_embedding.shard_{index}.weight"
            info = storage.raw_tensor_meta(key)
            span = storage.tensor_byte_range(key)
            if (span is None or info.dtype_name != "bfloat16" or info.shape[1:] != (row_width,)
                    or info.shape[0] <= 0 or span.nbytes != info.shape[0] * row_bytes):
                raise ImporterError(f"Malformed n-gram table shard {key!r}.")
            row_end += info.shape[0]
            shards.append((span, row_end))

    if (len(multipliers) != ngram_size or len(sizes) != heads or len(offsets) != heads
            or any(type(value) is not int for value in (*multipliers, *sizes, *offsets))
            or any(size <= 0 or offset < 0 for size, offset in zip(sizes, offsets, strict=True))):
        raise ImporterError("Host staging n-gram metadata does not match the configured heads.")
    if max(size + offset for size, offset in zip(sizes, offsets, strict=True)) > shards[-1][1]:
        raise ImporterError("Host staging n-gram offsets exceed the sharded embedding.")
    return NgramTableStorage(multipliers, sizes, offsets, row_bytes, tuple(shards))


def build_host_staging_metadata(
    dimensions: Mapping[str, int], tables: Sequence[NgramTableStorage], *, packed: bool, embedding_width: int,
) -> dict[str, object]:
    sources: dict[Path, int] = {}
    records = []
    for index, table in enumerate(tables):
        shards = []
        for span, row_end in table.shards:
            source = sources.setdefault(span.path, len(sources))
            shards.append({"source": source, "offset": span.offset, "nbytes": span.nbytes, "row_end": row_end})
        records.append({
            "multipliers": list(table.multipliers),
            "sizes": list(table.sizes),
            "offsets": list(table.offsets),
            "row_bytes": table.row_bytes,
            "host_dtype": "uint8" if packed else "bfloat16",
            "host_shape": [dimensions["ngram_heads"], table.row_bytes] if packed else [1, embedding_width],
            "shards": shards,
            **host_staging_table_indices(index),
        })
    return {**dimensions, "sources": [{"path": str(path)} for path in sources], "tables": records}
