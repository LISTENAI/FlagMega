# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Split a Hexagon program's weight image (rdata) into chunks that a ggml host allocates separately.

FlagMega lays a program's weights out as one image behind one launch argument. Under a ggml host the weights belong
to separate host buffers, and one buffer of a whole part does not fit the DSP's 32-bit address space. The C++ code
generator emits chunked references natively: every ``rdata + constant`` outside the head region addresses
``ftt_rdata_chunk[k]``, passed as one launch argument per chunk after the program's own arguments.

The library carries its chunk table. ``flagmega.hosting.hexagon_provider`` copies it into the manifest, and the
runtime (``fmr_manifest_check_library``) refuses a manifest with other chunks. See ``docs/guides/hexagon.md`` for
host runtime integration details.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

# 64-bit words, little endian on Hexagon: magic, n, lo_0, hi_0, ..., then ~(sum of the words before it). Mirrors
# FMR_CHUNK_TABLE_MAGIC (runtime/native/flagmega_rt_manifest.c) and hosting.hexagon_provider.library_chunks.
TABLE_MAGIC = 0x314B4E5548434D46  # "FMCHUNK1"
TABLE_SYMBOL = "flagmega_rdata_chunk_table"


def chunks_of(entries, max_chunk_bytes=0):
    """``([(lo, hi), ...], total)`` for the rdata ``entries`` ``(offset, nbytes, GGUF tensor name or None)``: cuts at
    every layer start (or coalesces adjacent layers within max_chunk_bytes when > 0), the end of the last layer,
    both ends of every non-layer weight (output_norm, token_embd: each its own chunk, since another ggml context
    may hold it), and the padded end. A chunk without a weight holds only FlagMega's derived constants and stays
    the provider's; weight chunks are allocated by ggml."""
    layers, cuts, total = {}, {0}, 0
    for o, n, name in entries:
        total = max(total, o + n)
        m = re.match(r"blk\.(\d+)\.", name or "")
        if m:
            lo, hi = layers.get(int(m.group(1)), (1 << 62, 0))
            layers[int(m.group(1))] = (min(lo, o), max(hi, o + n))
        elif name:
            cuts |= {o, o + n}
    total = (total + 4095) & ~4095
    spans = sorted(layers.values())
    if spans:
        if max_chunk_bytes and max_chunk_bytes > 0:
            fixed = sorted(cuts)
            cur_lo = None
            for lo, hi in spans:
                if cur_lo is None or hi - cur_lo > max_chunk_bytes or any(cur_lo < c < hi for c in fixed):
                    cuts.add(lo)
                    cur_lo = lo
            cuts |= {spans[-1][1], total}
        else:
            cuts |= {lo for lo, _ in spans} | {spans[-1][1], total}
    else:
        cuts.add(total)
    cuts = sorted(c for c in cuts if c <= total)
    chunks = [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1) if cuts[i + 1] > cuts[i]]
    # The head (the programs' rdata argument) holds no weight: empty when a weight starts the image (a prefix
    # part's token_embd); every reference then goes through a chunk argument.
    if any(o == 0 and name for o, _, name in entries):
        chunks.insert(0, (0, 0))
    return chunks, total


def chunk_table_words(chunks: Sequence[tuple[int, int]]) -> list[int]:
    """Return the 64-bit little-endian words of ``flagmega_rdata_chunk_table``."""
    if not 0 < len(chunks) <= 4096:  # FMR_CHUNK_TABLE_MAX: a longer table would read as none (an unchecked library)
        raise ValueError(f"{len(chunks)} chunks: the chunk table holds 1 to 4096")
    words = [TABLE_MAGIC, len(chunks)] + [int(v) for c in chunks for v in c]
    words.append(~sum(words) & ((1 << 64) - 1))
    return words


def chunk_table(chunks: Sequence[tuple[int, int]]) -> str:
    """Format the C++ ``flagmega_rdata_chunk_table`` symbol definition."""
    words = chunk_table_words(chunks)
    return (
        "// The rdata chunks this library's code addresses (flagmega.codegen.cpp.hexagon_chunks):\n"
        "// checked against the manifest at load.\n"
        f'extern "C" __attribute__((weak, used, visibility("default"))) const unsigned long long {TABLE_SYMBOL}'
        f"[{len(words)}] = {{{', '.join(f'{w}ULL' for w in words)}}};\n"
    )


def lookup_rdata_chunk(
    chunks: Sequence[tuple[int, int]],
    byte_offset: int,
    elem_size: int,
) -> tuple[int, int]:
    """Resolve ``byte_offset`` inside ``chunks`` and return ``(chunk_index, relative_byte_offset)``."""
    for idx, (lo, hi) in enumerate(chunks):
        if lo <= byte_offset < hi:
            rel = byte_offset - lo
            if rel % elem_size != 0:
                raise ValueError(
                    f"rdata byte offset {byte_offset} (chunk {idx} [{lo}, {hi})) is not aligned to {elem_size} bytes."
                )
            return idx, rel
    raise ValueError(f"rdata byte offset {byte_offset} falls outside declared chunks {list(chunks)}.")


def plan_finished_chunks(event_chunks: Sequence[set[int]]) -> dict[int, list[int]]:
    """Map each entry event index to the chunk indices whose last consumer is that event.

    Chunks whose last consumer is the final chunk-reading event are excluded because the program's
    exit releases them immediately.
    """
    last: dict[int, int] = {}
    for event_idx, chunk_ids in enumerate(event_chunks):
        for chunk_id in chunk_ids:
            last[int(chunk_id)] = event_idx
    final = max(last.values(), default=-1)
    finished: dict[int, list[int]] = {}
    for chunk_id, event_idx in sorted(last.items()):
        if event_idx != final:
            finished.setdefault(event_idx, []).append(chunk_id)
    return finished


__all__ = [
    "TABLE_MAGIC",
    "TABLE_SYMBOL",
    "chunk_table",
    "chunk_table_words",
    "chunks_of",
    "lookup_rdata_chunk",
    "plan_finished_chunks",
]
