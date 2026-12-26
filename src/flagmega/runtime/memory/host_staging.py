# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Stateful batch-one decode with artifact-backed host lookup tables."""

import ctypes
import mmap
import os
import weakref
from bisect import bisect_right
from collections import OrderedDict
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from functools import lru_cache, partial
from math import prod
from operator import is_
from typing import Any

import numpy as np

from flagmega.abi.states.gdn import GatedDeltaNetUpdates, materialize_gdn_updates
from flagmega.artifacts.host_staging import (
    verify_host_staging_abi,
    verify_host_staging_payload,
)
from flagmega.artifacts.manifest import resolve_artifact_path
from flagmega.errors import ArtifactError, IRSchemaError, RuntimeContractError
from flagmega.ir import logical_type
from flagmega.ir.formats.host_fp8 import (
    dequantize_fp8_rows,
    dequantize_iq4_nl_rows,
    dequantize_q8_0_rows,
    dequantize_row,
    fp8_values,
    q8_0_float_rows,
)
from flagmega.ir.formats.quantized import decode_native_rows
from flagmega.ir.schemas.states.paged_attention import paged_attention_state_config_from_type
from flagmega.ir.schemas.states.speculative_verify import (
    GDN_TRACE_LAYOUT,
    INDEX_TRACE_LAYOUT,
    LEGACY_VERIFY_TOKENS,
    is_transactional_verify,
    verify_uses_external_head,
)
from flagmega.runtime.core.device_backend import (
    device_graph_cls,
    device_graph_ctx,
    device_namespace,
    is_capturing,
    make_event,
    stream_handle,
)
from flagmega.runtime.core.lifecycle import RuntimeState
from flagmega.runtime.entries.entry_selection import _is_host_staged_decode_entry
from flagmega.runtime.entries.tensor_abi import (
    _allocate_tensor,
    _bind_ref_buffers,
    _runtime_tensor_shape,
    _torch,
    _torch_dtype,
)
from flagmega.runtime.hal.nvidia.async_submit import cuda_async_submit
from flagmega.runtime.memory.host_row_helpers import (
    _HostRowFile,
    _NativeVerifyRowGather,
    _PackedRowGather,
    _PackedVerifyRows,
    _populate_lookup_mapping,
)
from flagmega.runtime.states.composite import _paged_state_values
from flagmega.runtime.states.paged_attention import create_paged_attention_state
from flagmega.runtime.states.recurrent import GatedDeltaNetState


def packed_prefill_staging_nbytes(descriptor, tokens):
    tables = (*descriptor.get("tables", ()), descriptor.get("token_embedding") or {})
    packed_row_bytes = max((
        prod(table["host_shape"][1:]) // 32 * 34
        for table in tables
        if table.get("encoding") == "q8_0" and table.get("host_dtype") == "bfloat16"
    ), default=0)
    return min(tokens * packed_row_bytes, 4 * 1024 * 1024)


def ngram_rows(token, context, *, eos, multipliers, sizes, offsets, heads_per_ngram):
    """Return global row numbers using signed int64 hash arithmetic and EOS padding."""
    sign_bit = 1 << 63
    mask = (1 << 64) - 1
    mixed = token * multipliers[0]
    rows = []
    boundary = False
    for position, previous in enumerate(reversed(context), start=1):
        boundary = boundary or previous == eos
        mixed ^= (eos if boundary else previous) * multipliers[position]
        # Truncating after XOR preserves the low 64 bits of each product.
        signed = ((mixed + sign_bit) & mask) - sign_bit
        begin = (position - 1) * heads_per_ngram
        end = begin + heads_per_ngram
        rows.extend([signed % sizes[i] + offsets[i] for i in range(begin, end)])
    return rows


def ngram_rows_batch(tokens, context, *, eos, multipliers, sizes, offsets, heads_per_ngram):
    """Vectorize independent token hashes while preserving sequential EOS boundaries."""
    torch = _torch()
    width = len(context)
    sequence = torch.cat((tokens.new_tensor(context), tokens))
    mixed = tokens * multipliers[0]
    boundary = torch.zeros_like(tokens, dtype=torch.bool)
    rows = []
    for distance in range(1, width + 1):
        previous = sequence[width - distance:width - distance + tokens.numel()]
        boundary |= previous == eos
        mixed = mixed ^ (torch.where(boundary, eos, previous) * multipliers[distance])
        begin = (distance - 1) * heads_per_ngram
        end = begin + heads_per_ngram
        rows.append(mixed[:, None] % tokens.new_tensor(sizes[begin:end]) + tokens.new_tensor(offsets[begin:end]))
    return torch.cat(rows, dim=1)


class ArtifactHostLookupTable:
    """Gather packed rows into a reusable CPU tensor."""

    _CACHE_ROWS = 65536

    def __init__(self, sources, descriptor, *, eos, heads_per_ngram, external=False):
        torch = _torch()
        self._descriptor = descriptor
        self._eos = eos
        self._heads_per_ngram = heads_per_ngram
        self._sources = sources
        self._shards = shards = descriptor["shards"]
        self._shard_ends = tuple(shard["row_end"] for shard in shards)
        self._row_bytes = descriptor["row_bytes"]
        self._multipliers = tuple(descriptor["multipliers"])
        self._sizes = tuple(descriptor["sizes"])
        self._offsets = tuple(descriptor["offsets"])
        self._host = torch.empty(descriptor["host_shape"], dtype=getattr(torch, descriptor["host_dtype"]), device="cpu")
        self._host_bytes = memoryview(self._host.view(torch.uint8).numpy()).cast("B")
        self._files = {}
        self._q8_0 = descriptor.get("encoding") == "q8_0"
        self._native_encoding = descriptor.get("ggml_type") if descriptor.get("encoding") == "gguf" else None
        self._row_files = {}
        self._ram_lookup = self._q8_0 and os.environ.get("FLAGMEGA_PLE_RAM") == "1"
        self._packed_gather = _PackedRowGather()
        # The staging ABI can flatten all heads into a single activation row.
        self._out_row_bytes = (
            self._host_bytes.nbytes // len(self._sizes)
            if (self._q8_0 or self._native_encoding is not None)
            else 0
        )
        self._cache = OrderedDict()
        self._cached_row = lru_cache(maxsize=self._CACHE_ROWS)(self._read_row)
        for path in dict.fromkeys(sources[shard["source"]] for shard in shards):
            if external or self._native_encoding is not None:
                self._row_files[path] = _HostRowFile(path)
            else:
                with suppress(OSError, ValueError):
                    self._map_source(path)
        self._fp8 = self._fp8_table()

    def _fp8_table(self):
        """Return the rows and scaled values of a table with one FP8 shard, one scale and FP32 output."""
        if self._descriptor["host_dtype"] != "float32" or len(self._shards) != 1:
            return None
        shard, = self._shards
        scale = shard.get("weight_scale")
        mapped = self._files.get(self._sources[shard["source"]])
        if scale is None or scale["per_row"] or mapped is None:
            return None
        end = shard["offset"] + shard["row_end"] * self._row_bytes
        if end > len(mapped[1]):
            return None
        with self._read(scale, 0, 4) as weight_scale:
            values = fp8_values(weight_scale)
        self._fp8_owner = mapped[1][shard["offset"]:end]
        return np.frombuffer(self._fp8_owner, np.uint8).reshape(-1, self._row_bytes), values

    def device_table(self, device):
        """The FP8 rows and their values on ``device``, read once; None unless this is an FP8 table."""
        cached = getattr(self, "_device_table", None)
        if cached is not None or self._fp8 is None:
            return cached
        torch = _torch()
        table, values = self._fp8
        rows = torch.empty(table.shape, dtype=torch.uint8, device=device)
        flat, chunk = rows.view(-1), 64 << 20
        pinned = torch.empty((chunk,), dtype=torch.uint8, pin_memory=True)
        source = table.reshape(-1)
        for begin in range(0, source.size, chunk):
            count = min(chunk, source.size - begin)
            pinned[:count].numpy()[:] = source[begin:begin + count]
            flat[begin:begin + count].copy_(pinned[:count])
        self._device_table = rows, torch.from_numpy(np.ascontiguousarray(values, np.float32)).to(device)
        return self._device_table

    def device_rows(self, token, context):
        return ngram_rows(token, context, eos=self._eos, multipliers=self._multipliers, sizes=self._sizes,
                          offsets=self._offsets, heads_per_ngram=self._heads_per_ngram)

    def _map_source(self, path):
        with open(path, "rb") as source:
            mapping = mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ)
        if self._ram_lookup:
            _populate_lookup_mapping(mapping)
        elif hasattr(mapping, "madvise") and hasattr(mmap, "MADV_RANDOM") and len(mapping) >= 1 << 20:
            # A decode step touches hash-selected rows far apart in the file.
            with suppress(OSError):
                mapping.madvise(mmap.MADV_RANDOM)
        view = memoryview(mapping)
        self._files[path] = mapping, view
        return mapping, view

    def gather(self, token, context):
        self.gather_into(token, context, self._host_bytes)
        return self._host

    def gather_into(self, token, context, out_bytes):
        """Copy mapped rows into an existing writable byte buffer."""
        rows = ngram_rows(
            token, context, eos=self._eos, multipliers=self._multipliers, sizes=self._sizes,
            offsets=self._offsets, heads_per_ngram=self._heads_per_ngram,
        )
        self.gather_rows_into(rows, out_bytes)

    def gather_rows_into(self, rows, out_bytes, *, prefetched=False):
        """Copy pre-resolved row indices into an existing writable byte buffer."""
        if self._q8_0:
            self._gather_q8_rows(rows, out_bytes, prefetched=prefetched)
            return
        if self._native_encoding is not None:
            self._gather_native_rows(rows, out_bytes, prefetched=prefetched)
            return
        self._read_ahead(rows)
        if self._fp8 is not None:
            table, values = self._fp8
            np.take(values, table[rows], out=np.frombuffer(out_bytes, values.dtype).reshape(len(rows), -1), mode="clip")
            return
        for head, row in enumerate(rows):
            payload = self._cached_row(row)
            start = head * len(payload)
            out_bytes[start:start + len(payload)] = payload

    def _read_ahead(self, rows):
        """Start the disk reads of all rows together; touching them in turn would wait for each one."""
        if not hasattr(mmap.mmap, "madvise") or not hasattr(mmap, "MADV_WILLNEED"):
            return
        advised = self.__dict__.setdefault("_advised_pages", set())
        for row in rows:
            shard, local_row = self._row_location(row)
            mapped = self._files.get(self._sources[shard["source"]])
            if mapped is not None:
                start = shard["offset"] + local_row * self._row_bytes
                page = start - start % mmap.PAGESIZE
                key = (shard["source"], page, start + self._row_bytes - page)
                if key in advised:
                    continue
                advised.add(key)
                mapped[0].madvise(mmap.MADV_WILLNEED, page, start + self._row_bytes - page)

    def gather_batch_into(self, tokens, context, output):
        self._gather_batch(tokens, context, output, packed=False)

    def gather_packed_batch_into(self, tokens, context, output):
        self._gather_batch(tokens, context, output, packed=True)

    @property
    def packed_token_bytes(self):
        return self._row_bytes * len(self._sizes)

    def _gather_batch(self, tokens, context, output, *, packed):
        import numpy as np

        options = dict(eos=self._eos, multipliers=self._multipliers, sizes=self._sizes,
                       offsets=self._offsets, heads_per_ngram=self._heads_per_ngram)
        if packed and tokens.numel() <= LEGACY_VERIFY_TOKENS:
            sequence = (*context, *tokens.tolist())
            width = len(context)
            indices = np.asarray([ngram_rows(sequence[i + width], sequence[i:i + width], **options)
                                  for i in range(tokens.numel())], dtype=np.int64).reshape(-1)
        else:
            indices = ngram_rows_batch(tokens, context, **options).flatten().numpy()
        destination = output.view(_torch().uint8).numpy().reshape(indices.size, -1)
        if self._row_files:
            if self._native_encoding is not None:
                self._gather_native_batch(indices, destination)
                return
            for position, row in enumerate(indices.tolist()):
                destination[position] = np.frombuffer(self._cached_row(row), dtype=np.uint8)
            return
        if not packed and self._q8_0 and self._shard_ends[-1] <= indices.size // 2:
            # The index fits in at most half as many entries as the batch, so
            # resolve duplicates directly and gather the decoded rows once.
            positions = np.zeros(self._shard_ends[-1], dtype=np.intp)
            positions[indices] = 1
            unique = np.flatnonzero(positions)
            positions[unique] = np.arange(len(unique), dtype=np.intp)
            decoded = np.empty((len(unique), destination.shape[1]), dtype=np.uint8)
            self._gather_mapped_batch(unique, decoded, sorted_unique=True)
            np.take(decoded, positions[indices], axis=0, out=destination, mode="clip")
            return
        self._gather_mapped_batch(indices, destination, packed=packed)

    def _gather_mapped_batch(self, indices, destination, *, sorted_unique=False, packed=False):
        import numpy as np

        start = 0
        for shard in self._shards:
            end = shard["row_end"]
            if len(self._shards) == 1:
                selected, local = slice(None), indices
            elif sorted_unique:
                selected = slice(*indices.searchsorted((start, end)))
                local = indices[selected] - start
            else:
                selected = np.flatnonzero((start <= indices) & (indices < end))
                local = indices[selected] - start
            if local.size:
                with self._read(shard, 0, shard["nbytes"]) as view:
                    source = np.frombuffer(view, dtype=np.uint8).reshape(end - start, self._row_bytes)
                    if packed:
                        if not self._ram_lookup and len(local) > 1:
                            self._prefetch_shard_rows(shard, local)
                        self._packed_gather.copy(source, local, destination, selected)
                    elif sorted_unique:
                        if not self._ram_lookup and len(local) > 1:
                            self._prefetch_shard_rows(shard, local, sorted_rows=True)
                        self._decode_q8_chunks(source, local, destination[selected], slice(None))
                    elif self._q8_0:
                        self._decode_q8_batch(shard, source, local, destination, selected)
                    else:
                        destination[selected] = self._decode_batch_shard(
                            shard, source[local], local, end - start, destination.shape[1],
                        )
                    del source
            start = end

    def _decode_q8_batch(self, shard, source, local, destination, selected):
        import numpy as np

        # Sample across tokens and heads before paying for a sort, since a
        # high-cardinality prompt is cheaper to gather directly.
        sample = local[::17]
        if np.unique(sample).size * 3 >= sample.size * 2:
            if not self._ram_lookup and len(local) > 1:
                self._prefetch_shard_rows(shard, local)
            self._decode_q8_chunks(source, local, destination, selected)
            return
        unique, inverse = np.unique(local, return_inverse=True)
        if not self._ram_lookup and len(unique) > 1:
            self._prefetch_shard_rows(shard, unique, sorted_rows=True)
        decoded = np.empty((len(unique), destination.shape[1]), dtype=np.uint8)
        self._decode_q8_chunks(source, unique, decoded, slice(None))
        if isinstance(selected, slice):
            np.take(decoded, inverse, axis=0, out=destination, mode="clip")
        else:
            destination[selected] = decoded[inverse]

    def _decode_q8_chunks(self, source, local, destination, selected):
        import numpy as np

        torch = _torch()
        dtype = self._descriptor["host_dtype"]
        width = destination.shape[1]

        def decode_range(start, end):
            chunk = local[start:end]
            packed = source[chunk]
            values = q8_0_float_rows(packed, len(packed))
            if dtype == "bfloat16":
                rounded = torch.from_numpy(values).to(torch.bfloat16).view(torch.uint16).numpy()
                # PyTorch and the host ABI use different BF16 NaN encodings.
                np.copyto(rounded, 0x7fc0, where=np.isnan(values))
                values = rounded.astype("<u2", copy=False)
            else:
                values = values.astype("<f4", copy=False)
            rows = slice(start, end) if isinstance(selected, slice) else selected[start:end]
            destination[rows] = values.view(np.uint8).reshape(len(packed), width)

        total = len(local)
        rows_per_chunk = max(1, 32768 // width)
        for start in range(0, total, rows_per_chunk):
            decode_range(start, min(start + rows_per_chunk, total))

    def _decode_batch_shard(self, shard, packed, local, size, output_width):
        import numpy as np

        dtype = self._descriptor["host_dtype"]
        if (scale := shard.get("weight_scale")) is not None:
            with self._read(scale, 0, scale["nbytes"]) as view:
                weights = np.frombuffer(view, dtype="<f4", count=size if scale["per_row"] else 1)
                scales = weights[local, None] if scale["per_row"] else weights.copy()
            decoded = dequantize_fp8_rows(packed, scales, dtype)
        else:
            return packed
        return np.frombuffer(decoded, dtype=np.uint8).reshape(local.size, output_width)

    def _row_location(self, row):
        index = bisect_right(self._shard_ends, row)
        shard = self._shards[index]
        local_row = row - (self._shard_ends[index - 1] if index else 0)
        return shard, local_row

    def _prefetch_shard_rows(self, shard, local_rows, *, sorted_rows=False):
        if len(local_rows) < 2 or not hasattr(mmap, "MADV_WILLNEED"):
            return
        mapped = self._files.get(self._sources[shard["source"]])
        if mapped is None:
            return
        mapping, _ = mapped
        limit = len(mapping)
        if not hasattr(mapping, "madvise") or limit < (1 << 20):
            return
        page_size = mmap.PAGESIZE
        rows = local_rows if sorted_rows else np.sort(local_rows)
        offsets = shard["offset"] + rows * self._row_bytes
        starts = offsets // page_size * page_size
        ends = np.minimum((offsets + self._row_bytes + page_size - 1) // page_size * page_size, limit)
        # Equal-size rows make both page endpoints monotonic after sorting.
        gaps = np.flatnonzero(starts[1:] > ends[:-1])
        range_starts = starts[np.concatenate(([0], gaps + 1))]
        range_ends = ends[np.concatenate((gaps, [len(ends) - 1]))]
        for page_start, page_end in zip(range_starts.tolist(), range_ends.tolist(), strict=True):
            with suppress(OSError, ValueError):
                mapping.madvise(mmap.MADV_WILLNEED, page_start, page_end - page_start)

    def _prefetch_locations(self, locations):
        if self._ram_lookup:
            return
        page_size = mmap.PAGESIZE
        row_bytes = self._row_bytes
        has_madvise = hasattr(mmap, "MADV_WILLNEED")
        for shard, local in locations:
            path = self._sources[shard["source"]]
            offset = shard["offset"] + local * row_bytes
            row_file = self._row_files.get(path)
            if row_file is not None:
                row_file.advise_willneed(offset, row_bytes)
                continue
            if not has_madvise:
                continue
            mapped = self._files.get(path)
            if mapped is None:
                continue
            mapping, _ = mapped
            limit = len(mapping)
            if not hasattr(mapping, "madvise") or limit < (1 << 20):
                continue
            page_start = (offset // page_size) * page_size
            page_end = min(limit, ((offset + row_bytes + page_size - 1) // page_size) * page_size)
            if page_end > page_start:
                with suppress(OSError, ValueError):
                    mapping.madvise(mmap.MADV_WILLNEED, page_start, page_end - page_start)

    def resolve_rows(self, token, context):
        """Resolve n-gram row indices once and check cache without blocking on syscalls."""
        rows = ngram_rows(
            token, context, eos=self._eos, multipliers=self._multipliers, sizes=self._sizes,
            offsets=self._offsets, heads_per_ngram=self._heads_per_ngram,
        )
        if not self._q8_0 and self._native_encoding is None:
            return rows, True
        cached = self._cache
        return rows, all(row in cached for row in rows)

    def is_cached(self, token, context):
        if not self._q8_0 and self._native_encoding is None:
            return True
        rows = ngram_rows(
            token, context, eos=self._eos, multipliers=self._multipliers, sizes=self._sizes,
            offsets=self._offsets, heads_per_ngram=self._heads_per_ngram,
        )
        cached = self._cache
        return all(row in cached for row in rows)

    def _decode_native_packed(self, packed, count):
        dtype = self._descriptor["host_dtype"]
        if self._native_encoding == "IQ4_NL":
            return dequantize_iq4_nl_rows(packed, count, dtype)
        if self._native_encoding == "Q8_0":
            return dequantize_q8_0_rows(packed, count, dtype)
        torch = _torch()
        tensor = torch.frombuffer(bytearray(packed), dtype=torch.uint8).reshape(count, self._row_bytes)
        decoded = decode_native_rows(tensor, self._native_encoding)
        if dtype == "bfloat16":
            return decoded.to(torch.bfloat16).view(torch.uint8).numpy().tobytes()
        return decoded.numpy().tobytes()

    def _gather_native_rows(self, rows, out_bytes, *, prefetched=False):
        cached = self._cache
        payloads = [cached.get(row) for row in rows]
        missing = dict.fromkeys(row for row, payload in zip(rows, payloads, strict=False) if payload is None)
        stride = self._out_row_bytes
        if missing:
            locations = [self._row_location(row) for row in missing]
            if not prefetched and len(locations) > 1:
                self._prefetch_locations(locations)
            packed = bytearray(len(missing) * self._row_bytes)
            for i, (shard, local) in enumerate(locations):
                start = i * self._row_bytes
                with self._read(shard, local * self._row_bytes, self._row_bytes) as payload:
                    packed[start:start + self._row_bytes] = payload
            decoded = self._decode_native_packed(packed, len(missing))
            for i, row in enumerate(missing):
                start = i * stride
                missing[row] = decoded[start:start + stride]
            cached.update(missing)
            while len(cached) > self._CACHE_ROWS:
                cached.popitem(last=False)
        for head, (row, payload) in enumerate(zip(rows, payloads, strict=False)):
            start = head * stride
            out_bytes[start:start + stride] = missing[row] if payload is None else payload

    def _gather_native_batch(self, indices, destination):
        if indices.size == 0:
            return
        unique, inverse = np.unique(indices, return_inverse=True)
        locations = [self._row_location(int(row)) for row in unique.tolist()]
        if len(locations) > 1:
            self._prefetch_locations(locations)
        width = destination.shape[1]
        decoded = np.empty((len(unique), width), dtype=np.uint8)
        rows_per_chunk = max(1, 256)
        for chunk_start in range(0, len(locations), rows_per_chunk):
            chunk_end = min(chunk_start + rows_per_chunk, len(locations))
            count = chunk_end - chunk_start
            packed = bytearray(count * self._row_bytes)
            for i, (shard, local) in enumerate(locations[chunk_start:chunk_end]):
                pos = i * self._row_bytes
                with self._read(shard, local * self._row_bytes, self._row_bytes) as payload:
                    packed[pos:pos + self._row_bytes] = payload
            chunk_bytes = self._decode_native_packed(packed, count)
            decoded[chunk_start:chunk_end] = np.frombuffer(chunk_bytes, dtype=np.uint8).reshape(count, width)
        np.take(decoded, inverse, axis=0, out=destination, mode="clip")

    def _gather_q8_rows(self, rows, out_bytes, *, prefetched=False):
        cached = self._cache
        payloads = [cached.get(row) for row in rows]
        missing = dict.fromkeys(row for row, payload in zip(rows, payloads, strict=False) if payload is None)
        stride = self._out_row_bytes
        if missing:
            locations = [self._row_location(row) for row in missing]
            if not self._ram_lookup and not prefetched and len(locations) > 1:
                self._prefetch_locations(locations)
            packed = bytearray(len(missing) * self._row_bytes)
            for i, (shard, local) in enumerate(locations):
                start = i * self._row_bytes
                with self._read(shard, local * self._row_bytes, self._row_bytes) as payload:
                    packed[start:start + self._row_bytes] = payload
            decoded = dequantize_q8_0_rows(packed, len(missing), self._descriptor["host_dtype"])
            for i, row in enumerate(missing):
                start = i * stride
                missing[row] = decoded[start:start + stride]
            cached.update(missing)
            while len(cached) > self._CACHE_ROWS:
                cached.popitem(last=False)
        for head, (row, payload) in enumerate(zip(rows, payloads, strict=False)):
            start = head * stride
            out_bytes[start:start + stride] = missing[row] if payload is None else payload

    def _read_row(self, row):
        shard, local_row = self._row_location(row)
        with self._read(shard, local_row * self._row_bytes, self._row_bytes) as payload:
            if self._native_encoding is not None:
                torch = _torch()
                packed = torch.frombuffer(bytearray(payload), dtype=torch.uint8).reshape(1, -1)
                return decode_native_rows(packed, self._native_encoding).numpy().tobytes()
            scale = shard.get("weight_scale")
            if scale is None:
                return bytes(payload)
            with self._read(scale, local_row * 4 if scale["per_row"] else 0, 4) as weight_scale:
                return dequantize_row(payload, weight_scale, self._descriptor["host_dtype"])

    def _read(self, span, relative, nbytes):
        path = self._sources[span["source"]]
        if path in self._row_files:
            return memoryview(self._row_files[path].read(span["offset"] + relative, nbytes))
        try:
            mapped = self._files.get(path)
            if mapped is None:
                mapped = self._map_source(path)
            _, source = mapped
        except (OSError, ValueError) as error:
            raise RuntimeContractError(f"Cannot read host staging row from {path}: {error}.") from error
        start = span["offset"] + relative
        if start + nbytes > len(source):
            raise RuntimeContractError(f"Short host staging row read from {path}.")
        return source[start:start + nbytes]

    def close(self):
        if self._fp8 is not None:
            self._fp8 = None
            self._fp8_owner.release()
        self._device_table = None
        if "_index_buffers" in self.__dict__:
            self._index_buffers.clear()
        self._packed_gather.close()
        self._cache.clear()
        self._cached_row.cache_clear()
        for source in self._row_files.values():
            source.close()
        self._host_bytes.release()
        for mapping, view in self._files.values():
            view.release()
            mapping.close()
        self._files.clear()


class ArtifactHostTokenEmbedding:
    """Keep the vocabulary in host memory and stage one decoded row per step."""

    _CACHE_ROWS = 4096

    def __init__(self, path, descriptor, vocab_size, *, pin_memory):
        torch = _torch()
        width = descriptor["host_shape"][1]
        self._q8_0 = descriptor.get("encoding") == "q8_0"
        self._ram_lookup = self._q8_0 and os.environ.get("FLAGMEGA_PLE_RAM") == "1"
        self._packed_gather = _PackedRowGather()
        self._host_dtype = descriptor.get("host_dtype", "bfloat16")
        dtype = getattr(torch, self._host_dtype)
        self._row_bytes = width * dtype.itemsize
        self._padding_idx = descriptor["padding_idx"]
        self._zeros = bytes(self._row_bytes)
        self._vocab_size = vocab_size
        self._packed_stride = descriptor["row_bytes"] if self._q8_0 else 0
        self._mapping = None
        self._q8_view = None
        self._q8_rows = None
        self._native_dequant = None
        self._embedding_address = None
        self._cache = OrderedDict()
        self._weight = None
        self._bytes = None
        try:
            if self._q8_0:
                import numpy as np

                offset = descriptor["offset"]
                expected_nbytes = vocab_size * self._packed_stride
                with open(path, "rb") as source:
                    self._mapping = mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ)
                if offset + expected_nbytes > len(self._mapping):
                    raise RuntimeContractError(f"Short host token embedding read from {path}.")
                if self._ram_lookup:
                    _populate_lookup_mapping(self._mapping)
                self._q8_view = memoryview(self._mapping)[offset:offset + expected_nbytes]
                self._q8_rows = np.frombuffer(self._q8_view, dtype=np.uint8).reshape(vocab_size, self._packed_stride)
            else:
                self._weight = torch.empty((vocab_size, width), dtype=dtype, device="cpu", pin_memory=pin_memory)
                self._bytes = memoryview(self._weight.view(torch.uint8).numpy()).cast("B")
                with open(path, "rb") as source:
                    source.seek(descriptor["offset"])
                    if source.readinto(self._bytes) != descriptor["nbytes"]:
                        raise RuntimeContractError(f"Short host token embedding read from {path}.")
        except BaseException:
            self.close()
            raise

    def gather_into(self, token, context, out_bytes):
        if token == self._padding_idx:
            out_bytes[:] = self._zeros
            return
        if self._q8_0:
            row_bytes = self._cache.get(token)
            if row_bytes is None:
                start = token * self._packed_stride
                row_bytes = dequantize_q8_0_rows(
                    self._q8_view[start:start + self._packed_stride], 1, self._host_dtype,
                )
                self._cache[token] = row_bytes
                if len(self._cache) > self._CACHE_ROWS:
                    self._cache.popitem(last=False)
            out_bytes[:] = row_bytes
            return
        start = token * self._row_bytes
        out_bytes[:] = self._bytes[start:start + self._row_bytes]

    def bind_native_dequant(self, dequant):
        self._native_dequant = dequant
        self._embedding_address = self._q8_rows.ctypes.data

    @property
    def native_draft_row_table(self):
        if self._embedding_address is None:
            return None
        padding = -1 if self._padding_idx is None else self._padding_idx
        return self._embedding_address, self._packed_stride // 34, padding

    def gather_anchor_into(self, token, out_bytes):
        if (self._native_dequant is None or token == self._padding_idx or token in self._cache
                or len(out_bytes) != self._row_bytes):
            self.gather_into(token, (), out_bytes)
            return
        address = ctypes.addressof(ctypes.c_uint8.from_buffer(out_bytes))
        self._native_dequant(self._embedding_address + token * self._packed_stride, address,
                             self._packed_stride // 34)
        self._cache[token] = bytes(out_bytes)
        if len(self._cache) > self._CACHE_ROWS:
            self._cache.popitem(last=False)

    @property
    def packed_token_bytes(self):
        return self._packed_stride

    def gather_packed_batch_into(self, tokens, context, output):
        indices = tokens.to(device="cpu", dtype=_torch().int64).numpy()
        destination = output.numpy()
        self._packed_gather.copy(self._q8_rows, indices, destination)
        if self._padding_idx is not None:
            destination[indices == self._padding_idx] = 0

    def gather_batch_into(self, tokens, context, output):
        torch = _torch()
        if self._q8_0:
            import numpy as np

            indices = tokens.to(device="cpu", dtype=torch.int64).reshape(-1).numpy()
            destination = output.view(torch.uint8).numpy().reshape(indices.size, self._row_bytes)
            if indices.size == 1 and destination.flags.c_contiguous:
                token = int(indices[0])
                if 0 <= token < self._vocab_size:
                    self.gather_into(token, context, memoryview(destination).cast("B"))
                    return
            if indices.size:
                unique, inverse = np.unique(indices, return_inverse=True)
                packed = self._q8_rows[unique]
                values = q8_0_float_rows(packed, len(unique))
                if self._host_dtype == "bfloat16":
                    rounded = torch.from_numpy(values).to(torch.bfloat16).view(torch.uint16).numpy()
                    np.copyto(rounded, 0x7fc0, where=np.isnan(values))
                    decoded = rounded.astype("<u2", copy=False).view(np.uint8).reshape(len(unique), self._row_bytes)
                else:
                    decoded = values.astype("<f4", copy=False).view(np.uint8).reshape(len(unique), self._row_bytes)
                np.take(decoded, inverse, axis=0, out=destination, mode="clip")
            if self._padding_idx is not None:
                output.masked_fill_((tokens == self._padding_idx)[:, None], 0)
            return
        torch.index_select(self._weight, 0, tokens, out=output)
        if self._padding_idx is not None:
            output.masked_fill_((tokens == self._padding_idx)[:, None], 0)

    def close(self):
        self._packed_gather.close()
        self._cache.clear()
        self._q8_rows = None
        if self._q8_view is not None:
            self._q8_view.release()
            self._q8_view = None
        if self._mapping is not None:
            self._mapping.close()
            self._mapping = None
        if self._bytes is not None:
            self._bytes.release()
            self._bytes = None
        self._weight = None


class ExternalHostTokenEmbedding:
    """Decode only the requested Q8_0 rows, using bounded reads from SSD."""

    _CACHE_ROWS = 4096

    def __init__(self, path, descriptor):
        self._source = _HostRowFile(path)
        self._descriptor = descriptor
        self._host_dtype = descriptor.get("host_dtype", "bfloat16")
        dtype = getattr(_torch(), self._host_dtype)
        self._out_row_bytes = descriptor["host_shape"][1] * dtype.itemsize
        self._zeros = bytes(self._out_row_bytes)
        self._cache = OrderedDict()

    def gather_into(self, token, context, out_bytes):
        descriptor = self._descriptor
        if token == descriptor["padding_idx"]:
            out_bytes[:] = self._zeros
            return
        cached = self._cache.get(token)
        if cached is not None:
            self._cache.move_to_end(token)
            out_bytes[:] = cached
            return
        row_bytes = descriptor["row_bytes"]
        relative = token * row_bytes
        if relative < 0 or relative + row_bytes > descriptor["nbytes"]:
            raise RuntimeContractError("Host token embedding index is out of bounds.")
        payload = self._source.read(descriptor["offset"] + relative, row_bytes)
        decoded = dequantize_q8_0_rows(payload, 1, self._host_dtype)
        self._cache[token] = decoded
        if len(self._cache) > self._CACHE_ROWS:
            self._cache.popitem(last=False)
        out_bytes[:] = decoded

    def gather_batch_into(self, tokens, context, output):
        torch = _torch()
        descriptor = self._descriptor
        row_bytes = descriptor["row_bytes"]
        base_offset = descriptor["offset"]
        nbytes = descriptor["nbytes"]
        padding_idx = descriptor["padding_idx"]
        indices = tokens.to(device="cpu", dtype=torch.int64).reshape(-1).numpy()
        destination = output.view(torch.uint8).numpy().reshape(indices.size, self._out_row_bytes)
        if indices.size == 0:
            return
        unique, inverse = np.unique(indices, return_inverse=True)
        for token in unique.tolist():
            if token == padding_idx:
                continue
            relative = token * row_bytes
            if relative < 0 or relative + row_bytes > nbytes:
                raise RuntimeContractError("Host token embedding index is out of bounds.")
            self._source.advise_willneed(base_offset + relative, row_bytes)
        decoded = np.empty((len(unique), self._out_row_bytes), dtype=np.uint8)
        valid_positions = []
        packed = bytearray()
        for pos, token in enumerate(unique.tolist()):
            if token == padding_idx:
                decoded[pos] = 0
                continue
            cached = self._cache.get(token)
            if cached is not None:
                decoded[pos] = np.frombuffer(cached, dtype=np.uint8)
                continue
            packed.extend(self._source.read(base_offset + token * row_bytes, row_bytes))
            valid_positions.append((pos, token))
        if valid_positions:
            raw_decoded = dequantize_q8_0_rows(packed, len(valid_positions), self._host_dtype)
            stride = self._out_row_bytes
            for idx, (pos, token) in enumerate(valid_positions):
                row_slice = raw_decoded[idx * stride:(idx + 1) * stride]
                decoded[pos] = np.frombuffer(row_slice, dtype=np.uint8)
                self._cache[token] = row_slice
            while len(self._cache) > self._CACHE_ROWS:
                self._cache.popitem(last=False)
        np.take(decoded, inverse, axis=0, out=destination, mode="clip")

    def close(self):
        self._cache.clear()
        self._source.close()


@dataclass(frozen=True)
class HostStagedPrefix:
    """Non-paged state for one retained prefix of the live KV allocation."""

    length: int
    convolution: Any
    recurrent: Any
    history: tuple[Any, ...]
    context: tuple[int, ...]


@dataclass
class HostStagedDecodeState:
    gdn: GatedDeltaNetState
    paged: object
    index: object
    history: tuple
    next_history: tuple
    context: list[int]
    length: int = 0
    rows: tuple = ()
    pinned_rows: tuple = ()
    pinned_bytes: tuple = ()
    graph_input_ids: object = None
    graph_next_token: object = None
    staging_complete: object = None
    row_slab: object = None
    pinned_row_slab: object = None
    slab_rows: tuple = ()
    slab_row_pointers: tuple = ()
    pinned_next_token: object = None
    staged_token: tuple | None = None
    staged_token_value: int | None = None
    binding_template: dict = field(default_factory=dict, repr=False)
    reference_values: tuple = field(default=(), repr=False)
    prefill_staging: tuple | None = field(default=None, repr=False)
    packed_q8_staging: Any = field(default=None, repr=False)
    alternate_staging: tuple | None = field(default=None, repr=False)
    token_states: tuple = ()
    gdn_updates: object = None
    history_steps: tuple = ()
    step_context: tuple = ((), ())
    kept_rows: object = None
    gate_padding: object = None
    kept_tokens: int | None = None
    hidden_streams: object = None
    dflash_taps: object = None
    use_alternate_staging: bool = False
    vmm_paged: object = field(default=None, repr=False)
    vmm_index: object = field(default=None, repr=False)
    vmm_initial_bytes: tuple[int, int] = (0, 0)
    kv_mapped_tokens: int = 0
    dflash_outputs: tuple = ()
    history_swapped: bool = False
    verify_buffers: object = field(default=None, repr=False)
    verify_transactions: dict = field(default_factory=dict, repr=False)
    verify_trace: object = field(default=None, repr=False)

    def close(self, *, return_page=None) -> None:
        """Release any owned VMM KV buffers and drop tensor references."""
        self.reference_values = ()
        self.binding_template = None
        self.verify_buffers = None
        self.verify_transactions.clear()
        self.verify_trace = None
        self.dflash_outputs = ()
        self.paged = None
        self.index = None
        if self.vmm_paged is not None:
            self.vmm_paged.close(return_page=return_page)
            self.vmm_paged = None
        if self.vmm_index is not None:
            self.vmm_index.close(return_page=return_page)
            self.vmm_index = None
        self.kv_mapped_tokens = 0


def bank_graph_split_boundaries(specs):
    """Yield launch indices that can start a graph without an open fork."""
    open_forks = 0
    for index, spec in enumerate(specs):
        forks = sum(bool(spec.get(key)) for key in ("fork_gather", "fork_shared"))
        joins = sum(bool(spec.get(key)) for key in ("join_gather", "join_shared"))
        if not (open_forks or forks or joins):
            yield index
        open_forks = max(0, open_forks + forks - joins)


class HostStagedDecodeEntry:
    result_kind = "host_staged_logits_token_state"
    _staging_device: bool = True

    def __init__(self, artifact, manifest, ir_module, kernel, **kwargs):
        if not _is_host_staged_decode_entry(ir_module):
            raise RuntimeContractError("Host-staged decode has an incompatible entry ABI.")
        super().__init__(artifact, manifest, ir_module, kernel, **kwargs)
        self._tables = ()
        self._staged_rows = ()
        self._native_verify_gather = None
        self._cuda_graphs = OrderedDict()
        self._seen_cuda_graph_keys = OrderedDict()
        self._graph_stream = None
        self._graph_compatible = False
        self._io_guard = None
        self._host_step_graphs = OrderedDict()
        self._states: weakref.WeakValueDictionary = weakref.WeakValueDictionary()
        self._function = self.buffer_plan.function_map[ir_module.entry]
        self._parameter_types = tuple(ir_module.node_map[node].type for node, _ in self._function.parameters)
        self._output_types = tuple(ir_module.node_map[node].type for node, _ in self._function.outputs)
        try:
            self._paged_config = paged_attention_state_config_from_type(self._parameter_types[2])
            self._index_config = paged_attention_state_config_from_type(self._parameter_types[3])
        except IRSchemaError as error:
            raise RuntimeContractError(f"Host-staged decode has an invalid cache ABI: {error}") from error

    def load(self, device="cuda:0", *, shared_rdata=None):
        return HostStagedDecodeEntry._load_host_tables(self, lambda: super(HostStagedDecodeEntry, self).load(
            device, shared_rdata=shared_rdata,
        ))

    def _load_bucket_pools(self, device, **options):
        load_pools = super()._load_bucket_pools
        return self._load_host_tables(lambda: load_pools(device, **options))

    def _load_host_tables(self, load_pools):
        if self.runtime_state is not RuntimeState.CREATED:
            raise RuntimeContractError("Host-staged decode load requires a fresh runtime context.")
        descriptor = self.manifest.get("host_staging")
        if descriptor is None:
            raise ArtifactError("Host-staged decode requires a host staging descriptor.")
        if getattr(self, "_trust_verified", False):
            for source in descriptor["sources"]:
                path = resolve_artifact_path(self.artifact, source["path"])
                if not path.is_file() or path.stat().st_size != source["nbytes"]:
                    raise ArtifactError(f"Host staging source size mismatch: {source['path']}.")
        else:
            verify_host_staging_payload(self.artifact, descriptor["sources"])
        sources = tuple(resolve_artifact_path(self.artifact, source["path"]) for source in descriptor["sources"])
        verify_host_staging_abi(self.ir_module, descriptor)
        tables = tuple(ArtifactHostLookupTable(
            sources, table, eos=descriptor["eos_token_id"], heads_per_ngram=descriptor["heads_per_ngram"],
        ) for table in descriptor["tables"])
        self._tables = tuple(zip(tables, descriptor["tables"], strict=True))
        self._staged_rows = self._tables
        torch = _torch()
        try:
            load_pools()
            self._staging_cuda = torch.device(self._device).type == "cuda"
            embedding = descriptor.get("token_embedding")
            if embedding is not None:
                source = sources[embedding["source"]]
                if embedding.get("ggml_type") == "Q8_0":
                    table = ExternalHostTokenEmbedding(source, embedding)
                else:
                    table = ArtifactHostTokenEmbedding(source, embedding, descriptor["vocab_size"],
                                                       pin_memory=self._staging_cuda)
                self._staged_rows += ((table, {"host_dtype": "bfloat16", **embedding}),)
                if self._staging_cuda and self.manifest.get("target") == "nvidia-sm120":
                    self._bind_native_host_rows(table)
        except BaseException:
            self._release_resources()
            raise
        self._config = descriptor
        self._tokens = int(self.ir_module.metadata.get("tokens_per_call") or 1)
        self._slots = int(self.ir_module.metadata.get("rollback_slots", self._tokens - 1))
        self._kept_rows = int(self.ir_module.metadata.get("prefill_kept_rows") or 0)
        self._staging_device = device_namespace(torch, self._device) is not None
        self._io_device = torch.device(self._device)
        self._io_contracts = tuple(
            (name, torch.Tensor, (1,) if name == "input_ids" else _runtime_tensor_shape(value, name),
             _torch_dtype(torch, value.dtype))
            for name, value in (
                ("input_ids", logical_type(self._parameter_types[0])),
                ("logits", logical_type(self._output_types[0])),
                ("next_token", logical_type(self._output_types[1])),
            )
        )
        self._capacity = min(self._paged_config.max_sequence_length, self._index_config.max_sequence_length)
        return self

    def create_state(self, *, shared_state=None):
        self._require_loaded()
        torch = _torch()
        if shared_state is not None:
            gdn = shared_state.gdn
            trace = getattr(shared_state, "verify_trace", None)
        else:
            gdn = GatedDeltaNetState(**{
                name: _allocate_tensor(torch, value, self._device, zero=True)
                for name, value in self._parameter_types[1].fields
                if name in ("convolution", "recurrent")
            })
            trace = None
            if self.ir_module.metadata.get("speculative_state_abi") == 1:
                from flagmega.runtime.backends.triton.verify_state_runtime import VerifyTraceArena

                trace_tokens = dict(self._parameter_types[1].fields)["gdn_conv_qkv"].shape[1].fixed_value
                trace = VerifyTraceArena(device=self._device, ple_output=True, tokens=trace_tokens,
                                         ple_ring=trace_tokens > 8)
        histories = tuple(logical_type(value) for value in self._parameter_types[5:4 + 2 * len(self._tables):2])
        if self._staging_cuda:
            row_specs = []
            extent = 0
            for _, table in self._staged_rows:
                dtype, shape = getattr(torch, table["host_dtype"]), self._call_shape(table)
                extent = -(-extent // 256) * 256
                end = extent + prod(shape) * dtype.itemsize
                row_specs.append((extent, end, dtype, shape))
                extent = end
            pinned_slab = torch.empty(extent, dtype=torch.uint8, device="cpu", pin_memory=True)
            device_slab = torch.empty_like(pinned_slab, device=self._device)
            pinned_rows, rows = (
                tuple(slab[start:end].view(dtype).view(shape) for start, end, dtype, shape in row_specs)
                for slab in (pinned_slab, device_slab)
            )
        else:
            pinned_slab = device_slab = None
            pinned_rows = tuple(torch.empty(
                self._call_shape(table), dtype=getattr(torch, table["host_dtype"]),
                device="cpu", pin_memory=self._staging_device,
            ) for _, table in self._staged_rows)
            rows = (tuple(torch.empty_like(row, device=self._device) for row in pinned_rows)
                    if self._staging_device else pinned_rows)
        next_token_type = logical_type(self._output_types[1])

        def writable_bytes(cpu_rows):
            return tuple(memoryview(row.view(torch.uint8).numpy()).cast("B") for row in cpu_rows)

        alternate_staging = None
        if self._staging_device and not self._staging_cuda:
            alternate_rows = tuple(torch.empty_like(row, pin_memory=True) for row in pinned_rows)
            alternate_staging = alternate_rows, writable_bytes(alternate_rows), make_event(torch, self._device)
        vmm_paged = vmm_index = None
        vmm_initial_bytes = (0, 0)
        if shared_state is not None:
            paged_state = shared_state.paged
            index_state = shared_state.index
            vmm_paged = shared_state.vmm_paged
            vmm_index = shared_state.vmm_index
            vmm_initial_bytes = shared_state.vmm_initial_bytes
            history_tensors = shared_state.history
            next_history_tensors = shared_state.next_history
        else:
            if self._staging_cuda:
                from flagmega.runtime.memory.cuda_vmm import VmmBuffer, vmm_supported

                dev_obj = torch.device(self._device)
                dev_index = 0 if dev_obj.index is None else int(dev_obj.index)
                if vmm_supported(dev_index):
                    paged_dtype = getattr(torch, self._paged_config.cache_dtype.value)
                    index_dtype = getattr(torch, self._index_config.cache_dtype.value)
                    paged_block_bytes = prod(self._paged_config.storage_shape[1:]) * paged_dtype.itemsize
                    index_block_bytes = prod(self._index_config.storage_shape[1:]) * index_dtype.itemsize
                    paged_max_bytes = self._paged_config.num_blocks * paged_block_bytes
                    index_max_bytes = self._index_config.num_blocks * index_block_bytes
                    initial_paged_bytes = min(24, self._paged_config.num_blocks) * paged_block_bytes
                    initial_index_bytes = min(24, self._index_config.num_blocks) * index_block_bytes
                    vmm_paged = VmmBuffer(dev_index, paged_max_bytes)
                    try:
                        vmm_index = VmmBuffer(dev_index, index_max_bytes)
                        vmm_paged.grow_to(initial_paged_bytes)
                        vmm_index.grow_to(initial_index_bytes)
                    except BaseException:
                        vmm_paged.close()
                        if vmm_index is not None:
                            vmm_index.close()
                        raise
                    vmm_initial_bytes = (initial_paged_bytes, initial_index_bytes)
                    paged_state = create_paged_attention_state(
                        self._paged_config, device=self._device,
                        pool=vmm_paged.tensor.view(paged_dtype).view(self._paged_config.storage_shape),
                    )
                    index_state = create_paged_attention_state(
                        self._index_config, device=self._device,
                        pool=vmm_index.tensor.view(index_dtype).view(self._index_config.storage_shape),
                    )
                else:
                    paged_state = create_paged_attention_state(self._paged_config, device=self._device)
                    index_state = create_paged_attention_state(self._index_config, device=self._device)
            else:
                paged_state = create_paged_attention_state(self._paged_config, device=self._device)
                index_state = create_paged_attention_state(self._index_config, device=self._device)
            history_tensors = tuple(_allocate_tensor(torch, value, self._device, zero=True) for value in histories)
            next_history_tensors = tuple(_allocate_tensor(torch, value, self._device) for value in histories)
        input_ids_type = logical_type(self._parameter_types[0])
        single_token_entry = input_ids_type.shape[0].value == 1
        state = HostStagedDecodeState(
            gdn, paged_state, index_state,
            history_tensors,
            next_history_tensors,
            [self._config["eos_token_id"]] * (self._config["ngram_size"] - 1),
            rows=rows, pinned_rows=pinned_rows,
            pinned_bytes=writable_bytes(pinned_rows),
            graph_input_ids=_allocate_tensor(torch, input_ids_type, self._device) if single_token_entry else None,
            graph_next_token=_allocate_tensor(torch, logical_type(self._output_types[1]), self._device),
            staging_complete=make_event(torch, self._device) if self._staging_device else None,
            row_slab=device_slab, pinned_row_slab=pinned_slab, slab_rows=rows,
            slab_row_pointers=tuple(row.data_ptr() for row in rows),
            pinned_next_token=torch.empty(
                _runtime_tensor_shape(next_token_type, "next_token"), device="cpu", pin_memory=True,
                dtype=_torch_dtype(torch, next_token_type.dtype),
            ) if self._staging_cuda and self._expert_bank is not None else None,
            dflash_outputs=tuple(
                _allocate_tensor(torch, logical_type(value), self._device) for value in self._output_types[-2:]
            ) if single_token_entry and "dflash_tap_layers" in self.ir_module.metadata else (),
            verify_trace=trace,
            alternate_staging=alternate_staging,
            vmm_paged=vmm_paged,
            vmm_index=vmm_index,
            vmm_initial_bytes=vmm_initial_bytes,
        )
        state.kv_mapped_tokens = self._compute_kv_mapped_tokens(state)
        slots = self._slots
        if slots:
            first = len(self._function.parameters) - slots - 1
            state.token_states = tuple(GatedDeltaNetState(**{
                name: _allocate_tensor(torch, value, self._device, zero=True)
                for name, value in self._parameter_types[first + t].fields
            }) for t in range(slots))
            state.gdn_updates = GatedDeltaNetUpdates(_allocate_tensor(
                torch, self._parameter_types[-1].fields[0][1], self._device, zero=True))
        if self._kept_rows:
            state.kept_rows, state.gate_padding = (
                _allocate_tensor(torch, logical_type(value), self._device) for value in self._parameter_types[-2:])
            self.keep_tokens(state, self._tokens)
        if self._tokens > 1:
            taps = self._dflash_taps()
            last = len(self._output_types) - taps
            if slots:
                steps = self._output_types[last - len(self._tables) - 1:last - 1]
                state.history_steps = tuple(_allocate_tensor(torch, logical_type(value), self._device)
                                            for value in steps)
            state.hidden_streams = _allocate_tensor(torch, logical_type(self._output_types[last - 1]), self._device)
            if taps:
                state.dflash_taps = _allocate_tensor(torch, logical_type(self._output_types[-1]), self._device)
        if shared_state is None:
            self._states[id(state)] = state
        return state

    def _compute_kv_mapped_tokens(self, state) -> int:
        if state.vmm_paged is None or state.vmm_index is None:
            return self._capacity
        paged_block_bytes = prod(self._paged_config.storage_shape[1:]) * state.paged.kv_caches.element_size()
        index_block_bytes = prod(self._index_config.storage_shape[1:]) * state.index.kv_caches.element_size()
        paged_tokens = (state.vmm_paged.mapped_bytes // paged_block_bytes) * self._paged_config.block_size
        index_tokens = (state.vmm_index.mapped_bytes // index_block_bytes) * self._index_config.block_size
        return min(self._capacity, paged_tokens, index_tokens)

    def _dflash_taps(self):
        """1 when the verify step also returns the DFlash2 taps (its last output), else 0."""
        slots, tables = self._slots, len(self._tables)
        return len(self._output_types) - 5 - tables - slots - (tables if slots else 0) - (self._tokens > 1)

    def _call_shape(self, table):
        shape = tuple(table["host_shape"])
        return (getattr(self, "_tokens", 1) * shape[0], *shape[1:])

    def ensure_kv_capacity(self, state, needed_tokens: int) -> None:
        """Map additional physical VMM pages into fixed-VA KV caches without changing data_ptr or graphs."""
        self._require_loaded()
        if needed_tokens > self._capacity:
            raise RuntimeContractError("Host-staged context exceeds artifact cache capacity.")
        if state.vmm_paged is None or state.vmm_index is None:
            return
        if needed_tokens <= state.kv_mapped_tokens:
            return
        paged_blocks = min(
            self._paged_config.num_blocks,
            (needed_tokens + self._paged_config.block_size - 1) // self._paged_config.block_size,
        )
        index_blocks = min(
            self._index_config.num_blocks,
            (needed_tokens + self._index_config.block_size - 1) // self._index_config.block_size,
        )
        paged_block_bytes = prod(self._paged_config.storage_shape[1:]) * state.paged.kv_caches.element_size()
        index_block_bytes = prod(self._index_config.storage_shape[1:]) * state.index.kv_caches.element_size()
        need_paged = paged_blocks * paged_block_bytes
        need_index = index_blocks * index_block_bytes
        p_pages = state.vmm_paged.pages_needed_for(need_paged)
        i_pages = state.vmm_index.pages_needed_for(need_index)
        if p_pages + i_pages > 0:
            torch = _torch()
            tail_borrow = getattr(self, "_tail_borrow", None)
            use_borrow = False
            if tail_borrow is not None and tail_borrow.has_vmm:
                if tail_borrow.kv_pages_lent > 0:
                    use_borrow = True
                elif torch.device(self._device).type == "cuda":
                    need_vram = (p_pages + i_pages) * state.vmm_paged.granularity + 256 * 1024 * 1024
                    free_bytes, _ = torch.cuda.mem_get_info(self._device)
                    if free_bytes < need_vram:
                        torch.cuda.empty_cache()
                        free_bytes, _ = torch.cuda.mem_get_info(self._device)
                    use_borrow = free_bytes < need_vram
                else:
                    use_borrow = True
            borrow_fn = tail_borrow.borrow_kv_pages if use_borrow else None
            if p_pages > 0:
                state.vmm_paged.grow_to(need_paged, borrow_pages=borrow_fn)
            if i_pages > 0:
                state.vmm_index.grow_to(need_index, borrow_pages=borrow_fn)
            self._synchronize_device(torch)
        state.kv_mapped_tokens = self._compute_kv_mapped_tokens(state)

    def snapshot_prefix(self, state):
        return HostStagedPrefix(
            state.length,
            state.gdn.convolution.to("cpu", copy=True),
            state.gdn.recurrent.to("cpu", copy=True),
            tuple(history.to("cpu", copy=True) for history in state.history),
            tuple(state.context),
        )

    def restore_prefix(self, state, prefix):
        """Restore recurrent state while retaining the valid rows of the live KV caches."""
        if not 0 < prefix.length <= state.length:
            raise RuntimeContractError("Prefix checkpoint is outside the live KV sequence.")
        state.gdn.convolution.copy_(prefix.convolution)
        state.gdn.recurrent.copy_(prefix.recurrent)
        if state.gdn_updates is not None:
            state.gdn_updates.keep(0)
        for history, saved in zip(state.history, prefix.history, strict=True):
            history.copy_(saved)
        state.context[:] = prefix.context
        state.length = prefix.length
        for cache in (state.paged, state.index):
            cache.seq_lens.fill_(prefix.length)
            cache.slot_mapping.fill_(prefix.length - 1)
        state.staged_token = None
        state.staged_token_value = None

    def reset_state(self, state, *, preserve_graphs=False):
        """Restore the initial decode state using the existing fixed-VA device buffers."""
        self._require_loaded()
        torch = _torch()
        if preserve_graphs:
            if getattr(self, "_staging_device", True) and state.history_swapped:
                state.history, state.next_history = state.next_history, state.history
                state.history_swapped = False
        else:
            self._clear_cuda_graphs()
            self._clear_step_graphs()
        self._synchronize_device(torch)
        if any(host.nbytes > 64 << 20 for host, _, _ in (getattr(state, "prefill_staging", None) or ())):
            state.prefill_staging = None
            state.packed_q8_staging = None
        if state.vmm_paged is not None and state.vmm_index is not None:
            tail_borrow = getattr(self, "_tail_borrow", None)
            if state.vmm_paged.has_borrowed_pages or state.vmm_index.has_borrowed_pages:
                ret_fn = tail_borrow.return_kv_page if tail_borrow is not None and tail_borrow.has_vmm else None
                state.vmm_paged.shrink_to(state.vmm_initial_bytes[0], return_page=ret_fn)
                state.vmm_index.shrink_to(state.vmm_initial_bytes[1], return_page=ret_fn)
                if tail_borrow is not None:
                    tail_borrow.finish_kv_return()
                state.kv_mapped_tokens = self._compute_kv_mapped_tokens(state)
            state.vmm_paged.zero_mapped()
            state.vmm_index.zero_mapped()
        else:
            for cache in (state.paged, state.index):
                cache.kv_caches.zero_()
        state.gdn.convolution.zero_()
        state.gdn.recurrent.zero_()
        if getattr(state, "gdn_updates", None) is not None:
            state.gdn_updates.keep(0)
        for cache in (state.paged, state.index):
            cache.seq_lens.zero_()
            cache.slot_mapping.zero_()
            if (starts := getattr(cache, "query_start_loc", None)) is not None:
                starts[:1].zero_()
                starts[1:].fill_(1)
        for history in state.history:
            history.zero_()
        state.context[:] = [self._config["eos_token_id"]] * (self._config["ngram_size"] - 1)
        state.length = 0
        state.staged_token = None
        state.staged_token_value = None
        if getattr(self, "_staging_cuda", False):
            self._synchronize_device(torch)

    def run_cli_steps(self, step_inputs: Sequence[Any], *, owner=None) -> dict[str, Any]:
        owner = self if owner is None else owner
        state = self.create_state()
        try:
            logits, next_token = self.create_outputs()
            owner.prepare(step_inputs[0], state, logits=logits, next_token=next_token)
            for step_input in step_inputs:
                owner.run_into(logits, next_token, step_input, state)
            self._synchronize_device(_torch())
            vmm_paged = getattr(state, "vmm_paged", None)
            vmm_index = getattr(state, "vmm_index", None)
            if vmm_paged is not None and vmm_index is not None:
                paged_block_bytes = prod(self._paged_config.storage_shape[1:]) * state.paged.kv_caches.element_size()
                index_block_bytes = prod(self._index_config.storage_shape[1:]) * state.index.kv_caches.element_size()
                paged_blocks = min(self._paged_config.num_blocks, vmm_paged.mapped_bytes // paged_block_bytes)
                index_blocks = min(self._index_config.num_blocks, vmm_index.mapped_bytes // index_block_bytes)
                kv_caches = state.paged.kv_caches[:paged_blocks].detach().cpu()
                index_caches = state.index.kv_caches[:index_blocks].detach().cpu()
            else:
                kv_caches = state.paged.kv_caches.detach().cpu()
                index_caches = state.index.kv_caches.detach().cpu()
            return {
                "logits": logits.detach().cpu(),
                "next_token": next_token.detach().cpu(),
                "convolution_state": state.gdn.convolution.detach().cpu(),
                "recurrent_state": state.gdn.recurrent.detach().cpu(),
                "kv_caches": kv_caches,
                "index_caches": index_caches,
                "ple_history": tuple(value.detach().cpu() for value in state.history),
                "seq_lens": state.paged.seq_lens.detach().cpu(),
            }
        finally:
            if hasattr(state, "close"):
                state.close()

    def create_outputs(self):
        self._require_loaded()
        torch = _torch()
        return tuple(_allocate_tensor(torch, logical_type(value), self._device)
                     for value in self._output_types[:2])

    def _validate_step(self, input_ids, state, logits, next_token, *, token_value=None):
        if self._io_guard is None or not self._io_guard(input_ids, logits, next_token):
            for (name, tensor, shape, dtype), value in zip(
                self._io_contracts, (input_ids, logits, next_token), strict=True
            ):
                if (
                    not isinstance(value, tensor)
                    or value.shape != shape
                    or value.dtype != dtype
                    or value.device != self._io_device
                    or not value.is_contiguous()
                ):
                    raise RuntimeContractError(
                        f"{name} must be contiguous with shape {shape} and dtype {dtype} on {self._device}."
                    )
        if state.length >= self._capacity:
            raise RuntimeContractError("Host-staged decode exceeds artifact cache capacity.")
        step_tokens = getattr(self, "_tokens", 1)
        if step_tokens > 1:
            if state.length + step_tokens > self._capacity:
                raise RuntimeContractError("Host-staged verify step exceeds artifact cache capacity.")
            tokens = [int(value) for value in input_ids.tolist()]
        else:
            tokens = [self.read_next_token(input_ids, state) if token_value is None else token_value]
        if (len(state.context) != self._config["ngram_size"] - 1
                or any(type(value) is not int or not 0 <= value < self._config["vocab_size"]
                       for value in (*state.context, *tokens))):
            raise RuntimeContractError("Host-staged decode requires a valid token and complete n-gram context.")
        return tokens[0] if step_tokens == 1 else tokens

    @staticmethod
    def _token_version(tensor):
        if tensor.is_inference():
            return None
        return tensor._version

    def read_next_token(self, token, state):
        """Return the completed host-visible token from a decode step."""
        staged = state.staged_token
        if (staged is None or token is not staged[0]
                or token.data_ptr() != staged[1] or self._token_version(token) != staged[2]):
            if getattr(token, "is_cuda", False) and getattr(self, "_bank_stream", None) is not None:
                self._bank_stream.synchronize()
            return int(token.item())
        if state.staged_token_value is None:
            self._bank_stream.synchronize()
            state.staged_token_value = int(state.pinned_next_token.item())
        return state.staged_token_value

    def _prepare_io_guard(self, input_ids, logits, next_token):
        self._io_guard = self._tensor_guard((input_ids, logits, next_token))

    @staticmethod
    def _tensor_guard(values):
        # The optional Torch guard checks all tensor metadata in one native call.
        # The Python ABI check remains authoritative for unsupported tensor kinds.
        try:
            guard = _torch()._C._dynamo.guards.TensorGuards(
                *values, dynamic_dims_sizes=None, dynamic_dims_strides=None,
            )
        except (AttributeError, TypeError, RuntimeError, SystemError):
            return None
        return guard.check

    def _reference_tensors(self, state):
        paged, index = state.paged, state.index
        return (
            state.gdn.convolution, state.gdn.recurrent,
            paged.kv_caches, paged.query_start_loc, paged.seq_lens, paged.slot_mapping, paged.block_table,
            index.kv_caches, index.query_start_loc, index.seq_lens, index.slot_mapping, index.block_table,
            *((state.verify_trace.buffer,) if state.verify_trace is not None else ()), *state.rows,
        )

    @staticmethod
    def _state_reference_values(state):
        gdn = {"convolution": state.gdn.convolution, "recurrent": state.gdn.recurrent}
        index = _paged_state_values(state.index)
        if state.verify_trace is not None:
            gdn.update((name, getattr(state.verify_trace, name)) for name in GDN_TRACE_LAYOUT)
            index.update((name, getattr(state.verify_trace, name)) for name in INDEX_TRACE_LAYOUT)
        return gdn, _paged_state_values(state.paged), index

    def _binding_values(self, input_ids, state, logits, next_token):
        params, outputs = self._function.parameters, self._function.outputs
        reference_values = self._reference_tensors(state)
        if len(reference_values) != len(state.reference_values) or any(
                a is not b for a, b in zip(reference_values, state.reference_values, strict=True)):
            references = self._state_reference_values(state)
            template = {}
            for i, values in enumerate(references):
                template.update(_bind_ref_buffers(self._parameter_types[i + 1], params[i + 1][1], values))
                template.update(_bind_ref_buffers(self._output_types[i + 2], outputs[i + 2][1], values))
            for row, (_, descriptor) in zip(state.rows, self._staged_rows, strict=True):
                template[params[descriptor["rows_parameter_index"]][1][0]] = row
            state.binding_template = template
            state.reference_values = reference_values
        bindings = dict(state.binding_template)
        bindings.update({params[0][1][0]: input_ids, outputs[0][1][0]: logits, outputs[1][1][0]: next_token})
        for i, (_, descriptor) in enumerate(self._tables):
            bindings[params[descriptor["history_parameter_index"]][1][0]] = state.history[i]
            bindings[outputs[descriptor["next_history_output_index"]][1][0]] = state.next_history[i]
        if state.token_states:
            slots, tables = len(state.token_states), len(self._tables)
            for t, slot in enumerate(state.token_states):
                values = {"convolution": slot.convolution, "recurrent": slot.recurrent}
                index = len(params) - slots - 1 + t
                bindings.update(_bind_ref_buffers(self._parameter_types[index], params[index][1], values))
                index = len(outputs) - (state.dflash_taps is not None) - 1 - tables - slots + t
                bindings.update(_bind_ref_buffers(self._output_types[index], outputs[index][1], values))
            bindings[params[-1][1][0]] = state.gdn_updates.recurrent
        if state.kept_rows is not None:
            bindings[params[-2][1][0]] = state.kept_rows
            bindings[params[-1][1][0]] = state.gate_padding
        if state.hidden_streams is not None:
            tables = len(self._tables)
            last = len(outputs) - (state.dflash_taps is not None)
            for i, steps in enumerate(state.history_steps):
                bindings[outputs[last - tables - 1 + i][1][0]] = steps
            bindings[outputs[last - 1][1][0]] = state.hidden_streams
            if state.dflash_taps is not None:
                bindings[outputs[-1][1][0]] = state.dflash_taps
        if state.dflash_outputs:
            bindings.update((buffers[0], tensor) for (_, buffers), tensor in
                            zip(outputs[-2:], state.dflash_outputs, strict=True))
        return bindings

    def keep_tokens(self, state, count):
        """Let the next prefill chunk store the state after its first ``count`` tokens; the rest is padding."""
        if not self._kept_rows or not self._kept_rows <= count <= self._tokens:
            raise RuntimeContractError(
                f"A padded chunk keeps between {self._kept_rows} and {self._tokens} tokens of a prefill program."
            )
        if count == state.kept_tokens:
            return
        torch = _torch()
        state.kept_rows.copy_(torch.arange(count - self._kept_rows, count, dtype=state.kept_rows.dtype))
        state.gate_padding.zero_()
        state.gate_padding[count:] = -1e4
        state.kept_tokens = count

    def rollback(self, state, accepted):
        """After a verify step, keep only its first ``accepted`` tokens (1 <= accepted <= T)."""
        tokens = self._tokens
        if not 1 <= accepted <= tokens:
            raise RuntimeContractError("A verify step keeps between one and all of its tokens.")
        if state.kept_tokens is not None and accepted != state.kept_tokens:
            raise RuntimeContractError(
                "A prefill chunk is cut back to the tokens that keep_tokens named before it ran."
            )
        if accepted == tokens:
            return
        if state.kept_tokens is None:
            slot = state.token_states[accepted - 1]
            state.gdn.convolution.copy_(slot.convolution)
            state.gdn_updates.keep(accepted)
            rows = state.history[0].shape[0]
            for history, steps in zip(state.history, state.history_steps, strict=True):
                history.copy_(steps.reshape(tokens - 1, rows, -1)[accepted - 1])
        state.length -= tokens - accepted
        before, step = state.step_context
        state.context[:] = [*before, *step[:accepted]][-len(before):]
        for cache in (state.paged, state.index):
            cache.seq_lens.fill_(state.length)
            cache.slot_mapping.fill_(state.length - 1)

    def materialize(self, state):
        """Apply the last verify step's kept updates, so that other modules can continue from ``state``."""
        if state.gdn_updates is not None:
            materialize_gdn_updates(state.gdn.recurrent, state.gdn_updates)

    def _auto_device_ngram_table(self) -> bool:
        """Auto-enable GPU-resident FP8 n-gram tables on large-memory HIP devices (e.g. 64+ GiB APUs)."""
        cached = getattr(self, "_auto_device_ngram_decision", None)
        if cached is not None:
            return cached
        torch = _torch()
        if not getattr(torch.version, "hip", None) or torch.device(self._device).type != "cuda":
            self._auto_device_ngram_decision = False
            return False
        if any(not hasattr(table, "device_table") for table, _ in self._staged_rows):
            self._auto_device_ngram_decision = False
            return False
        table_bytes = sum(
            int(table._fp8[0].nbytes)
            for table, _ in self._staged_rows
            if getattr(table, "_fp8", None) is not None
        )
        if table_bytes <= 0:
            self._auto_device_ngram_decision = False
            return False
        try:
            props = torch.cuda.get_device_properties(self._device)
            total_bytes = int(getattr(props, "total_memory", 0) or 0)
            free_bytes, _ = torch.cuda.mem_get_info(self._device)
        except RuntimeError:
            self._auto_device_ngram_decision = False
            return False
        decision = total_bytes >= (64 << 30) and int(free_bytes) >= table_bytes + (8 << 30)
        self._auto_device_ngram_decision = decision
        return decision

    def _device_tables(self):
        """FP8 n-gram tables held on device (explicit FLAGMEGA_DEVICE_NGRAM_TABLE=1, or auto on 64+ GiB HIP)."""
        flag = os.environ.get("FLAGMEGA_DEVICE_NGRAM_TABLE")
        if flag == "0" or not self._staging_cuda or not self._staged_rows:
            return None
        if any(not hasattr(table, "device_table") for table, _ in self._staged_rows):
            return None
        if flag != "1" and not self._auto_device_ngram_table():
            return None
        tables = [table.device_table(self._device) for table, _ in self._staged_rows]
        return None if any(table is None for table in tables) else tables

    def _stage_rows_on_device(self, token, state, tables):
        torch = _torch()
        tokens = token if isinstance(token, list) else [token]
        for (table, _), (rows_u8, values), row in zip(self._staged_rows, tables, state.rows, strict=True):
            context, indices = list(state.context), []
            for value in tokens:
                indices.extend(table.device_rows(value, context))
                context = [*context[1:], value]
            buffers = table.__dict__.setdefault("_index_buffers", {})
            count = len(indices)
            if count not in buffers:
                slots = [
                    (
                        torch.empty(count, dtype=torch.int64, pin_memory=True),
                        make_event(torch, self._device),
                    )
                    for _ in range(2)
                ]
                buffers[count] = [
                    slots,
                    torch.empty(count, dtype=torch.int64, device=self._device),
                    0,
                ]
            entry = buffers[count]
            slot_idx = entry[2]
            entry[2] = (slot_idx + 1) % len(entry[0])
            pinned, ready = entry[0][slot_idx]
            index = entry[1]
            ready.synchronize()
            pinned.numpy()[:] = indices
            index.copy_(pinned, non_blocking=True)
            ready.record()
            codes = rows_u8.index_select(0, index)
            row.view(-1).copy_(values.index_select(0, codes.view(-1).to(torch.int32)))
        return ("device", None)

    def _prefill_arguments(self, runtime, input_ids, rows, logits, next_token, state, *, dflash_outputs=()):
        function = runtime.buffer_plan.function_map[runtime.ir_module.entry]
        params, outputs = function.parameters, function.outputs
        head_outputs = 0 if verify_uses_external_head(runtime.ir_module.metadata) else 2
        bindings = {params[0][1][0]: input_ids}
        if head_outputs:
            bindings.update({outputs[0][1][0]: logits, outputs[1][1][0]: next_token})
        references = self._state_reference_values(state)
        for index, values in enumerate(references):
            for node, buffers in (params[index + 1], outputs[index + head_outputs]):
                bindings.update(_bind_ref_buffers(runtime.ir_module.node_map[node].type, buffers, values))
        for row, (_, descriptor) in zip(rows, self._staged_rows, strict=True):
            bindings[params[descriptor["rows_parameter_index"]][1][0]] = row
        next_history = (state.verify_trace.ple_output,) if is_transactional_verify(
            runtime.ir_module.metadata,
        ) else state.next_history
        for index, (_, descriptor) in enumerate(self._tables):
            bindings[params[descriptor["history_parameter_index"]][1][0]] = state.history[index]
            output_index = descriptor["next_history_output_index"] - (2 - head_outputs)
            bindings[outputs[output_index][1][0]] = next_history[index]
        if dflash_outputs:
            count = 1 if runtime.ir_module.metadata.get("prefill_taps_only") is True else 2
            bindings.update((buffers[0], tensor) for (_, buffers), tensor in
                            zip(outputs[-count:], dflash_outputs, strict=True))
        return runtime._external_values(bindings)

    def _prefill_layout(self, size):
        torch = _torch()
        specs = [(torch.int32, ())]
        specs.extend((getattr(torch, descriptor["host_dtype"]), (descriptor["host_shape"][1],))
                     for _, descriptor in self._staged_rows)
        extent = 0
        views = []
        for dtype, widths in specs:
            start = -(-extent // 256) * 256
            shape = (size, *widths)
            extent = start + prod(shape) * dtype.itemsize
            views.append((start, extent, dtype, shape))
        return views, extent

    def _ensure_prefill_staging(self, state, capacity, *, slots=2, device_slab=None, shared_device=False,
                               extent=None):
        torch = _torch()
        if extent is None:
            _, extent = self._prefill_layout(capacity)
        aligned = -(-extent // 256) * 256
        if device_slab is not None:
            packed_bytes = self._packed_prefill_staging_nbytes(capacity)
            if device_slab.numel() < slots * aligned + packed_bytes:
                raise RuntimeContractError("Borrowed prefill staging slab is smaller than required capacity.")
            existing = state.prefill_staging
            if existing is None or len(existing) != slots or existing[0][0].numel() < extent:
                hosts_events = [
                    (
                        torch.empty(extent, dtype=torch.uint8, device="cpu", pin_memory=self._staging_cuda),
                        make_event(torch, self._device) if self._staging_device else None,
                    )
                    for _ in range(slots)
                ]
            else:
                hosts_events = [(host, event) for host, _, event in existing]
            state.prefill_staging = tuple(
                (host, device_slab.narrow(0, slot * aligned, extent), event)
                for slot, (host, event) in enumerate(hosts_events)
            )
            if packed_bytes:
                state.packed_q8_staging = device_slab.narrow(0, slots * aligned, packed_bytes)
            return state.prefill_staging
        if state.prefill_staging is None or state.prefill_staging[0][0].numel() < extent:
            buffers = []
            for _ in range(slots):
                host = torch.empty(extent, dtype=torch.uint8, device="cpu", pin_memory=self._staging_cuda)
                if shared_device and buffers:
                    device = buffers[0][1]
                else:
                    device = torch.empty_like(host, device=self._device) if self._staging_device else host
                event = make_event(torch, self._device) if self._staging_device else None
                buffers.append((host, device, event))
            state.prefill_staging = tuple(buffers)
        return state.prefill_staging

    def _packed_prefill_staging_nbytes(self, capacity):
        if not self._staging_cuda or self.manifest.get("target") != "nvidia-sm120":
            return 0
        return packed_prefill_staging_nbytes(self.manifest.get("host_staging") or {}, capacity)

    def _prefill_packed_q8(self, descriptor, size):
        return (size >= 2 and self._staging_cuda and self.manifest.get("target") == "nvidia-sm120"
                and descriptor.get("encoding") == "q8_0" and descriptor["host_dtype"] == "bfloat16")

    def _prefill_rows_host(self, tokens, context, state, capacity, slot=0):
        host, _, event = self._ensure_prefill_staging(state, capacity)[slot]
        if event is not None:
            event.synchronize()
        views, extent = self._gather_prefill_rows(tokens, context, host)
        return views, extent, slot

    def _gather_prefill_rows(self, tokens, context, host, *, layout=None):
        size = tokens.numel()
        views, extent = self._prefill_layout(size) if layout is None else layout
        start, end, dtype, shape = views[0]
        host[start:end].view(dtype).view(shape).copy_(tokens)
        for (table, descriptor), (start, end, dtype, shape) in zip(self._staged_rows, views[1:], strict=True):
            if self._prefill_packed_q8(descriptor, size):
                stride = table.packed_token_bytes
                raw = host[start:start + size * stride].view(size, stride)
                table.gather_packed_batch_into(tokens, context, raw)
            else:
                table.gather_batch_into(tokens, context, host[start:end].view(dtype).view(shape))
        return views, extent

    def _prefill_rows_commit(self, views, extent, state, slot=0, *, host_source=None):
        host, device, event = state.prefill_staging[slot]
        source = host if host_source is None else host_source
        device_views = tuple(device[start:end].view(dtype).view(shape) for start, end, dtype, shape in views)
        ids, *rows = device_views
        if event is not None:
            packed = tuple(self._prefill_packed_q8(descriptor, ids.numel()) for _, descriptor in self._staged_rows)
            try:
                if any(packed):
                    staging = getattr(state, "packed_q8_staging", None)
                    nbytes = self._packed_prefill_staging_nbytes(ids.numel())
                    if staging is None or staging.numel() < nbytes:
                        staging = state.packed_q8_staging = device.new_empty(nbytes)
                    self._commit_packed_prefill_rows(source, device, views, ids, rows, packed, staging)
                else:
                    device[:extent].copy_(source[:extent], non_blocking=True)
            finally:
                if host_source is None:
                    event.record()
        elif host_source is not None:
            device[:extent].copy_(source[:extent])
        return ids, rows

    def _commit_packed_prefill_rows(self, host, device, views, ids, rows, packed, staging):
        from flagmega.runtime.backends.triton.q8_dequant_runtime import q8_0_rows_to_bf16

        end_ids = views[0][1]
        device[:end_ids].copy_(host[:end_ids], non_blocking=True)
        for (table, _), view, output, raw in zip(self._staged_rows, views[1:], rows, packed, strict=True):
            start, end, _, _ = view
            if raw:
                stride = table.packed_token_bytes
                source = host[start:start + ids.numel() * stride].view(ids.numel(), stride)
                chunk_rows = staging.numel() // stride
                if chunk_rows == 0:
                    raise RuntimeContractError("Packed prefill staging cannot hold one row.")
                for begin in range(0, ids.numel(), chunk_rows):
                    chunk = source[begin:begin + chunk_rows]
                    staged = staging[:chunk.numel()].view_as(chunk)
                    staged.copy_(chunk, non_blocking=True)
                    q8_0_rows_to_bf16(staged, output[begin:begin + chunk_rows])
            else:
                device[start:end].copy_(host[start:end], non_blocking=True)

    def _create_packed_verify_rows(self, size):
        packed_sizes = (0, *(table.packed_token_bytes * size if self._prefill_packed_q8(descriptor, size) else 0
                             for table, descriptor in self._staged_rows))
        if not any(packed_sizes):
            return None

        from flagmega.runtime.backends.triton.q8_dequant_runtime import q8_0_rows_to_bf16

        torch = _torch()
        views, _ = self._prefill_layout(size)
        # Keep the upload's IDs and raw rows aligned and the packed tables contiguous.
        extent = 0
        layout = list(views)
        for index, ((start, end, dtype, shape), packed_size) in enumerate(zip(views, packed_sizes, strict=True)):
            if not packed_size:
                extent = -(-extent // 256) * 256
                layout[index] = extent, extent + end - start, dtype, shape
                extent += end - start
        packed_start = -(-extent // 256) * 256
        extent = packed_start
        for index, packed_size in enumerate(packed_sizes):
            if packed_size:
                _, _, dtype, shape = layout[index]
                layout[index] = extent, extent + packed_size, dtype, shape
                extent += packed_size

        upload = torch.empty(extent, dtype=torch.uint8, device=self._device)
        decoded = torch.empty(sum(packed_sizes) // 34 * 32, dtype=torch.bfloat16, device=self._device)
        outputs = []
        decoded_start = 0
        for (start, end, dtype, shape), packed_size in zip(layout, packed_sizes, strict=True):
            if packed_size:
                decoded_end = decoded_start + prod(shape)
                outputs.append(decoded[decoded_start:decoded_end].view(shape))
                decoded_start = decoded_end
            else:
                outputs.append(upload[start:end].view(dtype).view(shape))
        hosts = tuple(
            (torch.empty(extent, dtype=torch.uint8, device="cpu", pin_memory=True), make_event(torch, self._device))
            for _ in range(2)
        )
        ids, *rows = outputs
        packed = upload[packed_start:]
        return _PackedVerifyRows((tuple(layout), extent), hosts, upload, packed, decoded, ids,
                                 tuple(rows), (packed, decoded), partial(q8_0_rows_to_bf16, packed, decoded))

    def _bind_native_host_rows(self, embedding):
        if not embedding._q8_0 or embedding._host_dtype != "bfloat16":
            return
        from flagmega.runtime.backends.triton.cpu_nvfp4_experts import load_dflash_cuda_submit, load_host_row_kernels

        source = self.manifest.get("host_kernels", {}).get("nvfp4_experts")
        source_path = resolve_artifact_path(self.artifact, source) if source is not None else None
        native = load_host_row_kernels(source_path)
        if native is None:
            return
        embedding.bind_native_dequant(native.dequant_q8_0_row_to_bf16)
        if len(self._tables) == 1:
            ple, descriptor = self._tables[0]
            if self._prefill_packed_q8(descriptor, 2):
                cuda_submit = load_dflash_cuda_submit(source_path)
                submit = None if cuda_submit is None else cuda_submit.dflash_verify_submit
                submit_chain = getattr(cuda_submit, "dflash_verify_submit_chain", None)
                self._native_verify_gather = _NativeVerifyRowGather.bind(
                    native.gather_verify_packed_rows, ple, embedding, submit, submit_chain,
                )

    def _upload_packed_verify_rows(self, tokens, context, staging, slot, transaction):
        host, event = staging.hosts[slot]
        reuse = event.query()
        source = host if reuse else _torch().empty_like(host, pin_memory=True)
        gather = self._native_verify_gather
        ready = event.cuda_event if reuse else None
        if ready:
            stream = _torch()._C._cuda_getCurrentRawStream(staging.upload.get_device())
            graph = transaction.cached_graph("packed_q8", staging.decode_bindings, stream)
            if (graph is not None and gather is not None
                    and gather.copy_and_launch(tokens, context, host, staging, ready, stream, graph)):
                return staging.ids, staging.rows
        if gather is None or not gather.copy(tokens, context, source, staging.layout):
            self._gather_prefill_rows(tokens, context, source, layout=staging.layout)
        if ready:
            driver = cuda_async_submit()
            driver.check(driver.cuMemcpyHtoDAsync_v2(
                staging.upload.data_ptr(), source.data_ptr(), source.nbytes, stream,
            ))
            driver.check(driver.cuEventRecord(ready, stream))
        else:
            staging.upload.copy_(source, non_blocking=True)
            if reuse:
                event.record()
        transaction.replay(
            "packed_q8", staging.decode_bindings,
            staging.unpack, stable_bindings=True,
        )
        return staging.ids, staging.rows

    def _verify_rows_commit(self, views, state, slot, source):
        host, device, event = state.prefill_staging[slot]
        binding = state.unpacked_verify_rows
        if binding is None or device is not binding[0]:
            ids, *rows = (device[start:end].view(dtype).view(shape) for start, end, dtype, shape in views)
            binding = state.unpacked_verify_rows = device, ids, tuple(rows)
        if source is not device:
            device[:views[-1][1]].copy_(source[:views[-1][1]], non_blocking=self._staging_device)
        if source is host and event is not None:
            event.record()
        return binding[1], binding[2]

    def _prefill_rows(self, tokens, context, state, capacity, *, fresh_host=False, host_slot=None):
        if host_slot is not None:
            if state.packed_verify_rows is None:
                state.packed_verify_rows = self._create_packed_verify_rows(tokens.numel())
            if state.packed_verify_rows is not None:
                return self._upload_packed_verify_rows(tokens, context, state.packed_verify_rows, host_slot, state)
            # Keep one set of device pointers for replay and alternate the pinned DMA sources.
            layout = self._prefill_layout(tokens.numel())
            capacity_extent = layout[1] if tokens.numel() == capacity else None
            host, _, event = self._ensure_prefill_staging(
                state, capacity, shared_device=True, extent=capacity_extent,
            )[host_slot]
            if event is not None and not event.query():
                # The caching pinned allocator retains this overflow buffer until its DMA completes.
                host = _torch().empty_like(host, pin_memory=self._staging_cuda)
            views, _ = self._gather_prefill_rows(tokens, context, host, layout=layout)
            return self._verify_rows_commit(views, state, host_slot, host)
        if fresh_host:
            host, _, _ = self._ensure_prefill_staging(state, capacity, shared_device=True)[0]
            # The caching pinned allocator retains the upload source until DMA is done.
            source = _torch().empty_like(host, pin_memory=self._staging_cuda)
            views, extent = self._gather_prefill_rows(tokens, context, source)
            return self._prefill_rows_commit(views, extent, state, host_source=source)
        views, extent, slot = self._prefill_rows_host(tokens, context, state, capacity, slot=0)
        return self._prefill_rows_commit(views, extent, state, slot=slot)

    def _stage_rows(self, token, state):
        tables = self._device_tables()
        if tables is not None:
            return self._stage_rows_on_device(token, state, tables)
        alternate = getattr(state, "alternate_staging", None)
        if alternate is not None and state.use_alternate_staging:
            pinned_rows, pinned_bytes, complete = alternate
        else:
            pinned_rows, pinned_bytes, complete = state.pinned_rows, state.pinned_bytes, state.staging_complete
        if complete is not None and not complete.query():
            # Wait for the DMA using this slot. The previous step has its own slot.
            complete.synchronize()
        if isinstance(token, list):
            context = list(state.context)
            for t, value in enumerate(token):
                for i, (table, _) in enumerate(self._staged_rows):
                    size = len(pinned_bytes[i]) // len(token)
                    table.gather_into(value, context, pinned_bytes[i][t * size:(t + 1) * size])
                context = [*context[1:], value]
        else:
            for i, (table, _) in enumerate(self._staged_rows):
                table.gather_into(token, state.context, pinned_bytes[i])
        if alternate is not None:
            state.use_alternate_staging = not state.use_alternate_staging
        return pinned_rows, complete

    def _copy_rows(self, state, staging):
        if isinstance(staging[0], str):
            return
        if getattr(self, "_staging_device", True):
            pinned_rows, complete = staging
            try:
                if (self._staging_cuda and pinned_rows is state.pinned_rows and state.rows is state.slab_rows
                        and all(row.data_ptr() == ptr
                                for row, ptr in zip(state.rows, state.slab_row_pointers, strict=True))):
                    state.row_slab.copy_(state.pinned_row_slab, non_blocking=True)
                else:
                    for row, pinned in zip(state.rows, pinned_rows, strict=True):
                        row.copy_(pinned, non_blocking=True)
            finally:
                complete.record()

    def prepare(self, input_ids, state, *, logits=None, next_token=None):
        self._clear_cuda_graphs()
        if self._expert_bank is not None:
            self._clear_step_graphs()
        self._graph_compatible = False
        if logits is None or next_token is None:
            allocated = self.create_outputs()
            logits, next_token = (logits if logits is not None else allocated[0],
                                  next_token if next_token is not None else allocated[1])
        token = self._validate_step(input_ids, state, logits, next_token)
        self._copy_rows(state, self._stage_rows(token, state))
        values = self._binding_values(input_ids, state, logits, next_token)
        if self._expert_bank is None or self._prepared is None:
            self._prepare_bound(values)
        else:
            self._validate_external_arguments(self._external_values(values))
        self._prepare_io_guard(input_ids, logits, next_token)
        self._compute_ple_split_index()
        self._graph_compatible = (
            self._staging_device
            and all(not kernel.contract.requires_grid_wide_sync
                    and not getattr(kernel.compiled_kernel.metadata, "launch_cooperative_grid", False)
                    and kernel._global_scratch is None for kernel in self._prepared)
        )
        return self

    def _can_use_cuda_graph(self):
        return (
            self._graph_compatible and os.environ.get("FLAGMEGA_DISABLE_CUDA_GRAPH") != "1"
            and os.environ.get("FLAGMEGA_DISABLE_DEVICE_GRAPH") != "1"
            and self._can_capture_backend()
            and self._program_dag is None and not self._needs_device_dptr
            and getattr(self, "_expert_bank", None) is None
            and device_graph_cls(_torch(), self._device) is not None
            and device_graph_ctx(_torch(), self._device) is not None
            and not is_capturing(_torch(), self._device)
        )

    def _clear_cuda_graphs(self):
        if self._cuda_graphs:
            self._graph_stream.synchronize()
            self._cuda_graphs.clear()
        self._seen_cuda_graph_keys.clear()

    def _clear_step_graphs(self):
        super()._clear_step_graphs()
        self._host_step_graphs.clear()

    @staticmethod
    def _ple_buffer_sets(nodes, slow_names):
        slow_buffers = set(slow_names)
        readonly_buffers = set(slow_names)
        for node in nodes:
            if node.op in ("builtin.constant", "tir.constant", "tir.buffer") and not node.inputs:
                readonly_buffers.add(node.id)
            elif node.op in ("tir.buffer_view", "distributed.sharded_view"):
                if any(inp in slow_buffers for inp in node.inputs):
                    slow_buffers.add(node.id)
                if node.inputs and all(inp in readonly_buffers for inp in node.inputs):
                    readonly_buffers.add(node.id)
        slow_calls = {
            node.id for node in nodes
            if node.op not in ("tir.buffer_view", "distributed.sharded_view")
            and any(inp in slow_buffers for inp in node.inputs)
        }
        return slow_calls, readonly_buffers

    @staticmethod
    def _defer_ple_pre_projection(ir_module, specs, first_idx, slow_calls, readonly_buffers):
        first_calls = specs[first_idx].get("calls", ())
        if len(first_calls) != 1:
            return None
        call_node = ir_module.node_map.get(first_calls[0])
        if call_node is None or not call_node.inputs or not all(inp in readonly_buffers for inp in call_node.inputs):
            return None
        out_aliases = {call_node.id}
        for node in ir_module.nodes:
            if node.op in ("tir.buffer_view", "distributed.sharded_view") and any(
                inp in out_aliases for inp in node.inputs
            ):
                out_aliases.add(node.id)
        consumer_calls = {
            node.id for node in ir_module.nodes
            if node.op not in ("tir.buffer_view", "distributed.sharded_view")
            and any(inp in out_aliases for inp in node.inputs)
        }
        boundaries = set(bank_graph_split_boundaries(specs))
        for idx in range(first_idx + 1, len(specs)):
            sp = specs[idx]
            if any(call in consumer_calls or call in slow_calls for call in sp.get("calls", ())):
                if idx in boundaries and idx > first_idx + 1:
                    return idx
                return None
        return None

    def _compute_ple_split_index(self):
        """Partition decode kernels into (pre_ple, post_ple) so Layer 0 overlaps PLE I/O."""
        self._bank_graph_split_plan = None
        self._fast_stage_indices = ()
        self._slow_stage_indices = ()
        if (os.environ.get("FLAGMEGA_DISABLE_ASYNC_PLE_SPLIT") == "1"
                or not self._staging_cuda or getattr(self, "_expert_bank", None) is None
                or len(self._staged_rows) < 2 or self._prepared is None):
            return
        fast_indices = tuple(
            i for i, (table, _) in enumerate(self._staged_rows)
            if isinstance(table, ArtifactHostTokenEmbedding)
        )
        slow_indices = tuple(
            i for i, (table, _) in enumerate(self._staged_rows)
            if isinstance(table, ArtifactHostLookupTable)
        )
        if not fast_indices or not slow_indices or len(fast_indices) + len(slow_indices) != len(self._staged_rows):
            return
        precomputed_split = self.codegen.get("bank_graph_split_plan")
        if (
            isinstance(precomputed_split, (list, tuple))
            and len(precomputed_split) == 2
            and len(precomputed_split[0]) + len(precomputed_split[1]) == len(self._prepared)
        ):
            self._bank_graph_split_plan = (
                tuple(int(i) for i in precomputed_split[0]),
                tuple(int(i) for i in precomputed_split[1]),
            )
            self._fast_stage_indices = fast_indices
            self._slow_stage_indices = slow_indices
            return
        slow_names = {
            self._function.parameters[self._staged_rows[i][1]["rows_parameter_index"]][0]
            for i in slow_indices
        }
        slow_calls, readonly_buffers = self._ple_buffer_sets(self.ir_module.nodes, slow_names)
        specs = self.codegen.get("kernels") or ()
        if not slow_calls or len(specs) != len(self._prepared):
            return
        boundaries = set(bank_graph_split_boundaries(specs))
        first_idx = None
        for idx, spec in enumerate(specs):
            if any(call in slow_calls for call in spec.get("calls", ())):
                if idx > 0 and idx in boundaries:
                    first_idx = idx
                break
        if first_idx is None:
            return
        consumer_idx = self._defer_ple_pre_projection(
            self.ir_module, specs, first_idx, slow_calls, readonly_buffers,
        )
        if consumer_idx is not None:
            pre_indices = (*range(0, first_idx), *range(first_idx + 1, consumer_idx))
            post_indices = (first_idx, *range(consumer_idx, len(specs)))
        else:
            pre_indices = tuple(range(0, first_idx))
            post_indices = tuple(range(first_idx, len(specs)))
        self._bank_graph_split_plan = (pre_indices, post_indices)
        self._fast_stage_indices = fast_indices
        self._slow_stage_indices = slow_indices

    def _replay_entry(self, key, entry):
        if entry.graph is not None:
            self._replay_cached_bank_graph(key, entry.graph)
        else:
            self._replay_cached_bank_graph(key, entry.pre_graph)
            entry.post_graph.replay()

    def _stage_subset(self, token, state, indices):
        pinned_bytes = state.pinned_bytes
        for i in indices:
            self._staged_rows[i][0].gather_into(token, state.context, pinned_bytes[i])

    def _launch_host_bank_graph(self, input_ids, state, logits, next_token, token, *, capture_graph):
        from flagmega.runtime.programs.call_graph_runtime import BaseCallGraphRuntime

        if (capture_graph and self._step_graph_compatible and self._step_graph_enabled()
                and type(self)._launch_external is BaseCallGraphRuntime._launch_external
                and "_launch_external" not in vars(self)):
            with self._bank_lock:
                slot = (id(state), id(input_ids), id(logits), id(next_token), id(state.history), id(state.next_history))
                cached = self._host_step_graphs.get(slot)
                if cached is not None:
                    key, args, guard, references, histories, expected_ptrs = cached
                    entry = self._step_graphs.get(key)
                    current = self._reference_tensors(state)
                    if (entry is not None and state.history is histories[0] and state.next_history is histories[1]
                            and len(current) == len(references) and all(map(is_, current, references))
                            and guard(*args)
                            and all(value.data_ptr() == ptr
                                    for value, ptr in zip(args, expected_ptrs, strict=True))):
                        if entry.pre_graph is not None and entry.post_graph is not None and self._fast_stage_indices:
                            resolved = [
                                (i, *self._staged_rows[i][0].resolve_rows(token, state.context))
                                for i in self._slow_stage_indices
                            ]
                            all_cached = all(hit for _, _, hit in resolved)
                            complete = state.staging_complete
                            if complete is not None and not complete.query():
                                complete.synchronize()
                            if not all_cached:
                                self._stage_subset(token, state, self._fast_stage_indices)
                                with self._bank_submission(None, skip_idle_wait=True):
                                    for i in self._fast_stage_indices:
                                        state.rows[i].copy_(state.pinned_rows[i], non_blocking=True)
                                    self._replay_cached_bank_graph(key, entry.pre_graph)
                                    pinned_bytes = state.pinned_bytes
                                    for i, rows, _ in resolved:
                                        self._staged_rows[i][0].gather_rows_into(
                                            rows, pinned_bytes[i], prefetched=False,
                                        )
                                    try:
                                        for i in self._slow_stage_indices:
                                            state.rows[i].copy_(state.pinned_rows[i], non_blocking=True)
                                    finally:
                                        if complete is not None:
                                            complete.record()
                                    entry.post_graph.replay()
                                    version = self._token_version(next_token)
                                    if state.pinned_next_token is not None and version is not None:
                                        state.pinned_next_token.copy_(next_token, non_blocking=True)
                                        state.staged_token = (next_token, next_token.data_ptr(), version)
                                self._host_step_graphs.move_to_end(slot)
                                return
                            self._stage_subset(token, state, self._fast_stage_indices)
                            pinned_bytes = state.pinned_bytes
                            for i, rows, _ in resolved:
                                self._staged_rows[i][0].gather_rows_into(rows, pinned_bytes[i], prefetched=True)
                            with self._bank_submission(None, skip_idle_wait=True):
                                self._copy_rows(state, (state.pinned_rows, complete))
                                self._replay_entry(key, entry)
                                version = self._token_version(next_token)
                                if state.pinned_next_token is not None and version is not None:
                                    state.pinned_next_token.copy_(next_token, non_blocking=True)
                                    state.staged_token = (next_token, next_token.data_ptr(), version)
                            self._host_step_graphs.move_to_end(slot)
                            return
                        staging = self._stage_rows(token, state)
                        with self._bank_submission(None, skip_idle_wait=True):
                            self._copy_rows(state, staging)
                            self._replay_cached_bank_graph(key, entry.graph)
                            version = self._token_version(next_token)
                            if state.pinned_next_token is not None and version is not None:
                                state.pinned_next_token.copy_(next_token, non_blocking=True)
                                state.staged_token = (next_token, next_token.data_ptr(), version)
                        self._host_step_graphs.move_to_end(slot)
                        return
                staging = self._stage_rows(token, state)
                args = self._external_values(self._binding_values(input_ids, state, logits, next_token))
                self._copy_rows(state, staging)
                self._launch_external(args, capture_graph=True)
                torch = _torch()
                key = self._step_graph_key(torch, self._bank_stream, args)
                if key in self._step_graphs and all(type(value) is torch.Tensor for value in args):
                    guard = self._tensor_guard(args)
                    if guard is not None:
                        self._host_step_graphs[slot] = (
                            key, args, guard, state.reference_values, (state.history, state.next_history),
                            tuple(binding[0] for binding in key[1]),
                        )
                        self._host_step_graphs.move_to_end(slot)
                        if len(self._host_step_graphs) > 8:
                            self._host_step_graphs.popitem(last=False)
                return
        staging = self._stage_rows(token, state)
        values = self._binding_values(input_ids, state, logits, next_token)
        self._copy_rows(state, staging)
        self._launch_external(self._external_values(values), capture_graph=capture_graph)

    def _replay_step(self, input_ids, state, logits, next_token, staging) -> bool:
        key = (logits.data_ptr(), tuple(history.data_ptr() for history in state.history))
        cached = self._cuda_graphs.get(key)
        owners = (*self._reference_tensors(state), *state.next_history,
                  state.graph_input_ids, state.graph_next_token)
        pointers = tuple(tensor.data_ptr() for tensor in owners)
        if cached is not None:
            _, _, previous_state, previous_pointers = cached
            if previous_state is not state or previous_pointers != pointers:
                self._graph_stream.synchronize()
                del self._cuda_graphs[key]
                cached = None
        seen_key = (key, pointers)
        if cached is None and seen_key not in self._seen_cuda_graph_keys:
            self._seen_cuda_graph_keys[seen_key] = None
            if len(self._seen_cuda_graph_keys) > 8:
                self._seen_cuda_graph_keys.popitem(last=False)
            return False
        torch = _torch()
        namespace = device_namespace(torch, self._device)
        if self._graph_stream is None:
            self._graph_stream = namespace.Stream(device=self._device)
        stream = self._graph_stream
        caller = namespace.current_stream(device=self._device)
        stream.wait_stream(caller)
        with namespace.stream(stream):
            self._copy_rows(state, staging)
            state.graph_input_ids.copy_(input_ids, non_blocking=True)
        if cached is None:
            stream.synchronize()
            for kernel in getattr(self, "_prepared", ()):
                inner = getattr(kernel, "prepared", kernel)
                if getattr(inner, "_global_scratch", None) is not None:
                    inner._scratch_stream = None
            values = self._binding_values(state.graph_input_ids, state, logits, state.graph_next_token)
            graph_type = device_graph_cls(torch, self._device)
            capture = device_graph_ctx(torch, self._device)
            try:
                # Keep the stream selected even if the capture context raises
                # during entry or cleanup.
                with namespace.stream(stream):
                    graph = graph_type()
                    self._capturing_managed_step_graph = True
                    try:
                        with capture(graph, stream=stream):
                            self._launch_bound_eager(values, stream=stream_handle(stream))
                    finally:
                        self._capturing_managed_step_graph = False
            except RuntimeError as error:
                if str(self._device).partition(":")[0] != "npu" or "capture" not in str(error).lower():
                    raise
                # A failed capture has not replayed the step. Fall back only
                # after confirming that the capture stream can be used again.
                with namespace.stream(stream):
                    if namespace.is_current_stream_capturing():
                        raise
                    stream.synchronize()
                self._graph_compatible = False
                self._clear_cuda_graphs()
                return False
            graph.flagmega_frame = getattr(self, "_cpp_captured_frame", None)
            self._cpp_captured_frame = None
            self._cuda_graphs[key] = (graph, values, state, pointers)
            del self._seen_cuda_graph_keys[seen_key]
        else:
            graph = cached[0]
        self._cuda_graphs.move_to_end(key)
        if len(self._cuda_graphs) > 8:
            stream.synchronize()
            self._cuda_graphs.popitem(last=False)
        with namespace.stream(stream):
            graph.replay()
            if next_token.data_ptr() != state.graph_next_token.data_ptr():
                next_token.copy_(state.graph_next_token, non_blocking=True)
        caller.wait_stream(stream)
        return True

    def run_into(self, logits, next_token, input_ids, state, *, stream=None, capture_graph=True, token_value=None):
        self._run_into(
            logits, next_token, input_ids, state,
            stream=stream, capture_graph=capture_graph, token_value=token_value,
        )

    def _run_into(self, logits, next_token, input_ids, state, *, stream, capture_graph, token_value=None):
        if stream is not None:
            raise RuntimeContractError("Host staging uses the current PyTorch device stream.")
        self._require_prepared()
        paged = getattr(state, "paged", None)
        if (paged is not None and self._paged_config is not None
                and getattr(state, "vmm_paged", None) is not None
                and state.length + self._tokens > state.kv_mapped_tokens):
            self.ensure_kv_capacity(state, state.length + self._tokens)
        token = (
            self._validate_step(input_ids, state, logits, next_token, token_value=token_value)
            if token_value is not None
            else self._validate_step(input_ids, state, logits, next_token)
        )
        state.staged_token = None
        state.staged_token_value = None
        if getattr(self, "_expert_bank", None) is not None:
            self._launch_host_bank_graph(input_ids, state, logits, next_token, token, capture_graph=capture_graph)
        else:
            staging = self._stage_rows(token, state)
            if not (capture_graph and self._can_use_cuda_graph()
                    and self._replay_step(input_ids, state, logits, next_token, staging)):
                if self._graph_stream is not None:
                    self._graph_stream.synchronize()
                    for kernel in getattr(self, "_prepared", ()):
                        inner = getattr(kernel, "prepared", kernel)
                        if getattr(inner, "_global_scratch", None) is not None:
                            inner._scratch_stream = None
                self._copy_rows(state, staging)
                self._launch_bound_eager(self._binding_values(input_ids, state, logits, next_token))
        if getattr(self, "_staging_device", True):
            state.history, state.next_history = state.next_history, state.history
            state.history_swapped = not getattr(state, "history_swapped", False)
        else:
            for dst, src in zip(state.history, state.next_history, strict=True):
                dst.copy_(src)
        tokens = token if isinstance(token, list) else [token]
        state.step_context = (list(state.context), tokens)
        for value in tokens:
            state.context[:] = (*state.context[1:], value)
        state.length += len(tokens)

    def run(self, input_ids, state):
        logits, token = self.create_outputs()
        self._run_into(logits, token, input_ids, state, stream=None, capture_graph=False)
        return logits, token, state

    def _release_resources(self):
        self._clear_cuda_graphs()
        self._clear_step_graphs()
        if getattr(self, "_staging_cuda", False):
            with suppress(Exception):
                self._synchronize_device(_torch())
        for state in list(getattr(self, "_states", {}).values()):
            state.close()
        if hasattr(self, "_states"):
            self._states.clear()
        self._graph_stream = None
        self._graph_compatible = False
        self._io_guard = None
        for table, _ in self._staged_rows:
            table.close()
        self._staged_rows = ()
        self._tables = ()
        super()._release_resources()


def __getattr__(name):
    if name == "GeneratedHostStagedDecodeModule":
        from flagmega.runtime.entries.entry_adapters import GeneratedHostStagedDecodeModule

        return GeneratedHostStagedDecodeModule
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
