# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Host row file I/O, mmap residency, and packed verify gather helpers."""

import ctypes
import mmap
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass
from threading import Lock
from typing import Any

from flagmega.errors import RuntimeContractError
from flagmega.runtime.hal.nvidia.async_submit import cuda_async_submit


class _HostRowFile:
    def __init__(self, path):
        self.path = path
        self.fd = None
        self._lock = Lock()

    def _open_fd(self):
        fd = self.fd
        if fd is not None:
            return fd
        with self._lock:
            if self.fd is None:
                self.fd = os.open(self.path, os.O_RDONLY)
            return self.fd

    def advise_willneed(self, offset, nbytes):
        if not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_WILLNEED") or nbytes <= 0:
            return
        page_size = mmap.PAGESIZE
        page_start = (offset // page_size) * page_size
        page_len = ((offset + nbytes + page_size - 1) // page_size) * page_size - page_start
        if page_len > 0:
            with suppress(OSError):
                os.posix_fadvise(self._open_fd(), page_start, page_len, os.POSIX_FADV_WILLNEED)

    def read(self, offset, nbytes):
        try:
            data = os.pread(self._open_fd(), nbytes, offset)
        except OSError as error:
            raise RuntimeContractError(f"Cannot read host staging row from {self.path}: {error}.") from error
        if len(data) != nbytes:
            raise RuntimeContractError(f"Short host staging row read from {self.path}.")
        return data

    def close(self):
        with self._lock:
            if self.fd is not None:
                os.close(self.fd)
                self.fd = None


def _populate_lookup_mapping(mapping):
    import numpy as np

    if hasattr(mapping, "madvise") and hasattr(mmap, "MADV_WILLNEED"):
        with suppress(OSError, ValueError):
            mapping.madvise(mmap.MADV_WILLNEED)
    pages = np.frombuffer(mapping, dtype=np.uint8)
    lock = getattr(ctypes.CDLL(None), "mlock", None)
    if lock is not None:
        lock.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
        if lock(pages.ctypes.data, pages.nbytes) == 0:
            return
    # The OS may deny the lock when the mapping exceeds the process limit.
    if hasattr(mapping, "madvise") and hasattr(mmap, "MADV_POPULATE_READ"):
        try:
            mapping.madvise(mmap.MADV_POPULATE_READ)
            return
        except (OSError, ValueError):
            pass
    # Older kernels may accept WILLNEED but populate only part of the file.
    pages[::mmap.PAGESIZE].sum()


class _PackedRowGather:
    def __init__(self):
        self._pool = None

    def copy(self, source, indices, destination, selected=slice(None)):
        import numpy as np

        def copy_range(begin, end):
            if isinstance(selected, slice):
                np.take(source, indices[begin:end], axis=0, out=destination[begin:end], mode="clip")
            else:
                destination[selected[begin:end]] = source[indices[begin:end]]

        count = len(indices)
        workers = min(8, max(1, count // 256))
        if workers == 1:
            copy_range(0, count)
            return
        if self._pool is None:
            self._pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="packed-lookup")
        step = -(-count // workers)
        futures = [self._pool.submit(copy_range, start, min(start + step, count)) for start in range(0, count, step)]
        try:
            for future in futures:
                future.result()
        finally:
            # Join every shard reader before its mmap view is released.
            from concurrent.futures import wait

            wait(futures)

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None


@dataclass(frozen=True)
class _PackedVerifyRows:
    layout: tuple
    hosts: tuple
    upload: Any
    packed: Any
    decoded: Any
    ids: Any
    rows: tuple
    decode_bindings: tuple
    unpack: Any


class _NativeVerifyRowGather:
    """Bind read-only table addresses and hash metadata once per runtime."""

    def __init__(self, gather, ple, embedding, shards, submit=None, submit_chain=None):
        self._gather = gather
        self._shards = shards
        self._context = (ctypes.c_int64 * (len(ple._multipliers) - 1))()
        self._multipliers = (ctypes.c_int64 * len(ple._multipliers))(*ple._multipliers)
        self._sizes = (ctypes.c_int64 * len(ple._sizes))(*ple._sizes)
        self._offsets = (ctypes.c_int64 * len(ple._offsets))(*ple._offsets)
        self._ple = (ple._heads_per_ngram, shards, len(shards), ple._row_bytes)
        self._embedding = (embedding._q8_rows.ctypes.data, embedding._vocab_size,
                           embedding._packed_stride, -1 if embedding._padding_idx is None else embedding._padding_idx)
        self._eos = ple._eos
        self._submit = submit
        self._submit_chain = submit_chain
        if submit is not None:
            from flagmega.runtime.backends.triton.cpu_nvfp4_experts import VerifyRowTables

            heads, _, shard_count, ple_stride = self._ple
            table, vocab_size, embedding_stride, padding = self._embedding
            self._tables = VerifyRowTables(
                ctypes.addressof(self._multipliers), ctypes.addressof(self._sizes), ctypes.addressof(self._offsets),
                ctypes.addressof(shards), table, heads, shard_count, ple_stride, vocab_size, embedding_stride,
                len(self._context), self._eos, padding,
            )

    @classmethod
    def bind(cls, gather, ple, embedding, submit=None, submit_chain=None):
        import numpy as np

        from flagmega.runtime.backends.triton.cpu_nvfp4_experts import PackedRowShard

        shards = (PackedRowShard * len(ple._shards))()
        for i, shard in enumerate(ple._shards):
            mapped = ple._files.get(ple._sources[shard["source"]])
            start = shard["offset"]
            if mapped is None or start + shard["nbytes"] > len(mapped[1]):
                return None
            address = np.frombuffer(mapped[1], dtype=np.uint8).ctypes.data
            shards[i] = PackedRowShard(address + start, shard["row_end"])
        return cls(gather, ple, embedding, shards, submit, submit_chain)

    def copy_and_launch(self, tokens, context, host, staging, event, stream, graph, *, sequence=()):
        submit = self._submit_chain if sequence else self._submit
        if (submit is None or len(context) != len(self._context) or not tokens.is_contiguous()
                or staging.layout[0][0][0] != 0):
            return False
        self._context[:] = context
        views = staging.layout[0]
        status = submit(
            self._tables, tokens.data_ptr(), tokens.numel(), self._context, staging.upload.data_ptr(),
            host.data_ptr(), host.nbytes, views[1][0], views[2][0], stream, event, graph.handle, *sequence,
        )
        if status == -1:
            return False
        cuda_async_submit().check(status)
        return True

    def copy(self, tokens, context, host, layout):
        if len(context) != len(self._context) or not tokens.is_contiguous():
            return False
        self._context[:] = context
        address = host.data_ptr()
        views = layout[0]
        return self._gather(
            tokens.data_ptr(), tokens.numel(), self._context, len(self._context),
            self._eos, self._multipliers, self._sizes, self._offsets, *self._ple, *self._embedding,
            address + views[0][0], address + views[1][0], address + views[2][0],
        )
