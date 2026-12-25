# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""One device copy of the leading weights of several compiled programs.

Programs compiled from one checkpoint for different token counts keep their large
weights at the same offsets (``BufferizationOptions.rdata_leading_bytes``) and differ
in the small constants behind them. Every program addresses its constants from one
base pointer, so each gets its own address range: the leading part maps the same
physical memory, the rest is private.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from flagmega.artifacts.rdata import read_rdata_index
from flagmega.errors import ArtifactError
from flagmega.runtime.core.device_backend import synchronize_device
from flagmega.runtime.memory.shared_readonly import SharedReadonlyPool

_STAGING_BYTES = 64 << 20


def common_leading_bytes(indices) -> int:
    """Length of the leading run of entries that every index places alike. Their bytes are compared when bound."""
    runs = [sorted((entry["offset"], entry["nbytes"]) for entry in index["entries"]) for index in indices]
    end = 0
    for entries in zip(*runs, strict=False):
        if len(set(entries)) != 1:
            break
        end = entries[0][0] + entries[0][1]
    return end


class _Location(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class _AllocationProperties(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("handle_type", ctypes.c_int), ("location", _Location),
                ("win32_handle", ctypes.c_void_p), ("compression", ctypes.c_ubyte),
                ("gpu_direct_rdma", ctypes.c_ubyte), ("usage", ctypes.c_ushort), ("reserved", ctypes.c_ubyte * 4)]


class _AccessDescriptor(ctypes.Structure):
    _fields_ = [("location", _Location), ("flags", ctypes.c_int)]


class _VirtualMemory:
    """The few HIP virtual-memory calls this pool needs."""

    def __init__(self, ordinal):
        self._hip = ctypes.CDLL("libamdhip64.so")
        self._hip.hipGetErrorString.restype = ctypes.c_char_p
        self._properties = _AllocationProperties(type=1, location=_Location(1, ordinal))  # pinned, on the device
        self._access = _AccessDescriptor(_Location(1, ordinal), 3)  # read and write
        granularity = ctypes.c_size_t()
        self._call("hipMemGetAllocationGranularity", ctypes.byref(granularity), ctypes.byref(self._properties), 1)
        # Large pages need physical memory and addresses aligned alike.
        self.granularity = max(int(granularity.value), 2 << 20)

    def _call(self, name, *arguments):
        status = getattr(self._hip, name)(*arguments)
        if status:
            raise ArtifactError(f"{name} failed: {self._hip.hipGetErrorString(status).decode()}.")

    def allocate(self, nbytes):
        handle = ctypes.c_void_p()
        self._call("hipMemCreate", ctypes.byref(handle), ctypes.c_size_t(nbytes), ctypes.byref(self._properties),
                   ctypes.c_ulonglong(0))
        return handle

    def map(self, parts):
        """Map (handle, nbytes) parts back to back; return the address."""
        total, address = sum(nbytes for _, nbytes in parts), ctypes.c_void_p()
        self._call("hipMemAddressReserve", ctypes.byref(address), ctypes.c_size_t(total),
                   ctypes.c_size_t(self.granularity), ctypes.c_void_p(0), ctypes.c_ulonglong(0))
        position = int(address.value)
        mapped = 0
        try:
            for handle, nbytes in parts:
                self._call("hipMemMap", ctypes.c_void_p(position), ctypes.c_size_t(nbytes), ctypes.c_size_t(0), handle,
                           ctypes.c_ulonglong(0))
                position += nbytes
                mapped += nbytes
            self._call("hipMemSetAccess", address, ctypes.c_size_t(total), ctypes.byref(self._access),
                       ctypes.c_size_t(1))
        except BaseException:
            if mapped:
                self._hip.hipMemUnmap(address, ctypes.c_size_t(mapped))
            self._hip.hipMemAddressFree(address, ctypes.c_size_t(total))
            raise
        return int(address.value)

    def unmap(self, address, nbytes):
        self._call("hipMemUnmap", ctypes.c_void_p(address), ctypes.c_size_t(nbytes))
        self._call("hipMemAddressFree", ctypes.c_void_p(address), ctypes.c_size_t(nbytes))

    def release(self, handle):
        self._call("hipMemRelease", handle)


class MappedReadonlyPool(SharedReadonlyPool):
    """Weights that several programs on one AMD device share by mapping.

    ``artifacts`` names every program that will be loaded with this pool. The pool
    must stay alive while any of them runs; ``close`` frees the memory. It verifies the
    digest of each image while loading it.
    """

    def __init__(self, artifacts, *, device):
        import torch
        self.device = torch.device(device)
        if self.device.type != "cuda" or not getattr(torch.version, "hip", None):
            raise ArtifactError("A mapped readonly pool requires a HIP device.")
        self._indices = {Path(path).resolve() / "assets": read_rdata_index(Path(path).resolve() / "assets")
                         for path in artifacts}
        if not self._indices:
            raise ArtifactError("A mapped readonly pool requires at least one artifact.")
        torch.cuda.init()
        self._memory = _VirtualMemory(torch.cuda.current_device() if self.device.index is None else self.device.index)
        granularity = self._memory.granularity
        self.nbytes = common_leading_bytes(self._indices.values()) // granularity * granularity
        if not self.nbytes:
            raise ArtifactError("The artifacts have no leading weights in common; compile them from one checkpoint "
                                "with the same target.")
        self._leading = None
        self._leading_digest = None
        self._artifact = None
        self._mappings = []
        self._handles = []

    @classmethod
    def from_split_serve(cls, leading_nbytes: int, *, device) -> MappedReadonlyPool:
        """Create a HIP virtual-memory pool for a split leading+tail C++ serve bundle."""
        import torch

        self = cls.__new__(cls)
        self.device = torch.device(device)
        if self.device.type != "cuda" or not getattr(torch.version, "hip", None):
            raise ArtifactError("A mapped readonly pool requires a HIP device.")
        torch.cuda.init()
        self._memory = _VirtualMemory(torch.cuda.current_device() if self.device.index is None else self.device.index)
        if leading_nbytes <= 0 or leading_nbytes % self._memory.granularity != 0:
            raise ArtifactError(
                f"Split serve leading extent ({leading_nbytes}) must be a positive multiple of "
                f"{self._memory.granularity} bytes."
            )
        self._indices = {}
        self.nbytes = leading_nbytes
        self._leading = None
        self._leading_digest = None
        self._artifact = None
        self._mappings = []
        self._handles = []
        return self

    def _stream_file_into(self, path: Path, dst, nbytes: int, *, verify_sha256: str | None) -> None:
        import torch

        if nbytes == 0:
            if verify_sha256 is not None and hashlib.sha256().hexdigest() != verify_sha256:
                raise ArtifactError(f"Readonly image hash mismatch in {path}.")
            return
        spans = [(begin, min(_STAGING_BYTES, nbytes - begin)) for begin in range(0, nbytes, _STAGING_BYTES)]
        staging = [torch.empty((_STAGING_BYTES,), dtype=torch.uint8, pin_memory=True) for _ in range(2)]
        hasher = hashlib.sha256() if verify_sha256 is not None else None
        with open(path, "rb", buffering=0) as source, ThreadPoolExecutor(1) as reader:

            def read(number):
                begin, count = spans[number]
                view, done = memoryview(staging[number % 2].numpy())[:count], 0
                while done < count:
                    got = os.preadv(source.fileno(), [view[done:]], begin + done)
                    if not got:
                        raise ArtifactError(f"Short readonly image read from {path}.")
                    done += got
                return view

            pending = reader.submit(read, 0)
            for number, (begin, count) in enumerate(spans):
                view = pending.result()
                if number + 1 < len(spans):
                    pending = reader.submit(read, number + 1)
                if hasher is not None:
                    hasher.update(view)
                dst[begin:begin + count].copy_(staging[number % 2][:count])
        synchronize_device(torch, self.device)
        if hasher is not None and hasher.hexdigest() != verify_sha256:
            raise ArtifactError(f"Readonly image hash mismatch in {path}.")

    def _bind_split_images(
        self,
        leading_path: Path,
        leading_nbytes: int,
        leading_sha256: str | None,
        tail_path: Path,
        tail_nbytes: int,
        tail_sha256: str | None,
        *,
        device,
        expected_nbytes: int,
        verify_digests: bool = True,
    ):
        import torch

        if (leading_nbytes != self.nbytes or leading_nbytes + tail_nbytes != expected_nbytes
                or torch.device(device) != self.device):
            raise ArtifactError("Split serve readonly binding does not match pool leading extent or device.")
        granularity = self._memory.granularity
        private = -(-tail_nbytes // granularity) * granularity if tail_nbytes else 0
        fresh = self._leading_digest is None
        if self._leading is None:
            self._leading = self._memory.allocate(self.nbytes)
            self._handles.append(self._leading)
        parts = [(self._leading, self.nbytes)]
        if private:
            parts.append((self._memory.allocate(private), private))
            self._handles.append(parts[-1][0])
        address = self._memory.map(parts)
        self._mappings.append((address, self.nbytes + private))
        storage = torch._C._construct_storage_from_data_pointer(address, self.device, expected_nbytes)
        pool = torch.empty((0,), dtype=torch.uint8, device=self.device).set_(storage)
        if fresh:
            self._stream_file_into(
                leading_path, pool[:leading_nbytes], leading_nbytes,
                verify_sha256=leading_sha256 if verify_digests else None,
            )
            self._leading_digest = leading_sha256 or "loaded"
        elif verify_digests and leading_sha256 is not None and self._leading_digest != leading_sha256:
            raise ArtifactError(f"Split serve leading digest mismatch for {leading_path}.")
        if tail_nbytes:
            self._stream_file_into(
                tail_path, pool[leading_nbytes:expected_nbytes], tail_nbytes,
                verify_sha256=tail_sha256 if verify_digests else None,
            )
        return pool

    def _bind_verified(self, root, index, module, *, chip, device, expected_nbytes):
        import torch
        root = Path(root)
        if root not in self._indices or index["sha256"] != self._indices[root]["sha256"]:
            raise ArtifactError("A mapped readonly pool binds only the artifacts it was created for.")
        if (index.get("digest_kind", "sha256") != "sha256" or chip != 0 or int(index.get("chip_count", 1)) != 1
                or expected_nbytes != index["segment_nbytes"] or torch.device(device) != self.device):
            raise ArtifactError("A mapped readonly pool requires a verified single-chip image on its device.")
        granularity = self._memory.granularity
        private = -(-(expected_nbytes - self.nbytes) // granularity) * granularity
        fresh = self._leading_digest is None
        if self._leading is None:
            self._leading = self._memory.allocate(self.nbytes)
            self._handles.append(self._leading)
        parts = [(self._leading, self.nbytes)]
        if private:
            parts.append((self._memory.allocate(private), private))
            self._handles.append(parts[-1][0])
        address = self._memory.map(parts)
        self._mappings.append((address, self.nbytes + private))
        storage = torch._C._construct_storage_from_data_pointer(address, self.device, expected_nbytes)
        pool = torch.empty((0,), dtype=torch.uint8, device=self.device).set_(storage)
        image = hashlib.sha256() if fresh else self._leading_digest.copy()
        spans = [(begin, min(_STAGING_BYTES, limit - begin)) for start, limit in
                 ((0, self.nbytes), (self.nbytes, expected_nbytes))[0 if fresh else 1:]
                 for begin in range(start, limit, _STAGING_BYTES)]
        staging = [torch.empty((_STAGING_BYTES,), dtype=torch.uint8, pin_memory=True) for _ in range(2)]
        leading_digest = None
        with open(root / index["image"], "rb", buffering=0) as source, ThreadPoolExecutor(1) as reader:

            def read(number):
                begin, nbytes = spans[number]
                view, done = memoryview(staging[number % 2].numpy())[:nbytes], 0
                while done < nbytes:
                    count = os.preadv(source.fileno(), [view[done:]], begin + done)
                    if not count:
                        raise ArtifactError(f"Short readonly image read from {root}.")
                    done += count
                return view

            pending = reader.submit(read, 0) if spans else None
            for number, (begin, nbytes) in enumerate(spans):
                view = pending.result()
                if number + 1 < len(spans):
                    pending = reader.submit(read, number + 1)
                image.update(view)
                if fresh and begin + nbytes == self.nbytes:
                    leading_digest = image.copy()
                pool[begin:begin + nbytes].copy_(staging[number % 2][:nbytes])
        synchronize_device(torch, self.device)
        if image.hexdigest() != index["segment_sha256"][0]:
            raise ArtifactError(f"Readonly image hash mismatch in {root}" + (
                "." if fresh else ": its tail is damaged or its leading weights differ from the first image's."))
        if fresh:
            self._leading_digest = leading_digest
        return pool

    def close(self):
        """Free the memory. No program loaded from this pool may run afterwards."""
        first_error = None
        try:
            synchronize_device(__import__("torch"), self.device)
        except Exception as error:
            first_error = error
        mappings, handles = self._mappings, self._handles
        self._mappings, self._handles, self._leading, self._leading_digest = [], [], None, None
        for address, nbytes in mappings:
            try:
                self._memory.unmap(address, nbytes)
            except Exception as error:
                if first_error is None:
                    first_error = error
        for handle in handles:
            try:
                self._memory.release(handle)
            except Exception as error:
                if first_error is None:
                    first_error = error
        if first_error is not None:
            raise first_error


__all__ = ["MappedReadonlyPool", "common_leading_bytes"]
