# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CUDA Driver Virtual Memory Management (VMM) arenas for fixed-VA KV caches and tail remapping."""

from __future__ import annotations

import ctypes
import sys
from collections.abc import Callable
from contextlib import suppress
from functools import lru_cache

from flagmega.errors import RuntimeContractError
from flagmega.runtime.entries.tensor_abi import _torch

_CU_DEVICE_ATTRIBUTE_VMM_SUPPORTED = 102
_CU_MEM_ALLOCATION_TYPE_PINNED = 1
_CU_MEM_LOCATION_TYPE_DEVICE = 1
_CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 3
_CU_MEM_ALLOC_GRANULARITY_MINIMUM = 0
_KDL_CUDA = 2
_KDL_UINT = 1


class _CUmemLocation(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class _CUmemAllocationProp(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("requestedHandleTypes", ctypes.c_int),
        ("location", _CUmemLocation),
        ("win32HandleMetaData", ctypes.c_void_p),
        ("allocFlags_compressionType", ctypes.c_ubyte),
        ("allocFlags_gpuDirectRDMACapable", ctypes.c_ubyte),
        ("allocFlags_usage", ctypes.c_ushort),
        ("allocFlags_reserved", ctypes.c_ubyte * 4),
    ]


class _CUmemAccessDesc(ctypes.Structure):
    _fields_ = [("location", _CUmemLocation), ("flags", ctypes.c_int)]


class _DLDevice(ctypes.Structure):
    _fields_ = [("device_type", ctypes.c_int), ("device_id", ctypes.c_int)]


class _DLDataType(ctypes.Structure):
    _fields_ = [("code", ctypes.c_uint8), ("bits", ctypes.c_uint8), ("lanes", ctypes.c_uint16)]


class _DLTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("device", _DLDevice),
        ("ndim", ctypes.c_int),
        ("dtype", _DLDataType),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.POINTER(ctypes.c_int64)),
        ("byte_offset", ctypes.c_uint64),
    ]


_DL_DELETER = ctypes.CFUNCTYPE(None, ctypes.c_void_p)


class _DLManagedTensor(ctypes.Structure):
    _fields_ = [
        ("dl_tensor", _DLTensor),
        ("manager_ctx", ctypes.c_void_p),
        ("deleter", _DL_DELETER),
    ]


_DLPACK_OWNERS: dict[int, tuple[object, ...]] = {}


@_DL_DELETER
def _dlpack_deleter(ptr: int, _owners=_DLPACK_OWNERS) -> None:
    if _owners is not None:
        _owners.pop(ptr, None)


_PYCAPSULE_NEW = ctypes.pythonapi.PyCapsule_New
_PYCAPSULE_NEW.restype = ctypes.py_object
_PYCAPSULE_NEW.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]


@lru_cache(maxsize=1)
def _cuda_driver():
    try:
        driver = ctypes.CDLL("libcuda.so.1")
    except OSError:
        return None
    driver.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    driver.cuDeviceGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
    driver.cuMemGetAllocationGranularity.argtypes = [
        ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(_CUmemAllocationProp), ctypes.c_int,
    ]
    driver.cuMemAddressReserve.argtypes = [
        ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t, ctypes.c_size_t, ctypes.c_uint64, ctypes.c_uint64,
    ]
    driver.cuMemAddressFree.argtypes = [ctypes.c_uint64, ctypes.c_size_t]
    driver.cuMemCreate.argtypes = [
        ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t, ctypes.POINTER(_CUmemAllocationProp), ctypes.c_uint64,
    ]
    driver.cuMemRelease.argtypes = [ctypes.c_uint64]
    driver.cuMemMap.argtypes = [
        ctypes.c_uint64, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_uint64, ctypes.c_uint64,
    ]
    driver.cuMemUnmap.argtypes = [ctypes.c_uint64, ctypes.c_size_t]
    driver.cuMemSetAccess.argtypes = [
        ctypes.c_uint64, ctypes.c_size_t, ctypes.POINTER(_CUmemAccessDesc), ctypes.c_size_t,
    ]
    return driver


def _check(status: int, operation: str) -> None:
    if status != 0:
        raise RuntimeContractError(f"CUDA VMM {operation} failed with driver status {status}.")


def _alloc_prop(device_index: int) -> _CUmemAllocationProp:
    prop = _CUmemAllocationProp()
    prop.type = _CU_MEM_ALLOCATION_TYPE_PINNED
    prop.location.type = _CU_MEM_LOCATION_TYPE_DEVICE
    prop.location.id = int(device_index)
    return prop


def _access_desc(device_index: int) -> _CUmemAccessDesc:
    return _CUmemAccessDesc(_CUmemLocation(_CU_MEM_LOCATION_TYPE_DEVICE, int(device_index)),
                            _CU_MEM_ACCESS_FLAGS_PROT_READWRITE)


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def _ensure_cuda_initialized() -> None:
    torch = _torch()
    if torch.cuda.is_available():
        torch.cuda.init()


def vmm_supported(device_index: int = 0) -> bool:
    """Return whether CUDA Driver VMM is supported on the given CUDA device."""
    _ensure_cuda_initialized()
    driver = _cuda_driver()
    if driver is None:
        return False
    dev = ctypes.c_int(0)
    if driver.cuDeviceGet(ctypes.byref(dev), int(device_index)) != 0:
        return False
    supported = ctypes.c_int(0)
    if driver.cuDeviceGetAttribute(ctypes.byref(supported), _CU_DEVICE_ATTRIBUTE_VMM_SUPPORTED, dev) != 0:
        return False
    return bool(supported.value)


def vmm_granularity(device_index: int = 0) -> int:
    """Return the minimum VMM allocation granularity in bytes (typically 2 MiB)."""
    _ensure_cuda_initialized()
    driver = _cuda_driver()
    if driver is None:
        raise RuntimeContractError("CUDA Driver library libcuda.so.1 is unavailable for VMM.")
    prop = _alloc_prop(device_index)
    gran = ctypes.c_size_t(0)
    _check(
        driver.cuMemGetAllocationGranularity(ctypes.byref(gran), ctypes.byref(prop), _CU_MEM_ALLOC_GRANULARITY_MINIMUM),
        "cuMemGetAllocationGranularity",
    )
    return int(gran.value)


def wrap_cuda_pointer_as_u8_tensor(ptr: int, nbytes: int, device_index: int, owner: object):
    """Wrap a reserved CUDA device address range as a zero-copy uint8 torch.Tensor."""
    torch = _torch()
    shape_arr = (ctypes.c_int64 * 1)(int(nbytes))
    stride_arr = (ctypes.c_int64 * 1)(1)
    dl = _DLManagedTensor()
    dl.dl_tensor.data = int(ptr)
    dl.dl_tensor.device = _DLDevice(_KDL_CUDA, int(device_index))
    dl.dl_tensor.ndim = 1
    dl.dl_tensor.dtype = _DLDataType(_KDL_UINT, 8, 1)
    dl.dl_tensor.shape = shape_arr
    dl.dl_tensor.strides = stride_arr
    dl.dl_tensor.byte_offset = 0
    dl.deleter = _dlpack_deleter
    dl_ptr = ctypes.addressof(dl)
    _DLPACK_OWNERS[dl_ptr] = (dl, shape_arr, stride_arr, owner)
    capsule = _PYCAPSULE_NEW(dl_ptr, b"dltensor", None)
    return torch.from_dlpack(capsule)


class VmmBuffer:
    """Fixed-VA CUDA VMM byte buffer whose physical backing grows/shrinks without changing data_ptr."""

    def __init__(self, device_index: int, max_bytes: int) -> None:
        driver = _cuda_driver()
        if driver is None:
            raise RuntimeContractError("CUDA Driver VMM is unavailable.")
        self._driver = driver
        self.device_index = int(device_index)
        self.max_bytes = int(max_bytes)
        self.granularity = vmm_granularity(self.device_index)
        self.va_bytes = max(self.granularity, _align_up(self.max_bytes, self.granularity))
        va = ctypes.c_uint64(0)
        _check(
            driver.cuMemAddressReserve(ctypes.byref(va), self.va_bytes, self.granularity, 0, 0),
            "cuMemAddressReserve",
        )
        self.va = int(va.value)
        self._prop = _alloc_prop(self.device_index)
        self._access = _access_desc(self.device_index)
        # Each mapped page: (va_offset, handle, borrowed_page_index | None)
        self._pages: list[tuple[int, int, int | None]] = []
        self.mapped_bytes = 0
        self._closed = False
        self.tensor = wrap_cuda_pointer_as_u8_tensor(self.va, self.max_bytes, self.device_index, self)

    @property
    def has_borrowed_pages(self) -> bool:
        return any(page_idx is not None for _, _, page_idx in self._pages)

    @property
    def borrowed_page_count(self) -> int:
        return sum(1 for _, _, page_idx in self._pages if page_idx is not None)

    def pages_needed_for(self, needed_bytes: int) -> int:
        target = _align_up(min(self.max_bytes, max(0, int(needed_bytes))), self.granularity)
        if target <= self.mapped_bytes:
            return 0
        return (target - self.mapped_bytes) // self.granularity

    def grow_to(
        self,
        needed_bytes: int,
        *,
        borrow_pages: Callable[[int], list[tuple[int, int]]] | None = None,
        zero_new: bool = True,
    ) -> int:
        """Map physical pages up to ``needed_bytes`` while keeping ``va`` and ``tensor.data_ptr()`` fixed."""
        if self._closed:
            raise RuntimeContractError("Cannot grow a closed VmmBuffer.")
        target = _align_up(min(self.max_bytes, max(0, int(needed_bytes))), self.granularity)
        if target <= self.mapped_bytes:
            return 0
        count = (target - self.mapped_bytes) // self.granularity
        borrowed = borrow_pages(count) if borrow_pages is not None else None
        if borrowed is not None and len(borrowed) != count:
            raise RuntimeContractError(f"Expected {count} borrowed VMM pages, got {len(borrowed)}.")
        old_mapped = self.mapped_bytes
        mapped_now: list[tuple[int, int, int | None]] = []
        try:
            for step in range(count):
                off = old_mapped + step * self.granularity
                if borrowed is not None:
                    page_idx, handle = borrowed[step]
                else:
                    h = ctypes.c_uint64(0)
                    _check(
                        self._driver.cuMemCreate(ctypes.byref(h), self.granularity, ctypes.byref(self._prop), 0),
                        "cuMemCreate",
                    )
                    page_idx, handle = None, int(h.value)
                _check(self._driver.cuMemMap(self.va + off, self.granularity, 0, handle, 0), "cuMemMap")
                mapped_now.append((off, handle, page_idx))
            _check(
                self._driver.cuMemSetAccess(self.va + old_mapped, target - old_mapped, ctypes.byref(self._access), 1),
                "cuMemSetAccess",
            )
        except BaseException:
            for off, handle, page_idx in reversed(mapped_now):
                self._driver.cuMemUnmap(self.va + off, self.granularity)
                if page_idx is None:
                    self._driver.cuMemRelease(handle)
            raise
        self._pages.extend(mapped_now)
        self.mapped_bytes = target
        if zero_new:
            zero_end = min(target, self.max_bytes)
            if zero_end > old_mapped:
                self.tensor[old_mapped:zero_end].zero_()
        return count

    def shrink_to(
        self,
        target_bytes: int,
        *,
        return_page: Callable[[int, int], None] | None = None,
    ) -> int:
        """Unmap pages above ``target_bytes`` and return/release their physical handles."""
        if self._closed:
            return 0
        target = _align_up(min(self.max_bytes, max(0, int(target_bytes))), self.granularity)
        returned_borrowed = 0
        while self._pages and self._pages[-1][0] >= target:
            off, handle, page_idx = self._pages.pop()
            _check(self._driver.cuMemUnmap(self.va + off, self.granularity), "cuMemUnmap")
            if page_idx is not None:
                if return_page is not None:
                    return_page(page_idx, handle)
                returned_borrowed += 1
            else:
                _check(self._driver.cuMemRelease(handle), "cuMemRelease")
        self.mapped_bytes = self._pages[-1][0] + self.granularity if self._pages else 0
        return returned_borrowed

    def zero_mapped(self) -> None:
        """Zero only the currently mapped physical prefix without touching unmapped VA."""
        if self._closed or self.mapped_bytes <= 0:
            return
        self.tensor[:min(self.mapped_bytes, self.max_bytes)].zero_()

    def close(self, *, return_page: Callable[[int, int], None] | None = None) -> None:
        if self._closed:
            return
        self._closed = True
        while self._pages:
            off, handle, page_idx = self._pages.pop()
            self._driver.cuMemUnmap(self.va + off, self.granularity)
            if page_idx is not None:
                if return_page is not None:
                    return_page(page_idx, handle)
            else:
                self._driver.cuMemRelease(handle)
        self.mapped_bytes = 0
        self.tensor = None
        self._driver.cuMemAddressFree(self.va, self.va_bytes)

    def __del__(self, _is_finalizing=sys.is_finalizing) -> None:
        if _is_finalizing() or getattr(self, "_closed", True):
            return
        with suppress(Exception):
            self.close()


class VmmResidentArena:
    """VMM-backed resident expert arena whose tail 2 MiB pages can be zero-copy lent to KV caches."""

    def __init__(self, device_index: int, alloc_bytes: int, core_bytes: int) -> None:
        driver = _cuda_driver()
        if driver is None:
            raise RuntimeContractError("CUDA Driver VMM is unavailable.")
        self._driver = driver
        self.device_index = int(device_index)
        self.alloc_bytes = int(alloc_bytes)
        self.granularity = vmm_granularity(self.device_index)
        self.va_bytes = max(self.granularity, _align_up(self.alloc_bytes, self.granularity))
        # Lendable pages begin at the first 2 MiB boundary at or after core_bytes so
        # no lent physical page can ever overlap a hot-core expert.
        self.lendable_start = min(self.va_bytes, _align_up(max(0, int(core_bytes)), self.granularity))
        self.num_tail_pages = (self.va_bytes - self.lendable_start) // self.granularity
        self._prop = _alloc_prop(self.device_index)
        self._access = _access_desc(self.device_index)
        va = ctypes.c_uint64(0)
        _check(
            driver.cuMemAddressReserve(ctypes.byref(va), self.va_bytes, self.granularity, 0, 0),
            "cuMemAddressReserve",
        )
        self.va = int(va.value)
        self._core_handle: int | None = None
        self._tail_handles: list[int] = []
        self._tail_mapped: list[bool] = []
        self._closed = False
        try:
            if self.lendable_start > 0:
                h = ctypes.c_uint64(0)
                _check(
                    driver.cuMemCreate(ctypes.byref(h), self.lendable_start, ctypes.byref(self._prop), 0),
                    "cuMemCreate(core)",
                )
                self._core_handle = int(h.value)
                _check(driver.cuMemMap(self.va, self.lendable_start, 0, self._core_handle, 0), "cuMemMap(core)")
            for idx in range(self.num_tail_pages):
                off = self.lendable_start + idx * self.granularity
                h = ctypes.c_uint64(0)
                _check(
                    driver.cuMemCreate(ctypes.byref(h), self.granularity, ctypes.byref(self._prop), 0),
                    "cuMemCreate(tail)",
                )
                handle = int(h.value)
                self._tail_handles.append(handle)
                self._tail_mapped.append(False)
                _check(driver.cuMemMap(self.va + off, self.granularity, 0, handle, 0), "cuMemMap(tail)")
                self._tail_mapped[idx] = True
            _check(
                driver.cuMemSetAccess(self.va, self.va_bytes, ctypes.byref(self._access), 1),
                "cuMemSetAccess(arena)",
            )
        except BaseException:
            self.close()
            raise
        self.tensor = wrap_cuda_pointer_as_u8_tensor(self.va, self.alloc_bytes, self.device_index, self)

    @property
    def lent_page_count(self) -> int:
        return sum(1 for mapped in self._tail_mapped if not mapped)

    def page_byte_range(self, page_index: int) -> tuple[int, int]:
        start = self.lendable_start + int(page_index) * self.granularity
        return start, start + self.granularity

    def peek_high_pages(self, count: int) -> list[int]:
        """Return the page indices of the top ``count`` currently mapped tail pages."""
        selected = [idx for idx in range(self.num_tail_pages - 1, -1, -1) if self._tail_mapped[idx]]
        if len(selected) < count:
            raise RuntimeContractError(
                f"Requested {count} VMM tail pages, but only {len(selected)} mapped pages remain."
            )
        return selected[:count]

    def lend_pages(self, page_indices: list[int]) -> list[tuple[int, int]]:
        """Unmap selected tail pages from VA_resident and return (page_index, handle) for zero-copy remap."""
        if self._closed:
            raise RuntimeContractError("Cannot lend pages from a closed VmmResidentArena.")
        result: list[tuple[int, int]] = []
        for idx in page_indices:
            if not self._tail_mapped[idx]:
                raise RuntimeContractError(f"VMM tail page {idx} is already lent.")
            off = self.lendable_start + idx * self.granularity
            _check(self._driver.cuMemUnmap(self.va + off, self.granularity), "cuMemUnmap(lend)")
            self._tail_mapped[idx] = False
            result.append((idx, self._tail_handles[idx]))
        return result

    def reclaim_page(self, page_index: int, handle: int) -> None:
        """Remap a returned physical page handle back into its original resident_base tail slot."""
        if self._closed:
            return
        if self._tail_handles[page_index] != handle:
            raise RuntimeContractError(f"Returned VMM handle does not match tail page {page_index}.")
        if self._tail_mapped[page_index]:
            return
        off = self.lendable_start + page_index * self.granularity
        _check(self._driver.cuMemMap(self.va + off, self.granularity, 0, handle, 0), "cuMemMap(reclaim)")
        _check(
            self._driver.cuMemSetAccess(self.va + off, self.granularity, ctypes.byref(self._access), 1),
            "cuMemSetAccess(reclaim)",
        )
        self._tail_mapped[page_index] = True

    def lowest_lent_byte_offset(self) -> int:
        for idx, mapped in enumerate(self._tail_mapped):
            if not mapped:
                return self.lendable_start + idx * self.granularity
        return self.va_bytes

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for idx, handle in enumerate(self._tail_handles):
            if idx < len(self._tail_mapped) and self._tail_mapped[idx]:
                off = self.lendable_start + idx * self.granularity
                self._driver.cuMemUnmap(self.va + off, self.granularity)
                self._tail_mapped[idx] = False
            self._driver.cuMemRelease(handle)
        self._tail_handles.clear()
        self._tail_mapped.clear()
        if self._core_handle is not None:
            self._driver.cuMemUnmap(self.va, self.lendable_start)
            self._driver.cuMemRelease(self._core_handle)
            self._core_handle = None
        self.tensor = None
        self._driver.cuMemAddressFree(self.va, self.va_bytes)

    def __del__(self, _is_finalizing=sys.is_finalizing) -> None:
        if _is_finalizing() or getattr(self, "_closed", True):
            return
        with suppress(Exception):
            self.close()


__all__ = [
    "VmmBuffer",
    "VmmResidentArena",
    "vmm_granularity",
    "vmm_supported",
    "wrap_cuda_pointer_as_u8_tensor",
]
