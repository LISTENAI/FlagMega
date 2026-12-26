# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Direct CUDA Driver API (libcuda.so.1) cubin loader and launcher without Triton."""

from __future__ import annotations

import ctypes
import struct
import threading
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Any

from flagmega.errors import RuntimeContractError

_CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK = 0
_CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES = 1
_CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES = 3
_CU_FUNC_ATTRIBUTE_NUM_REGS = 4
_CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
_CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED = 14
_CU_FUNC_CACHE_PREFER_SHARED = 1
_CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN = 97

_CU_LAUNCH_ATTRIBUTE_COOPERATIVE = 2
_CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION = 4
_CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE = 5
_CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION = 6
_CU_CLUSTER_SCHEDULING_POLICY_SPREAD = 1

_SUPPORTED_SCALAR_CTYPES: dict[str, type[ctypes._SimpleCData]] = {
    "i1": ctypes.c_int8,
    "i8": ctypes.c_int8,
    "i16": ctypes.c_int16,
    "i32": ctypes.c_int32,
    "i64": ctypes.c_int64,
    "u1": ctypes.c_uint8,
    "u8": ctypes.c_uint8,
    "u16": ctypes.c_uint16,
    "u32": ctypes.c_uint32,
    "u64": ctypes.c_uint64,
    "fp16": ctypes.c_uint16,
    "bf16": ctypes.c_uint16,
    "fp32": ctypes.c_float,
    "fp64": ctypes.c_double,
}
_INTEGER_PARAMETER_RANGES = {
    "i1": (0, 1),
    "u1": (0, 1),
    **{f"i{bits}": (-(1 << (bits - 1)), (1 << (bits - 1)) - 1) for bits in (8, 16, 32, 64)},
    **{f"u{bits}": (0, (1 << bits) - 1) for bits in (8, 16, 32, 64)},
}


class _CULaunchAttributeValue(ctypes.Union):
    _fields_ = (
        ("raw", ctypes.c_uint64 * 8),
        ("i32", ctypes.c_int),
        ("cluster_dim", ctypes.c_uint32 * 3),
    )


class _CULaunchAttribute(ctypes.Structure):
    _fields_ = (
        ("id", ctypes.c_int),
        ("_pad", ctypes.c_uint32),
        ("value", _CULaunchAttributeValue),
    )


class _CULaunchConfig(ctypes.Structure):
    _fields_ = (
        ("gridDimX", ctypes.c_uint32),
        ("gridDimY", ctypes.c_uint32),
        ("gridDimZ", ctypes.c_uint32),
        ("blockDimX", ctypes.c_uint32),
        ("blockDimY", ctypes.c_uint32),
        ("blockDimZ", ctypes.c_uint32),
        ("sharedMemBytes", ctypes.c_uint32),
        ("hStream", ctypes.c_void_p),
        ("attrs", ctypes.POINTER(_CULaunchAttribute)),
        ("numAttrs", ctypes.c_uint32),
    )


def supports_direct_param_types(params: Sequence[tuple[int, str]]) -> bool:
    """Return True when every kernel parameter type is supported by the direct launcher."""
    for _, ty in params:
        if isinstance(ty, str) and (ty.startswith("*") or ty in _SUPPORTED_SCALAR_CTYPES):
            continue
        return False
    return True


def direct_integer_parameter_fits(ty: str, value: object) -> bool:
    bounds = _INTEGER_PARAMETER_RANGES.get(ty)
    return bounds is None or isinstance(value, int) and bounds[0] <= value <= bounds[1]


def _extract_device_ptr(value: object) -> int:
    if value is None:
        return 0
    if isinstance(value, int):
        return int(value)
    getter = getattr(value, "data_ptr", None)
    if callable(getter):
        return int(getter())
    raise RuntimeContractError(
        f"Direct CUDA launch expected a tensor/pointer argument, got {type(value).__name__}."
    )


def _encode_scalar(ty: str, value: object) -> Any:
    if ty in ("i1", "u1"):
        return 1 if value else 0
    if ty == "fp16":
        return struct.unpack("<H", struct.pack("<e", float(value)))[0]
    if ty == "bf16":
        return struct.unpack("<I", struct.pack("<f", float(value)))[0] >> 16
    if ty in ("fp32", "fp64"):
        return float(value)
    integer = int(value)
    if not direct_integer_parameter_fits(ty, integer):
        raise RuntimeContractError(f"Direct CUDA launch argument {integer} is outside the range of {ty}.")
    return integer


def _make_slot(ty: str, value: object) -> ctypes._SimpleCData:
    if ty.startswith("*"):
        return ctypes.c_uint64(_extract_device_ptr(value))
    ctype = _SUPPORTED_SCALAR_CTYPES.get(ty)
    if ctype is None:
        raise RuntimeContractError(f"Unsupported direct CUDA launch parameter type {ty!r}.")
    return ctype(_encode_scalar(ty, value))


def _update_slot(slot: ctypes._SimpleCData, ty: str, value: object) -> None:
    if ty.startswith("*"):
        slot.value = _extract_device_ptr(value)
    else:
        slot.value = _encode_scalar(ty, value)


class DirectCudaDriver:
    """Minimal libcuda.so.1 binding for loading and launching cubins without Triton."""

    def __init__(self, library: Any | None = None) -> None:
        if library is None:
            try:
                library = ctypes.CDLL("libcuda.so.1")
            except OSError as error:
                raise RuntimeContractError(
                    "NVIDIA CUDA driver library (libcuda.so.1) is unavailable for direct cubin launch."
                ) from error
        self._lib = library
        self._loaded_modules: dict[tuple[int, str], int] = {}
        self._loaded_entries: dict[tuple[int, str, str, int, bool], tuple[int, int, int, int, int]] = {}
        self._bind_symbols()

    def _bind_symbols(self) -> None:
        lib = self._lib
        self._cuCtxGetCurrent = lib.cuCtxGetCurrent
        self._cuCtxGetCurrent.argtypes = (ctypes.POINTER(ctypes.c_void_p),)
        self._cuCtxGetCurrent.restype = ctypes.c_int

        self._cuDevicePrimaryCtxRetain = lib.cuDevicePrimaryCtxRetain
        self._cuDevicePrimaryCtxRetain.argtypes = (ctypes.POINTER(ctypes.c_void_p), ctypes.c_int)
        self._cuDevicePrimaryCtxRetain.restype = ctypes.c_int

        self._cuCtxSetCurrent = lib.cuCtxSetCurrent
        self._cuCtxSetCurrent.argtypes = (ctypes.c_void_p,)
        self._cuCtxSetCurrent.restype = ctypes.c_int

        self._cuModuleLoadData = lib.cuModuleLoadData
        self._cuModuleLoadData.argtypes = (ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p)
        self._cuModuleLoadData.restype = ctypes.c_int

        self._cuModuleGetFunction = lib.cuModuleGetFunction
        self._cuModuleGetFunction.argtypes = (
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_char_p,
        )
        self._cuModuleGetFunction.restype = ctypes.c_int

        self._cuFuncGetAttribute = lib.cuFuncGetAttribute
        self._cuFuncGetAttribute.argtypes = (
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.c_void_p,
        )
        self._cuFuncGetAttribute.restype = ctypes.c_int

        self._cuFuncSetAttribute = lib.cuFuncSetAttribute
        self._cuFuncSetAttribute.argtypes = (ctypes.c_void_p, ctypes.c_int, ctypes.c_int)
        self._cuFuncSetAttribute.restype = ctypes.c_int

        self._cuFuncSetCacheConfig = lib.cuFuncSetCacheConfig
        self._cuFuncSetCacheConfig.argtypes = (ctypes.c_void_p, ctypes.c_int)
        self._cuFuncSetCacheConfig.restype = ctypes.c_int

        self._cuDeviceGetAttribute = lib.cuDeviceGetAttribute
        self._cuDeviceGetAttribute.argtypes = (
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.c_int,
        )
        self._cuDeviceGetAttribute.restype = ctypes.c_int

        self._cuLaunchKernelEx = lib.cuLaunchKernelEx
        self._cuLaunchKernelEx.argtypes = (
            ctypes.POINTER(_CULaunchConfig),
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p),
        )
        self._cuLaunchKernelEx.restype = ctypes.c_int

        self._cuGetErrorString = getattr(lib, "cuGetErrorString", None)
        if self._cuGetErrorString is not None:
            self._cuGetErrorString.argtypes = (ctypes.c_int, ctypes.POINTER(ctypes.c_char_p))
            self._cuGetErrorString.restype = ctypes.c_int

    def _error_text(self, code: int) -> str:
        if self._cuGetErrorString is not None:
            msg = ctypes.c_char_p()
            if self._cuGetErrorString(int(code), ctypes.byref(msg)) == 0 and msg.value:
                return msg.value.decode(errors="replace")
        return f"CUDA error {code}"

    def _check(self, status: int, op: str) -> None:
        if status != 0:
            raise RuntimeContractError(f"Direct CUDA {op} failed: {self._error_text(int(status))}.")

    def ensure_context(self, device_index: int) -> int:
        ctx = ctypes.c_void_p()
        self._check(self._cuCtxGetCurrent(ctypes.byref(ctx)), "cuCtxGetCurrent")
        if not ctx.value:
            self._check(
                self._cuDevicePrimaryCtxRetain(ctypes.byref(ctx), int(device_index)),
                "cuDevicePrimaryCtxRetain",
            )
            self._check(self._cuCtxSetCurrent(ctx), "cuCtxSetCurrent")
        return int(ctx.value)

    def load_binary(
        self,
        cubin_bytes: bytes,
        entry_name: str,
        *,
        cubin_sha256: str,
        shared: int,
        device_index: int,
        non_portable_cluster: bool = False,
    ) -> tuple[int, int, int, int, int]:
        context = self.ensure_context(device_index)
        module_key = (context, cubin_sha256)
        entry_key = (*module_key, entry_name, shared, non_portable_cluster)
        with _DRIVER_LOCK:
            if entry_key not in self._loaded_entries:
                module = self._loaded_modules.get(module_key)
                if module is None:
                    mod = ctypes.c_void_p()
                    buf = ctypes.create_string_buffer(cubin_bytes, len(cubin_bytes))
                    self._check(self._cuModuleLoadData(ctypes.byref(mod), ctypes.cast(buf, ctypes.c_void_p)),
                                "cuModuleLoadData")
                    module = self._loaded_modules[module_key] = int(mod.value)
                self._loaded_entries[entry_key] = self._load_function(
                    module, entry_name, shared, device_index, non_portable_cluster,
                )
            return self._loaded_entries[entry_key]

    def _load_function(self, module, entry_name, shared, device_index, non_portable_cluster):
        mod = ctypes.c_void_p(module)
        func = ctypes.c_void_p()
        self._check(
            self._cuModuleGetFunction(ctypes.byref(func), mod, entry_name.encode("utf-8")),
            f"cuModuleGetFunction({entry_name!r})",
        )

        n_regs = ctypes.c_int(0)
        local_bytes = ctypes.c_int(0)
        n_max_threads = ctypes.c_int(0)
        self._check(
            self._cuFuncGetAttribute(ctypes.byref(n_regs), _CU_FUNC_ATTRIBUTE_NUM_REGS, func),
            "cuFuncGetAttribute(NUM_REGS)",
        )
        self._check(
            self._cuFuncGetAttribute(ctypes.byref(local_bytes), _CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, func),
            "cuFuncGetAttribute(LOCAL_SIZE_BYTES)",
        )
        self._check(
            self._cuFuncGetAttribute(ctypes.byref(n_max_threads), _CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, func),
            "cuFuncGetAttribute(MAX_THREADS_PER_BLOCK)",
        )

        shared_optin = ctypes.c_int(0)
        self._check(
            self._cuDeviceGetAttribute(
                ctypes.byref(shared_optin),
                _CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
                int(device_index),
            ),
            "cuDeviceGetAttribute(MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)",
        )
        if shared > 49152 and shared_optin.value > 49152:
            self._check(
                self._cuFuncSetCacheConfig(func, _CU_FUNC_CACHE_PREFER_SHARED),
                "cuFuncSetCacheConfig",
            )
            shared_static = ctypes.c_int(0)
            self._check(
                self._cuFuncGetAttribute(ctypes.byref(shared_static), _CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, func),
                "cuFuncGetAttribute(SHARED_SIZE_BYTES)",
            )
            self._check(
                self._cuFuncSetAttribute(
                    func,
                    _CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    shared_optin.value - shared_static.value,
                ),
                "cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)",
            )
        if non_portable_cluster:
            self._check(
                self._cuFuncSetAttribute(func, _CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1),
                "cuFuncSetAttribute(NON_PORTABLE_CLUSTER_SIZE_ALLOWED)",
            )
        return int(mod.value), int(func.value), int(n_regs.value), int(local_bytes.value) // 4, int(n_max_threads.value)

    def launch_ex(self, config: _CULaunchConfig, func_handle: int, param_ptrs: Any) -> None:
        self._check(
            self._cuLaunchKernelEx(ctypes.byref(config), ctypes.c_void_p(func_handle), param_ptrs, None),
            "cuLaunchKernelEx",
        )


_DRIVER_LOCK = threading.Lock()
_DEFAULT_DRIVER: DirectCudaDriver | None = None


def default_cuda_driver() -> DirectCudaDriver:
    global _DEFAULT_DRIVER
    with _DRIVER_LOCK:
        if _DEFAULT_DRIVER is None:
            _DEFAULT_DRIVER = DirectCudaDriver()
        return _DEFAULT_DRIVER


def _build_metadata_namespace(raw: Mapping[str, Any]) -> SimpleNamespace:
    data = dict(raw)
    target = data.get("target")
    if isinstance(target, Mapping):
        data["target"] = SimpleNamespace(**target)
    if "cluster_dims" in data and isinstance(data["cluster_dims"], list):
        data["cluster_dims"] = tuple(int(v) for v in data["cluster_dims"])
    return SimpleNamespace(**data)


class DirectCudaLaunchSession:
    """Pre-allocated parameter buffer and CUlaunchConfig bound to one PreparedKernel."""

    def __init__(
        self,
        driver: DirectCudaDriver,
        func_handle: int,
        metadata: SimpleNamespace,
        params: Sequence[tuple[int, str]],
        arguments: Sequence[object],
        dynamic_indices: Sequence[int],
        global_scratch: Any,
    ) -> None:
        self._driver = driver
        self._func_handle = int(func_handle)
        self._num_ctas = max(1, int(getattr(metadata, "num_ctas", 1) or 1))
        cluster = tuple(int(v) for v in getattr(metadata, "cluster_dims", (1, 1, 1)))
        if len(cluster) != 3:
            cluster = (1, 1, 1)
        self._cluster_dims = cluster
        self._use_cluster = cluster[0] * cluster[1] * cluster[2] != 1

        dynamic_set = set(int(i) for i in dynamic_indices)
        slots: list[ctypes._SimpleCData] = []
        dynamic_updates: list[tuple[int, int, str]] = []
        for arg_index, ty in params:
            slot_idx = len(slots)
            slots.append(_make_slot(ty, arguments[arg_index]))
            if arg_index in dynamic_set:
                dynamic_updates.append((arg_index, slot_idx, ty))

        # Trailing compiler scratch arguments matching Triton's NVIDIA C launcher ABI.
        scratch_ptr = 0 if global_scratch is None else int(global_scratch.buffer.data_ptr())
        slots.append(ctypes.c_uint64(scratch_ptr))
        slots.append(ctypes.c_uint64(0))

        self._slots = slots
        self._dynamic_updates = tuple(dynamic_updates)
        self._param_ptrs = (ctypes.c_void_p * len(slots))(*(ctypes.addressof(s) for s in slots))

        attrs = (_CULaunchAttribute * 4)()
        num_attrs = 0
        if bool(getattr(metadata, "launch_pdl", False)):
            attrs[num_attrs].id = _CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
            attrs[num_attrs].value.i32 = 1
            num_attrs += 1
        if bool(getattr(metadata, "launch_cooperative_grid", False)):
            attrs[num_attrs].id = _CU_LAUNCH_ATTRIBUTE_COOPERATIVE
            attrs[num_attrs].value.i32 = 1
            num_attrs += 1
        if self._use_cluster:
            attrs[num_attrs].id = _CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
            attrs[num_attrs].value.cluster_dim[0] = cluster[0]
            attrs[num_attrs].value.cluster_dim[1] = cluster[1]
            attrs[num_attrs].value.cluster_dim[2] = cluster[2]
            num_attrs += 1
            attrs[num_attrs].id = _CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE
            attrs[num_attrs].value.i32 = _CU_CLUSTER_SCHEDULING_POLICY_SPREAD
            num_attrs += 1
        elif self._num_ctas != 1:
            attrs[num_attrs].id = _CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
            attrs[num_attrs].value.cluster_dim[0] = self._num_ctas
            attrs[num_attrs].value.cluster_dim[1] = 1
            attrs[num_attrs].value.cluster_dim[2] = 1
            num_attrs += 1
            attrs[num_attrs].id = _CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE
            attrs[num_attrs].value.i32 = _CU_CLUSTER_SCHEDULING_POLICY_SPREAD
            num_attrs += 1

        self._attrs = attrs
        num_warps = int(getattr(metadata, "num_warps", 4))
        shared = int(getattr(metadata, "shared", 0))
        target = getattr(metadata, "target", None)
        warp_size = getattr(target, "warp_size", 32)
        if not isinstance(warp_size, int) or warp_size not in (32, 64):
            raise RuntimeContractError(f"Unsupported cubin warp size: {warp_size!r}")
        self._config = _CULaunchConfig(
            gridDimX=1,
            gridDimY=1,
            gridDimZ=1,
            blockDimX=warp_size * num_warps,
            blockDimY=1,
            blockDimZ=1,
            sharedMemBytes=shared,
            hStream=0,
            attrs=attrs,
            numAttrs=num_attrs,
        )

    def launch(self, arguments: Sequence[object], grid: tuple[int, int, int], stream_ptr: int) -> None:
        gx, gy, gz = int(grid[0]), int(grid[1]), int(grid[2])
        if gx * gy * gz <= 0:
            return
        for arg_index, slot_idx, ty in self._dynamic_updates:
            _update_slot(self._slots[slot_idx], ty, arguments[arg_index])
        cfg = self._config
        if self._use_cluster:
            cx, cy, cz = self._cluster_dims
            cfg.gridDimX = gx * self._num_ctas * cx
            cfg.gridDimY = gy * cy
            cfg.gridDimZ = gz * cz
        else:
            cfg.gridDimX = gx * self._num_ctas
            cfg.gridDimY = gy
            cfg.gridDimZ = gz
        cfg.hStream = int(stream_ptr)
        self._driver.launch_ex(cfg, self._func_handle, self._param_ptrs)


class DirectCudaCompiledKernel:
    """PreparedKernel-compatible cubin handle backed directly by libcuda.so.1."""

    is_direct_cubin = True

    def __init__(
        self,
        *,
        cubin_bytes: bytes,
        cubin_sha256: str,
        metadata: Mapping[str, Any],
        params: Sequence[tuple[int, str]],
        pointer_alignments: Mapping[int, int],
        device_index: int = 0,
        driver: DirectCudaDriver | None = None,
    ) -> None:
        self._cubin_bytes = cubin_bytes
        self._cubin_sha256 = str(cubin_sha256)
        self.metadata = _build_metadata_namespace(metadata)
        self.name = str(getattr(self.metadata, "name", ""))
        self.params = tuple((int(idx), str(ty)) for idx, ty in params)
        self.pointer_alignments = {int(k): int(v) for k, v in pointer_alignments.items()}
        self._device_index = int(device_index)
        self._driver = driver
        self._loaded = False
        self.module = 0
        self.function = 0
        self.n_regs = 0
        self.n_spills = 0
        self.n_max_threads = 0

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        driver = self._driver if self._driver is not None else default_cuda_driver()
        self._driver = driver
        cluster = tuple(int(v) for v in getattr(self.metadata, "cluster_dims", (1, 1, 1)))
        cluster_size = cluster[0] * cluster[1] * cluster[2] if len(cluster) == 3 else 1
        num_ctas = int(getattr(self.metadata, "num_ctas", 1) or 1)
        cached = driver.load_binary(
            self._cubin_bytes,
            self.name,
            cubin_sha256=self._cubin_sha256,
            shared=int(getattr(self.metadata, "shared", 0)),
            device_index=self._device_index,
            non_portable_cluster=(num_ctas == 16 or cluster_size == 16),
        )
        self.module, self.function, self.n_regs, self.n_spills, self.n_max_threads = cached
        self._loaded = True

    @property
    def run(self) -> DirectCudaCompiledKernel:
        """Materialize CUmodule/CUfunction and resource counters (matches Triton CompiledKernel)."""
        self._ensure_loaded()
        return self

    def bind_session(
        self,
        arguments: Sequence[object],
        dynamic_indices: Sequence[int],
        global_scratch: Any,
    ) -> DirectCudaLaunchSession:
        self._ensure_loaded()
        assert self._driver is not None
        return DirectCudaLaunchSession(
            self._driver,
            self.function,
            self.metadata,
            self.params,
            arguments,
            dynamic_indices,
            global_scratch,
        )


__all__ = [
    "DirectCudaCompiledKernel",
    "DirectCudaDriver",
    "DirectCudaLaunchSession",
    "default_cuda_driver",
    "supports_direct_param_types",
]
