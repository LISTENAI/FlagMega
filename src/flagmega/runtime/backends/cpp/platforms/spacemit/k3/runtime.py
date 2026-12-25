# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SpacemiT K3 native shared-library call-graph execution over standard rdata."""

from __future__ import annotations

import ctypes
import mmap
import os
import sys
import weakref
from contextlib import suppress
from pathlib import Path

from flagmega.artifacts.manifest import resolve_artifact_path
from flagmega.errors import ArtifactError, RuntimeContractError
from flagmega.runtime.programs.call_graph_runtime import BaseCallGraphRuntime

_SHARED_POOL_REQUEST = (1 << 64) - 1
_EXPECTED_ABI_VERSION = 1
_MADV_HUGEPAGE = 14
_MADV_COLLAPSE = 25
_PROT_READ_WRITE = 0x3
_MAP_PRIVATE_ANON = 0x22
_MAP_FAILED = ctypes.c_void_p(-1).value
_HUGE_PAGE_MIN_BYTES = 2 * 1024 * 1024
_READONLY_CHUNK_BYTES = 64 * 1024 * 1024
_PYBUF_WRITE = 0x200
_SHARED_POOL_PTR: int = 0
_SHARED_POOL_OWNER: object | None = None
_LIBC: ctypes.CDLL | None = None
_RESOLVE_CALLBACK = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64)
_SCALAR_CTYPES = {
    "bool": ctypes.c_bool,
    "int32": ctypes.c_int32,
    "int64": ctypes.c_int64,
    "uint8": ctypes.c_uint8,
    "float32": ctypes.c_float,
    "float64": ctypes.c_double,
}


class _LaunchContext(ctypes.Structure):
    _fields_ = [
        ("user", ctypes.c_void_p),
        ("resolve", _RESOLVE_CALLBACK),
        ("spans", ctypes.c_void_p),
        ("ordinal", ctypes.c_size_t),
    ]


class _SpacemitK3Library:
    """Bind and validate a generated SpacemiT K3 native shared library."""

    def __init__(self, path: Path, *, expected_arguments: int) -> None:
        self.path = path
        try:
            library = ctypes.CDLL(str(path))
        except OSError as error:
            raise ArtifactError(f"Failed to load SpacemiT K3 library {path}: {error}") from error
        try:
            abi_fn = library.flagmega_abi_version
            count_fn = library.flagmega_argument_count
            launch_fn = library.flagmega_k3_launch
        except AttributeError as error:
            raise ArtifactError(f"SpacemiT K3 library {path} is missing a required entry symbol: {error}") from error
        abi_fn.argtypes = []
        abi_fn.restype = ctypes.c_int
        count_fn.argtypes = []
        count_fn.restype = ctypes.c_int
        launch_fn.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(_LaunchContext), ctypes.c_int]
        launch_fn.restype = ctypes.c_int

        abi_version = int(abi_fn())
        if abi_version != _EXPECTED_ABI_VERSION:
            raise ArtifactError(
                f"SpacemiT K3 library {path} reports ABI version {abi_version}, expected {_EXPECTED_ABI_VERSION}."
            )
        argument_count = int(count_fn())
        if argument_count != expected_arguments:
            raise ArtifactError(
                f"SpacemiT K3 library {path} expects {argument_count} arguments, "
                f"but runtime binding declares {expected_arguments}."
            )
        self._library = library
        self._launch = launch_fn
        self.abi_version = abi_version
        self.argument_count = argument_count
        self._register_shared_pool(library)

    @staticmethod
    def _register_shared_pool(library: ctypes.CDLL) -> None:
        global _SHARED_POOL_PTR, _SHARED_POOL_OWNER
        if _SHARED_POOL_PTR:
            return
        pool_fn = getattr(library, "flagmega_k3_shared_pool", None)
        if pool_fn is None:
            return
        pool_fn.argtypes = []
        pool_fn.restype = ctypes.c_void_p
        ptr = pool_fn()
        if ptr:
            _SHARED_POOL_PTR = int(ptr)
            # Keep the owning shared library alive for the lifetime of the shared pool pointer.
            _SHARED_POOL_OWNER = library

    def launch(self, pointers: tuple[ctypes.c_void_p, ...], context: _LaunchContext, dim_tokens: int) -> None:
        arg_array = (ctypes.c_void_p * len(pointers))(*pointers) if pointers else None
        self.launch_raw(arg_array, context, dim_tokens)

    def launch_raw(self, arg_array, context: _LaunchContext, dim_tokens: int) -> None:
        status = int(self._launch(arg_array, ctypes.byref(context), int(dim_tokens)))
        if status != 0:
            raise RuntimeContractError(
                f"SpacemiT K3 native launch failed with status {status} at operator {context.ordinal}."
            )


def _linux_libc() -> ctypes.CDLL | None:
    global _LIBC
    if sys.platform != "linux":
        return None
    if _LIBC is None:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        libc.mmap.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_longlong,
        ]
        libc.mmap.restype = ctypes.c_void_p
        libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        libc.munmap.restype = ctypes.c_int
        libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        libc.madvise.restype = ctypes.c_int
        libc.pread.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_longlong]
        libc.pread.restype = ctypes.c_ssize_t
        _LIBC = libc
    return _LIBC


def _advise_huge_pages(address: int, nbytes: int, *, collapse: bool = False) -> None:
    if sys.platform != "linux" or not address or nbytes < _HUGE_PAGE_MIN_BYTES:
        return
    try:
        libc = _linux_libc()
        if libc is None:
            return
        page_size = mmap.PAGESIZE
        aligned_start = address & ~(page_size - 1)
        aligned_end = (address + nbytes + page_size - 1) & ~(page_size - 1)
        aligned_len = aligned_end - aligned_start
        libc.madvise(ctypes.c_void_p(aligned_start), ctypes.c_size_t(aligned_len), _MADV_HUGEPAGE)
        if collapse:
            libc.madvise(ctypes.c_void_p(aligned_start), ctypes.c_size_t(aligned_len), _MADV_COLLAPSE)
    except (OSError, AttributeError):
        return


def _munmap_region(address: int, nbytes: int) -> None:
    try:
        libc = _linux_libc()
        if libc is not None and address and nbytes:
            libc.munmap(ctypes.c_void_p(address), ctypes.c_size_t(nbytes))
    except (OSError, AttributeError):
        return


def _load_anon_hugepage_readonly(torch, path: Path, *, offset: int, nbytes: int):
    """Stream rdata into a 2 MiB-aligned anonymous THP mapping and evict file page cache."""
    libc = _linux_libc()
    if libc is None:
        return None
    extra = nbytes + _HUGE_PAGE_MIN_BYTES
    raw = libc.mmap(None, ctypes.c_size_t(extra), _PROT_READ_WRITE, _MAP_PRIVATE_ANON, -1, 0)
    if raw is None or raw == _MAP_FAILED:
        return None
    aligned = (int(raw) + _HUGE_PAGE_MIN_BYTES - 1) & ~(_HUGE_PAGE_MIN_BYTES - 1)
    head = aligned - int(raw)
    if head:
        libc.munmap(ctypes.c_void_p(int(raw)), ctypes.c_size_t(head))
    tail = extra - head - nbytes
    if tail:
        libc.munmap(ctypes.c_void_p(aligned + nbytes), ctypes.c_size_t(tail))
    libc.madvise(ctypes.c_void_p(aligned), ctypes.c_size_t(nbytes), _MADV_HUGEPAGE)

    fd = os.open(path, os.O_RDONLY)
    has_fadvise = hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")

    def _read_chunk(pos: int) -> None:
        chunk = min(_READONLY_CHUNK_BYTES, nbytes - pos)
        done = 0
        while done < chunk:
            read_n = int(libc.pread(
                fd,
                ctypes.c_void_p(aligned + pos + done),
                ctypes.c_size_t(chunk - done),
                ctypes.c_longlong(offset + pos + done),
            ))
            if read_n < 0:
                err = ctypes.get_errno()
                if err == 4:  # EINTR
                    continue
                raise OSError(err, os.strerror(err))
            if read_n == 0:
                raise ArtifactError(f"Short read while loading SpacemiT K3 rdata image {path}.")
            done += read_n
        if has_fadvise:
            with suppress(OSError):
                os.posix_fadvise(fd, offset + pos, chunk, os.POSIX_FADV_DONTNEED)

    try:
        if has_fadvise:
            with suppress(OSError):
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        for pos in range(0, nbytes, _READONLY_CHUNK_BYTES):
            _read_chunk(pos)
    except BaseException:
        _munmap_region(aligned, nbytes)
        raise
    finally:
        os.close(fd)

    memview_fn = ctypes.pythonapi.PyMemoryView_FromMemory
    memview_fn.argtypes = [ctypes.c_void_p, ctypes.c_ssize_t, ctypes.c_int]
    memview_fn.restype = ctypes.py_object
    view = memview_fn(ctypes.c_void_p(aligned), ctypes.c_ssize_t(nbytes), _PYBUF_WRITE)
    tensor = torch.frombuffer(view, dtype=torch.uint8)
    weakref.finalize(tensor, _munmap_region, aligned, nbytes)
    return tensor


def _tensor_pointer(value: object) -> int:
    pointer = getattr(value, "data_ptr", None)
    if pointer is None:
        raise RuntimeContractError(
            f"SpacemiT K3 launch argument must be a CPU tensor; got {type(value).__name__}."
        )
    return int(pointer())


class SpacemitK3CallGraphRuntime(BaseCallGraphRuntime):
    """Execute a generated SpacemiT K3 C++ package over mmap'd standard rdata."""

    prefers_stable_token_buffers: bool = True

    def __init__(
        self,
        artifact,
        manifest,
        ir_module,
        kernel=None,
        *,
        hal=None,
        package_descriptor=None,
        trust_verified=False,
    ) -> None:
        if kernel is not None:
            raise ArtifactError("A SpacemiT K3 C++ package has no JIT kernel object; the loader must pass None.")
        super().__init__(
            artifact,
            manifest,
            ir_module,
            hal=hal,
            package_descriptor=package_descriptor,
            trust_verified=trust_verified,
        )
        self._library_handle: _SpacemitK3Library | None = None
        self._resolve_cb = None
        self._launch_context: _LaunchContext | None = None
        self._k3_resource_report: dict[str, object] | None = None
        self._hugepage_advised: set[tuple[int, int]] = set()
        self._arg_buffer = None
        self._pool_count: int = 0

    def _k3_library(self) -> _SpacemitK3Library:
        library = self._library_handle
        if library is None:
            name = self.codegen.get("library")
            if not isinstance(name, str) or not name:
                raise ArtifactError("SpacemiT K3 artifact codegen descriptor names no built library.")
            admission = self.codegen.get("launch_admission")
            if admission != "native-k3/v1":
                raise ArtifactError(f"Unsupported SpacemiT K3 launch admission {admission!r}.")
            library = _SpacemitK3Library(
                resolve_artifact_path(Path(self.artifact), name),
                expected_arguments=len(self.runtime_binding["signature"]),
            )
            self._library_handle = library
        return library

    def _map_readonly_file(self, torch, path: Path, *, offset: int, nbytes: int, device, **kwargs):
        if (
            sys.platform == "linux"
            and torch.device(device).type == "cpu"
            and nbytes >= _HUGE_PAGE_MIN_BYTES
            and os.environ.get("FLAGMEGA_K3_MMAP_RDATA") != "1"
        ):
            anon = _load_anon_hugepage_readonly(torch, path, offset=offset, nbytes=nbytes)
            if anon is not None:
                return anon
        return super()._map_readonly_file(torch, path, offset=offset, nbytes=nbytes, device=device, **kwargs)

    def _advise_tensor_huge_pages(self, value: object, *, collapse: bool = False) -> None:
        pointer = getattr(value, "data_ptr", None)
        numel = getattr(value, "numel", None)
        elem_size = getattr(value, "element_size", None)
        if pointer is None or numel is None or elem_size is None:
            return
        nbytes = int(numel()) * int(elem_size())
        if nbytes < _HUGE_PAGE_MIN_BYTES:
            return
        address = int(pointer())
        key = (address, nbytes)
        if key not in self._hugepage_advised:
            _advise_huge_pages(address, nbytes, collapse=collapse)
            self._hugepage_advised.add(key)

    def _build_launch_context(self) -> _LaunchContext:
        rdata_base = 0
        rdata_nbytes = 0
        for pool in self.runtime_binding["pools"]:
            tensor = self._pool_values[str(pool["name"])]
            is_rdata = str(pool["storage"]) == "rdata"
            self._advise_tensor_huge_pages(tensor, collapse=not is_rdata)
            if is_rdata:
                rdata_base = int(tensor.data_ptr())
                rdata_nbytes = int(tensor.numel() * tensor.element_size())

        def _resolve(_user, offset: int) -> int:
            if offset == _SHARED_POOL_REQUEST:
                return _SHARED_POOL_PTR
            if offset >= rdata_nbytes:
                return 0
            return rdata_base + offset

        callback = _RESOLVE_CALLBACK(_resolve)
        context = _LaunchContext(None, callback, None, 0)
        self._resolve_cb = callback
        self._launch_context = context
        return context

    def _prepare_backend(self, external_arguments: tuple[object, ...]) -> None:
        self._require_loaded()
        self._validate_external_arguments(external_arguments)
        library = self._k3_library()
        self._build_launch_context()
        for value in external_arguments:
            self._advise_tensor_huge_pages(value, collapse=True)
        pools = self.runtime_binding["pools"]
        total_args = len(self.external_arguments) + len(pools)
        self._arg_buffer = (ctypes.c_void_p * total_args)() if total_args else None
        self._pool_count = len(pools)
        if self._arg_buffer is not None:
            pool_offset = len(self.external_arguments)
            for idx, pool in enumerate(pools):
                tensor = self._pool_values[str(pool["name"])]
                self._arg_buffer[pool_offset + idx] = _tensor_pointer(tensor)
        self._k3_resource_report = {
            "target": str(self.manifest.get("target") or ""),
            "device": self._device,
            "library": str(self.codegen.get("library") or ""),
            "abi_version": library.abi_version,
            "arguments": library.argument_count,
        }
        self._prepared = ()
        self.prepare_count += 1
        self._mark_prepared()

    def _can_capture_backend(self) -> bool:
        return False

    @property
    def resource_report(self):
        return self._k3_resource_report

    def _launch_external(self, external_arguments, *, stream=None, capture_graph=True) -> None:
        del stream, capture_graph
        self._launch_prepared(external_arguments)

    def _launch_external_eager(self, external_arguments, *, stream=None) -> None:
        del stream
        self._launch_prepared(external_arguments)

    def _launch_prepared(
        self,
        external_arguments: tuple[object, ...],
        *,
        stream=None,
        dynamic_descriptors=(),
        runtime_dims=None,
    ) -> None:
        del stream, dynamic_descriptors, runtime_dims
        self._require_prepared()
        dims = self._validate_external_arguments(external_arguments)
        arg_buffer = self._arg_buffer
        keepalive: list[object] = []
        if arg_buffer is not None:
            for idx, (descriptor, value) in enumerate(zip(self.external_arguments, external_arguments, strict=True)):
                if descriptor.get("runtime_value_kind") == "scalar":
                    scalar_dtype = str(descriptor["scalar_dtype"])
                    ctype = _SCALAR_CTYPES.get(scalar_dtype)
                    if ctype is None:
                        raise ArtifactError(f"Unsupported SpacemiT K3 scalar dtype {scalar_dtype!r}.")
                    cell = ctype(value)
                    keepalive.append(cell)
                    arg_buffer[idx] = ctypes.addressof(cell)
                else:
                    arg_buffer[idx] = _tensor_pointer(value)
        if "tokens" in dims:
            dim_tokens = int(dims["tokens"])
        elif self._runtime_dim_names:
            dim_tokens = int(dims[next(iter(self._runtime_dim_names))])
        else:
            dim_tokens = 1
        context = self._launch_context
        if context is None:
            context = self._build_launch_context()
        self._k3_library().launch_raw(arg_buffer, context, dim_tokens)

    def _release_backend(self) -> None:
        self._library_handle = None
        self._resolve_cb = None
        self._launch_context = None
        self._k3_resource_report = None
        self._hugepage_advised.clear()
        self._arg_buffer = None
        self._pool_count = 0


def create_spacemit_k3_runtime(
    artifact,
    manifest,
    ir_module,
    kernel=None,
    *,
    hal=None,
    package_descriptor=None,
    trust_verified=False,
):
    from flagmega.runtime.entries.entry_selection import entry_interface

    interface = entry_interface(ir_module)
    adapter = SpacemitK3CallGraphRuntime if interface is None else _K3_ADAPTERS.get(interface)
    if adapter is None:
        name = interface.__name__.removesuffix("Entry")
        adapter = type(f"GeneratedSpacemitK3{name}Module", (interface, SpacemitK3CallGraphRuntime), {})
        _K3_ADAPTERS[interface] = adapter
    options = {"hal": hal, "package_descriptor": package_descriptor}
    if trust_verified:
        options["trust_verified"] = True
    return adapter(artifact, manifest, ir_module, kernel, **options)


_K3_ADAPTERS: dict[type, type] = {}
