# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SpacemiT K3 native shared-library call-graph execution over standard rdata."""

from __future__ import annotations

import ctypes
from pathlib import Path

from flagmega.artifacts.manifest import resolve_artifact_path
from flagmega.errors import ArtifactError, RuntimeContractError
from flagmega.runtime.programs.call_graph_runtime import BaseCallGraphRuntime

_SHARED_POOL_REQUEST = (1 << 64) - 1
_EXPECTED_ABI_VERSION = 1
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

    def launch(self, pointers: tuple[ctypes.c_void_p, ...], context: _LaunchContext, dim_tokens: int) -> None:
        arg_array = (ctypes.c_void_p * len(pointers))(*pointers) if pointers else None
        status = int(self._launch(arg_array, ctypes.byref(context), int(dim_tokens)))
        if status != 0:
            raise RuntimeContractError(
                f"SpacemiT K3 native launch failed with status {status} at operator {context.ordinal}."
            )


def _tensor_pointer(value: object) -> int:
    pointer = getattr(value, "data_ptr", None)
    if pointer is None:
        raise RuntimeContractError(
            f"SpacemiT K3 launch argument must be a CPU tensor; got {type(value).__name__}."
        )
    return int(pointer())


class SpacemitK3CallGraphRuntime(BaseCallGraphRuntime):
    """Execute a generated SpacemiT K3 C++ package over mmap'd standard rdata."""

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

    def _build_launch_context(self) -> _LaunchContext:
        rdata_base = 0
        rdata_nbytes = 0
        for pool in self.runtime_binding["pools"]:
            if str(pool["storage"]) == "rdata":
                tensor = self._pool_values[str(pool["name"])]
                rdata_base = int(tensor.data_ptr())
                rdata_nbytes = int(tensor.numel() * tensor.element_size())
                break

        def _resolve(_user, offset: int) -> int:
            if offset == _SHARED_POOL_REQUEST:
                return 0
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
        pointers: list[ctypes.c_void_p] = []
        keepalive: list[object] = []
        for descriptor, value in zip(self.external_arguments, external_arguments, strict=True):
            if descriptor.get("runtime_value_kind") == "scalar":
                scalar_dtype = str(descriptor["scalar_dtype"])
                ctype = _SCALAR_CTYPES.get(scalar_dtype)
                if ctype is None:
                    raise ArtifactError(f"Unsupported SpacemiT K3 scalar dtype {scalar_dtype!r}.")
                cell = ctype(value)
                keepalive.append(cell)
                pointers.append(ctypes.c_void_p(ctypes.addressof(cell)))
            else:
                pointers.append(ctypes.c_void_p(_tensor_pointer(value)))
        for pool in self.runtime_binding["pools"]:
            tensor = self._pool_values[str(pool["name"])]
            pointers.append(ctypes.c_void_p(_tensor_pointer(tensor)))
        if "tokens" in dims:
            dim_tokens = int(dims["tokens"])
        elif self._runtime_dim_names:
            dim_tokens = int(dims[next(iter(self._runtime_dim_names))])
        else:
            dim_tokens = 1
        context = self._launch_context
        if context is None:
            context = self._build_launch_context()
        self._k3_library().launch(tuple(pointers), context, dim_tokens)

    def _release_backend(self) -> None:
        self._library_handle = None
        self._resolve_cb = None
        self._launch_context = None
        self._k3_resource_report = None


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
