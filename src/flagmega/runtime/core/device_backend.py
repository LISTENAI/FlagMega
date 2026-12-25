# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""PyTorch accelerator namespaces and stream interoperability."""

import importlib
import os
import re
from contextlib import suppress

from flagmega.errors import RuntimeContractError

ACCELERATOR_TYPES = {"cuda", "npu", "gcu"}

_GCU_INT64_ENV = "TORCH_GCU_ENABLE_INT64_AND_UINT64"


def gcu_native_64bit_storage_disabled() -> bool:
    """Return whether torch_gcu's int64/uint64 storage narrowing is active.

    Mirrors torch_gcu's GetEnvBoolNoPrint parsing for the switch.  An unset
    variable means the FlagMega default (native storage) applies.
    """
    raw = os.environ.get(_GCU_INT64_ENV)
    if raw is None or raw == "true":
        return False
    if raw == "false":
        return True
    match = re.match(r"[ \t\n\v\f\r]*[+-]?\d+", raw)
    return match is None or int(match.group()) == 0


def require_gcu_native_64bit_storage() -> None:
    """Reject torch_gcu's narrowing mode, which truncates CPU->GCU int64 copies."""
    if gcu_native_64bit_storage_disabled():
        raise RuntimeContractError(
            "Enflame GCU runtime requires native 64-bit int64/uint64 storage, but "
            f"{_GCU_INT64_ENV} is disabled: torch_gcu narrows CPU->GCU int64/uint64 "
            "copies to four bytes. Unset the variable or set it to 1."
        )


def initialize_gcu_runtime(torch):
    """Import torch_gcu and apply the GCU process defaults.

    torch_gcu registers the ``gcu`` device namespace and its torch.load
    serialization hooks, and must observe the int64 default before import.
    The runtime HAL prepares the process environment when an artifact loads,
    but CLI input deserialization and profile capture address GCU devices
    earlier. Returns ``torch.gcu`` when the extension registered it.
    """
    os.environ.setdefault(_GCU_INT64_ENV, "1")
    require_gcu_native_64bit_storage()
    importlib.import_module("torch_gcu")
    # Device registration alone is enough for map_location="gcu:N";
    # minimal torch_gcu stubs may omit the transfer shim.
    with suppress(ImportError):
        importlib.import_module("torch_gcu.transfer_to_gcu")
    return getattr(torch, "gcu", None)


def _device_kind(device):
    kind = getattr(device, "type", None)
    if kind is None:
        kind = "cuda" if device is None else str(device).partition(":")[0]
    return kind


def prepare_device_io(torch, device):
    """Import the accelerator extension before ``device`` is used for I/O.

    ``torch.device("npu"/"gcu")`` and ``torch.load(map_location=...)`` require
    the extension to register its device type first.
    """
    kind = _device_kind(device)
    if kind == "npu" and not hasattr(torch, "npu"):
        importlib.import_module("torch_npu")
    elif kind == "gcu":
        if hasattr(torch, "gcu"):
            os.environ.setdefault(_GCU_INT64_ENV, "1")
            require_gcu_native_64bit_storage()
        else:
            initialize_gcu_runtime(torch)


def device_namespace(torch, device):
    """Return the accelerator API, or None for a host device."""
    kind = _device_kind(device)
    prepare_device_io(torch, kind)
    return getattr(torch, kind) if kind in ACCELERATOR_TYPES else None


def stream_pointer(stream):
    for name in ("cuda_stream", "npu_stream", "gcu_stream"):
        if hasattr(stream, name):
            return getattr(stream, name)
    return stream


def stream_handle(stream):
    return int(stream_pointer(stream))


def torch_stream(namespace, device, stream):
    """Resolve a prepared launch's raw stream handle for PyTorch event timing."""
    args = () if device is None else (device,)
    if stream is None:
        return namespace.current_stream(*args)
    if hasattr(stream, "record_event"):
        return stream
    pointer = stream_handle(stream)
    current = namespace.current_stream(*args)
    if stream_handle(current) == pointer:
        return current
    external = getattr(namespace, "ExternalStream", None)
    if external is not None:
        return external(pointer) if device is None else external(pointer, device=device)
    default = namespace.default_stream(*args)
    if stream_handle(default) == pointer:
        return default
    raise RuntimeContractError(
        "This PyTorch backend cannot wrap an external stream handle. "
        "Pass the PyTorch stream object or select it as the current stream."
    )


def device_graph_cls(torch, device):
    namespace = device_namespace(torch, device)
    kind = str(device).partition(":")[0]
    name = {"npu": "NPUGraph", "gcu": "GCUGraph"}.get(kind, "CUDAGraph")
    return getattr(namespace, name, None)


def device_graph_ctx(torch, device):
    return getattr(device_namespace(torch, device), "graph", None)


def make_event(torch, device, *, enable_timing=False):
    return device_namespace(torch, device).Event(enable_timing=enable_timing)


def make_stream(torch, device):
    namespace = device_namespace(torch, device)
    if namespace is None:
        raise RuntimeContractError(f"Device {device!r} does not provide streams.")
    return namespace.Stream(device=device)


def synchronize_device(torch, device):
    namespace = device_namespace(torch, device)
    if namespace is not None:
        namespace.synchronize(device)


def is_capturing(torch, device):
    namespace = device_namespace(torch, device)
    check = getattr(namespace, "is_current_stream_capturing", None)
    if check is None:
        return False
    with namespace.device(device):
        return check()
