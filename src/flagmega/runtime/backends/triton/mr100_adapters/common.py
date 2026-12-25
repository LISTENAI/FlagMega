# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Shared CUDA buffer, contract validation, and launch-preamble helpers for MR100 adapters."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from flagmega.runtime.backends.triton.mr100_adapters.bindings import PREFILL_HASH

_EXPECTED_SCHEMA = "flagmega.kernel-programs/v6-structured"
_EXPECTED_PLATFORM = "iluvatar-mr100"
_EXPECTED_DEVICE_PREFIX = "Iluvatar MR-V100"
_EXPECTED_KERNEL_COUNT = 3049
_EXPECTED_SEMANTIC_HASH = PREFILL_HASH

_PREFILL_TOKENS = 2048
_NUM_LAYERS = 30
_NUM_LINEAR_LAYERS = 30
_LINEAR_OFFSET_STEP = 4
_RDATA_OFFSET_SLOT = 1
_WS_OFFSET_SLOT = 3
_U64_LIMIT = 1 << 64

_STATE0_ROOT = 1
_STATE1_ROOT = 2
_KV_ROOT = 3
_SEQ_ROOT = 6
_BT_ROOT = 7
_LOGITS_ROOT = 15
_RDATA_ROOT = 18
_WS_ROOT = 19
_OFFSETS_ROOT = 21
_TOKENS_ROOT = 22

_EXPECTED_SIG_NAMES = {
    1: "gdn_state_0",
    2: "gdn_state_1",
    18: "rdata",
    19: "workspace",
    21: "_flagmega_function_offsets",
    22: "dim_tokens",
}
_QSA_EXPECTED_SIG_NAMES = {
    3: "paged_state_0",
    4: "paged_state_1",
    5: "paged_state_2",
    6: "paged_state_3",
    7: "paged_state_4",
    8: "qsa_index_state_0",
    9: "qsa_index_state_1",
    10: "qsa_index_state_2",
    11: "qsa_index_state_3",
    12: "qsa_index_state_4",
    18: "rdata",
    19: "workspace",
    20: "qsa_rank_workspace",
    21: "_flagmega_function_offsets",
    22: "dim_tokens",
}
_GEMV_EXPECTED_SIG_NAMES = {
    0: "input_ids",
    1: "gdn_state_0",
    2: "gdn_state_1",
    15: "logits",
    16: "next_token",
    18: "rdata",
    19: "workspace",
    21: "_flagmega_function_offsets",
}

_LINEAR_POINTER_BINDINGS = (
    (0, _STATE0_ROOT, "bfloat16"),
    (1, _STATE1_ROOT, "float32"),
)
_LINEAR_ARG_BINDINGS = (
    (3, _OFFSETS_ROOT),
    (4, _RDATA_ROOT),
    (5, _WS_ROOT),
)
_LINEAR_BOUND_SOURCES = tuple((p, s) for p, s, _ in _LINEAR_POINTER_BINDINGS) + _LINEAR_ARG_BINDINGS

_QSA_NUM_LAYERS = 10
_NUM_Q_HEADS = 16
_NUM_KV_HEADS = 2
_HEAD_DIM = 256
_BLOCK_SIZE = 256
_NUM_SLOTS = 2051
_KV_BLOCK_ELEMS = _QSA_NUM_LAYERS * 2 * _BLOCK_SIZE * _NUM_KV_HEADS * _HEAD_DIM
_KV_BLOCK_BYTES = _KV_BLOCK_ELEMS * 2
_MAX_PHYS_BLOCKS = 1 << 23
_CALL_OFFSET_BASE = 150
_CALL_OFFSET_STEP = 2
_WS_BASE_OFF = 49408

_QSA_POINTER_BINDINGS = (
    (0, _KV_ROOT, "bfloat16"),
    (1, 4, "int32"),
    (2, 5, "int32"),
    (3, _SEQ_ROOT, "int64"),
    (4, _BT_ROOT, "int32"),
    (6, 8, "bfloat16"),
    (7, 9, "int32"),
    (8, 10, "int32"),
    (9, 11, "int64"),
    (10, 12, "int32"),
    (12, 20, "uint8"),
)
_QSA_ARG_BINDINGS = ((13, _TOKENS_ROOT), (14, 21), (15, 18), (16, _WS_ROOT))
_QSA_BOUND_ARG_SOURCES = tuple((pos, src) for pos, src, _ in _QSA_POINTER_BINDINGS) + _QSA_ARG_BINDINGS

_DTYPE_ALIASES = {
    "torch.float32": "float32",
    "float32": "float32",
    "fp32": "float32",
    "<f4": "float32",
    "=f4": "float32",
    "torch.bfloat16": "bfloat16",
    "bfloat16": "bfloat16",
    "bf16": "bfloat16",
    "torch.int64": "int64",
    "int64": "int64",
    "i64": "int64",
    "<i8": "int64",
    "=i8": "int64",
    "torch.int32": "int32",
    "int32": "int32",
    "i32": "int32",
    "<i4": "int32",
    "=i4": "int32",
    "torch.uint8": "uint8",
    "uint8": "uint8",
    "u8": "uint8",
    "|u1": "uint8",
    "torch.int8": "int8",
    "int8": "int8",
    "i8": "int8",
    "|i1": "int8",
}
_RAW_POOL_DTYPES = frozenset({"uint8", "int8", "bfloat16", "float32", "int32", "int64"})
_WRAPPER_ATTRS = ("base", "tensor", "buffer", "device_tensor", "data", "_tensor", "_buffer", "_device_tensor")


@dataclass(frozen=True)
class _CudaBuffer:
    ptr: int
    nbytes: int
    dtype: str
    device: object
    keepalive: object


class _CompositeAdapter:
    def __init__(self, base: object, extra: object) -> None:
        self._base = base
        self.gdn_adapter = extra

    def __getattr__(self, name: str):
        return getattr(self._base, name)

    def wrap(self, index: int, entry: object) -> object:
        return self.gdn_adapter.wrap(index, self._base.wrap(index, entry))


def _is_int(v: object) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _as_int_scalar(v: object, torch) -> int | None:
    if isinstance(v, (bool, torch.Tensor)):
        return None
    if isinstance(v, int):
        return v
    fn = getattr(v, "__index__", None)
    if callable(fn):
        try:
            res = fn()
            return res if _is_int(res) else None
        except Exception:
            return None
    return None


def _in_bounds(off: int, sz: int, lim: int, align: int) -> bool:
    return off >= 0 and sz > 0 and off + sz <= lim and (align <= 1 or off % align == 0)


def _norm_dtype(dt: object) -> str | None:
    if dt is None:
        return None
    for k in (getattr(dt, "name", None), str(dt)):
        if isinstance(k, str) and k in _DTYPE_ALIASES:
            return _DTYPE_ALIASES[k]
    return None


def _resolve_device(torch, dev):
    try:
        d = torch.device(dev)
    except Exception:
        return None
    if d.type != "cuda" or not torch.cuda.is_available():
        return None
    return torch.device("cuda", torch.cuda.current_device()) if d.index is None else d


def _resolve_stream(torch, dev, stream) -> int | None:
    if stream is None:
        return int(torch.cuda.current_stream(dev).cuda_stream)
    cs = getattr(stream, "cuda_stream", None)
    if cs is not None:
        sdev = getattr(stream, "device", None)
        if sdev is not None and _resolve_device(torch, sdev) != dev:
            return None
        h = int(cs)
        return h if h >= 0 else None
    return stream if _is_int(stream) and stream >= 0 else None


def _read_ptr(obj: object) -> int | None:
    attr = getattr(obj, "data_ptr", None)
    if callable(attr):
        try:
            v = attr()
            return v if _is_int(v) else None
        except Exception:
            return None
    if _is_int(attr):
        return attr
    iface = getattr(obj, "__cuda_array_interface__", None)
    data = iface.get("data") if isinstance(iface, Mapping) else None
    return data[0] if isinstance(data, tuple) and data and _is_int(data[0]) else None


def _is_contig(obj: object) -> bool | None:
    attr = getattr(obj, "is_contiguous", None)
    if callable(attr):
        return bool(attr())
    if isinstance(attr, bool):
        return attr
    iface = getattr(obj, "__cuda_array_interface__", None)
    return (iface.get("strides") is None) if isinstance(iface, Mapping) else None


def _extract_wrapper_buffer(obj: object, inner: _CudaBuffer, torch, dev) -> _CudaBuffer | None:
    odev = getattr(obj, "device", None)
    if (odev is not None and _resolve_device(torch, odev) != dev) or _is_contig(obj) is False:
        return None
    off = getattr(obj, "byte_offset", getattr(obj, "offset", None))
    if off is not None and (not _is_int(off) or off < 0):
        return None
    optr = _read_ptr(obj)
    if optr is not None:
        delta = optr - inner.ptr
        if optr <= 0 or delta < 0 or delta >= inner.nbytes or (off is not None and delta != off):
            return None
        ptr = optr
    else:
        delta = off or 0
        if delta >= inner.nbytes:
            return None
        ptr = inner.ptr + delta
    avail = inner.nbytes - delta
    raw_nb = getattr(obj, "nbytes", None)
    if raw_nb is not None and (not _is_int(raw_nb) or raw_nb <= 0 or raw_nb > avail):
        return None
    odt = getattr(obj, "dtype", None)
    dt = _norm_dtype(odt) if odt is not None else inner.dtype
    return _CudaBuffer(ptr, raw_nb or avail, dt, dev, (obj, inner.keepalive)) if dt else None


def _extract_cuda_buffer(obj: object, torch, dev, *, _depth: int = 0) -> _CudaBuffer | None:
    if obj is None or _depth > 4:
        return None
    if isinstance(obj, torch.Tensor):
        if not obj.is_cuda or not obj.is_contiguous() or obj.device != dev:
            return None
        dt = _norm_dtype(obj.dtype)
        ptr = int(obj.data_ptr())
        nb = int(obj.numel()) * int(obj.element_size())
        return _CudaBuffer(ptr, nb, dt, dev, obj) if (dt and ptr > 0 and nb > 0) else None
    for attr in _WRAPPER_ATTRS:
        inner_obj = getattr(obj, attr, None)
        if inner_obj is None or inner_obj is obj:
            continue
        inner = _extract_cuda_buffer(inner_obj, torch, dev, _depth=_depth + 1)
        if inner is not None:
            return _extract_wrapper_buffer(obj, inner, torch, dev)
    ptr, odev = _read_ptr(obj), getattr(obj, "device", None)
    if (
        ptr is None
        or ptr <= 0
        or odev is None
        or _resolve_device(torch, odev) != dev
        or getattr(obj, "is_cuda", True) is not True
        or _is_contig(obj) is not True
    ):
        return None
    iface = getattr(obj, "__cuda_array_interface__", None)
    dt = _norm_dtype(getattr(obj, "dtype", None) or (iface.get("typestr") if isinstance(iface, Mapping) else None))
    nb = getattr(obj, "nbytes", None)
    if not _is_int(nb):
        nf, ef = getattr(obj, "numel", None), getattr(obj, "element_size", None)
        nb = int(nf()) * int(ef()) if (callable(nf) and callable(ef)) else None
    return _CudaBuffer(ptr, nb, dt, dev, obj) if (dt and _is_int(nb) and nb > 0) else None


def _read_shape(obj: object) -> tuple[int, ...] | None:
    shape = getattr(obj, "shape", None)
    if (
        isinstance(shape, Sequence)
        and not isinstance(shape, (str, bytes))
        and all(_is_int(d) and d >= 0 for d in shape)
    ):
        return tuple(shape)
    return None


def _check_seq_lens(b: _CudaBuffer, raw: object) -> bool:
    if b.dtype != "int64" or b.ptr % 8 != 0 or b.nbytes != 8:
        return False
    shape = _read_shape(raw)
    return shape is None or (len(shape) <= 2 and all(d == 1 for d in shape))


def _check_offsets(b: _CudaBuffer, entries: int) -> bool:
    return b.dtype == "int64" and b.ptr % 8 == 0 and b.nbytes >= entries * 8


def _ranges_overlap(a0: int, a_bytes: int, b0: int, b_bytes: int) -> bool:
    a1 = a0 + a_bytes
    b1 = b0 + b_bytes
    if a1 < a0 or b1 < b0 or a1 >= _U64_LIMIT or b1 >= _U64_LIMIT:
        return True
    return a0 < b1 and b0 < a1


def _valid_grid(grid: object, expected: tuple[int, int, int]) -> bool:
    return (
        isinstance(grid, Sequence)
        and not isinstance(grid, (str, bytes))
        and len(grid) == 3
        and all(_is_int(v) for v in grid)
        and tuple(grid) == expected
    )


def validate_runtime_header(
    runtime,
    specs: Sequence[object],
    torch,
    dev,
    *,
    expected_kernels: int,
    expected_hash: str,
    check_dag: bool = True,
) -> tuple[Mapping[str, object] | None, str | None]:
    """Validate runtime mode, manifest, device, schema, kernel count, and semantic hash."""
    blocked = ("_frozen_native", "_diagnostic_resources", "_expert_bank")
    if check_dag:
        blocked = (*blocked, "_program_dag")
    if any(getattr(runtime, a, None) is not None for a in blocked):
        return None, "incompatible_runtime_mode"
    if getattr(runtime, "_needs_device_dptr", False):
        return None, "distributed_not_supported"
    manifest, cg = getattr(runtime, "manifest", None), getattr(runtime, "codegen", None)
    if not isinstance(manifest, Mapping) or not isinstance(cg, Mapping) or manifest.get("world_size", 1) != 1:
        return None, "invalid_manifest"
    if not str(torch.cuda.get_device_name(dev)).startswith(_EXPECTED_DEVICE_PREFIX):
        return None, "unexpected_device_name"
    if (
        cg.get("kernel_program_schema") != _EXPECTED_SCHEMA
        or len(runtime.kernels) != expected_kernels
        or len(specs) != expected_kernels
    ):
        return None, "unexpected_program_layout"
    if (cg.get("kernels") is not None and len(cg["kernels"]) != expected_kernels) or cg.get("semantic_hash") not in (
        None,
        expected_hash,
    ):
        return None, "manifest_mismatch"
    return cg, None


def resolve_launch_stream(
    torch,
    dev,
    stream: object,
    *,
    uninstalled: bool,
    enabled: bool,
    arity_ok: bool,
    kwargs_ok: bool,
) -> tuple[int | None, bool, str | None, bool]:
    """Validate common adapter launch preconditions; returns (stream_handle, capturing, reason, disabled)."""
    if uninstalled:
        return None, False, None, False
    if not enabled:
        return None, False, "disabled", True
    if not arity_ok or not kwargs_ok:
        return None, False, "unexpected_call_shape", False
    if int(torch.cuda.current_device()) != int(dev.index):
        return None, False, "device_mismatch", False
    cur_sh = int(torch.cuda.current_stream(dev).cuda_stream)
    capturing = bool(torch.cuda.is_current_stream_capturing())
    if stream is None:
        sh = cur_sh
    else:
        sh = _resolve_stream(torch, dev, stream)
        if sh is None:
            return None, capturing, "invalid_stream", False
        if capturing and sh != cur_sh:
            return None, capturing, "capture_stream_mismatch", False
    if sh < 0:
        return None, capturing, "invalid_stream", False
    return sh, capturing, None, False


def unlink_peers_from_runtime(rt: object | None, peers: Mapping[int, object], expected_count: int) -> None:
    """Safely unlink wrapped launch peers even when nested inside outer adapter peers."""
    if rt is None:
        return
    prepared = getattr(rt, "_prepared", None)
    if not isinstance(prepared, tuple) or len(prepared) != expected_count:
        return
    restored = list(prepared)
    changed = False
    for idx, peer in peers.items():
        if not (0 <= idx < expected_count):
            continue
        wrapped = getattr(peer, "_wrapped", None)
        if restored[idx] is peer:
            restored[idx] = wrapped
            changed = True
            continue
        cur = restored[idx]
        for _ in range(16):
            nxt = getattr(cur, "_wrapped", None)
            if nxt is None:
                break
            if nxt is peer:
                cur._wrapped = wrapped
                changed = True
                break
            cur = nxt
    if changed:
        rt._prepared = tuple(restored)
