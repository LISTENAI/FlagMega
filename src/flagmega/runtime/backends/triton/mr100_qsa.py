# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Opt-in MR-V100 native C++ QSA decode binding (`q4_idx` and `q4_pv`).

Usage
-----
Via `mr100.native_prefill` (recommended; shares one native library path):

    from flagmega.runtime.backends.triton.mr100 import native_prefill

    with native_prefill(lib_path, qsa_decode=True) as stats:
        ...  # prefill (3049 kernels) and decode (2534 kernels) bind independently
        # decode counters live in `stats.qsa_decode`

Direct composition with an existing native adapter:

    from flagmega.runtime.backends.triton.mr100_qsa import (
        NativeQsaDecodeStats,
        load_qsa_decode_library,
        prepare_native_qsa_decode,
    )

    stats = NativeQsaDecodeStats()
    lib = load_qsa_decode_library(lib_path)
    adapter = prepare_native_qsa_decode(
        runtime, specs, arguments,
        device=device, library=lib, stats=stats, base_adapter=existing_adapter,
    )
"""

from __future__ import annotations

import ctypes
import weakref
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from os import PathLike
from pathlib import Path

from flagmega.runtime.backends.triton.mr100_adapters.bindings import CALLS, DECODE_HASH
from flagmega.runtime.backends.triton.mr100_adapters.sequence import NativeSequencePeer, SequenceKind
from flagmega.runtime.entries.tensor_abi import _torch

from .mr100 import (
    _EXPECTED_DEVICE_PREFIX,
    _EXPECTED_SCHEMA,
    _check_bounds,
    _is_compatible_platform,
    _is_plain_int,
    _resolve_cuda_device,
)

__all__ = (
    "CompositeNativeAdapter",
    "NativeQsaDecodeStats",
    "QSA_DECODE_KERNEL_COUNT",
    "QsaDecodeLibrary",
    "bind_qsa_decode_library",
    "compose_native_adapters",
    "load_qsa_decode_library",
    "prepare_native_qsa_decode",
)

QSA_DECODE_KERNEL_COUNT = 2534
_EXPECTED_SEMANTIC_HASH = DECODE_HASH
_EXPECTED_NUM_WARPS = 4

_NUM_LAYERS = 10
_NUM_Q_HEADS = 16
_NUM_KV_HEADS = 2
_HEAD_DIM = 256
_BLOCK_SIZE = 256
_NUM_SLOTS = 2051
_NUM_TILES = (_NUM_SLOTS + 63) // 64

_KV_BLOCK_BYTES = _NUM_LAYERS * 2 * _BLOCK_SIZE * _NUM_KV_HEADS * _HEAD_DIM * 2
_MIN_KV_BLOCKS = 1
_MAX_PHYS_BLOCKS = 1 << 23
# The fixed 5120-token R39 artifact stores 1280 int64 keys. The bitonic
# network sorts 2048 lanes, padding the rest with zeros in registers.
_RANK_WS_MIN_BYTES = (5120 // 4) * 8

_CALL_OFFSET_BASE = 120
_CALL_OFFSET_STEP = 3
_WS_OFFSET_INDEX = 2
_MIN_OFFSET_TABLE_LEN = _CALL_OFFSET_BASE + _NUM_LAYERS * _CALL_OFFSET_STEP

_REQUIRED_PV_VARIANT = 1
_REQUIRED_PV_EXP_MODE = 0

_KV_ROOT = 3
_IDX_SEQ_ROOT = 11
_WS_ROOT = 19
_RANK_WS_ROOT = 20
_OFFSETS_ROOT = 21

_EXPECTED_SIG_LEN = 22
_EXPECTED_SIG_NAMES: dict[int, str] = {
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
}
_POINTER_BINDINGS = (
    (0, _KV_ROOT, "bfloat16"),
    (1, 4, "int32"),
    (2, 5, "int32"),
    (3, 6, "int64"),
    (4, 7, "int32"),
    (6, 8, "bfloat16"),
    (7, 9, "int32"),
    (8, 10, "int32"),
    (9, _IDX_SEQ_ROOT, "int64"),
    (10, 12, "int32"),
    (12, _RANK_WS_ROOT, "uint8"),
)
_ARG_BINDINGS = ((13, _OFFSETS_ROOT), (14, 18), (15, _WS_ROOT))
_BOUND_ARG_SOURCES = tuple((pos, src) for pos, src, _ in _POINTER_BINDINGS) + _ARG_BINDINGS

_IDX_WS_SLICES = ((180608 * 4, _NUM_SLOTS * 4, 4),)
_PV_WS_SLICES = (
    (0, _NUM_SLOTS * 8, 8),
    (4160 * 4, _NUM_Q_HEADS * _NUM_TILES * _HEAD_DIM * 4, 4),
    (147520 * 4, _NUM_Q_HEADS * _NUM_SLOTS * 4, 4),
    (180544 * 4, _NUM_Q_HEADS * 2 * 4, 4),
)

_DTYPE_ALIASES: dict[str, str] = {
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
_WRAPPER_ATTRS = (
    "base",
    "tensor",
    "buffer",
    "device_tensor",
    "data",
    "_tensor",
    "_buffer",
    "_device_tensor",
)
_INCOMPATIBLE_RUNTIME_ATTRS = (
    "_frozen_native",
    "_diagnostic_resources",
    "_expert_bank",
    "_program_dag",
)


@dataclass
class NativeQsaDecodeStats:
    """Counters collected while MR-V100 native QSA decode dispatch is active."""

    registered: int = 0
    launched: int = 0
    captured: int = 0
    idx_registered: int = 0
    pv_registered: int = 0
    idx_launched: int = 0
    pv_launched: int = 0
    idx_captured: int = 0
    pv_captured: int = 0
    fallbacks: int = 0
    prepare_skips: int = 0
    skip_reason: str | None = None
    last_fallback_reason: str | None = None


@dataclass(frozen=True)
class QsaDecodeLibrary:
    """Loaded MR-V100 native symbols for QSA decode (`q4_idx` and `q4_pv`)."""

    cdll: ctypes.CDLL
    q4_idx: object
    q4_pv: object


@dataclass(frozen=True)
class _OpSpec:
    name: str
    c_symbol: str
    entry_symbol: str
    expected_call: str
    expected_grid: tuple[int, int, int]
    ws_slices: tuple[tuple[int, int, int], ...]


_IDX_SPEC = _OpSpec(
    name="idx",
    c_symbol="q4_idx",
    entry_symbol="flagmega_main_program_95_qsa_0",
    expected_call=CALLS["QSA_QSA_INDICES"],
    expected_grid=(1, 1, 1),
    ws_slices=_IDX_WS_SLICES,
)
_PV_SPEC = _OpSpec(
    name="pv",
    c_symbol="q4_pv",
    entry_symbol="flagmega_main_program_108_pv",
    expected_call=CALLS["QSA_ATTENTION"],
    expected_grid=(_NUM_Q_HEADS * _NUM_TILES * 2, 1, 1),
    ws_slices=_PV_WS_SLICES,
)
_SPEC_BY_SYMBOL: dict[str, _OpSpec] = {
    _IDX_SPEC.entry_symbol: _IDX_SPEC,
    _PV_SPEC.entry_symbol: _PV_SPEC,
}


@dataclass(frozen=True)
class _CudaBuffer:
    ptr: int
    nbytes: int
    dtype: str
    device: object
    keepalive: object


@dataclass(frozen=True)
class _SiteOp:
    spec: _OpSpec
    layer_id: int
    call_offsets: int
    ws_off: int


@dataclass(frozen=True)
class _DecodePlan:
    arity: int
    dyn_pos: dict[int, int]
    static_bufs: dict[int, _CudaBuffer]
    ops: dict[int, _SiteOp]


class CompositeNativeAdapter:
    """Compose two native adapters by applying `overlay.wrap` after `base.wrap`."""

    def __init__(self, base: object, overlay: object) -> None:
        self._base = base
        self._overlay = overlay

    def __getattr__(self, name: str):
        return getattr(self._base, name)

    def wrap(self, index: int, entry: object) -> object:
        return self._overlay.wrap(index, self._base.wrap(index, entry))


def compose_native_adapters(base: object | None, overlay: object | None) -> object | None:
    """Compose two optional native adapters without modifying either."""
    if base is None:
        return overlay
    if overlay is None:
        return base
    return CompositeNativeAdapter(base, overlay)


def _is_seq(obj: object) -> bool:
    return isinstance(obj, Sequence) and not isinstance(obj, (str, bytes))


def _is_grid_match(grid: object, expected: tuple[int, int, int]) -> bool:
    if not _is_seq(grid) or len(grid) != 3:
        return False
    return all(_is_plain_int(v) for v in grid) and tuple(grid) == expected


def _norm_dtype(dt: object) -> str | None:
    if dt is None:
        return None
    for key in (getattr(dt, "name", None), str(dt)):
        if isinstance(key, str) and key in _DTYPE_ALIASES:
            return _DTYPE_ALIASES[key]
    return None


def _read_shape(obj: object) -> tuple[int, ...] | None:
    shape = getattr(obj, "shape", None)
    if not _is_seq(shape):
        return None
    for dim in shape:
        if not _is_plain_int(dim) or dim < 0:
            return None
    return tuple(shape)


def _read_ptr(obj: object) -> int | None:
    attr = getattr(obj, "data_ptr", None)
    if callable(attr):
        try:
            val = attr()
        except Exception:
            return None
        return val if _is_plain_int(val) else None
    if _is_plain_int(attr):
        return attr
    iface = getattr(obj, "__cuda_array_interface__", None)
    data = iface.get("data") if isinstance(iface, Mapping) else None
    return data[0] if isinstance(data, tuple) and data and _is_plain_int(data[0]) else None


def _is_contiguous(obj: object) -> bool | None:
    attr = getattr(obj, "is_contiguous", None)
    if callable(attr):
        return bool(attr())
    if isinstance(attr, bool):
        return attr
    iface = getattr(obj, "__cuda_array_interface__", None)
    return (iface.get("strides") is None) if isinstance(iface, Mapping) else None


def _resolve_stream(torch, dev, stream) -> int | None:
    if stream is None:
        return int(torch.cuda.current_stream(dev).cuda_stream)
    cuda_stream = getattr(stream, "cuda_stream", None)
    if cuda_stream is not None:
        stream_dev = getattr(stream, "device", None)
        if stream_dev is not None and _resolve_cuda_device(torch, stream_dev) != dev:
            return None
        handle = int(cuda_stream)
        return handle if handle >= 0 else None
    return stream if _is_plain_int(stream) and stream >= 0 else None


def _extract_tensor_buffer(obj: object, dev) -> _CudaBuffer | None:
    if not obj.is_cuda or not obj.is_contiguous() or obj.device != dev:
        return None
    dt = _norm_dtype(obj.dtype)
    ptr = int(obj.data_ptr())
    nbytes = int(obj.numel()) * int(obj.element_size())
    if not dt or ptr <= 0 or nbytes <= 0:
        return None
    return _CudaBuffer(ptr, nbytes, dt, dev, obj)


def _resolve_wrapper_ptr(obj: object, inner: _CudaBuffer) -> tuple[int, int] | None:
    off = getattr(obj, "byte_offset", getattr(obj, "offset", None))
    if off is not None and (not _is_plain_int(off) or off < 0):
        return None
    outer_ptr = _read_ptr(obj)
    if outer_ptr is not None:
        delta = outer_ptr - inner.ptr
        if outer_ptr <= 0 or delta < 0 or delta >= inner.nbytes:
            return None
        if off is not None and delta != off:
            return None
        return outer_ptr, delta
    delta = off or 0
    if delta >= inner.nbytes:
        return None
    return inner.ptr + delta, delta


def _extract_wrapper_view(obj: object, inner: _CudaBuffer, torch, dev) -> _CudaBuffer | None:
    odev = getattr(obj, "device", None)
    if (odev is not None and _resolve_cuda_device(torch, odev) != dev) or _is_contiguous(obj) is False:
        return None
    resolved = _resolve_wrapper_ptr(obj, inner)
    if resolved is None:
        return None
    ptr, delta = resolved
    avail = inner.nbytes - delta
    raw_nb = getattr(obj, "nbytes", None)
    if raw_nb is not None and (not _is_plain_int(raw_nb) or raw_nb <= 0 or raw_nb > avail):
        return None
    odt = getattr(obj, "dtype", None)
    dt = _norm_dtype(odt) if odt is not None else inner.dtype
    if not dt:
        return None
    return _CudaBuffer(ptr, raw_nb or avail, dt, dev, (obj, inner.keepalive))


def _extract_duck_buffer(obj: object, torch, dev) -> _CudaBuffer | None:
    ptr = _read_ptr(obj)
    odev = getattr(obj, "device", None)
    if ptr is None or ptr <= 0 or odev is None or _resolve_cuda_device(torch, odev) != dev:
        return None
    if getattr(obj, "is_cuda", True) is not True or _is_contiguous(obj) is not True:
        return None
    iface = getattr(obj, "__cuda_array_interface__", None)
    raw_dt = getattr(obj, "dtype", None) or (iface.get("typestr") if isinstance(iface, Mapping) else None)
    dt = _norm_dtype(raw_dt)
    nbytes = getattr(obj, "nbytes", None)
    if not _is_plain_int(nbytes):
        numel_fn = getattr(obj, "numel", None)
        esize_fn = getattr(obj, "element_size", None)
        nbytes = int(numel_fn()) * int(esize_fn()) if (callable(numel_fn) and callable(esize_fn)) else None
    if not dt or not _is_plain_int(nbytes) or nbytes <= 0:
        return None
    return _CudaBuffer(ptr, nbytes, dt, dev, obj)


def _extract_cuda_buffer(obj: object, torch, dev, *, _depth: int = 0) -> _CudaBuffer | None:
    if obj is None or _depth > 4:
        return None
    if isinstance(obj, torch.Tensor):
        return _extract_tensor_buffer(obj, dev)
    for attr in _WRAPPER_ATTRS:
        inner_obj = getattr(obj, attr, None)
        if inner_obj is None or inner_obj is obj:
            continue
        inner = _extract_cuda_buffer(inner_obj, torch, dev, _depth=_depth + 1)
        if inner is not None:
            return _extract_wrapper_view(obj, inner, torch, dev)
    return _extract_duck_buffer(obj, torch, dev)


def _bufs_overlap(a: _CudaBuffer, b: _CudaBuffer) -> bool:
    return a.nbytes > 0 and b.nbytes > 0 and a.ptr < b.ptr + b.nbytes and b.ptr < a.ptr + a.nbytes


def _check_offsets(buf: _CudaBuffer, entries: int) -> bool:
    return buf.dtype == "int64" and buf.ptr % 8 == 0 and buf.nbytes >= entries * 8


def _check_seq_lens(buf: _CudaBuffer, raw: object) -> bool:
    if buf.dtype != "int64" or buf.ptr % 8 != 0 or buf.nbytes != 8:
        return False
    shape = _read_shape(raw)
    return shape is None or (len(shape) <= 2 and all(dim == 1 for dim in shape))


def _check_rank_ws(buf: _CudaBuffer, raw: object) -> bool:
    if buf.dtype not in _RAW_POOL_DTYPES or buf.ptr % 8 != 0 or buf.nbytes < _RANK_WS_MIN_BYTES:
        return False
    shape = _read_shape(raw)
    return shape is None or len(shape) == 1 or (len(shape) == 2 and shape[0] == 1)


def _check_kv(buf: _CudaBuffer, raw: object) -> bool:
    if buf.dtype not in ("bfloat16", "uint8") or buf.ptr % 16 != 0 or buf.nbytes % _KV_BLOCK_BYTES != 0:
        return False
    blocks = buf.nbytes // _KV_BLOCK_BYTES
    if not (_MIN_KV_BLOCKS <= blocks <= _MAX_PHYS_BLOCKS):
        return False
    shape = _read_shape(raw)
    if buf.dtype != "bfloat16" or shape is None or len(shape) == 1:
        return True
    expected_shapes = (
        (blocks, _NUM_LAYERS, 2, _BLOCK_SIZE, _NUM_KV_HEADS, _HEAD_DIM),
        (blocks, _NUM_LAYERS, 2, _BLOCK_SIZE, _NUM_KV_HEADS, _HEAD_DIM // 8, 8),
    )
    return shape in expected_shapes


def _check_ws(buf: _CudaBuffer, ws_off: int, slices: tuple[tuple[int, int, int], ...]) -> bool:
    if buf.dtype not in _RAW_POOL_DTYPES or buf.ptr % 16 != 0 or ws_off < 0 or ws_off % 256 != 0:
        return False
    return all(_check_bounds(ws_off + off, size, buf.nbytes, align) for off, size, align in slices)


def _verify_decode_contract(cdll: object, label: object) -> None:
    variant_fn = getattr(cdll, "q4_pv_variant", None)
    exp_mode_fn = getattr(cdll, "q4_pv_exp_mode", None)
    rank_fn = getattr(cdll, "q4_idx_rank_bytes", None)
    if rank_fn is None:
        raise ValueError(f"MR100 library missing q4_idx rank storage contract: {label}")
    rank_fn.argtypes, rank_fn.restype = (), ctypes.c_int
    if int(rank_fn()) != _RANK_WS_MIN_BYTES:
        raise ValueError(f"MR100 library has incompatible rank storage contract: {label}")
    if variant_fn is None or exp_mode_fn is None:
        raise ValueError(f"MR100 QSA decode library missing q4_pv contract symbols: {label}")
    variant_fn.argtypes, variant_fn.restype = (), ctypes.c_int
    exp_mode_fn.argtypes, exp_mode_fn.restype = (), ctypes.c_int
    variant = int(variant_fn())
    exp_mode = int(exp_mode_fn())
    if variant != _REQUIRED_PV_VARIANT or exp_mode != _REQUIRED_PV_EXP_MODE:
        raise ValueError(
            f"MR100 q4_pv library contract mismatch ({label}): "
            f"required q4_pv_variant()=={_REQUIRED_PV_VARIANT} and "
            f"q4_pv_exp_mode()=={_REQUIRED_PV_EXP_MODE}, "
            f"got variant={variant}, exp_mode={exp_mode}"
        )


def bind_qsa_decode_library(
    cdll: ctypes.CDLL,
    label: str | PathLike[str] = "<cdll>",
) -> QsaDecodeLibrary:
    """Bind required `q4_idx` and `q4_pv` symbols on an already-opened CDLL."""
    q4_idx = getattr(cdll, "q4_idx", None)
    if q4_idx is None:
        raise ValueError(f"MR100 QSA decode library missing required symbol 'q4_idx': {label}")
    q4_pv = getattr(cdll, "q4_pv", None)
    if q4_pv is None:
        raise ValueError(f"MR100 QSA decode library missing required symbol 'q4_pv': {label}")
    _verify_decode_contract(cdll, label)
    q4_idx.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)
    q4_idx.restype = ctypes.c_int
    q4_pv.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)
    q4_pv.restype = ctypes.c_int
    return QsaDecodeLibrary(cdll=cdll, q4_idx=q4_idx, q4_pv=q4_pv)


def load_qsa_decode_library(path: str | PathLike[str]) -> QsaDecodeLibrary:
    """Load MR-V100 shared library and bind `q4_idx` and `q4_pv` symbols."""
    resolved = Path(path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"MR100 QSA decode native library not found: {resolved}")
    return bind_qsa_decode_library(ctypes.CDLL(str(resolved)), resolved)


def _check_runtime_mode_and_device(runtime, torch, dev) -> str | None:
    if any(getattr(runtime, attr, None) is not None for attr in _INCOMPATIBLE_RUNTIME_ATTRS):
        return "incompatible_runtime_mode"
    if getattr(runtime, "_needs_device_dptr", False):
        return "distributed_not_supported"
    manifest = getattr(runtime, "manifest", None)
    cg = getattr(runtime, "codegen", None)
    if not isinstance(manifest, Mapping) or not isinstance(cg, Mapping) or manifest.get("world_size", 1) != 1:
        return "invalid_manifest"
    if cg.get("distributed_device_dptr", False):
        return "distributed_not_supported"
    if not str(torch.cuda.get_device_name(dev)).startswith(_EXPECTED_DEVICE_PREFIX):
        return "unexpected_device_name"
    return None


def _rank_contract_matches(binding: Mapping[str, object]) -> bool:
    pools = binding.get("pools")
    if not _is_seq(pools):
        return False
    matches = [p for p in pools if isinstance(p, Mapping) and p.get("name") == "qsa_rank_workspace"]
    return (
        len(matches) == 1
        and matches[0].get("storage") == "qsa_rank_workspace"
        and matches[0].get("nbytes") == _RANK_WS_MIN_BYTES
    )


def _check_layout_and_fingerprint(
    runtime, specs: Sequence[Mapping[str, object]], cg: Mapping[str, object]
) -> str | None:
    kernels = getattr(runtime, "kernels", None)
    if (
        cg.get("kernel_program_schema") != _EXPECTED_SCHEMA
        or not _is_seq(kernels)
        or len(kernels) != QSA_DECODE_KERNEL_COUNT
        or len(specs) != QSA_DECODE_KERNEL_COUNT
    ):
        return "unexpected_program_layout"
    raw_kernels = cg.get("kernels")
    ir_hash = getattr(getattr(runtime, "ir_module", None), "semantic_hash", None)
    cg_hash = cg.get("semantic_hash")
    if (
        (raw_kernels is not None and (not _is_seq(raw_kernels) or len(raw_kernels) != QSA_DECODE_KERNEL_COUNT))
        or (cg_hash is not None and cg_hash != _EXPECTED_SEMANTIC_HASH)
        or (ir_hash is not None and ir_hash != _EXPECTED_SEMANTIC_HASH)
    ):
        return "manifest_mismatch"
    rb = getattr(runtime, "runtime_binding", None)
    if _EXPECTED_SEMANTIC_HASH not in (cg_hash, ir_hash) or not isinstance(rb, Mapping):
        return "missing_rank_contract"
    if not _rank_contract_matches(rb):
        return "unexpected_rank_contract"
    if rb.get("runtime_dim_symbols"):
        return "unexpected_runtime_dim_symbols"
    return None


def _check_signature(runtime, cg: Mapping[str, object]) -> str | None:
    cg_sig = cg.get("signature_arguments")
    if cg_sig is not None:
        if (
            not _is_seq(cg_sig)
            or len(cg_sig) != _EXPECTED_SIG_LEN
            or "dim_tokens" in cg_sig
            or any(cg_sig[i] != name for i, name in _EXPECTED_SIG_NAMES.items())
        ):
            return "signature_mismatch"
        return None
    rb = getattr(runtime, "runtime_binding", None)
    rb_sig = rb.get("signature") if isinstance(rb, Mapping) else None
    if (
        not _is_seq(rb_sig)
        or len(rb_sig) not in (_EXPECTED_SIG_LEN - 1, _EXPECTED_SIG_LEN)
        or "dim_tokens" in rb_sig
        or any(rb_sig[i] != name for i, name in _EXPECTED_SIG_NAMES.items() if i < len(rb_sig))
    ):
        return "signature_mismatch"
    return None


_QSA_SOURCE_DIGESTS = {
    _IDX_SPEC.entry_symbol: "9de9afa03386123a2bf91f2d26b633080f13d44ef66c3c4ca2b670ca50b300f4",
    _PV_SPEC.entry_symbol: "664dc29c04676196cc24686c49c2cdc99e139a13b81388aa845f1c77eb2f7cbb",
}


def _symbol_source_valid(srcs: list[object], symbol: str, expected: str) -> bool:
    digests: set[str] = set()
    for entry in srcs:
        if not isinstance(entry, Mapping) or entry.get("symbol") != symbol:
            continue
        digest = entry.get("source_sha256")
        if not isinstance(digest, str) or not digest:
            return False
        digests.add(digest)
    return digests == {expected}


def _check_program_sources(cg: Mapping[str, object]) -> str | None:
    srcs = cg.get("program_sources")
    if not isinstance(srcs, list):
        return "invalid_program_source"
    for symbol in _SPEC_BY_SYMBOL:
        if not _symbol_source_valid(srcs, symbol, _QSA_SOURCE_DIGESTS[symbol]):
            return "invalid_program_source"
    return None


def _extract_offset_values(cg: Mapping[str, object]) -> tuple[Sequence[int] | None, str | None]:
    tables = cg.get("function_offset_tables")
    if not _is_seq(tables) or not tables or not isinstance(tables[0], Mapping):
        return None, "invalid_offset_table"
    tbl = tables[0]
    vals = tbl.get("values")
    if (
        tbl.get("dtype") != "int64"
        or tbl.get("name") != "_flagmega_function_offsets"
        or tbl.get("linear_symbol") is not None
        or tbl.get("linear_strides") is not None
        or not _is_seq(vals)
        or len(vals) < _MIN_OFFSET_TABLE_LEN
        or not all(_is_plain_int(v) and v >= 0 for v in vals)
    ):
        return None, "invalid_offset_table_entries"
    return vals, None


def _extract_dynamic_map(cg: Mapping[str, object]) -> tuple[int, dict[int, int] | None, str | None]:
    raw_dyn = cg.get("dynamic_argument_indices")
    if (
        not _is_seq(raw_dyn)
        or not all(_is_plain_int(x) and 0 <= x < _EXPECTED_SIG_LEN for x in raw_dyn)
        or len(set(raw_dyn)) != len(raw_dyn)
    ):
        return 0, None, "invalid_dynamic_indices"
    dyn_pos = {root: pos for pos, root in enumerate(raw_dyn)}
    if _OFFSETS_ROOT in dyn_pos:
        return 0, None, "dynamic_offset_table"
    return len(raw_dyn), dyn_pos, None


def _valid_site_header(spec: Mapping[str, object], cg: Mapping[str, object], op_spec: _OpSpec) -> bool:
    if spec.get("requires_grid_wide_sync", False) or spec.get("dynamic_grid_expressions") is not None:
        return False
    if not _is_grid_match(spec.get("grid"), op_spec.expected_grid):
        return False
    if spec.get("num_warps", cg.get("num_warps")) != _EXPECTED_NUM_WARPS:
        return False
    calls = spec.get("calls")
    if calls is not None and list(calls) != [op_spec.expected_call]:
        return False
    bnds = spec.get("argument_bindings")
    sdyn = spec.get("dynamic_argument_indices")
    return (
        _is_seq(bnds)
        and len(bnds) == 17
        and all(isinstance(b, Mapping) for b in bnds)
        and _is_seq(sdyn)
        and all(_is_plain_int(i) for i in sdyn)
    )


def _valid_site_bindings(bnds: Sequence[Mapping[str, object]]) -> bool:
    for pos, src, dt in _POINTER_BINDINGS:
        bnd = bnds[pos]
        if (
            bnd.get("kind") != "pointer"
            or bnd.get("dtype") != dt
            or bnd.get("source") != src
            or bnd.get("byte_offset") != 0
            or bnd.get("scope_stride_bytes", 0) != 0
            or "linear_source" in bnd
        ):
            return False
    return all(bnds[pos].get("kind") == "argument" and bnds[pos].get("source") == src for pos, src in _ARG_BINDINGS)


def _extract_site_immediates(bnds: Sequence[Mapping[str, object]]) -> tuple[int, int] | None:
    b5, b11, b16 = bnds[5], bnds[11], bnds[16]
    lid, adv, coff = b5.get("value"), b11.get("value"), b16.get("value")
    if (
        b5.get("kind") != "immediate"
        or b5.get("dtype") not in (None, "int32")
        or not _is_plain_int(lid)
        or not (0 <= lid < _NUM_LAYERS)
    ):
        return None
    if (
        b11.get("kind") != "immediate"
        or b11.get("dtype") not in (None, "bool")
        or not isinstance(adv, bool)
        or adv != (lid == _NUM_LAYERS - 1)
    ):
        return None
    if (
        b16.get("kind") != "immediate"
        or b16.get("dtype") not in (None, "int64")
        or not _is_plain_int(coff)
        or coff != _CALL_OFFSET_BASE + lid * _CALL_OFFSET_STEP
    ):
        return None
    return lid, coff


def _validate_site_entry(
    spec: Mapping[str, object],
    cg: Mapping[str, object],
    op_spec: _OpSpec,
    vals: Sequence[int],
    expected_sdyn: set[int],
    seen_layers: set[int],
) -> tuple[_SiteOp | None, str | None]:
    tag = op_spec.name
    if not _valid_site_header(spec, cg, op_spec):
        return None, f"invalid_{tag}_spec"
    bnds = spec["argument_bindings"]
    if not _valid_site_bindings(bnds):
        return None, f"invalid_{tag}_bindings"
    imms = _extract_site_immediates(bnds)
    if imms is None:
        return None, f"invalid_{tag}_immediates"
    lid, coff = imms
    sdyn = spec["dynamic_argument_indices"]
    if len(sdyn) != len(set(sdyn)) or set(sdyn) != expected_sdyn or lid in seen_layers:
        return None, f"invalid_{tag}_layer_or_dynamic"
    ws_off = vals[coff + _WS_OFFSET_INDEX]
    if ws_off < 0 or ws_off % 256 != 0:
        return None, "invalid_workspace_offset"
    seen_layers.add(lid)
    return _SiteOp(op_spec, lid, coff, ws_off), None


def _plan_site_ops(
    specs: Sequence[Mapping[str, object]],
    cg: Mapping[str, object],
    vals: Sequence[int],
    expected_sdyn: set[int],
) -> tuple[dict[int, _SiteOp] | None, str | None]:
    ops: dict[int, _SiteOp] = {}
    seen: dict[str, set[int]] = {_IDX_SPEC.name: set(), _PV_SPEC.name: set()}
    for idx, spec in enumerate(specs):
        if not isinstance(spec, Mapping):
            continue
        op_spec = _SPEC_BY_SYMBOL.get(spec.get("entry_symbol"))
        if op_spec is None:
            continue
        site_op, reason = _validate_site_entry(spec, cg, op_spec, vals, expected_sdyn, seen[op_spec.name])
        if site_op is None:
            return None, reason
        ops[idx] = site_op
    expected_layers = set(range(_NUM_LAYERS))
    if seen[_IDX_SPEC.name] != expected_layers or seen[_PV_SPEC.name] != expected_layers:
        return None, "incomplete_layer_coverage"
    return ops, None


def _root_buffer_ok(
    ridx: int,
    raw: object,
    buf: _CudaBuffer,
    ops: Mapping[int, _SiteOp],
    tlen: int,
) -> bool:
    if ridx == _IDX_SEQ_ROOT:
        return _check_seq_lens(buf, raw)
    if ridx == _RANK_WS_ROOT:
        return _check_rank_ws(buf, raw)
    if ridx == _KV_ROOT:
        return _check_kv(buf, raw)
    if ridx == _WS_ROOT:
        return all(_check_ws(buf, op.ws_off, op.spec.ws_slices) for op in ops.values())
    return _check_offsets(buf, tlen)


def _validate_single_root(
    ridx: int,
    raw: object,
    buf: _CudaBuffer,
    ops: Mapping[int, _SiteOp],
    tlen: int,
) -> str | None:
    if ridx == _IDX_SEQ_ROOT and buf.dtype != "int64":
        return "invalid_seq_lens_dtype"
    if not _root_buffer_ok(ridx, raw, buf, ops, tlen):
        return f"root_bounds_failed_{ridx}"
    return None


def _check_prepare_aliases(
    arguments: Sequence[object],
    bufs: Mapping[int, _CudaBuffer],
    torch,
    dev,
) -> str | None:
    rk_buf = bufs[_RANK_WS_ROOT]
    for idx_arg, raw_arg in enumerate(arguments):
        if idx_arg == _RANK_WS_ROOT:
            continue
        other = bufs.get(idx_arg) or _extract_cuda_buffer(raw_arg, torch, dev)
        if other is not None and _bufs_overlap(rk_buf, other):
            return "aliased_private_scratch"
    ws_buf = bufs[_WS_ROOT]
    for ridx in (_IDX_SEQ_ROOT, _KV_ROOT, _OFFSETS_ROOT):
        if _bufs_overlap(ws_buf, bufs[ridx]):
            return "aliased_buffers"
    return None


def _validate_root_buffers(
    arguments: Sequence[object],
    ops: Mapping[int, _SiteOp],
    tlen: int,
    torch,
    dev,
) -> tuple[dict[int, _CudaBuffer] | None, str | None]:
    if not _is_seq(arguments) or len(arguments) < _EXPECTED_SIG_LEN:
        return None, "incomplete_layer_coverage"
    bufs: dict[int, _CudaBuffer] = {}
    for ridx in (_KV_ROOT, _IDX_SEQ_ROOT, _WS_ROOT, _RANK_WS_ROOT, _OFFSETS_ROOT):
        raw = arguments[ridx]
        buf = _extract_cuda_buffer(raw, torch, dev)
        if buf is None:
            return None, f"invalid_root_buffer_{ridx}"
        err = _validate_single_root(ridx, raw, buf, ops, tlen)
        if err is not None:
            return None, err
        bufs[ridx] = buf
    alias_err = _check_prepare_aliases(arguments, bufs, torch, dev)
    if alias_err is not None:
        return None, alias_err
    return bufs, None


def _check_decode_metadata(
    runtime,
    specs: Sequence[Mapping[str, object]],
    torch,
    dev,
) -> str | None:
    err = _check_runtime_mode_and_device(runtime, torch, dev)
    if err is not None:
        return err
    cg = runtime.codegen
    for check in (
        lambda: _check_layout_and_fingerprint(runtime, specs, cg),
        lambda: _check_signature(runtime, cg),
        lambda: _check_program_sources(cg),
    ):
        err = check()
        if err is not None:
            return err
    return None


def _expected_site_dynamic(dyn_pos: Mapping[int, int]) -> set[int]:
    return {pos for pos, src in _BOUND_ARG_SOURCES if src in dyn_pos}


def _extract_static_buffers(
    bufs: Mapping[int, _CudaBuffer],
    dyn_pos: Mapping[int, int],
) -> dict[int, _CudaBuffer]:
    return {ridx: buf for ridx, buf in bufs.items() if ridx != _OFFSETS_ROOT and ridx not in dyn_pos}


def _validate_and_plan(
    runtime,
    specs: Sequence[Mapping[str, object]],
    arguments: Sequence[object],
    torch,
    dev,
) -> tuple[_DecodePlan | None, str | None]:
    err = _check_decode_metadata(runtime, specs, torch, dev)
    if err is not None:
        return None, err
    cg = runtime.codegen
    vals, err = _extract_offset_values(cg)
    if vals is None:
        return None, err
    arity, dyn_pos, err = _extract_dynamic_map(cg)
    if dyn_pos is None:
        return None, err
    ops, err = _plan_site_ops(specs, cg, vals, _expected_site_dynamic(dyn_pos))
    if ops is None:
        return None, err
    bufs, err = _validate_root_buffers(arguments, ops, len(vals), torch, dev)
    if bufs is None:
        return None, err
    return _DecodePlan(arity=arity, dyn_pos=dyn_pos, static_bufs=_extract_static_buffers(bufs, dyn_pos), ops=ops), None


class _QsaLaunchPeer(NativeSequencePeer):
    """Launch peer wrapping a BoundProgram for MR-V100 native QSA decode."""

    sequence_kind = SequenceKind.QSA

    def __init__(self, wrapped: object, adapter: _Mr100QsaDecodeAdapter, op: _SiteOp) -> None:
        self._wrapped = wrapped
        self._adapter = adapter
        self._op = op

    def __getattr__(self, name: str):
        return getattr(self._wrapped, name)

    def launch(self, *args, stream=None, **kwargs) -> None:
        if not self._adapter.try_launch(self._op, args, stream, kwargs):
            self._wrapped.launch(*args, stream=stream, **kwargs)


class _Mr100QsaDecodeAdapter:
    """Per-runtime MR-V100 native QSA decode adapter for `q4_idx` and `q4_pv`."""

    def __init__(
        self,
        *,
        runtime,
        torch,
        device,
        library: QsaDecodeLibrary,
        stats: NativeQsaDecodeStats,
        plan: _DecodePlan,
    ) -> None:
        self._rt_ref = weakref.ref(runtime)
        self._torch = torch
        self._device = device
        self._library = library
        self.stats = stats
        self._arity = plan.arity
        self._dyn_pos = plan.dyn_pos
        self._static = dict(plan.static_bufs)
        self._ops = plan.ops
        self._uninstalled = False
        self._peers: dict[int, weakref.ref[_QsaLaunchPeer]] = {}

    def wrap(self, index: int, program: object) -> object:
        op = self._ops.get(index)
        if op is None:
            return program
        peer = _QsaLaunchPeer(program, self, op)
        self._peers[index] = weakref.ref(peer)
        self.stats.registered += 1
        if op.spec is _IDX_SPEC:
            self.stats.idx_registered += 1
        else:
            self.stats.pv_registered += 1
        return peer

    def _fallback(self, reason: str) -> bool:
        self.stats.fallbacks += 1
        self.stats.last_fallback_reason = reason
        return False

    def _buf(self, ridx: int, args: tuple[object, ...]) -> tuple[_CudaBuffer | None, object]:
        pos = self._dyn_pos.get(ridx)
        if pos is None:
            return self._static.get(ridx), None
        raw = args[pos]
        return _extract_cuda_buffer(raw, self._torch, self._device), raw

    def _check_call_shape(self, op: _SiteOp, args: tuple[object, ...], kwargs: dict[str, object]) -> str | None:
        if len(args) != self._arity:
            return "unexpected_call_shape"
        if not kwargs:
            return None
        if set(kwargs) != {"grid"}:
            return "unexpected_call_shape"
        grid = kwargs["grid"]
        if grid is not None and not _is_grid_match(grid, op.spec.expected_grid):
            return "unexpected_grid"
        return None

    def _resolve_launch_stream(self, stream) -> tuple[int | None, bool, str | None]:
        if int(self._torch.cuda.current_device()) != int(self._device.index):
            return None, False, "device_mismatch"
        cur_sh = int(self._torch.cuda.current_stream(self._device).cuda_stream)
        capturing = bool(self._torch.cuda.is_current_stream_capturing())
        if stream is None:
            sh = cur_sh
        else:
            sh = _resolve_stream(self._torch, self._device, stream)
            if sh is None:
                return None, capturing, "invalid_stream"
            if capturing and sh != cur_sh:
                return None, capturing, "capture_stream_mismatch"
        if sh < 0:
            return None, capturing, "invalid_stream"
        return sh, capturing, None

    def _launch_idx(
        self, op: _SiteOp, args: tuple[object, ...], ws: _CudaBuffer, sh: int
    ) -> tuple[int | None, str | None]:
        seq, seq_raw = self._buf(_IDX_SEQ_ROOT, args)
        if seq is None:
            return None, "invalid_seq_lens"
        if _IDX_SEQ_ROOT in self._dyn_pos:
            if seq.dtype != "int64":
                return None, "invalid_seq_lens_dtype"
            if not _check_seq_lens(seq, seq_raw):
                return None, "invalid_seq_lens"
        rk, rk_raw = self._buf(_RANK_WS_ROOT, args)
        if rk is None or (_RANK_WS_ROOT in self._dyn_pos and not _check_rank_ws(rk, rk_raw)):
            return None, "invalid_rank_workspace"
        if _bufs_overlap(rk, ws) or _bufs_overlap(rk, seq):
            return None, "aliased_private_scratch"
        if _bufs_overlap(ws, seq):
            return None, "aliased_buffers"
        rc = self._library.q4_idx(
            ctypes.c_void_p(seq.ptr),
            ctypes.c_void_p(rk.ptr),
            ctypes.c_void_p(ws.ptr + op.ws_off),
            ctypes.c_void_p(sh),
        )
        return int(rc), None

    def _launch_pv(
        self, op: _SiteOp, args: tuple[object, ...], ws: _CudaBuffer, sh: int
    ) -> tuple[int | None, str | None]:
        kv, kv_raw = self._buf(_KV_ROOT, args)
        if kv is None or (_KV_ROOT in self._dyn_pos and not _check_kv(kv, kv_raw)):
            return None, "invalid_kv_cache"
        if _bufs_overlap(ws, kv):
            return None, "aliased_buffers"
        rc = self._library.q4_pv(
            ctypes.c_void_p(ws.ptr + op.ws_off),
            ctypes.c_void_p(kv.ptr),
            ctypes.c_void_p(sh),
        )
        return int(rc), None

    def _record_launch(self, op_spec: _OpSpec, capturing: bool) -> None:
        self.stats.launched += 1
        if op_spec is _IDX_SPEC:
            self.stats.idx_launched += 1
        else:
            self.stats.pv_launched += 1
        if capturing:
            self.stats.captured += 1
            if op_spec is _IDX_SPEC:
                self.stats.idx_captured += 1
            else:
                self.stats.pv_captured += 1

    def try_launch(self, op: _SiteOp, args: tuple[object, ...], stream, kwargs: dict[str, object]) -> bool:
        if self._uninstalled:
            return False
        shape_err = self._check_call_shape(op, args, kwargs)
        if shape_err is not None:
            return self._fallback(shape_err)
        sh, capturing, stream_err = self._resolve_launch_stream(stream)
        if stream_err is not None or sh is None:
            return self._fallback(stream_err or "invalid_stream")
        ws, _ = self._buf(_WS_ROOT, args)
        if ws is None or (_WS_ROOT in self._dyn_pos and not _check_ws(ws, op.ws_off, op.spec.ws_slices)):
            return self._fallback("invalid_workspace")
        rc, err = self._launch_idx(op, args, ws, sh) if op.spec is _IDX_SPEC else self._launch_pv(op, args, ws, sh)
        if err is not None:
            return self._fallback(err)
        if rc != 0:
            raise RuntimeError(f"MR100 {op.spec.c_symbol} failed (layer={op.layer_id}, rc={rc})")
        self._record_launch(op.spec, capturing)
        return True

    def uninstall(self) -> None:
        """Detach peers from the runtime (if still alive) and release pinned buffers."""
        self._uninstalled = True
        rt = self._rt_ref()
        prepared = getattr(rt, "_prepared", None) if rt is not None else None
        if isinstance(prepared, tuple) and len(prepared) == QSA_DECODE_KERNEL_COUNT:
            restored, changed = list(prepared), False
            for idx, peer_ref in self._peers.items():
                peer = peer_ref()
                if peer is not None and restored[idx] is peer:
                    restored[idx] = peer._wrapped
                    changed = True
            if changed:
                rt._prepared = tuple(restored)
        self._peers.clear()
        self._static.clear()


def _record_prepare_skip(stats: NativeQsaDecodeStats, reason: str) -> None:
    stats.prepare_skips += 1
    stats.skip_reason = reason


def prepare_native_qsa_decode(
    runtime,
    specs: Sequence[Mapping[str, object]],
    arguments: Sequence[object],
    *,
    device,
    library: QsaDecodeLibrary | Callable[[], QsaDecodeLibrary],
    stats: NativeQsaDecodeStats,
    base_adapter: object | None = None,
) -> object | None:
    """Validate MR-V100 real39 decode QSA contract and compose with `base_adapter`."""
    if not _is_seq(specs) or len(specs) != QSA_DECODE_KERNEL_COUNT or not _is_compatible_platform(runtime):
        return base_adapter
    torch = _torch()
    dev = _resolve_cuda_device(torch, device)
    if dev is None:
        _record_prepare_skip(stats, "cuda_device_unavailable")
        return base_adapter
    plan, skip_reason = _validate_and_plan(runtime, specs, arguments, torch, dev)
    if plan is None:
        _record_prepare_skip(stats, skip_reason or "contract_validation_failed")
        return base_adapter
    loaded = library() if callable(library) else library
    stats.skip_reason = None
    adapter = _Mr100QsaDecodeAdapter(
        runtime=runtime,
        torch=torch,
        device=dev,
        library=loaded,
        stats=stats,
        plan=plan,
    )
    return compose_native_adapters(base_adapter, adapter)
