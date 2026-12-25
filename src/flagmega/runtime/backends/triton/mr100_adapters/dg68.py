# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Standalone MR-V100 real-model decode GDN recurrent (entry #15) hook.

Provides `install_decgdn(lib_path, cfg)` which selectively hooks real39 decode
batch=1 GDN recurrent program #15 (30 linear layers) to the guarded C ABI in
`q4_decgdn.cu`:
    uint64_t q4_decgdn_scratch_bytes_for_cfg(int cfg, int64_t dim_tokens);
    int q4_decgdn_decode(
        int cfg, void* state_1, int32_t layer_id, int64_t dim_tokens,
        const void* rdata_base, int64_t rdata_base_offset,
        void* workspace_base, int64_t workspace_offset,
        void* scratch, uint64_t scratch_bytes, void* stream);

Supported configs (`cfg` in {0..5}):
  - cfg=0: 2-kernel fused, R=4 (128 CTAs x 256 thr) [0 B scratch]
  - cfg=1: 2-kernel fused, R=2 (256 CTAs x 256 thr) [0 B scratch]
  - cfg=2: 2-kernel fused, R=1 (512 CTAs x 256 thr) [0 B scratch]
  - cfg=3: 3-kernel split, R=2 (34+256+16 CTAs)     [16896 B scratch]
  - cfg=4: 3-kernel split, R=1 (34+512+16 CTAs)     [16896 B scratch]
  - cfg=5: 1-kernel fused      (32 CTAs x 512 thr)  [0 B scratch]

Preparation validates the full FlagMega decode contract, verifies that
`_flagmega_function_offsets` is static and that its device contents match the
host offset table for all 30 GDN layers before adopting host static integer
offsets, validates tensor shapes/dtypes/alignments/bounds/non-overlap/mutation
safety, and preallocates reusable aligned scratch when required. Launch paths
perform no device copy, host synchronization, or allocation so CUDA graph
capture is safe.
"""

from __future__ import annotations

import ctypes
import math
import weakref
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path

from flagmega.runtime.backends.triton.mr100_adapters.bindings import CALLS, DECODE_HASH
from flagmega.runtime.backends.triton.mr100_adapters.sequence import NativeSequencePeer, SequenceKind

__all__ = ("DecGdnStats", "install_decgdn")

_EXPECTED_SCHEMA = "flagmega.kernel-programs/v6-structured"
_EXPECTED_PLATFORM = "iluvatar-mr100"
_EXPECTED_DEVICE_PREFIX = "Iluvatar MR-V100"
_EXPECTED_KERNEL_COUNT = 2534
_EXPECTED_SEMANTIC_HASH = DECODE_HASH
_ENTRY_SYMBOL = "flagmega_main_program_15"
_EXPECTED_CALL = CALLS["LINEAR_RECURRENT"]
_EXPECTED_GRID = (32, 1, 1)
_EXPECTED_NUM_WARPS = 4
_EXPECTED_SIG_LEN = 22

_VALID_CFGS = (0, 1, 2, 3, 4, 5)
_SCRATCH_CFGS = frozenset({3, 4})
_DECODE_TOKENS = 1
_NUM_LINEAR_LAYERS = 30
_LINEAR_OFFSET_STEP = 4
_RDATA_OFFSET_SLOT = 1
_WS_OFFSET_SLOT = 3
_MIN_OFFSET_TABLE_LEN = _NUM_LINEAR_LAYERS * _LINEAR_OFFSET_STEP

_STATE_VALUE_HEADS = 32
_STATE_VALUE_DIM = 128
_STATE_KEY_DIM = 128
_STATE_LAYER_FLOATS = _STATE_VALUE_HEADS * _STATE_VALUE_DIM * _STATE_KEY_DIM  # 524,288
_STATE_LAYER_BYTES = _STATE_LAYER_FLOATS * 4  # 2,097,152 B (2 MiB)
_VALID_STATE1_LAYER_SHAPES = frozenset(
    {
        (_STATE_VALUE_HEADS, _STATE_VALUE_DIM, _STATE_KEY_DIM),
        (_STATE_VALUE_HEADS, _STATE_VALUE_DIM, _STATE_KEY_DIM // 4, 4),
        (1, _STATE_VALUE_HEADS, _STATE_VALUE_DIM, _STATE_KEY_DIM),
        (1, _STATE_VALUE_HEADS, _STATE_VALUE_DIM, _STATE_KEY_DIM // 4, 4),
        (_STATE_VALUE_HEADS * _STATE_VALUE_DIM, _STATE_KEY_DIM),
        (_STATE_VALUE_HEADS * _STATE_VALUE_DIM, _STATE_KEY_DIM // 4, 4),
        (_STATE_VALUE_HEADS, _STATE_VALUE_DIM * _STATE_KEY_DIM),
        (_STATE_LAYER_FLOATS,),
    }
)

_MIN_SPLIT_SCRATCH_BYTES = 16896  # 256 + 256 + 8192 + 8192
_SCRATCH_BUDGET_BYTES = 64 * 1024 * 1024
_U64_LIMIT = 1 << 64

_STATE0_ROOT = 1
_STATE1_ROOT = 2
_RDATA_ROOT = 18
_WS_ROOT = 19
_OFFSETS_ROOT = 21

_EXPECTED_SIG_NAMES = {
    0: "input_ids",
    _STATE0_ROOT: "gdn_state_0",
    _STATE1_ROOT: "gdn_state_1",
    15: "logits",
    16: "next_token",
    _RDATA_ROOT: "rdata",
    _WS_ROOT: "workspace",
    _OFFSETS_ROOT: "_flagmega_function_offsets",
}

_POINTER_BINDINGS = (
    (0, _STATE0_ROOT, "bfloat16"),
    (1, _STATE1_ROOT, "float32"),
)
_ARG_BINDINGS = (
    (3, _OFFSETS_ROOT),
    (4, _RDATA_ROOT),
    (5, _WS_ROOT),
)
_BOUND_SOURCES = tuple((pos, src) for pos, src, _ in _POINTER_BINDINGS) + _ARG_BINDINGS

# Read-only rdata slices relative to (rdata_base + rdata_off)
_RDATA_SLICES = (
    (151003136, 32 * 2048 * 2, 8),  # in_proj_b   BF16 [32, 2048]
    (151134208, 32 * 2048 * 2, 8),  # in_proj_a   BF16 [32, 2048]
    (151265280, 32 * 4, 8),  # a_log       FP32 [32]
    (151265536, 32 * 4, 8),  # dt_bias     FP32 [32]
    (151265792, 128 * 4, 8),  # norm_weight FP32 [128] (float2 loads)
)
_RDATA_SPAN_START = 151003136
_RDATA_SPAN_BYTES = 151266304 - _RDATA_SPAN_START

# Workspace slices relative to (workspace_base + ws_off), dim_tokens == 1
_WS_READ_SLICES = (
    (256, 2048 * 2, 4),  # x   BF16 [1, 2048]
    (20736, 4096 * 2, 4),  # z   BF16 [1, 4096]
    (54016, 8192 * 2, 4),  # qkv BF16 [1, 8192]
)
_WS_WRITE_SLICES = (
    (28928, 4096 * 4, 8),  # core_scratch FP32 [4096] (float2 loads)
    (45824, 4096 * 2, 4),  # out          BF16 [1, 4096]
)
_WS_ALL_SLICES = _WS_READ_SLICES + _WS_WRITE_SLICES
_WS_SPAN_START = 256
_WS_SPAN_BYTES = 70400 - _WS_SPAN_START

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
_DTYPE_ITEMSIZE = {
    "float32": 4,
    "bfloat16": 2,
    "int64": 8,
    "int32": 4,
    "uint8": 1,
    "int8": 1,
}
_RAW_POOL_DTYPES = frozenset({"uint8", "int8", "bfloat16", "float32", "int32", "int64"})
_WRAPPER_ATTRS = ("base", "tensor", "buffer", "device_tensor", "data", "_tensor", "_buffer", "_device_tensor")


@dataclass
class DecGdnStats:
    """Diagnostic counters and live toggle (`enabled`) for decode #15 GDN hook.

    `launched` counts every native `q4_decgdn_decode` invocation (both eager
    calls and CUDA graph captures). `captured` counts the subset recorded while
    a stream is capturing a CUDA graph; subsequent GPU-only `graph.replay()`
    executions do not re-enter Python.
    """

    cfg: int = 0
    enabled: bool = True
    registered: int = 0
    launched: int = 0
    captured: int = 0
    fallbacks: int = 0
    disabled_fallbacks: int = 0
    prepare_skips: int = 0
    scratch_bytes: int = 0
    skip_reason: str | None = None
    last_fallback_reason: str | None = None
    fallback_reasons: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class _CudaBuffer:
    ptr: int
    nbytes: int
    dtype: str
    device: object
    keepalive: object


@dataclass(frozen=True)
class _DecGdnOp:
    layer_id: int
    call_offsets: int
    rdata_off: int
    ws_off: int


def _is_int(v: object) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _in_bounds(off: int, sz: int, lim: int, align: int) -> bool:
    return off >= 0 and sz > 0 and off + sz <= lim and (align <= 1 or off % align == 0)


def _ranges_overlap(a0: int, a_bytes: int, b0: int, b_bytes: int) -> bool:
    if a_bytes <= 0 or b_bytes <= 0:
        return False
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


def _read_shape(obj: object) -> tuple[int, ...] | None:
    if obj is None:
        return None
    shape = getattr(obj, "shape", None)
    if shape is None:
        iface = getattr(obj, "__cuda_array_interface__", None)
        shape = iface.get("shape") if isinstance(iface, Mapping) else None
    if shape is None or isinstance(shape, (str, bytes)):
        return None
    try:
        dims = tuple(int(d) for d in shape)
    except Exception:
        return None
    return dims if all(d >= 0 for d in dims) else None


def _is_contig(obj: object) -> bool | None:
    attr = getattr(obj, "is_contiguous", None)
    if callable(attr):
        return bool(attr())
    if isinstance(attr, bool):
        return attr
    iface = getattr(obj, "__cuda_array_interface__", None)
    return (iface.get("strides") is None) if isinstance(iface, Mapping) else None


def _find_backing_tensor(keepalive: object, torch):
    cur = keepalive
    while isinstance(cur, tuple) and len(cur) == 2:
        cur = cur[1]
    return cur if isinstance(cur, torch.Tensor) else None


def _requires_grad(raw: object, keepalive: object, torch) -> bool:
    if isinstance(raw, torch.Tensor) and raw.requires_grad:
        return True
    if getattr(raw, "requires_grad", False) is True:
        return True
    base = _find_backing_tensor(keepalive, torch)
    return bool(base is not None and base.requires_grad)


def _extract_cuda_buffer(obj: object, torch, dev, *, _depth: int = 0) -> _CudaBuffer | None:
    if obj is None or _depth > 4:
        return None
    if isinstance(obj, torch.Tensor):
        if not obj.is_cuda or not obj.is_contiguous() or obj.device != dev:
            return None
        dt = _norm_dtype(obj.dtype)
        ptr = int(obj.data_ptr())
        nb = int(obj.numel()) * int(obj.element_size())
        return _CudaBuffer(ptr, nb, dt, dev, obj) if (dt and ptr > 0 and nb > 0 and ptr + nb < _U64_LIMIT) else None
    for attr in _WRAPPER_ATTRS:
        inner_obj = getattr(obj, attr, None)
        if inner_obj is None or inner_obj is obj:
            continue
        inner = _extract_cuda_buffer(inner_obj, torch, dev, _depth=_depth + 1)
        if inner is None:
            continue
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
        nb = raw_nb or avail
        odt = getattr(obj, "dtype", None)
        dt = _norm_dtype(odt) if odt is not None else inner.dtype
        return _CudaBuffer(ptr, nb, dt, dev, (obj, inner.keepalive)) if (dt and ptr + nb < _U64_LIMIT) else None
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
    return _CudaBuffer(ptr, nb, dt, dev, obj) if (dt and _is_int(nb) and nb > 0 and ptr + nb < _U64_LIMIT) else None


def _load_library(path: Path):
    cdll = ctypes.CDLL(str(path))
    sfn = cdll.q4_decgdn_scratch_bytes_for_cfg
    sfn.argtypes = (ctypes.c_int, ctypes.c_int64)
    sfn.restype = ctypes.c_uint64

    pfn = cdll.q4_decgdn_decode
    pfn.argtypes = (
        ctypes.c_int,  # cfg
        ctypes.c_void_p,  # state_1
        ctypes.c_int32,  # layer_id
        ctypes.c_int64,  # dim_tokens
        ctypes.c_void_p,  # rdata_base
        ctypes.c_int64,  # rdata_base_offset
        ctypes.c_void_p,  # workspace_base
        ctypes.c_int64,  # workspace_offset
        ctypes.c_void_p,  # scratch
        ctypes.c_uint64,  # scratch_bytes
        ctypes.c_void_p,  # stream
    )
    pfn.restype = ctypes.c_int
    return cdll, sfn, pfn


def _alloc_scratch(torch, dev, nbytes: int) -> tuple[object, int] | None:
    if nbytes <= 0:
        return None
    try:
        buf = torch.empty(nbytes, dtype=torch.uint8, device=dev)
        ptr = int(buf.data_ptr())
        if (
            buf.is_cuda
            and buf.is_contiguous()
            and buf.device == dev
            and ptr > 0
            and ptr % 16 == 0
            and ptr + nbytes < _U64_LIMIT
        ):
            return buf, ptr
        buf = torch.empty(nbytes + 15, dtype=torch.uint8, device=dev)
        if not buf.is_cuda or not buf.is_contiguous() or buf.device != dev or int(buf.data_ptr()) <= 0:
            return None
        buf = buf.narrow(0, (-int(buf.data_ptr())) & 15, nbytes)
        ptr = int(buf.data_ptr())
        return (buf, ptr) if (ptr > 0 and ptr % 16 == 0 and ptr + nbytes < _U64_LIMIT) else None
    except Exception:
        return None


def _shape_matches_nbytes(raw: object, b: _CudaBuffer) -> bool:
    shape = _read_shape(raw)
    if shape is None:
        return True
    itemsize = _DTYPE_ITEMSIZE.get(b.dtype)
    if itemsize is None or not shape:
        return False
    return math.prod(shape) * itemsize == b.nbytes


def _check_offsets(b: _CudaBuffer, entries: int) -> bool:
    return b.dtype == "int64" and b.ptr % 8 == 0 and b.nbytes >= entries * 8 and b.ptr + entries * 8 < _U64_LIMIT


def _check_state1(b: _CudaBuffer, raw: object, min_layer: int, torch) -> bool:
    if b.dtype not in ("float32", "uint8") or b.ptr % 8 != 0:
        return False
    if _requires_grad(raw, b.keepalive, torch):
        return False
    min_layers = min_layer + 1
    need_bytes = min_layers * _STATE_LAYER_BYTES
    if not _in_bounds(0, need_bytes, b.nbytes, 8) or b.ptr + need_bytes >= _U64_LIMIT:
        return False
    shape = _read_shape(raw)
    if shape is not None:
        itemsize = _DTYPE_ITEMSIZE[b.dtype]
        if not shape or math.prod(shape) * itemsize != b.nbytes:
            return False
        s = shape[1:] if (len(shape) >= 2 and shape[0] == 1) else shape
        if b.dtype == "float32":
            if len(s) == 1:
                if s[0] < min_layers * _STATE_LAYER_FLOATS:
                    return False
            elif s[0] < min_layers or s[1:] not in _VALID_STATE1_LAYER_SHAPES:
                return False
        else:
            if len(s) == 1:
                if s[0] < need_bytes:
                    return False
            elif not (len(s) == 2 and s[0] >= min_layers and s[1] == _STATE_LAYER_BYTES):
                return False
    return True


def _check_rdata(b: _CudaBuffer, raw: object, rdata_off: int) -> bool:
    if b.dtype not in _RAW_POOL_DTYPES or b.ptr % 8 != 0 or rdata_off < 0 or rdata_off % 256 != 0:
        return False
    if not _shape_matches_nbytes(raw, b):
        return False
    for off, sz, align in _RDATA_SLICES:
        total_off = rdata_off + off
        if (
            not _in_bounds(total_off, sz, b.nbytes, align)
            or (b.ptr + total_off) % align != 0
            or b.ptr + total_off + sz >= _U64_LIMIT
        ):
            return False
    return True


def _check_ws(b: _CudaBuffer, raw: object, ws_off: int, torch) -> bool:
    if b.dtype not in _RAW_POOL_DTYPES or b.ptr % 8 != 0 or ws_off < 0 or ws_off % 256 != 0:
        return False
    if _requires_grad(raw, b.keepalive, torch):
        return False
    if not _shape_matches_nbytes(raw, b):
        return False
    for off, sz, align in _WS_ALL_SLICES:
        total_off = ws_off + off
        if (
            not _in_bounds(total_off, sz, b.nbytes, align)
            or (b.ptr + total_off) % align != 0
            or b.ptr + total_off + sz >= _U64_LIMIT
        ):
            return False
    return True


def _op_has_overlap(
    s1_ptr: int,
    rd_ptr: int,
    ws_ptr: int,
    op: _DecGdnOp,
    scratch_ptr: int,
    scratch_bytes: int,
) -> bool:
    st_lo = s1_ptr + op.layer_id * _STATE_LAYER_BYTES
    rd_base = rd_ptr + op.rdata_off
    ws_base = ws_ptr + op.ws_off

    # 1) Recurrent state (read-modify-write) vs workspace, rdata, scratch
    if _ranges_overlap(st_lo, _STATE_LAYER_BYTES, ws_base + _WS_SPAN_START, _WS_SPAN_BYTES) and any(
        _ranges_overlap(st_lo, _STATE_LAYER_BYTES, ws_base + o, s) for o, s, _ in _WS_ALL_SLICES
    ):
        return True
    if _ranges_overlap(st_lo, _STATE_LAYER_BYTES, rd_base + _RDATA_SPAN_START, _RDATA_SPAN_BYTES) and any(
        _ranges_overlap(st_lo, _STATE_LAYER_BYTES, rd_base + o, s) for o, s, _ in _RDATA_SLICES
    ):
        return True
    if scratch_bytes > 0 and _ranges_overlap(st_lo, _STATE_LAYER_BYTES, scratch_ptr, scratch_bytes):
        return True

    # 2) Workspace written slices (core_scratch, out) vs rdata slices
    if _ranges_overlap(ws_base + _WS_SPAN_START, _WS_SPAN_BYTES, rd_base + _RDATA_SPAN_START, _RDATA_SPAN_BYTES):
        for wo, ws, _ in _WS_WRITE_SLICES:
            for ro, rs, _ in _RDATA_SLICES:
                if _ranges_overlap(ws_base + wo, ws, rd_base + ro, rs):
                    return True

    # 3) Scratch (written/read) vs workspace and rdata slices
    if scratch_bytes > 0:
        if _ranges_overlap(scratch_ptr, scratch_bytes, ws_base + _WS_SPAN_START, _WS_SPAN_BYTES) and any(
            _ranges_overlap(scratch_ptr, scratch_bytes, ws_base + o, s) for o, s, _ in _WS_ALL_SLICES
        ):
            return True
        if _ranges_overlap(scratch_ptr, scratch_bytes, rd_base + _RDATA_SPAN_START, _RDATA_SPAN_BYTES) and any(
            _ranges_overlap(scratch_ptr, scratch_bytes, rd_base + o, s) for o, s, _ in _RDATA_SLICES
        ):
            return True

    return False


def _verify_offset_table(off_buf: _CudaBuffer, ops: Mapping[int, _DecGdnOp], torch, dev) -> str | None:
    need_bytes = _MIN_OFFSET_TABLE_LEN * 8
    if not _in_bounds(0, need_bytes, off_buf.nbytes, 8) or off_buf.ptr % 8 != 0:
        return "offset_table_out_of_bounds"
    base_t = _find_backing_tensor(off_buf.keepalive, torch)
    if base_t is None or not base_t.is_cuda or not base_t.is_contiguous() or base_t.device != dev:
        return "unverifiable_offset_table"
    base_ptr = int(base_t.data_ptr())
    base_nbytes = int(base_t.numel()) * int(base_t.element_size())
    delta = off_buf.ptr - base_ptr
    if delta < 0 or delta % 8 != 0 or delta + off_buf.nbytes > base_nbytes:
        return "unverifiable_offset_table"
    with torch.cuda.device(dev):
        if torch.cuda.is_current_stream_capturing():
            return "cannot_verify_offsets_during_capture"
    try:
        raw_u8 = base_t.detach().reshape(-1).view(torch.uint8)
        slice_u8 = raw_u8.narrow(0, delta, need_bytes)
        if int(slice_u8.data_ptr()) != off_buf.ptr:
            return "unverifiable_offset_table"
        host_i64 = slice_u8.cpu().view(torch.int64).tolist()
    except Exception:
        return "unverifiable_offset_table"
    if len(host_i64) < _MIN_OFFSET_TABLE_LEN:
        return "unverifiable_offset_table"
    for op in ops.values():
        if (
            host_i64[op.call_offsets + _RDATA_OFFSET_SLOT] != op.rdata_off
            or host_i64[op.call_offsets + _WS_OFFSET_SLOT] != op.ws_off
        ):
            return f"offset_table_mismatch_layer{op.layer_id}"
    return None


def _check_decgdn_metadata(runtime, specs, torch, dev):
    from . import common as _common

    cg, err = _common.validate_runtime_header(
        runtime, specs, torch, dev, expected_kernels=_EXPECTED_KERNEL_COUNT, expected_hash=_EXPECTED_SEMANTIC_HASH
    )
    if cg is None:
        return None, err
    if cg.get("distributed_device_dptr", False):
        return None, "distributed_not_supported"
    with torch.cuda.device(dev):
        if torch.cuda.is_current_stream_capturing():
            return None, "cannot_prepare_during_capture"
    ir_hash = getattr(getattr(runtime, "ir_module", None), "semantic_hash", None)
    if ir_hash is not None and ir_hash != _EXPECTED_SEMANTIC_HASH:
        return None, "manifest_mismatch"
    rb = getattr(runtime, "runtime_binding", None)
    if isinstance(rb, Mapping) and rb.get("runtime_dim_symbols"):
        return None, "unexpected_runtime_dim_symbols"
    cg_sig = cg.get("signature_arguments")
    sig = cg_sig if cg_sig is not None else (rb.get("signature") if isinstance(rb, Mapping) else None)
    valid_lens = (_EXPECTED_SIG_LEN,) if cg_sig is not None else (_EXPECTED_SIG_LEN - 1, _EXPECTED_SIG_LEN)
    if (
        not isinstance(sig, Sequence)
        or isinstance(sig, (str, bytes))
        or len(sig) not in valid_lens
        or "dim_tokens" in sig
        or any(sig[i] != n for i, n in _EXPECTED_SIG_NAMES.items() if i < len(sig))
    ):
        return None, "signature_mismatch"
    srcs = cg.get("program_sources")
    if (
        isinstance(srcs, list)
        and len(
            {
                e["source_sha256"]
                for e in srcs
                if isinstance(e, Mapping)
                and e.get("symbol") == _ENTRY_SYMBOL
                and isinstance(e.get("source_sha256"), str)
            }
        )
        != 1
    ):
        return None, "invalid_program_source_15"
    return cg, None


def _plan_decgdn_ops(specs, cg, vals: Sequence[int], expected_sdyn: set[int]):
    ops: dict[int, _DecGdnOp] = {}
    seen_layers: set[int] = set()
    for idx, spec in enumerate(specs):
        if not isinstance(spec, Mapping) or spec.get("entry_symbol") != _ENTRY_SYMBOL:
            continue
        grid, calls = spec.get("grid"), spec.get("calls")
        bnds, sdyn = spec.get("argument_bindings"), spec.get("dynamic_argument_indices")
        if (
            spec.get("requires_grid_wide_sync", False)
            or spec.get("dynamic_grid_expressions") is not None
            or not _valid_grid(grid, _EXPECTED_GRID)
            or spec.get("num_warps", cg.get("num_warps")) != _EXPECTED_NUM_WARPS
            or (calls is not None and list(calls) != [_EXPECTED_CALL])
            or not isinstance(bnds, Sequence)
            or len(bnds) != 8
            or not all(isinstance(b, Mapping) for b in bnds)
            or not isinstance(sdyn, Sequence)
            or isinstance(sdyn, (str, bytes))
            or not all(_is_int(i) for i in sdyn)
        ):
            return None, seen_layers, "invalid_entry15_spec"
        if any(
            bnds[p].get("kind") != "pointer"
            or bnds[p].get("dtype") != dt
            or bnds[p].get("source") != src
            or bnds[p].get("byte_offset") != 0
            or bnds[p].get("scope_stride_bytes", 0) != 0
            or "linear_source" in bnds[p]
            for p, src, dt in _POINTER_BINDINGS
        ) or any(bnds[p].get("kind") != "argument" or bnds[p].get("source") != src for p, src in _ARG_BINDINGS):
            return None, seen_layers, "invalid_entry15_bindings"
        b2, b6, b7 = bnds[2], bnds[6], bnds[7]
        lid, coff, dim_tok = b2.get("value"), b6.get("value"), b7.get("value")
        if (
            b2.get("kind") != "immediate"
            or b2.get("dtype") not in (None, "int32")
            or not _is_int(lid)
            or not (0 <= lid < _NUM_LINEAR_LAYERS)
            or b6.get("kind") != "immediate"
            or b6.get("dtype") not in (None, "int64")
            or not _is_int(coff)
            or coff != lid * _LINEAR_OFFSET_STEP
            or b7.get("kind") != "immediate"
            or b7.get("dtype") not in (None, "int32")
            or not _is_int(dim_tok)
            or dim_tok != _DECODE_TOKENS
        ):
            return None, seen_layers, "invalid_entry15_immediates"
        if len(sdyn) != len(set(sdyn)) or set(sdyn) != expected_sdyn or lid in seen_layers:
            return None, seen_layers, "invalid_entry15_layer_or_dynamic"
        rdata_off, ws_off = vals[coff + _RDATA_OFFSET_SLOT], vals[coff + _WS_OFFSET_SLOT]
        if rdata_off < 0 or rdata_off % 256 != 0 or ws_off < 0 or ws_off % 256 != 0:
            return None, seen_layers, f"invalid_entry15_offset_layer{lid}"
        seen_layers.add(lid)
        ops[idx] = _DecGdnOp(layer_id=lid, call_offsets=coff, rdata_off=rdata_off, ws_off=ws_off)
    return ops, seen_layers, None


def _validate_and_plan(runtime, specs, arguments, torch, dev):
    cg, err = _check_decgdn_metadata(runtime, specs, torch, dev)
    if cg is None:
        return None, err
    raw_dyn = cg.get("dynamic_argument_indices")
    if (
        not isinstance(raw_dyn, Sequence)
        or isinstance(raw_dyn, (str, bytes))
        or not all(_is_int(x) and 0 <= x < _EXPECTED_SIG_LEN for x in raw_dyn)
        or len(set(raw_dyn)) != len(raw_dyn)
    ):
        return None, "invalid_dynamic_indices"
    root_dyn = tuple(raw_dyn)
    dyn_pos = {r: p for p, r in enumerate(root_dyn)}
    if _OFFSETS_ROOT in dyn_pos:
        return None, "dynamic_offset_table"
    tables = cg.get("function_offset_tables")
    if (
        not isinstance(tables, Sequence)
        or isinstance(tables, (str, bytes))
        or not tables
        or not isinstance(tables[0], Mapping)
    ):
        return None, "invalid_offset_table"
    tbl = tables[0]
    vals = tbl.get("values")
    if (
        tbl.get("dtype") != "int64"
        or tbl.get("name") != "_flagmega_function_offsets"
        or tbl.get("linear_symbol") is not None
        or tbl.get("linear_strides") is not None
        or not isinstance(vals, Sequence)
        or isinstance(vals, (str, bytes))
        or len(vals) < _MIN_OFFSET_TABLE_LEN
        or not all(_is_int(v) and v >= 0 for v in vals)
    ):
        return None, "invalid_offset_table_entries"
    expected_sdyn = {pos for pos, src in _BOUND_SOURCES if src in dyn_pos}
    ops, seen_layers, err = _plan_decgdn_ops(specs, cg, vals, expected_sdyn)
    if err is not None or ops is None:
        return None, err
    if len(ops) != _NUM_LINEAR_LAYERS or seen_layers != set(range(_NUM_LINEAR_LAYERS)):
        return None, f"incomplete_coverage_entry15: found={len(seen_layers)}, need={_NUM_LINEAR_LAYERS}"
    if len(arguments) < _EXPECTED_SIG_LEN:
        return None, f"insufficient_arguments: got={len(arguments)}, need={_EXPECTED_SIG_LEN}"

    extracted: dict[int, _CudaBuffer] = {}
    for ridx in (_STATE1_ROOT, _RDATA_ROOT, _WS_ROOT, _OFFSETS_ROOT):
        buf = _extract_cuda_buffer(arguments[ridx], torch, dev)
        if buf is None:
            return None, f"invalid_root_buffer_{ridx}"
        extracted[ridx] = buf
    s1_buf, rd_buf, ws_buf, off_buf = (
        extracted[_STATE1_ROOT],
        extracted[_RDATA_ROOT],
        extracted[_WS_ROOT],
        extracted[_OFFSETS_ROOT],
    )
    if not _check_offsets(off_buf, len(vals)):
        return None, f"root_bounds_failed_21: dtype={off_buf.dtype}, bytes={off_buf.nbytes}, need={len(vals) * 8}"
    if (off_err := _verify_offset_table(off_buf, ops, torch, dev)) is not None:
        return None, off_err
    if not _check_state1(s1_buf, arguments[_STATE1_ROOT], _NUM_LINEAR_LAYERS - 1, torch):
        return None, f"root_bounds_failed_2: dtype={s1_buf.dtype}, bytes={s1_buf.nbytes}"
    for op in ops.values():
        if not _check_rdata(rd_buf, arguments[_RDATA_ROOT], op.rdata_off):
            return None, f"root_bounds_failed_18_layer{op.layer_id}"
        if not _check_ws(ws_buf, arguments[_WS_ROOT], op.ws_off, torch):
            return None, f"root_bounds_failed_19_layer{op.layer_id}"
        if _op_has_overlap(s1_buf.ptr, rd_buf.ptr, ws_buf.ptr, op, 0, 0):
            return None, f"root_overlap_layer{op.layer_id}"
    static_bufs = {ridx: buf for ridx, buf in extracted.items() if ridx != _OFFSETS_ROOT and ridx not in dyn_pos}
    return (len(root_dyn), dyn_pos, static_bufs, ops, s1_buf.ptr, rd_buf.ptr, ws_buf.ptr), None


class _DecGdnLaunchPeer(NativeSequencePeer):
    sequence_kind = SequenceKind.GDN

    def __init__(self, wrapped: object, adapter: _DecGdnAdapter, op: _DecGdnOp) -> None:
        self._wrapped, self._adapter, self._op = wrapped, adapter, op

    def __getattr__(self, name: str):
        return getattr(self._wrapped, name)

    def launch(self, *args, stream=None, **kwargs) -> None:
        if not self._adapter.try_launch(self._op, args, stream, kwargs):
            self._wrapped.launch(*args, stream=stream, **kwargs)


class _DecGdnAdapter:
    def __init__(
        self,
        runtime,
        torch,
        dev,
        lib_tuple,
        cfg: int,
        stats: DecGdnStats,
        plan,
        scratch_buf: object | None,
        scratch_ptr: int,
        scratch_bytes: int,
    ) -> None:
        self._rt_ref = weakref.ref(runtime)
        self._torch, self._dev = torch, dev
        self._cdll, self._pfn = lib_tuple[0], lib_tuple[2]
        self._cfg = cfg
        self.stats = stats
        self._arity, self._dyn_pos, self._static, self._ops = plan[:4]
        self._s1_dyn = _STATE1_ROOT in self._dyn_pos
        self._rd_dyn = _RDATA_ROOT in self._dyn_pos
        self._ws_dyn = _WS_ROOT in self._dyn_pos
        self._any_dyn = self._s1_dyn or self._rd_dyn or self._ws_dyn
        self._scratch = scratch_buf
        self._scratch_ptr = scratch_ptr
        self._scratch_cptr = ctypes.c_void_p(scratch_ptr)
        self._scratch_bytes = scratch_bytes
        self._uninstalled = False
        self._peers: dict[int, _DecGdnLaunchPeer] = {}

    def wrap(self, index: int, program: object) -> object:
        op = self._ops.get(index)
        if op is None:
            return program
        peer = _DecGdnLaunchPeer(program, self, op)
        self._peers[index] = peer
        self.stats.registered += 1
        return peer

    def _fb(self, reason: str, *, disabled: bool = False) -> bool:
        self.stats.fallbacks += 1
        self.stats.disabled_fallbacks += int(disabled)
        self.stats.last_fallback_reason = reason
        self.stats.fallback_reasons[reason] = self.stats.fallback_reasons.get(reason, 0) + 1
        return False

    def _buf(self, ridx: int, args: tuple[object, ...]) -> tuple[_CudaBuffer | None, object]:
        pos = self._dyn_pos.get(ridx)
        if pos is None:
            return self._static.get(ridx), None
        raw = args[pos]
        return _extract_cuda_buffer(raw, self._torch, self._dev), raw

    def try_launch(self, op: _DecGdnOp, args: tuple[object, ...], stream, kwargs: dict[str, object]) -> bool:
        from . import common as _common

        if self._uninstalled:
            return False
        if self._scratch_bytes > 0 and (self._scratch is None or self._scratch_ptr <= 0 or self._scratch_ptr % 16 != 0):
            return self._fb("invalid_scratch")
        kwargs_ok = not kwargs or set(kwargs) == {"grid"}
        if kwargs_ok and kwargs and kwargs["grid"] is not None and not _valid_grid(kwargs["grid"], _EXPECTED_GRID):
            return self._fb("unexpected_grid")
        sh, capturing, err, disabled = _common.resolve_launch_stream(
            self._torch,
            self._dev,
            stream,
            uninstalled=self._uninstalled,
            enabled=self.stats.enabled,
            arity_ok=len(args) == self._arity,
            kwargs_ok=kwargs_ok,
        )
        if err is not None or sh is None:
            return self._fb(err or "invalid_stream", disabled=disabled)

        s1, s1_raw = self._buf(_STATE1_ROOT, args)
        if s1 is None or (self._s1_dyn and not _check_state1(s1, s1_raw, _NUM_LINEAR_LAYERS - 1, self._torch)):
            return self._fb("invalid_state1")
        rd, rd_raw = self._buf(_RDATA_ROOT, args)
        if rd is None or (self._rd_dyn and not _check_rdata(rd, rd_raw, op.rdata_off)):
            return self._fb("invalid_rdata")
        ws, ws_raw = self._buf(_WS_ROOT, args)
        if ws is None or (self._ws_dyn and not _check_ws(ws, ws_raw, op.ws_off, self._torch)):
            return self._fb("invalid_workspace")
        if self._any_dyn and _op_has_overlap(s1.ptr, rd.ptr, ws.ptr, op, self._scratch_ptr, self._scratch_bytes):
            return self._fb("buffer_overlap")

        rc = self._pfn(
            self._cfg,
            ctypes.c_void_p(s1.ptr),
            op.layer_id,
            _DECODE_TOKENS,
            ctypes.c_void_p(rd.ptr),
            op.rdata_off,
            ctypes.c_void_p(ws.ptr),
            op.ws_off,
            self._scratch_cptr,
            self._scratch_bytes,
            ctypes.c_void_p(sh),
        )
        if rc != 0:
            raise RuntimeError(f"MR100 q4_decgdn_decode failed (layer={op.layer_id}, cfg={self._cfg}, rc={rc})")
        self.stats.launched += 1
        if capturing:
            self.stats.captured += 1
        return True

    def uninstall(self) -> None:
        from . import common as _common

        self._uninstalled = True
        _common.unlink_peers_from_runtime(self._rt_ref(), self._peers, _EXPECTED_KERNEL_COUNT)
        self._peers.clear()
        self._static.clear()
        self._scratch = None
        self._scratch_ptr = 0
        self._scratch_cptr = ctypes.c_void_p(0)


class _CompositeAdapter:
    def __init__(self, base: object, child: _DecGdnAdapter) -> None:
        self._base, self.decgdn_adapter = base, child

    def __getattr__(self, name: str):
        return getattr(self._base, name)

    def wrap(self, index: int, entry: object) -> object:
        return self.decgdn_adapter.wrap(index, self._base.wrap(index, entry))


def _prepare_decgdn_adapter(runtime, specs, arguments, *, device, lib_tuple, cfg: int, stats: DecGdnStats):
    manifest = getattr(runtime, "manifest", None)
    if len(specs) != _EXPECTED_KERNEL_COUNT or not isinstance(manifest, Mapping):
        return None
    t, p = manifest.get("target"), manifest.get("platform")
    if (
        (t is not None and t != _EXPECTED_PLATFORM)
        or (p is not None and p != _EXPECTED_PLATFORM)
        or (t != _EXPECTED_PLATFORM and p != _EXPECTED_PLATFORM)
    ):
        return None
    from flagmega.runtime.entries.tensor_abi import _torch

    torch = _torch()
    dev = _resolve_device(torch, device)
    if dev is None:
        stats.prepare_skips += 1
        stats.skip_reason = "cuda_device_unavailable"
        return None
    plan, reason = _validate_and_plan(runtime, specs, arguments, torch, dev)
    if plan is None:
        stats.prepare_skips += 1
        stats.skip_reason = reason or "contract_validation_failed"
        return None

    sbytes = int(lib_tuple[1](cfg, _DECODE_TOKENS))
    min_sbytes = _MIN_SPLIT_SCRATCH_BYTES if cfg in _SCRATCH_CFGS else 0
    if sbytes < min_sbytes or sbytes > _SCRATCH_BUDGET_BYTES:
        stats.prepare_skips += 1
        stats.skip_reason = "invalid_scratch_bytes"
        return None

    scratch_buf: object | None = None
    scratch_ptr = 0
    if sbytes > 0:
        alloc = _alloc_scratch(torch, dev, sbytes)
        if alloc is None:
            stats.prepare_skips += 1
            stats.skip_reason = "scratch_allocation_failed"
            return None
        scratch_buf, scratch_ptr = alloc
        s1_ptr, rd_ptr, ws_ptr = plan[4], plan[5], plan[6]
        for op in plan[3].values():
            if _op_has_overlap(s1_ptr, rd_ptr, ws_ptr, op, scratch_ptr, sbytes):
                stats.prepare_skips += 1
                stats.skip_reason = f"scratch_overlap_layer{op.layer_id}"
                return None

    stats.scratch_bytes = sbytes
    stats.skip_reason = None
    return _DecGdnAdapter(runtime, torch, dev, lib_tuple, cfg, stats, plan, scratch_buf, scratch_ptr, sbytes)


@contextmanager
def install_decgdn(lib_path: str | PathLike[str], cfg: int = 0) -> Iterator[DecGdnStats]:
    """Temporarily hook MR-V100 decode GDN entry #15 (30 layers) to `q4_decgdn_decode`.

    Args:
        lib_path: Path to compiled `libq4_decgdn.so` exporting
            `q4_decgdn_scratch_bytes_for_cfg` and `q4_decgdn_decode`.
        cfg: Kernel configuration in `{0, 1, 2, 3, 4, 5}`.

    Yields:
        `DecGdnStats` with live `enabled` toggle, registration/launch/capture/fallback
        counters, `scratch_bytes`, and prepare/fallback diagnostics.
    """
    if not _is_int(cfg) or cfg not in _VALID_CFGS:
        raise ValueError(f"cfg must be one of {_VALID_CFGS}; got {cfg!r}")
    resolved = Path(lib_path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"MR100 decode GDN native library not found: {resolved}")
    lib_tuple = _load_library(resolved)
    stats = DecGdnStats(cfg=cfg, enabled=True)

    refs: list[weakref.ref[_DecGdnAdapter]] = []
    from flagmega.runtime.backends.triton import runtime as triton_rt

    prev_prepare = triton_rt.prepare_native_prefill
    active = True

    def _hooked_prepare(runtime, specs, arguments, *, device):
        base = prev_prepare(runtime, specs, arguments, device=device)
        if not active:
            return base
        decgdn = _prepare_decgdn_adapter(
            runtime,
            specs,
            arguments,
            device=device,
            lib_tuple=lib_tuple,
            cfg=cfg,
            stats=stats,
        )
        if decgdn is None:
            return base
        refs.append(weakref.ref(decgdn))
        return decgdn if base is None else _CompositeAdapter(base, decgdn)

    triton_rt.prepare_native_prefill = _hooked_prepare
    try:
        yield stats
    finally:
        active = False
        if triton_rt.prepare_native_prefill is _hooked_prepare:
            triton_rt.prepare_native_prefill = prev_prepare
        for ref in refs:
            if (adapter := ref()) is not None:
                adapter.uninstall()
        refs.clear()
