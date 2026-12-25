# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Standalone MR-V100 real-model 2048-token prefill HC fusion hook."""

from __future__ import annotations

import ctypes
import ctypes.util
import weakref
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path

from flagmega.runtime.backends.triton.mr100_adapters.bindings import CALLS, PREFILL_HASH

HC_MODE_FL = 0
HC_MODE_FM_COMPAT = 1

_HC_OUT_BF16 = 0
_HC_OUT_FP32 = 1
_CUDA_MEMCPY_D2D = 3

_EXPECTED_SCHEMA = "flagmega.kernel-programs/v6-structured"
_EXPECTED_PLATFORM = "iluvatar-mr100"
_EXPECTED_DEVICE_PREFIX = "Iluvatar MR-V100"
_EXPECTED_KERNEL_COUNT = 3049
_EXPECTED_SEMANTIC_HASH = PREFILL_HASH

_PREFILL_TOKENS = 2048
_HC_GROUPS = 4
_HC_DIM = 2048
_HC_EPS = 1e-6

_NUM_LIN_LAYERS = 30
_NUM_QSA_LAYERS = 10
_MIN_OFFSET_TABLE_LEN = 170
_LIN_OFFSET_STEP = 5
_QSA_OFFSET_BASE = 150
_QSA_OFFSET_STEP = 2

_LIN_HEADER_BYTES = 32768
_QSA_WS_BASE = 49408
_QSA_HEADER_BYTES = 131072
_QSA_DATA_BASE = _QSA_WS_BASE + _QSA_HEADER_BYTES  # 180480
_QSA_STREAMS_OFF = _QSA_DATA_BASE + _PREFILL_TOKENS * 119296
_QSA_W_BASE = 23596357888
_QSA_W_STRIDE = 262144
_HC_W_MLP_DELTA = 32768

_NORM_IO_BYTES = _PREFILL_TOKENS * _HC_GROUPS * _HC_DIM * 2  # 33,554,432
_NORM_W_BYTES = _HC_GROUPS * _HC_DIM * 4  # 32,768
_MIX_IN_BYTES = _PREFILL_TOKENS * _HC_GROUPS * _HC_DIM * 2  # 33,554,432
_MIX_OUT_BF16_BYTES = _PREFILL_TOKENS * _HC_DIM * 2  # 8,388,608
_MIX_OUT_FP32_BYTES = _PREFILL_TOKENS * _HC_DIM * 4  # 16,777,216
_SCRATCH_BYTES = _MIX_OUT_FP32_BYTES  # 16 MB staging buffer for aliased mix4 outputs

_RDATA_ROOT, _WS_ROOT, _OFFSETS_ROOT, _TOKENS_ROOT = 18, 19, 21, 22
_EXPECTED_SIG_NAMES = {
    1: "gdn_state_0",
    2: "gdn_state_1",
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

_LIN_POINTER_BINDINGS = ((0, 1, "bfloat16"), (1, 2, "float32"))
_LIN_ARG_BINDINGS = ((3, _TOKENS_ROOT), (4, _OFFSETS_ROOT), (5, _RDATA_ROOT), (6, _WS_ROOT))
_LIN_BOUND_SOURCES = tuple((p, s) for p, s, _ in _LIN_POINTER_BINDINGS) + _LIN_ARG_BINDINGS

_QSA_POINTER_BINDINGS = (
    (0, 3, "bfloat16"),
    (1, 4, "int32"),
    (2, 5, "int32"),
    (3, 6, "int64"),
    (4, 7, "int32"),
    (6, 8, "bfloat16"),
    (7, 9, "int32"),
    (8, 10, "int32"),
    (9, 11, "int64"),
    (10, 12, "int32"),
    (12, 20, "uint8"),
)
_QSA_ARG_BINDINGS = ((13, _TOKENS_ROOT), (14, _OFFSETS_ROOT), (15, _RDATA_ROOT), (16, _WS_ROOT))
_QSA_BOUND_SOURCES = tuple((p, s) for p, s, _ in _QSA_POINTER_BINDINGS) + _QSA_ARG_BINDINGS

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

_MODE_NAMES = {HC_MODE_FL: "fl", HC_MODE_FM_COMPAT: "fm_compat"}
_MODE_STR_MAP = {
    "fl": HC_MODE_FL,
    "hc_mode_fl": HC_MODE_FL,
    "0": HC_MODE_FL,
    "fm_compat": HC_MODE_FM_COMPAT,
    "compat": HC_MODE_FM_COMPAT,
    "hc_mode_fm_compat": HC_MODE_FM_COMPAT,
    "1": HC_MODE_FM_COMPAT,
}


@dataclass(frozen=True)
class _ChainTemplate:
    kind: str
    family: str  # "linear" or "qsa"
    op_type: str  # "norm" or "mix"
    steps: tuple[tuple[str, str, int], ...]  # (entry_symbol, expected_call, grid_mult)
    out_dtype: int = _HC_OUT_BF16
    expect_stage: bool = False
    follow_symbol: str | None = None
    follow_call: str | None = None


_CHAIN_TEMPLATES = (
    _ChainTemplate(
        kind="lin_attn_norm",
        family="linear",
        op_type="norm",
        steps=(
            ("flagmega_main_program_3", "n3", 4),
            ("flagmega_main_program_4", "n6.vectorized.compute", 8),
            ("flagmega_main_program_5", "n11", 64),
            ("flagmega_main_program_6", CALLS["LINEAR_ATTN_HC_NORM_PROPAGATED_CAST"], 64),
        ),
    ),
    _ChainTemplate(
        kind="lin_attn_mix",
        family="linear",
        op_type="mix",
        out_dtype=_HC_OUT_BF16,
        expect_stage=True,
        steps=(
            ("flagmega_main_program_13", "n20.vectorized.compute", 32),
            ("flagmega_main_program_14", "n22.vectorized.compute", 32),
            ("flagmega_main_program_15", "n24", 16),
            ("flagmega_main_program_16", "n26", 16),
            ("flagmega_main_program_17", CALLS["LINEAR_ATTN_HC_MIXED_PROPAGATED_CAST"], 16),
        ),
    ),
    _ChainTemplate(
        kind="lin_mlp_norm",
        family="linear",
        op_type="norm",
        steps=(
            ("flagmega_main_program_33", "n47", 4),
            ("flagmega_main_program_34", "n50.vectorized.compute", 8),
            ("flagmega_main_program_35", "n55", 64),
            ("flagmega_main_program_36", CALLS["LINEAR_MLP_HC_NORM_PROPAGATED_CAST"], 64),
        ),
    ),
    _ChainTemplate(
        kind="lin_mlp_mix",
        family="linear",
        op_type="mix",
        out_dtype=_HC_OUT_FP32,
        expect_stage=False,
        steps=(
            ("flagmega_main_program_49", "n64.vectorized.compute", 32),
            ("flagmega_main_program_50", "n66.vectorized.compute", 32),
            ("flagmega_main_program_51", "n68", 16),
            ("flagmega_main_program_52", "n70", 16),
            ("flagmega_main_program_53", "n71.vectorized.compute", 16),
        ),
    ),
    _ChainTemplate(
        kind="qsa_attn_norm",
        family="qsa",
        op_type="norm",
        steps=(
            ("flagmega_main_program_97", "n169", 4),
            ("flagmega_main_program_98", "n172.vectorized.compute", 8),
            ("flagmega_main_program_99", "n177", 64),
            ("flagmega_main_program_100", CALLS["QSA_ATTN_HC_NORM_PROPAGATED_CAST"], 64),
        ),
    ),
    _ChainTemplate(
        kind="qsa_attn_mix",
        family="qsa",
        op_type="mix",
        out_dtype=_HC_OUT_BF16,
        expect_stage=False,
        steps=(
            ("flagmega_main_program_107", "n186.vectorized.compute", 32),
            ("flagmega_main_program_108", "n188.vectorized.compute", 32),
            ("flagmega_main_program_109", "n190", 16),
            ("flagmega_main_program_110", "n192", 16),
            ("flagmega_main_program_111", CALLS["QSA_ATTN_HC_MIXED_PROPAGATED_CAST"], 16),
        ),
    ),
    _ChainTemplate(
        kind="qsa_mlp_norm",
        family="qsa",
        op_type="norm",
        steps=(
            ("flagmega_main_program_144", "n249", 4),
            ("flagmega_main_program_145", "n252.vectorized.compute", 8),
            ("flagmega_main_program_146", "n257", 64),
            ("flagmega_main_program_147", CALLS["QSA_MLP_HC_NORM_PROPAGATED_CAST"], 64),
        ),
    ),
    _ChainTemplate(
        kind="qsa_mlp_mix",
        family="qsa",
        op_type="mix",
        out_dtype=_HC_OUT_FP32,
        expect_stage=True,
        follow_symbol="flagmega_main_program_165",
        follow_call=CALLS["QSA_MLP_HC_MIXED"],
        steps=(
            ("flagmega_main_program_160", "n266.vectorized.compute", 32),
            ("flagmega_main_program_161", "n268.vectorized.compute", 32),
            ("flagmega_main_program_162", "n270", 16),
            ("flagmega_main_program_163", "n272", 16),
            ("flagmega_main_program_164", "n273.vectorized.compute", 16),
        ),
    ),
)

_TEMPLATE_BY_HEAD = {t.steps[0][0]: t for t in _CHAIN_TEMPLATES}
_ALL_HOOKED_SYMBOLS = frozenset(sym for t in _CHAIN_TEMPLATES for sym, _, _ in t.steps)
_EXPECTED_CHAIN_COUNT = _NUM_LIN_LAYERS * 4 + _NUM_QSA_LAYERS * 4  # 160
_EXPECTED_HOOKED_KERNELS = _NUM_LIN_LAYERS * 18 + _NUM_QSA_LAYERS * 18  # 720


@dataclass
class HcStats:
    """Diagnostic counters and live toggle (`enabled`) for with/without HC on one backend."""

    mode: int = HC_MODE_FL
    mode_name: str = "fl"
    enabled: bool = True
    registered: int = 0
    registered_chains: int = 0
    registered_norm_chains: int = 0
    registered_mix_chains: int = 0
    staged_mix_chains: int = 0
    launched: int = 0
    launched_norm: int = 0
    launched_mix: int = 0
    staged_copies: int = 0
    skipped_kernels: int = 0
    fallbacks: int = 0
    disabled_fallbacks: int = 0
    interrupted_chains: int = 0
    prepare_skips: int = 0
    scratch_bytes: int = 0
    copy_backend: str | None = None
    skip_reason: str | None = None
    last_fallback_reason: str | None = None
    launched_by_chain: dict[str, int] = field(default_factory=dict)
    fallbacks_by_chain: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class _CudaBuffer:
    ptr: int
    nbytes: int
    dtype: str
    device: object
    keepalive: object
    tensor: object | None = None
    tensor_delta: int = 0


@dataclass(frozen=True)
class _HcChainOp:
    chain_id: int
    kind: str
    family: str
    op_type: str
    layer_id: int
    call_offsets: int
    grids: tuple[tuple[int, int, int], ...]
    in0_off: int  # workspace byte offset: x (norm) or xn (mix)
    in1_off: int  # rdata byte offset w (norm) or workspace byte offset gate (mix)
    out_off: int  # workspace byte offset: y (norm) or out (mix)
    out_bytes: int
    out_dtype: int
    needs_stage: bool


@dataclass(frozen=True)
class _HcStepRef:
    chain: _HcChainOp
    step: int


def _is_int(v: object) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _normalize_mode(mode: int | str) -> tuple[int, str]:
    if _is_int(mode) and mode in _MODE_NAMES:
        return mode, _MODE_NAMES[mode]
    if isinstance(mode, str):
        key = mode.strip().lower()
        if key in _MODE_STR_MAP:
            m = _MODE_STR_MAP[key]
            return m, _MODE_NAMES[m]
    raise ValueError(f"mode must be 0/'fl' or 1/'fm_compat'; got {mode!r}")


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


def _ranges_overlap(a_off: int, a_sz: int, b_off: int, b_sz: int) -> bool:
    return a_off < b_off + b_sz and b_off < a_off + a_sz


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


def _extract_cuda_buffer(obj: object, torch, dev, *, _depth: int = 0) -> _CudaBuffer | None:
    if obj is None or _depth > 4:
        return None
    if isinstance(obj, torch.Tensor):
        if not obj.is_cuda or not obj.is_contiguous() or obj.device != dev:
            return None
        dt, ptr, nb = _norm_dtype(obj.dtype), int(obj.data_ptr()), int(obj.numel()) * int(obj.element_size())
        return _CudaBuffer(ptr, nb, dt, dev, obj, obj, 0) if (dt and ptr > 0 and nb > 0) else None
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
        odt = getattr(obj, "dtype", None)
        dt = _norm_dtype(odt) if odt is not None else inner.dtype
        tdelta = inner.tensor_delta + delta if inner.tensor is not None else 0
        return _CudaBuffer(ptr, raw_nb or avail, dt, dev, (obj, inner.keepalive), inner.tensor, tdelta) if dt else None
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


def _alloc_scratch(torch, dev, nbytes: int) -> tuple[object, int] | None:
    buf = torch.empty(nbytes, dtype=torch.uint8, device=dev)
    if (
        buf.is_cuda
        and buf.is_contiguous()
        and buf.device == dev
        and int(buf.data_ptr()) > 0
        and int(buf.data_ptr()) % 16 == 0
    ):
        return buf, int(buf.data_ptr())
    buf = torch.empty(nbytes + 15, dtype=torch.uint8, device=dev)
    if not buf.is_cuda or not buf.is_contiguous() or buf.device != dev or int(buf.data_ptr()) <= 0:
        return None
    buf = buf.narrow(0, (-int(buf.data_ptr())) & 15, nbytes)
    ptr = int(buf.data_ptr())
    return (buf, ptr) if (ptr > 0 and ptr % 16 == 0) else None


def _resolve_cuda_memcpy_async(cdll):
    from contextlib import suppress

    candidates = [cdll]
    lib_names: list[str] = []
    found = ctypes.util.find_library("cudart")
    if found:
        lib_names.append(found)
    if "libcudart.so" not in lib_names:
        lib_names.append("libcudart.so")
    for name in lib_names:
        with suppress(OSError):
            candidates.append(ctypes.CDLL(name))
    for lib in candidates:
        fn = getattr(lib, "cudaMemcpyAsync", None)
        if fn is not None:
            fn.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p)
            fn.restype = ctypes.c_int
            return fn, lib
    return None, None


def _load_library(path: Path):
    cdll = ctypes.CDLL(str(path))
    norm_fn = cdll.q4_hc_group_rmsnorm
    norm_fn.argtypes = (
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    )
    norm_fn.restype = ctypes.c_int
    mix_fn = cdll.q4_hc_sigmoid_mix4
    mix_fn.argtypes = (
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    )
    mix_fn.restype = ctypes.c_int
    cpy_fn, cpy_lib = _resolve_cuda_memcpy_async(cdll)
    return cdll, norm_fn, mix_fn, cpy_fn, cpy_lib


def _valid_dynamic_grid(dgrid: object, expected_mult: int) -> bool:
    if dgrid is None:
        return True
    if not isinstance(dgrid, Sequence) or isinstance(dgrid, (str, bytes)) or len(dgrid) != 3:
        return False
    if not (_is_int(dgrid[1]) and dgrid[1] == 1 and _is_int(dgrid[2]) and dgrid[2] == 1):
        return False
    expr = dgrid[0]
    if not isinstance(expr, Mapping) or expr.get("kind") != "expr" or expr.get("op") != "mul":
        return False
    ops = expr.get("operands")
    if (
        not isinstance(ops, Sequence)
        or isinstance(ops, (str, bytes))
        or len(ops) != 2
        or not all(isinstance(x, Mapping) for x in ops)
    ):
        return False
    sym = [x for x in ops if x.get("kind") == "symbolic"]
    fix = [x for x in ops if x.get("kind") == "fixed"]
    if len(sym) != 1 or len(fix) != 1:
        return False
    lo, hi, val = sym[0].get("minimum"), sym[0].get("maximum"), fix[0].get("value")
    return (
        sym[0].get("name") == "tokens"
        and _is_int(lo)
        and _is_int(hi)
        and lo <= _PREFILL_TOKENS <= hi
        and _is_int(val)
        and val == expected_mult
    )


def _check_offsets_buf(b: _CudaBuffer, entries: int) -> bool:
    return b.dtype == "int64" and b.ptr % 8 == 0 and b.nbytes >= entries * 8


def _check_pool(b: _CudaBuffer) -> bool:
    return b.dtype in _RAW_POOL_DTYPES and b.ptr % 16 == 0


def _check_chain_bounds(chain: _HcChainOp, ws: _CudaBuffer, rd: _CudaBuffer | None) -> bool:
    if not _check_pool(ws):
        return False
    if chain.op_type == "norm":
        if rd is None or not _check_pool(rd):
            return False
        if not (
            _in_bounds(chain.in0_off, _NORM_IO_BYTES, ws.nbytes, 16)
            and _in_bounds(chain.out_off, _NORM_IO_BYTES, ws.nbytes, 16)
            and _in_bounds(chain.in1_off, _NORM_W_BYTES, rd.nbytes, 16)
        ):
            return False
        x_ptr, w_ptr, y_ptr = ws.ptr + chain.in0_off, rd.ptr + chain.in1_off, ws.ptr + chain.out_off
        return not _ranges_overlap(x_ptr, _NORM_IO_BYTES, y_ptr, _NORM_IO_BYTES) and not _ranges_overlap(
            w_ptr, _NORM_W_BYTES, y_ptr, _NORM_IO_BYTES
        )
    if not (
        _in_bounds(chain.in0_off, _MIX_IN_BYTES, ws.nbytes, 16)
        and _in_bounds(chain.in1_off, _MIX_IN_BYTES, ws.nbytes, 16)
        and _in_bounds(chain.out_off, chain.out_bytes, ws.nbytes, 16)
    ):
        return False
    if not chain.needs_stage:
        xn_ptr, g_ptr, o_ptr = ws.ptr + chain.in0_off, ws.ptr + chain.in1_off, ws.ptr + chain.out_off
        if _ranges_overlap(o_ptr, chain.out_bytes, xn_ptr, _MIX_IN_BYTES) or _ranges_overlap(
            o_ptr, chain.out_bytes, g_ptr, _MIX_IN_BYTES
        ):
            return False
    return True


def _validate_step_spec(
    spec: Mapping,
    cg: Mapping,
    family: str,
    expected_sym: str,
    expected_call: str,
    grid_mult: int,
    expected_lin_sdyn: set[int],
    expected_qsa_sdyn: set[int],
) -> tuple[int, int] | None:
    if spec.get("entry_symbol") != expected_sym or spec.get("requires_grid_wide_sync", False):
        return None
    expected_grid = (_PREFILL_TOKENS * grid_mult, 1, 1)
    grid, calls = spec.get("grid"), spec.get("calls")
    bnds, sdyn = spec.get("argument_bindings"), spec.get("dynamic_argument_indices")
    if (
        not isinstance(grid, Sequence)
        or isinstance(grid, (str, bytes))
        or tuple(grid) != expected_grid
        or not _valid_dynamic_grid(spec.get("dynamic_grid_expressions"), grid_mult)
        or spec.get("num_warps", cg.get("num_warps")) != 4
        or (calls is not None and list(calls) != [expected_call])
        or not isinstance(bnds, Sequence)
        or not all(isinstance(b, Mapping) for b in bnds)
        or not isinstance(sdyn, Sequence)
        or isinstance(sdyn, (str, bytes))
        or not all(_is_int(i) for i in sdyn)
        or len(sdyn) != len(set(sdyn))
    ):
        return None
    if family == "linear":
        if len(bnds) != 8 or set(sdyn) != expected_lin_sdyn:
            return None
        if any(
            bnds[p].get("kind") != "pointer"
            or bnds[p].get("dtype") != dt
            or bnds[p].get("source") != src
            or bnds[p].get("byte_offset") != 0
            or bnds[p].get("scope_stride_bytes", 0) != 0
            or "linear_source" in bnds[p]
            for p, src, dt in _LIN_POINTER_BINDINGS
        ) or any(bnds[p].get("kind") != "argument" or bnds[p].get("source") != src for p, src in _LIN_ARG_BINDINGS):
            return None
        b2, b7 = bnds[2], bnds[7]
        lid, coff = b2.get("value"), b7.get("value")
        if (
            b2.get("kind") != "immediate"
            or b2.get("dtype") not in (None, "int32")
            or not _is_int(lid)
            or not (0 <= lid < _NUM_LIN_LAYERS)
            or b7.get("kind") != "immediate"
            or b7.get("dtype") not in (None, "int64")
            or not _is_int(coff)
            or coff != lid * _LIN_OFFSET_STEP
        ):
            return None
        return lid, coff
    if len(bnds) != 18 or set(sdyn) != expected_qsa_sdyn:
        return None
    if any(
        bnds[p].get("kind") != "pointer"
        or bnds[p].get("dtype") != dt
        or bnds[p].get("source") != src
        or bnds[p].get("byte_offset") != 0
        or bnds[p].get("scope_stride_bytes", 0) != 0
        or "linear_source" in bnds[p]
        for p, src, dt in _QSA_POINTER_BINDINGS
    ) or any(bnds[p].get("kind") != "argument" or bnds[p].get("source") != src for p, src in _QSA_ARG_BINDINGS):
        return None
    b5, b11, b17 = bnds[5], bnds[11], bnds[17]
    lid, adv, coff = b5.get("value"), b11.get("value"), b17.get("value")
    if (
        b5.get("kind") != "immediate"
        or b5.get("dtype") not in (None, "int32")
        or not _is_int(lid)
        or not (0 <= lid < _NUM_QSA_LAYERS)
        or b11.get("kind") != "immediate"
        or b11.get("dtype") not in (None, "bool")
        or not isinstance(adv, bool)
        or adv != (lid == _NUM_QSA_LAYERS - 1)
        or b17.get("kind") != "immediate"
        or b17.get("dtype") not in (None, "int64")
        or not _is_int(coff)
        or coff != _QSA_OFFSET_BASE + lid * _QSA_OFFSET_STEP
    ):
        return None
    return lid, coff


def _build_chain_op(
    chain_id: int,
    tmpl: _ChainTemplate,
    lid: int,
    coff: int,
    vals: Sequence[int],
    strides: Sequence[int],
) -> tuple[_HcChainOp | None, str | None]:
    grids = tuple((_PREFILL_TOKENS * mult, 1, 1) for _, _, mult in tmpl.steps)
    tok = _PREFILL_TOKENS
    if tmpl.family == "linear":
        if strides[coff + 2] != 0:
            return None, "nonzero_linear_weight_stride"
        streams_off = vals[coff] + tok * strides[coff]
        w_base = vals[coff + 2]
        ws_off = vals[coff + 4] + tok * strides[coff + 4]
        data_base = ws_off + _LIN_HEADER_BYTES
        if streams_off < 0 or w_base < 0 or ws_off < 0:
            return None, "negative_linear_offset"
        if tmpl.kind == "lin_attn_norm":
            in0, in1, out, out_b, stage = streams_off, w_base, data_base + tok * 65536, _NORM_IO_BYTES, False
        elif tmpl.kind == "lin_attn_mix":
            in0, in1, out, out_b = (
                data_base + tok * 65536,
                data_base + tok * 34048,
                data_base + tok * 34048,
                _MIX_OUT_BF16_BYTES,
            )
            stage = _ranges_overlap(out, out_b, in0, _MIX_IN_BYTES) or _ranges_overlap(out, out_b, in1, _MIX_IN_BYTES)
        elif tmpl.kind == "lin_mlp_norm":
            in0, in1, out, out_b, stage = (
                data_base + tok * 98304,
                w_base + _HC_W_MLP_DELTA,
                data_base + tok * 16384,
                _NORM_IO_BYTES,
                False,
            )
        elif tmpl.kind == "lin_mlp_mix":
            in0, in1, out, out_b = (
                data_base + tok * 16384,
                data_base + tok * 65536,
                data_base + tok * 90112,
                _MIX_OUT_FP32_BYTES,
            )
            stage = _ranges_overlap(out, out_b, in0, _MIX_IN_BYTES) or _ranges_overlap(out, out_b, in1, _MIX_IN_BYTES)
        else:
            return None, "unknown_chain_kind"
    else:
        w_base = _QSA_W_BASE + lid * _QSA_W_STRIDE
        if strides[coff + 1] != 0 or vals[coff + 1] != w_base:
            return None, "qsa_weight_offset_mismatch"
        data_base = _QSA_DATA_BASE
        if tmpl.kind == "qsa_attn_norm":
            in0, in1, out, out_b, stage = _QSA_STREAMS_OFF, w_base, data_base + tok * 32768, _NORM_IO_BYTES, False
        elif tmpl.kind == "qsa_attn_mix":
            in0, in1, out, out_b = (
                data_base + tok * 32768,
                data_base + tok * 49152,
                data_base + tok * 25344,
                _MIX_OUT_BF16_BYTES,
            )
            stage = _ranges_overlap(out, out_b, in0, _MIX_IN_BYTES) or _ranges_overlap(out, out_b, in1, _MIX_IN_BYTES)
        elif tmpl.kind == "qsa_mlp_norm":
            in0, in1, out, out_b, stage = (
                data_base + tok * 98304,
                w_base + _HC_W_MLP_DELTA,
                data_base + tok * 32768,
                _NORM_IO_BYTES,
                False,
            )
        elif tmpl.kind == "qsa_mlp_mix":
            in0, in1, out, out_b = (
                data_base + tok * 32768,
                data_base + tok * 61440,
                data_base + tok * 73728,
                _MIX_OUT_FP32_BYTES,
            )
            stage = _ranges_overlap(out, out_b, in0, _MIX_IN_BYTES) or _ranges_overlap(out, out_b, in1, _MIX_IN_BYTES)
        else:
            return None, "unknown_chain_kind"
    if stage != tmpl.expect_stage:
        return None, f"unexpected_alias_layout_{tmpl.kind}"
    return _HcChainOp(
        chain_id=chain_id,
        kind=tmpl.kind,
        family=tmpl.family,
        op_type=tmpl.op_type,
        layer_id=lid,
        call_offsets=coff,
        grids=grids,
        in0_off=in0,
        in1_off=in1,
        out_off=out,
        out_bytes=out_b,
        out_dtype=tmpl.out_dtype,
        needs_stage=stage,
    ), None


def _check_hc_metadata(runtime, specs, torch, dev):
    from . import common as _common

    cg, err = _common.validate_runtime_header(
        runtime,
        specs,
        torch,
        dev,
        expected_kernels=_EXPECTED_KERNEL_COUNT,
        expected_hash=_EXPECTED_SEMANTIC_HASH,
        check_dag=False,
    )
    if cg is None:
        return None, None, None, err
    rb = getattr(runtime, "runtime_binding", None)
    sig = cg.get("signature_arguments") or (rb.get("signature") if isinstance(rb, Mapping) else None)
    if sig is not None and (
        not isinstance(sig, Sequence)
        or isinstance(sig, (str, bytes))
        or len(sig) <= _TOKENS_ROOT
        or any(sig[i] != n for i, n in _EXPECTED_SIG_NAMES.items())
    ):
        return None, None, None, "signature_mismatch"
    srcs = cg.get("program_sources")
    if isinstance(srcs, list):
        by_sym: dict[str, set[str]] = {}
        for e in srcs:
            if (
                isinstance(e, Mapping)
                and e.get("symbol") in _ALL_HOOKED_SYMBOLS
                and isinstance(e.get("source_sha256"), str)
            ):
                by_sym.setdefault(e["symbol"], set()).add(e["source_sha256"])
        if any(len(by_sym.get(sym, ())) != 1 for sym in _ALL_HOOKED_SYMBOLS):
            return None, None, None, "invalid_program_source"
    tables = cg.get("function_offset_tables")
    if (
        not isinstance(tables, Sequence)
        or isinstance(tables, (str, bytes))
        or not tables
        or not isinstance(tables[0], Mapping)
    ):
        return None, None, None, "invalid_offset_table"
    tbl = tables[0]
    vals, strides = tbl.get("values"), tbl.get("linear_strides")
    if (
        tbl.get("dtype") != "int64"
        or tbl.get("name") != "_flagmega_function_offsets"
        or tbl.get("linear_symbol") != "tokens"
        or not isinstance(vals, Sequence)
        or isinstance(vals, (str, bytes))
        or not isinstance(strides, Sequence)
        or isinstance(strides, (str, bytes))
        or len(vals) != len(strides)
        or len(vals) < _MIN_OFFSET_TABLE_LEN
        or not all(_is_int(v) and _is_int(s) for v, s in zip(vals, strides, strict=True))
    ):
        return None, None, None, "invalid_offset_table_entries"
    return cg, vals, strides, None


def _plan_hc_chains(specs, cg, vals, strides, expected_lin_sdyn, expected_qsa_sdyn):
    step_refs: dict[int, _HcStepRef] = {}
    chains: list[_HcChainOp] = []
    seen: dict[str, set[int]] = {t.kind: set() for t in _CHAIN_TEMPLATES}
    for idx, spec in enumerate(specs):
        tmpl = _TEMPLATE_BY_HEAD.get(spec.get("entry_symbol"))
        if tmpl is None:
            continue
        slen = len(tmpl.steps)
        if idx + slen > len(specs):
            return None, None, None, f"truncated_chain_{tmpl.kind}"
        first_meta: tuple[int, int] | None = None
        for step, (esym, ecall, gmult) in enumerate(tmpl.steps):
            kidx = idx + step
            if kidx in step_refs:
                return None, None, None, f"overlapping_chain_index_{tmpl.kind}"
            meta = _validate_step_spec(
                specs[kidx], cg, tmpl.family, esym, ecall, gmult, expected_lin_sdyn, expected_qsa_sdyn
            )
            if meta is None:
                return None, None, None, f"invalid_spec_{tmpl.kind}_step{step}"
            if first_meta is None:
                first_meta = meta
            elif meta != first_meta:
                return None, None, None, f"inconsistent_chain_layer_{tmpl.kind}"
        assert first_meta is not None
        lid, coff = first_meta
        if tmpl.follow_symbol is not None:
            fidx = idx + slen
            if fidx >= len(specs):
                return None, None, None, f"missing_follow_{tmpl.kind}"
            fmeta = _validate_step_spec(
                specs[fidx],
                cg,
                tmpl.family,
                tmpl.follow_symbol,
                tmpl.follow_call or "",
                8,
                expected_lin_sdyn,
                expected_qsa_sdyn,
            )
            if fmeta != first_meta:
                return None, None, None, f"invalid_follow_{tmpl.kind}"
        if lid in seen[tmpl.kind]:
            return None, None, None, f"duplicate_layer_{tmpl.kind}"
        seen[tmpl.kind].add(lid)
        chain, err = _build_chain_op(len(chains), tmpl, lid, coff, vals, strides)
        if chain is None:
            return None, None, None, err or "chain_build_failed"
        chains.append(chain)
        for step in range(slen):
            step_refs[idx + step] = _HcStepRef(chain, step)
    return chains, step_refs, seen, None


def _validate_and_plan(runtime, specs, arguments, torch, dev, has_cpy_fn: bool):
    cg, vals, strides, err = _check_hc_metadata(runtime, specs, torch, dev)
    if cg is None or vals is None or strides is None:
        return None, err
    raw_dyn = cg.get("dynamic_argument_indices")
    if (
        not isinstance(raw_dyn, Sequence)
        or isinstance(raw_dyn, (str, bytes))
        or not all(_is_int(x) for x in raw_dyn)
        or len(set(raw_dyn)) != len(raw_dyn)
    ):
        return None, "invalid_dynamic_indices"
    root_dyn = tuple(raw_dyn)
    if _TOKENS_ROOT not in root_dyn:
        return None, "missing_dynamic_tokens"
    dyn_pos = {r: p for p, r in enumerate(root_dyn)}
    expected_lin_sdyn = {pos for pos, src in _LIN_BOUND_SOURCES if src in dyn_pos}
    expected_qsa_sdyn = {pos for pos, src in _QSA_BOUND_SOURCES if src in dyn_pos}

    chains, step_refs, seen, err = _plan_hc_chains(specs, cg, vals, strides, expected_lin_sdyn, expected_qsa_sdyn)
    if err is not None or chains is None or step_refs is None or seen is None:
        return None, err
    if any(spec.get("entry_symbol") in _ALL_HOOKED_SYMBOLS and idx not in step_refs for idx, spec in enumerate(specs)):
        return None, "unmatched_hc_kernel_occurrence"
    if len(chains) != _EXPECTED_CHAIN_COUNT or len(step_refs) != _EXPECTED_HOOKED_KERNELS:
        return None, "incomplete_hc_chain_coverage"
    for tmpl in _CHAIN_TEMPLATES:
        exp_layers = _NUM_LIN_LAYERS if tmpl.family == "linear" else _NUM_QSA_LAYERS
        if seen[tmpl.kind] != set(range(exp_layers)):
            return None, f"incomplete_layers_{tmpl.kind}"
    if len(arguments) <= _TOKENS_ROOT:
        return None, "insufficient_root_arguments"
    tlen = len(vals)
    static_bufs: dict[int, _CudaBuffer] = {}
    root_bufs: dict[int, _CudaBuffer] = {}
    for ridx in (_RDATA_ROOT, _WS_ROOT, _OFFSETS_ROOT):
        buf = _extract_cuda_buffer(arguments[ridx], torch, dev)
        if buf is None:
            return None, f"invalid_root_buffer_{ridx}"
        root_bufs[ridx] = buf
        if ridx not in dyn_pos:
            static_bufs[ridx] = buf
    rd_buf, ws_buf, off_buf = root_bufs[_RDATA_ROOT], root_bufs[_WS_ROOT], root_bufs[_OFFSETS_ROOT]
    if not _check_offsets_buf(off_buf, tlen):
        return None, "root_bounds_failed_offsets"
    for chain in chains:
        if not _check_chain_bounds(chain, ws_buf, rd_buf if chain.op_type == "norm" else None):
            return None, f"root_bounds_failed_{chain.kind}_l{chain.layer_id}"
    if any(c.needs_stage for c in chains) and not has_cpy_fn and ws_buf.tensor is None:
        return None, "no_d2d_copy_backend"
    return (len(root_dyn), dyn_pos, tlen, static_bufs, tuple(chains), step_refs), None


class _HcLaunchPeer:
    def __init__(self, wrapped: object, adapter: _HcAdapter, ref: _HcStepRef) -> None:
        self._wrapped, self._adapter, self._ref = wrapped, adapter, ref

    def __getattr__(self, name: str):
        return getattr(self._wrapped, name)

    def launch(self, *args, stream=None, **kwargs) -> None:
        if not self._adapter.try_launch(self._ref, args, stream, kwargs):
            self._wrapped.launch(*args, stream=stream, **kwargs)


class _HcAdapter:
    def __init__(
        self,
        runtime,
        torch,
        dev,
        lib_tuple,
        mode: int,
        stats: HcStats,
        plan,
        scratch_buf,
        scratch_ptr: int,
        scratch_bytes: int,
    ) -> None:
        self._rt_ref = weakref.ref(runtime)
        self._torch, self._dev = torch, dev
        self._cdll, self._norm_fn, self._mix_fn, self._cpy_fn, self._cpy_lib = lib_tuple
        self._mode, self.stats = mode, stats
        self._arity, self._dyn_pos, self._tlen, self._static, self._chains, self._step_refs = plan
        self._scratch = scratch_buf
        self._scratch_ptr = ctypes.c_void_p(scratch_ptr)
        self._scratch_addr = scratch_ptr
        self._scratch_bytes = scratch_bytes
        self._bound_stream: int | None = None
        self._active_chain: tuple[int, int, int] | None = None  # (chain_id, expected_step, stream_handle)
        self._uninstalled = False
        self._peers: dict[int, _HcLaunchPeer] = {}
        stats.registered_chains += len(self._chains)
        stats.registered_norm_chains += sum(1 for c in self._chains if c.op_type == "norm")
        stats.registered_mix_chains += sum(1 for c in self._chains if c.op_type == "mix")
        stats.staged_mix_chains += sum(1 for c in self._chains if c.needs_stage)
        stats.copy_backend = "cudaMemcpyAsync" if self._cpy_fn is not None else "torch_copy"

    def wrap(self, index: int, program: object) -> object:
        ref = self._step_refs.get(index)
        if ref is None:
            return program
        peer = _HcLaunchPeer(program, self, ref)
        self._peers[index] = peer
        self.stats.registered += 1
        return peer

    def _fb(self, chain: _HcChainOp, reason: str, *, disabled: bool = False) -> bool:
        self.stats.fallbacks += 1
        self.stats.disabled_fallbacks += int(disabled)
        self.stats.last_fallback_reason = reason
        self.stats.fallbacks_by_chain[chain.kind] = self.stats.fallbacks_by_chain.get(chain.kind, 0) + 1
        return False

    def _buf(self, ridx: int, args: tuple[object, ...]) -> _CudaBuffer | None:
        pos = self._dyn_pos.get(ridx)
        return self._static.get(ridx) if pos is None else _extract_cuda_buffer(args[pos], self._torch, self._dev)

    def _valid_kwargs(self, kwargs: dict[str, object], expected_grid: tuple[int, int, int]) -> bool:
        if not kwargs:
            return True
        if set(kwargs) != {"grid"}:
            return False
        grid = kwargs["grid"]
        return grid is None or (
            isinstance(grid, Sequence)
            and not isinstance(grid, (str, bytes))
            and len(grid) == 3
            and all(_is_int(v) for v in grid)
            and tuple(grid) == expected_grid
        )

    def _can_copy_d2d(self, ws: _CudaBuffer, stream, sh: int) -> bool:
        if self._cpy_fn is not None:
            return True
        if ws.tensor is None or self._scratch is None:
            return False
        if stream is None or hasattr(stream, "cuda_stream"):
            return True
        if sh == int(self._torch.cuda.current_stream(self._dev).cuda_stream):
            return True
        return hasattr(self._torch.cuda, "ExternalStream")

    def _copy_d2d(self, ws: _CudaBuffer, dst_off: int, nbytes: int, stream, sh: int) -> None:
        dst_ptr = ws.ptr + dst_off
        if self._cpy_fn is not None:
            rc = self._cpy_fn(
                ctypes.c_void_p(dst_ptr), self._scratch_ptr, nbytes, _CUDA_MEMCPY_D2D, ctypes.c_void_p(sh)
            )
            if rc != 0:
                raise RuntimeError(f"MR100 HC cudaMemcpyAsync failed (bytes={nbytes}, rc={rc})")
            return
        t = ws.tensor
        ws_u8 = t.reshape(-1).view(self._torch.uint8)
        dst_slice = ws_u8.narrow(0, ws.tensor_delta + dst_off, nbytes)
        if int(dst_slice.data_ptr()) != dst_ptr:
            raise RuntimeError("MR100 HC torch D2D copy destination pointer mismatch")
        src_slice = self._scratch.narrow(0, 0, nbytes)
        with self._torch.no_grad():
            if stream is None or sh == int(self._torch.cuda.current_stream(self._dev).cuda_stream):
                dst_slice.copy_(src_slice, non_blocking=True)
                return
            ctx_stream = (
                stream if hasattr(stream, "cuda_stream") else self._torch.cuda.ExternalStream(sh, device=self._dev)
            )
            with self._torch.cuda.stream(ctx_stream):
                dst_slice.copy_(src_slice, non_blocking=True)

    def _try_skip_step(
        self, chain: _HcChainOp, step: int, args: tuple[object, ...], stream, kwargs: dict[str, object]
    ) -> bool:
        active = self._active_chain
        if active is None:
            return False
        act_id, exp_step, act_sh = active
        if act_id != chain.chain_id or exp_step != step:
            self._active_chain = None
            self.stats.interrupted_chains += 1
            return False
        sh = _resolve_stream(self._torch, self._dev, stream)
        if (
            len(args) != self._arity
            or _as_int_scalar(args[self._dyn_pos[_TOKENS_ROOT]], self._torch) != _PREFILL_TOKENS
            or not self._valid_kwargs(kwargs, chain.grids[step])
            or sh != act_sh
        ):
            self._active_chain = None
            raise RuntimeError(f"MR100 HC fused chain {chain.kind} (layer={chain.layer_id}) interrupted at step {step}")
        self.stats.skipped_kernels += 1
        self._active_chain = None if step + 1 >= len(chain.grids) else (act_id, step + 1, act_sh)
        return True

    def _launch_chain_op(self, chain: _HcChainOp, ws: _CudaBuffer, rd: _CudaBuffer | None, stream, sh: int) -> bool:
        if chain.op_type == "norm":
            assert rd is not None
            if self._bound_stream is None:
                self._bound_stream = sh
            rc = self._norm_fn(
                _PREFILL_TOKENS,
                _HC_GROUPS,
                _HC_DIM,
                _HC_EPS,
                self._mode,
                ctypes.c_void_p(ws.ptr + chain.in0_off),
                ctypes.c_void_p(rd.ptr + chain.in1_off),
                ctypes.c_void_p(ws.ptr + chain.out_off),
                ctypes.c_void_p(sh),
            )
            if rc != 0:
                raise RuntimeError(
                    f"MR100 q4_hc_group_rmsnorm failed (kind={chain.kind}, layer={chain.layer_id}, rc={rc})"
                )
            self.stats.launched_norm += 1
            return True
        if chain.needs_stage:
            if self._scratch_bytes < chain.out_bytes or not self._can_copy_d2d(ws, stream, sh):
                return self._fb(chain, "d2d_copy_unavailable")
            if _ranges_overlap(
                self._scratch_addr, chain.out_bytes, ws.ptr + chain.in0_off, _MIX_IN_BYTES
            ) or _ranges_overlap(self._scratch_addr, chain.out_bytes, ws.ptr + chain.in1_off, _MIX_IN_BYTES):
                return self._fb(chain, "scratch_overlap")
            out_ptr = self._scratch_ptr
        else:
            out_ptr = ctypes.c_void_p(ws.ptr + chain.out_off)
        if self._bound_stream is None:
            self._bound_stream = sh
        rc = self._mix_fn(
            _PREFILL_TOKENS,
            _HC_DIM,
            self._mode,
            chain.out_dtype,
            ctypes.c_void_p(ws.ptr + chain.in0_off),
            ctypes.c_void_p(ws.ptr + chain.in1_off),
            out_ptr,
            ctypes.c_void_p(sh),
        )
        if rc != 0:
            raise RuntimeError(f"MR100 q4_hc_sigmoid_mix4 failed (kind={chain.kind}, layer={chain.layer_id}, rc={rc})")
        if chain.needs_stage:
            self._copy_d2d(ws, chain.out_off, chain.out_bytes, stream, sh)
            self.stats.staged_copies += 1
        self.stats.launched_mix += 1
        return True

    def try_launch(self, ref: _HcStepRef, args: tuple[object, ...], stream, kwargs: dict[str, object]) -> bool:
        if self._uninstalled or self._scratch is None:
            self._active_chain = None
            return False
        chain, step = ref.chain, ref.step
        if step > 0:
            return self._try_skip_step(chain, step, args, stream, kwargs)
        if self._active_chain is not None:
            self._active_chain = None
            self.stats.interrupted_chains += 1
        if not self.stats.enabled:
            return self._fb(chain, "disabled", disabled=True)
        if len(args) != self._arity:
            return self._fb(chain, "unexpected_call_shape")
        if _as_int_scalar(args[self._dyn_pos[_TOKENS_ROOT]], self._torch) != _PREFILL_TOKENS:
            return self._fb(chain, "non_2048_tokens")
        if not self._valid_kwargs(kwargs, chain.grids[0]):
            return self._fb(chain, "unexpected_grid")
        if int(self._torch.cuda.current_device()) != int(self._dev.index):
            return self._fb(chain, "device_mismatch")
        if self._torch.cuda.is_current_stream_capturing():
            return self._fb(chain, "stream_capturing")
        sh = _resolve_stream(self._torch, self._dev, stream)
        if sh is None:
            return self._fb(chain, "invalid_stream")
        if self._bound_stream is not None and sh != self._bound_stream:
            return self._fb(chain, "stream_mismatch")

        ws = self._buf(_WS_ROOT, args)
        if ws is None:
            return self._fb(chain, "invalid_workspace")
        rd = self._buf(_RDATA_ROOT, args) if chain.op_type == "norm" else None
        if chain.op_type == "norm" and rd is None:
            return self._fb(chain, "invalid_rdata")
        if _OFFSETS_ROOT in self._dyn_pos:
            off = self._buf(_OFFSETS_ROOT, args)
            if off is None or not _check_offsets_buf(off, self._tlen):
                return self._fb(chain, "invalid_offsets")
        if (
            _WS_ROOT in self._dyn_pos or (chain.op_type == "norm" and _RDATA_ROOT in self._dyn_pos)
        ) and not _check_chain_bounds(chain, ws, rd):
            return self._fb(chain, "dynamic_bounds_failed")

        if not self._launch_chain_op(chain, ws, rd, stream, sh):
            return False
        self.stats.launched += 1
        self.stats.launched_by_chain[chain.kind] = self.stats.launched_by_chain.get(chain.kind, 0) + 1
        self._active_chain = (chain.chain_id, 1, sh)
        return True

    def uninstall(self) -> None:
        from . import common as _common

        self._uninstalled = True
        self._active_chain = None
        _common.unlink_peers_from_runtime(self._rt_ref(), self._peers, _EXPECTED_KERNEL_COUNT)
        self._peers.clear()
        self._static.clear()
        self._scratch = None
        self._scratch_ptr = ctypes.c_void_p(0)
        self._scratch_addr = 0


class _CompositeAdapter:
    def __init__(self, base: object, hc: _HcAdapter) -> None:
        self._base, self.hc_adapter = base, hc

    def __getattr__(self, name: str):
        return getattr(self._base, name)

    def wrap(self, index: int, entry: object) -> object:
        return self.hc_adapter.wrap(index, self._base.wrap(index, entry))


def _prepare_hc_adapter(runtime, specs, arguments, *, device, lib_tuple, mode: int, stats: HcStats):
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
    plan, reason = _validate_and_plan(runtime, specs, arguments, torch, dev, has_cpy_fn=(lib_tuple[3] is not None))
    if plan is None:
        stats.prepare_skips += 1
        stats.skip_reason = reason or "contract_validation_failed"
        return None
    alloc = _alloc_scratch(torch, dev, _SCRATCH_BYTES)
    if alloc is None:
        stats.prepare_skips += 1
        stats.skip_reason = "scratch_allocation_failed"
        return None
    stats.scratch_bytes, stats.skip_reason = _SCRATCH_BYTES, None
    return _HcAdapter(runtime, torch, dev, lib_tuple, mode, stats, plan, alloc[0], alloc[1], _SCRATCH_BYTES)


@contextmanager
def install_hc(lib_path: str | PathLike[str], mode: int | str = HC_MODE_FL) -> Iterator[HcStats]:
    """Temporarily hook MR-V100 2048-token prefill HC chains to `q4_hc_group_rmsnorm` and `q4_hc_sigmoid_mix4`."""
    mode_int, mode_name = _normalize_mode(mode)
    resolved = Path(lib_path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"MR100 HC native library not found: {resolved}")
    lib_tuple = _load_library(resolved)
    stats = HcStats(mode=mode_int, mode_name=mode_name, enabled=True)
    refs: list[weakref.ref[_HcAdapter]] = []
    from flagmega.runtime.backends.triton import runtime as triton_rt

    prev_prepare = triton_rt.prepare_native_prefill

    def _hooked_prepare(runtime, specs, arguments, *, device):
        base = prev_prepare(runtime, specs, arguments, device=device)
        hc = _prepare_hc_adapter(
            runtime, specs, arguments, device=device, lib_tuple=lib_tuple, mode=mode_int, stats=stats
        )
        if hc is None:
            return base
        refs.append(weakref.ref(hc))
        return hc if base is None else _CompositeAdapter(base, hc)

    triton_rt.prepare_native_prefill = _hooked_prepare
    try:
        yield stats
    finally:
        if triton_rt.prepare_native_prefill is _hooked_prepare:
            triton_rt.prepare_native_prefill = prev_prepare
        for ref in refs:
            if (adapter := ref()) is not None:
                adapter.uninstall()
        refs.clear()
