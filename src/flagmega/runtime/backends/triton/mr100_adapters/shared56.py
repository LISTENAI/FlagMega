# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Standalone MR-V100 real-model shared-expert (entries #67/#68/#178/#179) diagnostic hook."""

from __future__ import annotations

import ctypes
import struct
import weakref
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path

from . import common as _common

_EXPECTED_SCHEMA = _common._EXPECTED_SCHEMA
_EXPECTED_PLATFORM = _common._EXPECTED_PLATFORM
_EXPECTED_DEVICE_PREFIX = _common._EXPECTED_DEVICE_PREFIX
_EXPECTED_KERNEL_COUNT = _common._EXPECTED_KERNEL_COUNT
_EXPECTED_SEMANTIC_HASH = _common._EXPECTED_SEMANTIC_HASH
_PREFILL_TOKENS = _common._PREFILL_TOKENS
_RAW_POOL_DTYPES = _common._RAW_POOL_DTYPES
_WRAPPER_ATTRS = _common._WRAPPER_ATTRS

_CudaBuffer = _common._CudaBuffer
_CompositeAdapter = _common._CompositeAdapter
_as_int_scalar = _common._as_int_scalar
_check_offsets = _common._check_offsets
_extract_cuda_buffer = _common._extract_cuda_buffer
_in_bounds = _common._in_bounds
_is_int = _common._is_int
_read_ptr = _common._read_ptr
_resolve_device = _common._resolve_device
_resolve_stream = _common._resolve_stream
_read_shape = _common._read_shape

_GDN_GATE_ENTRY = "flagmega_main_program_67"
_GDN_DOWN_ENTRY = "flagmega_main_program_68"
_QSA_GATE_ENTRY = "flagmega_main_program_178"
_QSA_DOWN_ENTRY = "flagmega_main_program_179"
_ENTRY_SYMBOLS = (_GDN_GATE_ENTRY, _GDN_DOWN_ENTRY, _QSA_GATE_ENTRY, _QSA_DOWN_ENTRY)

_EXPECTED_CALLS = {
    _GDN_GATE_ENTRY: "n106",
    _GDN_DOWN_ENTRY: "n107",
    _QSA_GATE_ENTRY: "n308",
    _QSA_DOWN_ENTRY: "n309",
}

_GDN_NUM_LAYERS = 30
_QSA_NUM_LAYERS = _common._QSA_NUM_LAYERS  # 10
_TOTAL_EXPECTED_OPS = (_GDN_NUM_LAYERS + _QSA_NUM_LAYERS) * 2  # 80
_MIN_OFFSET_TABLE_LEN = 170

_NUM_GATE_CFGS = 6
_NUM_DOWN_CFGS = 6

_K_GATE = 2048
_N_GATE = 512
_K_DOWN = 512
_N_DOWN = 2048
_TILE_SIZE = 32
_GATE_GRID_FACTOR = _N_GATE // _TILE_SIZE  # 16
_DOWN_GRID_FACTOR = _N_DOWN // _TILE_SIZE  # 64
_GATE_EXPECTED_GRID = (_PREFILL_TOKENS * _GATE_GRID_FACTOR, 1, 1)  # (32768, 1, 1)
_DOWN_EXPECTED_GRID = (_PREFILL_TOKENS * _DOWN_GRID_FACTOR, 1, 1)  # (131072, 1, 1)

_GATE_X_BYTES = _PREFILL_TOKENS * _K_GATE * 2  # 8,388,608 B (BF16[2048, 2048])
_GATE_Y_BYTES = _PREFILL_TOKENS * _N_GATE * 2  # 2,097,152 B (BF16[2048, 512])
_DOWN_X_BYTES = _PREFILL_TOKENS * _K_DOWN * 2  # 2,097,152 B (BF16[2048, 512])
_DOWN_Y_BYTES = _PREFILL_TOKENS * _N_DOWN * 4  # 16,777,216 B (FP32[2048, 2048])
_WEIGHT_BYTES = 589824  # Q4_0: 512 * 1152 == 2048 * 288 (single shared expert 0)
_EXPERT_BYTES = _PREFILL_TOKENS * 8  # 16,384 B (int64[2048])

# Shared unit input/output scale constant in rdata (float32 element 5642638656 == 1.0f).
_RDATA_UNIT_SCALE_ELEM = 5642638656
_RDATA_UNIT_SCALE_BYTE_OFF = _RDATA_UNIT_SCALE_ELEM * 4  # 22,570,554,624 B
_F32_ONE_BYTES = struct.pack("=f", 1.0)

# GDN (#67/#68) workspace & rdata offsets (relative to layer frame offsets).
_GDN_GATE_W_OFF = 538584064
_GDN_UP_W_OFF = 539173888
_GDN_DOWN_W_OFF = 539763712
_GDN_EXPERT_WS_OFF = (4096 + _PREFILL_TOKENS * 3712) * 8  # 60,850,176 B
_GDN_GATE_X_WS_OFF = (16384 + _PREFILL_TOKENS * 10752) * 2  # 44,072,960 B
_GDN_GATE_Y_WS_OFF = (16384 + _PREFILL_TOKENS * 10240) * 2  # 41,975,808 B
_GDN_DOWN_X_WS_OFF = _GDN_GATE_Y_WS_OFF  # 41,975,808 B
_GDN_DOWN_Y_WS_OFF = (8192 + _PREFILL_TOKENS * 5376) * 4  # 44,072,960 B

# QSA (#178/#179) workspace & rdata offsets.
_QSA_CALL_OFFSET_BASE = _common._CALL_OFFSET_BASE  # 150
_QSA_CALL_OFFSET_STEP = _common._CALL_OFFSET_STEP  # 2
_QSA_WS_FRAME_OFF = _common._WS_BASE_OFF  # 49,408 B
_QSA_RDATA_BASE = 2680345856
_QSA_RDATA_STRIDE = 2151126784
_QSA_GATE_W_OFF = 528296704
_QSA_UP_W_OFF = 528886528
_QSA_DOWN_W_OFF = 529476352
_QSA_EXPERT_WS_OFF = (16384 + _PREFILL_TOKENS * 6688) * 8  # 109,707,264 B
_QSA_GATE_X_WS_OFF = (65536 + _PREFILL_TOKENS * 2048) * 2  # 8,519,680 B
_QSA_GATE_Y_WS_OFF = (65536 + _PREFILL_TOKENS * 4096) * 2  # 16,908,288 B
_QSA_DOWN_X_WS_OFF = _QSA_GATE_Y_WS_OFF  # 16,908,288 B
_QSA_DOWN_Y_WS_OFF = (32768 + _PREFILL_TOKENS * 2304) * 4  # 19,005,440 B

_STATE0_ROOT, _STATE1_ROOT = _common._STATE0_ROOT, _common._STATE1_ROOT
_RDATA_ROOT, _WS_ROOT, _OFFSETS_ROOT, _TOKENS_ROOT = (
    _common._RDATA_ROOT,
    _common._WS_ROOT,
    _common._OFFSETS_ROOT,
    _common._TOKENS_ROOT,
)
_EXPECTED_SIG_NAMES = {**_common._EXPECTED_SIG_NAMES, **_common._QSA_EXPECTED_SIG_NAMES}

_GDN_POINTER_BINDINGS = ((0, _STATE0_ROOT, "bfloat16"), (1, _STATE1_ROOT, "float32"))
_GDN_ARG_BINDINGS = ((3, _TOKENS_ROOT), (4, _OFFSETS_ROOT), (5, _RDATA_ROOT), (6, _WS_ROOT))
_GDN_BOUND_ARG_SOURCES = tuple((p, s) for p, s, _ in _GDN_POINTER_BINDINGS) + _GDN_ARG_BINDINGS

_QSA_POINTER_BINDINGS = _common._QSA_POINTER_BINDINGS
_QSA_ARG_BINDINGS = _common._QSA_ARG_BINDINGS
_QSA_BOUND_ARG_SOURCES = _common._QSA_BOUND_ARG_SOURCES

_DTYPE_ITEMSIZE = {
    "uint8": 1,
    "int8": 1,
    "bfloat16": 2,
    "float32": 4,
    "int32": 4,
    "int64": 8,
}


@dataclass
class SharedStats:
    """Diagnostic counters and live toggle (`enabled`) for shared-expert entries #67/#68/#178/#179."""

    gate_cfg: int = 0
    down_cfg: int = 0
    gate_cfg_name: str | None = None
    down_cfg_name: str | None = None
    enabled: bool = True
    registered: int = 0
    registered_gate: int = 0
    registered_down: int = 0
    launched: int = 0
    launched_gate: int = 0
    launched_down: int = 0
    fallbacks: int = 0
    disabled_fallbacks: int = 0
    prepare_skips: int = 0
    skip_reason: str | None = None
    last_fallback_reason: str | None = None
    fallback_reasons: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class _SharedOp:
    entry_symbol: str
    is_gate: bool
    is_gdn: bool
    layer_id: int
    call_offsets: int
    expected_grid: tuple[int, int, int]
    x_off: int
    x_bytes: int
    y_off: int
    y_bytes: int
    y_align: int
    expert_off: int
    w0_off: int
    w1_off: int


def _load_library(path: Path):
    cdll = ctypes.CDLL(str(path))
    gate_num_fn = cdll.fm_shared_gate_num_cfgs
    gate_num_fn.argtypes, gate_num_fn.restype = (), ctypes.c_int
    down_num_fn = cdll.fm_shared_down_num_cfgs
    down_num_fn.argtypes, down_num_fn.restype = (), ctypes.c_int
    gate_name_fn = cdll.fm_shared_gate_cfg_name
    gate_name_fn.argtypes, gate_name_fn.restype = (ctypes.c_int,), ctypes.c_char_p
    down_name_fn = cdll.fm_shared_down_cfg_name
    down_name_fn.argtypes, down_name_fn.restype = (ctypes.c_int,), ctypes.c_char_p
    gate_fn = cdll.fm_shared_gate
    gate_fn.argtypes = (
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    )
    gate_fn.restype = ctypes.c_int
    down_fn = cdll.fm_shared_down
    down_fn.argtypes = (
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    )
    down_fn.restype = ctypes.c_int
    return cdll, gate_num_fn, down_num_fn, gate_name_fn, down_name_fn, gate_fn, down_fn


def _valid_mul_tokens_expr(expr: object, expected_fixed: int) -> bool:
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
        and val == expected_fixed
    )


def _valid_dynamic_grid(dgrid: object, expected_factor: int) -> bool:
    if dgrid is None:
        return True
    if not isinstance(dgrid, Sequence) or isinstance(dgrid, (str, bytes)) or len(dgrid) != 3:
        return False
    if not (_is_int(dgrid[1]) and dgrid[1] == 1 and _is_int(dgrid[2]) and dgrid[2] == 1):
        return False
    return _valid_mul_tokens_expr(dgrid[0], expected_factor)


def _valid_launch_recipe(recipe: object, expected_work_factor: int) -> bool:
    if recipe is None:
        return True
    if not isinstance(recipe, Mapping):
        return False
    pk = recipe.get("program_kind")
    if pk is not None and pk != "ordinary":
        return False
    ts = recipe.get("tile_size")
    if ts is not None and (not _is_int(ts) or ts != _TILE_SIZE):
        return False
    ws = recipe.get("work_size")
    return not (ws is not None and not _valid_mul_tokens_expr(ws, expected_work_factor))


def _valid_program_execution(pe: object) -> bool:
    if pe is None:
        return True
    if not isinstance(pe, Mapping):
        return False
    funcs = pe.get("functions")
    if not isinstance(funcs, Sequence) or isinstance(funcs, (str, bytes)):
        return False
    seen_pairs = {"gdn": False, "qsa": False}
    for fn in funcs:
        if not isinstance(fn, Mapping):
            continue
        steps = fn.get("steps")
        if not isinstance(steps, Sequence) or isinstance(steps, (str, bytes)):
            continue
        syms = [s.get("symbol") for s in steps if isinstance(s, Mapping) and s.get("kind") == "program"]
        if _GDN_GATE_ENTRY in syms or _GDN_DOWN_ENTRY in syms:
            if syms.count(_GDN_GATE_ENTRY) != 1 or syms.count(_GDN_DOWN_ENTRY) != 1:
                return False
            if syms.index(_GDN_DOWN_ENTRY) != syms.index(_GDN_GATE_ENTRY) + 1:
                return False
            seen_pairs["gdn"] = True
        if _QSA_GATE_ENTRY in syms or _QSA_DOWN_ENTRY in syms:
            if syms.count(_QSA_GATE_ENTRY) != 1 or syms.count(_QSA_DOWN_ENTRY) != 1:
                return False
            if syms.index(_QSA_DOWN_ENTRY) != syms.index(_QSA_GATE_ENTRY) + 1:
                return False
            seen_pairs["qsa"] = True
    return seen_pairs["gdn"] and seen_pairs["qsa"]


def _check_pool_shape(b: _CudaBuffer, raw: object) -> bool:
    if b.dtype not in _RAW_POOL_DTYPES:
        return False
    shape = _read_shape(raw)
    return not (
        shape is not None and (len(shape) != 1 or shape[0] <= 0 or shape[0] * _DTYPE_ITEMSIZE[b.dtype] != b.nbytes)
    )


def _check_offsets_buf(b: _CudaBuffer, raw: object, entries: int) -> bool:
    if not _check_offsets(b, entries):
        return False
    shape = _read_shape(raw)
    return not (shape is not None and (len(shape) != 1 or shape[0] < entries or shape[0] * 8 != b.nbytes))


def _check_rdata_scale_bounds(b: _CudaBuffer) -> bool:
    return (
        b.dtype in _RAW_POOL_DTYPES
        and (b.ptr + _RDATA_UNIT_SCALE_BYTE_OFF) % 4 == 0
        and _in_bounds(_RDATA_UNIT_SCALE_BYTE_OFF, 4, b.nbytes, 4)
    )


def _check_rdata_op(b: _CudaBuffer, raw: object, op: _SharedOp) -> bool:
    if not _check_pool_shape(b, raw) or not _check_rdata_scale_bounds(b):
        return False
    if (b.ptr + op.w0_off) % 2 != 0 or not _in_bounds(op.w0_off, _WEIGHT_BYTES, b.nbytes, 2):
        return False
    return not op.is_gate or ((b.ptr + op.w1_off) % 2 == 0 and _in_bounds(op.w1_off, _WEIGHT_BYTES, b.nbytes, 2))


def _check_ws_op(b: _CudaBuffer, raw: object, op: _SharedOp) -> bool:
    if not _check_pool_shape(b, raw):
        return False
    if (b.ptr + op.x_off) % 4 != 0 or not _in_bounds(op.x_off, op.x_bytes, b.nbytes, 4):
        return False
    if (b.ptr + op.y_off) % op.y_align != 0 or not _in_bounds(op.y_off, op.y_bytes, b.nbytes, op.y_align):
        return False
    if (b.ptr + op.expert_off) % 8 != 0 or not _in_bounds(op.expert_off, _EXPERT_BYTES, b.nbytes, 8):
        return False
    return op.x_off + op.x_bytes <= op.y_off or op.y_off + op.y_bytes <= op.x_off


def _unwrap_torch_tensor(obj: object, torch, dev, *, _depth: int = 0) -> tuple[object, int] | None:
    if obj is None or _depth > 4:
        return None
    if isinstance(obj, torch.Tensor):
        if not obj.is_cuda or not obj.is_contiguous() or obj.device != dev:
            return None
        return obj, 0
    for attr in _WRAPPER_ATTRS:
        inner_obj = getattr(obj, attr, None)
        if inner_obj is None or inner_obj is obj:
            continue
        unwrapped = _unwrap_torch_tensor(inner_obj, torch, dev, _depth=_depth + 1)
        if unwrapped is None:
            continue
        base_tensor, inner_off = unwrapped
        inner_ptr = int(base_tensor.data_ptr()) + inner_off
        inner_avail = int(base_tensor.numel()) * int(base_tensor.element_size()) - inner_off
        off = getattr(obj, "byte_offset", getattr(obj, "offset", None))
        if off is not None and (not _is_int(off) or off < 0):
            return None
        optr = _read_ptr(obj)
        if optr is not None:
            delta = optr - inner_ptr
            if optr <= 0 or delta < 0 or delta >= inner_avail or (off is not None and delta != off):
                return None
        else:
            delta = off or 0
            if delta >= inner_avail:
                return None
        return base_tensor, inner_off + delta
    return None


def _read_rdata_scale_bytes(base_tensor, total_off: int, expected_ptr: int, torch) -> tuple[bytes | None, str | None]:
    if torch.cuda.is_current_stream_capturing():
        return None, "stream_capturing_at_prepare"
    flat_u8 = base_tensor.detach().reshape(-1).view(torch.uint8)
    if total_off < 0 or total_off + 4 > int(flat_u8.numel()):
        return None, "rdata_scale_out_of_bounds"
    slice_u8 = flat_u8.narrow(0, total_off, 4)
    if int(slice_u8.data_ptr()) != expected_ptr:
        return None, "rdata_scale_view_mismatch"
    host_u8 = torch.empty(4, dtype=torch.uint8)
    host_u8.copy_(slice_u8)
    raw_bytes = bytes(int(v) for v in host_u8.tolist())
    if len(raw_bytes) != 4:
        return None, "rdata_scale_read_failed"
    return raw_bytes, None


def _verify_rdata_unit_scale(raw_rdata: object, buf: _CudaBuffer, torch, dev) -> tuple[bool, str | None]:
    if not _check_rdata_scale_bounds(buf):
        return False, "rdata_scale_out_of_bounds"
    unwrapped = _unwrap_torch_tensor(raw_rdata, torch, dev)
    if unwrapped is None:
        return False, "unverifiable_rdata_scale"
    base_tensor, base_off = unwrapped
    if int(base_tensor.data_ptr()) + base_off != buf.ptr:
        return False, "rdata_scale_view_mismatch"
    total_off = base_off + _RDATA_UNIT_SCALE_BYTE_OFF
    expected_ptr = buf.ptr + _RDATA_UNIT_SCALE_BYTE_OFF
    try:
        if int(torch.cuda.current_device()) == int(dev.index):
            raw_bytes, err = _read_rdata_scale_bytes(base_tensor, total_off, expected_ptr, torch)
        else:
            with torch.cuda.device(dev):
                raw_bytes, err = _read_rdata_scale_bytes(base_tensor, total_off, expected_ptr, torch)
    except Exception:
        return False, "rdata_scale_read_failed"
    if err is not None or raw_bytes is None:
        return False, err or "rdata_scale_read_failed"
    if raw_bytes != _F32_ONE_BYTES:
        return False, "rdata_scale_not_one"
    return True, None


def _check_shared_metadata(runtime, specs, torch, dev):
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
    if isinstance(srcs, list) and any(
        len(
            {
                e["source_sha256"]
                for e in srcs
                if isinstance(e, Mapping) and e.get("symbol") == sym and isinstance(e.get("source_sha256"), str)
            }
        )
        != 1
        for sym in _ENTRY_SYMBOLS
    ):
        return None, None, None, "invalid_program_source"
    if not _valid_program_execution(cg.get("program_execution")):
        return None, None, None, "invalid_program_execution"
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


def _build_shared_op(
    sym: str, is_gate: bool, is_gdn: bool, lid: int, coff: int, rdata_off: int, ws_off: int
) -> _SharedOp:
    if is_gdn:
        if is_gate:
            return _SharedOp(
                sym,
                True,
                True,
                lid,
                coff,
                _GATE_EXPECTED_GRID,
                ws_off + _GDN_GATE_X_WS_OFF,
                _GATE_X_BYTES,
                ws_off + _GDN_GATE_Y_WS_OFF,
                _GATE_Y_BYTES,
                2,
                ws_off + _GDN_EXPERT_WS_OFF,
                rdata_off + _GDN_GATE_W_OFF,
                rdata_off + _GDN_UP_W_OFF,
            )
        return _SharedOp(
            sym,
            False,
            True,
            lid,
            coff,
            _DOWN_EXPECTED_GRID,
            ws_off + _GDN_DOWN_X_WS_OFF,
            _DOWN_X_BYTES,
            ws_off + _GDN_DOWN_Y_WS_OFF,
            _DOWN_Y_BYTES,
            4,
            ws_off + _GDN_EXPERT_WS_OFF,
            rdata_off + _GDN_DOWN_W_OFF,
            -1,
        )
    if is_gate:
        return _SharedOp(
            sym,
            True,
            False,
            lid,
            coff,
            _GATE_EXPECTED_GRID,
            ws_off + _QSA_GATE_X_WS_OFF,
            _GATE_X_BYTES,
            ws_off + _QSA_GATE_Y_WS_OFF,
            _GATE_Y_BYTES,
            2,
            ws_off + _QSA_EXPERT_WS_OFF,
            rdata_off + _QSA_GATE_W_OFF,
            rdata_off + _QSA_UP_W_OFF,
        )
    return _SharedOp(
        sym,
        False,
        False,
        lid,
        coff,
        _DOWN_EXPECTED_GRID,
        ws_off + _QSA_DOWN_X_WS_OFF,
        _DOWN_X_BYTES,
        ws_off + _QSA_DOWN_Y_WS_OFF,
        _DOWN_Y_BYTES,
        4,
        ws_off + _QSA_EXPERT_WS_OFF,
        rdata_off + _QSA_DOWN_W_OFF,
        -1,
    )


def _plan_single_shared(
    idx: int, sym: str, spec: Mapping, cg, vals, strides, exp_gdn: set[int], exp_qsa: set[int], seen_layers
) -> tuple[_SharedOp | None, int | None, str | None]:
    is_gate = sym in (_GDN_GATE_ENTRY, _QSA_GATE_ENTRY)
    is_gdn = sym in (_GDN_GATE_ENTRY, _GDN_DOWN_ENTRY)
    expected_grid = _GATE_EXPECTED_GRID if is_gate else _DOWN_EXPECTED_GRID
    grid_factor = _GATE_GRID_FACTOR if is_gate else _DOWN_GRID_FACTOR
    work_factor = _N_GATE if is_gate else _N_DOWN
    inv_kind, prog_kind = spec.get("invocation_kind"), spec.get("program_kind")
    grid, calls, bnds, sdyn = (
        spec.get("grid"),
        spec.get("calls"),
        spec.get("argument_bindings"),
        spec.get("dynamic_argument_indices"),
    )
    if (
        spec.get("requires_grid_wide_sync", False)
        or (inv_kind is not None and inv_kind != "program")
        or (prog_kind is not None and prog_kind != "ordinary")
        or ("index" in spec and (not _is_int(spec["index"]) or spec["index"] != idx))
        or not _common._valid_grid(grid, expected_grid)
        or not _valid_dynamic_grid(spec.get("dynamic_grid_expressions"), grid_factor)
        or not _valid_launch_recipe(spec.get("launch_recipe"), work_factor)
        or spec.get("num_warps", cg.get("num_warps")) != 4
        or (calls is not None and list(calls) != [_EXPECTED_CALLS[sym]])
        or not isinstance(bnds, Sequence)
        or not all(isinstance(b, Mapping) for b in bnds)
        or not isinstance(sdyn, Sequence)
        or isinstance(sdyn, (str, bytes))
        or not all(_is_int(i) for i in sdyn)
    ):
        return None, None, f"invalid_{sym}_spec"
    if is_gdn:
        if len(bnds) != 8:
            return None, None, f"invalid_{sym}_spec"
        if any(
            bnds[p].get("kind") != "pointer"
            or bnds[p].get("dtype") != dt
            or bnds[p].get("source") != src
            or bnds[p].get("byte_offset") != 0
            or bnds[p].get("scope_stride_bytes", 0) != 0
            or "linear_source" in bnds[p]
            for p, src, dt in _GDN_POINTER_BINDINGS
        ) or any(bnds[p].get("kind") != "argument" or bnds[p].get("source") != src for p, src in _GDN_ARG_BINDINGS):
            return None, None, f"invalid_{sym}_bindings"
        b2, b7 = bnds[2], bnds[7]
        lid, coff = b2.get("value"), b7.get("value")
        if (
            b2.get("kind") != "immediate"
            or b2.get("dtype") not in (None, "int32")
            or not _is_int(lid)
            or not (0 <= lid < _GDN_NUM_LAYERS)
            or b7.get("kind") != "immediate"
            or b7.get("dtype") not in (None, "int64")
            or not _is_int(coff)
            or coff != lid * 5
        ):
            return None, None, f"invalid_{sym}_immediates"
        if len(sdyn) != len(set(sdyn)) or set(sdyn) != exp_gdn or lid in seen_layers[sym]:
            return None, None, f"invalid_{sym}_layer_or_dynamic"
        rdata_off = vals[coff + 1] + _PREFILL_TOKENS * strides[coff + 1]
        ws_off = vals[coff + 4] + _PREFILL_TOKENS * strides[coff + 4]
        if rdata_off < 0 or ws_off < 0:
            return None, None, "negative_frame_offset"
    else:
        if len(bnds) != 18:
            return None, None, f"invalid_{sym}_spec"
        if any(
            bnds[p].get("kind") != "pointer"
            or bnds[p].get("dtype") != dt
            or bnds[p].get("source") != src
            or bnds[p].get("byte_offset") != 0
            or bnds[p].get("scope_stride_bytes", 0) != 0
            or "linear_source" in bnds[p]
            for p, src, dt in _QSA_POINTER_BINDINGS
        ) or any(bnds[p].get("kind") != "argument" or bnds[p].get("source") != src for p, src in _QSA_ARG_BINDINGS):
            return None, None, f"invalid_{sym}_bindings"
        b5, b11, b17 = bnds[5], bnds[11], bnds[17]
        lid, adv, coff = b5.get("value"), b11.get("value"), b17.get("value")
        if (
            b5.get("kind") != "immediate"
            or b5.get("dtype") not in (None, "int32")
            or not _is_int(lid)
            or not (0 <= lid < _QSA_NUM_LAYERS)
            or b11.get("kind") != "immediate"
            or b11.get("dtype") not in (None, "bool")
            or not isinstance(adv, bool)
            or adv != (lid == _QSA_NUM_LAYERS - 1)
            or b17.get("kind") != "immediate"
            or b17.get("dtype") not in (None, "int64")
            or not _is_int(coff)
            or coff != _QSA_CALL_OFFSET_BASE + lid * _QSA_CALL_OFFSET_STEP
        ):
            return None, None, f"invalid_{sym}_immediates"
        if len(sdyn) != len(set(sdyn)) or set(sdyn) != exp_qsa or lid in seen_layers[sym]:
            return None, None, f"invalid_{sym}_layer_or_dynamic"
        rdata_off = _QSA_RDATA_BASE + lid * _QSA_RDATA_STRIDE
        if vals[coff] + _PREFILL_TOKENS * strides[coff] != rdata_off:
            return None, None, "qsa_offset_table_mismatch"
        ws_off = _QSA_WS_FRAME_OFF
    return _build_shared_op(sym, is_gate, is_gdn, lid, coff, rdata_off, ws_off), lid, None


def _validate_shared_roots(arguments, ops: Mapping[int, _SharedOp], dyn_pos, tlen: int, torch, dev):
    static_bufs: dict[int, _CudaBuffer] = {}
    verified_rdata_ptr = verified_rdata_nbytes = 0
    for ridx in (_RDATA_ROOT, _WS_ROOT, _OFFSETS_ROOT):
        raw = arguments[ridx]
        buf = _extract_cuda_buffer(raw, torch, dev)
        if buf is None:
            return None, 0, 0, f"invalid_root_buffer_{ridx}"
        if ridx == _RDATA_ROOT:
            if not all(_check_rdata_op(buf, raw, op) for op in ops.values()):
                return None, 0, 0, f"root_bounds_failed_{ridx}"
            ok, scale_err = _verify_rdata_unit_scale(raw, buf, torch, dev)
            if not ok:
                return None, 0, 0, scale_err or "rdata_scale_verification_failed"
            verified_rdata_ptr, verified_rdata_nbytes = buf.ptr, buf.nbytes
        elif (ridx == _WS_ROOT and not all(_check_ws_op(buf, raw, op) for op in ops.values())) or (
            ridx == _OFFSETS_ROOT and not _check_offsets_buf(buf, raw, tlen)
        ):
            return None, 0, 0, f"root_bounds_failed_{ridx}"
        if ridx not in dyn_pos:
            static_bufs[ridx] = buf
    return static_bufs, verified_rdata_ptr, verified_rdata_nbytes, None


def _validate_and_plan(runtime, specs, arguments, torch, dev):
    cg, vals, strides, err = _check_shared_metadata(runtime, specs, torch, dev)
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
    exp_gdn = {pos for pos, src in _GDN_BOUND_ARG_SOURCES if src in dyn_pos}
    exp_qsa = {pos for pos, src in _QSA_BOUND_ARG_SOURCES if src in dyn_pos}
    ops: dict[int, _SharedOp] = {}
    seen_layers: dict[str, dict[int, tuple[int, tuple[str, ...] | None]]] = {sym: {} for sym in _ENTRY_SYMBOLS}
    for idx, spec in enumerate(specs):
        if not isinstance(spec, Mapping):
            return None, "invalid_spec"
        sym = spec.get("entry_symbol")
        if sym not in _EXPECTED_CALLS:
            continue
        op, lid, op_err = _plan_single_shared(idx, sym, spec, cg, vals, strides, exp_gdn, exp_qsa, seen_layers)
        if op_err is not None or op is None or lid is None:
            return None, op_err
        cpath = spec.get("call_path")
        cpath_t = tuple(cpath) if isinstance(cpath, Sequence) and not isinstance(cpath, (str, bytes)) else None
        seen_layers[sym][lid] = (idx, cpath_t)
        ops[idx] = op

    if (
        len(ops) != _TOTAL_EXPECTED_OPS
        or set(seen_layers[_GDN_GATE_ENTRY]) != set(range(_GDN_NUM_LAYERS))
        or set(seen_layers[_GDN_DOWN_ENTRY]) != set(range(_GDN_NUM_LAYERS))
        or set(seen_layers[_QSA_GATE_ENTRY]) != set(range(_QSA_NUM_LAYERS))
        or set(seen_layers[_QSA_DOWN_ENTRY]) != set(range(_QSA_NUM_LAYERS))
        or len(arguments) <= _TOKENS_ROOT
    ):
        return None, "incomplete_layer_coverage"
    for gate_sym, down_sym, n_layers in (
        (_GDN_GATE_ENTRY, _GDN_DOWN_ENTRY, _GDN_NUM_LAYERS),
        (_QSA_GATE_ENTRY, _QSA_DOWN_ENTRY, _QSA_NUM_LAYERS),
    ):
        for lid in range(n_layers):
            g_idx, g_path = seen_layers[gate_sym][lid]
            d_idx, d_path = seen_layers[down_sym][lid]
            if d_idx <= g_idx or (g_path is not None and d_path is not None and g_path != d_path):
                return None, "mismatched_gate_down_pair"

    tlen = len(vals)
    static_bufs, verified_rdata_ptr, verified_rdata_nbytes, err = _validate_shared_roots(
        arguments, ops, dyn_pos, tlen, torch, dev
    )
    if err is not None or static_bufs is None:
        return None, err
    return (len(root_dyn), dyn_pos, tlen, static_bufs, verified_rdata_ptr, verified_rdata_nbytes, ops), None


class _SharedLaunchPeer:
    def __init__(self, wrapped: object, adapter: _SharedAdapter, op: _SharedOp) -> None:
        self._wrapped, self._adapter, self._op = wrapped, adapter, op

    def __getattr__(self, name: str):
        return getattr(self._wrapped, name)

    def launch(self, *args, stream=None, **kwargs) -> None:
        if not self._adapter.try_launch(self._op, args, stream, kwargs):
            self._wrapped.launch(*args, stream=stream, **kwargs)


class _SharedAdapter:
    def __init__(self, runtime, torch, dev, lib_tuple, gate_cfg: int, down_cfg: int, stats: SharedStats, plan) -> None:
        self._rt_ref = weakref.ref(runtime)
        self._torch, self._dev = torch, dev
        self._cdll, self._gate_fn, self._down_fn = lib_tuple[0], lib_tuple[5], lib_tuple[6]
        self._gate_cfg, self._down_cfg, self.stats = gate_cfg, down_cfg, stats
        (
            self._arity,
            self._dyn_pos,
            self._tlen,
            self._static,
            self._verified_rdata_ptr,
            self._verified_rdata_nbytes,
            self._ops,
        ) = plan
        self._uninstalled = False
        self._peers: dict[int, _SharedLaunchPeer] = {}

    def wrap(self, index: int, program: object) -> object:
        op = self._ops.get(index)
        if op is None:
            return program
        peer = _SharedLaunchPeer(program, self, op)
        self._peers[index] = peer
        self.stats.registered += 1
        if op.is_gate:
            self.stats.registered_gate += 1
        else:
            self.stats.registered_down += 1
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

    def _check_launch_env(
        self, op: _SharedOp, args: tuple[object, ...], stream, kwargs: dict[str, object]
    ) -> tuple[int | None, str | None]:
        if len(args) != self._arity:
            return None, "unexpected_call_shape"
        if _as_int_scalar(args[self._dyn_pos[_TOKENS_ROOT]], self._torch) != _PREFILL_TOKENS:
            return None, "non_2048_tokens"
        if kwargs:
            if set(kwargs) != {"grid"}:
                return None, "unexpected_call_shape"
            if kwargs["grid"] is not None and not _common._valid_grid(kwargs["grid"], op.expected_grid):
                return None, "unexpected_grid"
        if int(self._torch.cuda.current_device()) != int(self._dev.index):
            return None, "device_mismatch"
        if self._torch.cuda.is_current_stream_capturing():
            return None, "stream_capturing"
        sh = _resolve_stream(self._torch, self._dev, stream)
        return (sh, None) if sh is not None else (None, "invalid_stream")

    def try_launch(self, op: _SharedOp, args: tuple[object, ...], stream, kwargs: dict[str, object]) -> bool:
        if self._uninstalled:
            return False
        if not self.stats.enabled:
            return self._fb("disabled", disabled=True)
        sh, err = self._check_launch_env(op, args, stream, kwargs)
        if err is not None or sh is None:
            return self._fb(err or "invalid_stream")

        rd, rd_raw = self._buf(_RDATA_ROOT, args)
        if rd is None:
            return self._fb("invalid_rdata")
        if _RDATA_ROOT in self._dyn_pos and (
            rd.ptr != self._verified_rdata_ptr
            or rd.nbytes != self._verified_rdata_nbytes
            or not _check_rdata_op(rd, rd_raw, op)
        ):
            return self._fb("unverified_dynamic_rdata")

        ws, ws_raw = self._buf(_WS_ROOT, args)
        if ws is None or (_WS_ROOT in self._dyn_pos and not _check_ws_op(ws, ws_raw, op)):
            return self._fb("invalid_workspace")
        if op.is_gdn and _OFFSETS_ROOT in self._dyn_pos:
            off, off_raw = self._buf(_OFFSETS_ROOT, args)
            if off is None or not _check_offsets_buf(off, off_raw, max(self._tlen, op.call_offsets + 5)):
                return self._fb("invalid_offsets")

        if op.is_gate:
            rc = self._gate_fn(
                self._gate_cfg,
                ctypes.c_void_p(ws.ptr + op.x_off),
                ctypes.c_void_p(rd.ptr + op.w0_off),
                ctypes.c_void_p(rd.ptr + op.w1_off),
                ctypes.c_void_p(ws.ptr + op.y_off),
                ctypes.c_void_p(sh),
            )
            if rc != 0:
                raise RuntimeError(
                    f"MR100 fm_shared_gate failed (entry={op.entry_symbol}, layer={op.layer_id}, rc={rc})"
                )
            self.stats.launched += 1
            self.stats.launched_gate += 1
            return True

        rc = self._down_fn(
            self._down_cfg,
            ctypes.c_void_p(ws.ptr + op.x_off),
            ctypes.c_void_p(rd.ptr + op.w0_off),
            ctypes.c_void_p(ws.ptr + op.y_off),
            ctypes.c_void_p(sh),
        )
        if rc != 0:
            raise RuntimeError(f"MR100 fm_shared_down failed (entry={op.entry_symbol}, layer={op.layer_id}, rc={rc})")
        self.stats.launched += 1
        self.stats.launched_down += 1
        return True

    def uninstall(self) -> None:
        self._uninstalled = True
        _common.unlink_peers_from_runtime(self._rt_ref(), self._peers, _EXPECTED_KERNEL_COUNT)
        self._peers.clear()
        self._static.clear()


def _prepare_shared_adapter(
    runtime, specs, arguments, *, device, lib_tuple, gate_cfg: int, down_cfg: int, stats: SharedStats
):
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
    stats.skip_reason = None
    return _SharedAdapter(runtime, torch, dev, lib_tuple, gate_cfg, down_cfg, stats, plan)


@contextmanager
def install_shared(lib_path: str | PathLike[str], gate_cfg: int = 0, down_cfg: int = 0) -> Iterator[SharedStats]:
    """Temporarily hook MR-V100 2048-token shared-expert entries #67/#68 (GDN) and #178/#179 (QSA)."""
    if not _is_int(gate_cfg) or not (0 <= gate_cfg < _NUM_GATE_CFGS):
        raise ValueError(f"gate_cfg must be an integer in [0, {_NUM_GATE_CFGS - 1}]; got {gate_cfg!r}")
    if not _is_int(down_cfg) or not (0 <= down_cfg < _NUM_DOWN_CFGS):
        raise ValueError(f"down_cfg must be an integer in [0, {_NUM_DOWN_CFGS - 1}]; got {down_cfg!r}")
    resolved = Path(lib_path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"MR100 shared-expert native library not found: {resolved}")
    lib_tuple = _load_library(resolved)
    num_gate = int(lib_tuple[1]())
    num_down = int(lib_tuple[2]())
    if num_gate <= 0 or gate_cfg >= num_gate:
        raise ValueError(f"gate_cfg={gate_cfg} out of range for library ({num_gate} gate configs)")
    if num_down <= 0 or down_cfg >= num_down:
        raise ValueError(f"down_cfg={down_cfg} out of range for library ({num_down} down configs)")
    raw_gname = lib_tuple[3](gate_cfg)
    raw_dname = lib_tuple[4](down_cfg)
    gate_name = raw_gname.decode("utf-8", errors="replace") if isinstance(raw_gname, bytes) else None
    down_name = raw_dname.decode("utf-8", errors="replace") if isinstance(raw_dname, bytes) else None
    if gate_name in (None, "invalid") or down_name in (None, "invalid"):
        raise ValueError(f"Unsupported shared-expert config (gate_cfg={gate_cfg}, down_cfg={down_cfg})")

    stats = SharedStats(
        gate_cfg=gate_cfg,
        down_cfg=down_cfg,
        gate_cfg_name=gate_name,
        down_cfg_name=down_name,
        enabled=True,
    )
    refs: list[weakref.ref[_SharedAdapter]] = []
    from flagmega.runtime.backends.triton import runtime as triton_rt

    prev_prepare = triton_rt.prepare_native_prefill

    def _hooked_prepare(runtime, specs, arguments, *, device):
        base = prev_prepare(runtime, specs, arguments, device=device)
        shared = _prepare_shared_adapter(
            runtime,
            specs,
            arguments,
            device=device,
            lib_tuple=lib_tuple,
            gate_cfg=gate_cfg,
            down_cfg=down_cfg,
            stats=stats,
        )
        if shared is None:
            return base
        refs.append(weakref.ref(shared))
        return shared if base is None else _CompositeAdapter(base, shared)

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
