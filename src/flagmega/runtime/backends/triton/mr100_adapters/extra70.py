# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Standalone MR-V100 real-model extra BF16 projection (#112/#114/#119/#124/#74/#89) hook."""

from __future__ import annotations

import ctypes
import weakref
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path

from flagmega.runtime.backends.triton.mr100_adapters.bindings import CALLS

from . import common as _common

_EXPECTED_SCHEMA = _common._EXPECTED_SCHEMA
_EXPECTED_PLATFORM = _common._EXPECTED_PLATFORM
_EXPECTED_DEVICE_PREFIX = _common._EXPECTED_DEVICE_PREFIX
_EXPECTED_KERNEL_COUNT = _common._EXPECTED_KERNEL_COUNT
_EXPECTED_SEMANTIC_HASH = _common._EXPECTED_SEMANTIC_HASH
_PREFILL_TOKENS = _common._PREFILL_TOKENS
_RAW_POOL_DTYPES = _common._RAW_POOL_DTYPES

_CudaBuffer = _common._CudaBuffer
_CompositeAdapter = _common._CompositeAdapter
_as_int_scalar = _common._as_int_scalar
_extract_cuda_buffer = _common._extract_cuda_buffer
_in_bounds = _common._in_bounds
_is_int = _common._is_int
_resolve_device = _common._resolve_device
_resolve_stream = _common._resolve_stream
_read_shape = _common._read_shape

_M_TOTAL = _PREFILL_TOKENS  # 2048
_K_TOTAL = 2048
_BF16_BYTES = 2
_BF16_ALIGN = 2
_PAIR_ALIGN = 4
_UINT64_MAX = (1 << 64) - 1
_MAX_CFG = 5

_X_BYTES = _M_TOTAL * _K_TOTAL * _BF16_BYTES  # 8,388,608 bytes

_QSA_LAYERS = _common._QSA_NUM_LAYERS  # 10 (model layers 3, 7, ..., 39)
_QSA_CALL_OFFSET_BASE = _common._CALL_OFFSET_BASE  # 150
_QSA_CALL_OFFSET_STEP = _common._CALL_OFFSET_STEP  # 2
_QSA_WS_BASE_OFF = _common._WS_BASE_OFF  # 49,408 bytes
_QSA_RDATA_BASE = 2680345856
_QSA_RDATA_STRIDE = 2151126784
_MIN_OFFSET_TABLE_LEN = 30 * 5 + _QSA_LAYERS * 2  # 170

_PLE_ROWS_ROOT = 13
_RDATA_ROOT = _common._RDATA_ROOT  # 18
_WS_ROOT = _common._WS_ROOT  # 19
_OFFSETS_ROOT = _common._OFFSETS_ROOT  # 21
_TOKENS_ROOT = _common._TOKENS_ROOT  # 22
_ROOT_ARG_COUNT = _TOKENS_ROOT + 1  # 23

_BASE_SIG_NAMES = {
    _RDATA_ROOT: "rdata",
    _WS_ROOT: "workspace",
    _OFFSETS_ROOT: "_flagmega_function_offsets",
    _TOKENS_ROOT: "dim_tokens",
}
_QSA_SIG_NAMES = _common._QSA_EXPECTED_SIG_NAMES
_PLE_SIG_NAMES = {**_BASE_SIG_NAMES, _PLE_ROWS_ROOT: "ple_rows_1"}
_EXPECTED_SIG_NAMES = {**_QSA_SIG_NAMES, _PLE_ROWS_ROOT: "ple_rows_1"}

_QSA_POINTER_BINDINGS = _common._QSA_POINTER_BINDINGS
_QSA_ARG_BINDINGS = _common._QSA_ARG_BINDINGS
_QSA_BOUND_ARG_SOURCES = _common._QSA_BOUND_ARG_SOURCES
_PLE_ARG_BINDINGS = tuple((i, i) for i in range(_ROOT_ARG_COUNT))

# Explicitly excluded FP32 router entries ([N/8, K, 8] layout, FP32 output, K-step 128).
_EXCLUDED_ENTRY_IDS = frozenset({55, 166})


@dataclass(frozen=True)
class _EntrySpec:
    entry_id: int
    entry_symbol: str
    kind: str  # "qsa" or "ple"
    expected_call: str
    expected_count: int
    n_dim: int
    grid_row_div: int
    grid_n_tiles: int
    expected_grid: tuple[int, int, int]
    x_inner_rel: int  # relative to _QSA_WS_BASE_OFF for qsa, 0 in ple_rows_1 for ple
    w_add: int  # added to rd_base for qsa, absolute byte offset in rdata for ple
    y_inner_rel: int  # relative to _QSA_WS_BASE_OFF for qsa, absolute byte offset in ws for ple
    w_bytes: int
    y_bytes: int


# Pool-root byte offset formulas at dim_tokens = 2048 (K = 2048, BF16 = 2 bytes):
#   QSA (#112/#114/#119/#124, 10 layers each, layer_id in 0..9, call_off = 150 + 2 * layer_id):
#     ws_base  = 49,408
#     rd_base  = 2,680,345,856 + layer_id * 2,151,126,784
#     x_off    = ws_base + (65,536 + 2048 * 12,672) * 2 = 52,084,992 (8,388,608 B in workspace)
#     #112 (N=128): w_off = rd_base + 518,004,736 (524,288 B),
#                   y_off = ws_base + 65,536 * 2 = 180,480 (524,288 B)
#     #114 (N=512): w_off = rd_base + 515,907,584 (2,097,152 B),
#                   y_off = ws_base + (65,536 + 2048 * 128) * 2 = 704,768 (2,097,152 B)
#     #119 (N=512): w_off = rd_base + 486,547,456 (2,097,152 B),
#                   y_off = ws_base + (65,536 + 2048 * 4,736) * 2 = 19,579,136 (2,097,152 B)
#     #124 (N=512): w_off = rd_base + 488,644,608 (2,097,152 B),
#                   y_off = ws_base + (65,536 + 2048 * 4,224) * 2 = 17,481,984 (2,097,152 B)
#   PLE (#74/#89, 1 main-level call each, x = ple_rows_1 at root 13 offset 0):
#     #74 (N=8192): w_off = 778,814,208 * 2 = 1,557,628,416 (33,554,432 B),
#                   y_off = (24,704 + 2048 * 2,304) * 2 = 9,486,592 (33,554,432 B)
#     #89 (N=2048): w_off = 795,591,552 * 2 = 1,591,183,104 (8,388,608 B),
#                   y_off = (24,704 + 2048 * 128) * 2 = 573,696 (8,388,608 B)
_QSA_X_INNER_REL = (65536 + _PREFILL_TOKENS * 12672) * _BF16_BYTES

_ENTRY_SPECS_LIST: tuple[_EntrySpec, ...] = (
    _EntrySpec(
        entry_id=112,
        entry_symbol="flagmega_main_program_112",
        kind="qsa",
        expected_call=CALLS["QSA_RAW_KEY_VECTORIZED_COMPUTE"],
        expected_count=_QSA_LAYERS,
        n_dim=128,
        grid_row_div=1,
        grid_n_tiles=2,
        expected_grid=(_PREFILL_TOKENS * 2, 1, 1),
        x_inner_rel=_QSA_X_INNER_REL,
        w_add=518004736,
        y_inner_rel=65536 * _BF16_BYTES,
        w_bytes=_K_TOTAL * 128 * _BF16_BYTES,
        y_bytes=_M_TOTAL * 128 * _BF16_BYTES,
    ),
    _EntrySpec(
        entry_id=114,
        entry_symbol="flagmega_main_program_114",
        kind="qsa",
        expected_call=CALLS["QSA_INDEX_QUERY_VECTORIZED_COMPUTE"],
        expected_count=_QSA_LAYERS,
        n_dim=512,
        grid_row_div=1,
        grid_n_tiles=8,
        expected_grid=(_PREFILL_TOKENS * 8, 1, 1),
        x_inner_rel=_QSA_X_INNER_REL,
        w_add=515907584,
        y_inner_rel=(65536 + _PREFILL_TOKENS * 128) * _BF16_BYTES,
        w_bytes=_K_TOTAL * 512 * _BF16_BYTES,
        y_bytes=_M_TOTAL * 512 * _BF16_BYTES,
    ),
    _EntrySpec(
        entry_id=119,
        entry_symbol="flagmega_main_program_119",
        kind="qsa",
        expected_call=CALLS["QSA_KEY_VECTORIZED_COMPUTE"],
        expected_count=_QSA_LAYERS,
        n_dim=512,
        grid_row_div=1,
        grid_n_tiles=8,
        expected_grid=(_PREFILL_TOKENS * 8, 1, 1),
        x_inner_rel=_QSA_X_INNER_REL,
        w_add=486547456,
        y_inner_rel=(65536 + _PREFILL_TOKENS * 4736) * _BF16_BYTES,
        w_bytes=_K_TOTAL * 512 * _BF16_BYTES,
        y_bytes=_M_TOTAL * 512 * _BF16_BYTES,
    ),
    _EntrySpec(
        entry_id=124,
        entry_symbol="flagmega_main_program_124",
        kind="qsa",
        expected_call=CALLS["QSA_VALUE_VECTORIZED_COMPUTE"],
        expected_count=_QSA_LAYERS,
        n_dim=512,
        grid_row_div=1,
        grid_n_tiles=8,
        expected_grid=(_PREFILL_TOKENS * 8, 1, 1),
        x_inner_rel=_QSA_X_INNER_REL,
        w_add=488644608,
        y_inner_rel=(65536 + _PREFILL_TOKENS * 4224) * _BF16_BYTES,
        w_bytes=_K_TOTAL * 512 * _BF16_BYTES,
        y_bytes=_M_TOTAL * 512 * _BF16_BYTES,
    ),
    _EntrySpec(
        entry_id=74,
        entry_symbol="flagmega_main_program_74",
        kind="ple",
        expected_call="n116.vectorized.compute",
        expected_count=1,
        n_dim=8192,
        grid_row_div=2,
        grid_n_tiles=128,
        expected_grid=(((_PREFILL_TOKENS + 1) // 2) * 128, 1, 1),
        x_inner_rel=0,
        w_add=778814208 * _BF16_BYTES,
        y_inner_rel=(24704 + _PREFILL_TOKENS * 2304) * _BF16_BYTES,
        w_bytes=_K_TOTAL * 8192 * _BF16_BYTES,
        y_bytes=_M_TOTAL * 8192 * _BF16_BYTES,
    ),
    _EntrySpec(
        entry_id=89,
        entry_symbol="flagmega_main_program_89",
        kind="ple",
        expected_call="layer_1_ple_value.vectorized.compute",
        expected_count=1,
        n_dim=2048,
        grid_row_div=1,
        grid_n_tiles=32,
        expected_grid=(_PREFILL_TOKENS * 32, 1, 1),
        x_inner_rel=0,
        w_add=795591552 * _BF16_BYTES,
        y_inner_rel=(24704 + _PREFILL_TOKENS * 128) * _BF16_BYTES,
        w_bytes=_K_TOTAL * 2048 * _BF16_BYTES,
        y_bytes=_M_TOTAL * 2048 * _BF16_BYTES,
    ),
)

_ENTRY_SPECS: dict[str, _EntrySpec] = {spec.entry_symbol: spec for spec in _ENTRY_SPECS_LIST}
_ENTRY_SPECS_BY_ID: dict[int, _EntrySpec] = {spec.entry_id: spec for spec in _ENTRY_SPECS_LIST}
_SUPPORTED_ENTRY_IDS = frozenset(_ENTRY_SPECS_BY_ID)


def _init_by_entry(configs: Mapping[int, int]) -> dict[str, dict[str, int]]:
    return {_ENTRY_SPECS_BY_ID[eid].entry_symbol: {"registered": 0, "launched": 0, "fallbacks": 0} for eid in configs}


@dataclass
class ExtraStats:
    """Diagnostic counters and live toggle (`enabled`) for extra prefill projections."""

    configs: dict[int, int] = field(default_factory=dict)
    enabled: bool = True
    registered: int = 0
    launched: int = 0
    fallbacks: int = 0
    disabled_fallbacks: int = 0
    prepare_skips: int = 0
    skip_reason: str | None = None
    last_fallback_reason: str | None = None
    reasons: dict[str, int] = field(default_factory=dict)
    by_entry: dict[str, dict[str, int]] = field(default_factory=dict)


@dataclass(frozen=True)
class _ExtraOp:
    entry_symbol: str
    entry_id: int
    kind: str
    cfg: int
    layer_id: int
    call_offsets: int
    expected_grid: tuple[int, int, int]
    x_off: int
    w_off: int
    y_off: int
    w_bytes: int
    y_bytes: int


def _validate_configs(configs: object) -> dict[int, int]:
    if not isinstance(configs, Mapping) or len(configs) == 0:
        raise ValueError(f"configs must be a non-empty mapping of entry_id -> cfg in [0, {_MAX_CFG}]; got {configs!r}")
    normalized: dict[int, int] = {}
    for entry_id, cfg in configs.items():
        if not _is_int(entry_id):
            raise ValueError(f"entry_id must be an int; got {entry_id!r}")
        if entry_id in _EXCLUDED_ENTRY_IDS:
            raise ValueError(f"entry #{entry_id} (FP32 router) is not supported by fm_extra")
        if entry_id not in _SUPPORTED_ENTRY_IDS:
            raise ValueError(f"unsupported entry_id {entry_id!r}; supported entries are {sorted(_SUPPORTED_ENTRY_IDS)}")
        if not _is_int(cfg) or not (0 <= cfg <= _MAX_CFG):
            raise ValueError(f"cfg for entry #{entry_id} must be an integer in [0, {_MAX_CFG}]; got {cfg!r}")
        normalized[int(entry_id)] = int(cfg)
    return normalized


def _load_library(path: Path):
    cdll = ctypes.CDLL(str(path))
    fn = cdll.fm_extra
    fn.argtypes = (
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    )
    fn.restype = ctypes.c_int
    return cdll, fn


def _range_wraps(base: int, length: int) -> bool:
    return base < 0 or length < 0 or base > (_UINT64_MAX - length)


def _ranges_overlap(a: int, a_bytes: int, b: int, b_bytes: int) -> bool:
    if a_bytes == 0 or b_bytes == 0:
        return False
    return (b - a) < a_bytes if a < b else (a - b) < b_bytes


def _check_rdata(b: _CudaBuffer, raw: object, w_off: int, w_bytes: int) -> bool:
    if b.dtype not in _RAW_POOL_DTYPES or (b.ptr + w_off) % _PAIR_ALIGN != 0:
        return False
    shape = _read_shape(raw)
    if shape is not None and len(shape) == 0:
        return False
    return _in_bounds(w_off, w_bytes, b.nbytes, _PAIR_ALIGN) and not _range_wraps(b.ptr + w_off, w_bytes)


def _check_ws_qsa(b: _CudaBuffer, raw: object, x_off: int, y_off: int, y_bytes: int) -> bool:
    if b.dtype not in _RAW_POOL_DTYPES or (b.ptr + x_off) % _PAIR_ALIGN != 0 or (b.ptr + y_off) % _BF16_ALIGN != 0:
        return False
    shape = _read_shape(raw)
    if shape is not None and len(shape) == 0:
        return False
    return (
        _in_bounds(x_off, _X_BYTES, b.nbytes, _PAIR_ALIGN)
        and _in_bounds(y_off, y_bytes, b.nbytes, _BF16_ALIGN)
        and not _range_wraps(b.ptr + x_off, _X_BYTES)
        and not _range_wraps(b.ptr + y_off, y_bytes)
        and not _ranges_overlap(y_off, y_bytes, x_off, _X_BYTES)
    )


def _check_ws_ple(b: _CudaBuffer, raw: object, y_off: int, y_bytes: int) -> bool:
    if b.dtype not in _RAW_POOL_DTYPES or (b.ptr + y_off) % _BF16_ALIGN != 0:
        return False
    shape = _read_shape(raw)
    if shape is not None and len(shape) == 0:
        return False
    return _in_bounds(y_off, y_bytes, b.nbytes, _BF16_ALIGN) and not _range_wraps(b.ptr + y_off, y_bytes)


def _check_ple_rows(b: _CudaBuffer, raw: object, *, min_rows: int = _M_TOTAL) -> bool:
    min_bytes = min_rows * _K_TOTAL * _BF16_BYTES
    if b.dtype != "bfloat16" or b.ptr % _PAIR_ALIGN != 0:
        return False
    shape = _read_shape(raw)
    if shape is not None:
        if len(shape) == 0:
            return False
        if len(shape) == 1:
            if shape[0] < min_rows * _K_TOTAL:
                return False
        elif len(shape) == 2:
            if shape[0] < min_rows or shape[1] != _K_TOTAL:
                return False
        elif len(shape) == 3:
            if not (
                (shape[0] == 1 and shape[1] >= min_rows and shape[2] == _K_TOTAL)
                or (shape[0] >= min_rows and shape[1] * shape[2] == _K_TOTAL)
            ):
                return False
        else:
            return False
    return _in_bounds(0, min_bytes, b.nbytes, _PAIR_ALIGN) and not _range_wraps(b.ptr, min_bytes)


def _is_tokens_sym(expr: object) -> bool:
    if not isinstance(expr, Mapping) or expr.get("kind") != "symbolic":
        return False
    lo, hi = expr.get("minimum"), expr.get("maximum")
    return expr.get("name") == "tokens" and _is_int(lo) and _is_int(hi) and lo <= _PREFILL_TOKENS <= hi


def _is_fixed_int(expr: object, expected: int) -> bool:
    if _is_int(expr):
        return expr == expected
    if isinstance(expr, Mapping):
        val = expr.get("value")
        return expr.get("kind") == "fixed" and _is_int(val) and val == expected
    return False


def _is_ceil_div_tokens(expr: object, divisor: int) -> bool:
    if not isinstance(expr, Mapping) or expr.get("kind") != "expr" or expr.get("op") != "ceil_div":
        return False
    ops = expr.get("operands")
    if not isinstance(ops, Sequence) or isinstance(ops, (str, bytes)) or len(ops) != 2:
        return False
    return _is_tokens_sym(ops[0]) and _is_fixed_int(ops[1], divisor)


def _valid_dynamic_grid(dgrid: object, entry: _EntrySpec) -> bool:
    if dgrid is None:
        return True
    if not isinstance(dgrid, Sequence) or isinstance(dgrid, (str, bytes)) or len(dgrid) != 3:
        return False
    if not (_is_fixed_int(dgrid[1], 1) and _is_fixed_int(dgrid[2], 1)):
        return False
    expr = dgrid[0]
    if not isinstance(expr, Mapping) or expr.get("kind") != "expr" or expr.get("op") != "mul":
        return False
    ops = expr.get("operands")
    if not isinstance(ops, Sequence) or isinstance(ops, (str, bytes)) or len(ops) != 2:
        return False
    a, b = ops[0], ops[1]
    if entry.grid_row_div == 1:
        return (_is_tokens_sym(a) and _is_fixed_int(b, entry.grid_n_tiles)) or (
            _is_tokens_sym(b) and _is_fixed_int(a, entry.grid_n_tiles)
        )
    return (_is_ceil_div_tokens(a, entry.grid_row_div) and _is_fixed_int(b, entry.grid_n_tiles)) or (
        _is_ceil_div_tokens(b, entry.grid_row_div) and _is_fixed_int(a, entry.grid_n_tiles)
    )


def _valid_bindings(bnds: Sequence[Mapping], ptr_spec, arg_spec) -> bool:
    return not any(
        bnds[p].get("kind") != "pointer"
        or bnds[p].get("dtype") != dt
        or bnds[p].get("source") != src
        or bnds[p].get("byte_offset") != 0
        or bnds[p].get("scope_stride_bytes", 0) != 0
        or "linear_source" in bnds[p]
        for p, src, dt in ptr_spec
    ) and not any(
        bnds[p].get("kind") != "argument"
        or bnds[p].get("source") != src
        or bnds[p].get("byte_offset", 0) != 0
        or bnds[p].get("scope_stride_bytes", 0) != 0
        or "linear_source" in bnds[p]
        for p, src in arg_spec
    )


def _check_extra_metadata(runtime, specs, arguments, torch, dev, active_specs: Mapping[str, _EntrySpec]):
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
        return None, (), (), err
    if (
        cg.get("distributed_device_dptr", False)
        or cg.get("device_context_abi") is not None
        or cg.get("device_window_storage") is not None
    ):
        return None, (), (), "incompatible_device_context"
    if len(arguments) < _ROOT_ARG_COUNT:
        return None, (), (), "incomplete_root_arguments"
    has_qsa = any(entry.kind == "qsa" for entry in active_specs.values())
    has_ple = any(entry.kind == "ple" for entry in active_specs.values())
    expected_sig_names = dict(_BASE_SIG_NAMES)
    if has_qsa:
        expected_sig_names.update(_QSA_SIG_NAMES)
    if has_ple:
        expected_sig_names[_PLE_ROWS_ROOT] = "ple_rows_1"
    rb = getattr(runtime, "runtime_binding", None)
    sig = cg.get("signature_arguments") or (rb.get("signature") if isinstance(rb, Mapping) else None)
    if sig is not None and (
        not isinstance(sig, Sequence)
        or isinstance(sig, (str, bytes))
        or len(sig) < _ROOT_ARG_COUNT
        or any(sig[i] != n for i, n in expected_sig_names.items())
    ):
        return None, (), (), "signature_mismatch"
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
        for sym in active_specs
    ):
        return None, (), (), "invalid_program_source"
    vals: Sequence[int] = ()
    strides: Sequence[int] = ()
    if has_qsa:
        tables = cg.get("function_offset_tables")
        if (
            not isinstance(tables, Sequence)
            or isinstance(tables, (str, bytes))
            or not tables
            or not isinstance(tables[0], Mapping)
        ):
            return None, (), (), "invalid_offset_table"
        tbl = tables[0]
        raw_vals, raw_strides = tbl.get("values"), tbl.get("linear_strides")
        if (
            tbl.get("dtype") != "int64"
            or tbl.get("name") != "_flagmega_function_offsets"
            or tbl.get("linear_symbol") != "tokens"
            or not isinstance(raw_vals, Sequence)
            or isinstance(raw_vals, (str, bytes))
            or not isinstance(raw_strides, Sequence)
            or isinstance(raw_strides, (str, bytes))
            or len(raw_vals) != len(raw_strides)
            or len(raw_vals) < _MIN_OFFSET_TABLE_LEN
            or not all(_is_int(v) and _is_int(s) for v, s in zip(raw_vals, raw_strides, strict=True))
        ):
            return None, (), (), "invalid_offset_table_entries"
        vals, strides = raw_vals, raw_strides
    return cg, vals, strides, None


def _plan_single_extra(
    sym: str, entry: _EntrySpec, spec: Mapping, cg, cfg: int, vals, strides, exp_qsa, exp_ple, seen
) -> tuple[_ExtraOp | None, str | None]:
    grid, calls = spec.get("grid"), spec.get("calls")
    bnds, sdyn = spec.get("argument_bindings"), spec.get("dynamic_argument_indices")
    expected_bnds = 18 if entry.kind == "qsa" else _ROOT_ARG_COUNT
    if (
        spec.get("requires_grid_wide_sync", False)
        or spec.get("program_kind", "ordinary") != "ordinary"
        or spec.get("invocation_kind", "program") != "program"
        or not _common._valid_grid(grid, entry.expected_grid)
        or not _valid_dynamic_grid(spec.get("dynamic_grid_expressions"), entry)
        or spec.get("num_warps", cg.get("num_warps")) != 4
        or (
            calls is not None
            and (
                not isinstance(calls, Sequence)
                or isinstance(calls, (str, bytes))
                or list(calls) != [entry.expected_call]
            )
        )
        or not isinstance(bnds, Sequence)
        or isinstance(bnds, (str, bytes))
        or len(bnds) != expected_bnds
        or not all(isinstance(b, Mapping) for b in bnds)
        or not isinstance(sdyn, Sequence)
        or isinstance(sdyn, (str, bytes))
        or not all(_is_int(i) for i in sdyn)
    ):
        return None, f"invalid_{sym}_spec"
    if entry.kind == "qsa":
        if not _valid_bindings(bnds, _QSA_POINTER_BINDINGS, _QSA_ARG_BINDINGS):
            return None, f"invalid_{sym}_bindings"
        b_lid, b_adv, b_coff = bnds[5], bnds[11], bnds[17]
        lid, adv, coff = b_lid.get("value"), b_adv.get("value"), b_coff.get("value")
        if (
            b_lid.get("kind") != "immediate"
            or b_lid.get("dtype") not in (None, "int32")
            or not _is_int(lid)
            or not (0 <= lid < _QSA_LAYERS)
            or b_adv.get("kind") != "immediate"
            or b_adv.get("dtype") not in (None, "bool")
            or not isinstance(adv, bool)
            or adv != (lid == _QSA_LAYERS - 1)
            or b_coff.get("kind") != "immediate"
            or b_coff.get("dtype") not in (None, "int64")
            or not _is_int(coff)
            or coff != _QSA_CALL_OFFSET_BASE + lid * _QSA_CALL_OFFSET_STEP
        ):
            return None, f"invalid_{sym}_immediates"
        if len(sdyn) != len(set(sdyn)) or set(sdyn) != exp_qsa or lid in seen[sym]:
            return None, f"invalid_{sym}_layer_or_dynamic"
        rd_base = _QSA_RDATA_BASE + lid * _QSA_RDATA_STRIDE
        if vals[coff] + _PREFILL_TOKENS * strides[coff] != rd_base:
            return None, "qsa_offset_table_mismatch"
        x_off = _QSA_WS_BASE_OFF + entry.x_inner_rel
        w_off = rd_base + entry.w_add
        y_off = _QSA_WS_BASE_OFF + entry.y_inner_rel
        if _ranges_overlap(y_off, entry.y_bytes, x_off, _X_BYTES):
            return None, "overlapping_xy_plan"
    else:
        call_path = spec.get("call_path")
        if call_path is not None and (
            not isinstance(call_path, Sequence) or isinstance(call_path, (str, bytes)) or len(call_path) != 0
        ):
            return None, f"invalid_{sym}_spec"
        if not _valid_bindings(bnds, (), _PLE_ARG_BINDINGS):
            return None, f"invalid_{sym}_bindings"
        lid, coff = 0, -1
        if len(sdyn) != len(set(sdyn)) or set(sdyn) != exp_ple or lid in seen[sym]:
            return None, f"invalid_{sym}_layer_or_dynamic"
        x_off, w_off, y_off = entry.x_inner_rel, entry.w_add, entry.y_inner_rel
    seen[sym].add(lid)
    return _ExtraOp(
        sym,
        entry.entry_id,
        entry.kind,
        cfg,
        lid,
        coff,
        entry.expected_grid,
        x_off,
        w_off,
        y_off,
        entry.w_bytes,
        entry.y_bytes,
    ), None


def _validate_extra_roots(arguments, ops: Mapping[int, _ExtraOp], dyn_pos, has_ple: bool, torch, dev):
    ple_min_rows = _M_TOTAL
    if has_ple and _PLE_ROWS_ROOT in dyn_pos:
        prep_tok = _as_int_scalar(arguments[_TOKENS_ROOT], torch)
        if prep_tok is not None and 1 <= prep_tok < _PREFILL_TOKENS:
            ple_min_rows = prep_tok
    static_bufs: dict[int, _CudaBuffer] = {}
    root_bufs: dict[int, _CudaBuffer] = {}
    required_roots = [_RDATA_ROOT, _WS_ROOT] + ([_PLE_ROWS_ROOT] if has_ple else [])
    for ridx in required_roots:
        raw = arguments[ridx]
        buf = _extract_cuda_buffer(raw, torch, dev)
        if buf is None:
            return None, f"invalid_root_buffer_{ridx}"
        if ridx == _RDATA_ROOT:
            ok = all(_check_rdata(buf, raw, op.w_off, op.w_bytes) for op in ops.values())
        elif ridx == _WS_ROOT:
            ok = all(
                _check_ws_qsa(buf, raw, op.x_off, op.y_off, op.y_bytes)
                if op.kind == "qsa"
                else _check_ws_ple(buf, raw, op.y_off, op.y_bytes)
                for op in ops.values()
            )
        else:
            ok = _check_ple_rows(buf, raw, min_rows=ple_min_rows)
        if not ok:
            return None, f"root_bounds_failed_{ridx}"
        root_bufs[ridx] = buf
        if ridx not in dyn_pos:
            static_bufs[ridx] = buf
    rd_buf, ws_buf, ple_buf = root_bufs[_RDATA_ROOT], root_bufs[_WS_ROOT], root_bufs.get(_PLE_ROWS_ROOT)
    ple_check_bytes = ple_min_rows * _K_TOTAL * _BF16_BYTES
    for op in ops.values():
        y_ptr, w_ptr = ws_buf.ptr + op.y_off, rd_buf.ptr + op.w_off
        if op.kind == "qsa":
            x_ptr, x_bytes = ws_buf.ptr + op.x_off, _X_BYTES
        else:
            assert ple_buf is not None
            x_ptr, x_bytes = ple_buf.ptr + op.x_off, ple_check_bytes
        if _ranges_overlap(y_ptr, op.y_bytes, x_ptr, x_bytes) or _ranges_overlap(y_ptr, op.y_bytes, w_ptr, op.w_bytes):
            return None, "overlapping_root_buffers"
    return static_bufs, None


def _validate_and_plan(runtime, specs, arguments, torch, dev, configs: Mapping[int, int]):
    active_specs: dict[str, _EntrySpec] = {
        _ENTRY_SPECS_BY_ID[eid].entry_symbol: _ENTRY_SPECS_BY_ID[eid] for eid in configs
    }
    cg, vals, strides, err = _check_extra_metadata(runtime, specs, arguments, torch, dev, active_specs)
    if cg is None:
        return None, err
    raw_dyn = cg.get("dynamic_argument_indices")
    if (
        not isinstance(raw_dyn, Sequence)
        or isinstance(raw_dyn, (str, bytes))
        or not all(_is_int(x) and 0 <= x < len(arguments) for x in raw_dyn)
        or len(set(raw_dyn)) != len(raw_dyn)
    ):
        return None, "invalid_dynamic_indices"
    root_dyn = tuple(raw_dyn)
    if _TOKENS_ROOT not in root_dyn:
        return None, "missing_dynamic_tokens"
    dyn_pos = {r: p for p, r in enumerate(root_dyn)}
    exp_qsa = {p for p, s in _QSA_BOUND_ARG_SOURCES if s in dyn_pos}
    exp_ple = {p for p, s in _PLE_ARG_BINDINGS if s in dyn_pos}
    ops: dict[int, _ExtraOp] = {}
    seen: dict[str, set[int]] = {sym: set() for sym in active_specs}
    for idx, spec in enumerate(specs):
        if not isinstance(spec, Mapping):
            continue
        sym = spec.get("entry_symbol")
        entry = active_specs.get(sym) if isinstance(sym, str) else None
        if entry is None:
            continue
        op, op_err = _plan_single_extra(
            sym, entry, spec, cg, configs[entry.entry_id], vals, strides, exp_qsa, exp_ple, seen
        )
        if op_err is not None or op is None:
            return None, op_err
        ops[idx] = op
    expected_op_count = sum(entry.expected_count for entry in active_specs.values())
    if len(ops) != expected_op_count or any(
        seen[sym] != set(range(entry.expected_count)) for sym, entry in active_specs.items()
    ):
        return None, "incomplete_layer_coverage"
    has_ple = any(entry.kind == "ple" for entry in active_specs.values())
    static_bufs, err = _validate_extra_roots(arguments, ops, dyn_pos, has_ple, torch, dev)
    if err is not None or static_bufs is None:
        return None, err
    return (len(root_dyn), dyn_pos, static_bufs, ops), None


class _ExtraLaunchPeer:
    def __init__(self, wrapped: object, adapter: _ExtraAdapter, op: _ExtraOp) -> None:
        self._wrapped, self._adapter, self._op = wrapped, adapter, op

    def __getattr__(self, name: str):
        return getattr(self._wrapped, name)

    def launch(self, *args, stream=None, **kwargs) -> None:
        if not self._adapter.try_launch(self._op, args, stream, kwargs):
            self._wrapped.launch(*args, stream=stream, **kwargs)


class _ExtraAdapter:
    def __init__(self, runtime, torch, dev, lib_tuple, stats: ExtraStats, plan) -> None:
        self._rt_ref = weakref.ref(runtime)
        self._torch, self._dev, self._cdll, self._fn, self.stats = (
            torch,
            dev,
            lib_tuple[0],
            lib_tuple[1],
            stats,
        )
        self._arity, self._dyn_pos, self._static, self._ops = plan
        self._bound_stream: int | None = None
        self._uninstalled = False
        self._peers: dict[int, _ExtraLaunchPeer] = {}

    def wrap(self, index: int, program: object) -> object:
        op = self._ops.get(index)
        if op is None:
            return program
        peer = _ExtraLaunchPeer(program, self, op)
        self._peers[index] = peer
        self.stats.registered += 1
        self.stats.by_entry[op.entry_symbol]["registered"] += 1
        return peer

    def _fb(self, op: _ExtraOp, reason: str, *, disabled: bool = False) -> bool:
        self.stats.fallbacks += 1
        self.stats.disabled_fallbacks += int(disabled)
        self.stats.last_fallback_reason = reason
        self.stats.reasons[reason] = self.stats.reasons.get(reason, 0) + 1
        self.stats.by_entry[op.entry_symbol]["fallbacks"] += 1
        return False

    def _buf(self, ridx: int, args: tuple[object, ...]) -> tuple[_CudaBuffer | None, object]:
        pos = self._dyn_pos.get(ridx)
        if pos is None:
            return self._static.get(ridx), None
        raw = args[pos]
        return _extract_cuda_buffer(raw, self._torch, self._dev), raw

    def _check_launch_env(
        self, op: _ExtraOp, args: tuple[object, ...], stream, kwargs: dict[str, object]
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
        if sh is None:
            return None, "invalid_stream"
        if self._bound_stream is not None and sh != self._bound_stream:
            return None, "stream_mismatch"
        return sh, None

    def try_launch(self, op: _ExtraOp, args: tuple[object, ...], stream, kwargs: dict[str, object]) -> bool:
        if self._uninstalled:
            return False
        if not self.stats.enabled:
            return self._fb(op, "disabled", disabled=True)
        sh, err = self._check_launch_env(op, args, stream, kwargs)
        if err is not None or sh is None:
            return self._fb(op, err or "invalid_stream")

        rd, rd_raw = self._buf(_RDATA_ROOT, args)
        if rd is None or (_RDATA_ROOT in self._dyn_pos and not _check_rdata(rd, rd_raw, op.w_off, op.w_bytes)):
            return self._fb(op, "invalid_rdata")
        ws, ws_raw = self._buf(_WS_ROOT, args)
        if op.kind == "qsa":
            if ws is None or (
                _WS_ROOT in self._dyn_pos and not _check_ws_qsa(ws, ws_raw, op.x_off, op.y_off, op.y_bytes)
            ):
                return self._fb(op, "invalid_workspace")
            x_ptr = ws.ptr + op.x_off
        else:
            if ws is None or (_WS_ROOT in self._dyn_pos and not _check_ws_ple(ws, ws_raw, op.y_off, op.y_bytes)):
                return self._fb(op, "invalid_workspace")
            ple, ple_raw = self._buf(_PLE_ROWS_ROOT, args)
            if ple is None or (_PLE_ROWS_ROOT in self._dyn_pos and not _check_ple_rows(ple, ple_raw)):
                return self._fb(op, "invalid_ple_rows")
            x_ptr = ple.ptr + op.x_off

        w_ptr, y_ptr = rd.ptr + op.w_off, ws.ptr + op.y_off
        if (x_ptr % _PAIR_ALIGN) != 0 or (w_ptr % _PAIR_ALIGN) != 0 or (y_ptr % _BF16_ALIGN) != 0:
            return self._fb(op, "misaligned_buffers")
        if _range_wraps(x_ptr, _X_BYTES) or _range_wraps(w_ptr, op.w_bytes) or _range_wraps(y_ptr, op.y_bytes):
            return self._fb(op, "address_overflow")
        if _ranges_overlap(y_ptr, op.y_bytes, x_ptr, _X_BYTES) or _ranges_overlap(y_ptr, op.y_bytes, w_ptr, op.w_bytes):
            return self._fb(op, "overlapping_buffers")

        if self._bound_stream is None:
            self._bound_stream = sh
        rc = self._fn(
            op.entry_id,
            op.cfg,
            ctypes.c_void_p(x_ptr),
            ctypes.c_void_p(w_ptr),
            ctypes.c_void_p(y_ptr),
            ctypes.c_void_p(sh),
        )
        if rc != 0:
            raise RuntimeError(
                f"MR100 fm_extra failed (entry={op.entry_symbol}, entry_id={op.entry_id}, "
                f"layer={op.layer_id}, cfg={op.cfg}, rc={rc})"
            )
        self.stats.launched += 1
        self.stats.by_entry[op.entry_symbol]["launched"] += 1
        return True

    def uninstall(self) -> None:
        self._uninstalled = True
        _common.unlink_peers_from_runtime(self._rt_ref(), self._peers, _EXPECTED_KERNEL_COUNT)
        self._peers.clear()
        self._static.clear()


def _prepare_extra_adapter(
    runtime,
    specs,
    arguments,
    *,
    device,
    lib_tuple,
    configs: Mapping[int, int],
    stats: ExtraStats,
):
    manifest = getattr(runtime, "manifest", None)
    if len(specs) != _EXPECTED_KERNEL_COUNT:
        return None
    if not isinstance(manifest, Mapping):
        stats.prepare_skips += 1
        stats.skip_reason = "invalid_manifest"
        return None
    t, p = manifest.get("target"), manifest.get("platform")
    if (
        (t is not None and t != _EXPECTED_PLATFORM)
        or (p is not None and p != _EXPECTED_PLATFORM)
        or (t != _EXPECTED_PLATFORM and p != _EXPECTED_PLATFORM)
    ):
        stats.prepare_skips += 1
        stats.skip_reason = "unsupported_platform"
        return None
    from flagmega.runtime.entries.tensor_abi import _torch

    torch = _torch()
    dev = _resolve_device(torch, device)
    if dev is None:
        stats.prepare_skips += 1
        stats.skip_reason = "cuda_device_unavailable"
        return None
    plan, reason = _validate_and_plan(runtime, specs, arguments, torch, dev, configs)
    if plan is None:
        stats.prepare_skips += 1
        stats.skip_reason = reason or "contract_validation_failed"
        return None
    stats.skip_reason = None
    return _ExtraAdapter(runtime, torch, dev, lib_tuple, stats, plan)


@contextmanager
def install_extra(
    lib_path: str | PathLike[str],
    configs: dict[int, int],
) -> Iterator[ExtraStats]:
    """Temporarily hook MR-V100 2048-token extra BF16 projection entries (#112/#114/#119/#124/#74/#89) to `fm_extra`."""
    normalized_configs = _validate_configs(configs)
    if not isinstance(lib_path, (str, PathLike)):
        raise ValueError(f"lib_path must be a path-like string; got {lib_path!r}")
    resolved = Path(lib_path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"MR100 extra native library not found: {resolved}")
    lib_tuple = _load_library(resolved)
    stats = ExtraStats(
        configs=dict(normalized_configs),
        enabled=True,
        by_entry=_init_by_entry(normalized_configs),
    )
    refs: list[weakref.ref[_ExtraAdapter]] = []
    from flagmega.runtime.backends.triton import runtime as triton_rt

    prev_prepare = triton_rt.prepare_native_prefill

    def _hooked_prepare(runtime, specs, arguments, *, device):
        base = prev_prepare(runtime, specs, arguments, device=device)
        extra = _prepare_extra_adapter(
            runtime,
            specs,
            arguments,
            device=device,
            lib_tuple=lib_tuple,
            configs=normalized_configs,
            stats=stats,
        )
        if extra is None:
            return base
        refs.append(weakref.ref(extra))
        return extra if base is None else _CompositeAdapter(base, extra)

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
