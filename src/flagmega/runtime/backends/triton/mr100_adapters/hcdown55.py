# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Standalone MR-V100 real-model HC-down (entries #7/#37/#101/#148) diagnostic hook."""

from __future__ import annotations

import ctypes
import weakref
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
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
_check_offsets = _common._check_offsets
_extract_cuda_buffer = _common._extract_cuda_buffer
_in_bounds = _common._in_bounds
_is_int = _common._is_int
_resolve_device = _common._resolve_device
_resolve_stream = _common._resolve_stream
_read_shape = _common._read_shape

_M_TOTAL = _PREFILL_TOKENS
_K_TOTAL = 8192
_N_TOTAL = 264
_N_TILES = 5
_EXPECTED_GRID = (_PREFILL_TOKENS * _N_TILES, 1, 1)

_BF16_ALIGN = 2
_PAIR_ALIGN = 4
_X_BYTES = _M_TOTAL * _K_TOTAL * 2  # 33,554,432 bytes
_W_BYTES = _K_TOTAL * _N_TOTAL * 2  # 4,325,376 bytes
_Y_BYTES = _M_TOTAL * _N_TOTAL * 2  # 1,081,344 bytes

_LINEAR_LAYERS = _common._NUM_LAYERS  # 30
_QSA_LAYERS = _common._QSA_NUM_LAYERS  # 10
_EXPECTED_OP_COUNT = 2 * (_LINEAR_LAYERS + _QSA_LAYERS)  # 80
_MIN_OFFSET_TABLE_LEN = _LINEAR_LAYERS * 5 + _QSA_LAYERS * 2  # 170

_QSA_CALL_OFFSET_BASE = _common._CALL_OFFSET_BASE  # 150
_QSA_CALL_OFFSET_STEP = _common._CALL_OFFSET_STEP  # 2
_QSA_WS_BASE_OFF = _common._WS_BASE_OFF  # 49408
_QSA_RDATA_BASE = 2680345856
_QSA_RDATA_STRIDE = 2151126784

_STATE0_ROOT = _common._STATE0_ROOT
_STATE1_ROOT = _common._STATE1_ROOT
_RDATA_ROOT = _common._RDATA_ROOT
_WS_ROOT = _common._WS_ROOT
_OFFSETS_ROOT = _common._OFFSETS_ROOT
_TOKENS_ROOT = _common._TOKENS_ROOT

_EXPECTED_SIG_NAMES = {**_common._EXPECTED_SIG_NAMES, **_common._QSA_EXPECTED_SIG_NAMES}
_LINEAR_POINTER_BINDINGS = ((0, _STATE0_ROOT, "bfloat16"), (1, _STATE1_ROOT, "float32"))
_LINEAR_ARG_BINDINGS = ((3, _TOKENS_ROOT), (4, _OFFSETS_ROOT), (5, _RDATA_ROOT), (6, _WS_ROOT))
_LINEAR_BOUND_ARG_SOURCES = tuple((p, s) for p, s, _ in _LINEAR_POINTER_BINDINGS) + _LINEAR_ARG_BINDINGS
_QSA_POINTER_BINDINGS = _common._QSA_POINTER_BINDINGS
_QSA_ARG_BINDINGS = _common._QSA_ARG_BINDINGS
_QSA_BOUND_ARG_SOURCES = _common._QSA_BOUND_ARG_SOURCES


@dataclass(frozen=True)
class _EntrySpec:
    kind: str
    expected_call: str
    num_layers: int
    x_rel: int
    y_rel: int
    w_add: int


_ENTRY_SPECS: dict[str, _EntrySpec] = {
    "flagmega_main_program_7": _EntrySpec(
        "linear",
        CALLS["LINEAR_ATTN_HC_DOWN_VECTORIZED_COMPUTE"],
        _LINEAR_LAYERS,
        (16384 + _PREFILL_TOKENS * 32768) * 2,
        (16384 + _PREFILL_TOKENS * 640) * 2,
        528753664,
    ),
    "flagmega_main_program_37": _EntrySpec(
        "linear",
        CALLS["LINEAR_MLP_HC_DOWN_VECTORIZED_COMPUTE"],
        _LINEAR_LAYERS,
        (16384 + _PREFILL_TOKENS * 8192) * 2,
        16384 * 2,
        533079040,
    ),
    "flagmega_main_program_101": _EntrySpec(
        "qsa",
        CALLS["QSA_ATTN_HC_DOWN_VECTORIZED_COMPUTE"],
        _QSA_LAYERS,
        (65536 + _PREFILL_TOKENS * 16384) * 2,
        65536 * 2,
        518529024,
    ),
    "flagmega_main_program_148": _EntrySpec(
        "qsa",
        CALLS["QSA_MLP_HC_DOWN_VECTORIZED_COMPUTE"],
        _QSA_LAYERS,
        (65536 + _PREFILL_TOKENS * 16384) * 2,
        65536 * 2,
        522854400,
    ),
}


@dataclass
class HcDownStats:
    """Diagnostic counters and live toggle (`enabled`) for with/without HC-down on one backend."""

    cfg: int = 1
    enabled: bool = True
    registered: int = 0
    launched: int = 0
    fallbacks: int = 0
    disabled_fallbacks: int = 0
    prepare_skips: int = 0
    scratch_bytes: int = 0
    skip_reason: str | None = None
    last_fallback_reason: str | None = None


@dataclass(frozen=True)
class _HcDownOp:
    entry_symbol: str
    layer_id: int
    call_offsets: int
    x_off: int
    w_off: int
    y_off: int
    uses_offset_table: bool


def _load_library(path: Path):
    cdll = ctypes.CDLL(str(path))
    fn = cdll.fm_hcdown
    fn.argtypes = (ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)
    fn.restype = ctypes.c_int
    return cdll, fn


def _ranges_overlap(a: int, a_bytes: int, b: int, b_bytes: int) -> bool:
    return (b - a) < a_bytes if a < b else (a - b) < b_bytes


def _check_rdata(b: _CudaBuffer, raw: object, w_off: int) -> bool:
    if b.dtype not in _RAW_POOL_DTYPES or (b.ptr + w_off) % _PAIR_ALIGN != 0:
        return False
    shape = _read_shape(raw)
    if shape is not None and len(shape) == 0:
        return False
    return _in_bounds(w_off, _W_BYTES, b.nbytes, _PAIR_ALIGN)


def _check_ws(b: _CudaBuffer, raw: object, x_off: int, y_off: int) -> bool:
    if b.dtype not in _RAW_POOL_DTYPES or (b.ptr + x_off) % _PAIR_ALIGN != 0 or (b.ptr + y_off) % _BF16_ALIGN != 0:
        return False
    shape = _read_shape(raw)
    if shape is not None and len(shape) == 0:
        return False
    return (
        _in_bounds(x_off, _X_BYTES, b.nbytes, _PAIR_ALIGN)
        and _in_bounds(y_off, _Y_BYTES, b.nbytes, _BF16_ALIGN)
        and not _ranges_overlap(y_off, _Y_BYTES, x_off, _X_BYTES)
    )


def _check_offsets_buf(b: _CudaBuffer, raw: object, entries: int) -> bool:
    if not _check_offsets(b, entries):
        return False
    shape = _read_shape(raw)
    return shape is None or len(shape) == 1


def _valid_dynamic_grid(dgrid: object) -> bool:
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
        and val == _N_TILES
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
    ) and not any(bnds[p].get("kind") != "argument" or bnds[p].get("source") != src for p, src in arg_spec)


def _check_hcdown_metadata(runtime, specs, torch, dev):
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
        for sym in _ENTRY_SPECS
    ):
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


def _plan_single_hcdown(sym: str, entry: _EntrySpec, spec: Mapping, cg, vals, strides, exp_lin, exp_qsa, seen):
    grid, calls = spec.get("grid"), spec.get("calls")
    bnds, sdyn = spec.get("argument_bindings"), spec.get("dynamic_argument_indices")
    expected_bnds = 8 if entry.kind == "linear" else 18
    if (
        spec.get("requires_grid_wide_sync", False)
        or not _common._valid_grid(grid, _EXPECTED_GRID)
        or not _valid_dynamic_grid(spec.get("dynamic_grid_expressions"))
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
    if entry.kind == "linear":
        if not _valid_bindings(bnds, _LINEAR_POINTER_BINDINGS, _LINEAR_ARG_BINDINGS):
            return None, f"invalid_{sym}_bindings"
        b_lid, b_coff = bnds[2], bnds[7]
        lid, coff = b_lid.get("value"), b_coff.get("value")
        if (
            b_lid.get("kind") != "immediate"
            or b_lid.get("dtype") not in (None, "int32")
            or not _is_int(lid)
            or not (0 <= lid < _LINEAR_LAYERS)
            or b_coff.get("kind") != "immediate"
            or b_coff.get("dtype") not in (None, "int64")
            or not _is_int(coff)
            or coff != lid * 5
        ):
            return None, f"invalid_{sym}_immediates"
        if len(sdyn) != len(set(sdyn)) or set(sdyn) != exp_lin or lid in seen[sym]:
            return None, f"invalid_{sym}_layer_or_dynamic"
        rd_base = vals[coff + 1] + _PREFILL_TOKENS * strides[coff + 1]
        ws_base = vals[coff + 4] + _PREFILL_TOKENS * strides[coff + 4]
        if rd_base < 0 or ws_base < 0:
            return None, "negative_frame_offset"
        uses_table = True
    else:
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
        ws_base, uses_table = _QSA_WS_BASE_OFF, False
    seen[sym].add(lid)
    x_off, w_off, y_off = ws_base + entry.x_rel, rd_base + entry.w_add, ws_base + entry.y_rel
    if _ranges_overlap(y_off, _Y_BYTES, x_off, _X_BYTES):
        return None, "overlapping_xy_plan"
    return _HcDownOp(sym, lid, coff, x_off, w_off, y_off, uses_table), None


def _validate_and_plan(runtime, specs, arguments, torch, dev):
    cg, vals, strides, err = _check_hcdown_metadata(runtime, specs, torch, dev)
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
    exp_lin = {p for p, s in _LINEAR_BOUND_ARG_SOURCES if s in dyn_pos}
    exp_qsa = {p for p, s in _QSA_BOUND_ARG_SOURCES if s in dyn_pos}

    ops: dict[int, _HcDownOp] = {}
    seen: dict[str, set[int]] = {sym: set() for sym in _ENTRY_SPECS}
    for idx, spec in enumerate(specs):
        if not isinstance(spec, Mapping):
            continue
        sym = spec.get("entry_symbol")
        entry = _ENTRY_SPECS.get(sym) if isinstance(sym, str) else None
        if entry is None:
            continue
        op, op_err = _plan_single_hcdown(sym, entry, spec, cg, vals, strides, exp_lin, exp_qsa, seen)
        if op_err is not None or op is None:
            return None, op_err
        ops[idx] = op

    if (
        len(ops) != _EXPECTED_OP_COUNT
        or len(arguments) <= _TOKENS_ROOT
        or any(seen[sym] != set(range(entry.num_layers)) for sym, entry in _ENTRY_SPECS.items())
    ):
        return None, "incomplete_layer_coverage"
    tlen = len(vals)
    static_bufs: dict[int, _CudaBuffer] = {}
    root_bufs: dict[int, _CudaBuffer] = {}
    for ridx in (_RDATA_ROOT, _WS_ROOT, _OFFSETS_ROOT):
        raw = arguments[ridx]
        buf = _extract_cuda_buffer(raw, torch, dev)
        if buf is None:
            return None, f"invalid_root_buffer_{ridx}"
        if (
            (ridx == _RDATA_ROOT and not all(_check_rdata(buf, raw, op.w_off) for op in ops.values()))
            or (ridx == _WS_ROOT and not all(_check_ws(buf, raw, op.x_off, op.y_off) for op in ops.values()))
            or (ridx == _OFFSETS_ROOT and not _check_offsets_buf(buf, raw, tlen))
        ):
            return None, f"root_bounds_failed_{ridx}"
        root_bufs[ridx] = buf
        if ridx not in dyn_pos:
            static_bufs[ridx] = buf
    rd_buf, ws_buf = root_bufs[_RDATA_ROOT], root_bufs[_WS_ROOT]
    if any(_ranges_overlap(ws_buf.ptr + op.y_off, _Y_BYTES, rd_buf.ptr + op.w_off, _W_BYTES) for op in ops.values()):
        return None, "overlapping_root_buffers"
    return (len(root_dyn), dyn_pos, tlen, static_bufs, ops), None


class _HcDownLaunchPeer:
    def __init__(self, wrapped: object, adapter: _HcDownAdapter, op: _HcDownOp) -> None:
        self._wrapped, self._adapter, self._op = wrapped, adapter, op

    def __getattr__(self, name: str):
        return getattr(self._wrapped, name)

    def launch(self, *args, stream=None, **kwargs) -> None:
        if not self._adapter.try_launch(self._op, args, stream, kwargs):
            self._wrapped.launch(*args, stream=stream, **kwargs)


class _HcDownAdapter:
    def __init__(self, runtime, torch, dev, lib_tuple, cfg: int, stats: HcDownStats, plan) -> None:
        self._rt_ref = weakref.ref(runtime)
        self._torch, self._dev = torch, dev
        self._cdll, self._fn, self._cfg, self.stats = lib_tuple[0], lib_tuple[1], cfg, stats
        self._arity, self._dyn_pos, self._tlen, self._static, self._ops = plan
        self._bound_stream: int | None = None
        self._uninstalled = False
        self._peers: dict[int, _HcDownLaunchPeer] = {}

    def wrap(self, index: int, program: object) -> object:
        op = self._ops.get(index)
        if op is None:
            return program
        peer = _HcDownLaunchPeer(program, self, op)
        self._peers[index] = peer
        self.stats.registered += 1
        return peer

    def _fb(self, reason: str, *, disabled: bool = False) -> bool:
        self.stats.fallbacks += 1
        self.stats.disabled_fallbacks += int(disabled)
        self.stats.last_fallback_reason = reason
        return False

    def _buf(self, ridx: int, args: tuple[object, ...]) -> tuple[_CudaBuffer | None, object]:
        pos = self._dyn_pos.get(ridx)
        if pos is None:
            return self._static.get(ridx), None
        raw = args[pos]
        return _extract_cuda_buffer(raw, self._torch, self._dev), raw

    def _check_launch_env(
        self, args: tuple[object, ...], stream, kwargs: dict[str, object]
    ) -> tuple[int | None, str | None]:
        if len(args) != self._arity:
            return None, "unexpected_call_shape"
        if _as_int_scalar(args[self._dyn_pos[_TOKENS_ROOT]], self._torch) != _PREFILL_TOKENS:
            return None, "non_2048_tokens"
        if kwargs:
            if set(kwargs) != {"grid"}:
                return None, "unexpected_call_shape"
            if kwargs["grid"] is not None and not _common._valid_grid(kwargs["grid"], _EXPECTED_GRID):
                return None, "unexpected_grid"
        if int(self._torch.cuda.current_device()) != int(self._dev.index):
            return None, "device_mismatch"
        if self._torch.cuda.is_current_stream_capturing():
            return None, "stream_capturing"
        sh = _resolve_stream(self._torch, self._dev, stream)
        if sh is None:
            return None, "invalid_stream"
        if self._bound_stream is None:
            self._bound_stream = sh
        elif sh != self._bound_stream:
            return None, "stream_mismatch"
        return sh, None

    def try_launch(self, op: _HcDownOp, args: tuple[object, ...], stream, kwargs: dict[str, object]) -> bool:
        if self._uninstalled:
            return False
        if not self.stats.enabled:
            return self._fb("disabled", disabled=True)
        sh, err = self._check_launch_env(args, stream, kwargs)
        if err is not None or sh is None:
            return self._fb(err or "invalid_stream")
        rd, rd_raw = self._buf(_RDATA_ROOT, args)
        if rd is None or (_RDATA_ROOT in self._dyn_pos and not _check_rdata(rd, rd_raw, op.w_off)):
            return self._fb("invalid_rdata")
        ws, ws_raw = self._buf(_WS_ROOT, args)
        if ws is None or (_WS_ROOT in self._dyn_pos and not _check_ws(ws, ws_raw, op.x_off, op.y_off)):
            return self._fb("invalid_workspace")
        if op.uses_offset_table:
            off, off_raw = self._buf(_OFFSETS_ROOT, args)
            if off is None or (
                _OFFSETS_ROOT in self._dyn_pos
                and not _check_offsets_buf(off, off_raw, max(self._tlen, op.call_offsets + 5))
            ):
                return self._fb("invalid_offsets")
        x_ptr, w_ptr, y_ptr = ws.ptr + op.x_off, rd.ptr + op.w_off, ws.ptr + op.y_off
        if _ranges_overlap(y_ptr, _Y_BYTES, x_ptr, _X_BYTES) or _ranges_overlap(y_ptr, _Y_BYTES, w_ptr, _W_BYTES):
            return self._fb("overlapping_buffers")
        rc = self._fn(
            self._cfg,
            ctypes.c_void_p(x_ptr),
            ctypes.c_void_p(w_ptr),
            ctypes.c_void_p(y_ptr),
            ctypes.c_void_p(sh),
        )
        if rc != 0:
            raise RuntimeError(
                f"MR100 fm_hcdown failed (entry={op.entry_symbol}, layer={op.layer_id}, cfg={self._cfg}, rc={rc})"
            )
        self.stats.launched += 1
        return True

    def uninstall(self) -> None:
        self._uninstalled = True
        _common.unlink_peers_from_runtime(self._rt_ref(), self._peers, _EXPECTED_KERNEL_COUNT)
        self._peers.clear()
        self._static.clear()


def _prepare_hcdown_adapter(runtime, specs, arguments, *, device, lib_tuple, cfg: int, stats: HcDownStats):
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
    return _HcDownAdapter(runtime, torch, dev, lib_tuple, cfg, stats, plan)


@contextmanager
def install_hcdown(lib_path: str | PathLike[str], cfg: int = 1) -> Iterator[HcDownStats]:
    """Temporarily hook MR-V100 2048-token HC-down entries #7/#37/#101/#148 to `fm_hcdown`."""
    if not _is_int(cfg) or cfg not in (0, 1, 2):
        raise ValueError(f"cfg must be 0, 1, or 2; got {cfg!r}")
    resolved = Path(lib_path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"MR100 HC-down native library not found: {resolved}")
    lib_tuple = _load_library(resolved)
    stats = HcDownStats(cfg=cfg, enabled=True)
    refs: list[weakref.ref[_HcDownAdapter]] = []
    from flagmega.runtime.backends.triton import runtime as triton_rt

    prev_prepare = triton_rt.prepare_native_prefill

    def _hooked_prepare(runtime, specs, arguments, *, device):
        base = prev_prepare(runtime, specs, arguments, device=device)
        hc = _prepare_hcdown_adapter(
            runtime, specs, arguments, device=device, lib_tuple=lib_tuple, cfg=cfg, stats=stats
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
