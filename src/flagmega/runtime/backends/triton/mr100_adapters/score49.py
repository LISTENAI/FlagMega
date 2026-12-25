# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Standalone MR-V100 real-model decode QSA score (entry #108_score) diagnostic hook."""

from __future__ import annotations

import ctypes
import weakref
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from os import PathLike
from pathlib import Path

from flagmega.runtime.backends.triton.mr100_adapters.bindings import CALLS, DECODE_HASH
from flagmega.runtime.backends.triton.mr100_adapters.sequence import NativeSequencePeer, SequenceKind

from . import common as _common

__all__ = ("ScoreStats", "install_score")

_EXPECTED_SCHEMA = _common._EXPECTED_SCHEMA
_EXPECTED_PLATFORM = _common._EXPECTED_PLATFORM
_EXPECTED_DEVICE_PREFIX = _common._EXPECTED_DEVICE_PREFIX
_RAW_POOL_DTYPES = _common._RAW_POOL_DTYPES

_CudaBuffer = _common._CudaBuffer
_CompositeAdapter = _common._CompositeAdapter
_check_offsets = _common._check_offsets
_extract_cuda_buffer = _common._extract_cuda_buffer
_in_bounds = _common._in_bounds
_is_int = _common._is_int
_resolve_device = _common._resolve_device
_resolve_stream = _common._resolve_stream

_NUM_LAYERS = _common._QSA_NUM_LAYERS
_NUM_Q_HEADS = _common._NUM_Q_HEADS
_NUM_KV_HEADS = _common._NUM_KV_HEADS
_HEAD_DIM = _common._HEAD_DIM
_BLOCK_SIZE = _common._BLOCK_SIZE
_NUM_SLOTS = _common._NUM_SLOTS
_KV_BLOCK_BYTES = _common._KV_BLOCK_BYTES
_MAX_PHYS_BLOCKS = _common._MAX_PHYS_BLOCKS
_check_seq_lens = _common._check_seq_lens
_read_shape = _common._read_shape

_EXPECTED_KERNEL_COUNT = 2534
_EXPECTED_SEMANTIC_HASH = DECODE_HASH
_ENTRY_SYMBOL = "flagmega_main_program_108_score"
_EXPECTED_CALL = CALLS["QSA_ATTENTION"]
_EXPECTED_GRID = (_NUM_Q_HEADS, 1, 1)
_EXPECTED_NUM_WARPS = 4
_MIN_KV_BLOCKS = 1

_CALL_OFFSET_BASE = 120
_CALL_OFFSET_STEP = 3
_WS_OFFSET_INDEX = 2
_MIN_OFFSET_TABLE_LEN = _CALL_OFFSET_BASE + _NUM_LAYERS * _CALL_OFFSET_STEP

_WS_SLICES = (
    (0, _NUM_SLOTS * 8, 8),
    (286848 * 2, _NUM_Q_HEADS * _HEAD_DIM * 2, 16),
    (147520 * 4, _NUM_Q_HEADS * _NUM_SLOTS * 4, 4),
    (180544 * 4, _NUM_Q_HEADS * 2 * 4, 4),
    (180608 * 4, _NUM_SLOTS * 4, 4),
)

_KV_ROOT, _SEQ_ROOT, _BT_ROOT, _WS_ROOT, _OFFSETS_ROOT = 3, 6, 7, 19, 21
_EXPECTED_SIG_LEN = 22
_EXPECTED_SIG_NAMES = {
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
    (3, _SEQ_ROOT, "int64"),
    (4, _BT_ROOT, "int32"),
    (6, 8, "bfloat16"),
    (7, 9, "int32"),
    (8, 10, "int32"),
    (9, 11, "int64"),
    (10, 12, "int32"),
    (12, 20, "uint8"),
)
_ARG_BINDINGS = ((13, _OFFSETS_ROOT), (14, 18), (15, _WS_ROOT))
_BOUND_ARG_SOURCES = tuple((pos, src) for pos, src, _ in _POINTER_BINDINGS) + _ARG_BINDINGS


@dataclass
class ScoreStats:
    """Diagnostic counters and live toggle (`enabled`) for decode #108_score.

    `launched` counts every native `q4_score` invocation (both eager calls and
    CUDA graph captures). `captured` counts the subset recorded while a stream
    is capturing a CUDA graph; subsequent GPU-only `graph.replay()` executions
    do not re-enter Python.
    """

    enabled: bool = True
    registered: int = 0
    noops: int = 0
    launched: int = 0
    captured: int = 0
    fallbacks: int = 0
    disabled_fallbacks: int = 0
    prepare_skips: int = 0
    skip_reason: str | None = None
    last_fallback_reason: str | None = None


@dataclass(frozen=True)
class _ScoreOp:
    layer_id: int
    call_offsets: int
    ws_off: int
    is_noop: bool = False


def _load_library(path: Path, *, symbol: str = "q4_score"):
    cdll = ctypes.CDLL(str(path))
    pfn = getattr(cdll, symbol)
    pfn.argtypes = (
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
    )
    pfn.restype = ctypes.c_int
    return cdll, pfn


def _check_kv(b: _CudaBuffer, raw: object) -> bool:
    if b.dtype not in ("bfloat16", "uint8") or b.ptr % 16 != 0 or b.nbytes % _KV_BLOCK_BYTES != 0:
        return False
    blocks = b.nbytes // _KV_BLOCK_BYTES
    if not (_MIN_KV_BLOCKS <= blocks <= _MAX_PHYS_BLOCKS):
        return False
    shape = _read_shape(raw)
    return not (
        b.dtype == "bfloat16"
        and shape is not None
        and len(shape) != 1
        and shape
        not in (
            (blocks, _NUM_LAYERS, 2, _BLOCK_SIZE, _NUM_KV_HEADS, _HEAD_DIM),
            (blocks, _NUM_LAYERS, 2, _BLOCK_SIZE, _NUM_KV_HEADS, _HEAD_DIM // 8, 8),
        )
    )


def _check_block_table(b: _CudaBuffer, raw: object) -> bool:
    if b.dtype != "int32" or b.ptr % 4 != 0 or b.nbytes % 4 != 0:
        return False
    entries = b.nbytes // 4
    if not (_MIN_KV_BLOCKS <= entries <= _MAX_PHYS_BLOCKS):
        return False
    shape = _read_shape(raw)
    return shape is None or len(shape) == 1 or (len(shape) == 2 and shape[0] == 1)


def _check_ws(b: _CudaBuffer, ws_off: int) -> bool:
    return (
        b.dtype in _RAW_POOL_DTYPES
        and b.ptr % 16 == 0
        and ws_off >= 0
        and ws_off % 256 == 0
        and all(_in_bounds(ws_off + o, s, b.nbytes, a) for o, s, a in _WS_SLICES)
    )


def _check_score_metadata(runtime, specs, torch, dev):
    cg, err = _common.validate_runtime_header(
        runtime, specs, torch, dev, expected_kernels=_EXPECTED_KERNEL_COUNT, expected_hash=_EXPECTED_SEMANTIC_HASH
    )
    if cg is None:
        return None, err
    if cg.get("distributed_device_dptr", False):
        return None, "distributed_not_supported"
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
        return None, "invalid_program_source"
    return cg, None


def _plan_score_ops(specs, cg, vals, expected_sdyn, *, flash_mode: bool):
    ops: dict[int, _ScoreOp] = {}
    noop_count = 0
    seen: set[int] = set()
    for idx, spec in enumerate(specs):
        if not isinstance(spec, Mapping):
            continue
        sym = spec.get("entry_symbol")
        if flash_mode and sym in ("flagmega_main_program_108_pv", "flagmega_main_program_108"):
            ops[idx] = _ScoreOp(-1, 0, 0, is_noop=True)
            noop_count += 1
            continue
        if sym != _ENTRY_SYMBOL:
            continue
        grid, calls = spec.get("grid"), spec.get("calls")
        bnds, sdyn = spec.get("argument_bindings"), spec.get("dynamic_argument_indices")
        if (
            spec.get("requires_grid_wide_sync", False)
            or spec.get("dynamic_grid_expressions") is not None
            or not _common._valid_grid(grid, _EXPECTED_GRID)
            or spec.get("num_warps", cg.get("num_warps")) != _EXPECTED_NUM_WARPS
            or (calls is not None and list(calls) != [_EXPECTED_CALL])
            or not isinstance(bnds, Sequence)
            or len(bnds) != 17
            or not all(isinstance(b, Mapping) for b in bnds)
            or not isinstance(sdyn, Sequence)
            or isinstance(sdyn, (str, bytes))
            or not all(_is_int(i) for i in sdyn)
        ):
            return None, 0, set(), "invalid_entry108_score_spec"
        if any(
            bnds[p].get("kind") != "pointer"
            or bnds[p].get("dtype") != dt
            or bnds[p].get("source") != src
            or bnds[p].get("byte_offset") != 0
            or bnds[p].get("scope_stride_bytes", 0) != 0
            or "linear_source" in bnds[p]
            for p, src, dt in _POINTER_BINDINGS
        ) or any(bnds[p].get("kind") != "argument" or bnds[p].get("source") != src for p, src in _ARG_BINDINGS):
            return None, 0, set(), "invalid_entry108_score_bindings"
        b5, b11, b16 = bnds[5], bnds[11], bnds[16]
        lid, adv, coff = b5.get("value"), b11.get("value"), b16.get("value")
        if (
            b5.get("kind") != "immediate"
            or b5.get("dtype") not in (None, "int32")
            or not _is_int(lid)
            or not (0 <= lid < _NUM_LAYERS)
            or b11.get("kind") != "immediate"
            or b11.get("dtype") not in (None, "bool")
            or not isinstance(adv, bool)
            or adv != (lid == _NUM_LAYERS - 1)
            or b16.get("kind") != "immediate"
            or b16.get("dtype") not in (None, "int64")
            or not _is_int(coff)
            or coff != _CALL_OFFSET_BASE + lid * _CALL_OFFSET_STEP
        ):
            return None, 0, set(), "invalid_entry108_score_immediates"
        if len(sdyn) != len(set(sdyn)) or set(sdyn) != expected_sdyn or lid in seen:
            return None, 0, set(), "invalid_entry108_score_layer_or_dynamic"
        ws_off = vals[coff + _WS_OFFSET_INDEX]
        if ws_off < 0 or ws_off % 256 != 0:
            return None, 0, set(), "invalid_workspace_offset"
        seen.add(lid)
        ops[idx] = _ScoreOp(lid, coff, ws_off)
    return ops, noop_count, seen, None


def _validate_and_plan(runtime, specs, arguments, torch, dev, *, flash_mode: bool = False):
    cg, err = _check_score_metadata(runtime, specs, torch, dev)
    if cg is None:
        return None, err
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
    expected_sdyn = {pos for pos, src in _BOUND_ARG_SOURCES if src in dyn_pos}

    ops, noop_count, seen, err = _plan_score_ops(specs, cg, vals, expected_sdyn, flash_mode=flash_mode)
    if err is not None or ops is None:
        return None, err
    score_ops = [op for op in ops.values() if not op.is_noop]
    if len(score_ops) != _NUM_LAYERS or seen != set(range(_NUM_LAYERS)) or len(arguments) < _EXPECTED_SIG_LEN:
        return None, "incomplete_layer_coverage"
    if flash_mode and noop_count != 2 * _NUM_LAYERS:
        return None, f"incomplete_flash_noop_coverage_{noop_count}"
    tlen = len(vals)
    static_bufs: dict[int, _CudaBuffer] = {}
    for ridx in (_KV_ROOT, _SEQ_ROOT, _BT_ROOT, _WS_ROOT, _OFFSETS_ROOT):
        raw = arguments[ridx]
        buf = _extract_cuda_buffer(raw, torch, dev)
        if buf is None:
            return None, f"invalid_root_buffer_{ridx}"
        if (
            (ridx == _KV_ROOT and not _check_kv(buf, raw))
            or (ridx == _SEQ_ROOT and not _check_seq_lens(buf, raw))
            or (ridx == _BT_ROOT and not _check_block_table(buf, raw))
            or (ridx == _WS_ROOT and not all(_check_ws(buf, op.ws_off) for op in score_ops))
            or (ridx == _OFFSETS_ROOT and not _check_offsets(buf, tlen))
        ):
            return None, f"root_bounds_failed_{ridx}: shape={_read_shape(raw)}, dtype={buf.dtype}, bytes={buf.nbytes}"
        if ridx != _OFFSETS_ROOT and ridx not in dyn_pos:
            static_bufs[ridx] = buf
    return (len(root_dyn), dyn_pos, static_bufs, ops), None


class _ScoreLaunchPeer(NativeSequencePeer):
    sequence_kind = SequenceKind.SCORE

    def __init__(self, wrapped: object, adapter: _ScoreAdapter, op: _ScoreOp) -> None:
        self._wrapped, self._adapter, self._op = wrapped, adapter, op

    def __getattr__(self, name: str):
        return getattr(self._wrapped, name)

    def launch(self, *args, stream=None, **kwargs) -> None:
        if not self._adapter.try_launch(self._op, args, stream, kwargs):
            self._wrapped.launch(*args, stream=stream, **kwargs)


class _ScoreAdapter:
    def __init__(self, runtime, torch, dev, lib_tuple, stats: ScoreStats, plan) -> None:
        self._rt_ref = weakref.ref(runtime)
        self._torch, self._dev = torch, dev
        self._cdll, self._pfn = lib_tuple
        self.stats = stats
        self._arity, self._dyn_pos, self._static, self._ops = plan
        self._uninstalled = False
        self._peers: dict[int, _ScoreLaunchPeer] = {}

    def wrap(self, index: int, program: object) -> object:
        op = self._ops.get(index)
        if op is None:
            return program
        peer = _ScoreLaunchPeer(program, self, op)
        self._peers[index] = peer
        if op.is_noop:
            self.stats.noops += 1
        else:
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

    def try_launch(self, op: _ScoreOp, args: tuple[object, ...], stream, kwargs: dict[str, object]) -> bool:
        if self._uninstalled:
            return False
        if not self.stats.enabled:
            return self._fb("disabled", disabled=True)
        if op.is_noop:
            return True
        kwargs_ok = not kwargs or set(kwargs) == {"grid"}
        if (
            kwargs_ok
            and kwargs
            and kwargs["grid"] is not None
            and not _common._valid_grid(kwargs["grid"], _EXPECTED_GRID)
        ):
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
        ws, _ = self._buf(_WS_ROOT, args)
        if ws is None or (_WS_ROOT in self._dyn_pos and not _check_ws(ws, op.ws_off)):
            return self._fb("invalid_workspace")
        kv, kv_raw = self._buf(_KV_ROOT, args)
        if kv is None or (_KV_ROOT in self._dyn_pos and not _check_kv(kv, kv_raw)):
            return self._fb("invalid_kv_cache")
        seq, seq_raw = self._buf(_SEQ_ROOT, args)
        if seq is None or (_SEQ_ROOT in self._dyn_pos and not _check_seq_lens(seq, seq_raw)):
            return self._fb("invalid_seq_lens")
        bt, bt_raw = self._buf(_BT_ROOT, args)
        if bt is None or (_BT_ROOT in self._dyn_pos and not _check_block_table(bt, bt_raw)):
            return self._fb("invalid_block_table")
        rc = self._pfn(
            ctypes.c_void_p(ws.ptr + op.ws_off),
            ctypes.c_void_p(kv.ptr),
            ctypes.c_void_p(seq.ptr),
            ctypes.c_void_p(bt.ptr),
            op.layer_id,
            ctypes.c_void_p(sh),
        )
        if rc != 0:
            raise RuntimeError(f"MR100 q4_score failed (layer={op.layer_id}, rc={rc})")
        self.stats.launched += 1
        if capturing:
            self.stats.captured += 1
        return True

    def uninstall(self) -> None:
        self._uninstalled = True
        _common.unlink_peers_from_runtime(self._rt_ref(), self._peers, _EXPECTED_KERNEL_COUNT)
        self._peers.clear()
        self._static.clear()


def _prepare_score_adapter(
    runtime, specs, arguments, *, device, lib_tuple, stats: ScoreStats, flash_mode: bool = False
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
    plan, reason = _validate_and_plan(runtime, specs, arguments, torch, dev, flash_mode=flash_mode)
    if plan is None:
        stats.prepare_skips += 1
        stats.skip_reason = reason or "contract_validation_failed"
        return None
    stats.skip_reason = None
    return _ScoreAdapter(runtime, torch, dev, lib_tuple, stats, plan)


@contextmanager
def install_score(lib_path: str | PathLike[str]) -> Iterator[ScoreStats]:
    """Temporarily hook MR-V100 decode QSA entry #108_score to `q4_score`."""
    resolved = Path(lib_path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"MR100 decode score native library not found: {resolved}")
    lib_tuple = _load_library(resolved)
    stats = ScoreStats(enabled=True)
    refs: list[weakref.ref[_ScoreAdapter]] = []
    from flagmega.runtime.backends.triton import runtime as triton_rt

    prev_prepare = triton_rt.prepare_native_prefill
    active = True

    def _hooked_prepare(runtime, specs, arguments, *, device):
        base = prev_prepare(runtime, specs, arguments, device=device)
        if not active:
            return base
        score = _prepare_score_adapter(runtime, specs, arguments, device=device, lib_tuple=lib_tuple, stats=stats)
        if score is None:
            return base
        refs.append(weakref.ref(score))
        return score if base is None else _CompositeAdapter(base, score)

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
