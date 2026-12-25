# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""MR-V100 exact-parity decode adapter for D1 fast operators:
  - #41  / #136          : Decode MoE router GEMV (BF16[2048] x [32,2048,8] -> FP32[256])
  - #42  / #137          : Decode MoE router softmax + stable top-8 + renorm
  - #95_qsa_0_score      : Decode QSA indexer scoring (10 layers)
  - #166                 : Decode greedy argmax over 248,320 FP32 logits

All 91 invocations per decode step are CUDA Graph capture-safe and generated
from FlagMega's `decfast_mma.cu.jinja` template.
"""

from __future__ import annotations

import ctypes
import weakref
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from flagmega.runtime.backends.triton.mr100_adapters.sequence import NativeSequencePeer, SequenceKind

from . import common as _common

__all__ = ("DecFastStats",)

from flagmega.runtime.backends.triton.mr100_adapters.bindings import DECODE_HASH

_EXPECTED_SCHEMA = _common._EXPECTED_SCHEMA
_EXPECTED_PLATFORM = _common._EXPECTED_PLATFORM
_EXPECTED_DEVICE_PREFIX = _common._EXPECTED_DEVICE_PREFIX
_RAW_POOL_DTYPES = _common._RAW_POOL_DTYPES

_CudaBuffer = _common._CudaBuffer
_check_offsets = _common._check_offsets
_extract_cuda_buffer = _common._extract_cuda_buffer
_in_bounds = _common._in_bounds
_is_int = _common._is_int
_resolve_device = _common._resolve_device
_resolve_stream = _common._resolve_stream

_EXPECTED_KERNEL_COUNT = 2534
_EXPECTED_SEMANTIC_HASH = DECODE_HASH
_EXPECTED_SIG_LEN = 22
_VOCAB_SIZE = 248320

_NUM_LINEAR_LAYERS = 30
_NUM_QSA_LAYERS = 10
_QSA_CALL_BASE = 120
_QSA_CALL_STEP = 3
_QSA_RDATA_BASE = 2680345856
_QSA_RDATA_STRIDE = 2151126784

_LIN_ROUTER_W_OFF = 537535488
_QSA_ROUTER_W_OFF = 527248128
_QSA_IDX_NORM_OFF = 527213056

_IDX_CACHE_ROOT = 8
_IDX_SEQ_ROOT = 11
_IDX_TABLE_ROOT = 12
_LOGITS_ROOT = 15
_NEXT_TOKEN_ROOT = 16
_RDATA_ROOT = 18
_WS_ROOT = 19
_RANK_WS_ROOT = 20
_OFFSETS_ROOT = 21

_EXPECTED_SIG_NAMES = {
    _IDX_CACHE_ROOT: "qsa_index_state_0",
    _IDX_SEQ_ROOT: "qsa_index_state_3",
    _IDX_TABLE_ROOT: "qsa_index_state_4",
    _LOGITS_ROOT: "logits",
    _NEXT_TOKEN_ROOT: "next_token",
    _RDATA_ROOT: "rdata",
    _WS_ROOT: "workspace",
    _RANK_WS_ROOT: "qsa_rank_workspace",
    _OFFSETS_ROOT: "_flagmega_function_offsets",
}

_OP_ROUTER_GEMV = 0
_OP_ROUTER_TOPK = 1
_OP_QSA_IDX_SCORE = 2
_OP_ARGMAX = 3


@dataclass
class DecFastStats:
    """Diagnostic counters for D1 exact-parity decode native operators."""

    enabled: bool = True
    registered: int = 0
    launched: int = 0
    captured: int = 0
    fallbacks: int = 0
    disabled_fallbacks: int = 0
    prepare_skips: int = 0
    skip_reason: str | None = None
    last_fallback_reason: str | None = None


@dataclass(frozen=True)
class _DecFastOp:
    kind: int
    ws_off: int
    rdata_off: int
    x_rel: int
    logits_rel: int
    weights_rel: int
    indices_rel: int
    layer_id: int


def _load_library(path: Path):
    cdll = ctypes.CDLL(str(path))
    p_argmax = cdll.q4_argmax_f32
    p_argmax.argtypes = (
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
    )
    p_argmax.restype = ctypes.c_int

    p_rgemv = cdll.q4_router_gemv_f32
    p_rgemv.argtypes = (
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    )
    p_rgemv.restype = ctypes.c_int

    p_rtopk = cdll.q4_router_topk8
    p_rtopk.argtypes = (
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    )
    p_rtopk.restype = ctypes.c_int

    p_qidx = cdll.q4_qsa_idx_score
    p_qidx.argtypes = (
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    )
    p_qidx.restype = ctypes.c_int

    return cdll, p_argmax, p_rgemv, p_rtopk, p_qidx


def _check_decfast_metadata(runtime, specs, torch, dev):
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
    return cg, None


def _plan_qsa_decfast(sym: str, bnds, vals: Sequence[int]) -> tuple[_DecFastOp | None, int | None, str | None]:
    if not isinstance(bnds, Sequence) or len(bnds) != 17:
        return None, None, f"invalid_spec_{sym}"
    lid, coff = bnds[5].get("value"), bnds[16].get("value")
    if (
        bnds[5].get("kind") != "immediate"
        or not _is_int(lid)
        or not (0 <= lid < _NUM_QSA_LAYERS)
        or bnds[16].get("kind") != "immediate"
        or not _is_int(coff)
        or coff != _QSA_CALL_BASE + lid * _QSA_CALL_STEP
    ):
        return None, None, f"invalid_immediates_{sym}"
    ws_off = int(vals[coff + 2])
    if sym == "flagmega_main_program_136":
        rd_off = _QSA_RDATA_BASE + lid * _QSA_RDATA_STRIDE + _QSA_ROUTER_W_OFF
        return _DecFastOp(_OP_ROUTER_GEMV, ws_off, rd_off, 256 * 2, 3200 * 4, 0, 0, lid), 136, None
    if sym == "flagmega_main_program_137":
        return _DecFastOp(_OP_ROUTER_TOPK, ws_off, 0, 0, 3200 * 4, 64 * 4, 0, lid), 137, None
    rd_off = _QSA_RDATA_BASE + lid * _QSA_RDATA_STRIDE + _QSA_IDX_NORM_OFF
    return _DecFastOp(_OP_QSA_IDX_SCORE, ws_off, rd_off, 0, 0, 0, 0, lid), 95, None


def _plan_decfast_ops(specs, vals: Sequence[int]) -> tuple[dict[int, _DecFastOp] | None, dict[int, int], str | None]:
    ops: dict[int, _DecFastOp] = {}
    counts = {41: 0, 42: 0, 136: 0, 137: 0, 95: 0, 166: 0}
    for idx, spec in enumerate(specs):
        if not isinstance(spec, Mapping):
            continue
        sym, bnds = spec.get("entry_symbol"), spec.get("argument_bindings")
        if sym in ("flagmega_main_program_41", "flagmega_main_program_42"):
            if not isinstance(bnds, Sequence) or len(bnds) != 7:
                return None, counts, f"invalid_spec_{sym}"
            coff = bnds[6].get("value")
            if bnds[6].get("kind") != "immediate" or not _is_int(coff) or coff + 3 >= len(vals):
                return None, counts, f"invalid_offsets_{sym}"
            ws_off = int(vals[coff + 3])
            if sym == "flagmega_main_program_41":
                rd_off = int(vals[coff + 1]) + _LIN_ROUTER_W_OFF
                ops[idx] = _DecFastOp(_OP_ROUTER_GEMV, ws_off, rd_off, 0, 3072 * 4, 0, 0, -1)
                counts[41] += 1
            else:
                ops[idx] = _DecFastOp(_OP_ROUTER_TOPK, ws_off, 0, 0, 3072 * 4, 29760 * 4, 14848 * 8, -1)
                counts[42] += 1
        elif sym in ("flagmega_main_program_136", "flagmega_main_program_137", "flagmega_main_program_95_qsa_0_score"):
            op, key, err = _plan_qsa_decfast(sym, bnds, vals)
            if err is not None or op is None or key is None:
                return None, counts, err
            ops[idx] = op
            counts[key] += 1
        elif sym == "flagmega_main_program_166":
            if not isinstance(bnds, Sequence) or len(bnds) != _EXPECTED_SIG_LEN:
                return None, counts, "invalid_entry166_spec"
            ops[idx] = _DecFastOp(_OP_ARGMAX, 0, 0, 0, 0, 0, 0, -1)
            counts[166] += 1
    return ops, counts, None


def _check_decfast_op_bounds(ops: Mapping[int, _DecFastOp], ws_buf: _CudaBuffer, rd_buf: _CudaBuffer) -> str | None:
    for op in ops.values():
        if op.kind == _OP_ROUTER_GEMV:
            if not _in_bounds(op.ws_off + op.x_rel, 2048 * 2, ws_buf.nbytes, 16):
                return "router_gemv_x_oob"
            if not _in_bounds(op.ws_off + op.logits_rel, 256 * 4, ws_buf.nbytes, 4):
                return "router_gemv_logits_oob"
            if not _in_bounds(op.rdata_off, 32 * 2048 * 8 * 2, rd_buf.nbytes, 16):
                return "router_gemv_w_oob"
        elif op.kind == _OP_ROUTER_TOPK:
            if not _in_bounds(op.ws_off + op.logits_rel, 256 * 4, ws_buf.nbytes, 4):
                return "router_topk_logits_oob"
            if not _in_bounds(op.ws_off + op.weights_rel, 8 * 4, ws_buf.nbytes, 4):
                return "router_topk_weights_oob"
            if not _in_bounds(op.ws_off + op.indices_rel, 8 * 8, ws_buf.nbytes, 8):
                return "router_topk_indices_oob"
        elif op.kind == _OP_QSA_IDX_SCORE:
            if not _in_bounds(op.ws_off, 4 * 128 * 2, ws_buf.nbytes, 4):
                return "qsa_idx_query_oob"
            if not _in_bounds(op.rdata_off, 128 * 2, rd_buf.nbytes, 4):
                return "qsa_idx_norm_oob"
        elif op.kind == _OP_ARGMAX and not _in_bounds(0, 512, ws_buf.nbytes, 16):
            return "argmax_ws_oob"
    return None


def _validate_decfast_roots(arguments, dyn_pos, tlen: int, torch, dev):
    roots = (
        _IDX_CACHE_ROOT,
        _IDX_SEQ_ROOT,
        _IDX_TABLE_ROOT,
        _LOGITS_ROOT,
        _NEXT_TOKEN_ROOT,
        _RDATA_ROOT,
        _WS_ROOT,
        _RANK_WS_ROOT,
        _OFFSETS_ROOT,
    )
    static_bufs: dict[int, _CudaBuffer] = {}
    root_bufs: dict[int, _CudaBuffer] = {}
    for ridx in roots:
        raw = arguments[ridx]
        buf = _extract_cuda_buffer(raw, torch, dev)
        if buf is None:
            return None, None, f"invalid_root_buffer_{ridx}"
        if ridx == _OFFSETS_ROOT and not _check_offsets(buf, tlen):
            return None, None, "invalid_offset_buffer"
        if ridx == _LOGITS_ROOT and (buf.dtype != "float32" or buf.nbytes < _VOCAB_SIZE * 4 or buf.ptr % 16 != 0):
            return None, None, "invalid_logits_buffer"
        if ridx == _NEXT_TOKEN_ROOT and (buf.dtype != "int32" or buf.nbytes < 4 or buf.ptr % 4 != 0):
            return None, None, "invalid_next_token_buffer"
        if ridx == _WS_ROOT and (buf.dtype not in _RAW_POOL_DTYPES or buf.ptr % 16 != 0):
            return None, None, "invalid_workspace_buffer"
        if ridx == _RDATA_ROOT and (buf.dtype not in _RAW_POOL_DTYPES or buf.ptr % 16 != 0):
            return None, None, "invalid_rdata_buffer"
        if ridx == _IDX_SEQ_ROOT and not _common._check_seq_lens(buf, raw):
            return None, None, "invalid_idx_seq_lens"
        if ridx == _RANK_WS_ROOT and (
            buf.dtype not in (*_RAW_POOL_DTYPES, "int64", "uint64") or buf.nbytes < 1280 * 8 or buf.ptr % 8 != 0
        ):
            return None, None, f"invalid_rank_workspace:{buf.dtype}:{buf.nbytes}"
        root_bufs[ridx] = buf
        if ridx != _OFFSETS_ROOT and ridx not in dyn_pos:
            static_bufs[ridx] = buf
    return static_bufs, root_bufs, None


def _validate_and_plan(runtime, specs, arguments, torch, dev):
    cg, err = _check_decfast_metadata(runtime, specs, torch, dev)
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
        or len(vals) < _QSA_CALL_BASE + _NUM_QSA_LAYERS * _QSA_CALL_STEP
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

    ops, counts, err = _plan_decfast_ops(specs, vals)
    if err is not None or ops is None:
        return None, err
    if (
        counts[41] != _NUM_LINEAR_LAYERS
        or counts[42] != _NUM_LINEAR_LAYERS
        or counts[136] != _NUM_QSA_LAYERS
        or counts[137] != _NUM_QSA_LAYERS
        or counts[95] != _NUM_QSA_LAYERS
        or counts[166] != 1
        or len(arguments) < _EXPECTED_SIG_LEN
    ):
        return None, f"incomplete_decfast_coverage:{counts}"

    static_bufs, root_bufs, err = _validate_decfast_roots(arguments, dyn_pos, len(vals), torch, dev)
    if err is not None or static_bufs is None or root_bufs is None:
        return None, err
    if (oob := _check_decfast_op_bounds(ops, root_bufs[_WS_ROOT], root_bufs[_RDATA_ROOT])) is not None:
        return None, oob
    return (len(root_dyn), dyn_pos, static_bufs, ops), None


class _DecFastLaunchPeer(NativeSequencePeer):
    sequence_kind = SequenceKind.FAST

    def __init__(self, wrapped: object, adapter: _DecFastAdapter, op: _DecFastOp) -> None:
        self._wrapped, self._adapter, self._op = wrapped, adapter, op

    def __getattr__(self, name: str):
        return getattr(self._wrapped, name)

    def launch(self, *args, stream=None, **kwargs) -> None:
        if not self._adapter.try_launch(self._op, args, stream, kwargs):
            self._wrapped.launch(*args, stream=stream, **kwargs)


class _DecFastAdapter:
    def __init__(self, runtime, torch, dev, lib_tuple, stats: DecFastStats, plan) -> None:
        self._rt_ref = weakref.ref(runtime)
        self._torch, self._dev = torch, dev
        self._cdll, self._p_argmax, self._p_rgemv, self._p_rtopk, self._p_qidx = lib_tuple
        self.stats = stats
        self._arity, self._dyn_pos, self._static, self._ops = plan
        self._uninstalled = False
        self._peers: dict[int, _DecFastLaunchPeer] = {}

    def wrap(self, index: int, program: object) -> object:
        op = self._ops.get(index)
        if op is None:
            return program
        peer = _DecFastLaunchPeer(program, self, op)
        self._peers[index] = peer
        self.stats.registered += 1
        return peer

    def _fb(self, reason: str, *, disabled: bool = False) -> bool:
        self.stats.fallbacks += 1
        self.stats.disabled_fallbacks += int(disabled)
        self.stats.last_fallback_reason = reason
        return False

    def _buf(self, ridx: int, args: tuple[object, ...]) -> _CudaBuffer | None:
        pos = self._dyn_pos.get(ridx)
        if pos is None:
            return self._static.get(ridx)
        return _extract_cuda_buffer(args[pos], self._torch, self._dev)

    def try_launch(self, op: _DecFastOp, args: tuple[object, ...], stream, kwargs: dict[str, object]) -> bool:
        sh, capturing, err, disabled = _common.resolve_launch_stream(
            self._torch,
            self._dev,
            stream,
            uninstalled=self._uninstalled,
            enabled=self.stats.enabled,
            arity_ok=len(args) == self._arity,
            kwargs_ok=not kwargs or set(kwargs) == {"grid"},
        )
        if err is not None or sh is None:
            return False if self._uninstalled else self._fb(err or "invalid_stream", disabled=disabled)
        ws = self._buf(_WS_ROOT, args)
        if ws is None:
            return self._fb("invalid_workspace")
        if op.kind == _OP_ROUTER_GEMV:
            rd = self._buf(_RDATA_ROOT, args)
            if rd is None:
                return self._fb("invalid_rdata")
            rc = self._p_rgemv(
                ctypes.c_void_p(ws.ptr + op.ws_off + op.x_rel),
                ctypes.c_void_p(rd.ptr + op.rdata_off),
                ctypes.c_void_p(ws.ptr + op.ws_off + op.logits_rel),
                ctypes.c_void_p(sh),
            )
        elif op.kind == _OP_ROUTER_TOPK:
            rc = self._p_rtopk(
                ctypes.c_void_p(ws.ptr + op.ws_off + op.logits_rel),
                ctypes.c_void_p(ws.ptr + op.ws_off + op.weights_rel),
                ctypes.c_void_p(ws.ptr + op.ws_off + op.indices_rel),
                ctypes.c_void_p(sh),
            )
        elif op.kind == _OP_QSA_IDX_SCORE:
            rd, cache, table, seq, rk = (
                self._buf(r, args)
                for r in (_RDATA_ROOT, _IDX_CACHE_ROOT, _IDX_TABLE_ROOT, _IDX_SEQ_ROOT, _RANK_WS_ROOT)
            )
            if None in (rd, cache, table, seq, rk):
                return self._fb("invalid_qsa_idx_buffers")
            rc = self._p_qidx(
                ctypes.c_void_p(ws.ptr + op.ws_off),
                ctypes.c_void_p(cache.ptr),
                ctypes.c_void_p(table.ptr),
                ctypes.c_void_p(seq.ptr),
                op.layer_id,
                ctypes.c_void_p(rd.ptr + op.rdata_off),
                ctypes.c_void_p(rk.ptr),
                ctypes.c_void_p(sh),
            )
        elif op.kind == _OP_ARGMAX:
            logits, next_tok = self._buf(_LOGITS_ROOT, args), self._buf(_NEXT_TOKEN_ROOT, args)
            if None in (logits, next_tok):
                return self._fb("invalid_argmax_buffers")
            rc = self._p_argmax(
                ctypes.c_void_p(logits.ptr),
                ctypes.c_void_p(next_tok.ptr),
                ctypes.c_void_p(ws.ptr),
                _VOCAB_SIZE,
                ctypes.c_void_p(sh),
            )
        else:
            return self._fb("unknown_op_kind")

        if rc != 0:
            raise RuntimeError(f"MR100 decfast kernel failed (kind={op.kind}, rc={rc})")
        self.stats.launched += 1
        if capturing:
            self.stats.captured += 1
        return True

    def uninstall(self) -> None:
        self._uninstalled = True
        _common.unlink_peers_from_runtime(self._rt_ref(), self._peers, _EXPECTED_KERNEL_COUNT)
        self._peers.clear()
        self._static.clear()


def _prepare_decfast_adapter(runtime, specs, arguments, *, device, lib_tuple, stats: DecFastStats):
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
    return _DecFastAdapter(runtime, torch, dev, lib_tuple, stats, plan)
