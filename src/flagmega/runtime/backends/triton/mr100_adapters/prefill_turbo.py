# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""MR-V100 Prefill Turbo adapter (M2b-1 + M2b-3 BoundProgram super-fusions).

Wraps the pinned 40-layer prefill (`n_specs=3049`) entry symbols
into zero-sync native C++ kernels in `prefill_turbo.so` (opt-in under `mma=True`).
"""

from __future__ import annotations

import ctypes
import weakref
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from . import common as _common

__all__ = ("PrefillTurboStats",)

from flagmega.runtime.backends.triton.mr100_adapters.bindings import PREFILL_HASH

_EXPECTED_PLATFORM = _common._EXPECTED_PLATFORM
_EXPECTED_KERNEL_COUNT = 3049
_EXPECTED_SEMANTIC_HASH = PREFILL_HASH

_QSA_WS_OFF = 49408
_QSA_RDATA_BASE = 2680345856
_QSA_RDATA_STRIDE = 2151126784
_QSA_NORM_OFF = 527213056
_QSA_ROUTER_W_OFF = 527248128
_LIN_ROUTER_W_OFF = 537535488
_SHARED_GATE_W_OFF = 150994944

_OP_NOOP = 0
_OP_EMBEDDING = 1
_OP_KV_INDEX = 2
_OP_KV_K = 3
_OP_KV_V = 4
_OP_GDN_CONV = 5
_OP_LIN_ROUTER = 6
_OP_QSA_ROUTER = 7
_OP_QSA_INDICES = 8
_OP_LIN_COPY_Z = 9
_OP_LIN_ATTN_COPY_HP = 10
_OP_LIN_ATTN_HC_ADD = 11
_OP_LIN_MLP_COPY_HP = 12
_OP_LIN_MLP_HC_ADD = 13
_OP_LIN_ROUTER_TOPK8 = 14
_OP_LIN_MOE_SUM = 15
_OP_LIN_SHARED_TOP1 = 16
_OP_QSA_ATTN_COPY_HP = 17
_OP_QSA_ATTN_HC_ADD = 18
_OP_QSA_MLP_COPY_HP = 19
_OP_QSA_MLP_HC_ADD = 20
_OP_QSA_ROUTER_TOPK8 = 21
_OP_QSA_MOE_SUM = 22
_OP_QSA_SHARED_TOP1 = 23
_OP_LIN_SHARED_GATE_COPY = 24
_OP_QSA_SHARED_GATE_COPY = 25
_OP_LIN_MOE_COMBINE_HC_ADD = 26
_OP_QSA_MOE_COMBINE_HC_ADD = 27
_OP_LIN_CAST_MLP_MIX = 28
_OP_QSA_CAST_MLP_MIX = 29
_OP_QSA_SLICE_Q0 = 30
_OP_QSA_SLICE_Q1 = 31

_LIN_SYMS = {
    "flagmega_main_program_19": _OP_NOOP,
    "flagmega_main_program_20": _OP_GDN_CONV,
    "flagmega_main_program_21": _OP_LIN_COPY_Z,
    "flagmega_main_program_28": _OP_LIN_ATTN_COPY_HP,
    "flagmega_main_program_30": _OP_NOOP,
    "flagmega_main_program_31": _OP_NOOP,
    "flagmega_main_program_32": _OP_LIN_ATTN_HC_ADD,
    "flagmega_main_program_44": _OP_LIN_MLP_COPY_HP,
    "flagmega_main_program_55": _OP_LIN_ROUTER,
    "flagmega_main_program_56": _OP_LIN_ROUTER_TOPK8,
    "flagmega_main_program_60": _OP_LIN_MOE_SUM,
    "flagmega_main_program_61": _OP_LIN_SHARED_GATE_COPY,
    "flagmega_main_program_62": _OP_NOOP,
    "flagmega_main_program_63": _OP_NOOP,
    "flagmega_main_program_64": _OP_NOOP,
    "flagmega_main_program_65": _OP_NOOP,
    "flagmega_main_program_66": _OP_NOOP,
    "flagmega_main_program_69": _OP_NOOP,
    "flagmega_main_program_70": _OP_NOOP,
    "flagmega_main_program_71": _OP_NOOP,
    "flagmega_main_program_72": _OP_NOOP,
    "flagmega_main_program_73": _OP_LIN_MOE_COMBINE_HC_ADD,
}

_QSA_SYMS = {
    "flagmega_main_program_113": _OP_KV_INDEX,
    "flagmega_main_program_118": _OP_QSA_INDICES,
    "flagmega_main_program_123": _OP_KV_K,
    "flagmega_main_program_125": _OP_KV_V,
    "flagmega_main_program_127": _OP_QSA_SLICE_Q0,
    "flagmega_main_program_137": _OP_QSA_ATTN_COPY_HP,
    "flagmega_main_program_138": _OP_QSA_SLICE_Q1,
    "flagmega_main_program_141": _OP_NOOP,
    "flagmega_main_program_142": _OP_NOOP,
    "flagmega_main_program_143": _OP_QSA_ATTN_HC_ADD,
    "flagmega_main_program_155": _OP_QSA_MLP_COPY_HP,
    "flagmega_main_program_166": _OP_QSA_ROUTER,
    "flagmega_main_program_167": _OP_QSA_ROUTER_TOPK8,
    "flagmega_main_program_171": _OP_QSA_MOE_SUM,
    "flagmega_main_program_172": _OP_QSA_SHARED_GATE_COPY,
    "flagmega_main_program_173": _OP_NOOP,
    "flagmega_main_program_174": _OP_NOOP,
    "flagmega_main_program_175": _OP_NOOP,
    "flagmega_main_program_176": _OP_NOOP,
    "flagmega_main_program_177": _OP_NOOP,
    "flagmega_main_program_180": _OP_NOOP,
    "flagmega_main_program_181": _OP_NOOP,
    "flagmega_main_program_182": _OP_NOOP,
    "flagmega_main_program_183": _OP_NOOP,
    "flagmega_main_program_184": _OP_QSA_MOE_COMBINE_HC_ADD,
}

_NEEDED_ROOTS = (0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 18, 19, 20, 21, 22)


@dataclass
class PrefillTurboStats:
    enabled: bool = False
    registered: int = 0
    launched: int = 0
    noops: int = 0
    fallbacks: int = 0
    prepare_skips: int = 0
    skip_reason: str | None = None
    last_fallback_reason: str | None = None


@dataclass(frozen=True)
class _PfTurboOp:
    kind: int
    layer_id: int = 0
    call_offsets: int = 0
    advance: int = 0
    rd_val: int = 0
    rd_stride: int = 0
    ws_val: int = 0
    ws_stride: int = 0
    aux_val: int = 0
    aux_stride: int = 0
    qsa_rd_base: int = 0


def _load_library(path: Path):
    cdll = ctypes.CDLL(str(path.resolve()))
    vp, ci, i64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64
    fns = (
        ("fm_pf_embedding", (vp, ci, vp, vp, ci, vp), ci),
        ("fm_pf_kv_write", (ci, vp, vp, vp, vp, vp, vp, ci, ci, ci, vp), ci),
        ("fm_pf_gdn_conv", (vp, vp, vp, vp, i64, ci, ci, vp), ci),
        ("fm_pf_router_mma", (vp, vp, vp, ci, vp), ci),
        ("fm_pf_qsa_indices", (vp, vp, vp, vp, vp, vp, vp, ci, ci, vp), ci),
        ("fm_pf_copy_z", (vp, vp, ci, vp), ci),
        ("fm_pf_copy_hpost", (vp, vp, ci, vp), ci),
        ("fm_pf_hc_post_add", (vp, vp, vp, vp, ci, vp), ci),
        ("fm_pf_shared_top1", (vp, vp, vp, ci, vp), ci),
        ("fm_pf_router_topk8", (vp, vp, vp, ci, vp), ci),
        ("fm_pf_moe_routed_sum_bf16", (vp, vp, vp, ci, vp), ci),
        ("fm_pf_shared_gate_copy", (vp, vp, vp, vp, vp, vp, vp, ci, vp), ci),
        ("fm_pf_moe_combine_hc_add", (vp, vp, vp, vp, vp, vp, ci, vp), ci),
        ("fm_pf_qsa_slice_q", (vp, vp, ci, ci, vp), ci),
        ("fm_pf_cast_f32_bf16", (vp, vp, ci, vp), ci),
    )
    bound = [cdll]
    for name, argtypes, restype in fns:
        fn = getattr(cdll, name, None)
        if fn is None:
            raise ValueError(f"MR100 prefill_turbo library missing symbol '{name}': {path}")
        fn.argtypes, fn.restype = argtypes, restype
        bound.append(fn)
    return tuple(bound)


def _plan_linear_op(sym: str, bnds, vals, strides, *, bf16_routed_moe: bool) -> tuple[_PfTurboOp | None, str | None]:
    if not isinstance(bnds, Sequence) or len(bnds) < 8:
        return None, f"invalid_lin_spec_{sym}"
    lid = int(bnds[2]["value"])
    coff = int(bnds[7]["value"])
    if coff != lid * 5 or coff + 4 >= len(vals):
        return None, f"invalid_lin_coff_{sym}"
    kind = _LIN_SYMS[sym]
    if not bf16_routed_moe and kind == _OP_LIN_MOE_SUM:
        return None, None
    if kind == _OP_NOOP:
        return _PfTurboOp(_OP_NOOP, layer_id=lid), None
    if kind == _OP_GDN_CONV:
        return _PfTurboOp(_OP_GDN_CONV, layer_id=lid, call_offsets=coff), None
    if kind == _OP_LIN_ATTN_HC_ADD:
        return _PfTurboOp(
            kind,
            layer_id=lid,
            call_offsets=coff,
            ws_val=int(vals[coff + 4]),
            ws_stride=int(strides[coff + 4]),
            aux_val=int(vals[coff]),
            aux_stride=int(strides[coff]),
        ), None
    if kind in (_OP_LIN_MLP_HC_ADD, _OP_LIN_MOE_COMBINE_HC_ADD):
        return _PfTurboOp(
            kind,
            layer_id=lid,
            call_offsets=coff,
            ws_val=int(vals[coff + 4]),
            ws_stride=int(strides[coff + 4]),
            aux_val=int(vals[coff + 3]),
            aux_stride=int(strides[coff + 3]),
        ), None
    return _PfTurboOp(
        kind,
        layer_id=lid,
        call_offsets=coff,
        rd_val=int(vals[coff + 1]),
        rd_stride=int(strides[coff + 1]),
        ws_val=int(vals[coff + 4]),
        ws_stride=int(strides[coff + 4]),
    ), None


def _plan_qsa_op(sym: str, bnds, *, bf16_routed_moe: bool) -> tuple[_PfTurboOp | None, str | None]:
    if not isinstance(bnds, Sequence) or len(bnds) < 18:
        return None, f"invalid_qsa_spec_{sym}"
    lid = int(bnds[5]["value"])
    coff = int(bnds[17]["value"])
    if coff != 150 + lid * 2:
        return None, f"invalid_qsa_coff_{sym}"
    kind = _QSA_SYMS[sym]
    if not bf16_routed_moe and kind == _OP_QSA_MOE_SUM:
        return None, None
    adv = int(bool(bnds[11]["value"])) if kind in (_OP_KV_INDEX, _OP_KV_V) else 0
    qsa_rd = _QSA_RDATA_BASE + lid * _QSA_RDATA_STRIDE
    return _PfTurboOp(kind, layer_id=lid, call_offsets=coff, advance=adv, qsa_rd_base=qsa_rd), None


def _validate_and_plan(
    runtime,
    specs: Sequence[Mapping[str, object]],
    arguments: Sequence[object],
    *,
    bf16_routed_moe: bool = True,
):
    if len(specs) != _EXPECTED_KERNEL_COUNT or len(arguments) < 23:
        return None, "unexpected_prefill_contract"
    manifest = getattr(runtime, "manifest", None)
    if not isinstance(manifest, Mapping) or manifest.get("semantic_hash") != _EXPECTED_SEMANTIC_HASH:
        return None, "semantic_hash_mismatch"
    codegen = getattr(runtime, "codegen", None)
    if not isinstance(codegen, Mapping):
        return None, "missing_codegen"
    tables = codegen.get("function_offset_tables")
    if not isinstance(tables, Sequence) or not tables:
        return None, "missing_offset_table"
    t0 = tables[0]
    vals, strides = t0.get("values"), t0.get("linear_strides")
    if not isinstance(vals, Sequence) or not isinstance(strides, Sequence) or len(vals) < 150 or len(strides) < 150:
        return None, "invalid_offset_table"
    raw_dyn = codegen.get("dynamic_argument_indices")
    if not isinstance(raw_dyn, Sequence) or len(set(raw_dyn)) != len(raw_dyn):
        return None, "invalid_dynamic_indices"
    root_dyn = tuple(raw_dyn)
    dyn_pos = {r: p for p, r in enumerate(root_dyn)}
    static_args = {r: arguments[r] for r in _NEEDED_ROOTS if r not in dyn_pos}

    ops: dict[int, _PfTurboOp] = {}
    for idx, spec in enumerate(specs):
        sym = spec.get("entry_symbol")
        bnds = spec.get("argument_bindings")
        if sym == "flagmega_main_program_0":
            ops[idx] = _PfTurboOp(_OP_EMBEDDING)
        elif sym in _LIN_SYMS:
            op, err = _plan_linear_op(sym, bnds, vals, strides, bf16_routed_moe=bf16_routed_moe)
            if err is not None:
                return None, err
            if op is not None:
                ops[idx] = op
        elif sym in _QSA_SYMS:
            op, err = _plan_qsa_op(sym, bnds, bf16_routed_moe=bf16_routed_moe)
            if err is not None:
                return None, err
            if op is not None:
                ops[idx] = op

    expected_ops = 911 if bf16_routed_moe else 871
    if len(ops) != expected_ops:
        return None, f"unexpected_op_count_{len(ops)}"
    return (len(root_dyn), dyn_pos, static_args, ops), None


class _PfTurboLaunchPeer:
    __slots__ = ("_adapter", "_op", "_wrapped")

    def __init__(self, adapter: _PrefillTurboAdapter, op: _PfTurboOp, wrapped) -> None:
        self._adapter = adapter
        self._op = op
        self._wrapped = wrapped

    def launch(self, *args, stream=None, **kwargs):
        if not self._adapter._uninstalled and self._adapter._try_launch(self._op, args, stream, kwargs):
            return None
        return self._wrapped.launch(*args, stream=stream, **kwargs)

    def __getattr__(self, name: str):
        return getattr(self._wrapped, name)


class _PrefillTurboAdapter:
    def __init__(self, runtime, torch, dev, lib_tuple, stats: PrefillTurboStats, plan) -> None:
        self._rt_ref = weakref.ref(runtime)
        self._torch = torch
        self._dev = dev
        (
            self._lib,
            self._p_emb,
            self._p_kv,
            self._p_conv,
            self._p_router,
            self._p_idx,
            self._p_copy_z,
            self._p_copy_hp,
            self._p_hc_add,
            self._p_sh_top1,
            self._p_topk8,
            self._p_moe_sum_bf16,
            self._p_sh_gate_copy,
            self._p_moe_comb_hc,
            self._p_qsa_slice_q,
            self._p_cast_f32_bf16,
        ) = lib_tuple
        self.stats = stats
        self._arity, self._dyn_pos, self._static, self._ops = plan
        self._uninstalled = False
        self._peers: dict[int, _PfTurboLaunchPeer] = {}

    def wrap(self, index: int, entry):
        op = self._ops.get(index)
        if op is None:
            return entry
        peer = _PfTurboLaunchPeer(self, op, entry)
        self._peers[index] = peer
        self.stats.registered += 1
        return peer

    def _fb(self, reason: str) -> bool:
        self.stats.fallbacks += 1
        self.stats.last_fallback_reason = reason
        return False

    def _arg(self, ridx: int, args: tuple[object, ...]):
        pos = self._dyn_pos.get(ridx)
        return args[pos] if pos is not None else self._static.get(ridx)

    def _dispatch_linear(
        self, op: _PfTurboOp, args: tuple[object, ...], rptr: int, wptr: int, tokens: int, sh_p: ctypes.c_void_p
    ) -> int | None:
        vp = ctypes.c_void_p
        kind = op.kind
        ws_off = op.ws_val + tokens * op.ws_stride
        if kind == _OP_GDN_CONV:
            return self._p_conv(
                vp(wptr),
                vp(int(self._arg(1, args).data_ptr())),
                vp(rptr),
                vp(int(self._arg(21, args).data_ptr())),
                op.call_offsets,
                op.layer_id,
                tokens,
                sh_p,
            )
        if kind == _OP_LIN_COPY_Z:
            return self._p_copy_z(
                vp(wptr + ws_off + (16384 + tokens * 19072) * 2),
                vp(wptr + ws_off + (16384 + tokens * 31360) * 2),
                tokens,
                sh_p,
            )
        if kind == _OP_LIN_ATTN_COPY_HP:
            return self._p_copy_hp(
                vp(wptr + ws_off + (16384 + tokens * 128) * 2),
                vp(wptr + ws_off + (16384 + tokens * 256) * 2),
                tokens,
                sh_p,
            )
        if kind == _OP_LIN_ATTN_HC_ADD:
            return self._p_hc_add(
                vp(wptr + op.aux_val + tokens * op.aux_stride),
                vp(wptr + ws_off + (16384 + tokens * 8448) * 2),
                vp(wptr + ws_off + (16384 + tokens * 256) * 2),
                vp(wptr + ws_off + (16384 + tokens * 49152) * 2),
                tokens,
                sh_p,
            )
        if kind == _OP_LIN_MLP_COPY_HP:
            return self._p_copy_hp(
                vp(wptr + ws_off + (16384 + tokens * 24960) * 2),
                vp(wptr + ws_off + 16384 * 2),
                tokens,
                sh_p,
            )
        if kind == _OP_LIN_MLP_HC_ADD:
            return self._p_hc_add(
                vp(wptr + ws_off + (16384 + tokens * 49152) * 2),
                vp(wptr + ws_off + (16384 + tokens * 26624) * 2),
                vp(wptr + ws_off + 16384 * 2),
                vp(wptr + op.aux_val + tokens * op.aux_stride),
                tokens,
                sh_p,
            )
        if kind == _OP_LIN_ROUTER:
            rd_off = op.rd_val + tokens * op.rd_stride
            return self._p_router(
                vp(wptr + ws_off + (16384 + tokens * 57344) * 2),
                vp(rptr + rd_off + _LIN_ROUTER_W_OFF),
                vp(wptr + ws_off + (8192 + tokens * 4096) * 4),
                tokens,
                sh_p,
            )
        if kind == _OP_LIN_ROUTER_TOPK8:
            return self._p_topk8(
                vp(wptr + ws_off + (8192 + tokens * 4096) * 4),
                vp(wptr + ws_off + (8192 + tokens * 29760) * 4),
                vp(wptr + ws_off + (4096 + tokens * 14848) * 8),
                tokens,
                sh_p,
            )
        if kind == _OP_LIN_MOE_SUM:
            if tokens != 2048:
                return None
            return self._p_moe_sum_bf16(
                vp(wptr + ws_off + (8192 + tokens * 6144) * 4),
                vp(wptr + ws_off + (8192 + tokens * 29760) * 4),
                vp(wptr + ws_off + (16384 + tokens * 8192) * 2),
                tokens,
                sh_p,
            )
        if kind == _OP_LIN_SHARED_GATE_COPY:
            rd_off = op.rd_val + tokens * op.rd_stride
            return self._p_sh_gate_copy(
                vp(wptr + ws_off + (8192 + tokens * 22528) * 4),
                vp(rptr + rd_off + _SHARED_GATE_W_OFF),
                vp(wptr + ws_off + (16384 + tokens * 57344) * 2),
                vp(wptr + ws_off + (16384 + tokens * 10752) * 2),
                vp(wptr + ws_off + (8192 + tokens * 7488) * 4),
                vp(wptr + ws_off + (8192 + tokens * 5120) * 4),
                vp(wptr + ws_off + (4096 + tokens * 3712) * 8),
                tokens,
                sh_p,
            )
        if kind == _OP_LIN_MOE_COMBINE_HC_ADD:
            return self._p_moe_comb_hc(
                vp(wptr + ws_off + (16384 + tokens * 8192) * 2),
                vp(wptr + ws_off + (8192 + tokens * 5376) * 4),
                vp(wptr + ws_off + (8192 + tokens * 7488) * 4),
                vp(wptr + ws_off + (16384 + tokens * 49152) * 2),
                vp(wptr + ws_off + 16384 * 2),
                vp(wptr + op.aux_val + tokens * op.aux_stride),
                tokens,
                sh_p,
            )
        if kind == _OP_LIN_SHARED_TOP1:
            return self._p_sh_top1(
                vp(wptr + ws_off + (8192 + tokens * 7488) * 4),
                vp(wptr + ws_off + (8192 + tokens * 5120) * 4),
                vp(wptr + ws_off + (4096 + tokens * 3712) * 8),
                tokens,
                sh_p,
            )
        if kind == _OP_LIN_CAST_MLP_MIX:
            return self._p_cast_f32_bf16(
                vp(wptr + ws_off + (8192 + tokens * 22528) * 4),
                vp(wptr + ws_off + (16384 + tokens * 57344) * 2),
                tokens,
                sh_p,
            )
        return None

    def _dispatch_qsa(
        self, op: _PfTurboOp, args: tuple[object, ...], rptr: int, wptr: int, tokens: int, sh_p: ctypes.c_void_p
    ) -> int | None:
        vp = ctypes.c_void_p
        kind = op.kind
        if kind == _OP_KV_INDEX:
            return self._p_kv(
                0,
                vp(wptr),
                *(vp(int(self._arg(i, args).data_ptr())) for i in (8, 9, 10, 11, 12)),
                op.layer_id,
                op.advance,
                tokens,
                sh_p,
            )
        if kind in (_OP_KV_K, _OP_KV_V):
            return self._p_kv(
                1 if kind == _OP_KV_K else 2,
                vp(wptr),
                *(vp(int(self._arg(i, args).data_ptr())) for i in (3, 4, 5, 6, 7)),
                op.layer_id,
                op.advance,
                tokens,
                sh_p,
            )
        if kind == _OP_QSA_SHARED_GATE_COPY:
            return self._p_sh_gate_copy(
                vp(wptr + _QSA_WS_OFF + (32768 + tokens * 18432) * 4),
                vp(rptr + op.qsa_rd_base + _SHARED_GATE_W_OFF),
                vp(wptr + _QSA_WS_OFF + (65536 + tokens * 57344) * 2),
                vp(wptr + _QSA_WS_OFF + (65536 + tokens * 2048) * 2),
                vp(wptr + _QSA_WS_OFF + (32768 + tokens * 13312) * 4),
                vp(wptr + _QSA_WS_OFF + (32768 + tokens * 2048) * 4),
                vp(wptr + _QSA_WS_OFF + (16384 + tokens * 6688) * 8),
                tokens,
                sh_p,
            )
        if kind == _OP_QSA_MOE_COMBINE_HC_ADD:
            return self._p_moe_comb_hc(
                vp(wptr + _QSA_WS_OFF + 65536 * 2),
                vp(wptr + _QSA_WS_OFF + (32768 + tokens * 2304) * 4),
                vp(wptr + _QSA_WS_OFF + (32768 + tokens * 13312) * 4),
                vp(wptr + _QSA_WS_OFF + (65536 + tokens * 49152) * 2),
                vp(wptr + _QSA_WS_OFF + (65536 + tokens * 40960) * 2),
                vp(wptr + 180480 + tokens * 135680),
                tokens,
                sh_p,
            )
        if kind == _OP_QSA_ATTN_COPY_HP:
            return self._p_copy_hp(
                vp(wptr + _QSA_WS_OFF + (65536 + tokens * 16384) * 2),
                vp(wptr + _QSA_WS_OFF + 65536 * 2),
                tokens,
                sh_p,
            )
        if kind == _OP_QSA_ATTN_HC_ADD:
            return self._p_hc_add(
                vp(wptr + 180480 + tokens * 119296),
                vp(wptr + _QSA_WS_OFF + (65536 + tokens * 20480) * 2),
                vp(wptr + _QSA_WS_OFF + 65536 * 2),
                vp(wptr + _QSA_WS_OFF + (65536 + tokens * 49152) * 2),
                tokens,
                sh_p,
            )
        if kind == _OP_QSA_MLP_COPY_HP:
            return self._p_copy_hp(
                vp(wptr + _QSA_WS_OFF + (65536 + tokens * 128) * 2),
                vp(wptr + _QSA_WS_OFF + (65536 + tokens * 40960) * 2),
                tokens,
                sh_p,
            )
        if kind == _OP_QSA_MLP_HC_ADD:
            return self._p_hc_add(
                vp(wptr + _QSA_WS_OFF + (65536 + tokens * 49152) * 2),
                vp(wptr + _QSA_WS_OFF + (65536 + tokens * 8192) * 2),
                vp(wptr + _QSA_WS_OFF + (65536 + tokens * 40960) * 2),
                vp(wptr + 180480 + tokens * 135680),
                tokens,
                sh_p,
            )
        return self._dispatch_qsa_tail(op, args, rptr, wptr, tokens, sh_p)

    def _dispatch_qsa_tail(
        self, op: _PfTurboOp, args: tuple[object, ...], rptr: int, wptr: int, tokens: int, sh_p: ctypes.c_void_p
    ) -> int | None:
        vp = ctypes.c_void_p
        kind = op.kind
        if kind == _OP_QSA_ROUTER:
            return self._p_router(
                vp(wptr + _QSA_WS_OFF + (65536 + tokens * 57344) * 2),
                vp(rptr + op.qsa_rd_base + _QSA_ROUTER_W_OFF),
                vp(wptr + _QSA_WS_OFF + 32768 * 4),
                tokens,
                sh_p,
            )
        if kind == _OP_QSA_ROUTER_TOPK8:
            return self._p_topk8(
                vp(wptr + _QSA_WS_OFF + 32768 * 4),
                vp(wptr + _QSA_WS_OFF + (32768 + tokens * 29760) * 4),
                vp(wptr + _QSA_WS_OFF + (16384 + tokens * 14848) * 8),
                tokens,
                sh_p,
            )
        if kind == _OP_QSA_MOE_SUM:
            if tokens != 2048:
                return None
            return self._p_moe_sum_bf16(
                vp(wptr + _QSA_WS_OFF + (32768 + tokens * 2048) * 4),
                vp(wptr + _QSA_WS_OFF + (32768 + tokens * 29760) * 4),
                vp(wptr + _QSA_WS_OFF + 65536 * 2),
                tokens,
                sh_p,
            )
        if kind == _OP_QSA_SHARED_TOP1:
            return self._p_sh_top1(
                vp(wptr + _QSA_WS_OFF + (32768 + tokens * 13312) * 4),
                vp(wptr + _QSA_WS_OFF + (32768 + tokens * 2048) * 4),
                vp(wptr + _QSA_WS_OFF + (16384 + tokens * 6688) * 8),
                tokens,
                sh_p,
            )
        if kind == _OP_QSA_INDICES:
            return self._p_idx(
                vp(wptr + _QSA_WS_OFF + (65536 + tokens * 6272) * 2),
                vp(int(self._arg(8, args).data_ptr())),
                vp(int(self._arg(12, args).data_ptr())),
                vp(int(self._arg(11, args).data_ptr())),
                vp(rptr + op.qsa_rd_base + _QSA_NORM_OFF),
                vp(int(self._arg(20, args).data_ptr())),
                vp(wptr + _QSA_WS_OFF + 32768 * 4),
                op.layer_id,
                tokens,
                sh_p,
            )
        if kind == _OP_QSA_CAST_MLP_MIX:
            return self._p_cast_f32_bf16(
                vp(wptr + _QSA_WS_OFF + (32768 + tokens * 18432) * 4),
                vp(wptr + _QSA_WS_OFF + (65536 + tokens * 57344) * 2),
                tokens,
                sh_p,
            )
        if kind in (_OP_QSA_SLICE_Q0, _OP_QSA_SLICE_Q1):
            is_q1 = 1 if kind == _OP_QSA_SLICE_Q1 else 0
            dst_col = 8192 if is_q1 else 8576
            return self._p_qsa_slice_q(
                vp(wptr + _QSA_WS_OFF + (65536 + tokens * 20480) * 2),
                vp(wptr + _QSA_WS_OFF + (65536 + tokens * dst_col) * 2),
                is_q1,
                tokens,
                sh_p,
            )
        return None

    def _try_launch(self, op: _PfTurboOp, args: tuple[object, ...], stream, kwargs: dict[str, object]) -> bool:
        torch = self._torch
        if not self.stats.enabled:
            return self._fb("disabled")
        if len(args) < self._arity:
            return self._fb("short_args")
        tokens = _common._as_int_scalar(self._arg(22, args), torch)
        if tokens is None or tokens <= 0 or tokens > 2048:
            return self._fb("invalid_dim_tokens")
        if int(torch.cuda.current_device()) != int(self._dev.index):
            return self._fb("device_mismatch")
        if torch.cuda.is_current_stream_capturing():
            return self._fb("stream_capturing")
        if op.kind == _OP_NOOP:
            self.stats.noops += 1
            return True
        sh = _common._resolve_stream(torch, self._dev, stream)
        if sh is None:
            return self._fb("stream_unavailable")

        rdata = self._arg(18, args)
        ws = self._arg(19, args)
        if not (isinstance(rdata, torch.Tensor) and isinstance(ws, torch.Tensor) and rdata.is_cuda and ws.is_cuda):
            return self._fb("pool_not_cuda")
        rptr, wptr = int(rdata.data_ptr()), int(ws.data_ptr())
        sh_p = ctypes.c_void_p(sh)

        if op.kind == _OP_EMBEDDING:
            ids = self._arg(0, args)
            if not (isinstance(ids, torch.Tensor) and ids.is_cuda and ids.is_contiguous()):
                return self._fb("ids_not_cuda")
            if ids.dtype == torch.int32:
                is_i64 = 0
            elif ids.dtype == torch.int64:
                is_i64 = 1
            else:
                return self._fb(f"ids_dtype_{ids.dtype}")
            rc = self._p_emb(
                ctypes.c_void_p(int(ids.data_ptr())),
                is_i64,
                ctypes.c_void_p(rptr),
                ctypes.c_void_p(wptr),
                tokens,
                sh_p,
            )
        else:
            rc = self._dispatch_linear(op, args, rptr, wptr, tokens, sh_p)
            if rc is None:
                rc = self._dispatch_qsa(op, args, rptr, wptr, tokens, sh_p)
            if rc is None:
                return self._fb("unsupported_op_or_tokens")

        if rc != 0:
            raise RuntimeError(f"MR100 prefill_turbo kernel failed (kind={op.kind}, layer={op.layer_id}, rc={rc})")
        self.stats.launched += 1
        return True

    def uninstall(self) -> None:
        self._uninstalled = True
        _common.unlink_peers_from_runtime(self._rt_ref(), self._peers, _EXPECTED_KERNEL_COUNT)
        self._peers.clear()


def _prepare_prefill_turbo_adapter(
    runtime,
    specs,
    arguments,
    *,
    device,
    lib_tuple,
    stats: PrefillTurboStats,
    bf16_routed_moe: bool = True,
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
    dev = _common._resolve_device(torch, device)
    if dev is None:
        stats.prepare_skips += 1
        stats.skip_reason = "cuda_device_unavailable"
        return None
    plan, reason = _validate_and_plan(runtime, specs, arguments, bf16_routed_moe=bf16_routed_moe)
    if plan is None:
        stats.prepare_skips += 1
        stats.skip_reason = reason or "validation_failed"
        return None
    stats.skip_reason = None
    return _PrefillTurboAdapter(runtime, torch, dev, lib_tuple, stats, plan)
