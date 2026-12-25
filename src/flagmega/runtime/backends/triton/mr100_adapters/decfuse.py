# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""MR-V100 exact-parity Decode Super-Fusion adapter (D3a).

Collapses 1,120 raw Triton decode kernel launches per step into 280 zero-sync
wave64 C++ kernels (eliminating 840 CUDA Graph nodes per step):
  - HC Pre-Attn RMSNorm       : #3..#5 (x30), #79..#81 (x10)           [3 -> 1]
  - HC Pre-Attn SiLU Scale    : #7 (x30), #83 (x10)                    [1 -> 1]
  - HC Post-Attn Add + Norm   : #16..#20 + #22..#27 (x30),
                                #109..#113 + #117..#122 (x10)          [11 -> 1]
  - MoE Dispatch Broadcast 8x : #43 (x30), #138 (x10)                  [1 -> 1]
  - MoE Routed Weighted Sum   : #46 (x30), #141 (x10)                  [1 -> 1]
  - MoE Shared Gate + Copy    : #47..#52 (x30), #142..#147 (x10)       [6 -> 1]
  - MoE Combine + HC Post Add : #55..#59 (x30), #150..#154 (x10)       [5 -> 1]

Zero overlap with `mr100_hc.py` (#9..#12, #29..#34, #36..#40, #85..#88,
#124..#129, #131..#135), `decfast.py`, `compact_gemv.py`, `gemv61.py`,
`moe57.py`, `dg68.py`, or `score49.py`.
"""

from __future__ import annotations

import ctypes
import weakref
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from flagmega.runtime.backends.triton.mr100_adapters.sequence import NativeSequencePeer, SequenceKind

from . import common as _common

__all__ = ("DecFuseStats",)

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

_RDATA_ROOT = 18
_WS_ROOT = 19
_OFFSETS_ROOT = 21

_QSA_CALL_BASE = 120
_QSA_CALL_STEP = 3
_QSA_RDATA_BASE = 2680345856
_QSA_RDATA_STRIDE = 2151126784
_QSA_OUT_STREAMS_WS_OFF = 747264

# Verified global constant offsets in rdata (bytes)
_RDATA_NORM_SCALE_OFF = 254279680 * 4
_RDATA_NORM_BIAS_OFF = 254281728 * 4
_RDATA_MIX_SCALE_OFF = 254316672 * 4
_RDATA_SCALE256_OFF = 508633088 * 2
_RDATA_SCALE4_PRE_OFF = 11285276544 * 2
_RDATA_SCALE4_POST_OFF = 11285276672 * 2
_RDATA_QSA_IDX_Q_BIAS_OFF = 670086080 * 4
_RDATA_QSA_QK_BIAS_OFF = 670086208 * 4
_WS_ROPE_COS_OFF = 763648
_WS_ROPE_SIN_OFF = 763904

# Per-layer rdata offsets (bytes)
_LIN_ATTN_HC_NORM_W_OFF = 537404416
_LIN_GDN_CONV_W_OFF = 537437184
_LIN_MLP_HC_NORM_W_OFF = 537502720
_LIN_SHARED_GATE_W_OFF = 150994944
_LIN_ATTN_HCDOWN_W_OFF = 528753664
_LIN_ATTN_HCUP_W_OFF = 470033408
_LIN_MLP_HCDOWN_W_OFF = 533079040
_LIN_MLP_HCUP_W_OFF = 474227712

_QSA_ATTN_HC_NORM_W_OFF = 527179776
_QSA_IDX_Q_NORM_W_OFF = 527212544
_QSA_K_NORM_W_OFF = 527213312
_QSA_Q_NORM_W_OFF = 527214336
_QSA_MLP_HC_NORM_W_OFF = 527215360
_QSA_SHARED_GATE_W_OFF = 150994944
_QSA_ATTN_HCDOWN_W_OFF = 518529024
_QSA_ATTN_HCUP_W_OFF = 507518976
_QSA_MLP_HCDOWN_W_OFF = 522854400

_OP_NOOP = 0
_OP_HC_RMSNORM = 1
_OP_HC_SILU_SCALE = 2
_OP_HC_POST_ADD_NORM = 3
_OP_MOE_DISPATCH8 = 4
_OP_MOE_ROUTED_SUM = 5
_OP_MOE_SHARED_GATE_COPY = 6
_OP_MOE_COMBINE_HC_ADD = 7
_OP_HC_UP_MIX4 = 8
_OP_HCDOWN_W8 = 9
_OP_DEC_GDN_CONV = 10
_OP_DEC_KV_INDEX = 11
_OP_DEC_KV_V = 12
_OP_QSA_IDX_Q_NORM_ROPE = 13
_OP_QSA_K_NORM_ROPE_WRITE = 14
_OP_QSA_Q_SLICE_NORM_ROPE = 15
_OP_QSA_GATE_MUL = 16

DECFUSE_GEMV_ENTRY_IDS = frozenset({6, 8, 28, 35, 82, 84, 123})

_EXTRA_NOOP_SYMBOLS_V3: frozenset[str] = frozenset(
    {
        # Fused into QSA decode norm+rope+write & gate_mul chains
        "flagmega_main_program_93",
        "flagmega_main_program_94",
        "flagmega_main_program_98",
        "flagmega_main_program_99",
        "flagmega_main_program_100",
        "flagmega_main_program_105",
        "flagmega_main_program_106",
        "flagmega_main_program_107",
        "flagmega_main_program_115",
    }
)

_EXTRA_NOOP_SYMBOLS_V2: frozenset[str] = frozenset(
    {
        # Fused into hc_up_mix4 (Attn silu_scale #7/#83 + mix4 chains #9..#12, #36..#40, #85..#88)
        "flagmega_main_program_7",
        "flagmega_main_program_9",
        "flagmega_main_program_10",
        "flagmega_main_program_11",
        "flagmega_main_program_12",
        "flagmega_main_program_36",
        "flagmega_main_program_37",
        "flagmega_main_program_38",
        "flagmega_main_program_39",
        "flagmega_main_program_40",
        "flagmega_main_program_83",
        "flagmega_main_program_85",
        "flagmega_main_program_86",
        "flagmega_main_program_87",
        "flagmega_main_program_88",
    }
)

_NOOP_SYMBOLS: frozenset[str] = frozenset(
    {
        # Linear no-ops (fused into leader kernels)
        "flagmega_main_program_4",
        "flagmega_main_program_5",
        "flagmega_main_program_16",
        "flagmega_main_program_17",
        "flagmega_main_program_18",
        "flagmega_main_program_19",
        "flagmega_main_program_20",
        "flagmega_main_program_23",
        "flagmega_main_program_24",
        "flagmega_main_program_25",
        "flagmega_main_program_26",
        "flagmega_main_program_27",
        "flagmega_main_program_48",
        "flagmega_main_program_49",
        "flagmega_main_program_50",
        "flagmega_main_program_51",
        "flagmega_main_program_52",
        "flagmega_main_program_56",
        "flagmega_main_program_57",
        "flagmega_main_program_58",
        "flagmega_main_program_59",
        # QSA no-ops (fused into leader kernels)
        "flagmega_main_program_80",
        "flagmega_main_program_81",
        "flagmega_main_program_109",
        "flagmega_main_program_110",
        "flagmega_main_program_111",
        "flagmega_main_program_112",
        "flagmega_main_program_113",
        "flagmega_main_program_118",
        "flagmega_main_program_119",
        "flagmega_main_program_120",
        "flagmega_main_program_121",
        "flagmega_main_program_122",
        "flagmega_main_program_143",
        "flagmega_main_program_144",
        "flagmega_main_program_145",
        "flagmega_main_program_146",
        "flagmega_main_program_147",
        "flagmega_main_program_151",
        "flagmega_main_program_152",
        "flagmega_main_program_153",
        "flagmega_main_program_154",
    }
)


@dataclass
class DecFuseStats:
    """Diagnostic counters for D3a exact-parity decode super-fusion."""

    enabled: bool = True
    registered: int = 0
    registered_leaders: int = 0
    registered_noops: int = 0
    launched: int = 0
    captured: int = 0
    skipped_nodes: int = 0
    fallbacks: int = 0
    disabled_fallbacks: int = 0
    prepare_skips: int = 0
    skip_reason: str | None = None
    last_fallback_reason: str | None = None


@dataclass(frozen=True)
class _DecFuseOp:
    kind: int
    # Generic byte offsets into workspace / rdata
    a_off: int = 0
    b_off: int = 0
    c_off: int = 0
    d_off: int = 0
    e_off: int = 0
    f_off: int = 0
    r_off: int = 0


def _load_library(path: Path):
    cdll = ctypes.CDLL(str(path))
    p_norm = cdll.q4_df_hc_rmsnorm
    p_norm.argtypes = (ctypes.c_void_p,) * 6
    p_norm.restype = ctypes.c_int

    p_silu = cdll.q4_df_hc_silu_scale
    p_silu.argtypes = (ctypes.c_void_p,) * 4
    p_silu.restype = ctypes.c_int

    p_post = cdll.q4_df_hc_post_add_norm
    p_post.argtypes = (ctypes.c_void_p,) * 11
    p_post.restype = ctypes.c_int

    p_disp = cdll.q4_df_moe_dispatch8
    p_disp.argtypes = (ctypes.c_void_p,) * 3
    p_disp.restype = ctypes.c_int

    p_rsum = cdll.q4_df_moe_routed_sum
    p_rsum.argtypes = (ctypes.c_void_p,) * 4
    p_rsum.restype = ctypes.c_int

    p_sgate = cdll.q4_df_moe_shared_gate_copy
    p_sgate.argtypes = (ctypes.c_void_p,) * 8
    p_sgate.restype = ctypes.c_int

    p_comb = cdll.q4_df_moe_combine_hc_add
    p_comb.argtypes = (ctypes.c_void_p,) * 7
    p_comb.restype = ctypes.c_int

    p_up_mix = getattr(cdll, "q4_df_hc_up_mix4", None)
    if p_up_mix is not None:
        p_up_mix.argtypes = (ctypes.c_void_p,) * 8
        p_up_mix.restype = ctypes.c_int

    p_hcdown = getattr(cdll, "q4_df_hcdown_w8", None)
    if p_hcdown is not None:
        p_hcdown.argtypes = (ctypes.c_void_p,) * 4
        p_hcdown.restype = ctypes.c_int

    vp, ci = ctypes.c_void_p, ctypes.c_int
    p_conv = getattr(cdll, "q4_df_dec_gdn_conv", None)
    if p_conv is not None:
        p_conv.argtypes = (vp,) * 5
        p_conv.restype = ci

    p_kvw = getattr(cdll, "q4_df_dec_kv_write", None)
    if p_kvw is not None:
        p_kvw.argtypes = (ci, vp, vp, vp, vp, vp, vp, ci, ci, vp)
        p_kvw.restype = ci

    p_iq = getattr(cdll, "q4_df_qsa_idx_q_norm_rope", None)
    if p_iq is not None:
        p_iq.argtypes = (vp,) * 7
        p_iq.restype = ci

    p_kn = getattr(cdll, "q4_df_qsa_k_norm_rope_write", None)
    if p_kn is not None:
        p_kn.argtypes = (vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, ci, vp)
        p_kn.restype = ci

    p_qn = getattr(cdll, "q4_df_qsa_q_slice_norm_rope", None)
    if p_qn is not None:
        p_qn.argtypes = (vp,) * 7
        p_qn.restype = ci

    p_gm = getattr(cdll, "q4_df_qsa_gate_mul", None)
    if p_gm is not None:
        p_gm.argtypes = (vp,) * 4
        p_gm.restype = ci

    return (
        cdll,
        p_norm,
        p_silu,
        p_post,
        p_disp,
        p_rsum,
        p_sgate,
        p_comb,
        p_up_mix,
        p_hcdown,
        p_conv,
        p_kvw,
        p_iq,
        p_kn,
        p_qn,
        p_gm,
    )


_LIN_LEADER_SYMS = frozenset(
    {
        "flagmega_main_program_3",
        "flagmega_main_program_6",
        "flagmega_main_program_7",
        "flagmega_main_program_8",
        "flagmega_main_program_14",
        "flagmega_main_program_22",
        "flagmega_main_program_28",
        "flagmega_main_program_35",
        "flagmega_main_program_43",
        "flagmega_main_program_46",
        "flagmega_main_program_47",
        "flagmega_main_program_55",
    }
)
_QSA_LEADER_SYMS = frozenset(
    {
        "flagmega_main_program_79",
        "flagmega_main_program_82",
        "flagmega_main_program_83",
        "flagmega_main_program_84",
        "flagmega_main_program_90",
        "flagmega_main_program_92",
        "flagmega_main_program_97",
        "flagmega_main_program_102",
        "flagmega_main_program_104",
        "flagmega_main_program_114",
        "flagmega_main_program_117",
        "flagmega_main_program_123",
        "flagmega_main_program_138",
        "flagmega_main_program_141",
        "flagmega_main_program_142",
        "flagmega_main_program_150",
    }
)


def _build_lin_decfuse_op(sym: str, bnds, vals: Sequence[int], *, skip_routed_sum: bool) -> _DecFuseOp:
    coff = int(bnds[6]["value"])
    in_s, rd_base, out_s, ws_off = int(vals[coff]), int(vals[coff + 1]), int(vals[coff + 2]), int(vals[coff + 3])
    if sym == "flagmega_main_program_14":
        lid = int(bnds[2]["value"])
        return _DecFuseOp(
            _OP_DEC_GDN_CONV,
            ws_off + 2176 * 2,
            ws_off + 27008 * 2,
            lid * 24576 * 2,
            r_off=rd_base + _LIN_GDN_CONV_W_OFF,
        )
    if sym == "flagmega_main_program_3":
        return _DecFuseOp(_OP_HC_RMSNORM, in_s, ws_off + 16768 * 2, r_off=rd_base + _LIN_ATTN_HC_NORM_W_OFF)
    if sym == "flagmega_main_program_6":
        return _DecFuseOp(_OP_HCDOWN_W8, ws_off + 16768 * 2, ws_off + 35200 * 2, r_off=rd_base + _LIN_ATTN_HCDOWN_W_OFF)
    if sym == "flagmega_main_program_7":
        return _DecFuseOp(_OP_HC_SILU_SCALE, ws_off + 35200 * 2, ws_off + 8576 * 2)
    if sym == "flagmega_main_program_8":
        return _DecFuseOp(
            _OP_HC_UP_MIX4,
            ws_off + 35200 * 2,
            1,
            ws_off + 33536,
            ws_off + 256,
            -1,
            r_off=rd_base + _LIN_ATTN_HCUP_W_OFF,
        )
    if sym == "flagmega_main_program_28":
        return _DecFuseOp(_OP_HCDOWN_W8, ws_off + 43008 * 2, ws_off + 8448 * 2, r_off=rd_base + _LIN_MLP_HCDOWN_W_OFF)
    if sym == "flagmega_main_program_35":
        return _DecFuseOp(
            _OP_HC_UP_MIX4,
            ws_off + 8192 * 2,
            0,
            ws_off + 86016,
            ws_off,
            ws_off + 4096,
            r_off=rd_base + _LIN_MLP_HCUP_W_OFF,
        )
    if sym == "flagmega_main_program_22":
        return _DecFuseOp(
            _OP_HC_POST_ADD_NORM,
            in_s,
            ws_off + 16384 * 2,
            ws_off + 35456 * 2,
            ws_off + 10240 * 2,
            ws_off + 43008 * 2,
            r_off=rd_base + _LIN_MLP_HC_NORM_W_OFF,
        )
    if sym == "flagmega_main_program_43":
        return _DecFuseOp(_OP_MOE_DISPATCH8, ws_off, ws_off + 26624 * 2)
    if sym == "flagmega_main_program_46":
        return _DecFuseOp(_OP_MOE_ROUTED_SUM, ws_off + 13312 * 4, ws_off + 29760 * 4, ws_off + 6144 * 2)
    if sym == "flagmega_main_program_47":
        return _DecFuseOp(
            _OP_MOE_SHARED_GATE_COPY,
            ws_off + 1024 * 4,
            ws_off,
            ws_off + 8192 * 2,
            ws_off + 2112 * 4,
            ws_off + 1088 * 4,
            ws_off + 512 * 8,
            r_off=rd_base + _LIN_SHARED_GATE_W_OFF,
        )
    return _DecFuseOp(
        _OP_MOE_COMBINE_HC_ADD,
        (ws_off + 15360 * 4) if skip_routed_sum else (ws_off + 6144 * 2),
        ws_off + 13312 * 4,
        ws_off + 2112 * 4,
        ws_off + 18432 * 2,
        ws_off + 10240 * 2,
        out_s,
    )


def _build_qsa_decfuse_op(
    sym: str, bnds, vals: Sequence[int], *, skip_routed_sum: bool
) -> tuple[_DecFuseOp | None, str | None]:
    lid, coff = int(bnds[5]["value"]), int(bnds[16]["value"])
    if coff != _QSA_CALL_BASE + lid * _QSA_CALL_STEP:
        return None, f"invalid_qsa_coff_{sym}"
    in_s, ws_off = int(vals[coff]), int(vals[coff + 2])
    rd_base = _QSA_RDATA_BASE + lid * _QSA_RDATA_STRIDE
    if sym == "flagmega_main_program_90":
        return _DecFuseOp(_OP_DEC_KV_INDEX, ws_off, lid, int(bool(bnds[11]["value"]))), None
    if sym == "flagmega_main_program_92":
        return _DecFuseOp(
            _OP_QSA_IDX_Q_NORM_ROPE, ws_off + 2560 * 2, ws_off, r_off=rd_base + _QSA_IDX_Q_NORM_W_OFF
        ), None
    if sym == "flagmega_main_program_97":
        return _DecFuseOp(_OP_QSA_K_NORM_ROPE_WRITE, ws_off + 2560 * 2, lid, r_off=rd_base + _QSA_K_NORM_W_OFF), None
    if sym == "flagmega_main_program_102":
        return _DecFuseOp(_OP_DEC_KV_V, ws_off + 512 * 2, lid, int(bool(bnds[11]["value"]))), None
    if sym == "flagmega_main_program_104":
        return _DecFuseOp(
            _OP_QSA_Q_SLICE_NORM_ROPE, ws_off + 278656 * 2, ws_off + 286848 * 2, r_off=rd_base + _QSA_Q_NORM_W_OFF
        ), None
    if sym == "flagmega_main_program_114":
        return _DecFuseOp(_OP_QSA_GATE_MUL, ws_off + 278656 * 2, ws_off + 290944 * 2, ws_off + 4096 * 2), None
    if sym == "flagmega_main_program_79":
        return _DecFuseOp(_OP_HC_RMSNORM, in_s, ws_off + 16512 * 2, r_off=rd_base + _QSA_ATTN_HC_NORM_W_OFF), None
    if sym == "flagmega_main_program_82":
        return _DecFuseOp(
            _OP_HCDOWN_W8, ws_off + 16512 * 2, ws_off + 360704 * 2, r_off=rd_base + _QSA_ATTN_HCDOWN_W_OFF
        ), None
    if sym == "flagmega_main_program_83":
        return _DecFuseOp(_OP_HC_SILU_SCALE, ws_off + 360704 * 2, ws_off + 8192 * 2), None
    if sym == "flagmega_main_program_84":
        return _DecFuseOp(
            _OP_HC_UP_MIX4,
            ws_off + 360704 * 2,
            1,
            ws_off + 33024,
            ws_off + 6144,
            -1,
            r_off=rd_base + _QSA_ATTN_HCUP_W_OFF,
        ), None
    if sym == "flagmega_main_program_123":
        return _DecFuseOp(
            _OP_HCDOWN_W8, ws_off + 39168 * 2, ws_off + 640 * 2, r_off=rd_base + _QSA_MLP_HCDOWN_W_OFF
        ), None
    if sym == "flagmega_main_program_117":
        return _DecFuseOp(
            _OP_HC_POST_ADD_NORM,
            in_s,
            ws_off + 12288 * 2,
            ws_off + 360960 * 2,
            ws_off + 59648 * 2,
            ws_off + 39168 * 2,
            r_off=rd_base + _QSA_MLP_HC_NORM_W_OFF,
        ), None
    if sym == "flagmega_main_program_138":
        return _DecFuseOp(_OP_MOE_DISPATCH8, ws_off + 256 * 2, ws_off + 16768 * 2), None
    if sym == "flagmega_main_program_141":
        return _DecFuseOp(_OP_MOE_ROUTED_SUM, ws_off + 8384 * 4, ws_off + 64 * 4, ws_off + 6400 * 2), None
    if sym == "flagmega_main_program_142":
        return _DecFuseOp(
            _OP_MOE_SHARED_GATE_COPY,
            ws_off + 1152 * 4,
            ws_off + 256 * 2,
            ws_off + 2304 * 2,
            ws_off + 11392 * 4,
            ws_off,
            ws_off + 32 * 8,
            r_off=rd_base + _QSA_SHARED_GATE_W_OFF,
        ), None
    return _DecFuseOp(
        _OP_MOE_COMBINE_HC_ADD,
        (ws_off + 8384 * 4) if skip_routed_sum else (ws_off + 6400 * 2),
        ws_off + 128 * 4,
        ws_off + 11392 * 4,
        ws_off + 8576 * 2,
        ws_off + 59648 * 2,
        _QSA_OUT_STREAMS_WS_OFF,
    ), None


def _plan_decfuse_ops(
    specs, vals: Sequence[int], *, enable_v2: bool, enable_v3: bool, skip_dispatch: bool, skip_routed_sum: bool
):
    noop_syms = _NOOP_SYMBOLS
    if enable_v2:
        noop_syms = noop_syms | _EXTRA_NOOP_SYMBOLS_V2
    if enable_v3:
        noop_syms = noop_syms | _EXTRA_NOOP_SYMBOLS_V3
    if skip_dispatch:
        noop_syms = noop_syms | frozenset({"flagmega_main_program_43", "flagmega_main_program_138"})
    if skip_routed_sum:
        noop_syms = noop_syms | frozenset({"flagmega_main_program_46", "flagmega_main_program_141"})
    v2_lin = frozenset(
        {"flagmega_main_program_6", "flagmega_main_program_8", "flagmega_main_program_28", "flagmega_main_program_35"}
    )
    v2_qsa = frozenset({"flagmega_main_program_82", "flagmega_main_program_84", "flagmega_main_program_123"})
    v3_qsa = frozenset({f"flagmega_main_program_{n}" for n in (90, 92, 97, 102, 104, 114)})
    ops: dict[int, _DecFuseOp] = {}
    leaders = noops = 0
    for idx, spec in enumerate(specs):
        if not isinstance(spec, Mapping):
            continue
        sym = spec.get("entry_symbol")
        if sym in noop_syms:
            ops[idx] = _DecFuseOp(_OP_NOOP)
            noops += 1
            continue
        bnds = spec.get("argument_bindings")
        if sym in _LIN_LEADER_SYMS:
            if (not enable_v2 and sym in v2_lin) or (not enable_v3 and sym == "flagmega_main_program_14"):
                continue
            if not isinstance(bnds, Sequence) or len(bnds) != 7:
                return None, 0, 0, f"invalid_lin_spec_{sym}"
            ops[idx] = _build_lin_decfuse_op(sym, bnds, vals, skip_routed_sum=skip_routed_sum)
            leaders += 1
        elif sym in _QSA_LEADER_SYMS:
            if (not enable_v2 and sym in v2_qsa) or (not enable_v3 and sym in v3_qsa):
                continue
            if not isinstance(bnds, Sequence) or len(bnds) != 17:
                return None, 0, 0, f"invalid_qsa_spec_{sym}"
            op, err = _build_qsa_decfuse_op(sym, bnds, vals, skip_routed_sum=skip_routed_sum)
            if err is not None or op is None:
                return None, 0, 0, err
            ops[idx] = op
            leaders += 1
    return ops, leaders, noops, None


def _validate_and_plan(
    runtime,
    specs,
    arguments,
    torch,
    dev,
    *,
    enable_v2: bool = False,
    enable_v3: bool = False,
    skip_dispatch: bool = False,
    skip_routed_sum: bool = False,
):
    cg, err = _common.validate_runtime_header(
        runtime, specs, torch, dev, expected_kernels=_EXPECTED_KERNEL_COUNT, expected_hash=_EXPECTED_SEMANTIC_HASH
    )
    if cg is None:
        return None, err
    ir_hash = getattr(getattr(runtime, "ir_module", None), "semantic_hash", None)
    if ir_hash is not None and ir_hash != _EXPECTED_SEMANTIC_HASH:
        return None, "manifest_mismatch"
    tables = cg.get("function_offset_tables")
    if not isinstance(tables, Sequence) or not tables or not isinstance(tables[0], Mapping):
        return None, "invalid_offset_table"
    vals = tables[0].get("values")
    if not isinstance(vals, Sequence) or len(vals) < _QSA_CALL_BASE + 10 * _QSA_CALL_STEP:
        return None, "invalid_offset_table_entries"
    raw_dyn = cg.get("dynamic_argument_indices")
    if not isinstance(raw_dyn, Sequence) or len(set(raw_dyn)) != len(raw_dyn):
        return None, "invalid_dynamic_indices"
    root_dyn = tuple(raw_dyn)
    dyn_pos = {r: p for p, r in enumerate(root_dyn)}

    ops, leaders, noops, err = _plan_decfuse_ops(
        specs,
        vals,
        enable_v2=enable_v2,
        enable_v3=enable_v3,
        skip_dispatch=skip_dispatch,
        skip_routed_sum=skip_routed_sum,
    )
    if err is not None or ops is None:
        return None, err
    exp_leaders = (
        (390 if enable_v2 else 280)
        + (90 if enable_v3 else 0)
        - (40 if skip_dispatch else 0)
        - (40 if skip_routed_sum else 0)
    )
    exp_noops = (
        (1190 if enable_v2 else 840)
        + (90 if enable_v3 else 0)
        + (40 if skip_dispatch else 0)
        + (40 if skip_routed_sum else 0)
    )
    if leaders != exp_leaders or noops != exp_noops or len(arguments) < _EXPECTED_SIG_LEN:
        return None, f"incomplete_decfuse_coverage:leaders={leaders}:noops={noops}"

    ws_buf = _extract_cuda_buffer(arguments[_WS_ROOT], torch, dev)
    rd_buf = _extract_cuda_buffer(arguments[_RDATA_ROOT], torch, dev)
    off_buf = _extract_cuda_buffer(arguments[_OFFSETS_ROOT], torch, dev)
    if None in (ws_buf, rd_buf, off_buf) or not _check_offsets(off_buf, len(vals)):
        return None, "invalid_root_buffers"
    if not _in_bounds(_RDATA_SCALE4_POST_OFF, 8, rd_buf.nbytes, 2):
        return None, "rdata_const_oob"
    static_bufs: dict[int, _CudaBuffer] = {
        r: b for r, b in ((_WS_ROOT, ws_buf), (_RDATA_ROOT, rd_buf)) if r not in dyn_pos
    }
    if enable_v3:
        for ridx in (1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12):
            if ridx not in dyn_pos:
                eb = _extract_cuda_buffer(arguments[ridx], torch, dev)
                if eb is None:
                    return None, f"invalid_root_buf_{ridx}"
                static_bufs[ridx] = eb
    return (len(root_dyn), dyn_pos, static_bufs, ops), None


class _DecFuseLaunchPeer(NativeSequencePeer):
    sequence_kind = SequenceKind.FUSED

    def __init__(self, wrapped: object, adapter: _DecFuseAdapter, op: _DecFuseOp) -> None:
        self._wrapped, self._adapter, self._op = wrapped, adapter, op

    def __getattr__(self, name: str):
        return getattr(self._wrapped, name)

    def launch(self, *args, stream=None, **kwargs) -> None:
        if not self._adapter.try_launch(self._op, args, stream, kwargs):
            self._wrapped.launch(*args, stream=stream, **kwargs)


class _DecFuseAdapter:
    def __init__(self, runtime, torch, dev, lib_tuple, stats: DecFuseStats, plan) -> None:
        self._rt_ref = weakref.ref(runtime)
        self._torch, self._dev = torch, dev
        (
            self._cdll,
            self._p_norm,
            self._p_silu,
            self._p_post,
            self._p_disp,
            self._p_rsum,
            self._p_sgate,
            self._p_comb,
            self._p_up_mix,
            self._p_hcdown,
            self._p_conv,
            self._p_kvw,
            self._p_iq,
            self._p_kn,
            self._p_qn,
            self._p_gm,
        ) = lib_tuple
        self.stats = stats
        self._arity, self._dyn_pos, self._static, self._ops = plan
        self._uninstalled = False
        self._peers: dict[int, _DecFuseLaunchPeer] = {}

    def wrap(self, index: int, program: object) -> object:
        op = self._ops.get(index)
        if op is None:
            return program
        peer = _DecFuseLaunchPeer(program, self, op)
        self._peers[index] = peer
        self.stats.registered += 1
        if op.kind == _OP_NOOP:
            self.stats.registered_noops += 1
        else:
            self.stats.registered_leaders += 1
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

    def _dispatch_core(self, op: _DecFuseOp, wptr: int, rptr: int, sh_p: ctypes.c_void_p) -> int | None:
        vp = ctypes.c_void_p
        if op.kind == _OP_HC_RMSNORM:
            return self._p_norm(
                vp(wptr + op.a_off),
                vp(rptr + _RDATA_NORM_SCALE_OFF),
                vp(rptr + _RDATA_NORM_BIAS_OFF),
                vp(rptr + op.r_off),
                vp(wptr + op.b_off),
                sh_p,
            )
        if op.kind == _OP_HC_SILU_SCALE:
            return self._p_silu(vp(wptr + op.a_off), vp(rptr + _RDATA_SCALE256_OFF), vp(wptr + op.b_off), sh_p)
        if op.kind == _OP_HC_POST_ADD_NORM:
            return self._p_post(
                vp(wptr + op.a_off),
                vp(wptr + op.b_off),
                vp(wptr + op.c_off),
                vp(rptr + _RDATA_SCALE4_PRE_OFF),
                vp(rptr + _RDATA_SCALE4_POST_OFF),
                vp(rptr + _RDATA_NORM_SCALE_OFF),
                vp(rptr + _RDATA_NORM_BIAS_OFF),
                vp(rptr + op.r_off),
                vp(wptr + op.d_off),
                vp(wptr + op.e_off),
                sh_p,
            )
        if op.kind == _OP_MOE_DISPATCH8:
            return self._p_disp(vp(wptr + op.a_off), vp(wptr + op.b_off), sh_p)
        if op.kind == _OP_MOE_ROUTED_SUM:
            return self._p_rsum(vp(wptr + op.a_off), vp(wptr + op.b_off), vp(wptr + op.c_off), sh_p)
        if op.kind == _OP_MOE_SHARED_GATE_COPY:
            return self._p_sgate(
                vp(wptr + op.a_off),
                vp(rptr + op.r_off),
                vp(wptr + op.b_off),
                vp(wptr + op.c_off),
                vp(wptr + op.d_off),
                vp(wptr + op.e_off),
                vp(wptr + op.f_off),
                sh_p,
            )
        if op.kind == _OP_MOE_COMBINE_HC_ADD:
            return self._p_comb(
                vp(wptr + op.a_off),
                vp(wptr + op.b_off),
                vp(wptr + op.c_off),
                vp(wptr + op.d_off),
                vp(wptr + op.e_off),
                vp(wptr + op.f_off),
                sh_p,
            )
        if op.kind == _OP_HC_UP_MIX4:
            scale_p = vp(rptr + _RDATA_SCALE256_OFF) if op.b_off else vp(0)
            f32_p = vp(wptr + op.e_off) if op.e_off >= 0 else vp(0)
            return self._p_up_mix(
                vp(wptr + op.a_off),
                scale_p,
                vp(rptr + op.r_off),
                vp(rptr + _RDATA_MIX_SCALE_OFF),
                vp(wptr + op.c_off),
                vp(wptr + op.d_off),
                f32_p,
                sh_p,
            )
        if op.kind == _OP_HCDOWN_W8:
            return self._p_hcdown(vp(wptr + op.a_off), vp(rptr + op.r_off), vp(wptr + op.b_off), sh_p)
        return None

    def _dispatch_stateful(
        self, op: _DecFuseOp, args: tuple[object, ...], wptr: int, rptr: int, sh_p: ctypes.c_void_p
    ) -> tuple[int | None, str | None]:
        vp = ctypes.c_void_p
        if op.kind == _OP_DEC_GDN_CONV:
            st0 = self._buf(1, args)
            if st0 is None:
                return None, "invalid_state0"
            return self._p_conv(
                vp(wptr + op.a_off), vp(wptr + op.b_off), vp(st0.ptr + op.c_off), vp(rptr + op.r_off), sh_p
            ), None
        if op.kind in (_OP_DEC_KV_INDEX, _OP_DEC_KV_V):
            roots = (8, 9, 10, 11, 12) if op.kind == _OP_DEC_KV_INDEX else (3, 4, 5, 6, 7)
            bufs = tuple(self._buf(i, args) for i in roots)
            if any(b is None for b in bufs):
                return None, "invalid_idx_state" if op.kind == _OP_DEC_KV_INDEX else "invalid_kv_state"
            kv_kind = 0 if op.kind == _OP_DEC_KV_INDEX else 1
            return self._p_kvw(kv_kind, vp(wptr + op.a_off), *(vp(b.ptr) for b in bufs), op.b_off, op.c_off, sh_p), None
        if op.kind == _OP_QSA_IDX_Q_NORM_ROPE:
            return self._p_iq(
                vp(wptr + op.a_off),
                vp(rptr + op.r_off),
                vp(rptr + _RDATA_QSA_IDX_Q_BIAS_OFF),
                vp(wptr + _WS_ROPE_COS_OFF),
                vp(wptr + _WS_ROPE_SIN_OFF),
                vp(wptr + op.b_off),
                sh_p,
            ), None
        if op.kind == _OP_QSA_K_NORM_ROPE_WRITE:
            bufs = tuple(self._buf(i, args) for i in (3, 4, 5, 6, 7))
            if any(b is None for b in bufs):
                return None, "invalid_kv_state"
            return self._p_kn(
                vp(wptr + op.a_off),
                vp(rptr + op.r_off),
                vp(rptr + _RDATA_QSA_QK_BIAS_OFF),
                vp(wptr + _WS_ROPE_COS_OFF),
                vp(wptr + _WS_ROPE_SIN_OFF),
                *(vp(b.ptr) for b in bufs),
                op.b_off,
                sh_p,
            ), None
        if op.kind == _OP_QSA_Q_SLICE_NORM_ROPE:
            return self._p_qn(
                vp(wptr + op.a_off),
                vp(rptr + op.r_off),
                vp(rptr + _RDATA_QSA_QK_BIAS_OFF),
                vp(wptr + _WS_ROPE_COS_OFF),
                vp(wptr + _WS_ROPE_SIN_OFF),
                vp(wptr + op.b_off),
                sh_p,
            ), None
        if op.kind == _OP_QSA_GATE_MUL:
            return self._p_gm(vp(wptr + op.a_off), vp(wptr + op.b_off), vp(wptr + op.c_off), sh_p), None
        return None, "unknown_op_kind"

    def try_launch(self, op: _DecFuseOp, args: tuple[object, ...], stream, kwargs: dict[str, object]) -> bool:
        if self._uninstalled:
            return False
        if not self.stats.enabled:
            return self._fb("disabled", disabled=True)
        if op.kind == _OP_NOOP:
            self.stats.skipped_nodes += 1
            return True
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
            return self._fb(err or "invalid_stream", disabled=disabled)
        ws, rd = self._buf(_WS_ROOT, args), self._buf(_RDATA_ROOT, args)
        if ws is None or rd is None:
            return self._fb("invalid_buffers")
        sh_p = ctypes.c_void_p(sh)
        rc = self._dispatch_core(op, ws.ptr, rd.ptr, sh_p)
        if rc is None:
            rc, err = self._dispatch_stateful(op, args, ws.ptr, rd.ptr, sh_p)
            if err is not None or rc is None:
                return self._fb(err or "unknown_op_kind")
        if rc != 0:
            raise RuntimeError(f"MR100 decfuse kernel failed (kind={op.kind}, rc={rc})")
        self.stats.launched += 1
        if capturing:
            self.stats.captured += 1
        return True

    def uninstall(self) -> None:
        self._uninstalled = True
        _common.unlink_peers_from_runtime(self._rt_ref(), self._peers, _EXPECTED_KERNEL_COUNT)
        self._peers.clear()
        self._static.clear()


def _prepare_decfuse_adapter(
    runtime,
    specs,
    arguments,
    *,
    device,
    lib_tuple,
    stats: DecFuseStats,
    skip_dispatch: bool = False,
    skip_routed_sum: bool = False,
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
    enable_v2 = bool(lib_tuple[8] is not None and lib_tuple[9] is not None)
    enable_v3 = bool(all(lib_tuple[i] is not None for i in range(10, 16)))
    plan, reason = _validate_and_plan(
        runtime,
        specs,
        arguments,
        torch,
        dev,
        enable_v2=enable_v2,
        enable_v3=enable_v3,
        skip_dispatch=skip_dispatch,
        skip_routed_sum=skip_routed_sum,
    )
    if plan is None:
        stats.prepare_skips += 1
        stats.skip_reason = reason or "contract_validation_failed"
        return None
    stats.skip_reason = None
    return _DecFuseAdapter(runtime, torch, dev, lib_tuple, stats, plan)
