# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""True B=2 batched CUDA-Graph decode runner over FlagMega's verified MR100 decode graph.

Executes two completely independent sequences (`state_0`, `state_1`) in lockstep over
a loaded `ArtifactBackend` (`mma=True`):
  - Allocates a second independent model state (`state_1`) and independent scratch
    workspaces (`ws_1`, `qsa_ws_1`) while sharing 100% of read-only weights (`rdata`,
    compact W8A16 blob, and FL-packed Q4_0 MoE banks).
  - Follows the compiler's sequence launch plan, dispatching paired projections
    and stateful ops to native kernels while fallback ops run independently
    on `(ws_0, state_0)` and `(ws_1, state_1)`.
  - Captures CUDA Graphs over the pinned artifact's fixed workspace and cache addresses.

The backend still owns a shared stream and staging resources. The second
sequence has independent prepared bindings and never edits the first.
"""

from __future__ import annotations

import ctypes
import dataclasses
import time
from dataclasses import dataclass
from typing import Any

from flagmega.abi.programs.sequence_launch import SequenceEntry

from . import decfuse as _decfuse
from .sequence import SequenceKind

_CACHE_FIELDS = ("kv_caches", "query_start_loc", "seq_lens", "slot_mapping", "block_table")
_PAGED = tuple(f"paged_state.{field}" for field in _CACHE_FIELDS)
_INDEX = tuple(f"qsa_index_state.{field}" for field in _CACHE_FIELDS)

_HC_G = 4
_HC_D = 2048
_HC_HIDDEN_DOWN = 256

_DF_KIND_NOOP = 0
_DF_KIND_HC_RMSNORM = 1
_DF_KIND_HC_POST_ADD_NORM = 3
_DF_KIND_MOE_SHARED_GATE_COPY = 6
_DF_KIND_MOE_COMBINE_HC_ADD = 7
_DF_KIND_HC_UP_MIX4 = 8
_DF_KIND_HCDOWN_W8 = 9
_DF_KIND_DEC_GDN_CONV = 10
_DF_KIND_DEC_KV_INDEX = 11
_DF_KIND_DEC_KV_V = 12
_DF_KIND_QSA_IDX_Q_NORM_ROPE = 13
_DF_KIND_QSA_K_NORM_ROPE_WRITE = 14
_DF_KIND_QSA_Q_SLICE_NORM_ROPE = 15
_DF_KIND_QSA_GATE_MUL = 16
_DFAST_KIND_ROUTER_GEMV = 0
_DFAST_KIND_ROUTER_TOPK = 1
_DFAST_KIND_QSA_IDX_SCORE = 2

_DECFUSE_B2_SPEC: dict[int, tuple[str, str, int]] = {
    _DF_KIND_HC_RMSNORM: ("hc_rmsnorm_b2", "q4_df_hc_rmsnorm_b2", 8),
    _DF_KIND_HC_POST_ADD_NORM: ("hc_post_add_norm_b2", "q4_df_hc_post_add_norm_b2", 16),
    _DF_KIND_MOE_SHARED_GATE_COPY: ("moe_shared_gate_copy_b2", "q4_df_moe_shared_gate_copy_b2", 14),
    _DF_KIND_MOE_COMBINE_HC_ADD: ("moe_combine_hc_add_b2", "q4_df_moe_combine_hc_add_b2", 13),
    _DF_KIND_HC_UP_MIX4: ("hc_up_mix4_b2", "q4_df_hc_up_mix4_b2", 12),
    _DF_KIND_HCDOWN_W8: ("hcdown_b2", "q4_df_hcdown_w8_b2", 6),
    _DF_KIND_DEC_GDN_CONV: ("dec_gdn_conv_b2", "q4_df_dec_gdn_conv_b2", 8),
    _DF_KIND_QSA_IDX_Q_NORM_ROPE: ("qsa_idx_q_b2", "q4_df_qsa_idx_q_norm_rope_b2", 11),
    _DF_KIND_QSA_Q_SLICE_NORM_ROPE: ("qsa_q_slice_b2", "q4_df_qsa_q_slice_norm_rope_b2", 11),
    _DF_KIND_QSA_GATE_MUL: ("qsa_gate_mul_b2", "q4_df_qsa_gate_mul_b2", 7),
}


@dataclass
class BatchedDecodeStats:
    batched_compact_ops: int = 0
    batched_gemv_ops: int = 0
    batched_moe_ops: int = 0
    batched_hc_ops: int = 0
    batched_router_ops: int = 0
    batched_stateful_ops: int = 0
    paired_ops: int = 0
    skipped_noop_ops: int = 0
    graph_captures: int = 0
    graph_replays: int = 0
    eager_steps: int = 0


def _bind_optional(cdll: ctypes.CDLL | None, sym: str, argtypes: list[Any], restype: Any = ctypes.c_int) -> Any:
    if cdll is None:
        return None
    fn = getattr(cdll, sym, None)
    if fn is not None:
        fn.argtypes = argtypes
        fn.restype = restype
    return fn


def _bind_b2_symbols(
    compact_cdll: ctypes.CDLL,
    decmoe_cdll: ctypes.CDLL,
    decfuse_cdll: ctypes.CDLL | None,
    decfast_cdll: ctypes.CDLL | None,
    hc_cdll: ctypes.CDLL | None,
    decgdn_cdll: ctypes.CDLL | None,
    strict_routes: bool,
) -> dict[str, Any]:
    vp, ci, i32, i64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_int32, ctypes.c_int64
    down_sum = "fm_dec_down_sum_b2_fp32" if strict_routes else "fm_dec_down_sum_b2"
    fns: dict[str, Any] = {
        "compact_b2": _bind_optional(compact_cdll, "q4_compact_gemv_b2", [ci, ci] + [vp] * 7 + [ci]),
        "bf16_mma": _bind_optional(compact_cdll, "q4_bf16_gemv_mma", [ci, ci, ci, ci] + [vp] * 6),
        "moe_gate_b2": _bind_optional(decmoe_cdll, "fm_dec_gate_b2", [ci, ci] + [vp] * 9),
        "moe_down_sum_b2": _bind_optional(decmoe_cdll, down_sum, [ci, ci] + [vp] * 10),
        "moe_shared_down_b2": _bind_optional(decmoe_cdll, "fm_dec_shared_down_b2", [ci] + [vp] * 6),
        "router_gemv_b2": _bind_optional(decfast_cdll, "q4_router_gemv_f32_b2", [vp] * 6),
        "router_topk8_b2": _bind_optional(decfast_cdll, "q4_router_topk8_b2", [vp] * 7),
        "qsa_idx_score_b2": _bind_optional(decfast_cdll, "q4_qsa_idx_score_b2", [vp] * 8 + [i32] + [vp] * 4),
        "dec_kv_write_b2": _bind_optional(decfuse_cdll, "q4_df_dec_kv_write_b2", [ci] + [vp] * 12 + [ci, ci, vp]),
        "qsa_k_norm_rope_write_b2": _bind_optional(
            decfuse_cdll, "q4_df_qsa_k_norm_rope_write_b2", [vp] * 18 + [ci, vp]
        ),
        "hc_mlp_prep_b2": _bind_optional(hc_cdll, "q4_dhc_mlp_prep_b2", [ci, ci, ci] + [vp] * 10),
        "decgdn_b2": _bind_optional(decgdn_cdll, "q4_decgdn_decode_b2", [vp, vp, i32, vp, i64, vp, vp, i64, vp]),
    }
    for req_key in ("compact_b2", "bf16_mma", "moe_gate_b2", "moe_down_sum_b2", "moe_shared_down_b2"):
        if fns[req_key] is None:
            raise RuntimeError(f"MR100BatchedDecodeRunner missing required B=2 C symbol '{req_key}'.")
    for key, sym, nargs in _DECFUSE_B2_SPEC.values():
        fns[key] = _bind_optional(decfuse_cdll, sym, [vp] * nargs)
    return fns


def _discover_cdlls(prepared: Any) -> tuple[Any, Any, Any, Any, Any, Any, bool]:
    libraries = {}
    strict_routes = False
    for _, peer in prepared:
        kind = peer.sequence_kind
        if kind in (SequenceKind.COMPACT, SequenceKind.MOE, SequenceKind.FUSED,
                    SequenceKind.FAST, SequenceKind.HC, SequenceKind.GDN):
            libraries[kind] = peer.native_library
        if kind == SequenceKind.MOE:
            strict_routes = peer.strict_routes
    if SequenceKind.COMPACT not in libraries or SequenceKind.MOE not in libraries:
        raise RuntimeError("Batched decode requires compact and MoE native operations.")
    return (
        libraries[SequenceKind.COMPACT], libraries[SequenceKind.MOE], libraries.get(SequenceKind.FUSED),
        libraries.get(SequenceKind.FAST), libraries.get(SequenceKind.HC), libraries.get(SequenceKind.GDN),
        strict_routes,
    )


def _tensor_ptrs(obj: Any, torch_mod: Any) -> list[int]:
    if isinstance(obj, torch_mod.Tensor):
        return [int(obj.data_ptr())]
    if isinstance(obj, (list, tuple)):
        return [p for item in obj for p in _tensor_ptrs(item, torch_mod)]
    return []


class MR100BatchedDecodeRunner:
    """True B=2 batched CUDA-Graph decoder over a loaded MR100 `ArtifactBackend`."""

    def __init__(self, backend: Any, *, cuda_graph: bool = True) -> None:
        import torch

        self._torch = torch
        self.backend = backend
        self.device = torch.device(backend.device)
        self.cuda_graph = cuda_graph
        self.decode_rt = backend.model.bucket_runtime("decode")
        self.stats = BatchedDecodeStats()

        plan, programs, pools = self.decode_rt.sequence_programs()
        self._fns = _bind_b2_symbols(*_discover_cdlls(programs))
        self._positions = {root.buffer: root.dynamic_position for root in plan.roots
                           if root.dynamic_position is not None}
        required = {*_PAGED, *_INDEX, "gdn_state.convolution", "gdn_state.recurrent", "ple_rows_1", "logits"}
        if missing := required.difference(self._positions):
            raise RuntimeError(f"Missing paired decode buffers: {sorted(missing)}")
        self._rdata_ptr = pools["rdata"].data_ptr()
        self._ws0, self._qsa_ws0 = pools["workspace"], pools["qsa_rank_workspace"]
        lane = {root.index: pools[root.buffer].clone() for root in plan.roots if root.role == "workspace"}
        by_name = {root.buffer: lane[root.index] for root in plan.roots if root.role == "workspace"}
        self._ws1, self._qsa_ws1 = by_name["workspace"], by_name["qsa_rank_workspace"]
        self._ws0_ptr, self._ws1_ptr = self._ws0.data_ptr(), self._ws1.data_ptr()
        self._qsa_ws0_ptr, self._qsa_ws1_ptr = self._qsa_ws0.data_ptr(), self._qsa_ws1.data_ptr()

        self.state0 = backend.state
        self.state1 = backend.model.create_state()
        self.logits0 = backend.logits
        self.logits1 = torch.empty_like(backend.logits)
        self.token0 = backend.token
        self.token1 = torch.empty_like(backend.token)
        self.input_ids0 = backend.input_ids
        self.input_ids1 = torch.empty_like(backend.input_ids)

        self._verify_isolated_buffers()
        self._plan = tuple(item for entry, peer in programs
                           if (item := self._classify_peer(peer, entry, lane)) is not None)
        self._stream = torch.cuda.Stream(device=self.device)
        self._graphs: dict[tuple[Any, ...], Any] = {}
        self._closed = False

    def __enter__(self) -> MR100BatchedDecodeRunner:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _verify_isolated_buffers(self) -> None:
        if self._ws0_ptr == self._ws1_ptr:
            raise RuntimeError("Seq 0 and Seq 1 decode workspaces must not alias.")
        if self._qsa_ws0 is not None and self._qsa_ws0_ptr == self._qsa_ws1_ptr:
            raise RuntimeError("Seq 0 and Seq 1 QSA rank workspaces must not alias.")
        pairs = [
            ("gdn.recurrent", self.state0.gdn.recurrent, self.state1.gdn.recurrent),
            ("gdn.convolution", self.state0.gdn.convolution, self.state1.gdn.convolution),
            ("paged.kv_caches", self.state0.paged.kv_caches, self.state1.paged.kv_caches),
            (
                "paged.seq_lens",
                getattr(self.state0.paged, "seq_lens", None),
                getattr(self.state1.paged, "seq_lens", None),
            ),
            (
                "paged.block_table",
                getattr(self.state0.paged, "block_table", None),
                getattr(self.state1.paged, "block_table", None),
            ),
            ("logits", self.logits0, self.logits1),
            ("token", self.token0, self.token1),
            ("input_ids", self.input_ids0, self.input_ids1),
            ("history", getattr(self.state0, "history", None), getattr(self.state1, "history", None)),
            ("next_history", getattr(self.state0, "next_history", None), getattr(self.state1, "next_history", None)),
        ]
        if self.state0.index is not None and self.state1.index is not None:
            pairs.append(("index.kv_caches", self.state0.index.kv_caches, self.state1.index.kv_caches))
        for label, a, b in pairs:
            pa = set(_tensor_ptrs(a, self._torch))
            pb = set(_tensor_ptrs(b, self._torch))
            if pa & pb:
                raise RuntimeError(f"Seq 0 and Seq 1 mutable buffer '{label}' must not alias.")

    def _root_ptr_pair(self, buffer: str, ext0: tuple[Any, ...], ext1: tuple[Any, ...]) -> tuple[int, int]:
        pos = self._positions[buffer]
        return ext0[pos].data_ptr(), ext1[pos].data_ptr()

    def _classify_peer(self, peer, entry: SequenceEntry, lane) -> tuple[str, Any, Any] | None:
        kind = peer.sequence_kind
        if kind == SequenceKind.FUSED:
            return self._classify_decfuse_peer(peer, entry, lane)
        if kind == SequenceKind.SCORE and getattr(peer.operation, "is_noop", False):
            self.stats.skipped_noop_ops += 1
            return None
        if kind == SequenceKind.HC:
            ref = peer.operation
            if getattr(ref, "step", 0) > 0:
                self.stats.skipped_noop_ops += 1
                return None
            if ref is not None and ref.chain.op_kind == "mlp_prep" and self._fns["hc_mlp_prep_b2"] is not None:
                self.stats.batched_hc_ops += 1
                return ("hc_mlp_prep_b2", peer, ref.chain)
        if kind == SequenceKind.GDN and self._fns["decgdn_b2"] is not None:
            self.stats.batched_stateful_ops += 1
            return ("decgdn_b2", peer, peer.operation)
        if kind == SequenceKind.FAST:
            item = self._classify_decfast_peer(peer)
            if item is not None:
                return item
        if kind == SequenceKind.COMPACT:
            self.stats.batched_compact_ops += 1
            return ("compact_b2", peer, peer.operation)
        if kind == SequenceKind.GEMV and peer.operation.K % 16 == 0 and peer.operation.N > 0:
            self.stats.batched_gemv_ops += 1
            return ("gemv_b2", peer, peer.operation)
        if kind == SequenceKind.MOE:
            moe_item = self._classify_moe_peer(peer)
            if moe_item is not None:
                return moe_item
        return self._build_paired_entry(peer, entry, lane)

    def _classify_decfast_peer(self, peer: Any) -> tuple[str, Any, Any] | None:
        dfast_kind = getattr(peer.operation, "kind", -1)
        if dfast_kind == _DFAST_KIND_ROUTER_GEMV and self._fns["router_gemv_b2"] is not None:
            self.stats.batched_router_ops += 1
            return ("router_b2", peer, peer.operation)
        if dfast_kind == _DFAST_KIND_ROUTER_TOPK and self._fns["router_topk8_b2"] is not None:
            self.stats.batched_router_ops += 1
            return ("router_topk8_b2", peer, peer.operation)
        if dfast_kind == _DFAST_KIND_QSA_IDX_SCORE and self._fns["qsa_idx_score_b2"] is not None:
            self.stats.batched_stateful_ops += 1
            return ("qsa_idx_score_b2", peer, peer.operation)
        return None

    def _classify_decfuse_peer(self, peer, entry, lane) -> tuple[str, Any, Any] | None:
        kind = getattr(peer.operation, "kind", -1)
        if kind == _DF_KIND_NOOP:
            self.stats.skipped_noop_ops += 1
            return None
        if kind in (_DF_KIND_DEC_KV_INDEX, _DF_KIND_DEC_KV_V) and self._fns["dec_kv_write_b2"] is not None:
            self.stats.batched_stateful_ops += 1
            return ("dec_kv_write_b2", peer, peer.operation)
        if kind == _DF_KIND_QSA_K_NORM_ROPE_WRITE and self._fns["qsa_k_norm_rope_write_b2"] is not None:
            self.stats.batched_stateful_ops += 1
            return ("qsa_k_norm_rope_write_b2", peer, peer.operation)
        spec = _DECFUSE_B2_SPEC.get(kind)
        if spec is not None and self._fns[spec[0]] is not None:
            self.stats.batched_hc_ops += 1
            return ("decfuse_b2", peer, (spec[0], peer.operation))
        return self._build_paired_entry(peer, entry, lane)

    def _classify_moe_peer(self, peer: Any) -> tuple[str, Any, Any] | None:
        op = peer.operation
        if op.is_gate and op.routes in (1, 8):
            self.stats.batched_moe_ops += 1
            return ("moe_gate_b2", peer, op)
        if (not op.is_gate) and op.routes == 8 and op.sum_out_off >= 0:
            self.stats.batched_moe_ops += 1
            return ("moe_down_sum_b2", peer, op)
        if (not op.is_gate) and op.routes == 1:
            self.stats.batched_moe_ops += 1
            return ("moe_shared_down_b2", peer, op)
        return None

    def _build_paired_entry(self, peer, entry: SequenceEntry, lane):
        self.stats.paired_ops += 1
        return ("paired", peer, peer.for_sequence(entry, lane))

    def _launch_gemv_b2(self, op: Any, ext0: tuple[Any, ...], ext1: tuple[Any, ...], sh: int) -> None:
        if op.x_is_ple_rows:
            x0_p, x1_p = self._root_ptr_pair("ple_rows_1", ext0, ext1)
        else:
            x0_p, x1_p = self._ws0_ptr + op.x_off, self._ws1_ptr + op.x_off
        if op.out_is_logits:
            o0_p, o1_p = self._root_ptr_pair("logits", ext0, ext1)
        else:
            o0_p, o1_p = self._ws0_ptr + op.out_off, self._ws1_ptr + op.out_off
        rd_base = self._rdata_ptr
        rc = self._fns["bf16_mma"](
            op.K,
            op.N,
            1 if op.out_is_logits else 0,
            2,
            x0_p,
            x1_p,
            rd_base + op.w_off,
            o0_p,
            o1_p,
            sh,
        )
        if rc != 0:
            raise RuntimeError(f"q4_bf16_gemv_mma B=2 failed rc={rc} entry={op.entry_id}")

    def _launch_moe_b2(self, kind: str, op: Any, sh: int) -> None:
        ws0_p, ws1_p = self._ws0_ptr, self._ws1_ptr
        rd_base = self._rdata_ptr
        if kind == "moe_gate_b2":
            ids0_p = (ws0_p + op.ids_off) if op.routes == 8 else 0
            ids1_p = (ws1_p + op.ids_off) if op.routes == 8 else 0
            rc = self._fns["moe_gate_b2"](
                op.routes,
                op.cfg,
                ws0_p + op.x_off,
                ws1_p + op.x_off,
                rd_base + op.w0_off,
                rd_base + op.w1_off,
                ids0_p,
                ids1_p,
                ws0_p + op.y_off,
                ws1_p + op.y_off,
                sh,
            )
        elif kind == "moe_down_sum_b2":
            rc = self._fns["moe_down_sum_b2"](
                op.routes,
                op.cfg,
                ws0_p + op.x_off,
                ws1_p + op.x_off,
                rd_base + op.w0_off,
                ws0_p + op.ids_off,
                ws1_p + op.ids_off,
                ws0_p + op.weights_off,
                ws1_p + op.weights_off,
                ws0_p + op.sum_out_off,
                ws1_p + op.sum_out_off,
                sh,
            )
        else:
            rc = self._fns["moe_shared_down_b2"](
                op.cfg,
                ws0_p + op.x_off,
                ws1_p + op.x_off,
                rd_base + op.w0_off,
                ws0_p + op.y_off,
                ws1_p + op.y_off,
                sh,
            )
        if rc != 0:
            raise RuntimeError(f"{kind} failed rc={rc} entry={op.entry_id}")

    def _launch_decfuse_b2(
        self,
        fn_key: str,
        op: Any,
        ext0: tuple[Any, ...],
        ext1: tuple[Any, ...],
        sh: int,
    ) -> None:
        w0, w1 = self._ws0_ptr, self._ws1_ptr
        rd = self._rdata_ptr
        fn = self._fns[fn_key]
        if fn_key == "hc_up_mix4_b2":
            sc_p = (rd + _decfuse._RDATA_SCALE256_OFF) if op.b_off else 0
            f0 = (w0 + op.e_off) if op.e_off >= 0 else 0
            f1 = (w1 + op.e_off) if op.e_off >= 0 else 0
            rc = fn(
                w0 + op.a_off,
                w1 + op.a_off,
                sc_p,
                rd + op.r_off,
                rd + _decfuse._RDATA_MIX_SCALE_OFF,
                w0 + op.c_off,
                w1 + op.c_off,
                w0 + op.d_off,
                w1 + op.d_off,
                f0,
                f1,
                sh,
            )
        elif fn_key == "hcdown_b2":
            rc = fn(w0 + op.a_off, w1 + op.a_off, rd + op.r_off, w0 + op.b_off, w1 + op.b_off, sh)
        elif fn_key == "hc_rmsnorm_b2":
            rc = fn(
                w0 + op.a_off,
                w1 + op.a_off,
                rd + _decfuse._RDATA_NORM_SCALE_OFF,
                rd + _decfuse._RDATA_NORM_BIAS_OFF,
                rd + op.r_off,
                w0 + op.b_off,
                w1 + op.b_off,
                sh,
            )
        elif fn_key == "hc_post_add_norm_b2":
            rc = fn(
                w0 + op.a_off,
                w1 + op.a_off,
                w0 + op.b_off,
                w1 + op.b_off,
                w0 + op.c_off,
                w1 + op.c_off,
                rd + _decfuse._RDATA_SCALE4_PRE_OFF,
                rd + _decfuse._RDATA_SCALE4_POST_OFF,
                rd + _decfuse._RDATA_NORM_SCALE_OFF,
                rd + _decfuse._RDATA_NORM_BIAS_OFF,
                rd + op.r_off,
                w0 + op.d_off,
                w1 + op.d_off,
                w0 + op.e_off,
                w1 + op.e_off,
                sh,
            )
        else:
            rc = self._launch_decfuse_b2_extra(fn_key, op, ext0, ext1, w0, w1, rd, sh)
        if rc != 0:
            raise RuntimeError(f"{fn_key} failed rc={rc}")

    def _launch_decfuse_b2_extra(
        self,
        fn_key: str,
        op: Any,
        ext0: tuple[Any, ...],
        ext1: tuple[Any, ...],
        w0: int,
        w1: int,
        rd: int,
        sh: int,
    ) -> int:
        fn = self._fns[fn_key]
        if fn_key == "moe_shared_gate_copy_b2":
            return fn(
                w0 + op.a_off,
                w1 + op.a_off,
                rd + op.r_off,
                w0 + op.b_off,
                w1 + op.b_off,
                w0 + op.c_off,
                w1 + op.c_off,
                w0 + op.d_off,
                w1 + op.d_off,
                w0 + op.e_off,
                w1 + op.e_off,
                w0 + op.f_off,
                w1 + op.f_off,
                sh,
            )
        if fn_key == "moe_combine_hc_add_b2":
            return fn(
                w0 + op.a_off,
                w1 + op.a_off,
                w0 + op.b_off,
                w1 + op.b_off,
                w0 + op.c_off,
                w1 + op.c_off,
                w0 + op.d_off,
                w1 + op.d_off,
                w0 + op.e_off,
                w1 + op.e_off,
                w0 + op.f_off,
                w1 + op.f_off,
                sh,
            )
        if fn_key == "dec_gdn_conv_b2":
            s0_p, s1_p = self._root_ptr_pair("gdn_state.convolution", ext0, ext1)
            return fn(
                w0 + op.a_off,
                w1 + op.a_off,
                w0 + op.b_off,
                w1 + op.b_off,
                s0_p + op.c_off,
                s1_p + op.c_off,
                rd + op.r_off,
                sh,
            )
        if fn_key in ("qsa_idx_q_b2", "qsa_q_slice_b2"):
            bias_off = (
                _decfuse._RDATA_QSA_IDX_Q_BIAS_OFF if fn_key == "qsa_idx_q_b2" else _decfuse._RDATA_QSA_QK_BIAS_OFF
            )
            return fn(
                w0 + op.a_off,
                w1 + op.a_off,
                rd + op.r_off,
                rd + bias_off,
                w0 + _decfuse._WS_ROPE_COS_OFF,
                w1 + _decfuse._WS_ROPE_COS_OFF,
                w0 + _decfuse._WS_ROPE_SIN_OFF,
                w1 + _decfuse._WS_ROPE_SIN_OFF,
                w0 + op.b_off,
                w1 + op.b_off,
                sh,
            )
        return fn(
            w0 + op.a_off,
            w1 + op.a_off,
            w0 + op.b_off,
            w1 + op.b_off,
            w0 + op.c_off,
            w1 + op.c_off,
            sh,
        )

    def _launch_stateful_b2(
        self, kind: str, aux: Any, ext0: tuple[Any, ...], ext1: tuple[Any, ...], sh: int
    ) -> None:
        w0, w1 = self._ws0_ptr, self._ws1_ptr
        rd = self._rdata_ptr
        if kind == "dec_kv_write_b2":
            op = aux
            kv_kind = 0 if op.kind == _DF_KIND_DEC_KV_INDEX else 1
            roots = _INDEX if kv_kind == 0 else _PAGED
            ptrs = [p for r in roots for p in self._root_ptr_pair(r, ext0, ext1)]
            rc = self._fns["dec_kv_write_b2"](kv_kind, w0 + op.a_off, w1 + op.a_off, *ptrs, op.b_off, op.c_off, sh)
        elif kind == "qsa_k_norm_rope_write_b2":
            op = aux
            ptrs = [p for r in _PAGED for p in self._root_ptr_pair(r, ext0, ext1)]
            rc = self._fns["qsa_k_norm_rope_write_b2"](
                w0 + op.a_off,
                w1 + op.a_off,
                rd + op.r_off,
                rd + _decfuse._RDATA_QSA_QK_BIAS_OFF,
                w0 + _decfuse._WS_ROPE_COS_OFF,
                w1 + _decfuse._WS_ROPE_COS_OFF,
                w0 + _decfuse._WS_ROPE_SIN_OFF,
                w1 + _decfuse._WS_ROPE_SIN_OFF,
                *ptrs,
                op.b_off,
                sh,
            )
        elif kind == "qsa_idx_score_b2":
            op = aux
            c0, c1 = self._root_ptr_pair("qsa_index_state.kv_caches", ext0, ext1)
            t0, t1 = self._root_ptr_pair("qsa_index_state.block_table", ext0, ext1)
            sl0, sl1 = self._root_ptr_pair("qsa_index_state.slot_mapping", ext0, ext1)
            rk0, rk1 = self._qsa_ws0_ptr, self._qsa_ws1_ptr
            rc = self._fns["qsa_idx_score_b2"](
                w0 + op.ws_off,
                w1 + op.ws_off,
                c0,
                c1,
                t0,
                t1,
                sl0,
                sl1,
                op.layer_id,
                rd + op.rdata_off,
                rk0,
                rk1,
                sh,
            )
        elif kind == "hc_mlp_prep_b2":
            chain = aux
            rc = self._fns["hc_mlp_prep_b2"](
                _HC_G,
                _HC_D,
                _HC_HIDDEN_DOWN,
                w0 + chain.ws_in0_off,
                w1 + chain.ws_in0_off,
                rd + _decfuse._RDATA_SCALE4_PRE_OFF,
                rd + _decfuse._RDATA_SCALE4_POST_OFF,
                rd + _decfuse._RDATA_SCALE256_OFF,
                w0 + chain.ws_out0_off,
                w1 + chain.ws_out0_off,
                w0 + chain.ws_out1_off,
                w1 + chain.ws_out1_off,
                sh,
            )
        else:
            op = aux
            s0_p, s1_p = self._root_ptr_pair("gdn_state.recurrent", ext0, ext1)
            rc = self._fns["decgdn_b2"](s0_p, s1_p, op.layer_id, rd, op.rdata_off, w0, w1, op.ws_off, sh)
        if rc != 0:
            raise RuntimeError(f"{kind} failed rc={rc}")

    def _launch_router_b2(self, kind: str, op: Any, sh: int) -> None:
        w0, w1 = self._ws0_ptr, self._ws1_ptr
        if kind == "router_b2":
            rd = self._rdata_ptr
            rc = self._fns["router_gemv_b2"](
                w0 + op.ws_off + op.x_rel,
                w1 + op.ws_off + op.x_rel,
                rd + op.rdata_off,
                w0 + op.ws_off + op.logits_rel,
                w1 + op.ws_off + op.logits_rel,
                sh,
            )
        else:
            rc = self._fns["router_topk8_b2"](
                w0 + op.ws_off + op.logits_rel,
                w1 + op.ws_off + op.logits_rel,
                w0 + op.ws_off + op.weights_rel,
                w1 + op.ws_off + op.weights_rel,
                w0 + op.ws_off + op.indices_rel,
                w1 + op.ws_off + op.indices_rel,
                sh,
            )
        if rc != 0:
            raise RuntimeError(f"{kind} failed rc={rc}")

    def _launch_b2_graph_body(self, ext0: tuple[Any, ...], ext1: tuple[Any, ...], sh: int) -> None:
        ws0_p, ws1_p = self._ws0_ptr, self._ws1_ptr
        p_compact = self._fns["compact_b2"]
        for kind, peer, aux in self._plan:
            if kind == "compact_b2":
                op = aux
                blob_p = peer.compact_address
                rc = p_compact(
                    op.K,
                    op.N,
                    ws0_p + op.ws_x_off,
                    ws1_p + op.ws_x_off,
                    blob_p + op.q_off,
                    blob_p + op.s_off,
                    ws0_p + op.ws_out_off,
                    ws1_p + op.ws_out_off,
                    sh,
                    op.cfg,
                )
                if rc != 0:
                    raise RuntimeError(f"q4_compact_gemv_b2 failed rc={rc} entry={op.entry_id}")
            elif kind == "gemv_b2":
                self._launch_gemv_b2(aux, ext0, ext1, sh)
            elif kind in ("moe_gate_b2", "moe_down_sum_b2", "moe_shared_down_b2"):
                self._launch_moe_b2(kind, aux, sh)
            elif kind == "decfuse_b2":
                self._launch_decfuse_b2(aux[0], aux[1], ext0, ext1, sh)
            elif kind in ("router_b2", "router_topk8_b2"):
                self._launch_router_b2(kind, aux, sh)
            elif kind in (
                "dec_kv_write_b2",
                "qsa_k_norm_rope_write_b2",
                "qsa_idx_score_b2",
                "hc_mlp_prep_b2",
                "decgdn_b2",
            ):
                self._launch_stateful_b2(kind, aux, ext0, ext1, sh)
            else:
                peer.launch_sequence(*ext0, stream=sh)
                aux.launch_sequence(*ext1, stream=sh)

    def _ensure_capacity(self, state: Any, next_len: int) -> None:
        ensure_fn = getattr(self.decode_rt, "ensure_kv_capacity", None)
        if callable(ensure_fn):
            ensure_fn(state, next_len)
            return
        cap = getattr(self.decode_rt, "_capacity", None)
        if isinstance(cap, int) and next_len > cap:
            raise RuntimeError(f"Decode KV capacity exceeded: requested length {next_len} > capacity {cap}.")

    def _graph_key(self, s0: Any, s1: Any, in0: Any, in1: Any, nt0: Any, nt1: Any) -> tuple[Any, ...]:
        return (
            tuple(int(h.data_ptr()) for h in s0.history),
            tuple(int(h.data_ptr()) for h in s1.history),
            int(in0.data_ptr()),
            int(in1.data_ptr()),
            int(self.logits0.data_ptr()),
            int(self.logits1.data_ptr()),
            int(nt0.data_ptr()),
            int(nt1.data_ptr()),
        )

    def reset_pair(self) -> None:
        self.backend.model.reset_state(self.state0, preserve_graphs=True)
        self.backend.model.reset_state(self.state1, preserve_graphs=True)

    def prefill_pair(self, prompt_ids_0: list[int], prompt_ids_1: list[int]) -> tuple[int, int, float]:
        """Prefill seq 0 into state0 and seq 1 into state1; returns (tok0, tok1, prefill_wall_s)."""
        if self._closed:
            raise RuntimeError("MR100BatchedDecodeRunner has been closed.")
        torch = self._torch
        self.reset_pair()
        t0 = time.perf_counter()
        self.backend.model.prefill_into(self.logits0, self.token0, prompt_ids_0, self.state0)
        tok0 = int(self.token0.item())
        self.backend.model.prefill_into(self.logits1, self.token1, prompt_ids_1, self.state1)
        tok1 = int(self.token1.item())
        torch.cuda.synchronize(self.device)
        t1 = time.perf_counter()
        return tok0, tok1, t1 - t0

    def step_pair(self, tok0: int, tok1: int) -> tuple[int, int]:
        """Execute one true B=2 batched decode step (CUDA Graph captured per buffer pointer tuple)."""
        if self._closed:
            raise RuntimeError("MR100BatchedDecodeRunner has been closed.")
        torch = self._torch
        rt = self.decode_rt
        s0, s1 = self.state0, self.state1
        self._ensure_capacity(s0, s0.length + 1)
        self._ensure_capacity(s1, s1.length + 1)

        staging0 = rt._stage_rows(tok0, s0)
        staging1 = rt._stage_rows(tok1, s1)

        caller = torch.cuda.current_stream(self.device)
        stream = self._stream
        stream.wait_stream(caller)

        in0 = s0.graph_input_ids if getattr(s0, "graph_input_ids", None) is not None else self.input_ids0
        in1 = s1.graph_input_ids if getattr(s1, "graph_input_ids", None) is not None else self.input_ids1
        nt0 = s0.graph_next_token if getattr(s0, "graph_next_token", None) is not None else self.token0
        nt1 = s1.graph_next_token if getattr(s1, "graph_next_token", None) is not None else self.token1

        with torch.cuda.stream(stream):
            rt._copy_rows(s0, staging0)
            in0.fill_(tok0)
            rt._copy_rows(s1, staging1)
            in1.fill_(tok1)

            if self.cuda_graph:
                gkey = self._graph_key(s0, s1, in0, in1, nt0, nt1)
                entry = self._graphs.get(gkey)
                if entry is None:
                    ext0 = rt._external_values(rt._binding_values(in0, s0, self.logits0, nt0))
                    ext1 = rt._external_values(rt._binding_values(in1, s1, self.logits1, nt1))
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        self._launch_b2_graph_body(ext0, ext1, int(stream.cuda_stream))
                    self._graphs[gkey] = (graph, ext0, ext1)
                    self.stats.graph_captures += 1
                else:
                    graph = entry[0]
                graph.replay()
                self.stats.graph_replays += 1
            else:
                ext0 = rt._external_values(rt._binding_values(in0, s0, self.logits0, nt0))
                ext1 = rt._external_values(rt._binding_values(in1, s1, self.logits1, nt1))
                self._launch_b2_graph_body(ext0, ext1, int(stream.cuda_stream))
                self.stats.eager_steps += 1

        caller.wait_stream(stream)
        next0, next1 = int(nt0.item()), int(nt1.item())
        for st, tok in ((s0, tok0), (s1, tok1)):
            st.history, st.next_history = st.next_history, st.history
            st.context[:] = (*st.context[1:], tok)
            st.length += 1
        return next0, next1

    def generate_pair(
        self,
        prompt_ids_0: list[int],
        prompt_ids_1: list[int],
        *,
        max_new_tokens: int = 1024,
    ) -> dict[str, Any]:
        """Run full B=2 (2 x (prompt + max_new_tokens)) benchmark & return detailed metrics."""
        if max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be >= 1; got {max_new_tokens}")
        torch = self._torch
        t_start = time.perf_counter()
        tok0, tok1, prefill_s = self.prefill_pair(prompt_ids_0, prompt_ids_1)
        out0, out1 = [tok0], [tok1]
        t_dec0 = time.perf_counter()
        timestamps = [t_dec0]
        for _ in range(max_new_tokens - 1):
            tok0, tok1 = self.step_pair(tok0, tok1)
            out0.append(tok0)
            out1.append(tok1)
            timestamps.append(time.perf_counter())
        torch.cuda.synchronize(self.device)
        t_end = time.perf_counter()

        dec_s = t_end - t_dec0
        tot_s = t_end - t_start
        prompt_total = len(prompt_ids_0) + len(prompt_ids_1)
        gen_total = len(out0) + len(out1)
        dec_steps_total = (max_new_tokens - 1) * 2
        return {
            "batch_size": 2,
            "prompt_tokens_per_seq": [len(prompt_ids_0), len(prompt_ids_1)],
            "prompt_tokens_total": prompt_total,
            "generated_tokens_per_seq": [len(out0), len(out1)],
            "generated_tokens_total": gen_total,
            "ttft_s": prefill_s,
            "pp_wall_tok_s": prompt_total / prefill_s,
            "decode_s": dec_s,
            "decode_step_ms": [(b - a) * 1000 for a, b in zip(timestamps, timestamps[1:], strict=False)],
            "tg_tok_s": dec_steps_total / dec_s if dec_s > 0 else 0.0,
            "total_s": tot_s,
            "total_tok_s": gen_total / tot_s if tot_s > 0 else 0.0,
            "tokens_0": out0,
            "tokens_1": out1,
            "finite_logits": (
                bool(torch.isfinite(self.logits0).all().item()),
                bool(torch.isfinite(self.logits1).all().item()),
            ),
            "stats": dataclasses.asdict(self.stats),
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._stream.synchronize()
        self._graphs.clear()
        self._plan = ()
        if hasattr(self.state1, "close"):
            self.state1.close()
