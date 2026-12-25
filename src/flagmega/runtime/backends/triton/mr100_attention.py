# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Opt-in MR-V100 native C++ prefill attention adapter: GDN (#22) and QSA (#131).

Only for the pinned 2048-token artifact ABI.
"""

from __future__ import annotations

import ctypes
import weakref
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path
from typing import NamedTuple

from flagmega.runtime.backends.triton.mr100_adapters.bindings import CALLS, PREFILL_HASH
from flagmega.runtime.entries.tensor_abi import _torch

from . import mr100 as _mr100
from . import mr100_qsa as _mr100_qsa

__all__ = (
    "AttentionLibrary",
    "AttentionOpStats",
    "NativeAttentionStats",
    "bind_attention_library",
    "load_attention_library",
    "prepare_native_attention",
)

_EXPECTED_SCHEMA, _EXPECTED_DEVICE_PREFIX = _mr100._EXPECTED_SCHEMA, _mr100._EXPECTED_DEVICE_PREFIX
_EXPECTED_KERNEL_COUNT, _PREFILL_TOKENS, _PROGRAM_SHA256 = (
    _mr100._EXPECTED_KERNEL_COUNT,
    _mr100._PREFILL_TOKENS,
    _mr100._PROGRAM_SHA256,
)
_CudaBuffer, _RAW_POOL_DTYPES = _mr100_qsa._CudaBuffer, _mr100_qsa._RAW_POOL_DTYPES

_EXPECTED_SEMANTIC_HASH = PREFILL_HASH
_EXPECTED_NUM_WARPS, _SCRATCH_BUDGET_BYTES = 4, 500 * 1024 * 1024
_HEX_CHARS = frozenset("0123456789abcdefABCDEF")
_INCOMPATIBLE_RUNTIME_ATTRS = ("_frozen_native", "_diagnostic_resources", "_expert_bank", "_program_dag")

_STATE0_ROOT, _STATE1_ROOT, _KV_ROOT, _SEQ_ROOT, _BT_ROOT = 1, 2, 3, 6, 7
_RDATA_ROOT, _WS_ROOT, _OFFSETS_ROOT, _TOKENS_ROOT = 18, 19, 21, 22

# GDN (#22) exact fused contract (cfg=1).
_GDN_ENTRY_SYMBOL, _GDN_EXPECTED_CALL = "flagmega_main_program_22", CALLS["LINEAR_RECURRENT"]
_GDN_CFG, _GDN_NUM_LAYERS, _GDN_MIN_OFFSET_TABLE_LEN, _GDN_EXPECTED_GRID = 1, 30, 150, (32, 1, 1)
_GDN_STATE_LAYER_BYTES, _GDN_MIN_SCRATCH_BYTES = 2097152, 67633152  # 32*128*128*4; q4_gdn_scratch_bytes(2048)
_GDN_SIG_NAMES = {
    1: "gdn_state_0",
    2: "gdn_state_1",
    18: "rdata",
    19: "workspace",
    21: "_flagmega_function_offsets",
    22: "dim_tokens",
}
_GDN_POINTER_BINDINGS = ((0, _STATE0_ROOT, "bfloat16"), (1, _STATE1_ROOT, "float32"))
_GDN_ARG_BINDINGS = ((3, _TOKENS_ROOT), (4, _OFFSETS_ROOT), (5, _RDATA_ROOT), (6, _WS_ROOT))
_GDN_BOUND_SOURCES = tuple((p, s) for p, s, _ in _GDN_POINTER_BINDINGS) + _GDN_ARG_BINDINGS
_GDN_RDATA_SLICES = (
    (151003136, 32 * 2048 * 2, 2),
    (151134208, 32 * 2048 * 2, 2),
    (151265280, 32 * 4, 4),
    (151265536, 32 * 4, 4),
    (151265792, 128 * 4, 4),
)
_GDN_WS_SLICES = (
    ((16384 + _PREFILL_TOKENS * 8832) * 2, _PREFILL_TOKENS * 8192 * 2, 2),
    ((16384 + _PREFILL_TOKENS * 17024) * 2, _PREFILL_TOKENS * 2048 * 2, 2),
    ((16384 + _PREFILL_TOKENS * 19072) * 2, _PREFILL_TOKENS * 4096 * 2, 2),
    ((16384 + _PREFILL_TOKENS * 31360) * 2, _PREFILL_TOKENS * 4096 * 2, 2),
)

# QSA (#131) exact fused contract (8-head scratch launch, max_ctas=64).
_QSA_ENTRY_SYMBOL, _QSA_EXPECTED_CALL = "flagmega_main_program_131", CALLS["QSA_ATTENTION"]
_QSA_NUM_LAYERS, _QSA_NUM_Q_HEADS, _QSA_NUM_KV_HEADS = 10, 16, 2
_QSA_HEAD_DIM, _QSA_BLOCK_SIZE, _QSA_NUM_SLOTS, _QSA_SLOT_STRIDE = 256, 256, 2051, 2052
_QSA_EXPECTED_GRID, _QSA_MAX_CTAS = (_PREFILL_TOKENS * _QSA_NUM_Q_HEADS, 1, 1), 64
_QSA_MIN_SCRATCH_BYTES = _QSA_MAX_CTAS * (_QSA_NUM_Q_HEADS // _QSA_NUM_KV_HEADS) * _QSA_SLOT_STRIDE * 4
_QSA_KV_BLOCK_BYTES = _QSA_NUM_LAYERS * 2 * _QSA_BLOCK_SIZE * _QSA_NUM_KV_HEADS * _QSA_HEAD_DIM * 2
_QSA_MIN_KV_BLOCKS, _QSA_MAX_PHYS_BLOCKS = _PREFILL_TOKENS // _QSA_BLOCK_SIZE, 1 << 23  # >=8 pages; int32-safe
_QSA_MIN_KV_BYTES = _QSA_MIN_KV_BLOCKS * _QSA_KV_BLOCK_BYTES
_QSA_CALL_OFFSET_BASE, _QSA_CALL_OFFSET_STEP, _QSA_WS_BASE_OFF = 150, 2, 49408
_QSA_WS_SLICES = (
    (_QSA_WS_BASE_OFF + 32768 * 4, _PREFILL_TOKENS * _QSA_NUM_SLOTS * 4, 4),
    (_QSA_WS_BASE_OFF + (65536 + _PREFILL_TOKENS * 12288) * 2, _PREFILL_TOKENS * 4096 * 2, 16),
    (_QSA_WS_BASE_OFF + (65536 + _PREFILL_TOKENS * 16384) * 2, _PREFILL_TOKENS * 4096 * 2, 16),
)
_QSA_SIG_NAMES = {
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
_QSA_POINTER_BINDINGS = (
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
_QSA_ARG_BINDINGS = ((13, _TOKENS_ROOT), (14, _OFFSETS_ROOT), (15, _RDATA_ROOT), (16, _WS_ROOT))
_QSA_BOUND_SOURCES = tuple((p, s) for p, s, _ in _QSA_POINTER_BINDINGS) + _QSA_ARG_BINDINGS

_EXPECTED_SOURCE_SHA256 = {
    _GDN_ENTRY_SYMBOL: "c209aad0c7ff0e791caf03417d38c6f63bc99a2bc4890c1941d2136a64500bd3",
    _QSA_ENTRY_SYMBOL: "2621b89d3a994e6a03995e835a939c6855ecee35450d8f31ef539632dd90d010",
}


@dataclass
class AttentionOpStats:
    """Diagnostic counters for one native prefill attention operator."""

    registered: int = 0
    launched: int = 0
    fallbacks: int = 0
    prepare_skips: int = 0
    scratch_bytes: int = 0
    skip_reason: str | None = None
    last_fallback_reason: str | None = None


@dataclass
class NativeAttentionStats:
    """Diagnostic counters for MR-V100 prefill GDN (#22) and QSA (#131)."""

    gdn: AttentionOpStats = field(default_factory=AttentionOpStats)
    qsa: AttentionOpStats = field(default_factory=AttentionOpStats)

    @property
    def registered(self) -> int:
        return self.gdn.registered + self.qsa.registered

    @property
    def launched(self) -> int:
        return self.gdn.launched + self.qsa.launched

    @property
    def fallbacks(self) -> int:
        return self.gdn.fallbacks + self.qsa.fallbacks

    @property
    def prepare_skips(self) -> int:
        return self.gdn.prepare_skips + self.qsa.prepare_skips


@dataclass(frozen=True)
class AttentionLibrary:
    """Loaded MR-V100 native symbols for prefill GDN (#22) and QSA (#131)."""

    cdll: ctypes.CDLL
    q4_gdn_scratch_bytes: object
    q4_gdn_prefill_dev_offsets: object
    q4_qsa_required_scratch_bytes: object
    q4_qsa_launch_scratch_8h: object


class _GdnOp(NamedTuple):
    layer_id: int
    call_offsets: int
    rdata_off: int
    ws_off: int


class _QsaOp(NamedTuple):
    layer_id: int
    call_offsets: int


def bind_attention_library(cdll: ctypes.CDLL, label: str | PathLike[str] = "<cdll>") -> AttentionLibrary:
    """Bind GDN (#22) and QSA (#131) symbols on an already-opened CDLL."""
    vp, ci, i32, i64, u64, sz = (
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int32,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_size_t,
    )
    sigs = (
        ("q4_gdn_scratch_bytes", (i64,), u64),
        ("q4_gdn_prefill_dev_offsets", (ci, vp, i32, i64, vp, vp, vp, i64, vp, u64, vp), ci),
        ("q4_qsa_required_scratch_bytes", (ci,), sz),
        ("q4_qsa_launch_scratch_8h", (vp, vp, vp, i32, i32, vp, vp, sz, i32, vp), ci),
    )
    bound = []
    for name, argtypes, restype in sigs:
        fn = getattr(cdll, name, None)
        if fn is None:
            raise ValueError(f"MR100 attention library missing required symbol '{name}': {label}")
        fn.argtypes, fn.restype = argtypes, restype
        bound.append(fn)
    return AttentionLibrary(cdll, *bound)


def load_attention_library(path: str | PathLike[str]) -> AttentionLibrary:
    """Load the MR-V100 shared library and bind GDN (#22) and QSA (#131) symbols."""
    resolved = Path(path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"MR100 attention native library not found: {resolved}")
    return bind_attention_library(ctypes.CDLL(str(resolved)), resolved)


def _as_int_scalar(value: object, torch) -> int | None:
    if isinstance(value, bool) or (torch is not None and isinstance(value, torch.Tensor)):
        return None
    if isinstance(value, int):
        return value
    idx_fn = getattr(value, "__index__", None)
    if callable(idx_fn):
        try:
            res = idx_fn()
            return res if _mr100._is_plain_int(res) else None
        except Exception:
            return None
    return None


def _is_sha256_hex(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(ch in _HEX_CHARS for ch in value)


def _extract_buffer(obj: object, torch, dev) -> _CudaBuffer | None:
    if obj is None or getattr(obj, "is_cuda", True) is not True:
        return None
    return _mr100_qsa._extract_cuda_buffer(obj, torch, dev)


def _resolve_stream_handle(torch, dev, stream) -> int | None:
    if stream is not None and (cs := getattr(stream, "cuda_stream", None)) is not None and not _mr100._is_plain_int(cs):
        return None
    try:
        sh = _mr100_qsa._resolve_stream(torch, dev, stream)
    except Exception:
        return None
    return sh if _mr100._is_plain_int(sh) and sh >= 0 else None


def _alloc_scratch(torch, dev, nbytes: int) -> _CudaBuffer | None:
    if not _mr100._is_plain_int(nbytes) or nbytes <= 0:
        return None
    for alloc_n in (nbytes, nbytes + 15):
        buf = torch.empty(alloc_n, dtype=torch.uint8, device=dev)
        ptr = int(buf.data_ptr())
        if not (buf.is_cuda and buf.is_contiguous() and buf.device == dev and ptr > 0):
            return None
        if alloc_n == nbytes and ptr % 16 == 0:
            return _CudaBuffer(ptr, nbytes, "uint8", dev, buf)
        if alloc_n > nbytes:
            aligned = buf.narrow(0, (-ptr) & 15, nbytes)
            aptr = int(aligned.data_ptr())
            if aligned.is_cuda and aligned.is_contiguous() and aligned.device == dev and aptr > 0 and aptr % 16 == 0:
                return _CudaBuffer(aptr, nbytes, "uint8", dev, aligned)
    return None


def _has_alias(bufs: Sequence[_CudaBuffer], writable_count: int) -> bool:
    return any(
        _mr100_qsa._bufs_overlap(bufs[i], bufs[j]) for i in range(writable_count) for j in range(i + 1, len(bufs))
    )


def _check_slice_pool(buf: _CudaBuffer, off: int, align: int, slices: tuple[tuple[int, int, int], ...]) -> bool:
    return (
        buf.dtype in _RAW_POOL_DTYPES
        and off >= 0
        and (buf.ptr + off) % align == 0
        and all(_mr100._check_bounds(off + o, s, buf.nbytes, a) for o, s, a in slices)
    )


def _check_state1(buf: _CudaBuffer, layer_id: int) -> bool:
    return (
        buf.dtype in ("float32", "uint8")
        and buf.ptr % 4 == 0
        and _mr100._check_bounds(layer_id * _GDN_STATE_LAYER_BYTES, _GDN_STATE_LAYER_BYTES, buf.nbytes, 4)
    )


def _check_qsa_kv(buf: _CudaBuffer, raw: object) -> bool:
    return buf.nbytes >= _QSA_MIN_KV_BYTES and _mr100_qsa._check_kv(buf, raw)


def _check_block_table(buf: _CudaBuffer, raw: object) -> bool:
    if (
        buf.dtype != "int32"
        or buf.ptr % 4 != 0
        or buf.nbytes % 4 != 0
        or not (_QSA_MIN_KV_BLOCKS <= buf.nbytes // 4 <= _QSA_MAX_PHYS_BLOCKS)
    ):
        return False
    shape = _mr100_qsa._read_shape(raw)
    return shape is None or len(shape) == 1 or (len(shape) == 2 and shape[0] == 1)


def _valid_qsa_dynamic_grid(dgrid: object) -> bool:
    if dgrid is None:
        return True
    if (
        not _mr100_qsa._is_seq(dgrid)
        or len(dgrid) != 3
        or not (_mr100._is_plain_int(dgrid[1]) and dgrid[1] == 1 and _mr100._is_plain_int(dgrid[2]) and dgrid[2] == 1)
    ):
        return False
    expr = dgrid[0]
    if not isinstance(expr, Mapping) or expr.get("kind") != "expr" or expr.get("op") != "mul":
        return False
    ops = expr.get("operands")
    if not _mr100_qsa._is_seq(ops) or len(ops) != 2 or not all(isinstance(x, Mapping) for x in ops):
        return False
    sym = [x for x in ops if x.get("kind") == "symbolic"]
    fix = [x for x in ops if x.get("kind") == "fixed"]
    if len(sym) != 1 or len(fix) != 1:
        return False
    lo, hi, val = sym[0].get("minimum"), sym[0].get("maximum"), fix[0].get("value")
    return (
        sym[0].get("name") == "tokens"
        and _mr100._is_plain_int(lo)
        and _mr100._is_plain_int(hi)
        and lo <= _PREFILL_TOKENS <= hi
        and _mr100._is_plain_int(val)
        and val == _QSA_NUM_Q_HEADS
    )


def _check_program_sources_for(cg: Mapping[str, object], symbol: str) -> tuple[bool, bool]:
    srcs = cg.get("program_sources")
    if not isinstance(srcs, list):
        return False, False
    sym_digests: set[str] = set()
    known_digests: dict[str, str] = {}
    for entry in srcs:
        if not isinstance(entry, Mapping):
            return False, False
        esym, digest = entry.get("symbol"), entry.get("source_sha256")
        if esym == symbol:
            if not _is_sha256_hex(digest):
                return False, False
            sym_digests.add(digest.lower())
        elif isinstance(esym, str) and esym in _PROGRAM_SHA256:
            if not _is_sha256_hex(digest):
                return False, False
            low = digest.lower()
            if (esym in known_digests and known_digests[esym] != low) or low != _PROGRAM_SHA256[esym]:
                return False, False
            known_digests[esym] = low
    if len(sym_digests) != 1:
        return False, False
    expected = _EXPECTED_SOURCE_SHA256.get(symbol)
    if expected is not None and next(iter(sym_digests)) != expected.lower():
        return False, False
    return True, len(known_digests) == len(_PROGRAM_SHA256)


def _check_op_meta(
    runtime, cg: Mapping[str, object], sig_names: Mapping[int, str], sym: str, has_sem: bool
) -> str | None:
    rb = getattr(runtime, "runtime_binding", None)
    cg_sig = cg.get("signature_arguments")
    sig = cg_sig if cg_sig is not None else (rb.get("signature") if isinstance(rb, Mapping) else None)
    if sig is not None and (
        not _mr100_qsa._is_seq(sig) or len(sig) <= _TOKENS_ROOT or any(sig[i] != n for i, n in sig_names.items())
    ):
        return "signature_mismatch"
    src_ok, known_ok = _check_program_sources_for(cg, sym)
    if not src_ok:
        return "invalid_program_source"
    return None if (has_sem or known_ok) else "manifest_mismatch"


def _check_common_metadata(runtime, specs, arguments, torch, dev):
    if any(getattr(runtime, a, None) is not None for a in _INCOMPATIBLE_RUNTIME_ATTRS):
        return None, "incompatible_runtime_mode"
    if getattr(runtime, "_needs_device_dptr", False):
        return None, "distributed_not_supported"
    manifest, cg = getattr(runtime, "manifest", None), getattr(runtime, "codegen", None)
    if not isinstance(manifest, Mapping) or not isinstance(cg, Mapping) or manifest.get("world_size", 1) != 1:
        return None, "invalid_manifest"
    if cg.get("distributed_device_dptr", False):
        return None, "distributed_not_supported"
    try:
        dev_name = str(torch.cuda.get_device_name(dev))
    except Exception:
        return None, "unexpected_device_name"
    if not dev_name.startswith(_EXPECTED_DEVICE_PREFIX):
        return None, "unexpected_device_name"
    kernels = getattr(runtime, "kernels", None)
    if (
        cg.get("kernel_program_schema") != _EXPECTED_SCHEMA
        or not _mr100_qsa._is_seq(kernels)
        or len(kernels) != _EXPECTED_KERNEL_COUNT
        or len(specs) != _EXPECTED_KERNEL_COUNT
    ):
        return None, "unexpected_program_layout"
    raw_kernels = cg.get("kernels")
    if raw_kernels is not None and (not _mr100_qsa._is_seq(raw_kernels) or len(raw_kernels) != _EXPECTED_KERNEL_COUNT):
        return None, "manifest_mismatch"
    hashes = (
        cg.get("semantic_hash"),
        getattr(getattr(runtime, "ir_module", None), "semantic_hash", None),
        manifest.get("semantic_hash"),
    )
    if any(h is not None and h != _EXPECTED_SEMANTIC_HASH for h in hashes):
        return None, "manifest_mismatch"
    if not _mr100_qsa._is_seq(arguments) or len(arguments) <= _TOKENS_ROOT:
        return None, "incomplete_layer_coverage"
    raw_dyn = cg.get("dynamic_argument_indices")
    if (
        not _mr100_qsa._is_seq(raw_dyn)
        or not all(_mr100._is_plain_int(x) and 0 <= x < len(arguments) for x in raw_dyn)
        or len(set(raw_dyn)) != len(raw_dyn)
    ):
        return None, "invalid_dynamic_indices"
    if _TOKENS_ROOT not in raw_dyn:
        return None, "missing_dynamic_tokens"
    return (cg, len(raw_dyn), {r: p for p, r in enumerate(raw_dyn)}, _EXPECTED_SEMANTIC_HASH in hashes), None


def _check_spec_header(spec: Mapping[str, object], cg: Mapping[str, object], grid, call: str, n_bnds: int) -> bool:
    calls, bnds, sdyn = spec.get("calls"), spec.get("argument_bindings"), spec.get("dynamic_argument_indices")
    return (
        not spec.get("requires_grid_wide_sync", False)
        and _mr100_qsa._is_grid_match(spec.get("grid"), grid)
        and spec.get("num_warps", cg.get("num_warps")) == _EXPECTED_NUM_WARPS
        and (calls is None or (_mr100_qsa._is_seq(calls) and list(calls) == [call]))
        and _mr100_qsa._is_seq(bnds)
        and len(bnds) == n_bnds
        and all(isinstance(b, Mapping) for b in bnds)
        and _mr100_qsa._is_seq(sdyn)
        and all(_mr100._is_plain_int(i) for i in sdyn)
    )


def _check_bindings(bnds: Sequence[Mapping[str, object]], ptr_specs, arg_specs) -> bool:
    return all(
        bnds[p].get("kind") == "pointer"
        and bnds[p].get("dtype") == dt
        and bnds[p].get("source") == src
        and bnds[p].get("byte_offset") == 0
        and bnds[p].get("scope_stride_bytes", 0) == 0
        and "linear_source" not in bnds[p]
        for p, src, dt in ptr_specs
    ) and all(bnds[p].get("kind") == "argument" and bnds[p].get("source") == src for p, src in arg_specs)


def _imm_ok(bnd: Mapping[str, object], dtype: str) -> bool:
    return bnd.get("kind") == "immediate" and bnd.get("dtype") in (None, dtype)


def _validate_roots(arguments, checks, torch, dev) -> tuple[dict[int, _CudaBuffer] | None, str | None]:
    bufs: dict[int, _CudaBuffer] = {}
    for ridx, pred in checks:
        raw = arguments[ridx]
        buf = _extract_buffer(raw, torch, dev)
        if buf is None:
            return None, f"invalid_root_buffer_{ridx}"
        if not pred(buf, raw):
            return None, f"root_bounds_failed_{ridx}"
        bufs[ridx] = buf
    return bufs, None


def _plan_gdn(runtime, specs, arguments, common, torch, dev):
    cg, arity, dyn_pos, has_sem = common
    if (err := _check_op_meta(runtime, cg, _GDN_SIG_NAMES, _GDN_ENTRY_SYMBOL, has_sem)) is not None:
        return None, err
    tables = cg.get("function_offset_tables")
    if not _mr100_qsa._is_seq(tables) or not tables or not isinstance(tables[0], Mapping):
        return None, "invalid_offset_table"
    tbl = tables[0]
    vals, strides = tbl.get("values"), tbl.get("linear_strides")
    if (
        tbl.get("dtype") != "int64"
        or tbl.get("name") != "_flagmega_function_offsets"
        or tbl.get("linear_symbol") != "tokens"
        or not _mr100_qsa._is_seq(vals)
        or not _mr100_qsa._is_seq(strides)
        or len(vals) != len(strides)
        or len(vals) < _GDN_MIN_OFFSET_TABLE_LEN
        or not all(_mr100._is_plain_int(v) and _mr100._is_plain_int(s) for v, s in zip(vals, strides, strict=True))
    ):
        return None, "invalid_offset_table_entries"
    expected_sdyn = {p for p, src in _GDN_BOUND_SOURCES if src in dyn_pos}
    ops, seen = {}, set()
    for idx, spec in enumerate(specs):
        if not isinstance(spec, Mapping) or spec.get("entry_symbol") != _GDN_ENTRY_SYMBOL:
            continue
        dgrid = spec.get("dynamic_grid_expressions")
        if not _check_spec_header(spec, cg, _GDN_EXPECTED_GRID, _GDN_EXPECTED_CALL, 8) or (
            dgrid is not None and not _mr100_qsa._is_grid_match(dgrid, _GDN_EXPECTED_GRID)
        ):
            return None, "invalid_entry22_spec"
        bnds, sdyn = spec["argument_bindings"], spec["dynamic_argument_indices"]
        lid, coff = bnds[2].get("value"), bnds[7].get("value")
        if (
            not _check_bindings(bnds, _GDN_POINTER_BINDINGS, _GDN_ARG_BINDINGS)
            or not _imm_ok(bnds[2], "int32")
            or not _mr100._is_plain_int(lid)
            or not (0 <= lid < _GDN_NUM_LAYERS)
            or not _imm_ok(bnds[7], "int64")
            or not _mr100._is_plain_int(coff)
            or coff != lid * 5
        ):
            return None, "invalid_entry22_bindings"
        if len(sdyn) != len(set(sdyn)) or set(sdyn) != expected_sdyn or lid in seen:
            return None, "invalid_entry22_layer_or_dynamic"
        roff, woff = (
            vals[coff + 1] + _PREFILL_TOKENS * strides[coff + 1],
            vals[coff + 4] + _PREFILL_TOKENS * strides[coff + 4],
        )
        if roff < 0 or woff < 0:
            return None, "negative_frame_offset"
        seen.add(lid)
        ops[idx] = _GdnOp(lid, coff, roff, woff)
    if len(ops) != _GDN_NUM_LAYERS or seen != set(range(_GDN_NUM_LAYERS)):
        return None, "incomplete_layer_coverage"
    tlen = len(vals)
    bufs, err = _validate_roots(
        arguments,
        (
            (_STATE1_ROOT, lambda b, _: _check_state1(b, _GDN_NUM_LAYERS - 1)),
            (_OFFSETS_ROOT, lambda b, _: _mr100_qsa._check_offsets(b, tlen)),
            (
                _RDATA_ROOT,
                lambda b, _: all(_check_slice_pool(b, op.rdata_off, 4, _GDN_RDATA_SLICES) for op in ops.values()),
            ),
            (_WS_ROOT, lambda b, _: all(_check_slice_pool(b, op.ws_off, 2, _GDN_WS_SLICES) for op in ops.values())),
        ),
        torch,
        dev,
    )
    if bufs is None:
        return None, err
    if _has_alias((bufs[_STATE1_ROOT], bufs[_WS_ROOT], bufs[_RDATA_ROOT], bufs[_OFFSETS_ROOT]), 2):
        return None, "aliased_buffers"
    return (arity, dyn_pos, tlen, {r: b for r, b in bufs.items() if r not in dyn_pos}, bufs, ops), None


def _plan_qsa(runtime, specs, arguments, common, torch, dev):
    cg, arity, dyn_pos, has_sem = common
    if (err := _check_op_meta(runtime, cg, _QSA_SIG_NAMES, _QSA_ENTRY_SYMBOL, has_sem)) is not None:
        return None, err
    expected_sdyn = {p for p, src in _QSA_BOUND_SOURCES if src in dyn_pos}
    ops, seen = {}, set()
    for idx, spec in enumerate(specs):
        if not isinstance(spec, Mapping) or spec.get("entry_symbol") != _QSA_ENTRY_SYMBOL:
            continue
        if not _check_spec_header(spec, cg, _QSA_EXPECTED_GRID, _QSA_EXPECTED_CALL, 18) or not _valid_qsa_dynamic_grid(
            spec.get("dynamic_grid_expressions")
        ):
            return None, "invalid_entry131_spec"
        bnds, sdyn = spec["argument_bindings"], spec["dynamic_argument_indices"]
        if not _check_bindings(bnds, _QSA_POINTER_BINDINGS, _QSA_ARG_BINDINGS):
            return None, "invalid_entry131_bindings"
        lid, adv, coff = bnds[5].get("value"), bnds[11].get("value"), bnds[17].get("value")
        if (
            not _imm_ok(bnds[5], "int32")
            or not _mr100._is_plain_int(lid)
            or not (0 <= lid < _QSA_NUM_LAYERS)
            or not _imm_ok(bnds[11], "bool")
            or not isinstance(adv, bool)
            or adv != (lid == _QSA_NUM_LAYERS - 1)
            or not _imm_ok(bnds[17], "int64")
            or not _mr100._is_plain_int(coff)
            or coff != _QSA_CALL_OFFSET_BASE + lid * _QSA_CALL_OFFSET_STEP
        ):
            return None, "invalid_entry131_immediates"
        if len(sdyn) != len(set(sdyn)) or set(sdyn) != expected_sdyn or lid in seen:
            return None, "invalid_entry131_layer_or_dynamic"
        seen.add(lid)
        ops[idx] = _QsaOp(lid, coff)
    if len(ops) != _QSA_NUM_LAYERS or seen != set(range(_QSA_NUM_LAYERS)):
        return None, "incomplete_layer_coverage"
    bufs, err = _validate_roots(
        arguments,
        (
            (_KV_ROOT, _check_qsa_kv),
            (_SEQ_ROOT, _mr100_qsa._check_seq_lens),
            (_BT_ROOT, _check_block_table),
            (_WS_ROOT, lambda b, _: _mr100_qsa._check_ws(b, 0, _QSA_WS_SLICES)),
        ),
        torch,
        dev,
    )
    if bufs is None:
        return None, err
    if _has_alias((bufs[_WS_ROOT], bufs[_KV_ROOT], bufs[_SEQ_ROOT], bufs[_BT_ROOT]), 1):
        return None, "aliased_buffers"
    return (arity, dyn_pos, {r: b for r, b in bufs.items() if r not in dyn_pos}, bufs, ops), None


class _LaunchPeer:
    def __init__(self, wrapped: object, adapter: _PrefillAttentionAdapter, op: object) -> None:
        self._wrapped, self._adapter, self._op = wrapped, adapter, op

    def __getattr__(self, name: str):
        return getattr(self._wrapped, name)

    def launch(self, *args, stream=None, **kwargs) -> None:
        if not self._adapter.try_launch(self._op, args, stream, kwargs):
            self._wrapped.launch(*args, stream=stream, **kwargs)


class _PrefillAttentionAdapter:
    _expected_grid: tuple[int, int, int]

    def __init__(
        self,
        *,
        runtime,
        torch,
        device,
        library: AttentionLibrary,
        stats: AttentionOpStats,
        arity: int,
        dyn_pos: dict[int, int],
        static_bufs: dict[int, _CudaBuffer],
        ops: Mapping[int, object],
        scratch: _CudaBuffer,
    ) -> None:
        self._rt_ref = weakref.ref(runtime)
        self._torch, self._device, self._library, self.stats = torch, device, library, stats
        self._arity, self._dyn_pos, self._tokens_pos = arity, dyn_pos, dyn_pos[_TOKENS_ROOT]
        self._static, self._ops = dict(static_bufs), ops
        self._scratch: _CudaBuffer | None = scratch
        self._scratch_ptr = ctypes.c_void_p(scratch.ptr)
        self._bound_stream: int | None = None
        self._uninstalled = False
        self._peers: dict[int, weakref.ref[_LaunchPeer]] = {}

    def wrap(self, index: int, program: object) -> object:
        op = self._ops.get(index)
        if op is None:
            return program
        peer = _LaunchPeer(program, self, op)
        self._peers[index] = weakref.ref(peer)
        self.stats.registered += 1
        return peer

    def _fallback(self, reason: str) -> bool:
        self.stats.fallbacks += 1
        self.stats.last_fallback_reason = reason
        return False

    def _get_buf(
        self, ridx: int, args: tuple[object, ...], check: Callable[[_CudaBuffer, object], bool]
    ) -> _CudaBuffer | None:
        pos = self._dyn_pos.get(ridx)
        if pos is None:
            return self._static.get(ridx)
        raw = args[pos]
        buf = _extract_buffer(raw, self._torch, self._device)
        return buf if (buf is not None and check(buf, raw)) else None

    def _check_preamble(
        self, args: tuple[object, ...], stream, kwargs: dict[str, object]
    ) -> tuple[int | None, str | None]:
        if len(args) != self._arity:
            return None, "unexpected_call_shape"
        if _as_int_scalar(args[self._tokens_pos], self._torch) != _PREFILL_TOKENS:
            return None, "non_2048_tokens"
        if kwargs:
            if set(kwargs) != {"grid"}:
                return None, "unexpected_call_shape"
            if kwargs["grid"] is not None and not _mr100_qsa._is_grid_match(kwargs["grid"], self._expected_grid):
                return None, "unexpected_grid"
        if int(self._torch.cuda.current_device()) != int(self._device.index):
            return None, "device_mismatch"
        if self._torch.cuda.is_current_stream_capturing():
            return None, "stream_capturing"
        sh = _resolve_stream_handle(self._torch, self._device, stream)
        if sh is None:
            return None, "invalid_stream"
        if self._bound_stream is not None and sh != self._bound_stream:
            return None, "stream_mismatch"
        return sh, None

    def _invoke(self, op: object, args: tuple[object, ...], sh: int, scratch: _CudaBuffer) -> str | None:
        raise NotImplementedError

    def try_launch(self, op: object, args: tuple[object, ...], stream, kwargs: dict[str, object]) -> bool:
        if self._uninstalled or self._scratch is None:
            return False
        sh, err = self._check_preamble(args, stream, kwargs)
        if err is not None or sh is None:
            return self._fallback(err or "invalid_stream")
        if (err := self._invoke(op, args, sh, self._scratch)) is not None:
            return self._fallback(err)
        self.stats.launched += 1
        return True

    def uninstall(self) -> None:
        self._uninstalled = True
        from .mr100_adapters.common import unlink_peers_from_runtime

        live_peers = {idx: p for idx, ref in self._peers.items() if (p := ref()) is not None}
        unlink_peers_from_runtime(self._rt_ref(), live_peers, _EXPECTED_KERNEL_COUNT)
        self._peers.clear()
        self._static.clear()
        self._scratch, self._scratch_ptr = None, ctypes.c_void_p(0)


class _GdnPrefillAdapter(_PrefillAttentionAdapter):
    _expected_grid = _GDN_EXPECTED_GRID

    def __init__(self, *, tlen: int, **kwargs) -> None:
        super().__init__(**kwargs)
        self._tlen = tlen

    def _invoke(self, op: _GdnOp, args: tuple[object, ...], sh: int, scratch: _CudaBuffer) -> str | None:
        if (s1 := self._get_buf(_STATE1_ROOT, args, lambda b, _: _check_state1(b, op.layer_id))) is None:
            return "invalid_state1"
        if (
            off := self._get_buf(
                _OFFSETS_ROOT, args, lambda b, _: _mr100_qsa._check_offsets(b, max(self._tlen, op.call_offsets + 5))
            )
        ) is None:
            return "invalid_offsets"
        if (
            rd := self._get_buf(
                _RDATA_ROOT, args, lambda b, _: _check_slice_pool(b, op.rdata_off, 4, _GDN_RDATA_SLICES)
            )
        ) is None:
            return "invalid_rdata"
        if (
            ws := self._get_buf(_WS_ROOT, args, lambda b, _: _check_slice_pool(b, op.ws_off, 2, _GDN_WS_SLICES))
        ) is None:
            return "invalid_workspace"
        if _has_alias((s1, ws, scratch, rd, off), 3):
            return "aliased_buffers"
        self._bound_stream = sh
        rc = self._library.q4_gdn_prefill_dev_offsets(
            _GDN_CFG,
            ctypes.c_void_p(s1.ptr),
            op.layer_id,
            _PREFILL_TOKENS,
            ctypes.c_void_p(off.ptr),
            ctypes.c_void_p(rd.ptr),
            ctypes.c_void_p(ws.ptr),
            op.call_offsets,
            self._scratch_ptr,
            scratch.nbytes,
            ctypes.c_void_p(sh),
        )
        if rc != 0:
            raise RuntimeError(
                f"MR100 q4_gdn_prefill_dev_offsets failed (layer={op.layer_id}, cfg={_GDN_CFG}, rc={rc})"
            )
        return None


class _QsaPrefillAdapter(_PrefillAttentionAdapter):
    _expected_grid = _QSA_EXPECTED_GRID

    def _invoke(self, op: _QsaOp, args: tuple[object, ...], sh: int, scratch: _CudaBuffer) -> str | None:
        if (kv := self._get_buf(_KV_ROOT, args, _check_qsa_kv)) is None:
            return "invalid_kv_cache"
        if (seq := self._get_buf(_SEQ_ROOT, args, _mr100_qsa._check_seq_lens)) is None:
            return "invalid_seq_lens"
        if (bt := self._get_buf(_BT_ROOT, args, _check_block_table)) is None:
            return "invalid_block_table"
        if (ws := self._get_buf(_WS_ROOT, args, lambda b, _: _mr100_qsa._check_ws(b, 0, _QSA_WS_SLICES))) is None:
            return "invalid_workspace"
        if _has_alias((ws, scratch, kv, seq, bt), 2):
            return "aliased_buffers"
        self._bound_stream = sh
        rc = self._library.q4_qsa_launch_scratch_8h(
            ctypes.c_void_p(kv.ptr),
            ctypes.c_void_p(seq.ptr),
            ctypes.c_void_p(bt.ptr),
            op.layer_id,
            _PREFILL_TOKENS,
            ctypes.c_void_p(ws.ptr),
            self._scratch_ptr,
            scratch.nbytes,
            _QSA_MAX_CTAS,
            ctypes.c_void_p(sh),
        )
        if rc != 0:
            raise RuntimeError(
                f"MR100 q4_qsa_launch_scratch_8h failed (layer={op.layer_id}, max_ctas={_QSA_MAX_CTAS}, rc={rc})"
            )
        return None


def _record_skip(op_stats: AttentionOpStats, reason: str) -> None:
    op_stats.prepare_skips += 1
    op_stats.skip_reason = reason


def _resolve_library(
    path: str | PathLike[str] | ctypes.CDLL | AttentionLibrary | Callable[[], AttentionLibrary],
) -> AttentionLibrary:
    if isinstance(path, AttentionLibrary):
        return path
    return (
        bind_attention_library(path)
        if isinstance(path, ctypes.CDLL)
        else (path() if callable(path) else load_attention_library(path))
    )


def _alloc_verified_scratch(
    sbytes: int,
    min_bytes: int,
    check_bufs: Sequence[_CudaBuffer],
    writable_before: int,
    stats: AttentionOpStats,
    torch,
    dev,
) -> _CudaBuffer | None:
    if not (min_bytes <= sbytes <= _SCRATCH_BUDGET_BYTES):
        _record_skip(stats, "invalid_scratch_bytes")
        return None
    scratch = _alloc_scratch(torch, dev, sbytes)
    if scratch is None:
        _record_skip(stats, "scratch_allocation_failed")
        return None
    if _has_alias((*check_bufs[:writable_before], scratch, *check_bufs[writable_before:]), writable_before + 1):
        _record_skip(stats, "aliased_buffers")
        return None
    stats.scratch_bytes, stats.skip_reason = sbytes, None
    return scratch


def _bind_required_symbol(cdll: ctypes.CDLL, name: str, argtypes: tuple, restype: object, label: Path):
    fn = getattr(cdll, name, None)
    if fn is None:
        raise ValueError(f"MR100 attention library missing required symbol '{name}': {label}")
    fn.argtypes, fn.restype = argtypes, restype
    return fn


def _resolve_gdn_override_library(base_lib: AttentionLibrary, gdn_lib_path: Path) -> AttentionLibrary:
    gdn_cdll = ctypes.CDLL(str(gdn_lib_path))
    vp, ci, i32, i64, u64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_int32, ctypes.c_int64, ctypes.c_uint64
    sb = _bind_required_symbol(gdn_cdll, "q4_gdn_scratch_bytes", (i64,), u64, gdn_lib_path)
    launch = _bind_required_symbol(
        gdn_cdll,
        "q4_gdn_prefill_dev_offsets",
        (ci, vp, i32, i64, vp, vp, vp, i64, vp, u64, vp),
        ci,
        gdn_lib_path,
    )
    return AttentionLibrary(
        cdll=gdn_cdll,
        q4_gdn_scratch_bytes=sb,
        q4_gdn_prefill_dev_offsets=launch,
        q4_qsa_required_scratch_bytes=base_lib.q4_qsa_required_scratch_bytes,
        q4_qsa_launch_scratch_8h=base_lib.q4_qsa_launch_scratch_8h,
    )


def _resolve_qsa_override_library(base_lib: AttentionLibrary, qsa_lib_path: Path) -> AttentionLibrary:
    qsa_cdll = ctypes.CDLL(str(qsa_lib_path))
    vp, ci, i32, sz = ctypes.c_void_p, ctypes.c_int, ctypes.c_int32, ctypes.c_size_t
    req = _bind_required_symbol(qsa_cdll, "q4_qsa_required_scratch_bytes", (ci,), sz, qsa_lib_path)
    launch = _bind_required_symbol(
        qsa_cdll,
        "q4_qsa_launch_scratch_8h",
        (vp, vp, vp, i32, i32, vp, vp, sz, i32, vp),
        ci,
        qsa_lib_path,
    )
    return AttentionLibrary(
        cdll=qsa_cdll,
        q4_gdn_scratch_bytes=base_lib.q4_gdn_scratch_bytes,
        q4_gdn_prefill_dev_offsets=base_lib.q4_gdn_prefill_dev_offsets,
        q4_qsa_required_scratch_bytes=req,
        q4_qsa_launch_scratch_8h=launch,
    )


def prepare_native_attention(
    runtime,
    specs: Sequence[Mapping[str, object]],
    arguments: Sequence[object],
    *,
    device,
    path: str | PathLike[str] | ctypes.CDLL | AttentionLibrary | Callable[[], AttentionLibrary],
    stats: NativeAttentionStats | None = None,
    base_adapter: object | None = None,
    qsa_lib_path: Path | None = None,
    gdn_lib_path: Path | None = None,
) -> object | None:
    """Validate MR-V100 3049-kernel prefill GDN (#22) + QSA (#131) and compose adapters."""
    if (
        not _mr100_qsa._is_seq(specs)
        or len(specs) != _EXPECTED_KERNEL_COUNT
        or not _mr100._is_compatible_platform(runtime)
    ):
        return base_adapter
    stats = NativeAttentionStats() if stats is None else stats
    torch = _torch()
    dev = _mr100._resolve_cuda_device(torch, device)
    if dev is None:
        _record_skip(stats.gdn, "cuda_device_unavailable")
        _record_skip(stats.qsa, "cuda_device_unavailable")
        return base_adapter
    common, common_err = _check_common_metadata(runtime, specs, arguments, torch, dev)
    if common is None:
        reason = common_err or "contract_validation_failed"
        _record_skip(stats.gdn, reason)
        _record_skip(stats.qsa, reason)
        return base_adapter
    gdn_plan, gdn_err = _plan_gdn(runtime, specs, arguments, common, torch, dev)
    if gdn_plan is None:
        _record_skip(stats.gdn, gdn_err or "contract_validation_failed")
    qsa_plan, qsa_err = _plan_qsa(runtime, specs, arguments, common, torch, dev)
    if qsa_plan is None:
        _record_skip(stats.qsa, qsa_err or "contract_validation_failed")
    if gdn_plan is None and qsa_plan is None:
        return base_adapter
    library, adapter, gdn_scratch = _resolve_library(path), base_adapter, None
    gdn_library = _resolve_gdn_override_library(library, gdn_lib_path) if gdn_lib_path is not None else library
    qsa_library = _resolve_qsa_override_library(library, qsa_lib_path) if qsa_lib_path is not None else library
    if gdn_plan is not None:
        arity, dyn_pos, tlen, static, bufs, ops = gdn_plan
        gdn_scratch = _alloc_verified_scratch(
            int(gdn_library.q4_gdn_scratch_bytes(_PREFILL_TOKENS)),
            _GDN_MIN_SCRATCH_BYTES,
            (bufs[_STATE1_ROOT], bufs[_WS_ROOT], bufs[_RDATA_ROOT], bufs[_OFFSETS_ROOT]),
            2,
            stats.gdn,
            torch,
            dev,
        )
        if gdn_scratch is not None:
            adapter = _mr100_qsa.compose_native_adapters(
                adapter,
                _GdnPrefillAdapter(
                    runtime=runtime,
                    torch=torch,
                    device=dev,
                    library=gdn_library,
                    stats=stats.gdn,
                    arity=arity,
                    dyn_pos=dyn_pos,
                    static_bufs=static,
                    ops=ops,
                    scratch=gdn_scratch,
                    tlen=tlen,
                ),
            )
    if qsa_plan is not None:
        arity, dyn_pos, static, bufs, ops = qsa_plan
        qsa_scratch = _alloc_verified_scratch(
            int(qsa_library.q4_qsa_required_scratch_bytes(_QSA_MAX_CTAS)),
            _QSA_MIN_SCRATCH_BYTES,
            (
                bufs[_WS_ROOT],
                bufs[_KV_ROOT],
                bufs[_SEQ_ROOT],
                bufs[_BT_ROOT],
                *((gdn_scratch,) if gdn_scratch is not None else ()),
            ),
            1,
            stats.qsa,
            torch,
            dev,
        )
        if qsa_scratch is not None:
            adapter = _mr100_qsa.compose_native_adapters(
                adapter,
                _QsaPrefillAdapter(
                    runtime=runtime,
                    torch=torch,
                    device=dev,
                    library=qsa_library,
                    stats=stats.qsa,
                    arity=arity,
                    dyn_pos=dyn_pos,
                    static_bufs=static,
                    ops=ops,
                    scratch=qsa_scratch,
                ),
            )
    return adapter
