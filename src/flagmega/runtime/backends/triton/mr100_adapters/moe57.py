# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Standalone MR-V100 real-model decode W4A16 Q4_0 MoE hook.

Provides `install_moe(lib_path, configs)` which selectively hooks any subset of
real39 decode batch=1 MoE programs to the guarded C ABI in `q4_decmoe.cu`:
    int fm_dec_gate(int routes, int cfg, const void *x, const void *gate,
                    const void *up, const void *ids, void *y, void *stream);
    int fm_dec_down(int routes, int cfg, const void *x, const void *down,
                    const void *ids, void *y, void *stream);

Supported entries (`configs: dict[int, int]` maps `entry_id -> cfg` in {0..5}):
  - #44  (30 linear layers): routed gate+up (routes=8, 256 experts, BF16 out)
  - #45  (30 linear layers): routed down    (routes=8, 256 experts, FP32 out)
  - #53  (30 linear layers): shared gate+up (routes=1,   1 expert,  BF16 out)
  - #54  (30 linear layers): shared down    (routes=1,   1 expert,  FP32 out)
  - #139 (10 QSA layers):    routed gate+up (routes=8, 256 experts, BF16 out)
  - #140 (10 QSA layers):    routed down    (routes=8, 256 experts, FP32 out)
  - #148 (10 QSA layers):    shared gate+up (routes=1,   1 expert,  BF16 out)
  - #149 (10 QSA layers):    shared down    (routes=1,   1 expert,  FP32 out)

Only entries explicitly present in `configs` are wrapped. Preparation verifies
that all real FP32 scale constants referenced in `rdata` equal `1.0f` and that
`rdata` and `_flagmega_function_offsets` are static. Launch paths perform no
CUDA synchronization or device allocation so CUDA graph capture is safe.
"""

from __future__ import annotations

import ctypes
import weakref
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path

from flagmega.runtime.backends.triton.mr100_adapters.sequence import NativeSequencePeer, SequenceKind

from . import common as _common
from . import score49 as _score49

__all__ = ("MoeStats", "install_moe")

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

_EXPECTED_KERNEL_COUNT = _score49._EXPECTED_KERNEL_COUNT
_EXPECTED_SEMANTIC_HASH = _score49._EXPECTED_SEMANTIC_HASH
_EXPECTED_NUM_WARPS = _score49._EXPECTED_NUM_WARPS
_EXPECTED_SIG_LEN = _score49._EXPECTED_SIG_LEN

_NUM_LINEAR_LAYERS = _common._NUM_LINEAR_LAYERS
_LINEAR_OFFSET_STEP = _common._LINEAR_OFFSET_STEP
_RDATA_OFFSET_SLOT = _common._RDATA_OFFSET_SLOT
_LINEAR_WS_OFFSET_SLOT = _common._WS_OFFSET_SLOT
_MIN_LINEAR_OFFSET_TABLE_LEN = _NUM_LINEAR_LAYERS * _LINEAR_OFFSET_STEP
_LINEAR_POINTER_BINDINGS = _common._LINEAR_POINTER_BINDINGS
_LINEAR_ARG_BINDINGS = _common._LINEAR_ARG_BINDINGS
_LINEAR_BOUND_SOURCES = _common._LINEAR_BOUND_SOURCES
_ranges_overlap = _common._ranges_overlap
_valid_grid = _common._valid_grid

_NUM_QSA_LAYERS = _score49._NUM_LAYERS
_QSA_OFFSET_BASE = _score49._CALL_OFFSET_BASE
_QSA_OFFSET_STEP = _score49._CALL_OFFSET_STEP
_QSA_WS_OFFSET_SLOT = _score49._WS_OFFSET_INDEX
_MIN_QSA_OFFSET_TABLE_LEN = _QSA_OFFSET_BASE + _NUM_QSA_LAYERS * _QSA_OFFSET_STEP
_QSA_POINTER_BINDINGS = _score49._POINTER_BINDINGS
_QSA_ARG_BINDINGS = _score49._ARG_BINDINGS
_QSA_BOUND_SOURCES = _score49._BOUND_ARG_SOURCES

_QSA_RDATA_BASE = 2680345856
_QSA_RDATA_STRIDE = 2151126784

_RDATA_ROOT = _common._RDATA_ROOT
_WS_ROOT = _common._WS_ROOT
_OFFSETS_ROOT = _common._OFFSETS_ROOT

_EXPECTED_SIG_NAMES = {
    **_common._GEMV_EXPECTED_SIG_NAMES,
    **_score49._EXPECTED_SIG_NAMES,
}

_VALID_CFGS = (0, 1, 2, 3, 4, 5)
_ALIGN16_CFGS = frozenset({0, 1, 2, 5})

_EXPERT_BYTES = 589824  # 512 * 1152 == 2048 * 288 (Q4_0)
_GATE_K = 2048
_GATE_N = 512
_DOWN_K = 512
_DOWN_N = 2048
_ROUTED_EXPERTS = 256
_SHARED_EXPERTS = 1

_ROUTED_SCALE_OFF_BYTES = 5642638400 * 4  # 22,570,553,600 B (256 * fp32)
_ROUTED_SCALE_BYTES = _ROUTED_EXPERTS * 4
_SHARED_SCALE_OFF_BYTES = 5642638656 * 4  # 22,570,554,624 B (1 * fp32)
_SHARED_SCALE_BYTES = _SHARED_EXPERTS * 4
_FP32_ONE_BITS = 0x3F800000


@dataclass(frozen=True)
class _EntrySpec:
    entry_id: int
    entry_symbol: str
    expected_call: str
    grid: tuple[int, int, int]
    is_qsa: bool
    is_gate: bool
    routes: int
    num_experts: int
    rdata_w0_bytes: int
    rdata_w1_bytes: int | None
    ws_x_bytes: int
    ws_ids_bytes: int
    ws_y_bytes: int


_ENTRY_SPECS: dict[int, _EntrySpec] = {
    44: _EntrySpec(
        entry_id=44,
        entry_symbol="flagmega_main_program_44",
        expected_call="n89",
        grid=(128, 1, 1),
        is_qsa=False,
        is_gate=True,
        routes=8,
        num_experts=_ROUTED_EXPERTS,
        rdata_w0_bytes=151266304,
        rdata_w1_bytes=302261248,
        ws_x_bytes=26624 * 2,
        ws_ids_bytes=14848 * 8,
        ws_y_bytes=6144 * 2,
    ),
    45: _EntrySpec(
        entry_id=45,
        entry_symbol="flagmega_main_program_45",
        expected_call="n90",
        grid=(512, 1, 1),
        is_qsa=False,
        is_gate=False,
        routes=8,
        num_experts=_ROUTED_EXPERTS,
        rdata_w0_bytes=0,
        rdata_w1_bytes=None,
        ws_x_bytes=6144 * 2,
        ws_ids_bytes=14848 * 8,
        ws_y_bytes=13312 * 4,
    ),
    53: _EntrySpec(
        entry_id=53,
        entry_symbol="flagmega_main_program_53",
        expected_call="n106",
        grid=(16, 1, 1),
        is_qsa=False,
        is_gate=True,
        routes=1,
        num_experts=_SHARED_EXPERTS,
        rdata_w0_bytes=538584064,
        rdata_w1_bytes=539173888,
        ws_x_bytes=8192 * 2,
        ws_ids_bytes=512 * 8,
        ws_y_bytes=0,
    ),
    54: _EntrySpec(
        entry_id=54,
        entry_symbol="flagmega_main_program_54",
        expected_call="n107",
        grid=(64, 1, 1),
        is_qsa=False,
        is_gate=False,
        routes=1,
        num_experts=_SHARED_EXPERTS,
        rdata_w0_bytes=539763712,
        rdata_w1_bytes=None,
        ws_x_bytes=0,
        ws_ids_bytes=512 * 8,
        ws_y_bytes=13312 * 4,
    ),
    139: _EntrySpec(
        entry_id=139,
        entry_symbol="flagmega_main_program_139",
        expected_call="n291",
        grid=(128, 1, 1),
        is_qsa=True,
        is_gate=True,
        routes=8,
        num_experts=_ROUTED_EXPERTS,
        rdata_w0_bytes=151003136,
        rdata_w1_bytes=301998080,
        ws_x_bytes=16768 * 2,
        ws_ids_bytes=0,
        ws_y_bytes=55552 * 2,
    ),
    140: _EntrySpec(
        entry_id=140,
        entry_symbol="flagmega_main_program_140",
        expected_call="n292",
        grid=(512, 1, 1),
        is_qsa=True,
        is_gate=False,
        routes=8,
        num_experts=_ROUTED_EXPERTS,
        rdata_w0_bytes=0,
        rdata_w1_bytes=None,
        ws_x_bytes=55552 * 2,
        ws_ids_bytes=0,
        ws_y_bytes=8384 * 4,
    ),
    148: _EntrySpec(
        entry_id=148,
        entry_symbol="flagmega_main_program_148",
        expected_call="n308",
        grid=(16, 1, 1),
        is_qsa=True,
        is_gate=True,
        routes=1,
        num_experts=_SHARED_EXPERTS,
        rdata_w0_bytes=528296704,
        rdata_w1_bytes=528886528,
        ws_x_bytes=2304 * 2,
        ws_ids_bytes=32 * 8,
        ws_y_bytes=4352 * 2,
    ),
    149: _EntrySpec(
        entry_id=149,
        entry_symbol="flagmega_main_program_149",
        expected_call="n309",
        grid=(64, 1, 1),
        is_qsa=True,
        is_gate=False,
        routes=1,
        num_experts=_SHARED_EXPERTS,
        rdata_w0_bytes=529476352,
        rdata_w1_bytes=None,
        ws_x_bytes=4352 * 2,
        ws_ids_bytes=32 * 8,
        ws_y_bytes=128 * 4,
    ),
}


@dataclass
class MoeStats:
    """Diagnostic counters and live toggle (`enabled`) for decode MoE hooks.

    `launched` counts every native `fm_dec_gate`/`fm_dec_down` invocation across
    all selected entries (both eager calls and CUDA graph captures). `captured`
    counts the subset recorded while a stream is capturing a CUDA graph;
    subsequent GPU-only `graph.replay()` executions do not re-enter Python.
    """

    configs: dict[int, int]
    enabled: bool = True
    registered: int = 0
    launched: int = 0
    captured: int = 0
    fallbacks: int = 0
    disabled_fallbacks: int = 0
    prepare_skips: int = 0
    skip_reason: str | None = None
    last_fallback_reason: str | None = None
    registered_by_entry: dict[int, int] = field(default_factory=dict)
    launched_by_entry: dict[int, int] = field(default_factory=dict)
    captured_by_entry: dict[int, int] = field(default_factory=dict)
    fallbacks_by_entry: dict[int, int] = field(default_factory=dict)
    fallback_reasons: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class _MoeOp:
    entry_id: int
    layer_id: int
    cfg: int
    is_gate: bool
    routes: int
    expected_grid: tuple[int, int, int]
    w0_off: int
    w1_off: int | None
    w_bytes: int
    x_off: int
    x_bytes: int
    ids_off: int
    ids_bytes: int
    y_off: int
    y_bytes: int
    xw_align: int
    y_align: int
    weights_off: int = -1
    sum_out_off: int = -1


def _normalize_configs(configs: Mapping[int, int]) -> dict[int, int]:
    if not isinstance(configs, Mapping):
        raise TypeError(f"configs must be a mapping of entry_id -> cfg; got {type(configs).__name__}")
    out: dict[int, int] = {}
    for entry_id, cfg in configs.items():
        if not _is_int(entry_id) or entry_id not in _ENTRY_SPECS:
            raise ValueError(f"unsupported MoE entry {entry_id!r}; expected subset of {sorted(_ENTRY_SPECS)}")
        if not _is_int(cfg) or cfg not in _VALID_CFGS:
            raise ValueError(f"invalid cfg {cfg!r} for entry #{entry_id}; expected one of {_VALID_CFGS}")
        out[entry_id] = cfg
    return out


def _load_library(path: Path, *, strict_routes: bool = False, require_sum: bool = False):
    cdll = ctypes.CDLL(str(path))
    gate_fn = cdll.fm_dec_gate
    gate_fn.argtypes = (
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    )
    gate_fn.restype = ctypes.c_int

    down_fn = cdll.fm_dec_down
    down_fn.argtypes = (
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    )
    down_fn.restype = ctypes.c_int

    down_sum_fn = cdll.fm_dec_down_sum_fp32 if strict_routes else getattr(cdll, "fm_dec_down_sum", None)
    if require_sum and down_sum_fn is None:
        raise RuntimeError("Packed MR100 decode requires a fused routed sum")
    if down_sum_fn is not None:
        down_sum_fn.argtypes = (
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        )
        down_sum_fn.restype = ctypes.c_int
    return cdll, gate_fn, down_fn, down_sum_fn, strict_routes


def _find_backing_tensor(keepalive: object, torch):
    cur = keepalive
    while isinstance(cur, tuple) and len(cur) == 2:
        cur = cur[1]
    return cur if isinstance(cur, torch.Tensor) else None


def _verify_unit_scales(
    rd_buf: _CudaBuffer,
    torch,
    dev,
    *,
    need_routed: bool,
    need_shared: bool,
) -> str | None:
    slices: list[tuple[str, int, int]] = []
    if need_routed:
        slices.append(("routed", _ROUTED_SCALE_OFF_BYTES, _ROUTED_SCALE_BYTES))
    if need_shared:
        slices.append(("shared", _SHARED_SCALE_OFF_BYTES, _SHARED_SCALE_BYTES))
    for name, off, nbytes in slices:
        if not _in_bounds(off, nbytes, rd_buf.nbytes, 4) or (rd_buf.ptr + off) % 4 != 0:
            return f"scale_constants_out_of_bounds_{name}"

    base_t = _find_backing_tensor(rd_buf.keepalive, torch)
    if base_t is None or not base_t.is_cuda or not base_t.is_contiguous() or base_t.device != dev:
        return "unverifiable_scale_constants"
    base_ptr = int(base_t.data_ptr())
    base_nbytes = int(base_t.numel()) * int(base_t.element_size())
    delta = rd_buf.ptr - base_ptr
    if delta < 0 or delta + rd_buf.nbytes > base_nbytes:
        return "unverifiable_scale_constants"

    with torch.cuda.device(dev):
        if torch.cuda.is_current_stream_capturing():
            return "cannot_verify_scales_during_capture"

    try:
        raw_u8 = base_t.detach().reshape(-1).view(torch.uint8)
        for name, off, nbytes in slices:
            slice_u8 = raw_u8.narrow(0, delta + off, nbytes)
            if int(slice_u8.data_ptr()) != rd_buf.ptr + off:
                return "unverifiable_scale_constants"
            host_i32 = slice_u8.cpu().view(torch.int32)
            if not bool((host_i32 == _FP32_ONE_BITS).all().item()):
                return f"non_unit_scale_constants_{name}"
    except Exception:
        return "unverifiable_scale_constants"
    return None


def _check_rdata_op(b: _CudaBuffer, op: _MoeOp) -> bool:
    if b.dtype not in _RAW_POOL_DTYPES:
        return False
    if not _in_bounds(op.w0_off, op.w_bytes, b.nbytes, op.xw_align) or (b.ptr + op.w0_off) % op.xw_align != 0:
        return False
    return op.w1_off is None or (
        _in_bounds(op.w1_off, op.w_bytes, b.nbytes, op.xw_align) and (b.ptr + op.w1_off) % op.xw_align == 0
    )


def _check_ws_op(b: _CudaBuffer, op: _MoeOp) -> bool:
    return (
        b.dtype in _RAW_POOL_DTYPES
        and _in_bounds(op.x_off, op.x_bytes, b.nbytes, op.xw_align)
        and (b.ptr + op.x_off) % op.xw_align == 0
        and _in_bounds(op.ids_off, op.ids_bytes, b.nbytes, 8)
        and (b.ptr + op.ids_off) % 8 == 0
        and _in_bounds(op.y_off, op.y_bytes, b.nbytes, op.y_align)
        and (b.ptr + op.y_off) % op.y_align == 0
    )


def _op_has_overlap(ws_ptr: int, rd_ptr: int, op: _MoeOp) -> bool:
    x_ptr = ws_ptr + op.x_off
    ids_ptr = ws_ptr + op.ids_off
    y_ptr = ws_ptr + op.y_off
    w0_ptr = rd_ptr + op.w0_off
    if (
        _ranges_overlap(y_ptr, op.y_bytes, x_ptr, op.x_bytes)
        or _ranges_overlap(y_ptr, op.y_bytes, ids_ptr, op.ids_bytes)
        or _ranges_overlap(y_ptr, op.y_bytes, w0_ptr, op.w_bytes)
    ):
        return True
    if op.w1_off is not None:
        w1_ptr = rd_ptr + op.w1_off
        if _ranges_overlap(y_ptr, op.y_bytes, w1_ptr, op.w_bytes):
            return True
    return False


def _check_moe_metadata(runtime, specs, torch, dev, selected: Mapping[int, int]):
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
    if isinstance(srcs, list):
        for eid in selected:
            sym = _ENTRY_SPECS[eid].entry_symbol
            hashes = {
                e["source_sha256"]
                for e in srcs
                if isinstance(e, Mapping) and e.get("symbol") == sym and isinstance(e.get("source_sha256"), str)
            }
            if len(hashes) != 1:
                return None, f"invalid_program_source_{eid}"
    return cg, None


def _plan_single_moe(
    espec: _EntrySpec,
    spec: Mapping,
    cg,
    cfg: int,
    vals: Sequence[int],
    exp_lin: set[int],
    exp_qsa: set[int],
    seen: dict[int, set[int]],
    *,
    skip_dispatch: bool,
    fuse_routed_sum: bool,
) -> tuple[_MoeOp | None, str | None]:
    eid = espec.entry_id
    xw_align = 16 if cfg in _ALIGN16_CFGS else 2
    grid, calls = spec.get("grid"), spec.get("calls")
    bnds, sdyn = spec.get("argument_bindings"), spec.get("dynamic_argument_indices")
    expected_bnds_len = 17 if espec.is_qsa else 7
    if (
        spec.get("requires_grid_wide_sync", False)
        or spec.get("dynamic_grid_expressions") is not None
        or not _valid_grid(grid, espec.grid)
        or spec.get("num_warps", cg.get("num_warps")) != _EXPECTED_NUM_WARPS
        or (calls is not None and list(calls) != [espec.expected_call])
        or not isinstance(bnds, Sequence)
        or len(bnds) != expected_bnds_len
        or not all(isinstance(b, Mapping) for b in bnds)
        or not isinstance(sdyn, Sequence)
        or isinstance(sdyn, (str, bytes))
        or not all(_is_int(i) for i in sdyn)
    ):
        return None, f"invalid_entry{eid}_spec"
    if espec.is_qsa:
        if any(
            bnds[p].get("kind") != "pointer"
            or bnds[p].get("dtype") != dt
            or bnds[p].get("source") != src
            or bnds[p].get("byte_offset") != 0
            or bnds[p].get("scope_stride_bytes", 0) != 0
            or "linear_source" in bnds[p]
            for p, src, dt in _QSA_POINTER_BINDINGS
        ) or any(bnds[p].get("kind") != "argument" or bnds[p].get("source") != src for p, src in _QSA_ARG_BINDINGS):
            return None, f"invalid_entry{eid}_bindings"
        b5, b11, b16 = bnds[5], bnds[11], bnds[16]
        lid, adv, coff = b5.get("value"), b11.get("value"), b16.get("value")
        if (
            b5.get("kind") != "immediate"
            or b5.get("dtype") not in (None, "int32")
            or not _is_int(lid)
            or not (0 <= lid < _NUM_QSA_LAYERS)
            or b11.get("kind") != "immediate"
            or b11.get("dtype") not in (None, "bool")
            or not isinstance(adv, bool)
            or adv != (lid == _NUM_QSA_LAYERS - 1)
            or b16.get("kind") != "immediate"
            or b16.get("dtype") not in (None, "int64")
            or not _is_int(coff)
            or coff != _QSA_OFFSET_BASE + lid * _QSA_OFFSET_STEP
        ):
            return None, f"invalid_entry{eid}_immediates"
        if len(sdyn) != len(set(sdyn)) or set(sdyn) != exp_qsa or lid in seen[eid]:
            return None, f"invalid_entry{eid}_layer_or_dynamic"
        rdata_frame, ws_off = vals[coff + _RDATA_OFFSET_SLOT], vals[coff + _QSA_WS_OFFSET_SLOT]
        if (
            rdata_frame != _QSA_RDATA_BASE + lid * _QSA_RDATA_STRIDE
            or rdata_frame % 256 != 0
            or ws_off < 0
            or ws_off % 256 != 0
        ):
            return None, f"invalid_entry{eid}_offset"
    else:
        if any(
            bnds[p].get("kind") != "pointer"
            or bnds[p].get("dtype") != dt
            or bnds[p].get("source") != src
            or bnds[p].get("byte_offset") != 0
            or bnds[p].get("scope_stride_bytes", 0) != 0
            or "linear_source" in bnds[p]
            for p, src, dt in _LINEAR_POINTER_BINDINGS
        ) or any(bnds[p].get("kind") != "argument" or bnds[p].get("source") != src for p, src in _LINEAR_ARG_BINDINGS):
            return None, f"invalid_entry{eid}_bindings"
        b2, b6 = bnds[2], bnds[6]
        lid, coff = b2.get("value"), b6.get("value")
        if (
            b2.get("kind") != "immediate"
            or b2.get("dtype") not in (None, "int32")
            or not _is_int(lid)
            or not (0 <= lid < _NUM_LINEAR_LAYERS)
            or b6.get("kind") != "immediate"
            or b6.get("dtype") not in (None, "int64")
            or not _is_int(coff)
            or coff != lid * _LINEAR_OFFSET_STEP
        ):
            return None, f"invalid_entry{eid}_immediates"
        if len(sdyn) != len(set(sdyn)) or set(sdyn) != exp_lin or lid in seen[eid]:
            return None, f"invalid_entry{eid}_layer_or_dynamic"
        rdata_frame, ws_off = vals[coff + _RDATA_OFFSET_SLOT], vals[coff + _LINEAR_WS_OFFSET_SLOT]
        if rdata_frame < 0 or rdata_frame % 256 != 0 or ws_off < 0 or ws_off % 256 != 0:
            return None, f"invalid_entry{eid}_offset"

    w_bytes = espec.num_experts * _EXPERT_BYTES
    w0_off = rdata_frame + espec.rdata_w0_bytes
    w1_off = None if espec.rdata_w1_bytes is None else rdata_frame + espec.rdata_w1_bytes
    x_off = (
        ws_off
        if (skip_dispatch and eid == 44)
        else (ws_off + 256 * 2 if (skip_dispatch and eid == 139) else ws_off + espec.ws_x_bytes)
    )
    ids_off, y_off = ws_off + espec.ws_ids_bytes, ws_off + espec.ws_y_bytes
    x_bytes = (_GATE_K * 2) if espec.is_gate else (espec.routes * _DOWN_K * 2)
    y_bytes = (espec.routes * _GATE_N * 2) if espec.is_gate else (espec.routes * _DOWN_N * 4)
    y_align, ids_bytes = (2 if espec.is_gate else 4), espec.routes * 8
    if _ranges_overlap(y_off, y_bytes, x_off, x_bytes) or _ranges_overlap(y_off, y_bytes, ids_off, ids_bytes):
        return None, f"workspace_overlap_entry{eid}_layer{lid}"
    weights_off = (
        ws_off + 29760 * 4
        if (fuse_routed_sum and eid == 45)
        else (ws_off + 64 * 4 if (fuse_routed_sum and eid == 140) else -1)
    )
    sum_out_off = (
        y_off + 8192 if (fuse_routed_sum and eid == 45) else (y_off if (fuse_routed_sum and eid == 140) else -1)
    )
    seen[eid].add(lid)
    return _MoeOp(
        eid,
        lid,
        cfg,
        espec.is_gate,
        espec.routes,
        espec.grid,
        w0_off,
        w1_off,
        w_bytes,
        x_off,
        x_bytes,
        ids_off,
        ids_bytes,
        y_off,
        y_bytes,
        xw_align,
        y_align,
        weights_off,
        sum_out_off,
    ), None


def _validate_moe_roots(
    arguments, ops: Mapping[int, _MoeOp], dyn_pos, vals, need_routed: bool, need_shared: bool, torch, dev
):
    extracted: dict[int, _CudaBuffer] = {}
    for ridx in (_RDATA_ROOT, _WS_ROOT, _OFFSETS_ROOT):
        buf = _extract_cuda_buffer(arguments[ridx], torch, dev)
        if buf is None:
            return None, f"invalid_root_buffer_{ridx}"
        extracted[ridx] = buf
    rd_buf, ws_buf, off_buf = extracted[_RDATA_ROOT], extracted[_WS_ROOT], extracted[_OFFSETS_ROOT]
    if not _check_offsets(off_buf, len(vals)):
        return None, f"root_bounds_failed_21: dtype={off_buf.dtype}, bytes={off_buf.nbytes}"
    for op in ops.values():
        if not _check_rdata_op(rd_buf, op):
            return None, f"root_bounds_failed_18_entry{op.entry_id}_layer{op.layer_id}"
        if not _check_ws_op(ws_buf, op):
            return None, f"root_bounds_failed_19_entry{op.entry_id}_layer{op.layer_id}"
        if _op_has_overlap(ws_buf.ptr, rd_buf.ptr, op):
            return None, f"root_overlap_entry{op.entry_id}_layer{op.layer_id}"
    if (
        scale_err := _verify_unit_scales(rd_buf, torch, dev, need_routed=need_routed, need_shared=need_shared)
    ) is not None:
        return None, scale_err
    static_bufs: dict[int, _CudaBuffer] = {_RDATA_ROOT: rd_buf}
    if _WS_ROOT not in dyn_pos:
        static_bufs[_WS_ROOT] = ws_buf
    return static_bufs, None


def _validate_and_plan(
    runtime,
    specs,
    arguments,
    torch,
    dev,
    selected: Mapping[int, int],
    *,
    skip_dispatch: bool = False,
    fuse_routed_sum: bool = False,
):
    cg, err = _check_moe_metadata(runtime, specs, torch, dev, selected)
    if cg is None:
        return None, err
    need_qsa = any(_ENTRY_SPECS[eid].is_qsa for eid in selected)
    need_routed = any(_ENTRY_SPECS[eid].routes == 8 for eid in selected)
    need_shared = any(_ENTRY_SPECS[eid].routes == 1 for eid in selected)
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
    if _RDATA_ROOT in dyn_pos:
        return None, "dynamic_rdata_not_supported"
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
    min_tlen = _MIN_QSA_OFFSET_TABLE_LEN if need_qsa else _MIN_LINEAR_OFFSET_TABLE_LEN
    if (
        tbl.get("dtype") != "int64"
        or tbl.get("name") != "_flagmega_function_offsets"
        or tbl.get("linear_symbol") is not None
        or tbl.get("linear_strides") is not None
        or not isinstance(vals, Sequence)
        or isinstance(vals, (str, bytes))
        or len(vals) < min_tlen
        or not all(_is_int(v) and v >= 0 for v in vals)
    ):
        return None, "invalid_offset_table_entries"

    exp_lin = {pos for pos, src in _LINEAR_BOUND_SOURCES if src in dyn_pos}
    exp_qsa = {pos for pos, src in _QSA_BOUND_SOURCES if src in dyn_pos}
    sym_to_spec = {_ENTRY_SPECS[eid].entry_symbol: _ENTRY_SPECS[eid] for eid in selected}
    ops: dict[int, _MoeOp] = {}
    seen_layers: dict[int, set[int]] = {eid: set() for eid in selected}
    for idx, spec in enumerate(specs):
        if not isinstance(spec, Mapping):
            continue
        espec = sym_to_spec.get(spec.get("entry_symbol"))
        if espec is None:
            continue
        op, op_err = _plan_single_moe(
            espec,
            spec,
            cg,
            selected[espec.entry_id],
            vals,
            exp_lin,
            exp_qsa,
            seen_layers,
            skip_dispatch=skip_dispatch,
            fuse_routed_sum=fuse_routed_sum,
        )
        if op_err is not None or op is None:
            return None, op_err
        ops[idx] = op

    if any(
        layers != set(range(_NUM_QSA_LAYERS if _ENTRY_SPECS[eid].is_qsa else _NUM_LINEAR_LAYERS))
        for eid, layers in seen_layers.items()
    ):
        return None, "incomplete_coverage_moe"
    if len(arguments) < _EXPECTED_SIG_LEN:
        return None, f"insufficient_arguments: got={len(arguments)}, need={_EXPECTED_SIG_LEN}"
    static_bufs, err = _validate_moe_roots(arguments, ops, dyn_pos, vals, need_routed, need_shared, torch, dev)
    if err is not None or static_bufs is None:
        return None, err
    return (len(root_dyn), dyn_pos, static_bufs, ops), None


class _MoeLaunchPeer(NativeSequencePeer):
    sequence_kind = SequenceKind.MOE

    @property
    def strict_routes(self):
        return self._adapter.strict_routes

    def __init__(self, wrapped: object, adapter: _MoeAdapter, op: _MoeOp) -> None:
        self._wrapped, self._adapter, self._op = wrapped, adapter, op

    def __getattr__(self, name: str):
        return getattr(self._wrapped, name)

    def launch(self, *args, stream=None, **kwargs) -> None:
        if not self._adapter.try_launch(self._op, args, stream, kwargs):
            self._wrapped.launch(*args, stream=stream, **kwargs)


class _MoeAdapter:
    def __init__(self, runtime, torch, dev, lib_tuple, stats: MoeStats, plan) -> None:
        self._rt_ref = weakref.ref(runtime)
        self._torch, self._dev = torch, dev
        self._cdll, self._gate_fn, self._down_fn = lib_tuple[0], lib_tuple[1], lib_tuple[2]
        self._down_sum_fn = lib_tuple[3] if len(lib_tuple) > 3 else None
        self.strict_routes = len(lib_tuple) > 4 and lib_tuple[4]
        self.stats = stats
        self._arity, self._dyn_pos, self._static, self._ops = plan
        self._ws_dyn = _WS_ROOT in self._dyn_pos
        self._uninstalled = False
        self._peers: dict[int, _MoeLaunchPeer] = {}

    def wrap(self, index: int, program: object) -> object:
        op = self._ops.get(index)
        if op is None:
            return program
        peer = _MoeLaunchPeer(program, self, op)
        self._peers[index] = peer
        self.stats.registered += 1
        self.stats.registered_by_entry[op.entry_id] = self.stats.registered_by_entry.get(op.entry_id, 0) + 1
        return peer

    def _fb(self, entry_id: int, reason: str, *, disabled: bool = False) -> bool:
        self.stats.fallbacks += 1
        self.stats.disabled_fallbacks += int(disabled)
        self.stats.last_fallback_reason = reason
        self.stats.fallbacks_by_entry[entry_id] = self.stats.fallbacks_by_entry.get(entry_id, 0) + 1
        self.stats.fallback_reasons[reason] = self.stats.fallback_reasons.get(reason, 0) + 1
        return False

    def _ws_buf(self, args: tuple[object, ...]) -> _CudaBuffer | None:
        pos = self._dyn_pos.get(_WS_ROOT)
        if pos is None:
            return self._static.get(_WS_ROOT)
        return _extract_cuda_buffer(args[pos], self._torch, self._dev)

    def try_launch(self, op: _MoeOp, args: tuple[object, ...], stream, kwargs: dict[str, object]) -> bool:
        if self._uninstalled:
            return False
        eid = op.entry_id
        kwargs_ok = not kwargs or set(kwargs) == {"grid"}
        if kwargs_ok and kwargs and kwargs["grid"] is not None and not _valid_grid(kwargs["grid"], op.expected_grid):
            return self._fb(eid, f"unexpected_grid_entry{eid}")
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
            return self._fb(eid, err or "invalid_stream", disabled=disabled)

        rd = self._static.get(_RDATA_ROOT)
        if rd is None:
            return self._fb(eid, f"invalid_rdata_entry{eid}")
        ws = self._ws_buf(args)
        if ws is None or (self._ws_dyn and not _check_ws_op(ws, op)):
            return self._fb(eid, f"invalid_workspace_entry{eid}")
        if self._ws_dyn and _op_has_overlap(ws.ptr, rd.ptr, op):
            return self._fb(eid, f"buffer_overlap_entry{eid}")

        x_ptr = ws.ptr + op.x_off
        ids_ptr = ws.ptr + op.ids_off
        y_ptr = ws.ptr + op.y_off
        w0_ptr = rd.ptr + op.w0_off
        if op.is_gate:
            assert op.w1_off is not None
            rc = self._gate_fn(
                op.routes,
                op.cfg,
                ctypes.c_void_p(x_ptr),
                ctypes.c_void_p(w0_ptr),
                ctypes.c_void_p(rd.ptr + op.w1_off),
                ctypes.c_void_p(ids_ptr),
                ctypes.c_void_p(y_ptr),
                ctypes.c_void_p(sh),
            )
            abi_name = "fm_dec_gate"
        elif op.weights_off >= 0 and op.sum_out_off >= 0 and self._down_sum_fn is not None:
            rc = self._down_sum_fn(
                op.routes,
                op.cfg,
                ctypes.c_void_p(x_ptr),
                ctypes.c_void_p(w0_ptr),
                ctypes.c_void_p(ids_ptr),
                ctypes.c_void_p(ws.ptr + op.weights_off),
                ctypes.c_void_p(ws.ptr + op.sum_out_off),
                ctypes.c_void_p(sh),
            )
            abi_name = "fm_dec_down_sum"
        else:
            rc = self._down_fn(
                op.routes,
                op.cfg,
                ctypes.c_void_p(x_ptr),
                ctypes.c_void_p(w0_ptr),
                ctypes.c_void_p(ids_ptr),
                ctypes.c_void_p(y_ptr),
                ctypes.c_void_p(sh),
            )
            abi_name = "fm_dec_down"
        if rc != 0:
            raise RuntimeError(
                f"MR100 {abi_name} failed (entry={eid}, layer={op.layer_id}, routes={op.routes}, cfg={op.cfg}, rc={rc})"
            )
        self.stats.launched += 1
        self.stats.launched_by_entry[eid] = self.stats.launched_by_entry.get(eid, 0) + 1
        if capturing:
            self.stats.captured += 1
            self.stats.captured_by_entry[eid] = self.stats.captured_by_entry.get(eid, 0) + 1
        return True

    def uninstall(self) -> None:
        self._uninstalled = True
        _common.unlink_peers_from_runtime(self._rt_ref(), self._peers, _EXPECTED_KERNEL_COUNT)
        self._peers.clear()
        self._static.clear()


def _prepare_moe_adapter(
    runtime,
    specs,
    arguments,
    *,
    device,
    lib_tuple,
    selected: Mapping[int, int],
    stats: MoeStats,
    skip_dispatch: bool = False,
    fuse_routed_sum: bool = False,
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
    use_fuse = bool(fuse_routed_sum and len(lib_tuple) > 3 and lib_tuple[3] is not None)
    plan, reason = _validate_and_plan(
        runtime,
        specs,
        arguments,
        torch,
        dev,
        selected,
        skip_dispatch=skip_dispatch,
        fuse_routed_sum=use_fuse,
    )
    if plan is None:
        stats.prepare_skips += 1
        stats.skip_reason = reason or "contract_validation_failed"
        return None
    stats.skip_reason = None
    return _MoeAdapter(runtime, torch, dev, lib_tuple, stats, plan)


@contextmanager
def install_moe(lib_path: str | PathLike[str], configs: dict[int, int]) -> Iterator[MoeStats]:
    """Temporarily hook selected MR-V100 decode MoE entries to `q4_decmoe.cu`.

    Args:
        lib_path: Path to compiled shared library exporting `fm_dec_gate` and `fm_dec_down`.
        configs: Mapping `entry_id -> cfg` for any subset of
            `{44, 45, 53, 54, 139, 140, 148, 149}` with `cfg` in `{0..5}`.
            Only entries present in `configs` are hooked.

    Yields:
        `MoeStats` with live `enabled` toggle, registration/launch/capture/fallback
        counters, per-entry breakdowns, and prepare/fallback diagnostics.
    """
    selected = _normalize_configs(configs)
    resolved = Path(lib_path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"MR100 decode MoE native library not found: {resolved}")
    lib_tuple = _load_library(resolved)
    stats = MoeStats(
        configs=dict(selected),
        enabled=True,
        registered_by_entry={eid: 0 for eid in selected},
        launched_by_entry={eid: 0 for eid in selected},
        captured_by_entry={eid: 0 for eid in selected},
        fallbacks_by_entry={eid: 0 for eid in selected},
    )
    if not selected:
        yield stats
        return

    refs: list[weakref.ref[_MoeAdapter]] = []
    from flagmega.runtime.backends.triton import runtime as triton_rt

    prev_prepare = triton_rt.prepare_native_prefill
    active = True

    def _hooked_prepare(runtime, specs, arguments, *, device):
        base = prev_prepare(runtime, specs, arguments, device=device)
        if not active:
            return base
        moe = _prepare_moe_adapter(
            runtime,
            specs,
            arguments,
            device=device,
            lib_tuple=lib_tuple,
            selected=selected,
            stats=stats,
        )
        if moe is None:
            return base
        refs.append(weakref.ref(moe))
        return moe if base is None else _CompositeAdapter(base, moe)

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
