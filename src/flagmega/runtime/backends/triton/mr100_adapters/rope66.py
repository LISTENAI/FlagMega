# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Standalone MR-V100 real-model QSA prefill RoPE (entries #117/#122/#130) diagnostic hook."""

from __future__ import annotations

import ctypes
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

_CudaBuffer = _common._CudaBuffer
_CompositeAdapter = _common._CompositeAdapter
_as_int_scalar = _common._as_int_scalar
_extract_cuda_buffer = _common._extract_cuda_buffer
_in_bounds = _common._in_bounds
_is_int = _common._is_int
_resolve_device = _common._resolve_device
_resolve_stream = _common._resolve_stream
_read_shape = _common._read_shape

_QSA_LAYERS = _common._QSA_NUM_LAYERS  # 10 (model layers 3, 7, ..., 39)
_EXPECTED_OP_COUNT = 3 * _QSA_LAYERS  # 30 calls per 2048-token prefill chunk
_EXPECTED_GRID = (1, 1, 1)

_QSA_CALL_OFFSET_BASE = _common._CALL_OFFSET_BASE  # 150
_QSA_CALL_OFFSET_STEP = _common._CALL_OFFSET_STEP  # 2
_QSA_WS_BASE_OFF = _common._WS_BASE_OFF  # 49408

_ROTARY_DIM = 64
_BF16_BYTES = 2
_FP32_BYTES = 4
_BF16_ALIGN = 2
_FP32_ALIGN = 4
_UINT64_MAX = (1 << 64) - 1

# Shared [tokens, 64] FP32 cos/sin tables live at absolute byte offsets in
# _flagmega_call_pool_workspace (root arg 19), NOT relative to _QSA_WS_BASE_OFF:
#   cos_off(T) = 180480 + T * 152320 -> 312,131,840 bytes at T = 2048
#   sin_off(T) = 180480 + T * 152064 -> 311,607,552 bytes at T = 2048
_POOL_FREQ_BASE_OFF = 180480
_COS_TOKEN_STRIDE_BYTES = 152320
_SIN_TOKEN_STRIDE_BYTES = 152064
_COS_OFF_2048 = _POOL_FREQ_BASE_OFF + _PREFILL_TOKENS * _COS_TOKEN_STRIDE_BYTES
_SIN_OFF_2048 = _POOL_FREQ_BASE_OFF + _PREFILL_TOKENS * _SIN_TOKEN_STRIDE_BYTES
_FREQ_BYTES_2048 = _PREFILL_TOKENS * _ROTARY_DIM * _FP32_BYTES  # 524,288 bytes

_WS_ROOT = _common._WS_ROOT  # 19
_TOKENS_ROOT = _common._TOKENS_ROOT  # 22

_EXPECTED_SIG_NAMES = _common._QSA_EXPECTED_SIG_NAMES
_QSA_POINTER_BINDINGS = _common._QSA_POINTER_BINDINGS
_QSA_ARG_BINDINGS = _common._QSA_ARG_BINDINGS
_QSA_BOUND_ARG_SOURCES = _common._QSA_BOUND_ARG_SOURCES


@dataclass(frozen=True)
class _EntrySpec:
    entry_id: int
    expected_call: str
    num_heads: int
    head_dim: int
    src_inner_rel: int
    dst_inner_rel: int
    data_bytes: int


# Inner workspace starts at _QSA_WS_BASE_OFF = 49,408 bytes in _flagmega_call_pool_workspace.
# For each entry, absolute byte offset = _QSA_WS_BASE_OFF + inner_rel:
#   #117 ([2048,  4, 128] BF16, 2,097,152 B):
#     src = 49408 + (65536 + 2048 *   128) * 2 =    704,768 ..  2,801,920
#     dst = 49408 + (65536 + 2048 *  6272) * 2 = 25,870,592 .. 27,967,744
#   #122 ([2048,  2, 256] BF16, 2,097,152 B):
#     src = 49408 + (65536 + 2048 *  4736) * 2 = 19,579,136 .. 21,676,288
#     dst = 49408 + (65536 + 2048 *  4224) * 2 = 17,481,984 .. 19,579,136 (adjacent, non-overlapping)
#   #130 ([2048, 16, 256] BF16, 16,777,216 B):
#     src = 49408 + (65536 + 2048 *  8576) * 2 = 35,307,776 .. 52,084,992
#     dst = 49408 + (65536 + 2048 * 16384) * 2 = 67,289,344 .. 84,066,560
_ENTRY_SPECS: dict[str, _EntrySpec] = {
    "flagmega_main_program_117": _EntrySpec(
        entry_id=117,
        expected_call="n217",
        num_heads=4,
        head_dim=128,
        src_inner_rel=(65536 + _PREFILL_TOKENS * 128) * _BF16_BYTES,
        dst_inner_rel=(65536 + _PREFILL_TOKENS * 6272) * _BF16_BYTES,
        data_bytes=_PREFILL_TOKENS * 4 * 128 * _BF16_BYTES,
    ),
    "flagmega_main_program_122": _EntrySpec(
        entry_id=122,
        expected_call="n232",
        num_heads=2,
        head_dim=256,
        src_inner_rel=(65536 + _PREFILL_TOKENS * 4736) * _BF16_BYTES,
        dst_inner_rel=(65536 + _PREFILL_TOKENS * 4224) * _BF16_BYTES,
        data_bytes=_PREFILL_TOKENS * 2 * 256 * _BF16_BYTES,
    ),
    "flagmega_main_program_130": _EntrySpec(
        entry_id=130,
        expected_call="n225",
        num_heads=16,
        head_dim=256,
        src_inner_rel=(65536 + _PREFILL_TOKENS * 8576) * _BF16_BYTES,
        dst_inner_rel=(65536 + _PREFILL_TOKENS * 16384) * _BF16_BYTES,
        data_bytes=_PREFILL_TOKENS * 16 * 256 * _BF16_BYTES,
    ),
}


def _default_by_entry() -> dict[str, dict[str, int]]:
    return {sym: {"registered": 0, "launched": 0, "fallbacks": 0} for sym in _ENTRY_SPECS}


@dataclass
class RopeStats:
    """Diagnostic counters and live toggle (`enabled`) for QSA prefill RoPE (#117/#122/#130)."""

    enabled: bool = True
    registered: int = 0
    launched: int = 0
    fallbacks: int = 0
    disabled_fallbacks: int = 0
    prepare_skips: int = 0
    skip_reason: str | None = None
    last_fallback_reason: str | None = None
    reasons: dict[str, int] = field(default_factory=dict)
    by_entry: dict[str, dict[str, int]] = field(default_factory=_default_by_entry)


@dataclass(frozen=True)
class _RopeOp:
    entry_symbol: str
    entry_id: int
    layer_id: int
    call_offsets: int
    src_off: int
    dst_off: int
    data_bytes: int


def _load_library(path: Path):
    cdll = ctypes.CDLL(str(path))
    fn = cdll.fm_rope
    fn.argtypes = (
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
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


def _check_ws(
    b: _CudaBuffer,
    raw: object,
    src_off: int,
    dst_off: int,
    data_bytes: int,
) -> bool:
    if (
        b.dtype not in _RAW_POOL_DTYPES
        or (b.ptr + src_off) % _BF16_ALIGN != 0
        or (b.ptr + dst_off) % _BF16_ALIGN != 0
        or (b.ptr + _COS_OFF_2048) % _FP32_ALIGN != 0
        or (b.ptr + _SIN_OFF_2048) % _FP32_ALIGN != 0
    ):
        return False
    shape = _read_shape(raw)
    if shape is not None and len(shape) == 0:
        return False
    return (
        _in_bounds(src_off, data_bytes, b.nbytes, _BF16_ALIGN)
        and _in_bounds(dst_off, data_bytes, b.nbytes, _BF16_ALIGN)
        and _in_bounds(_COS_OFF_2048, _FREQ_BYTES_2048, b.nbytes, _FP32_ALIGN)
        and _in_bounds(_SIN_OFF_2048, _FREQ_BYTES_2048, b.nbytes, _FP32_ALIGN)
        and not _range_wraps(b.ptr + src_off, data_bytes)
        and not _range_wraps(b.ptr + dst_off, data_bytes)
        and not _range_wraps(b.ptr + _COS_OFF_2048, _FREQ_BYTES_2048)
        and not _range_wraps(b.ptr + _SIN_OFF_2048, _FREQ_BYTES_2048)
        and not _ranges_overlap(dst_off, data_bytes, src_off, data_bytes)
        and not _ranges_overlap(dst_off, data_bytes, _COS_OFF_2048, _FREQ_BYTES_2048)
        and not _ranges_overlap(dst_off, data_bytes, _SIN_OFF_2048, _FREQ_BYTES_2048)
    )


def _is_fixed_one(expr: object) -> bool:
    if _is_int(expr):
        return expr == 1
    if isinstance(expr, Mapping):
        val = expr.get("value")
        return expr.get("kind") == "fixed" and _is_int(val) and val == 1
    return False


def _valid_dynamic_grid(dgrid: object) -> bool:
    if dgrid is None:
        return True
    if not isinstance(dgrid, Sequence) or isinstance(dgrid, (str, bytes)) or len(dgrid) != 3:
        return False
    return all(_is_fixed_one(dim) for dim in dgrid)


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


def _check_rope_metadata(runtime, specs, torch, dev):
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
        return None, err
    if (
        cg.get("distributed_device_dptr", False)
        or cg.get("device_context_abi") is not None
        or cg.get("device_window_storage") is not None
    ):
        return None, "incompatible_device_context"
    rb = getattr(runtime, "runtime_binding", None)
    sig = cg.get("signature_arguments") or (rb.get("signature") if isinstance(rb, Mapping) else None)
    if sig is not None and (
        not isinstance(sig, Sequence)
        or isinstance(sig, (str, bytes))
        or len(sig) <= _TOKENS_ROOT
        or any(sig[i] != n for i, n in _EXPECTED_SIG_NAMES.items())
    ):
        return None, "signature_mismatch"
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
        return None, "invalid_program_source"
    return cg, None


def _plan_rope_ops(specs, cg, expected_sdyn):
    ops: dict[int, _RopeOp] = {}
    seen: dict[str, set[int]] = {sym: set() for sym in _ENTRY_SPECS}
    for idx, spec in enumerate(specs):
        if not isinstance(spec, Mapping):
            continue
        sym = spec.get("entry_symbol")
        entry = _ENTRY_SPECS.get(sym) if isinstance(sym, str) else None
        if entry is None:
            continue
        grid, calls = spec.get("grid"), spec.get("calls")
        bnds, sdyn = spec.get("argument_bindings"), spec.get("dynamic_argument_indices")
        if (
            spec.get("requires_grid_wide_sync", False)
            or spec.get("program_kind", "ordinary") != "ordinary"
            or spec.get("invocation_kind", "program") != "program"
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
            or len(bnds) != 18
            or not all(isinstance(b, Mapping) for b in bnds)
            or not isinstance(sdyn, Sequence)
            or isinstance(sdyn, (str, bytes))
            or not all(_is_int(i) for i in sdyn)
        ):
            return None, seen, f"invalid_{sym}_spec"
        if not _valid_bindings(bnds, _QSA_POINTER_BINDINGS, _QSA_ARG_BINDINGS):
            return None, seen, f"invalid_{sym}_bindings"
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
            return None, seen, f"invalid_{sym}_immediates"
        if len(sdyn) != len(set(sdyn)) or set(sdyn) != expected_sdyn or lid in seen[sym]:
            return None, seen, f"invalid_{sym}_layer_or_dynamic"
        seen[sym].add(lid)
        src_off = _QSA_WS_BASE_OFF + entry.src_inner_rel
        dst_off = _QSA_WS_BASE_OFF + entry.dst_inner_rel
        if (
            _ranges_overlap(dst_off, entry.data_bytes, src_off, entry.data_bytes)
            or _ranges_overlap(dst_off, entry.data_bytes, _COS_OFF_2048, _FREQ_BYTES_2048)
            or _ranges_overlap(dst_off, entry.data_bytes, _SIN_OFF_2048, _FREQ_BYTES_2048)
        ):
            return None, seen, "overlapping_rope_plan"
        ops[idx] = _RopeOp(sym, entry.entry_id, lid, coff, src_off, dst_off, entry.data_bytes)
    return ops, seen, None


def _validate_and_plan(runtime, specs, arguments, torch, dev):
    cg, err = _check_rope_metadata(runtime, specs, torch, dev)
    if cg is None:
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
    expected_sdyn = {p for p, s in _QSA_BOUND_ARG_SOURCES if s in dyn_pos}
    ops, seen, err = _plan_rope_ops(specs, cg, expected_sdyn)
    if err is not None or ops is None:
        return None, err
    if (
        len(ops) != _EXPECTED_OP_COUNT
        or len(arguments) <= _TOKENS_ROOT
        or any(seen[sym] != set(range(_QSA_LAYERS)) for sym in _ENTRY_SPECS)
    ):
        return None, "incomplete_layer_coverage"
    ws_raw = arguments[_WS_ROOT]
    ws_buf = _extract_cuda_buffer(ws_raw, torch, dev)
    if ws_buf is None:
        return None, f"invalid_root_buffer_{_WS_ROOT}"
    if not all(_check_ws(ws_buf, ws_raw, op.src_off, op.dst_off, op.data_bytes) for op in ops.values()):
        return None, f"root_bounds_failed_{_WS_ROOT}"
    static_bufs: dict[int, _CudaBuffer] = {} if _WS_ROOT in dyn_pos else {_WS_ROOT: ws_buf}
    return (len(root_dyn), dyn_pos, static_bufs, ops), None


class _RopeLaunchPeer:
    def __init__(self, wrapped: object, adapter: _RopeAdapter, op: _RopeOp) -> None:
        self._wrapped, self._adapter, self._op = wrapped, adapter, op

    def __getattr__(self, name: str):
        return getattr(self._wrapped, name)

    def launch(self, *args, stream=None, **kwargs) -> None:
        if not self._adapter.try_launch(self._op, args, stream, kwargs):
            self._wrapped.launch(*args, stream=stream, **kwargs)


class _RopeAdapter:
    def __init__(self, runtime, torch, dev, lib_tuple, stats: RopeStats, plan) -> None:
        self._rt_ref = weakref.ref(runtime)
        self._torch, self._dev, self._cdll, self._fn, self.stats = torch, dev, lib_tuple[0], lib_tuple[1], stats
        self._arity, self._dyn_pos, self._static, self._ops = plan
        self._bound_stream: int | None = None
        self._uninstalled = False
        self._peers: dict[int, _RopeLaunchPeer] = {}

    def wrap(self, index: int, program: object) -> object:
        op = self._ops.get(index)
        if op is None:
            return program
        peer = _RopeLaunchPeer(program, self, op)
        self._peers[index] = peer
        self.stats.registered += 1
        self.stats.by_entry[op.entry_symbol]["registered"] += 1
        return peer

    def _fb(self, op: _RopeOp, reason: str, *, disabled: bool = False) -> bool:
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

    def try_launch(self, op: _RopeOp, args: tuple[object, ...], stream, kwargs: dict[str, object]) -> bool:
        if self._uninstalled:
            return False
        if not self.stats.enabled:
            return self._fb(op, "disabled", disabled=True)
        if len(args) != self._arity:
            return self._fb(op, "unexpected_call_shape")
        if _as_int_scalar(args[self._dyn_pos[_TOKENS_ROOT]], self._torch) != _PREFILL_TOKENS:
            return self._fb(op, "non_2048_tokens")
        if kwargs:
            if set(kwargs) != {"grid"}:
                return self._fb(op, "unexpected_call_shape")
            grid = kwargs["grid"]
            if grid is not None and (
                not isinstance(grid, Sequence)
                or isinstance(grid, (str, bytes))
                or len(grid) != 3
                or not all(_is_int(v) for v in grid)
                or tuple(grid) != _EXPECTED_GRID
            ):
                return self._fb(op, "unexpected_grid")
        if int(self._torch.cuda.current_device()) != int(self._dev.index):
            return self._fb(op, "device_mismatch")
        if self._torch.cuda.is_current_stream_capturing():
            return self._fb(op, "stream_capturing")
        sh = _resolve_stream(self._torch, self._dev, stream)
        if sh is None:
            return self._fb(op, "invalid_stream")
        if self._bound_stream is None:
            self._bound_stream = sh
        elif sh != self._bound_stream:
            return self._fb(op, "stream_mismatch")
        ws, ws_raw = self._buf(_WS_ROOT, args)
        if ws is None or (
            _WS_ROOT in self._dyn_pos and not _check_ws(ws, ws_raw, op.src_off, op.dst_off, op.data_bytes)
        ):
            return self._fb(op, "invalid_workspace")
        src_ptr = ws.ptr + op.src_off
        cos_ptr = ws.ptr + _COS_OFF_2048
        sin_ptr = ws.ptr + _SIN_OFF_2048
        dst_ptr = ws.ptr + op.dst_off
        if (
            _ranges_overlap(dst_ptr, op.data_bytes, src_ptr, op.data_bytes)
            or _ranges_overlap(dst_ptr, op.data_bytes, cos_ptr, _FREQ_BYTES_2048)
            or _ranges_overlap(dst_ptr, op.data_bytes, sin_ptr, _FREQ_BYTES_2048)
        ):
            return self._fb(op, "overlapping_buffers")
        rc = self._fn(
            op.entry_id,
            _PREFILL_TOKENS,
            ctypes.c_void_p(src_ptr),
            ctypes.c_void_p(cos_ptr),
            ctypes.c_void_p(sin_ptr),
            ctypes.c_void_p(dst_ptr),
            ctypes.c_void_p(sh),
        )
        if rc != 0:
            raise RuntimeError(
                f"MR100 fm_rope failed (entry={op.entry_symbol}, entry_id={op.entry_id}, layer={op.layer_id}, rc={rc})"
            )
        self.stats.launched += 1
        self.stats.by_entry[op.entry_symbol]["launched"] += 1
        return True

    def uninstall(self) -> None:
        self._uninstalled = True
        _common.unlink_peers_from_runtime(self._rt_ref(), self._peers, _EXPECTED_KERNEL_COUNT)
        self._peers.clear()
        self._static.clear()


def _prepare_rope_adapter(runtime, specs, arguments, *, device, lib_tuple, stats: RopeStats):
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
    plan, reason = _validate_and_plan(runtime, specs, arguments, torch, dev)
    if plan is None:
        stats.prepare_skips += 1
        stats.skip_reason = reason or "contract_validation_failed"
        return None
    stats.skip_reason = None
    return _RopeAdapter(runtime, torch, dev, lib_tuple, stats, plan)


@contextmanager
def install_rope(lib_path: str | PathLike[str]) -> Iterator[RopeStats]:
    """Temporarily hook MR-V100 2048-token QSA prefill RoPE entries #117/#122/#130 to `fm_rope`."""
    resolved = Path(lib_path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"MR100 RoPE native library not found: {resolved}")
    lib_tuple = _load_library(resolved)
    stats = RopeStats(enabled=True)
    refs: list[weakref.ref[_RopeAdapter]] = []
    from flagmega.runtime.backends.triton import runtime as triton_rt

    prev_prepare = triton_rt.prepare_native_prefill

    def _hooked_prepare(runtime, specs, arguments, *, device):
        base = prev_prepare(runtime, specs, arguments, device=device)
        rope = _prepare_rope_adapter(runtime, specs, arguments, device=device, lib_tuple=lib_tuple, stats=stats)
        if rope is None:
            return base
        refs.append(weakref.ref(rope))
        return rope if base is None else _CompositeAdapter(base, rope)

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
