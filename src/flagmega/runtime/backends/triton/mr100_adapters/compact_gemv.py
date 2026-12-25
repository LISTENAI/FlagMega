# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""MR-V100 lossless compact w8a16_g128 decode GEMV adapter (D2).

Replaces the 80 native w8a16_g128 dense attention/GDN decode projections
(#13, #21, #103, #116) with 49.2%-smaller lossless compact weights + 2-op
ivcore11 expand2, preserving exact W8A16 dequantized weights.

Every single one of the 1,258,291,200 compact weights is bit-verified on GPU
against the live `rdata` buffer at prepare time before any launch is wrapped.
"""

from __future__ import annotations

import ctypes
import json
import weakref
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from flagmega.io.file_integrity import hash_file
from flagmega.runtime.backends.triton.mr100_adapters.bindings import ARTIFACT_SHA256, DECODE_HASH
from flagmega.runtime.backends.triton.mr100_adapters.sequence import NativeSequencePeer, SequenceKind

from . import common as _common

__all__ = ("CompactGemvStats", "COMPACT_ENTRY_IDS")

COMPACT_ENTRY_IDS: frozenset[int] = frozenset({13, 21, 103, 116})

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

_QSA_OFFSET_BASE = 120
_QSA_OFFSET_STEP = 3
_QSA_RDATA_BASE = 2680345856
_QSA_RDATA_STRIDE = 2151126784

# Workspace input/output offsets matching gemv61.py
_ENTRY_WS_META: dict[int, tuple[str, int, int, int, int, int]] = {
    # eid: (kind, K, N, rdata_const, ws_x_bytes, ws_out_bytes)
    13: ("linear", 2048, 12288, 478422016, 128 * 2, 2176 * 2),
    21: ("linear", 4096, 2048, 453256192, 22912 * 2, 16384 * 2),
    103: ("qsa", 2048, 8192, 452993024, 3072 * 2, 278656 * 2),
    116: ("qsa", 4096, 2048, 490741760, 4096 * 2, 12288 * 2),
}


@dataclass
class CompactGemvStats:
    """Diagnostic counters for D2 lossless compact w8a16_g128 decode GEMVs."""

    enabled: bool = True
    verified_matrices: int = 0
    registered: int = 0
    launched: int = 0
    captured: int = 0
    fallbacks: int = 0
    disabled_fallbacks: int = 0
    prepare_skips: int = 0
    skip_reason: str | None = None
    last_fallback_reason: str | None = None


@dataclass(frozen=True)
class _CompactOp:
    entry_id: int
    K: int
    N: int
    cfg: int
    ws_x_off: int
    ws_out_off: int
    q_off: int
    s_off: int
    rdata_off: int


def _load_and_validate_compact_meta(meta_path: Path, bin_path: Path) -> dict[str, object]:
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing compact_w8a16 metadata: {meta_path}")
    if not bin_path.is_file():
        raise FileNotFoundError(f"Missing compact_w8a16 binary: {bin_path}")
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid compact_w8a16 metadata JSON at {meta_path}: {exc}") from exc
    if not isinstance(meta, dict) or meta.get("schema") != "flagmega_mr100_compact_w8a16_v1":
        raise ValueError(f"Unsupported compact_w8a16 schema: {meta.get('schema') if isinstance(meta, dict) else None}")
    expected_bytes = meta.get("total_bytes")
    actual_bytes = bin_path.stat().st_size
    if not isinstance(expected_bytes, int) or isinstance(expected_bytes, bool) or expected_bytes != actual_bytes:
        raise ValueError(
            f"compact_w8a16.bin size mismatch for {bin_path}: expected {expected_bytes} bytes, got {actual_bytes}"
        )
    expected_sha = meta.get("bin_sha256")
    if not isinstance(expected_sha, str) or len(expected_sha) != 64:
        raise ValueError(f"Invalid bin_sha256 in {meta_path}: {expected_sha!r}")
    actual_sha = hash_file(bin_path)
    if actual_sha != expected_sha:
        raise ValueError(
            f"compact_w8a16.bin SHA-256 mismatch for {bin_path}: expected {expected_sha}, got {actual_sha}"
        )
    if meta.get("artifact_sha256") != ARTIFACT_SHA256:
        raise ValueError("compact_w8a16 artifact_sha256 mismatch")
    if meta.get("quantization") != "w8a16_g128":
        raise ValueError("Invalid compact projection quantization")
    return meta


def _validate_compact_layout(meta: Mapping[str, object]) -> None:
    """Validate every packed range before passing any offsets to native code."""
    expected = {
        (eid, lid) for eid, (kind, *_) in _ENTRY_WS_META.items()
        for lid in range(30 if kind == "linear" else 10)
    }
    entries = meta.get("entries")
    if not isinstance(entries, list) or len(entries) != len(expected) or meta.get("num_entries") != len(expected):
        raise ValueError("Incomplete compact projection table")
    cursor = 0
    for entry in entries:
        if not isinstance(entry, dict) or not all(
            _is_int(entry.get(field)) for field in (
                "entry_id", "layer_id", "K", "N", "q_off", "s_off", "q_nbytes", "s_nbytes", "rdata_off"
            )
        ):
            raise ValueError("Invalid compact projection entry")
        key = entry["entry_id"], entry["layer_id"]
        if key not in expected:
            raise ValueError("Unexpected or duplicate compact projection")
        expected.remove(key)
        _, k, n, *_ = _ENTRY_WS_META[key[0]]
        if (entry["K"], entry["N"]) != (k, n):
            raise ValueError("Invalid compact projection dimensions")
        for prefix, size in (("q", k * n), ("s", k * n // 128 * 2)):
            if entry[f"{prefix}_off"] != cursor or entry[f"{prefix}_nbytes"] != size:
                raise ValueError("Invalid compact projection range")
            cursor = (cursor + size + 255) & ~255
    if cursor != meta["total_bytes"]:
        raise ValueError("Invalid compact image extent")


def _load_library(lib_path: Path, meta_path: Path, bin_path: Path):
    meta = _load_and_validate_compact_meta(meta_path, bin_path)
    _validate_compact_layout(meta)
    cdll = ctypes.CDLL(str(lib_path))
    p_gemv = cdll.q4_compact_gemv
    p_gemv.argtypes = (
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
    )
    p_gemv.restype = ctypes.c_int

    p_verify = cdll.q4_compact_verify
    p_verify.argtypes = (
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    )
    p_verify.restype = ctypes.c_int

    return cdll, p_gemv, p_verify, meta, bin_path


def _plan_compact_ops(
    specs, vals: Sequence[int], meta: Mapping[str, object], cfgs: Mapping[int, int]
) -> tuple[dict[int, _CompactOp] | None, str | None]:
    entry_map = {(int(e["entry_id"]), int(e["layer_id"])): e for e in meta["entries"]}
    sym_to_eid = {f"flagmega_main_program_{eid}": eid for eid in COMPACT_ENTRY_IDS}
    ops: dict[int, _CompactOp] = {}
    for idx, spec in enumerate(specs):
        if not isinstance(spec, Mapping):
            continue
        eid = sym_to_eid.get(spec.get("entry_symbol"))
        if eid is None:
            continue
        kind, k_dim, n_dim, rd_const, ws_x_rel, ws_out_rel = _ENTRY_WS_META[eid]
        bnds = spec.get("argument_bindings")
        if kind == "linear":
            if not isinstance(bnds, Sequence) or len(bnds) != 7:
                return None, f"invalid_spec_{eid}"
            lid, coff = int(bnds[2]["value"]), int(bnds[6]["value"])
            ws_off, rd_off = int(vals[coff + 3]), int(vals[coff + 1]) + rd_const
        else:
            if not isinstance(bnds, Sequence) or len(bnds) != 17:
                return None, f"invalid_spec_{eid}"
            lid, coff = int(bnds[5]["value"]), int(bnds[16]["value"])
            ws_off = int(vals[coff + 2])
            rd_off = _QSA_RDATA_BASE + lid * _QSA_RDATA_STRIDE + rd_const
        me = entry_map.get((eid, lid))
        if me is None or int(me["rdata_off"]) != rd_off or int(me["K"]) != k_dim or int(me["N"]) != n_dim:
            return None, f"compact_meta_mismatch_{eid}_{lid}"
        ops[idx] = _CompactOp(
            entry_id=eid,
            K=k_dim,
            N=n_dim,
            cfg=int(cfgs.get(eid, 1)),
            ws_x_off=ws_off + ws_x_rel,
            ws_out_off=ws_off + ws_out_rel,
            q_off=int(me["q_off"]),
            s_off=int(me["s_off"]),
            rdata_off=rd_off,
        )
    return ops, None


def _validate_and_plan(runtime, specs, arguments, torch, dev, meta, cfgs: Mapping[int, int]):
    cg, err = _common.validate_runtime_header(
        runtime, specs, torch, dev, expected_kernels=_EXPECTED_KERNEL_COUNT, expected_hash=_EXPECTED_SEMANTIC_HASH
    )
    if cg is None:
        return None, err
    if meta.get("semantic_hash") != _EXPECTED_SEMANTIC_HASH:
        return None, "compact_meta_semantic_hash_mismatch"
    ir_hash = getattr(getattr(runtime, "ir_module", None), "semantic_hash", None)
    if ir_hash is not None and ir_hash != _EXPECTED_SEMANTIC_HASH:
        return None, "manifest_mismatch"
    tables = cg.get("function_offset_tables")
    if not isinstance(tables, Sequence) or not tables or not isinstance(tables[0], Mapping):
        return None, "invalid_offset_table"
    vals = tables[0].get("values")
    if not isinstance(vals, Sequence) or len(vals) < _QSA_OFFSET_BASE + 10 * _QSA_OFFSET_STEP:
        return None, "invalid_offset_table_entries"
    raw_dyn = cg.get("dynamic_argument_indices")
    if not isinstance(raw_dyn, Sequence) or len(set(raw_dyn)) != len(raw_dyn):
        return None, "invalid_dynamic_indices"
    root_dyn = tuple(raw_dyn)
    dyn_pos = {r: p for p, r in enumerate(root_dyn)}
    ops, err = _plan_compact_ops(specs, vals, meta, cfgs)
    if ops is None:
        return None, err
    if len(ops) != 80 or len(arguments) < _EXPECTED_SIG_LEN:
        return None, f"incomplete_compact_coverage:{len(ops)}"
    ws_buf = _extract_cuda_buffer(arguments[_WS_ROOT], torch, dev)
    rd_buf = _extract_cuda_buffer(arguments[_RDATA_ROOT], torch, dev)
    off_buf = _extract_cuda_buffer(arguments[_OFFSETS_ROOT], torch, dev)
    if None in (ws_buf, rd_buf, off_buf) or not _check_offsets(off_buf, len(vals)):
        return None, "invalid_root_buffers"
    for op in ops.values():
        if not _in_bounds(op.ws_x_off, op.K * 2, ws_buf.nbytes, 16):
            return None, "ws_x_oob"
        if not _in_bounds(op.ws_out_off, op.N * 2, ws_buf.nbytes, 16):
            return None, "ws_out_oob"
        if not _in_bounds(op.rdata_off, op.K * op.N * 2, rd_buf.nbytes, 16):
            return None, "rdata_oob"
    static_bufs = {} if _WS_ROOT in dyn_pos else {_WS_ROOT: ws_buf}
    return (len(root_dyn), dyn_pos, static_bufs, ops, rd_buf), None


class _CompactLaunchPeer(NativeSequencePeer):
    sequence_kind = SequenceKind.COMPACT

    @property
    def compact_address(self):
        return self._adapter._blob_ptr

    def __init__(self, wrapped: object, adapter: _CompactGemvAdapter, op: _CompactOp) -> None:
        self._wrapped, self._adapter, self._op = wrapped, adapter, op

    def __getattr__(self, name: str):
        return getattr(self._wrapped, name)

    def launch(self, *args, stream=None, **kwargs) -> None:
        if not self._adapter.try_launch(self._op, args, stream, kwargs):
            self._wrapped.launch(*args, stream=stream, **kwargs)


class _CompactGemvAdapter:
    def __init__(self, runtime, torch, dev, lib_tuple, blob_gpu, stats: CompactGemvStats, plan) -> None:
        self._rt_ref = weakref.ref(runtime)
        self._torch, self._dev = torch, dev
        self._cdll, self._p_gemv, self._p_verify, self._meta, _ = lib_tuple
        self._blob_gpu = blob_gpu
        self._blob_ptr = int(blob_gpu.data_ptr())
        self.stats = stats
        self._arity, self._dyn_pos, self._static, self._ops, _ = plan
        self._uninstalled = False
        self._peers: dict[int, _CompactLaunchPeer] = {}

    def wrap(self, index: int, program: object) -> object:
        op = self._ops.get(index)
        if op is None:
            return program
        peer = _CompactLaunchPeer(program, self, op)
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

    def try_launch(self, op: _CompactOp, args: tuple[object, ...], stream, kwargs: dict[str, object]) -> bool:
        if self._uninstalled:
            return False
        if not self.stats.enabled:
            return self._fb("disabled", disabled=True)
        if len(args) != self._arity:
            return self._fb("unexpected_call_shape")
        if kwargs and set(kwargs) != {"grid"}:
            return self._fb("unexpected_call_shape")
        if int(self._torch.cuda.current_device()) != int(self._dev.index):
            return self._fb("device_mismatch")
        cur_sh = int(self._torch.cuda.current_stream(self._dev).cuda_stream)
        capturing = bool(self._torch.cuda.is_current_stream_capturing())
        if stream is None:
            sh = cur_sh
        else:
            sh = _resolve_stream(self._torch, self._dev, stream)
            if sh is None:
                return self._fb("invalid_stream")
            if capturing and sh != cur_sh:
                return self._fb("capture_stream_mismatch")
        if sh < 0:
            return self._fb("invalid_stream")
        ws = self._buf(_WS_ROOT, args)
        if ws is None:
            return self._fb("invalid_workspace")

        rc = self._p_gemv(
            op.K,
            op.N,
            ctypes.c_void_p(ws.ptr + op.ws_x_off),
            ctypes.c_void_p(self._blob_ptr + op.q_off),
            ctypes.c_void_p(self._blob_ptr + op.s_off),
            ctypes.c_void_p(ws.ptr + op.ws_out_off),
            ctypes.c_void_p(sh),
            op.cfg,
        )
        if rc != 0:
            raise RuntimeError(f"MR100 q4_compact_gemv failed (entry={op.entry_id}, rc={rc})")
        self.stats.launched += 1
        if capturing:
            self.stats.captured += 1
        return True

    def uninstall(self) -> None:
        self._uninstalled = True
        _common.unlink_peers_from_runtime(self._rt_ref(), self._peers, _EXPECTED_KERNEL_COUNT)
        self._peers.clear()
        self._static.clear()
        self._blob_gpu = None


def _prepare_compact_gemv_adapter(
    runtime,
    specs,
    arguments,
    *,
    device,
    lib_tuple,
    cfgs: Mapping[int, int],
    blob_cache: list[object],
    stats: CompactGemvStats,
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

    _, _, p_verify, meta, bin_path = lib_tuple
    plan, reason = _validate_and_plan(runtime, specs, arguments, torch, dev, meta, cfgs)
    if plan is None:
        stats.prepare_skips += 1
        stats.skip_reason = reason or "contract_validation_failed"
        return None

    # Upload compact blob once to GPU and bit-verify all 80 matrices against live rdata!
    if not blob_cache:
        raw = bin_path.read_bytes()
        if len(raw) != int(meta["total_bytes"]):
            stats.prepare_skips += 1
            stats.skip_reason = "compact_blob_size_mismatch"
            return None
        blob_gpu = torch.frombuffer(bytearray(raw), dtype=torch.uint8).to(dev)
        blob_cache.append(blob_gpu)
    blob_gpu = blob_cache[0]

    rd_buf = plan[4]
    ops = plan[3]
    mm = torch.zeros(1, device=dev, dtype=torch.int32)
    sh = int(torch.cuda.current_stream(dev).cuda_stream)
    blob_ptr = int(blob_gpu.data_ptr())
    for op in ops.values():
        rc = p_verify(
            op.K,
            op.N,
            ctypes.c_void_p(rd_buf.ptr + op.rdata_off),
            ctypes.c_void_p(blob_ptr + op.q_off),
            ctypes.c_void_p(blob_ptr + op.s_off),
            ctypes.c_void_p(int(mm.data_ptr())),
            ctypes.c_void_p(sh),
        )
        if rc != 0:
            stats.prepare_skips += 1
            stats.skip_reason = f"compact_verify_launch_rc_{rc}"
            return None
    torch.cuda.synchronize(dev)
    if int(mm.item()) != 0:
        stats.prepare_skips += 1
        stats.skip_reason = f"compact_verify_mismatches_{int(mm.item())}"
        return None

    stats.verified_matrices = len(ops)
    stats.skip_reason = None
    return _CompactGemvAdapter(runtime, torch, dev, lib_tuple, blob_gpu, stats, plan)
