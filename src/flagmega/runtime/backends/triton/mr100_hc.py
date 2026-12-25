# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Opt-in MR-V100 native C++ HC decode binding (`q4_dhc_sigmoid_mix4`, `q4_dhc_mlp_prep`).

Binds the 6 proven decode B1 HC chains (30 Linear + 10 QSA layers = 120 chains, 600 kernels):
  - Linear: `lin_attn_mix` (#9-12), `lin_mlp_prep` (#29-34), `lin_mlp_mix` (#36-40)
  - QSA:    `qsa_attn_mix` (#85-88), `qsa_mlp_prep` (#124-129), `qsa_mlp_mix` (#131-135)
Composable with `mr100_qsa` via `CompositeNativeAdapter` through `mr100.native_prefill`.
"""

from __future__ import annotations

import ctypes
import math
import weakref
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path

from flagmega.runtime.backends.triton.mr100_adapters.bindings import CALLS
from flagmega.runtime.backends.triton.mr100_adapters.sequence import NativeSequencePeer, SequenceKind
from flagmega.runtime.entries.tensor_abi import _torch

from .mr100 import (
    _EXPECTED_SCHEMA,
    _check_bounds,
    _is_compatible_platform,
    _is_plain_int,
    _resolve_cuda_device,
)
from .mr100_qsa import (
    _BOUND_ARG_SOURCES as _QSA_BOUND_SOURCES,
)
from .mr100_qsa import (
    _EXPECTED_NUM_WARPS,
    _EXPECTED_SEMANTIC_HASH,
    _EXPECTED_SIG_LEN,
    _MIN_OFFSET_TABLE_LEN,
    _OFFSETS_ROOT,
    _RAW_POOL_DTYPES,
    _WRAPPER_ATTRS,
    _WS_ROOT,
    QSA_DECODE_KERNEL_COUNT,
    CompositeNativeAdapter,
    _bufs_overlap,
    _check_offsets,
    _check_runtime_mode_and_device,
    _CudaBuffer,
    _extract_cuda_buffer,
    _extract_dynamic_map,
    _extract_offset_values,
    _extract_site_immediates,
    _is_contiguous,
    _is_grid_match,
    _is_seq,
    _norm_dtype,
    _read_ptr,
    _read_shape,
    _resolve_stream,
    _symbol_source_valid,
    _valid_site_bindings,
    compose_native_adapters,
)
from .mr100_qsa import (
    _EXPECTED_SIG_NAMES as _QSA_EXPECTED_SIG_NAMES,
)

__all__ = (
    "CompositeNativeAdapter",
    "HC_CHAIN_IDS",
    "HC_CHAIN_KEYS",
    "HC_DECODE_KERNEL_COUNT",
    "HcDecodeLibrary",
    "NativeHcDecodeStats",
    "bind_hc_decode_library",
    "compose_native_adapters",
    "load_hc_decode_library",
    "prepare_native_hc_decode",
)

HC_DECODE_KERNEL_COUNT = QSA_DECODE_KERNEL_COUNT

_HC_G, _HC_D, _HC_HIDDEN_DOWN = 4, 2048, 256
_HC_GD = _HC_G * _HC_D
_BF16_GD_BYTES, _BF16_D_BYTES, _FP32_D_BYTES = _HC_GD * 2, _HC_D * 2, _HC_D * 4
_DOWN_BYTES, _SILU256_BYTES, _SCALE4_BYTES = (_HC_HIDDEN_DOWN + _HC_G) * 2, _HC_HIDDEN_DOWN * 2, _HC_G * 2

_NUM_LIN_LAYERS, _NUM_QSA_LAYERS, _LIN_OFF_STEP = 30, 10, 4
_U64_LIMIT = 1 << 64
_RDATA_ROOT = 18

# Verified absolute pool_rdata constant byte offsets for MR100 R39 decode.
_RDATA_MIX_SCALE_OFF = 254316672 * 4
_RDATA_SCALE256_OFF = 508633088 * 2
_RDATA_SCALE4_PRE_OFF = 11285276544 * 2
_RDATA_SCALE4_POST_OFF = 11285276672 * 2

_HC_EXPECTED_SIG_NAMES: dict[int, str] = {
    0: "input_ids",
    1: "gdn_state_0",
    2: "gdn_state_1",
    15: "logits",
    16: "next_token",
    **_QSA_EXPECTED_SIG_NAMES,
}
_LIN_PTR_BINDINGS = ((0, 1, "bfloat16"), (1, 2, "float32"))
_LIN_ARG_BINDINGS = ((3, _OFFSETS_ROOT), (4, _RDATA_ROOT), (5, _WS_ROOT))
_LIN_BOUND_SOURCES = tuple((pos, src) for pos, src, _ in _LIN_PTR_BINDINGS) + _LIN_ARG_BINDINGS
_DTYPE_ITEMSIZE: dict[str, int] = {
    "float32": 4,
    "bfloat16": 2,
    "int64": 8,
    "int32": 4,
    "uint8": 1,
    "int8": 1,
}


@dataclass(frozen=True)
class _ChainTemplate:
    kind: str
    chain_num: int
    family: str  # "linear" | "qsa"
    op_kind: str  # "sigmoid_mix4" | "mlp_prep"
    steps: tuple[tuple[str, str, tuple[int, int, int]], ...]
    ws_in0_local: int
    ws_out0_local: int
    ws_in1_local: int = -1
    ws_out1_local: int = -1


def _st(num: int, call: str, gx: int) -> tuple[str, str, tuple[int, int, int]]:
    return (f"flagmega_main_program_{num}", call, (gx, 1, 1))


_CHAIN_TEMPLATES: tuple[_ChainTemplate, ...] = (
    _ChainTemplate(
        "lin_attn_mix",
        1,
        "linear",
        "sigmoid_mix4",
        (
            _st(9, "n20.vectorized.compute", 32),
            _st(10, "n22.vectorized.compute", 32),
            _st(11, "n24", 16),
            _st(12, CALLS["LINEAR_ATTN_HC_MIXED_PROPAGATED_CAST"], 16),
        ),
        ws_in0_local=33536,
        ws_in1_local=0,
        ws_out0_local=256,
        ws_out1_local=-1,
    ),
    _ChainTemplate(
        "lin_mlp_prep",
        3,
        "linear",
        "mlp_prep",
        (
            _st(29, "n74", 1),
            _st(30, "n75.vectorized.pad0", 1),
            _st(31, "n75.vectorized.compute", 1),
            _st(32, "n78", 1),
            _st(33, "n113.vectorized.pack0", 64),
            _st(34, "n63.vectorized.compute", 1),
        ),
        ws_in0_local=16896,
        ws_out0_local=36864,
        ws_out1_local=16384,
    ),
    _ChainTemplate(
        "lin_mlp_mix",
        4,
        "linear",
        "sigmoid_mix4",
        (
            _st(36, "n64.vectorized.compute", 32),
            _st(37, "n66.vectorized.compute", 32),
            _st(38, "n68", 16),
            _st(39, "n71.vectorized.compute", 16),
            _st(40, CALLS["LINEAR_MLP_HC_MIXED"], 8),
        ),
        ws_in0_local=86016,
        ws_in1_local=0,
        ws_out0_local=0,
        ws_out1_local=4096,
    ),
    _ChainTemplate(
        "qsa_attn_mix",
        7,
        "qsa",
        "sigmoid_mix4",
        (
            _st(85, "n186.vectorized.compute", 32),
            _st(86, "n188.vectorized.compute", 32),
            _st(87, "n190", 16),
            _st(88, CALLS["QSA_ATTN_HC_MIXED_PROPAGATED_CAST"], 16),
        ),
        ws_in0_local=33024,
        ws_in1_local=0,
        ws_out0_local=6144,
        ws_out1_local=-1,
    ),
    _ChainTemplate(
        "qsa_mlp_prep",
        9,
        "qsa",
        "mlp_prep",
        (
            _st(124, "n276", 1),
            _st(125, "n277.vectorized.pad0", 1),
            _st(126, "n277.vectorized.compute", 1),
            _st(127, "n280", 1),
            _st(128, "n315.vectorized.pack0", 64),
            _st(129, "n265.vectorized.compute", 1),
        ),
        ws_in0_local=1280,
        ws_out0_local=17152,
        ws_out1_local=256,
    ),
    _ChainTemplate(
        "qsa_mlp_mix",
        10,
        "qsa",
        "sigmoid_mix4",
        (
            _st(131, "n266.vectorized.compute", 32),
            _st(132, "n268.vectorized.compute", 32),
            _st(133, "n270", 16),
            _st(134, "n273.vectorized.compute", 16),
            _st(135, CALLS["QSA_MLP_HC_MIXED"], 8),
        ),
        ws_in0_local=78336,
        ws_in1_local=768,
        ws_out0_local=512,
        ws_out1_local=4608,
    ),
)

HC_CHAIN_KEYS: tuple[str, ...] = tuple(t.kind for t in _CHAIN_TEMPLATES)
HC_CHAIN_IDS: dict[int, str] = {t.chain_num: t.kind for t in _CHAIN_TEMPLATES}
_HEAD_TO_TEMPLATE: dict[str, _ChainTemplate] = {t.steps[0][0]: t for t in _CHAIN_TEMPLATES}
# Match the captured R39 program sources before eliminating any original operations.
_HC_SOURCE_DIGESTS = {
    "flagmega_main_program_10": "2af0e63af50297bde7cb541279e093734488a831a4e02f2b81c0d1889999a67d",
    "flagmega_main_program_11": "a1d8e2158f445f7114abee8ecb0b465f47ee695e577a5d29e844e904ffe15a99",
    "flagmega_main_program_12": "fceee4462ba3ac2551610673067fd1ad446f85166c950696b56d548347e8eb2f",
    "flagmega_main_program_124": "f945e2c78667eb0bf35204c2d287a779dedc98f98cd540ca861a07b6be8f88c3",
    "flagmega_main_program_125": "90e0dfd9b97328d9d2b6a9b1950189129b6346bbd8392d0c5bb116a5da2122fa",
    "flagmega_main_program_126": "32ff228a8e5327845dc5a445401859445d6ed403daa716512026ef58cc7367ff",
    "flagmega_main_program_127": "6e28bf561c103f2ce37385f11202f99ba6ca2cd338c4294bcf52985086a09407",
    "flagmega_main_program_128": "5d3b584495cc286c5efa0704c073b3ea7b6da1e0d90eb961401e118b8a9b0f95",
    "flagmega_main_program_129": "36121e669d509fbb5bb36b9fa3630391881c420a78a97da827947f1268222e6e",
    "flagmega_main_program_131": "a4788207122cb1e3d9776043e42efaf0d05bae19d46871214cc609c25ec9c13e",
    "flagmega_main_program_132": "2adef083aeb5195beb67254fc88144c8442e2877d0479a72e69263a8ca1fa9c3",
    "flagmega_main_program_133": "c0ab069a83362469c516c740ecfd97b84cd8112a64b25cf50a97cec3e816bae2",
    "flagmega_main_program_134": "e1ec8fe17b5b4bf6a92d6483acb671b202c4cc4c4e2add1606a633d5cad60c0b",
    "flagmega_main_program_135": "0818493cafb03b03bfb3d3409ba518daf06e9fad3202b0b708bbe378586e1851",
    "flagmega_main_program_29": "30e04fd4e511a478183de13343c3d43cc7d76c23f4c30178edc75b410338be13",
    "flagmega_main_program_30": "55bd750093df985cbffb2070d7d16159aed519b1ccb1e1c2052b07cb6080fa7d",
    "flagmega_main_program_31": "cb14125de2deb3d293c44b5538661fc95551641cec3ea472a4eda6cec169c4ba",
    "flagmega_main_program_32": "0431665044232ab2d67ee2a7c9ae819c0ab2c7892ef069debd14563469e34fac",
    "flagmega_main_program_33": "dbb81cf83763b3b25c94c49ea9881cac3ba2ae4bea186fcbd78797299c3fa3e3",
    "flagmega_main_program_34": "3d2dc36a33eda294267269b9bfd862166c1e47a7950588c73219ec366be3d5cb",
    "flagmega_main_program_36": "e7a604d718c96f98c4f058849b35fbcc8d2026cc7375c807e3d8dc4e3a4dd457",
    "flagmega_main_program_37": "96734f7ecfbfe366e4f4541d180959ae630b1be09478f48853d69cee05a3a875",
    "flagmega_main_program_38": "318c26fe51b2687ff6c7b6529b83582a9b5c054b6c1b9d238b8e60a612222105",
    "flagmega_main_program_39": "9d1af4b17d388f6fe2ef8cf1e9b8c48cef6662300737ead7a38990ca8886df6f",
    "flagmega_main_program_40": "d5e782f6e2b69bc4976e7bb1426c0597dd5a97319086256c34b0108622811b89",
    "flagmega_main_program_85": "947d2e85f10d0e14e34fa408c6571c93823d0f7cd2525b9c5e3e3c0caa65e353",
    "flagmega_main_program_86": "3bc14fa923b7507c8daeb663a10767979b37b0463d6427fbf18cf0c9978cd8b8",
    "flagmega_main_program_87": "c60e241ee1872702f8c9804a681a1e0b6d9a69617998cd59c15e9665bc858cfd",
    "flagmega_main_program_88": "4828b8ccbd537158b9dc42e0152c12d189df2b9b345ad4e20caa535d03b0982b",
    "flagmega_main_program_9": "acbfaf144443c53a341b14849cd20f92ed255df59c5a31ce0b0c1b5500674972",
}
_ACTIVE_SYMBOLS: frozenset[str] = frozenset(sym for t in _CHAIN_TEMPLATES for sym, _, _ in t.steps)
_EXPECTED_CHAIN_COUNT = sum(_NUM_LIN_LAYERS if t.family == "linear" else _NUM_QSA_LAYERS for t in _CHAIN_TEMPLATES)
_EXPECTED_KERNEL_COUNT = sum(
    (_NUM_LIN_LAYERS if t.family == "linear" else _NUM_QSA_LAYERS) * len(t.steps) for t in _CHAIN_TEMPLATES
)


@dataclass
class NativeHcDecodeStats:
    """Counters collected while MR-V100 native HC decode dispatch is active."""

    registered: int = 0
    registered_chains: int = 0
    launched: int = 0
    captured: int = 0
    skipped_kernels: int = 0
    fallbacks: int = 0
    interrupted_chains: int = 0
    prepare_skips: int = 0
    skip_reason: str | None = None
    last_fallback_reason: str | None = None
    fallback_reasons: dict[str, int] = field(default_factory=dict)
    registered_by_chain: dict[str, int] = field(default_factory=dict)
    registered_chains_by_chain: dict[str, int] = field(default_factory=dict)
    launched_by_chain: dict[str, int] = field(default_factory=dict)
    captured_by_chain: dict[str, int] = field(default_factory=dict)
    skipped_by_chain: dict[str, int] = field(default_factory=dict)
    fallbacks_by_chain: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class HcDecodeLibrary:
    """Loaded MR-V100 native symbols for HC decode (`q4_dhc_sigmoid_mix4`, `q4_dhc_mlp_prep`)."""

    cdll: ctypes.CDLL
    q4_dhc_sigmoid_mix4: object
    q4_dhc_mlp_prep: object


@dataclass(frozen=True)
class _HcChainOp:
    chain_id: int
    kind: str
    op_kind: str
    layer_id: int
    grids: tuple[tuple[int, int, int], ...]
    ws_in0_off: int
    ws_in1_off: int
    ws_out0_off: int
    ws_out1_off: int
    ws_slices: tuple[tuple[int, int, int], ...]
    rd_slices: tuple[tuple[int, int, int], ...]
    offset_checks: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class _HcStepRef:
    chain: _HcChainOp
    step: int


@dataclass(frozen=True)
class _HcPlan:
    arity: int
    dyn_pos: dict[int, int]
    static_bufs: dict[int, _CudaBuffer]
    step_refs: dict[int, _HcStepRef]


def bind_hc_decode_library(cdll: ctypes.CDLL, label: str | PathLike[str] = "<cdll>") -> HcDecodeLibrary:
    """Bind required `q4_dhc_sigmoid_mix4` and `q4_dhc_mlp_prep` symbols on a CDLL."""
    sigmoid_mix4 = getattr(cdll, "q4_dhc_sigmoid_mix4", None)
    mlp_prep = getattr(cdll, "q4_dhc_mlp_prep", None)
    if sigmoid_mix4 is None:
        raise ValueError(f"MR100 HC decode library missing required symbol 'q4_dhc_sigmoid_mix4': {label}")
    if mlp_prep is None:
        raise ValueError(f"MR100 HC decode library missing required symbol 'q4_dhc_mlp_prep': {label}")
    vp = ctypes.c_void_p
    sigmoid_mix4.argtypes, sigmoid_mix4.restype = (ctypes.c_int, vp, vp, vp, vp, vp, vp), ctypes.c_int
    mlp_prep.argtypes, mlp_prep.restype = (
        (ctypes.c_int, ctypes.c_int, ctypes.c_int, vp, vp, vp, vp, vp, vp, vp),
        ctypes.c_int,
    )
    return HcDecodeLibrary(cdll=cdll, q4_dhc_sigmoid_mix4=sigmoid_mix4, q4_dhc_mlp_prep=mlp_prep)


def load_hc_decode_library(path: str | PathLike[str]) -> HcDecodeLibrary:
    """Load MR-V100 shared library and bind `q4_dhc_sigmoid_mix4` and `q4_dhc_mlp_prep`."""
    resolved = Path(path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"MR100 HC decode native library not found: {resolved}")
    return bind_hc_decode_library(ctypes.CDLL(str(resolved)), resolved)


def _ranges_overlap(a0: int, a_bytes: int, b0: int, b_bytes: int) -> bool:
    if a_bytes <= 0 or b_bytes <= 0:
        return False
    a1, b1 = a0 + a_bytes, b0 + b_bytes
    if a1 < a0 or b1 < b0 or a1 >= _U64_LIMIT or b1 >= _U64_LIMIT:
        return True
    return a0 < b1 and b0 < a1


def _extract_hc_buffer(obj: object, torch, dev) -> _CudaBuffer | None:
    buf = _extract_cuda_buffer(obj, torch, dev)
    return None if (buf is None or buf.ptr + buf.nbytes >= _U64_LIMIT) else buf


def _find_backing_tensor(keepalive: object, torch):
    cur = keepalive
    while isinstance(cur, tuple) and len(cur) == 2:
        cur = cur[1]
    return cur if isinstance(cur, torch.Tensor) else None


def _requires_grad(raw: object, keepalive: object, torch) -> bool:
    if (isinstance(raw, torch.Tensor) and raw.requires_grad) or getattr(raw, "requires_grad", False) is True:
        return True
    base = _find_backing_tensor(keepalive, torch)
    return bool(base is not None and base.requires_grad)


def _shape_matches_nbytes(raw: object, buf: _CudaBuffer) -> bool:
    shape = _read_shape(raw)
    if shape is None:
        return True
    itemsize = _DTYPE_ITEMSIZE.get(buf.dtype)
    return bool(itemsize is not None and shape and math.prod(shape) * itemsize == buf.nbytes)


def _arg_identity_sig(obj: object, *, _depth: int = 0) -> tuple[object, ...]:
    """Zero-alloc, zero-sync identity signature for mid-chain skipped-step validation."""
    if obj is None or isinstance(obj, (bool, int, float, str, bytes)):
        return ("scalar", type(obj), obj)
    ptr = _read_ptr(obj)
    if ptr is not None:
        return (
            "ptr",
            ptr,
            _read_shape(obj),
            _norm_dtype(getattr(obj, "dtype", None)),
            getattr(obj, "nbytes", None),
            _is_contiguous(obj),
        )
    if _depth < 3:
        for attr in _WRAPPER_ATTRS:
            inner = getattr(obj, attr, None)
            if inner is not None and inner is not obj:
                return (
                    "wrap",
                    attr,
                    getattr(obj, "byte_offset", getattr(obj, "offset", None)),
                    getattr(obj, "nbytes", None),
                    _read_shape(obj),
                    _norm_dtype(getattr(obj, "dtype", None)),
                    _arg_identity_sig(inner, _depth=_depth + 1),
                )
    return ("obj", id(obj))


def _slices_ok(buf: _CudaBuffer, slices: tuple[tuple[int, int, int], ...]) -> bool:
    return all(
        _check_bounds(off, sz, buf.nbytes, align) and (buf.ptr + off) % align == 0 and buf.ptr + off + sz < _U64_LIMIT
        for off, sz, align in slices
    )


def _check_chain_buffers(
    chain: _HcChainOp,
    ws: _CudaBuffer | None,
    ws_raw: object,
    rd: _CudaBuffer | None,
    rd_raw: object,
    torch,
    *,
    check_ws: bool = True,
    check_rd: bool = True,
) -> str | None:
    """Validate workspace/rdata bounds, dtypes, shapes, mutation safety, and C++ alias rules."""
    if ws is None:
        return "invalid_workspace"
    if check_ws:
        if ws.dtype not in _RAW_POOL_DTYPES or _requires_grad(ws_raw, ws.keepalive, torch):
            return "invalid_workspace"
        if not _shape_matches_nbytes(ws_raw, ws):
            return "workspace_shape_mismatch"
        if not _slices_ok(ws, chain.ws_slices):
            return "workspace_out_of_bounds"

    if rd is None:
        return "invalid_rdata"
    if check_rd:
        if rd.dtype not in _RAW_POOL_DTYPES:
            return "invalid_rdata"
        if not _shape_matches_nbytes(rd_raw, rd):
            return "rdata_shape_mismatch"
        if not _slices_ok(rd, chain.rd_slices):
            return "rdata_out_of_bounds"

    if chain.op_kind == "sigmoid_mix4":
        ob_p, sc_p = ws.ptr + chain.ws_out0_off, rd.ptr + _RDATA_MIX_SCALE_OFF
        of_p = (ws.ptr + chain.ws_out1_off) if chain.ws_out1_off >= 0 else 0
        if (
            (of_p != 0 and _ranges_overlap(ob_p, _BF16_D_BYTES, of_p, _FP32_D_BYTES))
            or _ranges_overlap(ob_p, _BF16_D_BYTES, sc_p, _FP32_D_BYTES)
            or (of_p != 0 and _ranges_overlap(of_p, _FP32_D_BYTES, sc_p, _FP32_D_BYTES))
        ):
            return "unsupported_alias"
        return None

    if chain.op_kind == "mlp_prep":
        dn_p, gb_p, si_p = ws.ptr + chain.ws_in0_off, ws.ptr + chain.ws_out0_off, ws.ptr + chain.ws_out1_off
        if _ranges_overlap(gb_p, _BF16_GD_BYTES, si_p, _SILU256_BYTES):
            return "unsupported_alias"
        for rp, rsz in (
            (rd.ptr + _RDATA_SCALE4_PRE_OFF, _SCALE4_BYTES),
            (rd.ptr + _RDATA_SCALE4_POST_OFF, _SCALE4_BYTES),
            (rd.ptr + _RDATA_SCALE256_OFF, _SILU256_BYTES),
        ):
            if _ranges_overlap(gb_p, _BF16_GD_BYTES, rp, rsz) or _ranges_overlap(si_p, _SILU256_BYTES, rp, rsz):
                return "unsupported_alias"
        if gb_p % 16 != 0 and (
            _ranges_overlap(gb_p, _BF16_GD_BYTES, dn_p, _DOWN_BYTES)
            or _ranges_overlap(si_p, _SILU256_BYTES, dn_p, _DOWN_BYTES)
        ):
            return "unsupported_alias"
        return None
    return "unknown_op_kind"


def _verify_offset_table(off_buf: _CudaBuffer, chains: Sequence[_HcChainOp], torch, dev) -> str | None:
    need_bytes = _MIN_OFFSET_TABLE_LEN * 8
    if not _check_bounds(0, need_bytes, off_buf.nbytes, 8) or off_buf.ptr % 8 != 0:
        return "offset_table_out_of_bounds"
    base_t = _find_backing_tensor(off_buf.keepalive, torch)
    if base_t is None or not base_t.is_cuda or not base_t.is_contiguous() or base_t.device != dev:
        return "unverifiable_offset_table"
    delta = off_buf.ptr - int(base_t.data_ptr())
    if delta < 0 or delta % 8 != 0 or delta + off_buf.nbytes > int(base_t.numel()) * int(base_t.element_size()):
        return "unverifiable_offset_table"
    with torch.cuda.device(dev):
        if torch.cuda.is_current_stream_capturing():
            return "cannot_verify_offsets_during_capture"
    try:
        slice_u8 = base_t.detach().reshape(-1).view(torch.uint8).narrow(0, delta, need_bytes)
        if int(slice_u8.data_ptr()) != off_buf.ptr:
            return "unverifiable_offset_table"
        host_i64 = slice_u8.cpu().view(torch.int64).tolist()
    except Exception:
        return "unverifiable_offset_table"
    if len(host_i64) < _MIN_OFFSET_TABLE_LEN:
        return "unverifiable_offset_table"
    for chain in chains:
        for slot_idx, expected_val in chain.offset_checks:
            if slot_idx < 0 or slot_idx >= len(host_i64) or host_i64[slot_idx] != expected_val:
                return f"offset_table_mismatch_{chain.kind}_l{chain.layer_id}_slot{slot_idx}"
    return None


def _check_hc_metadata(runtime, specs: Sequence[Mapping[str, object]], torch, dev) -> str | None:
    if (err := _check_runtime_mode_and_device(runtime, torch, dev)) is not None:
        return err
    with torch.cuda.device(dev):
        if torch.cuda.is_current_stream_capturing():
            return "cannot_prepare_during_capture"
    cg, kernels = runtime.codegen, getattr(runtime, "kernels", None)
    if (
        cg.get("kernel_program_schema") != _EXPECTED_SCHEMA
        or not _is_seq(kernels)
        or len(kernels) != HC_DECODE_KERNEL_COUNT
        or len(specs) != HC_DECODE_KERNEL_COUNT
    ):
        return "unexpected_program_layout"
    raw_kernels = cg.get("kernels")
    ir_hash, cg_hash = getattr(getattr(runtime, "ir_module", None), "semantic_hash", None), cg.get("semantic_hash")
    if (
        (raw_kernels is not None and (not _is_seq(raw_kernels) or len(raw_kernels) != HC_DECODE_KERNEL_COUNT))
        or (cg_hash is not None and cg_hash != _EXPECTED_SEMANTIC_HASH)
        or (ir_hash is not None and ir_hash != _EXPECTED_SEMANTIC_HASH)
        or _EXPECTED_SEMANTIC_HASH not in (cg_hash, ir_hash)
    ):
        return "manifest_mismatch"
    rb = getattr(runtime, "runtime_binding", None)
    if isinstance(rb, Mapping) and rb.get("runtime_dim_symbols"):
        return "unexpected_runtime_dim_symbols"
    cg_sig = cg.get("signature_arguments")
    sig = cg_sig if cg_sig is not None else (rb.get("signature") if isinstance(rb, Mapping) else None)
    valid_lens = (_EXPECTED_SIG_LEN,) if cg_sig is not None else (_EXPECTED_SIG_LEN - 1, _EXPECTED_SIG_LEN)
    if (
        not _is_seq(sig)
        or len(sig) not in valid_lens
        or "dim_tokens" in sig
        or any(sig[i] != name for i, name in _HC_EXPECTED_SIG_NAMES.items() if i < len(sig))
    ):
        return "signature_mismatch"
    srcs = cg.get("program_sources")
    if not isinstance(srcs, list):
        return "invalid_program_source"
    for sym in _ACTIVE_SYMBOLS:
        if not _symbol_source_valid(srcs, sym, _HC_SOURCE_DIGESTS[sym]):
            return f"invalid_program_source_{sym}"
    return None


def _validate_linear_bindings(bnds: Sequence[Mapping[str, object]]) -> tuple[int, int] | None:
    if (
        len(bnds) != 7
        or any(
            bnds[p].get("kind") != "pointer"
            or bnds[p].get("dtype") != dt
            or bnds[p].get("source") != src
            or bnds[p].get("byte_offset") != 0
            or bnds[p].get("scope_stride_bytes", 0) != 0
            or "linear_source" in bnds[p]
            for p, src, dt in _LIN_PTR_BINDINGS
        )
        or any(bnds[p].get("kind") != "argument" or bnds[p].get("source") != src for p, src in _LIN_ARG_BINDINGS)
    ):
        return None
    b_lid, b_coff = bnds[2], bnds[6]
    lid, coff = b_lid.get("value"), b_coff.get("value")
    if (
        b_lid.get("kind") != "immediate"
        or b_lid.get("dtype") not in (None, "int32")
        or not _is_plain_int(lid)
        or not (0 <= lid < _NUM_LIN_LAYERS)
        or b_coff.get("kind") != "immediate"
        or b_coff.get("dtype") not in (None, "int64")
        or not _is_plain_int(coff)
        or coff != lid * _LIN_OFF_STEP
    ):
        return None
    return lid, coff


def _validate_step_spec(
    spec: object,
    cg: Mapping[str, object],
    family: str,
    expected_symbol: str,
    expected_call: str,
    expected_grid: tuple[int, int, int],
    expected_lin_sdyn: set[int],
    expected_qsa_sdyn: set[int],
) -> tuple[int, int] | None:
    if not isinstance(spec, Mapping) or spec.get("entry_symbol") != expected_symbol:
        return None
    calls, bnds, sdyn = spec.get("calls"), spec.get("argument_bindings"), spec.get("dynamic_argument_indices")
    if (
        spec.get("requires_grid_wide_sync", False)
        or spec.get("dynamic_grid_expressions") is not None
        or not _is_grid_match(spec.get("grid"), expected_grid)
        or spec.get("num_warps", cg.get("num_warps")) != _EXPECTED_NUM_WARPS
        or (calls is not None and list(calls) != [expected_call])
        or not _is_seq(bnds)
        or not all(isinstance(b, Mapping) for b in bnds)
        or not _is_seq(sdyn)
        or not all(_is_plain_int(i) for i in sdyn)
        or len(sdyn) != len(set(sdyn))
    ):
        return None
    if family == "linear":
        return _validate_linear_bindings(bnds) if set(sdyn) == expected_lin_sdyn else None
    if family == "qsa" and len(bnds) == 17 and set(sdyn) == expected_qsa_sdyn and _valid_site_bindings(bnds):
        return _extract_site_immediates(bnds)
    return None


def _build_chain_op(
    chain_id: int,
    tmpl: _ChainTemplate,
    lid: int,
    coff: int,
    vals: Sequence[int],
) -> tuple[_HcChainOp | None, str | None]:
    ws_slot = coff + (3 if tmpl.family == "linear" else 2)
    if ws_slot >= len(vals):
        return None, f"offset_index_oob_{tmpl.kind}_l{lid}"
    ws_off = vals[ws_slot]
    if ws_off < 0 or ws_off % 256 != 0:
        return None, f"invalid_ws_offset_{tmpl.kind}_l{lid}"
    ws_in0_off = ws_off + tmpl.ws_in0_local
    ws_in1_off = (ws_off + tmpl.ws_in1_local) if tmpl.ws_in1_local >= 0 else -1
    ws_out0_off = ws_off + tmpl.ws_out0_local
    ws_out1_off = (ws_off + tmpl.ws_out1_local) if tmpl.ws_out1_local >= 0 else -1

    if tmpl.op_kind == "sigmoid_mix4":
        ws_slices: list[tuple[int, int, int]] = [
            (ws_in0_off, _BF16_GD_BYTES, 2),
            (ws_in1_off, _BF16_GD_BYTES, 2),
            (ws_out0_off, _BF16_D_BYTES, 2),
        ]
        if ws_out1_off >= 0:
            ws_slices.append((ws_out1_off, _FP32_D_BYTES, 4))
        rd_slices: tuple[tuple[int, int, int], ...] = ((_RDATA_MIX_SCALE_OFF, _FP32_D_BYTES, 4),)
    elif tmpl.op_kind == "mlp_prep":
        ws_slices = [
            (ws_in0_off, _DOWN_BYTES, 2),
            (ws_out0_off, _BF16_GD_BYTES, 2),
            (ws_out1_off, _SILU256_BYTES, 2),
        ]
        rd_slices = (
            (_RDATA_SCALE4_PRE_OFF, _SCALE4_BYTES, 2),
            (_RDATA_SCALE4_POST_OFF, _SCALE4_BYTES, 2),
            (_RDATA_SCALE256_OFF, _SILU256_BYTES, 2),
        )
    else:
        return None, f"unknown_op_kind_{tmpl.op_kind}"

    return _HcChainOp(
        chain_id,
        tmpl.kind,
        tmpl.op_kind,
        lid,
        tuple(g for _, _, g in tmpl.steps),
        ws_in0_off,
        ws_in1_off,
        ws_out0_off,
        ws_out1_off,
        tuple(ws_slices),
        rd_slices,
        ((ws_slot, ws_off),),
    ), None


def _plan_chains(
    specs: Sequence[Mapping[str, object]],
    cg: Mapping[str, object],
    vals: Sequence[int],
    dyn_pos: Mapping[int, int],
) -> tuple[tuple[_HcChainOp, ...] | None, dict[int, _HcStepRef] | None, str | None]:
    expected_lin_sdyn = {pos for pos, src in _LIN_BOUND_SOURCES if src in dyn_pos}
    expected_qsa_sdyn = {pos for pos, src in _QSA_BOUND_SOURCES if src in dyn_pos}
    chains: list[_HcChainOp] = []
    step_refs: dict[int, _HcStepRef] = {}
    seen_layers: dict[str, set[int]] = {t.kind: set() for t in _CHAIN_TEMPLATES}

    for idx, spec in enumerate(specs):
        if not isinstance(spec, Mapping):
            continue
        tmpl = _HEAD_TO_TEMPLATE.get(spec.get("entry_symbol"))
        if tmpl is None:
            continue
        slen = len(tmpl.steps)
        if idx + slen > len(specs):
            return None, None, f"truncated_chain_{tmpl.kind}"
        first_meta: tuple[int, int] | None = None
        for step_idx, (exp_sym, exp_call, exp_grid) in enumerate(tmpl.steps):
            if idx + step_idx in step_refs:
                return None, None, f"overlapping_chain_{tmpl.kind}"
            meta = _validate_step_spec(
                specs[idx + step_idx],
                cg,
                tmpl.family,
                exp_sym,
                exp_call,
                exp_grid,
                expected_lin_sdyn,
                expected_qsa_sdyn,
            )
            if meta is None:
                return None, None, f"invalid_step_{tmpl.kind}_s{step_idx}"
            if first_meta is None:
                first_meta = meta
            elif meta != first_meta:
                return None, None, f"mismatched_step_meta_{tmpl.kind}_s{step_idx}"
        assert first_meta is not None
        lid, coff = first_meta
        if lid in seen_layers[tmpl.kind]:
            return None, None, f"duplicate_layer_{tmpl.kind}_l{lid}"
        seen_layers[tmpl.kind].add(lid)
        chain, err = _build_chain_op(len(chains), tmpl, lid, coff, vals)
        if chain is None:
            return None, None, err or f"chain_build_failed_{tmpl.kind}_l{lid}"
        chains.append(chain)
        for step_idx in range(slen):
            step_refs[idx + step_idx] = _HcStepRef(chain, step_idx)

    for idx, spec in enumerate(specs):
        if isinstance(spec, Mapping) and spec.get("entry_symbol") in _ACTIVE_SYMBOLS and idx not in step_refs:
            return None, None, f"unmatched_selected_symbol_{spec.get('entry_symbol')}"
    for tmpl in _CHAIN_TEMPLATES:
        exp_layers = _NUM_LIN_LAYERS if tmpl.family == "linear" else _NUM_QSA_LAYERS
        if seen_layers[tmpl.kind] != set(range(exp_layers)):
            return None, None, f"incomplete_layers_{tmpl.kind}"
    if len(chains) != _EXPECTED_CHAIN_COUNT or len(step_refs) != _EXPECTED_KERNEL_COUNT:
        return None, None, "incomplete_hc_chain_coverage"
    return tuple(chains), step_refs, None


def _validate_and_plan(
    runtime,
    specs: Sequence[Mapping[str, object]],
    arguments: Sequence[object],
    torch,
    dev,
) -> tuple[_HcPlan | None, str | None]:
    if (err := _check_hc_metadata(runtime, specs, torch, dev)) is not None:
        return None, err
    cg = runtime.codegen
    arity, dyn_pos, err = _extract_dynamic_map(cg)
    if dyn_pos is None:
        return None, err
    vals, err = _extract_offset_values(cg)
    if vals is None:
        return None, err
    chains, step_refs, err = _plan_chains(specs, cg, vals, dyn_pos)
    if chains is None or step_refs is None:
        return None, err
    if not _is_seq(arguments) or len(arguments) < _EXPECTED_SIG_LEN:
        return None, "insufficient_arguments"

    extracted: dict[int, _CudaBuffer] = {}
    for ridx in (_RDATA_ROOT, _WS_ROOT, _OFFSETS_ROOT):
        buf = _extract_hc_buffer(arguments[ridx], torch, dev)
        if buf is None:
            return None, f"invalid_root_buffer_{ridx}"
        extracted[ridx] = buf

    off_buf, ws_buf, rd_buf = extracted[_OFFSETS_ROOT], extracted[_WS_ROOT], extracted[_RDATA_ROOT]
    if not _check_offsets(off_buf, len(vals)) or off_buf.ptr + len(vals) * 8 >= _U64_LIMIT:
        return None, "root_bounds_failed_21"
    if _bufs_overlap(ws_buf, off_buf):
        return None, "aliased_buffers"
    if (off_err := _verify_offset_table(off_buf, chains, torch, dev)) is not None:
        return None, off_err

    ws_raw, rd_raw = arguments[_WS_ROOT], arguments[_RDATA_ROOT]
    for chain in chains:
        if (cerr := _check_chain_buffers(chain, ws_buf, ws_raw, rd_buf, rd_raw, torch)) is not None:
            return None, f"{cerr}_{chain.kind}_l{chain.layer_id}"

    static_bufs = {ridx: buf for ridx, buf in extracted.items() if ridx != _OFFSETS_ROOT and ridx not in dyn_pos}
    return _HcPlan(arity, dyn_pos, static_bufs, step_refs), None


class _HcLaunchPeer(NativeSequencePeer):
    """Launch peer wrapping a BoundProgram for MR-V100 native HC decode."""

    sequence_kind = SequenceKind.HC

    @property
    def operation(self):
        return self._ref

    @property
    def native_library(self):
        return self._adapter._library.cdll

    def launch_sequence(self, *args, stream):
        # The paired schedule elides all followers of a fused HC chain.
        try:
            if not self._adapter.try_launch(self._ref, args, stream, {}):
                raise RuntimeError("Cannot run a partial HC chain in paired decode.")
        finally:
            self._adapter._active_chain = None

    def __init__(self, wrapped: object, adapter: _Mr100HcDecodeAdapter, ref: _HcStepRef) -> None:
        self._wrapped, self._adapter, self._ref = wrapped, adapter, ref

    def __getattr__(self, name: str):
        return getattr(self._wrapped, name)

    def launch(self, *args, stream=None, **kwargs) -> None:
        if not self._adapter.try_launch(self._ref, args, stream, kwargs):
            self._wrapped.launch(*args, stream=stream, **kwargs)


class _Mr100HcDecodeAdapter:
    """Per-runtime MR-V100 native HC decode adapter for proven decode B1 chains."""

    def __init__(
        self,
        *,
        runtime,
        torch,
        device,
        library: HcDecodeLibrary,
        stats: NativeHcDecodeStats,
        plan: _HcPlan,
    ) -> None:
        try:
            self._rt_ref: Callable[[], object | None] = weakref.ref(runtime)
        except TypeError:
            self._rt_ref = lambda: None
        self._torch, self._device, self._library, self.stats = torch, device, library, stats
        self._arity, self._dyn_pos = plan.arity, plan.dyn_pos
        self._static = dict(plan.static_bufs)
        self._step_refs = plan.step_refs
        self._ws_dyn, self._rd_dyn = _WS_ROOT in self._dyn_pos, _RDATA_ROOT in self._dyn_pos
        self._active_chain: (
            tuple[
                int,
                int,
                int,
                bool,
                tuple[int, int, str] | None,
                tuple[int, int, str] | None,
                tuple[tuple[object, ...], ...],
            ]
            | None
        ) = None
        self._uninstalled = False
        self._peers: dict[int, weakref.ref[_HcLaunchPeer]] = {}

    def wrap(self, index: int, program: object) -> object:
        ref = self._step_refs.get(index)
        if ref is None:
            return program
        peer = _HcLaunchPeer(program, self, ref)
        self._peers[index] = weakref.ref(peer)
        kind = ref.chain.kind
        self.stats.registered += 1
        self.stats.registered_by_chain[kind] = self.stats.registered_by_chain.get(kind, 0) + 1
        if ref.step == 0:
            self.stats.registered_chains += 1
            self.stats.registered_chains_by_chain[kind] = self.stats.registered_chains_by_chain.get(kind, 0) + 1
        return peer

    def _fallback(self, chain: _HcChainOp, reason: str) -> bool:
        self.stats.fallbacks += 1
        self.stats.last_fallback_reason = reason
        self.stats.fallback_reasons[reason] = self.stats.fallback_reasons.get(reason, 0) + 1
        self.stats.fallbacks_by_chain[chain.kind] = self.stats.fallbacks_by_chain.get(chain.kind, 0) + 1
        return False

    def _buf(self, ridx: int, args: tuple[object, ...]) -> tuple[_CudaBuffer | None, object]:
        pos = self._dyn_pos.get(ridx)
        if pos is None:
            return self._static.get(ridx), None
        raw = args[pos]
        return _extract_hc_buffer(raw, self._torch, self._device), raw

    def _valid_kwargs(self, kwargs: dict[str, object], expected_grid: tuple[int, int, int]) -> tuple[bool, str]:
        if not kwargs:
            return True, ""
        if set(kwargs) != {"grid"}:
            return False, "unexpected_call_shape"
        grid = kwargs["grid"]
        if grid is not None and not _is_grid_match(grid, expected_grid):
            return False, "unexpected_grid"
        return True, ""

    def _dispatch_native(self, chain: _HcChainOp, ws_ptr: int, rd_ptr: int, sh: int) -> int:
        vp, stream_p = ctypes.c_void_p, ctypes.c_void_p(sh)
        if chain.op_kind == "sigmoid_mix4":
            out_f32_p = vp(ws_ptr + chain.ws_out1_off) if chain.ws_out1_off >= 0 else vp(0)
            return int(
                self._library.q4_dhc_sigmoid_mix4(
                    _HC_D,
                    vp(ws_ptr + chain.ws_in0_off),
                    vp(ws_ptr + chain.ws_in1_off),
                    vp(rd_ptr + _RDATA_MIX_SCALE_OFF),
                    vp(ws_ptr + chain.ws_out0_off),
                    out_f32_p,
                    stream_p,
                )
            )
        if chain.op_kind == "mlp_prep":
            return int(
                self._library.q4_dhc_mlp_prep(
                    _HC_G,
                    _HC_D,
                    _HC_HIDDEN_DOWN,
                    vp(ws_ptr + chain.ws_in0_off),
                    vp(rd_ptr + _RDATA_SCALE4_PRE_OFF),
                    vp(rd_ptr + _RDATA_SCALE4_POST_OFF),
                    vp(rd_ptr + _RDATA_SCALE256_OFF),
                    vp(ws_ptr + chain.ws_out0_off),
                    vp(ws_ptr + chain.ws_out1_off),
                    stream_p,
                )
            )
        raise RuntimeError(f"Unsupported HC op_kind: {chain.op_kind!r}")

    def _interrupt(self, message: str) -> None:
        self._active_chain = None
        self.stats.interrupted_chains += 1
        raise RuntimeError(message)

    def _try_skip_step(
        self,
        chain: _HcChainOp,
        step: int,
        args: tuple[object, ...],
        stream,
        kwargs: dict[str, object],
    ) -> bool:
        active = self._active_chain
        if active is None:
            return False
        act_id, exp_step, act_sh, act_cap, act_ws_sig, act_rd_sig, act_arg_sigs = active
        tag = f"MR100 HC fused chain {chain.kind} (layer={chain.layer_id})"
        if act_id != chain.chain_id or exp_step != step:
            self._interrupt(f"{tag} out-of-order at step {step} (expected chain_id={act_id}, step={exp_step})")
        ok_kw, _ = self._valid_kwargs(kwargs, chain.grids[step])
        if len(args) != self._arity or not ok_kw or int(self._torch.cuda.current_device()) != int(self._device.index):
            self._interrupt(f"{tag} call/device changed at step {step}")
        cur_sh = int(self._torch.cuda.current_stream(self._device).cuda_stream)
        capturing = bool(self._torch.cuda.is_current_stream_capturing())
        sh = cur_sh if stream is None else _resolve_stream(self._torch, self._device, stream)
        if sh is None or sh != act_sh or capturing != act_cap:
            self._interrupt(f"{tag} stream/capture changed at step {step}")
        if self._ws_dyn:
            ws_now, _ = self._buf(_WS_ROOT, args)
            if ws_now is None or (ws_now.ptr, ws_now.nbytes, ws_now.dtype) != act_ws_sig:
                self._interrupt(f"{tag} workspace changed at step {step}")
        if self._rd_dyn:
            rd_now, _ = self._buf(_RDATA_ROOT, args)
            if rd_now is None or (rd_now.ptr, rd_now.nbytes, rd_now.dtype) != act_rd_sig:
                self._interrupt(f"{tag} rdata changed at step {step}")
        if tuple(_arg_identity_sig(a) for a in args) != act_arg_sigs:
            self._interrupt(f"{tag} skipped-step inputs changed at step {step}")

        self.stats.skipped_kernels += 1
        self.stats.skipped_by_chain[chain.kind] = self.stats.skipped_by_chain.get(chain.kind, 0) + 1
        self._active_chain = (
            None
            if step + 1 >= len(chain.grids)
            else (act_id, step + 1, act_sh, act_cap, act_ws_sig, act_rd_sig, act_arg_sigs)
        )
        return True

    def try_launch(self, ref: _HcStepRef, args: tuple[object, ...], stream, kwargs: dict[str, object]) -> bool:
        if self._uninstalled:
            self._active_chain = None
            return False
        chain, step = ref.chain, ref.step
        if step > 0:
            return self._try_skip_step(chain, step, args, stream, kwargs)

        if self._active_chain is not None:
            self._active_chain = None
            self.stats.interrupted_chains += 1
        if len(args) != self._arity:
            return self._fallback(chain, "unexpected_call_shape")
        ok_kw, kw_reason = self._valid_kwargs(kwargs, chain.grids[0])
        if not ok_kw:
            return self._fallback(chain, kw_reason)
        if int(self._torch.cuda.current_device()) != int(self._device.index):
            return self._fallback(chain, "device_mismatch")

        cur_sh = int(self._torch.cuda.current_stream(self._device).cuda_stream)
        capturing = bool(self._torch.cuda.is_current_stream_capturing())
        sh = cur_sh if stream is None else _resolve_stream(self._torch, self._device, stream)
        if sh is None or sh < 0:
            return self._fallback(chain, "invalid_stream")
        if stream is not None and capturing and sh != cur_sh:
            return self._fallback(chain, "capture_stream_mismatch")

        ws, ws_raw = self._buf(_WS_ROOT, args)
        rd, rd_raw = self._buf(_RDATA_ROOT, args)
        if ws is None:
            return self._fallback(chain, "invalid_workspace")
        if rd is None:
            return self._fallback(chain, "invalid_rdata")
        if self._ws_dyn or self._rd_dyn:
            err = _check_chain_buffers(
                chain,
                ws,
                ws_raw,
                rd,
                rd_raw,
                self._torch,
                check_ws=self._ws_dyn,
                check_rd=self._rd_dyn,
            )
            if err is not None:
                return self._fallback(chain, err)

        arg_sigs = tuple(_arg_identity_sig(a) for a in args)
        ws_sig = (ws.ptr, ws.nbytes, ws.dtype) if self._ws_dyn else None
        rd_sig = (rd.ptr, rd.nbytes, rd.dtype) if self._rd_dyn else None
        rc = self._dispatch_native(chain, ws.ptr, rd.ptr, sh)
        if rc != 0:
            raise RuntimeError(
                f"MR100 q4_dhc_{chain.op_kind} failed (kind={chain.kind}, layer={chain.layer_id}, rc={rc})"
            )

        self.stats.launched += 1
        self.stats.launched_by_chain[chain.kind] = self.stats.launched_by_chain.get(chain.kind, 0) + 1
        if capturing:
            self.stats.captured += 1
            self.stats.captured_by_chain[chain.kind] = self.stats.captured_by_chain.get(chain.kind, 0) + 1
        self._active_chain = (chain.chain_id, 1, sh, capturing, ws_sig, rd_sig, arg_sigs)
        return True

    def uninstall(self) -> None:
        """Detach peers from the runtime (if still alive) and release pinned buffers."""
        self._uninstalled = True
        self._active_chain = None
        from .mr100_adapters.common import unlink_peers_from_runtime

        live_peers = {idx: p for idx, ref in self._peers.items() if (p := ref()) is not None}
        unlink_peers_from_runtime(self._rt_ref(), live_peers, HC_DECODE_KERNEL_COUNT)
        self._peers.clear()
        self._static.clear()


_FUSED_MIX_CHAIN_KINDS = frozenset({"lin_attn_mix", "lin_mlp_mix", "qsa_attn_mix"})


def prepare_native_hc_decode(
    runtime,
    specs: Sequence[Mapping[str, object]],
    arguments: Sequence[object],
    *,
    device,
    library: HcDecodeLibrary | Callable[[], HcDecodeLibrary],
    stats: NativeHcDecodeStats,
    base_adapter: object | None = None,
    skip_fused_mix: bool = False,
) -> object | None:
    """Validate MR-V100 R39 decode HC contract and compose with `base_adapter`."""
    if not _is_seq(specs) or len(specs) != HC_DECODE_KERNEL_COUNT or not _is_compatible_platform(runtime):
        return base_adapter
    torch = _torch()
    dev = _resolve_cuda_device(torch, device)
    if dev is None:
        stats.prepare_skips += 1
        stats.skip_reason = "cuda_device_unavailable"
        return base_adapter
    plan, skip_reason = _validate_and_plan(runtime, specs, arguments, torch, dev)
    if plan is None:
        stats.prepare_skips += 1
        stats.skip_reason = skip_reason or "contract_validation_failed"
        return base_adapter
    if skip_fused_mix:
        plan = _HcPlan(
            arity=plan.arity,
            dyn_pos=plan.dyn_pos,
            static_bufs=plan.static_bufs,
            step_refs={k: v for k, v in plan.step_refs.items() if v.chain.kind not in _FUSED_MIX_CHAIN_KINDS},
        )
    loaded = library() if callable(library) else library
    stats.skip_reason = None
    adapter = _Mr100HcDecodeAdapter(
        runtime=runtime,
        torch=torch,
        device=dev,
        library=loaded,
        stats=stats,
        plan=plan,
    )
    return compose_native_adapters(base_adapter, adapter)
