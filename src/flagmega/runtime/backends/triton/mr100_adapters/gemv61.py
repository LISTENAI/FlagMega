# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Standalone MR-V100 real-model decode dense GEMV hook (extended v61).

Provides `install_gemv(lib_path, configs)` which selectively hooks any subset of
real39 decode packed-BF16 GEMV programs to the guarded C ABI in `q4_gemv.cu`:
    int q4_gemv(int K, int N, const void* x, const void* w,
                void* out, void* stream, int cfg);

Supported entries (`configs: dict[int, int]` maps `entry_id -> cfg`):
  Original entries (`cfg` in {0, 1, 2, 3}):
  - #8   (30 linear layers): K=256,  N=8192,   out=BF16 (workspace)
  - #13  (30 linear layers): K=2048, N=12288,  out=BF16 (workspace)
  - #21  (30 linear layers): K=4096, N=2048,   out=BF16 (workspace)
  - #35  (30 linear layers): K=256,  N=8192,   out=BF16 (workspace)
  - #165 (1 LM head):        K=2048, N=248320, out=FP32 (dynamic logits tensor)

  Additional decode BF16 entries (`cfg` == 2 only):
  - #6   (30 linear layers): K=8192, N=264,    out=BF16 (workspace)
  - #28  (30 linear layers): K=8192, N=264,    out=BF16 (workspace)
  - #60  (1 PLE main):       K=2048, N=8192,   x=ple_rows_1, out=BF16 (workspace)
  - #72  (1 PLE main):       K=2048, N=2048,   x=ple_rows_1, out=BF16 (workspace)
  - #82  (10 QSA layers):    K=8192, N=264,    out=BF16 (workspace)
  - #84  (10 QSA layers):    K=256,  N=8192,   out=BF16 (workspace)
  - #89  (10 QSA layers):    K=2048, N=128,    out=BF16 (workspace)
  - #91  (10 QSA layers):    K=2048, N=512,    out=BF16 (workspace)
  - #96  (10 QSA layers):    K=2048, N=512,    out=BF16 (workspace)
  - #101 (10 QSA layers):    K=2048, N=512,    out=BF16 (workspace)
  - #103 (10 QSA layers):    K=2048, N=8192,   out=BF16 (workspace)
  - #116 (10 QSA layers):    K=4096, N=2048,   out=BF16 (workspace)
  - #123 (10 QSA layers):    K=8192, N=264,    out=BF16 (workspace)
  - #130 (10 QSA layers):    K=256,  N=8192,   out=BF16 (workspace)
  - #158 (1 final HC main):  K=8192, N=256,    out=BF16 (workspace)
  - #160 (1 final HC main):  K=256,  N=8192,   out=BF16 (workspace)

FP32 router entries (#41/#136) are intentionally excluded. Only entries
explicitly present in `configs` are wrapped. Launch paths perform no CUDA
synchronization or device allocation so CUDA graph capture is safe.
"""

from __future__ import annotations

import ctypes
import weakref
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path

from flagmega.runtime.backends.triton.mr100_adapters.bindings import CALLS
from flagmega.runtime.backends.triton.mr100_adapters.sequence import NativeSequencePeer, SequenceKind

from . import common as _common
from . import score49 as _score49

__all__ = ("GemvStats", "install_gemv")

_EXPECTED_SCHEMA = _common._EXPECTED_SCHEMA
_EXPECTED_PLATFORM = _common._EXPECTED_PLATFORM
_EXPECTED_DEVICE_PREFIX = _common._EXPECTED_DEVICE_PREFIX
_RAW_POOL_DTYPES = _common._RAW_POOL_DTYPES
_EXPECTED_KERNEL_COUNT = _score49._EXPECTED_KERNEL_COUNT
_EXPECTED_SEMANTIC_HASH = _score49._EXPECTED_SEMANTIC_HASH

_CudaBuffer = _common._CudaBuffer
_CompositeAdapter = _common._CompositeAdapter
_check_offsets = _common._check_offsets
_extract_cuda_buffer = _common._extract_cuda_buffer
_in_bounds = _common._in_bounds
_is_int = _common._is_int
_read_shape = _common._read_shape
_resolve_device = _common._resolve_device
_resolve_stream = _common._resolve_stream
_valid_grid = _common._valid_grid

_ORIG_VALID_CFGS = (0, 1, 2, 3)
_EXTRA_VALID_CFGS = (2,)

_NUM_LINEAR_LAYERS = 30
_LINEAR_OFFSET_STEP = 4
_LINEAR_RDATA_OFFSET_SLOT = 1
_LINEAR_WS_OFFSET_SLOT = 3
_MIN_LINEAR_OFFSET_TABLE_LEN = _NUM_LINEAR_LAYERS * _LINEAR_OFFSET_STEP

_NUM_QSA_LAYERS = 10
_QSA_OFFSET_BASE = 120
_QSA_OFFSET_STEP = 3
_QSA_RDATA_OFFSET_SLOT = 1
_QSA_WS_OFFSET_SLOT = 2
_QSA_RDATA_BASE_BYTES = 2680345856
_QSA_RDATA_STRIDE_BYTES = 2151126784
_MIN_QSA_OFFSET_TABLE_LEN = _QSA_OFFSET_BASE + _NUM_QSA_LAYERS * _QSA_OFFSET_STEP

_EXPECTED_NUM_WARPS = 4
_EXPECTED_SIG_LEN = 22

_STATE0_ROOT = 1
_STATE1_ROOT = 2
_PLE_ROWS_ROOT = 13
_LOGITS_ROOT = 15
_RDATA_ROOT = 18
_WS_ROOT = 19
_QSA_RANK_WS_ROOT = 20
_OFFSETS_ROOT = 21

_EXPECTED_SIG_NAMES = {
    0: "input_ids",
    _STATE0_ROOT: "gdn_state_0",
    _STATE1_ROOT: "gdn_state_1",
    _LOGITS_ROOT: "logits",
    16: "next_token",
    _RDATA_ROOT: "rdata",
    _WS_ROOT: "workspace",
    _OFFSETS_ROOT: "_flagmega_function_offsets",
}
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
    _QSA_RANK_WS_ROOT: "qsa_rank_workspace",
}
_PLE_SIG_NAMES = {
    _PLE_ROWS_ROOT: "ple_rows_1",
}

_LINEAR_POINTER_BINDINGS = (
    (0, _STATE0_ROOT, "bfloat16"),
    (1, _STATE1_ROOT, "float32"),
)
_LINEAR_ARG_BINDINGS = (
    (3, _OFFSETS_ROOT),
    (4, _RDATA_ROOT),
    (5, _WS_ROOT),
)
_LINEAR_BOUND_SOURCES = tuple((p, s) for p, s, _ in _LINEAR_POINTER_BINDINGS) + _LINEAR_ARG_BINDINGS

_QSA_POINTER_BINDINGS = (
    (0, 3, "bfloat16"),
    (1, 4, "int32"),
    (2, 5, "int32"),
    (3, 6, "int64"),
    (4, 7, "int32"),
    (6, 8, "bfloat16"),
    (7, 9, "int32"),
    (8, 10, "int32"),
    (9, 11, "int64"),
    (10, 12, "int32"),
    (12, _QSA_RANK_WS_ROOT, "uint8"),
)
_QSA_ARG_BINDINGS = (
    (13, _OFFSETS_ROOT),
    (14, _RDATA_ROOT),
    (15, _WS_ROOT),
)
_QSA_BOUND_SOURCES = tuple((p, s) for p, s, _ in _QSA_POINTER_BINDINGS) + _QSA_ARG_BINDINGS

_PLE_ROWS_K = 2048
_PLE_ROWS_BYTES = _PLE_ROWS_K * 2
_LOGITS_N = 248320
_LOGITS_OUT_BYTES = _LOGITS_N * 4

# Top-level main entries index rdata as BF16 element offsets (convert * 2 to bytes).
_RDATA_OFFSET_60_BYTES = 778814208 * 2  # 1,557,628,416 B
_RDATA_OFFSET_72_BYTES = 795591552 * 2  # 1,591,183,104 B
_RDATA_OFFSET_158_BYTES = 11285277440 * 2  # 22,570,554,880 B
_RDATA_OFFSET_160_BYTES = 11287374592 * 2  # 22,574,749,184 B
_RDATA_OFFSET_165_BYTES = 11289471744 * 2  # 22,578,943,488 B
_U64_LIMIT = 1 << 64

_KIND_LINEAR = "linear"
_KIND_QSA = "qsa"
_KIND_MAIN = "main"


@dataclass(frozen=True)
class _EntrySpec:
    entry_id: int
    entry_symbol: str
    expected_call: str
    kind: str
    grid: tuple[int, int, int]
    K: int
    N: int
    out_elem_bytes: int
    rdata_const_bytes: int
    ws_x_bytes: int
    ws_out_bytes: int
    allowed_cfgs: tuple[int, ...] = _EXTRA_VALID_CFGS
    x_is_ple_rows: bool = False
    is_logits: bool = False


_ENTRY_SPECS: dict[int, _EntrySpec] = {
    # --- decode_linear_gguf_0 (30 layers) ---
    6: _EntrySpec(
        entry_id=6,
        entry_symbol="flagmega_main_program_6",
        expected_call=CALLS["LINEAR_ATTN_HC_DOWN_VECTORIZED_COMPUTE"],
        kind=_KIND_LINEAR,
        grid=(33, 1, 1),
        K=8192,
        N=264,
        out_elem_bytes=2,
        rdata_const_bytes=528753664,
        ws_x_bytes=16768 * 2,
        ws_out_bytes=35200 * 2,
        allowed_cfgs=_EXTRA_VALID_CFGS,
    ),
    8: _EntrySpec(
        entry_id=8,
        entry_symbol="flagmega_main_program_8",
        expected_call=CALLS["LINEAR_ATTN_HC_UP_VECTORIZED_COMPUTE"],
        kind=_KIND_LINEAR,
        grid=(128, 1, 1),
        K=256,
        N=8192,
        out_elem_bytes=2,
        rdata_const_bytes=470033408,
        ws_x_bytes=8576 * 2,
        ws_out_bytes=0,
        allowed_cfgs=_ORIG_VALID_CFGS,
    ),
    13: _EntrySpec(
        entry_id=13,
        entry_symbol="flagmega_main_program_13",
        expected_call=CALLS["LINEAR_QKVZ_VECTORIZED_COMPUTE"],
        kind=_KIND_LINEAR,
        grid=(192, 1, 1),
        K=2048,
        N=12288,
        out_elem_bytes=2,
        rdata_const_bytes=478422016,
        ws_x_bytes=128 * 2,
        ws_out_bytes=2176 * 2,
        allowed_cfgs=_ORIG_VALID_CFGS,
    ),
    21: _EntrySpec(
        entry_id=21,
        entry_symbol="flagmega_main_program_21",
        expected_call=CALLS["LINEAR_ATTENTION_OUTPUT_VECTORIZED_COMPUTE"],
        kind=_KIND_LINEAR,
        grid=(32, 1, 1),
        K=4096,
        N=2048,
        out_elem_bytes=2,
        rdata_const_bytes=453256192,
        ws_x_bytes=22912 * 2,
        ws_out_bytes=16384 * 2,
        allowed_cfgs=_ORIG_VALID_CFGS,
    ),
    28: _EntrySpec(
        entry_id=28,
        entry_symbol="flagmega_main_program_28",
        expected_call=CALLS["LINEAR_MLP_HC_DOWN_VECTORIZED_COMPUTE"],
        kind=_KIND_LINEAR,
        grid=(33, 1, 1),
        K=8192,
        N=264,
        out_elem_bytes=2,
        rdata_const_bytes=533079040,
        ws_x_bytes=43008 * 2,
        ws_out_bytes=8448 * 2,
        allowed_cfgs=_EXTRA_VALID_CFGS,
    ),
    35: _EntrySpec(
        entry_id=35,
        entry_symbol="flagmega_main_program_35",
        expected_call=CALLS["LINEAR_MLP_HC_UP_VECTORIZED_COMPUTE"],
        kind=_KIND_LINEAR,
        grid=(128, 1, 1),
        K=256,
        N=8192,
        out_elem_bytes=2,
        rdata_const_bytes=474227712,
        ws_x_bytes=8192 * 2,
        ws_out_bytes=0,
        allowed_cfgs=_ORIG_VALID_CFGS,
    ),
    # --- decode_qsa_gguf_3 (10 layers) ---
    82: _EntrySpec(
        entry_id=82,
        entry_symbol="flagmega_main_program_82",
        expected_call=CALLS["QSA_ATTN_HC_DOWN_VECTORIZED_COMPUTE"],
        kind=_KIND_QSA,
        grid=(33, 1, 1),
        K=8192,
        N=264,
        out_elem_bytes=2,
        rdata_const_bytes=518529024,
        ws_x_bytes=16512 * 2,
        ws_out_bytes=360704 * 2,
        allowed_cfgs=_EXTRA_VALID_CFGS,
    ),
    84: _EntrySpec(
        entry_id=84,
        entry_symbol="flagmega_main_program_84",
        expected_call=CALLS["QSA_ATTN_HC_UP_VECTORIZED_COMPUTE"],
        kind=_KIND_QSA,
        grid=(128, 1, 1),
        K=256,
        N=8192,
        out_elem_bytes=2,
        rdata_const_bytes=507518976,
        ws_x_bytes=8192 * 2,
        ws_out_bytes=0,
        allowed_cfgs=_EXTRA_VALID_CFGS,
    ),
    89: _EntrySpec(
        entry_id=89,
        entry_symbol="flagmega_main_program_89",
        expected_call=CALLS["QSA_RAW_KEY_VECTORIZED_COMPUTE"],
        kind=_KIND_QSA,
        grid=(2, 1, 1),
        K=2048,
        N=128,
        out_elem_bytes=2,
        rdata_const_bytes=518004736,
        ws_x_bytes=3072 * 2,
        ws_out_bytes=0,
        allowed_cfgs=_EXTRA_VALID_CFGS,
    ),
    91: _EntrySpec(
        entry_id=91,
        entry_symbol="flagmega_main_program_91",
        expected_call=CALLS["QSA_INDEX_QUERY_VECTORIZED_COMPUTE"],
        kind=_KIND_QSA,
        grid=(8, 1, 1),
        K=2048,
        N=512,
        out_elem_bytes=2,
        rdata_const_bytes=515907584,
        ws_x_bytes=3072 * 2,
        ws_out_bytes=2560 * 2,
        allowed_cfgs=_EXTRA_VALID_CFGS,
    ),
    96: _EntrySpec(
        entry_id=96,
        entry_symbol="flagmega_main_program_96",
        expected_call=CALLS["QSA_KEY_VECTORIZED_COMPUTE"],
        kind=_KIND_QSA,
        grid=(8, 1, 1),
        K=2048,
        N=512,
        out_elem_bytes=2,
        rdata_const_bytes=486547456,
        ws_x_bytes=3072 * 2,
        ws_out_bytes=2560 * 2,
        allowed_cfgs=_EXTRA_VALID_CFGS,
    ),
    101: _EntrySpec(
        entry_id=101,
        entry_symbol="flagmega_main_program_101",
        expected_call=CALLS["QSA_VALUE_VECTORIZED_COMPUTE"],
        kind=_KIND_QSA,
        grid=(8, 1, 1),
        K=2048,
        N=512,
        out_elem_bytes=2,
        rdata_const_bytes=488644608,
        ws_x_bytes=3072 * 2,
        ws_out_bytes=512 * 2,
        allowed_cfgs=_EXTRA_VALID_CFGS,
    ),
    103: _EntrySpec(
        entry_id=103,
        entry_symbol="flagmega_main_program_103",
        expected_call=CALLS["QSA_QG_VECTORIZED_COMPUTE"],
        kind=_KIND_QSA,
        grid=(128, 1, 1),
        K=2048,
        N=8192,
        out_elem_bytes=2,
        rdata_const_bytes=452993024,
        ws_x_bytes=3072 * 2,
        ws_out_bytes=278656 * 2,
        allowed_cfgs=_EXTRA_VALID_CFGS,
    ),
    116: _EntrySpec(
        entry_id=116,
        entry_symbol="flagmega_main_program_116",
        expected_call=CALLS["QSA_ATTENTION_OUTPUT_VECTORIZED_COMPUTE"],
        kind=_KIND_QSA,
        grid=(32, 1, 1),
        K=4096,
        N=2048,
        out_elem_bytes=2,
        rdata_const_bytes=490741760,
        ws_x_bytes=4096 * 2,
        ws_out_bytes=12288 * 2,
        allowed_cfgs=_EXTRA_VALID_CFGS,
    ),
    123: _EntrySpec(
        entry_id=123,
        entry_symbol="flagmega_main_program_123",
        expected_call=CALLS["QSA_MLP_HC_DOWN_VECTORIZED_COMPUTE"],
        kind=_KIND_QSA,
        grid=(33, 1, 1),
        K=8192,
        N=264,
        out_elem_bytes=2,
        rdata_const_bytes=522854400,
        ws_x_bytes=39168 * 2,
        ws_out_bytes=640 * 2,
        allowed_cfgs=_EXTRA_VALID_CFGS,
    ),
    130: _EntrySpec(
        entry_id=130,
        entry_symbol="flagmega_main_program_130",
        expected_call=CALLS["QSA_MLP_HC_UP_VECTORIZED_COMPUTE"],
        kind=_KIND_QSA,
        grid=(128, 1, 1),
        K=256,
        N=8192,
        out_elem_bytes=2,
        rdata_const_bytes=511713280,
        ws_x_bytes=128 * 2,
        ws_out_bytes=384 * 2,
        allowed_cfgs=_EXTRA_VALID_CFGS,
    ),
    # --- top-level main programs (1 invocation each) ---
    60: _EntrySpec(
        entry_id=60,
        entry_symbol="flagmega_main_program_60",
        expected_call="n116.vectorized.compute",
        kind=_KIND_MAIN,
        grid=(128, 1, 1),
        K=_PLE_ROWS_K,
        N=8192,
        out_elem_bytes=2,
        rdata_const_bytes=_RDATA_OFFSET_60_BYTES,
        ws_x_bytes=0,
        ws_out_bytes=16384 * 2,
        allowed_cfgs=_EXTRA_VALID_CFGS,
        x_is_ple_rows=True,
    ),
    72: _EntrySpec(
        entry_id=72,
        entry_symbol="flagmega_main_program_72",
        expected_call="layer_1_ple_value.vectorized.compute",
        kind=_KIND_MAIN,
        grid=(32, 1, 1),
        K=_PLE_ROWS_K,
        N=2048,
        out_elem_bytes=2,
        rdata_const_bytes=_RDATA_OFFSET_72_BYTES,
        ws_x_bytes=0,
        ws_out_bytes=8192 * 2,
        allowed_cfgs=_EXTRA_VALID_CFGS,
        x_is_ple_rows=True,
    ),
    158: _EntrySpec(
        entry_id=158,
        entry_symbol="flagmega_main_program_158",
        expected_call="hyper_connection_mixer_down.vectorized.compute",
        kind=_KIND_MAIN,
        grid=(4, 1, 1),
        K=8192,
        N=256,
        out_elem_bytes=2,
        rdata_const_bytes=_RDATA_OFFSET_158_BYTES,
        ws_x_bytes=16384 * 2,
        ws_out_bytes=0,
        allowed_cfgs=_EXTRA_VALID_CFGS,
    ),
    160: _EntrySpec(
        entry_id=160,
        entry_symbol="flagmega_main_program_160",
        expected_call="hyper_connection_mixer_up.vectorized.compute",
        kind=_KIND_MAIN,
        grid=(128, 1, 1),
        K=256,
        N=8192,
        out_elem_bytes=2,
        rdata_const_bytes=_RDATA_OFFSET_160_BYTES,
        ws_x_bytes=8192 * 2,
        ws_out_bytes=0,
        allowed_cfgs=_EXTRA_VALID_CFGS,
    ),
    165: _EntrySpec(
        entry_id=165,
        entry_symbol="flagmega_main_program_165",
        expected_call="logits.vectorized.compute",
        kind=_KIND_MAIN,
        grid=(3880, 1, 1),
        K=2048,
        N=_LOGITS_N,
        out_elem_bytes=4,
        rdata_const_bytes=_RDATA_OFFSET_165_BYTES,
        ws_x_bytes=0,
        ws_out_bytes=0,
        allowed_cfgs=_ORIG_VALID_CFGS,
        is_logits=True,
    ),
}

_LINEAR_ENTRIES = frozenset(eid for eid, spec in _ENTRY_SPECS.items() if spec.kind == _KIND_LINEAR)
_QSA_ENTRIES = frozenset(eid for eid, spec in _ENTRY_SPECS.items() if spec.kind == _KIND_QSA)
_MAIN_ENTRIES = frozenset(eid for eid, spec in _ENTRY_SPECS.items() if spec.kind == _KIND_MAIN)


@dataclass
class GemvStats:
    """Diagnostic counters and live toggle (`enabled`) for decode GEMV hooks.

    `launched` counts every native `q4_gemv` invocation across all selected
    entries (both eager calls and CUDA graph captures). `captured` counts the
    subset recorded while a stream is capturing a CUDA graph; subsequent
    GPU-only `graph.replay()` executions do not re-enter Python.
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
class _GemvOp:
    entry_id: int
    layer_id: int
    cfg: int
    K: int
    N: int
    expected_grid: tuple[int, int, int]
    w_off: int
    w_bytes: int
    x_off: int
    x_bytes: int
    out_off: int
    out_bytes: int
    xw_align: int
    out_align: int
    x_is_ple_rows: bool
    out_is_logits: bool


def _normalize_configs(configs: Mapping[int, int]) -> dict[int, int]:
    if not isinstance(configs, Mapping):
        raise TypeError(f"configs must be a mapping of entry_id -> cfg; got {type(configs).__name__}")
    out: dict[int, int] = {}
    for entry_id, cfg in configs.items():
        if not _is_int(entry_id) or entry_id not in _ENTRY_SPECS:
            raise ValueError(f"unsupported GEMV entry {entry_id!r}; expected subset of {sorted(_ENTRY_SPECS)}")
        allowed = _ENTRY_SPECS[entry_id].allowed_cfgs
        if not _is_int(cfg) or cfg not in allowed:
            raise ValueError(f"invalid cfg {cfg!r} for entry #{entry_id}; expected one of {allowed}")
        out[entry_id] = cfg
    return out


def _load_library(path: Path, *, mma_bf16: bool = False):
    cdll = ctypes.CDLL(str(path))
    if mma_bf16:
        pfn = cdll.q4_bf16_gemv_mma
        pfn.argtypes = (
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        )
        pfn.restype = ctypes.c_int
        return cdll, pfn, True
    pfn = cdll.q4_gemv
    pfn.argtypes = (
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
    )
    pfn.restype = ctypes.c_int
    return cdll, pfn, False


def _ranges_overlap(a0: int, a_bytes: int, b0: int, b_bytes: int) -> bool:
    a1 = a0 + a_bytes
    b1 = b0 + b_bytes
    if a1 < a0 or b1 < b0 or a1 >= _U64_LIMIT or b1 >= _U64_LIMIT:
        return True
    return a0 < b1 and b0 < a1


def _check_rdata_op(b: _CudaBuffer, op: _GemvOp) -> bool:
    return (
        b.dtype in _RAW_POOL_DTYPES
        and _in_bounds(op.w_off, op.w_bytes, b.nbytes, op.xw_align)
        and (b.ptr + op.w_off) % op.xw_align == 0
    )


def _check_ws_op(b: _CudaBuffer, op: _GemvOp) -> bool:
    if b.dtype not in _RAW_POOL_DTYPES:
        return False
    if not op.x_is_ple_rows and (
        not _in_bounds(op.x_off, op.x_bytes, b.nbytes, op.xw_align) or (b.ptr + op.x_off) % op.xw_align != 0
    ):
        return False
    return op.out_is_logits or (
        _in_bounds(op.out_off, op.out_bytes, b.nbytes, op.out_align) and (b.ptr + op.out_off) % op.out_align == 0
    )


def _check_ple_rows(b: _CudaBuffer, raw: object, xw_align: int) -> bool:
    if b.dtype != "bfloat16" or b.ptr % xw_align != 0 or b.nbytes < _PLE_ROWS_BYTES:
        return False
    shape = _read_shape(raw)
    return not (shape is not None and (not shape or shape[-1] != _PLE_ROWS_K or any(d != 1 for d in shape[:-1])))


def _check_logits(b: _CudaBuffer, raw: object) -> bool:
    if b.dtype != "float32" or b.ptr % 4 != 0 or b.nbytes < _LOGITS_OUT_BYTES:
        return False
    shape = _read_shape(raw)
    return not (shape is not None and (not shape or shape[-1] != _LOGITS_N or any(d != 1 for d in shape[:-1])))


def _check_gemv_metadata(runtime, specs, torch, dev, selected: Mapping[int, int]):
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
    expected_sig = dict(_EXPECTED_SIG_NAMES)
    if any(eid in _QSA_ENTRIES for eid in selected):
        expected_sig.update(_QSA_SIG_NAMES)
    if any(_ENTRY_SPECS[eid].x_is_ple_rows for eid in selected):
        expected_sig.update(_PLE_SIG_NAMES)
    cg_sig = cg.get("signature_arguments")
    sig = cg_sig if cg_sig is not None else (rb.get("signature") if isinstance(rb, Mapping) else None)
    valid_lens = (_EXPECTED_SIG_LEN,) if cg_sig is not None else (_EXPECTED_SIG_LEN - 1, _EXPECTED_SIG_LEN)
    if (
        not isinstance(sig, Sequence)
        or isinstance(sig, (str, bytes))
        or len(sig) not in valid_lens
        or "dim_tokens" in sig
        or any(sig[i] != n for i, n in expected_sig.items() if i < len(sig))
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


def _plan_single_gemv(
    espec: _EntrySpec,
    spec: Mapping,
    cg,
    cfg: int,
    vals: Sequence[int] | None,
    exp_sdyn: Mapping[str, set[int]],
    seen_lin: dict[int, set[int]],
    seen_qsa: dict[int, set[int]],
    seen_main: dict[int, int],
) -> tuple[_GemvOp | None, str | None]:
    eid = espec.entry_id
    xw_align = 8 if cfg == 2 else 16
    grid, calls = spec.get("grid"), spec.get("calls")
    bnds, sdyn = spec.get("argument_bindings"), spec.get("dynamic_argument_indices")
    expected_bnds_len = _EXPECTED_SIG_LEN if espec.kind == _KIND_MAIN else (17 if espec.kind == _KIND_QSA else 7)
    if (
        spec.get("requires_grid_wide_sync", False)
        or spec.get("dynamic_grid_expressions") is not None
        or not _valid_grid(grid, espec.grid)
        or spec.get("num_warps", cg.get("num_warps")) != _EXPECTED_NUM_WARPS
        or (calls is not None and list(calls) != [espec.expected_call])
        or not isinstance(bnds, Sequence)
        or isinstance(bnds, (str, bytes))
        or len(bnds) != expected_bnds_len
        or not all(isinstance(b, Mapping) for b in bnds)
        or not isinstance(sdyn, Sequence)
        or isinstance(sdyn, (str, bytes))
        or not all(_is_int(i) for i in sdyn)
    ):
        return None, f"invalid_entry{eid}_spec"
    x_bytes, w_bytes, out_bytes = espec.K * 2, espec.K * espec.N * 2, espec.N * espec.out_elem_bytes
    if espec.kind == _KIND_MAIN:
        if any(bnds[p].get("kind") != "argument" or bnds[p].get("source") != p for p in range(_EXPECTED_SIG_LEN)):
            return None, f"invalid_entry{eid}_bindings"
        if len(sdyn) != len(set(sdyn)) or set(sdyn) != exp_sdyn[_KIND_MAIN]:
            return None, f"invalid_entry{eid}_dynamic"
        if seen_main[eid] != 0:
            return None, f"duplicate_entry{eid}_spec"
        x_off = 0 if espec.x_is_ple_rows else espec.ws_x_bytes
        out_off = 0 if espec.is_logits else espec.ws_out_bytes
        if not espec.x_is_ple_rows and not espec.is_logits and _ranges_overlap(out_off, out_bytes, x_off, x_bytes):
            return None, f"workspace_overlap_entry{eid}_layer-1"
        seen_main[eid] = 1
        return _GemvOp(
            eid,
            -1,
            cfg,
            espec.K,
            espec.N,
            espec.grid,
            espec.rdata_const_bytes,
            w_bytes,
            x_off,
            x_bytes,
            out_off,
            out_bytes,
            xw_align,
            4 if espec.is_logits else 2,
            espec.x_is_ple_rows,
            espec.is_logits,
        ), None
    if espec.kind == _KIND_QSA:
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
        if len(sdyn) != len(set(sdyn)) or set(sdyn) != exp_sdyn[_KIND_QSA] or lid in seen_qsa[eid]:
            return None, f"invalid_entry{eid}_layer_or_dynamic"
        assert vals is not None
        rdata_frame = _QSA_RDATA_BASE_BYTES + ((coff - _QSA_OFFSET_BASE) // _QSA_OFFSET_STEP) * _QSA_RDATA_STRIDE_BYTES
        ws_off = vals[coff + _QSA_WS_OFFSET_SLOT]
        if (
            rdata_frame < 0
            or rdata_frame % 256 != 0
            or vals[coff + _QSA_RDATA_OFFSET_SLOT] != rdata_frame
            or ws_off < 0
            or ws_off % 256 != 0
        ):
            return None, f"invalid_entry{eid}_offset"
        seen_qsa[eid].add(lid)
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
        if len(sdyn) != len(set(sdyn)) or set(sdyn) != exp_sdyn[_KIND_LINEAR] or lid in seen_lin[eid]:
            return None, f"invalid_entry{eid}_layer_or_dynamic"
        assert vals is not None
        rdata_frame, ws_off = vals[coff + _LINEAR_RDATA_OFFSET_SLOT], vals[coff + _LINEAR_WS_OFFSET_SLOT]
        if rdata_frame < 0 or rdata_frame % 256 != 0 or ws_off < 0 or ws_off % 256 != 0:
            return None, f"invalid_entry{eid}_offset"
        seen_lin[eid].add(lid)
    w_off, x_off, out_off = (
        rdata_frame + espec.rdata_const_bytes,
        ws_off + espec.ws_x_bytes,
        ws_off + espec.ws_out_bytes,
    )
    if _ranges_overlap(out_off, out_bytes, x_off, x_bytes):
        return None, f"workspace_overlap_entry{eid}_layer{lid}"
    return _GemvOp(
        eid,
        lid,
        cfg,
        espec.K,
        espec.N,
        espec.grid,
        w_off,
        w_bytes,
        x_off,
        x_bytes,
        out_off,
        out_bytes,
        xw_align,
        2,
        False,
        False,
    ), None


def _validate_gemv_roots(
    arguments,
    ops: Mapping[int, _GemvOp],
    dyn_pos,
    vals,
    need_offsets: bool,
    need_ple: bool,
    need_logits: bool,
    torch,
    dev,
):
    roots = [_RDATA_ROOT, _WS_ROOT]
    if need_offsets:
        roots.append(_OFFSETS_ROOT)
    if need_ple:
        roots.append(_PLE_ROWS_ROOT)
    if need_logits:
        roots.append(_LOGITS_ROOT)
    extracted: dict[int, _CudaBuffer] = {}
    ple_raw: object = None
    for ridx in roots:
        raw = arguments[ridx]
        buf = _extract_cuda_buffer(raw, torch, dev)
        if buf is None:
            return None, f"invalid_root_buffer_{ridx}"
        extracted[ridx] = buf
        if ridx == _OFFSETS_ROOT:
            assert vals is not None
            if not _check_offsets(buf, len(vals)):
                return None, f"root_bounds_failed_21: dtype={buf.dtype}, bytes={buf.nbytes}, need={len(vals) * 8}"
        elif ridx == _PLE_ROWS_ROOT:
            ple_raw = raw
        elif ridx == _LOGITS_ROOT and not _check_logits(buf, raw):
            return (
                None,
                f"root_bounds_failed_15_entry165: shape={_read_shape(raw)}, dtype={buf.dtype}, bytes={buf.nbytes}",
            )
    rd_buf, ws_buf = extracted[_RDATA_ROOT], extracted[_WS_ROOT]
    ple_buf, logits_buf = extracted.get(_PLE_ROWS_ROOT), extracted.get(_LOGITS_ROOT)
    for op in ops.values():
        if not _check_rdata_op(rd_buf, op):
            return None, f"root_bounds_failed_18_entry{op.entry_id}_layer{op.layer_id}"
        if not _check_ws_op(ws_buf, op):
            return None, f"root_bounds_failed_19_entry{op.entry_id}_layer{op.layer_id}"
        if op.x_is_ple_rows and (ple_buf is None or not _check_ple_rows(ple_buf, ple_raw, op.xw_align)):
            return None, f"root_bounds_failed_13_entry{op.entry_id}"
        x_ptr = ple_buf.ptr if op.x_is_ple_rows and ple_buf is not None else ws_buf.ptr + op.x_off
        w_ptr = rd_buf.ptr + op.w_off
        out_ptr = logits_buf.ptr if op.out_is_logits and logits_buf is not None else ws_buf.ptr + op.out_off
        if _ranges_overlap(out_ptr, op.out_bytes, x_ptr, op.x_bytes) or _ranges_overlap(
            out_ptr, op.out_bytes, w_ptr, op.w_bytes
        ):
            return None, f"root_overlap_entry{op.entry_id}_layer{op.layer_id}"
    return {ridx: buf for ridx, buf in extracted.items() if ridx != _OFFSETS_ROOT and ridx not in dyn_pos}, None


def _validate_and_plan(runtime, specs, arguments, torch, dev, selected: Mapping[int, int]):
    cg, err = _check_gemv_metadata(runtime, specs, torch, dev, selected)
    if cg is None:
        return None, err
    need_linear = any(eid in _LINEAR_ENTRIES for eid in selected)
    need_qsa = any(eid in _QSA_ENTRIES for eid in selected)
    need_offsets = need_linear or need_qsa
    need_ple = any(_ENTRY_SPECS[eid].x_is_ple_rows for eid in selected)
    need_logits = any(_ENTRY_SPECS[eid].is_logits for eid in selected)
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
    vals: Sequence[int] | None = None
    if need_offsets:
        if _OFFSETS_ROOT in dyn_pos:
            return None, "dynamic_offset_table"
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
        min_len = _MIN_QSA_OFFSET_TABLE_LEN if need_qsa else _MIN_LINEAR_OFFSET_TABLE_LEN
        if (
            tbl.get("dtype") != "int64"
            or tbl.get("name") != "_flagmega_function_offsets"
            or tbl.get("linear_symbol") is not None
            or tbl.get("linear_strides") is not None
            or not isinstance(vals, Sequence)
            or isinstance(vals, (str, bytes))
            or len(vals) < min_len
            or not all(_is_int(v) and v >= 0 for v in vals)
        ):
            return None, "invalid_offset_table_entries"

    exp_sdyn = {
        _KIND_LINEAR: {pos for pos, src in _LINEAR_BOUND_SOURCES if src in dyn_pos},
        _KIND_QSA: {pos for pos, src in _QSA_BOUND_SOURCES if src in dyn_pos},
        _KIND_MAIN: {pos for pos in range(_EXPECTED_SIG_LEN) if pos in dyn_pos},
    }
    sym_to_spec = {_ENTRY_SPECS[eid].entry_symbol: _ENTRY_SPECS[eid] for eid in selected}
    ops: dict[int, _GemvOp] = {}
    seen_lin: dict[int, set[int]] = {eid: set() for eid in selected if eid in _LINEAR_ENTRIES}
    seen_qsa: dict[int, set[int]] = {eid: set() for eid in selected if eid in _QSA_ENTRIES}
    seen_main: dict[int, int] = {eid: 0 for eid in selected if eid in _MAIN_ENTRIES}
    for idx, spec in enumerate(specs):
        if not isinstance(spec, Mapping):
            continue
        espec = sym_to_spec.get(spec.get("entry_symbol"))
        if espec is None:
            continue
        op, op_err = _plan_single_gemv(
            espec, spec, cg, selected[espec.entry_id], vals, exp_sdyn, seen_lin, seen_qsa, seen_main
        )
        if op_err is not None or op is None:
            return None, op_err
        ops[idx] = op

    if any(layers != set(range(_NUM_LINEAR_LAYERS)) for layers in seen_lin.values()):
        return None, "incomplete_coverage_linear"
    if any(layers != set(range(_NUM_QSA_LAYERS)) for layers in seen_qsa.values()):
        return None, "incomplete_coverage_qsa"
    if any(count != 1 for count in seen_main.values()):
        return None, "incomplete_coverage_main"
    if len(arguments) < _EXPECTED_SIG_LEN:
        return None, f"insufficient_arguments: got={len(arguments)}, need={_EXPECTED_SIG_LEN}"
    static_bufs, err = _validate_gemv_roots(
        arguments, ops, dyn_pos, vals, need_offsets, need_ple, need_logits, torch, dev
    )
    if err is not None or static_bufs is None:
        return None, err
    return (len(root_dyn), dyn_pos, static_bufs, ops), None


class _GemvLaunchPeer(NativeSequencePeer):
    sequence_kind = SequenceKind.GEMV

    def __init__(self, wrapped: object, adapter: _GemvAdapter, op: _GemvOp) -> None:
        self._wrapped, self._adapter, self._op = wrapped, adapter, op

    def __getattr__(self, name: str):
        return getattr(self._wrapped, name)

    def launch(self, *args, stream=None, **kwargs) -> None:
        if not self._adapter.try_launch(self._op, args, stream, kwargs):
            self._wrapped.launch(*args, stream=stream, **kwargs)


class _GemvAdapter:
    def __init__(self, runtime, torch, dev, lib_tuple, stats: GemvStats, plan) -> None:
        self._rt_ref = weakref.ref(runtime)
        self._torch, self._dev = torch, dev
        self._cdll, self._pfn = lib_tuple[0], lib_tuple[1]
        self._mma_bf16 = bool(lib_tuple[2]) if len(lib_tuple) > 2 else False
        self.stats = stats
        self._arity, self._dyn_pos, self._static, self._ops = plan
        self._ws_dyn = _WS_ROOT in self._dyn_pos
        self._rd_dyn = _RDATA_ROOT in self._dyn_pos
        self._ple_dyn = _PLE_ROWS_ROOT in self._dyn_pos
        self._logits_dyn = _LOGITS_ROOT in self._dyn_pos
        self._uninstalled = False
        self._peers: dict[int, _GemvLaunchPeer] = {}

    def wrap(self, index: int, program: object) -> object:
        op = self._ops.get(index)
        if op is None:
            return program
        peer = _GemvLaunchPeer(program, self, op)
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

    def _buf(self, ridx: int, args: tuple[object, ...]) -> tuple[_CudaBuffer | None, object]:
        pos = self._dyn_pos.get(ridx)
        if pos is None:
            return self._static.get(ridx), None
        raw = args[pos]
        return _extract_cuda_buffer(raw, self._torch, self._dev), raw

    def try_launch(self, op: _GemvOp, args: tuple[object, ...], stream, kwargs: dict[str, object]) -> bool:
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

        ws, _ = self._buf(_WS_ROOT, args)
        if ws is None or (self._ws_dyn and not _check_ws_op(ws, op)):
            return self._fb(eid, f"invalid_workspace_entry{eid}")
        rd, _ = self._buf(_RDATA_ROOT, args)
        if rd is None or (self._rd_dyn and not _check_rdata_op(rd, op)):
            return self._fb(eid, f"invalid_rdata_entry{eid}")

        if op.x_is_ple_rows:
            ple, ple_raw = self._buf(_PLE_ROWS_ROOT, args)
            if ple is None or (self._ple_dyn and not _check_ple_rows(ple, ple_raw, op.xw_align)):
                return self._fb(eid, f"invalid_ple_rows_entry{eid}")
            x_ptr = ple.ptr
        else:
            x_ptr = ws.ptr + op.x_off

        w_ptr = rd.ptr + op.w_off
        if op.out_is_logits:
            logits, logits_raw = self._buf(_LOGITS_ROOT, args)
            if logits is None or (self._logits_dyn and not _check_logits(logits, logits_raw)):
                return self._fb(eid, "invalid_logits_entry165")
            out_ptr = logits.ptr
            if _ranges_overlap(out_ptr, op.out_bytes, x_ptr, op.x_bytes) or _ranges_overlap(
                out_ptr, op.out_bytes, w_ptr, op.w_bytes
            ):
                return self._fb(eid, "buffer_overlap_entry165")
        else:
            out_ptr = ws.ptr + op.out_off
            if (
                (self._ws_dyn or (op.x_is_ple_rows and self._ple_dyn))
                and _ranges_overlap(out_ptr, op.out_bytes, x_ptr, op.x_bytes)
            ) or ((self._ws_dyn or self._rd_dyn) and _ranges_overlap(out_ptr, op.out_bytes, w_ptr, op.w_bytes)):
                return self._fb(eid, f"buffer_overlap_entry{eid}")

        if self._mma_bf16:
            rc = self._pfn(
                op.K,
                op.N,
                1 if op.out_is_logits else 0,
                1,
                ctypes.c_void_p(x_ptr),
                ctypes.c_void_p(0),
                ctypes.c_void_p(w_ptr),
                ctypes.c_void_p(out_ptr),
                ctypes.c_void_p(0),
                ctypes.c_void_p(sh),
            )
        else:
            rc = self._pfn(
                op.K,
                op.N,
                ctypes.c_void_p(x_ptr),
                ctypes.c_void_p(w_ptr),
                ctypes.c_void_p(out_ptr),
                ctypes.c_void_p(sh),
                op.cfg,
            )
        if rc != 0:
            raise RuntimeError(
                f"MR100 q4_gemv failed (entry={eid}, layer={op.layer_id}, K={op.K}, N={op.N}, cfg={op.cfg}, rc={rc})"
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


def _prepare_gemv_adapter(
    runtime, specs, arguments, *, device, lib_tuple, selected: Mapping[int, int], stats: GemvStats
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
    plan, reason = _validate_and_plan(runtime, specs, arguments, torch, dev, selected)
    if plan is None:
        stats.prepare_skips += 1
        stats.skip_reason = reason or "contract_validation_failed"
        return None
    stats.skip_reason = None
    return _GemvAdapter(runtime, torch, dev, lib_tuple, stats, plan)


@contextmanager
def install_gemv(lib_path: str | PathLike[str], configs: dict[int, int]) -> Iterator[GemvStats]:
    """Temporarily hook selected MR-V100 decode GEMV entries to `q4_gemv`.

    Args:
        lib_path: Path to compiled `libq4_gemv.so` exporting `q4_gemv(K, N, x, w, out, stream, cfg)`.
        configs: Mapping `entry_id -> cfg` for any subset of the 21 supported decode GEMV entries:
            - Original `{8, 13, 21, 35, 165}` accept `cfg` in `{0, 1, 2, 3}`.
            - Extended `{6, 28, 60, 72, 82, 84, 89, 91, 96, 101, 103, 116, 123, 130, 158, 160}`
              accept `cfg == 2` only.
            Only entries present in `configs` are hooked.

    Yields:
        `GemvStats` with live `enabled` toggle, registration/launch/capture/fallback counters,
        per-entry breakdowns, and prepare/fallback rejection diagnostics.
    """
    selected = _normalize_configs(configs)
    resolved = Path(lib_path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"MR100 decode GEMV native library not found: {resolved}")
    lib_tuple = _load_library(resolved)
    stats = GemvStats(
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

    refs: list[weakref.ref[_GemvAdapter]] = []
    from flagmega.runtime.backends.triton import runtime as triton_rt

    prev_prepare = triton_rt.prepare_native_prefill
    active = True

    def _hooked_prepare(runtime, specs, arguments, *, device):
        base = prev_prepare(runtime, specs, arguments, device=device)
        if not active:
            return base
        gemv = _prepare_gemv_adapter(
            runtime,
            specs,
            arguments,
            device=device,
            lib_tuple=lib_tuple,
            selected=selected,
            stats=stats,
        )
        if gemv is None:
            return base
        refs.append(weakref.ref(gemv))
        return gemv if base is None else _CompositeAdapter(base, gemv)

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
