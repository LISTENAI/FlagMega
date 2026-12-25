# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Opt-in MR-V100 native C++ prefill, QSA decode, and HC decode adapter for Triton.

Usage
-----
Enable prefill only (default):

    with native_prefill(lib_path) as stats:
        ...

Enable prefill with QSA and/or HC decode using the same library:

    with native_prefill(lib_path, qsa_decode=True, hc_decode=True) as stats:
        ...  # `stats.qsa_decode` and `stats.hc_decode` track decode stats

Enable HC decode only:

    with native_prefill(lib_path, dense=False, moe=False, hc_decode=True) as stats:
        ...
"""

from __future__ import annotations

import ctypes
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING

from flagmega.abi.programs import g32_decode
from flagmega.runtime.entries.tensor_abi import _torch

from .mr100_adapters.batched_decode import MR100BatchedDecodeRunner as MR100BatchedDecodeRunner

if TYPE_CHECKING:
    from .mr100_attention import NativeAttentionStats
    from .mr100_groups import Mr100ExtraGroups, NativeExtraGroupsStats
    from .mr100_hc import HcDecodeLibrary, NativeHcDecodeStats
    from .mr100_qsa import NativeQsaDecodeStats, QsaDecodeLibrary

_EXPECTED_SCHEMA = "flagmega.kernel-programs/v6-structured"
_EXPECTED_PLATFORM = "iluvatar-mr100"
_EXPECTED_DEVICE_PREFIX = "Iluvatar MR-V100"
_EXPECTED_KERNEL_COUNT = 3049
_PREFILL_TOKENS = 2048

_RDATA_ROOT_INDEX = 18
_WORKSPACE_ROOT_INDEX = 19
_TOKENS_ROOT_INDEX = 22

_SCRATCH_ELEMENTS = 1 << 20
_LINEAR_BASE_BYTES = 32768
_QSA_BASE_BYTES = 131072
_QSA_WEIGHTS_BASE = 2680345856
_QSA_WEIGHTS_STRIDE = 2151126784
_QSA_WORKSPACE_FRAME = 49408

_LINEAR_LAYERS = frozenset(range(0, 146, 5))
_QSA_LAYERS = frozenset(range(150, 170, 2))
_MIN_OFFSET_TABLE_LEN = 150

_BF16_BYTES = 2
_FP32_BYTES = 4
_INT64_BYTES = 8

_MOE_EXPANDED_TOKENS = 16384
_MOE_HIDDEN = 2048
_MOE_INTERMEDIATE = 512
_MOE_IDS_COL = 14848
_MOE_RAW_X_COL = 57344
_MOE_WEIGHT_BYTES = 256 * (_MOE_HIDDEN * _MOE_INTERMEDIATE // 32) * 18
_MOE_IDS_BYTES = _MOE_EXPANDED_TOKENS * _INT64_BYTES
_MOE_RAW_X_BYTES = _PREFILL_TOKENS * _MOE_HIDDEN * _BF16_BYTES
_MOE_GATE_X_BYTES = _MOE_EXPANDED_TOKENS * _MOE_HIDDEN * _BF16_BYTES
_MOE_GATE_Y_BYTES = _MOE_EXPANDED_TOKENS * _MOE_INTERMEDIATE * _BF16_BYTES
_MOE_DOWN_X_BYTES = _MOE_GATE_Y_BYTES
_MOE_DOWN_Y_BYTES = _MOE_EXPANDED_TOKENS * _MOE_HIDDEN * _FP32_BYTES

_PROGRAM_SHA256: dict[str, str] = {
    "flagmega_main_program_12": "e80691ec6fbf646a3e358000a7d0162d1a4966d6b6b1226ecc439adcbc2ff07a",
    "flagmega_main_program_18": "3f01af7bc9feb92b4ccc51e0fec6e5aaebb7c9f1f85e5c9f20b64e3b98651679",
    "flagmega_main_program_29": "b4c8baa52a3912e2a7b86d0812c1593f9fd80d44d63ff4131871df8475fc99df",
    "flagmega_main_program_48": "b7cb81f9403dbc64790cc5cab451d220b7d3a59ace31229308e110e31a967d0c",
    "flagmega_main_program_58": "52ee9e5ad5fb7ebe18abe5462616ae920a8758bc44ca87706c310d9ac4aa0822",
    "flagmega_main_program_59": "3e65903c0980bbbe2bf670aa5055c03bea57cb6d6f96c9f4939958375e275488",
    "flagmega_main_program_106": "0b0d770bb0a3a8724b9cc753d1dbfb1780907c46632221750a566125e40dd97f",
    "flagmega_main_program_126": "f33f9e8ceb604fe330922bc7a8992bf0e84989d7382cf532106e2a2890d7bd52",
    "flagmega_main_program_140": "d83e91f1c2cd8604d9d8987d875edf249b66e6073b41f13bebefdb414a6a2d79",
    "flagmega_main_program_159": "9638231b671cc3b0151085a106c41ca94bd51659850bb13a8b4076092adf9385",
    "flagmega_main_program_169": "6a1fc661746cf33b673d4821faeca9335d70535781831b84bba8b19b6a390fc2",
    "flagmega_main_program_170": "50d947fc3d5943a126697c96d80740cba83a81fbd417f0c7653998b520ed65fc",
}

_MOE_DISPATCH_PROGRAM_SHA256: dict[str, str] = {
    "flagmega_main_program_57": "d6bd56122fb57eccb5ab49ccddf05567c20f985c9563d8399063721ab119fb90",
    "flagmega_main_program_168": "e14469074ad68435ae648a77d00d137aa453664da47493dcab6ae20fd3023539",
}


@dataclass(frozen=True)
class _DenseSpec:
    layer_kind: str
    k: int
    n: int
    delta_bytes: int
    sx: int
    sy: int
    cfg: int
    can_cublas: bool = True


@dataclass(frozen=True)
class _MoeLayerSpec:
    layer_kind: str
    base_bytes: int
    gate_x_col: int
    gate_y_col: int
    down_y_col: int
    gate_delta: int
    up_delta: int


_DENSE_SPECS: dict[str, _DenseSpec] = {
    "flagmega_main_program_12": _DenseSpec("linear", 256, 8192, 470033408, 640, 17024, 2),
    "flagmega_main_program_18": _DenseSpec("linear", 2048, 12288, 478422016, 17024, 19072, 2),
    "flagmega_main_program_29": _DenseSpec("linear", 4096, 2048, 453256192, 19072, 8448, 2),
    "flagmega_main_program_48": _DenseSpec("linear", 256, 8192, 474227712, 16640, 32768, 2),
    "flagmega_main_program_106": _DenseSpec("qsa", 256, 8192, 507518976, 512, 24576, 2),
    "flagmega_main_program_126": _DenseSpec("qsa", 2048, 8192, 452993024, 12672, 20480, 2),
    "flagmega_main_program_140": _DenseSpec("qsa", 4096, 2048, 490741760, 16384, 20480, 2),
    "flagmega_main_program_159": _DenseSpec("qsa", 256, 8192, 511713280, 0, 30720, 2, can_cublas=False),
}

_LINEAR_MOE = _MoeLayerSpec(
    layer_kind="linear",
    base_bytes=_LINEAR_BASE_BYTES,
    gate_x_col=12288,
    gate_y_col=8192,
    down_y_col=6144,
    gate_delta=151266304,
    up_delta=302261248,
)

_QSA_MOE = _MoeLayerSpec(
    layer_kind="qsa",
    base_bytes=_QSA_BASE_BYTES,
    gate_x_col=4096,
    gate_y_col=0,
    down_y_col=2048,
    gate_delta=151003136,
    up_delta=301998080,
)

_MOE_GATE_SPECS: dict[str, _MoeLayerSpec] = {
    "flagmega_main_program_58": _LINEAR_MOE,
    "flagmega_main_program_169": _QSA_MOE,
}

_MOE_DOWN_SPECS: dict[str, _MoeLayerSpec] = {
    "flagmega_main_program_59": _LINEAR_MOE,
    "flagmega_main_program_170": _QSA_MOE,
}

_MOE_DISPATCH_FOR_GATE: dict[str, str] = {
    "flagmega_main_program_58": "flagmega_main_program_57",
    "flagmega_main_program_169": "flagmega_main_program_168",
}

_MOE_GATE_FOR_DISPATCH: dict[str, str] = {
    "flagmega_main_program_57": "flagmega_main_program_58",
    "flagmega_main_program_168": "flagmega_main_program_169",
}

_EXPECTED_DISPATCH_CALLS: frozenset[tuple[str, int]] = frozenset(
    [("flagmega_main_program_57", layer) for layer in _LINEAR_LAYERS]
    + [("flagmega_main_program_168", layer) for layer in _QSA_LAYERS]
)

_POSITIONAL_BINDING_KEYS = frozenset(
    {
        "position",
        "param_index",
        "arg_pos",
        "arg_position",
        "slot",
        "target_index",
        "name",
        "param",
        "param_name",
        "parameter",
        "arg_name",
    }
)
_SEMANTIC_BINDING_NAMES = frozenset({"workspace", "dim_tokens", "tokens"})
_MATCHED_SPEC_METADATA_KEYS = (
    "offset_table_index",
    "function_offset_table_index",
    "function_offset_table",
)

_EXPECTED_LINEAR_SYMBOLS = (
    "flagmega_main_program_12",
    "flagmega_main_program_18",
    "flagmega_main_program_29",
    "flagmega_main_program_48",
    "flagmega_main_program_58",
    "flagmega_main_program_59",
)
_EXPECTED_QSA_SYMBOLS = (
    "flagmega_main_program_106",
    "flagmega_main_program_126",
    "flagmega_main_program_140",
    "flagmega_main_program_159",
    "flagmega_main_program_169",
    "flagmega_main_program_170",
)
_EXPECTED_CALLS: frozenset[tuple[str, int]] = frozenset(
    [(symbol, layer) for layer in _LINEAR_LAYERS for symbol in _EXPECTED_LINEAR_SYMBOLS]
    + [(symbol, layer) for layer in _QSA_LAYERS for symbol in _EXPECTED_QSA_SYMBOLS]
)


@dataclass
class NativePrefillStats:
    """Counters collected while `native_prefill` is active."""

    registered: int = 0
    launched: int = 0
    dense_registered: int = 0
    moe_registered: int = 0
    dense_launched: int = 0
    moe_launched: int = 0
    fallbacks: int = 0
    prepare_skips: int = 0
    skip_reason: str | None = None
    qsa_decode: NativeQsaDecodeStats | None = None
    hc_decode: NativeHcDecodeStats | None = None
    attention: NativeAttentionStats | None = None
    moe_dispatch_skips: int = 0
    moe_direct_launched: int = 0
    extra_groups: NativeExtraGroupsStats | None = None
    numerical_contract: str = g32_decode.REFERENCE


_MMA_DENSE_BEST_CFG: dict[tuple[int, int], int] = {
    (2048, 12288): 0,
    (4096, 2048): 2,
    (2048, 8192): 0,
    (256, 8192): 0,
    (8192, 256): 3,
    (2048, 2048): 2,
}


@dataclass(frozen=True)
class _NativeLibrary:
    cdll: ctypes.CDLL
    fm_dense: object | None
    fm_group: object | None
    fm_gate: object | None
    fm_down: object | None
    q4_idx: object | None = None
    q4_pv: object | None = None
    q4_dhc_sigmoid_mix4: object | None = None
    q4_dhc_mlp_prep: object | None = None
    fm_gate_direct: object | None = None
    fm_pack_gate: object | None = None
    fm_pack_down: object | None = None
    mma_dense_cdll: ctypes.CDLL | None = None
    mma_moe_cdll: ctypes.CDLL | None = None
    mma_dense_cfg: int | Mapping[tuple[int, int], int] | None = None


@dataclass(frozen=True)
class _BufferBounds:
    rdata_ptr: int
    rdata_nbytes: int
    workspace_ptr: int
    workspace_nbytes: int


@dataclass(frozen=True)
class _PinnedBuffers:
    rdata: object
    workspace: object
    scratch: object
    scratch_ptr: ctypes.c_void_p
    pack0: object | None = None
    pack1: object | None = None
    pack0_ptr: ctypes.c_void_p | None = None
    pack1_ptr: ctypes.c_void_p | None = None


@dataclass
class _NativePrefillConfig:
    path: Path
    dense: bool
    moe: bool
    stats: NativePrefillStats
    qsa_decode: bool = False
    hc_decode: bool = False
    extra_groups: Mr100ExtraGroups | None = None
    mma: bool = False
    bf16_routed_moe: bool = False
    mma_dense_path: Path | None = None
    mma_moe_path: Path | None = None
    mma_dense_cfg: int | Mapping[tuple[int, int], int] | None = None
    extra_libs_dir: Path | None = None
    library: _NativeLibrary | None = None
    qsa_library: QsaDecodeLibrary | None = None
    hc_library: HcDecodeLibrary | None = None

    def _shared_cdll(self) -> ctypes.CDLL | None:
        if self.library is not None and self.library.cdll is not None:
            return self.library.cdll
        if self.qsa_library is not None and self.qsa_library.cdll is not None:
            return self.qsa_library.cdll
        if self.hc_library is not None and self.hc_library.cdll is not None:
            return self.hc_library.cdll
        return None

    def load_library(self) -> _NativeLibrary:
        if self.library is None:
            kwargs: dict[str, object] = {"dense": self.dense, "moe": self.moe}
            if self.mma:
                inplace_packed = bool(
                    self.extra_groups is not None
                    and getattr(self.extra_groups, "inplace_fl_packed", False)
                )
                kwargs.update(
                    mma_dense_path=self.mma_dense_path,
                    mma_moe_path=self.mma_moe_path,
                    mma_dense_cfg=self.mma_dense_cfg,
                    inplace_fl_packed=inplace_packed,
                    bf16_routed_moe=self.bf16_routed_moe,
                )
            self.library = _load_library(self.path, **kwargs)
        return self.library

    def load_qsa_library(self) -> QsaDecodeLibrary:
        if self.qsa_library is None:
            from .mr100_qsa import bind_qsa_decode_library, load_qsa_decode_library

            cdll = self._shared_cdll()
            if cdll is not None:
                self.qsa_library = bind_qsa_decode_library(cdll, self.path)
            else:
                self.qsa_library = load_qsa_decode_library(self.path)
        return self.qsa_library

    def load_hc_library(self) -> HcDecodeLibrary:
        if self.hc_library is None:
            from .mr100_hc import bind_hc_decode_library, load_hc_decode_library

            cdll = self._shared_cdll()
            if cdll is not None:
                self.hc_library = bind_hc_decode_library(cdll, self.path)
            else:
                self.hc_library = load_hc_decode_library(self.path)
        return self.hc_library


_ACTIVE_CONFIG: ContextVar[_NativePrefillConfig | None] = ContextVar(
    "flagmega_mr100_native_prefill",
    default=None,
)


@contextmanager
def native_prefill(
    path: str | PathLike[str],
    *,
    dense: bool = True,
    moe: bool = True,
    qsa_decode: bool = False,
    hc_decode: bool = False,
    attention: bool = False,
    extra_libs_dir: str | PathLike[str] | None = None,
    mma: bool = False,
    bf16_routed_moe: bool = True,
    mma_dense_lib: str | PathLike[str] | None = None,
    mma_moe_lib: str | PathLike[str] | None = None,
    mma_dense_cfg: int | Mapping[tuple[int, int], int] | None = None,
) -> Iterator[NativePrefillStats]:
    """Enable opt-in MR-V100 native C++ prefill (and optional QSA/HC decode, extra groups, and MMA) dispatch."""
    if (
        not isinstance(dense, bool)
        or not isinstance(moe, bool)
        or not isinstance(qsa_decode, bool)
        or not isinstance(hc_decode, bool)
        or not isinstance(attention, bool)
        or not isinstance(mma, bool)
        or not isinstance(bf16_routed_moe, bool)
    ):
        raise TypeError("dense, moe, qsa_decode, hc_decode, attention, mma, and bf16_routed_moe must be bool values.")
    resolved = Path(path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"MR100 native library not found: {resolved}")
    resolved_extra_dir = Path(extra_libs_dir).resolve() if extra_libs_dir is not None else None
    resolved_mma_dense: Path | None = None
    resolved_mma_moe: Path | None = None
    if mma:
        base_dir = resolved_extra_dir if resolved_extra_dir is not None else resolved.parent
        d_cand = Path(mma_dense_lib).resolve() if mma_dense_lib is not None else (base_dir / "dense_mma.so")
        m_cand = Path(mma_moe_lib).resolve() if mma_moe_lib is not None else (base_dir / "moe_mma.so")
        if dense:
            if not d_cand.is_file():
                raise FileNotFoundError(f"MR100 MMA requested but dense_mma.so not found: {d_cand}")
            resolved_mma_dense = d_cand
        if moe:
            if not m_cand.is_file():
                raise FileNotFoundError(f"MR100 MMA requested but moe_mma.so not found: {m_cand}")
            resolved_mma_moe = m_cand
        if resolved_mma_dense is None and resolved_mma_moe is None:
            raise FileNotFoundError(
                f"MR100 MMA requested but neither dense_mma.so ({d_cand}) nor moe_mma.so ({m_cand}) found."
            )
    qsa_stats = None
    if qsa_decode:
        from .mr100_qsa import NativeQsaDecodeStats

        qsa_stats = NativeQsaDecodeStats()
    hc_stats = None
    if hc_decode:
        from .mr100_hc import NativeHcDecodeStats

        hc_stats = NativeHcDecodeStats()
    use_bf16_routed_moe = False
    if mma and moe and bf16_routed_moe and resolved_extra_dir is not None and resolved_mma_moe is not None:
        pf_turbo_cand = resolved_extra_dir / "prefill_turbo.so"
        if not pf_turbo_cand.is_file():
            raise FileNotFoundError(f"MR100 MMA bundle missing required prefill_turbo.so: {pf_turbo_cand}")
        use_bf16_routed_moe = True
    extra_groups = None
    extra_stats = None
    if resolved_extra_dir is not None:
        from .mr100_groups import create_extra_groups

        if mma:
            from .mr100_adapters.bindings import validate_tuned_library

            validate_tuned_library(resolved)
            if (
                resolved_mma_dense not in (None, resolved_extra_dir / "dense_mma.so")
                or resolved_mma_moe not in (None, resolved_extra_dir / "moe_mma.so")
            ):
                raise ValueError("MR100 MMA overrides must use the verified bundle")
        extra_groups = create_extra_groups(resolved_extra_dir, mma=mma, bf16_routed_moe=use_bf16_routed_moe)
        extra_stats = extra_groups.stats
    numerical_contract = (
        g32_decode.BF16_ROUTED
        if use_bf16_routed_moe
        else g32_decode.FP32_ROUTED if mma and moe and extra_groups is not None else g32_decode.REFERENCE
    )
    stats = NativePrefillStats(
        qsa_decode=qsa_stats,
        hc_decode=hc_stats,
        extra_groups=extra_stats,
        numerical_contract=numerical_contract,
    )
    if attention:
        from .mr100_attention import NativeAttentionStats

        stats.attention = NativeAttentionStats()
    config = _NativePrefillConfig(
        path=resolved,
        dense=dense,
        moe=moe,
        qsa_decode=qsa_decode,
        hc_decode=hc_decode,
        extra_groups=extra_groups,
        mma=mma,
        bf16_routed_moe=use_bf16_routed_moe,
        mma_dense_path=resolved_mma_dense,
        mma_moe_path=resolved_mma_moe,
        mma_dense_cfg=(_MMA_DENSE_BEST_CFG if mma_dense_cfg is None else mma_dense_cfg),
        extra_libs_dir=resolved_extra_dir,
        stats=stats,
    )
    token = _ACTIVE_CONFIG.set(config)
    try:
        yield stats
    finally:
        _ACTIVE_CONFIG.reset(token)
        if extra_groups is not None:
            extra_groups.uninstall()


@dataclass(frozen=True)
class _DenseOp:
    cfg: int
    k: int
    n: int
    x_ptr: ctypes.c_void_p
    w_ptr: ctypes.c_void_p
    y_ptr: ctypes.c_void_p
    can_cublas: bool = False


@dataclass(frozen=True)
class _MoeGateOp:
    layer_kind: str
    layer: int
    ids_ptr: ctypes.c_void_p
    x_ptr: ctypes.c_void_p
    gate_w_ptr: ctypes.c_void_p
    up_w_ptr: ctypes.c_void_p
    y_ptr: ctypes.c_void_p
    raw_x_ptr: ctypes.c_void_p | None = None


@dataclass(frozen=True)
class _MoeDispatchSkipOp:
    layer_kind: str
    layer: int
    gate_index: int


@dataclass(frozen=True)
class _MoeDownOp:
    layer_kind: str
    layer: int
    ids_ptr: ctypes.c_void_p
    x_ptr: ctypes.c_void_p
    down_w_ptr: ctypes.c_void_p
    y_ptr: ctypes.c_void_p


def _is_plain_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check_bounds(offset: int, size: int, limit: int, alignment: int) -> bool:
    return offset >= 0 and size > 0 and offset + size <= limit and (alignment <= 1 or (offset % alignment) == 0)


def _ranges_overlap(start_a: int, size_a: int, start_b: int, size_b: int) -> bool:
    return start_a < start_b + size_b and start_b < start_a + size_a


def _resolve_cuda_device(torch, device):
    try:
        resolved = torch.device(device)
    except Exception:
        return None
    if resolved.type != "cuda" or not torch.cuda.is_available():
        return None
    if resolved.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return resolved


def _load_library(
    path: Path,
    *,
    dense: bool,
    moe: bool,
    qsa_decode: bool = False,
    hc_decode: bool = False,
    mma_dense_path: Path | None = None,
    mma_moe_path: Path | None = None,
    mma_dense_cfg: int | Mapping[tuple[int, int], int] | None = None,
    inplace_fl_packed: bool = False,
    bf16_routed_moe: bool = False,
) -> _NativeLibrary:
    cdll = ctypes.CDLL(str(path))
    mma_dense_cdll = ctypes.CDLL(str(mma_dense_path)) if mma_dense_path is not None else None
    mma_moe_cdll = ctypes.CDLL(str(mma_moe_path)) if mma_moe_path is not None else None
    dense_src = mma_dense_cdll if mma_dense_cdll is not None else cdll
    moe_src = mma_moe_cdll if mma_moe_cdll is not None else cdll

    fm_dense = None
    if dense:
        fm_dense = dense_src.fm_dense
        fm_dense.argtypes = (
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        )
        fm_dense.restype = ctypes.c_int
    fm_group = None
    fm_gate = None
    fm_gate_direct = None
    fm_down = None
    fm_pack_gate = None
    fm_pack_down = None
    if moe:
        fm_group = moe_src.fm_group
        fm_group.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)
        fm_group.restype = ctypes.c_int
        fm_gate = moe_src.fm_gate
        fm_gate.argtypes = (
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        )
        fm_gate.restype = ctypes.c_int
        fm_gate_direct = getattr(moe_src, "fm_gate_direct", None)
        if fm_gate_direct is not None:
            fm_gate_direct.argtypes = (
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
            )
            fm_gate_direct.restype = ctypes.c_int
        if mma_moe_cdll is not None and inplace_fl_packed:
            fm_down = moe_src.fm_down_bf16 if bf16_routed_moe else moe_src.fm_down_fp32
        else:
            fm_down = moe_src.fm_down
        fm_down.argtypes = (
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        )
        fm_down.restype = ctypes.c_int
        if mma_moe_cdll is not None and not inplace_fl_packed:
            fm_pack_gate = moe_src.fm_pack_gate
            fm_pack_gate.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)
            fm_pack_gate.restype = ctypes.c_int
            fm_pack_down = moe_src.fm_pack_down
            fm_pack_down.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)
            fm_pack_down.restype = ctypes.c_int
    q4_idx = None
    q4_pv = None
    if qsa_decode:
        from .mr100_qsa import bind_qsa_decode_library

        qsa_lib = bind_qsa_decode_library(cdll, path)
        q4_idx, q4_pv = qsa_lib.q4_idx, qsa_lib.q4_pv
    q4_dhc_sigmoid_mix4 = None
    q4_dhc_mlp_prep = None
    if hc_decode:
        from .mr100_hc import bind_hc_decode_library

        hc_lib = bind_hc_decode_library(cdll, path)
        q4_dhc_sigmoid_mix4 = hc_lib.q4_dhc_sigmoid_mix4
        q4_dhc_mlp_prep = hc_lib.q4_dhc_mlp_prep
    return _NativeLibrary(
        cdll=cdll,
        fm_dense=fm_dense,
        fm_group=fm_group,
        fm_gate=fm_gate,
        fm_down=fm_down,
        q4_idx=q4_idx,
        q4_pv=q4_pv,
        q4_dhc_sigmoid_mix4=q4_dhc_sigmoid_mix4,
        q4_dhc_mlp_prep=q4_dhc_mlp_prep,
        fm_gate_direct=fm_gate_direct,
        fm_pack_gate=fm_pack_gate,
        fm_pack_down=fm_pack_down,
        mma_dense_cdll=mma_dense_cdll,
        mma_moe_cdll=mma_moe_cdll,
        mma_dense_cfg=mma_dense_cfg if mma_dense_cdll is not None else None,
    )


def _resolve_cuda_stream(torch, device, stream) -> int:
    if stream is None:
        return int(torch.cuda.current_stream(device).cuda_stream)
    cuda_stream = getattr(stream, "cuda_stream", None)
    if cuda_stream is not None:
        return int(cuda_stream)
    return int(stream)


def _is_compatible_platform(runtime) -> bool:
    manifest = getattr(runtime, "manifest", None)
    if not isinstance(manifest, Mapping):
        return False
    target = manifest.get("target")
    platform = manifest.get("platform")
    if target is not None and target != _EXPECTED_PLATFORM:
        return False
    if platform is not None and platform != _EXPECTED_PLATFORM:
        return False
    return target == _EXPECTED_PLATFORM or platform == _EXPECTED_PLATFORM


def _device_and_manifest_skip_reason(runtime, torch, resolved_device) -> str | None:
    if getattr(runtime, "_frozen_native", None) is not None:
        return "frozen_native_active"
    if getattr(runtime, "_diagnostic_resources", None) is not None:
        return "diagnostic_resources_active"
    if getattr(runtime, "_expert_bank", None) is not None:
        return "expert_bank_active"
    manifest = runtime.manifest
    if manifest.get("world_size", 1) != 1:
        return "unsupported_world_size"
    device_name = str(torch.cuda.get_device_name(resolved_device))
    if not device_name.startswith(_EXPECTED_DEVICE_PREFIX):
        return "unexpected_device_name"
    codegen = runtime.codegen
    if not isinstance(codegen, Mapping):
        return "invalid_codegen"
    if codegen.get("kernel_program_schema") != _EXPECTED_SCHEMA:
        return "unexpected_kernel_program_schema"
    if len(runtime.kernels) != _EXPECTED_KERNEL_COUNT:
        return "unexpected_kernel_count"
    raw_kernels = codegen.get("kernels")
    if raw_kernels is not None and len(raw_kernels) != _EXPECTED_KERNEL_COUNT:
        return "unexpected_codegen_kernel_count"
    return None


def _verify_program_sources(
    codegen: Mapping[str, object],
    expected_hashes: Mapping[str, str] = _PROGRAM_SHA256,
) -> bool:
    program_sources = codegen.get("program_sources")
    if not isinstance(program_sources, list):
        return False
    source_hashes: dict[str, str] = {}
    for entry in program_sources:
        if not isinstance(entry, Mapping):
            return False
        symbol = entry.get("symbol")
        digest = entry.get("source_sha256")
        if not isinstance(symbol, str):
            continue
        if not isinstance(digest, str):
            if symbol in expected_hashes:
                return False
            continue
        if symbol in source_hashes and source_hashes[symbol] != digest:
            return False
        source_hashes[symbol] = digest
    return all(source_hashes.get(symbol) == expected_sha256 for symbol, expected_sha256 in expected_hashes.items())


def _extract_offset_table(codegen: Mapping[str, object]) -> tuple[Sequence[int], Sequence[int]] | None:
    tables = codegen.get("function_offset_tables")
    if not isinstance(tables, Sequence) or isinstance(tables, (str, bytes)) or not tables:
        return None
    table = tables[0]
    if not isinstance(table, Mapping):
        return None
    values = table.get("values")
    strides = table.get("linear_strides")
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        return None
    if not isinstance(strides, Sequence) or isinstance(strides, (str, bytes)):
        return None
    if len(values) < _MIN_OFFSET_TABLE_LEN or len(strides) < _MIN_OFFSET_TABLE_LEN:
        return None
    for idx in range(_MIN_OFFSET_TABLE_LEN):
        if not _is_plain_int(values[idx]) or not _is_plain_int(strides[idx]):
            return None
    return values, strides


def _extract_token_arg_pos(codegen: Mapping[str, object]) -> int | None:
    raw_dynamic = codegen.get("dynamic_argument_indices")
    if not isinstance(raw_dynamic, Sequence) or isinstance(raw_dynamic, (str, bytes)):
        return None
    root_dynamic: list[int] = []
    for item in raw_dynamic:
        if not _is_plain_int(item):
            return None
        root_dynamic.append(item)
    if _RDATA_ROOT_INDEX in root_dynamic or _WORKSPACE_ROOT_INDEX in root_dynamic:
        return None
    if root_dynamic.count(_TOKENS_ROOT_INDEX) != 1:
        return None
    return root_dynamic.index(_TOKENS_ROOT_INDEX)


def _extract_offset_index(spec: Mapping[str, object]) -> int | None:
    bindings = spec.get("argument_bindings")
    if not isinstance(bindings, Sequence) or isinstance(bindings, (str, bytes)) or not bindings:
        return None
    last = bindings[-1]
    if not isinstance(last, Mapping):
        return None
    kind = last.get("kind")
    if kind is not None and kind != "immediate":
        return None
    value = last.get("value")
    if not _is_plain_int(value):
        return None
    return value


def _frame_offsets(
    layer_kind: str,
    layer: int,
    values: Sequence[int],
    strides: Sequence[int],
) -> tuple[int, int, int] | None:
    if layer_kind == "linear":
        if layer not in _LINEAR_LAYERS:
            return None
        weights_idx = layer + 1
        workspace_idx = layer + 4
        weights_frame = values[weights_idx] + _PREFILL_TOKENS * strides[weights_idx]
        workspace_frame = values[workspace_idx] + _PREFILL_TOKENS * strides[workspace_idx]
        if weights_frame < 0 or workspace_frame < 0:
            return None
        return weights_frame, workspace_frame, _LINEAR_BASE_BYTES
    if layer_kind == "qsa":
        if layer not in _QSA_LAYERS:
            return None
        weights_frame = _QSA_WEIGHTS_BASE + ((layer - 150) // 2) * _QSA_WEIGHTS_STRIDE
        return weights_frame, _QSA_WORKSPACE_FRAME, _QSA_BASE_BYTES
    return None


def _build_dense_op(
    dense_spec: _DenseSpec,
    frame: tuple[int, int, int],
    buffers: _BufferBounds,
) -> _DenseOp | None:
    weights_frame, workspace_frame, base_bytes = frame
    x_offset = workspace_frame + base_bytes + (_PREFILL_TOKENS * dense_spec.sx) * _BF16_BYTES
    y_offset = workspace_frame + base_bytes + (_PREFILL_TOKENS * dense_spec.sy) * _BF16_BYTES
    w_offset = weights_frame + dense_spec.delta_bytes
    x_bytes = _PREFILL_TOKENS * dense_spec.k * _BF16_BYTES
    y_bytes = _PREFILL_TOKENS * dense_spec.n * _BF16_BYTES
    w_bytes = dense_spec.k * dense_spec.n * _BF16_BYTES
    if not _check_bounds(x_offset, x_bytes, buffers.workspace_nbytes, _BF16_BYTES):
        return None
    if not _check_bounds(y_offset, y_bytes, buffers.workspace_nbytes, _BF16_BYTES):
        return None
    if not _check_bounds(w_offset, w_bytes, buffers.rdata_nbytes, _BF16_BYTES):
        return None
    return _DenseOp(
        cfg=dense_spec.cfg,
        k=dense_spec.k,
        n=dense_spec.n,
        x_ptr=ctypes.c_void_p(buffers.workspace_ptr + x_offset),
        w_ptr=ctypes.c_void_p(buffers.rdata_ptr + w_offset),
        y_ptr=ctypes.c_void_p(buffers.workspace_ptr + y_offset),
        can_cublas=dense_spec.can_cublas,
    )


def _build_moe_gate_op(
    moe_spec: _MoeLayerSpec,
    layer: int,
    frame: tuple[int, int, int],
    buffers: _BufferBounds,
) -> _MoeGateOp | None:
    weights_frame, workspace_frame, _ = frame
    ids_offset = workspace_frame + moe_spec.base_bytes + _PREFILL_TOKENS * _MOE_IDS_COL * _INT64_BYTES
    x_offset = workspace_frame + moe_spec.base_bytes + _PREFILL_TOKENS * _BF16_BYTES * moe_spec.gate_x_col
    y_offset = workspace_frame + moe_spec.base_bytes + _PREFILL_TOKENS * _BF16_BYTES * moe_spec.gate_y_col
    gate_w_offset = weights_frame + moe_spec.gate_delta
    up_w_offset = weights_frame + moe_spec.up_delta
    if not _check_bounds(ids_offset, _MOE_IDS_BYTES, buffers.workspace_nbytes, _INT64_BYTES):
        return None
    if not _check_bounds(x_offset, _MOE_GATE_X_BYTES, buffers.workspace_nbytes, _BF16_BYTES):
        return None
    if not _check_bounds(y_offset, _MOE_GATE_Y_BYTES, buffers.workspace_nbytes, _BF16_BYTES):
        return None
    if not _check_bounds(gate_w_offset, _MOE_WEIGHT_BYTES, buffers.rdata_nbytes, 1):
        return None
    if not _check_bounds(up_w_offset, _MOE_WEIGHT_BYTES, buffers.rdata_nbytes, 1):
        return None
    return _MoeGateOp(
        layer_kind=moe_spec.layer_kind,
        layer=layer,
        ids_ptr=ctypes.c_void_p(buffers.workspace_ptr + ids_offset),
        x_ptr=ctypes.c_void_p(buffers.workspace_ptr + x_offset),
        gate_w_ptr=ctypes.c_void_p(buffers.rdata_ptr + gate_w_offset),
        up_w_ptr=ctypes.c_void_p(buffers.rdata_ptr + up_w_offset),
        y_ptr=ctypes.c_void_p(buffers.workspace_ptr + y_offset),
    )


def _build_moe_down_op(
    moe_spec: _MoeLayerSpec,
    layer: int,
    frame: tuple[int, int, int],
    buffers: _BufferBounds,
) -> _MoeDownOp | None:
    weights_frame, workspace_frame, _ = frame
    ids_offset = workspace_frame + moe_spec.base_bytes + _PREFILL_TOKENS * _MOE_IDS_COL * _INT64_BYTES
    x_offset = workspace_frame + moe_spec.base_bytes + _PREFILL_TOKENS * _BF16_BYTES * moe_spec.gate_y_col
    y_offset = workspace_frame + moe_spec.base_bytes + _PREFILL_TOKENS * _FP32_BYTES * moe_spec.down_y_col
    down_w_offset = weights_frame
    if not _check_bounds(ids_offset, _MOE_IDS_BYTES, buffers.workspace_nbytes, _INT64_BYTES):
        return None
    if not _check_bounds(x_offset, _MOE_DOWN_X_BYTES, buffers.workspace_nbytes, _BF16_BYTES):
        return None
    if not _check_bounds(y_offset, _MOE_DOWN_Y_BYTES, buffers.workspace_nbytes, _FP32_BYTES):
        return None
    if not _check_bounds(down_w_offset, _MOE_WEIGHT_BYTES, buffers.rdata_nbytes, 1):
        return None
    return _MoeDownOp(
        layer_kind=moe_spec.layer_kind,
        layer=layer,
        ids_ptr=ctypes.c_void_p(buffers.workspace_ptr + ids_offset),
        x_ptr=ctypes.c_void_p(buffers.workspace_ptr + x_offset),
        down_w_ptr=ctypes.c_void_p(buffers.rdata_ptr + down_w_offset),
        y_ptr=ctypes.c_void_p(buffers.workspace_ptr + y_offset),
    )


def _plan_dense_entry(
    dense_spec: _DenseSpec,
    layer: int,
    config: _NativePrefillConfig,
    values: Sequence[int],
    strides: Sequence[int],
    buffers: _BufferBounds,
) -> tuple[_DenseOp | None] | None:
    frame = _frame_offsets(dense_spec.layer_kind, layer, values, strides)
    if frame is None:
        return None
    if not config.dense:
        return (None,)
    op = _build_dense_op(dense_spec, frame, buffers)
    if op is None:
        return None
    return (op,)


def _plan_moe_entry(
    entry_symbol: str,
    layer: int,
    config: _NativePrefillConfig,
    values: Sequence[int],
    strides: Sequence[int],
    buffers: _BufferBounds,
    pending_moe_layer: tuple[str, int] | None,
) -> tuple[_MoeGateOp | _MoeDownOp | None, tuple[str, int] | None] | None:
    is_gate = entry_symbol in _MOE_GATE_SPECS
    if is_gate:
        moe_spec = _MOE_GATE_SPECS[entry_symbol]
    elif entry_symbol in _MOE_DOWN_SPECS:
        moe_spec = _MOE_DOWN_SPECS[entry_symbol]
    else:
        return None
    expected_pending = None if is_gate else (moe_spec.layer_kind, layer)
    if pending_moe_layer != expected_pending:
        return None
    frame = _frame_offsets(moe_spec.layer_kind, layer, values, strides)
    if frame is None:
        return None
    next_pending = (moe_spec.layer_kind, layer) if is_gate else None
    if not config.moe:
        return None, next_pending
    op = (
        _build_moe_gate_op(moe_spec, layer, frame, buffers)
        if is_gate
        else _build_moe_down_op(moe_spec, layer, frame, buffers)
    )
    if op is None:
        return None
    return op, next_pending


def _build_op_plan(
    specs: Sequence[Mapping[str, object]],
    config: _NativePrefillConfig,
    values: Sequence[int],
    strides: Sequence[int],
    buffers: _BufferBounds,
) -> dict[int, _DenseOp | _MoeGateOp | _MoeDownOp] | None:
    seen_calls: set[tuple[str, int]] = set()
    pending_moe_layer: tuple[str, int] | None = None
    ops: dict[int, _DenseOp | _MoeGateOp | _MoeDownOp] = {}

    for index, spec in enumerate(specs):
        entry_symbol = spec.get("entry_symbol")
        if not isinstance(entry_symbol, str) or entry_symbol not in _PROGRAM_SHA256:
            continue
        layer = _extract_offset_index(spec)
        if layer is None:
            return None
        call_key = (entry_symbol, layer)
        if call_key not in _EXPECTED_CALLS or call_key in seen_calls:
            return None
        seen_calls.add(call_key)

        if entry_symbol in _DENSE_SPECS:
            planned_dense = _plan_dense_entry(
                _DENSE_SPECS[entry_symbol],
                layer,
                config,
                values,
                strides,
                buffers,
            )
            if planned_dense is None:
                return None
            op: _DenseOp | _MoeGateOp | _MoeDownOp | None = planned_dense[0]
        else:
            planned_moe = _plan_moe_entry(
                entry_symbol,
                layer,
                config,
                values,
                strides,
                buffers,
                pending_moe_layer,
            )
            if planned_moe is None:
                return None
            op, pending_moe_layer = planned_moe

        if op is not None:
            ops[index] = op

    if seen_calls != _EXPECTED_CALLS or pending_moe_layer is not None:
        return None
    return ops


def _binding_root_index(binding: Mapping[str, object]) -> int | None:
    kind = binding.get("kind")
    if kind == "immediate":
        return None
    root_index = binding.get("root_index")
    if _is_plain_int(root_index):
        return root_index
    if (
        isinstance(kind, str)
        and "offset" not in kind
        and ("root" in kind or "arg" in kind or kind in ("input", "tensor", "buffer"))
    ):
        for key in ("argument_index", "index"):
            idx = binding.get(key)
            if _is_plain_int(idx):
                return idx
    return None


def _normalize_binding(binding: Mapping[str, object]) -> dict[str, object]:
    return {k: v for k, v in binding.items() if k not in _POSITIONAL_BINDING_KEYS}


def _normalize_immediate_binding(binding: Mapping[str, object]) -> dict[str, object]:
    normalized = _normalize_binding(binding)
    if normalized.get("kind") is None:
        normalized["kind"] = "immediate"
    return normalized


def _validate_dispatch_gate_bindings(
    dispatch_spec: Mapping[str, object],
    gate_spec: Mapping[str, object],
    expected_layer: int,
) -> bool:
    dispatch_bindings = dispatch_spec.get("argument_bindings")
    gate_bindings = gate_spec.get("argument_bindings")
    if (
        not isinstance(dispatch_bindings, Sequence)
        or isinstance(dispatch_bindings, (str, bytes))
        or not dispatch_bindings
    ):
        return False
    if not isinstance(gate_bindings, Sequence) or isinstance(gate_bindings, (str, bytes)) or not gate_bindings:
        return False
    if not all(isinstance(b, Mapping) for b in dispatch_bindings):
        return False
    if not all(isinstance(b, Mapping) for b in gate_bindings):
        return False

    dispatch_layer = _extract_offset_index(dispatch_spec)
    gate_layer = _extract_offset_index(gate_spec)
    if dispatch_layer is None or gate_layer is None:
        return False
    if dispatch_layer != expected_layer or gate_layer != expected_layer:
        return False
    if _normalize_immediate_binding(dispatch_bindings[-1]) != _normalize_immediate_binding(gate_bindings[-1]):
        return False

    for root_idx in (_WORKSPACE_ROOT_INDEX, _TOKENS_ROOT_INDEX):
        dispatch_matches = [_normalize_binding(b) for b in dispatch_bindings[:-1] if _binding_root_index(b) == root_idx]
        gate_matches = [_normalize_binding(b) for b in gate_bindings[:-1] if _binding_root_index(b) == root_idx]
        if dispatch_matches != gate_matches:
            return False

    dispatch_named: dict[str, list[dict[str, object]]] = {}
    for b in dispatch_bindings[:-1]:
        name = b.get("name")
        if isinstance(name, str) and name in _SEMANTIC_BINDING_NAMES:
            dispatch_named.setdefault(name, []).append(_normalize_binding(b))
    gate_named: dict[str, list[dict[str, object]]] = {}
    for b in gate_bindings[:-1]:
        name = b.get("name")
        if isinstance(name, str) and name in _SEMANTIC_BINDING_NAMES:
            gate_named.setdefault(name, []).append(_normalize_binding(b))
    for name in dispatch_named.keys() & gate_named.keys():
        if dispatch_named[name] != gate_named[name]:
            return False

    return all(dispatch_spec.get(key) == gate_spec.get(key) for key in _MATCHED_SPEC_METADATA_KEYS)


def _resolve_moe_direct_raw_x_ptr(
    moe_spec: _MoeLayerSpec,
    frame: tuple[int, int, int],
    buffers: _BufferBounds,
    *,
    scratch_bounds: tuple[int, int] | None = None,
) -> ctypes.c_void_p | None:
    _, workspace_frame, _ = frame
    base = workspace_frame + moe_spec.base_bytes
    raw_x_offset = base + _PREFILL_TOKENS * _BF16_BYTES * _MOE_RAW_X_COL
    if not _check_bounds(raw_x_offset, _MOE_RAW_X_BYTES, buffers.workspace_nbytes, _BF16_BYTES):
        return None
    raw_x_addr = buffers.workspace_ptr + raw_x_offset
    if (raw_x_addr % _BF16_BYTES) != 0:
        return None
    ids_offset = base + _PREFILL_TOKENS * _MOE_IDS_COL * _INT64_BYTES
    x_offset = base + _PREFILL_TOKENS * _BF16_BYTES * moe_spec.gate_x_col
    y_offset = base + _PREFILL_TOKENS * _BF16_BYTES * moe_spec.gate_y_col
    down_y_offset = base + _PREFILL_TOKENS * _FP32_BYTES * moe_spec.down_y_col
    if _ranges_overlap(raw_x_offset, _MOE_RAW_X_BYTES, ids_offset, _MOE_IDS_BYTES):
        return None
    if _ranges_overlap(raw_x_offset, _MOE_RAW_X_BYTES, x_offset, _MOE_GATE_X_BYTES):
        return None
    if _ranges_overlap(raw_x_offset, _MOE_RAW_X_BYTES, y_offset, _MOE_GATE_Y_BYTES):
        return None
    if _ranges_overlap(raw_x_offset, _MOE_RAW_X_BYTES, down_y_offset, _MOE_DOWN_Y_BYTES):
        return None
    if scratch_bounds is not None:
        scratch_addr, scratch_nbytes = scratch_bounds
        if scratch_addr <= 0 or scratch_nbytes <= 0:
            return None
        if _ranges_overlap(raw_x_addr, _MOE_RAW_X_BYTES, scratch_addr, scratch_nbytes):
            return None
    return ctypes.c_void_p(raw_x_addr)


def _direct_pair(specs, gate_index, op, dispatch_signatures):
    """Check that the preceding dispatch expands precisely this Gate/Up input."""
    dispatch_index = gate_index - 1
    gate_spec = specs[gate_index]
    dispatch_spec = specs[dispatch_index]
    if not isinstance(gate_spec, Mapping) or not isinstance(dispatch_spec, Mapping):
        return None

    gate_symbol = gate_spec.get("entry_symbol")
    dispatch_symbol = dispatch_spec.get("entry_symbol")
    if not isinstance(gate_symbol, str) or not isinstance(dispatch_symbol, str):
        return None
    expected_dispatch_symbol = _MOE_DISPATCH_FOR_GATE.get(gate_symbol)
    if expected_dispatch_symbol is None or dispatch_symbol != expected_dispatch_symbol:
        return None
    moe_spec = _MOE_GATE_SPECS.get(gate_symbol)
    if moe_spec is None or moe_spec.layer_kind != op.layer_kind:
        return None

    if not _validate_dispatch_gate_bindings(dispatch_spec, gate_spec, op.layer):
        return None

    dispatch_bindings = dispatch_spec["argument_bindings"]
    last_idx = len(dispatch_bindings) - 1
    signature = (
        len(dispatch_bindings),
        tuple(
            "immediate" if i == last_idx and b.get("kind") is None else b.get("kind")
            for i, b in enumerate(dispatch_bindings)
        ),
    )
    prev_signature = dispatch_signatures.get(dispatch_symbol)
    if prev_signature is None:
        dispatch_signatures[dispatch_symbol] = signature
    elif prev_signature != signature:
        return None

    return dispatch_symbol, moe_spec


def _plan_moe_direct_ops(
    codegen: Mapping[str, object],
    specs: Sequence[Mapping[str, object]],
    ops: Mapping[int, _DenseOp | _MoeGateOp | _MoeDownOp],
    values: Sequence[int],
    strides: Sequence[int],
    buffers: _BufferBounds,
    *,
    scratch_bounds: tuple[int, int] | None = None,
) -> tuple[dict[int, _DenseOp | _MoeGateOp | _MoeDownOp], dict[int, _MoeDispatchSkipOp]] | None:
    if not _verify_program_sources(codegen, _MOE_DISPATCH_PROGRAM_SHA256):
        return None

    all_dispatch_indices: set[int] = set()
    for index, spec in enumerate(specs):
        if not isinstance(spec, Mapping):
            continue
        symbol = spec.get("entry_symbol")
        if isinstance(symbol, str) and symbol in _MOE_GATE_FOR_DISPATCH:
            all_dispatch_indices.add(index)

    upgraded_ops: dict[int, _DenseOp | _MoeGateOp | _MoeDownOp] = dict(ops)
    dispatch_skips: dict[int, _MoeDispatchSkipOp] = {}
    seen_dispatch_calls: set[tuple[str, int]] = set()
    dispatch_signatures: dict[str, tuple[int, tuple[object, ...]]] = {}
    linear_pairs = 0
    qsa_pairs = 0

    for gate_index, op in ops.items():
        if not isinstance(op, _MoeGateOp):
            continue
        if gate_index <= 0 or gate_index >= len(specs):
            return None
        dispatch_index = gate_index - 1
        if dispatch_index in ops or dispatch_index in dispatch_skips:
            return None
        pair = _direct_pair(specs, gate_index, op, dispatch_signatures)
        if pair is None:
            return None
        dispatch_symbol, moe_spec = pair
        dispatch_key = (dispatch_symbol, op.layer)
        if dispatch_key not in _EXPECTED_DISPATCH_CALLS or dispatch_key in seen_dispatch_calls:
            return None
        seen_dispatch_calls.add(dispatch_key)

        frame = _frame_offsets(moe_spec.layer_kind, op.layer, values, strides)
        if frame is None:
            return None
        expected_base = buffers.workspace_ptr + frame[1] + moe_spec.base_bytes
        expected_x_ptr = expected_base + _PREFILL_TOKENS * _BF16_BYTES * moe_spec.gate_x_col
        expected_y_ptr = expected_base + _PREFILL_TOKENS * _BF16_BYTES * moe_spec.gate_y_col
        expected_ids_ptr = expected_base + _PREFILL_TOKENS * _MOE_IDS_COL * _INT64_BYTES
        if op.x_ptr.value != expected_x_ptr or op.y_ptr.value != expected_y_ptr or op.ids_ptr.value != expected_ids_ptr:
            return None

        raw_x_ptr = _resolve_moe_direct_raw_x_ptr(
            moe_spec,
            frame,
            buffers,
            scratch_bounds=scratch_bounds,
        )
        if raw_x_ptr is None:
            return None

        upgraded_ops[gate_index] = _MoeGateOp(
            layer_kind=op.layer_kind,
            layer=op.layer,
            ids_ptr=op.ids_ptr,
            x_ptr=op.x_ptr,
            gate_w_ptr=op.gate_w_ptr,
            up_w_ptr=op.up_w_ptr,
            y_ptr=op.y_ptr,
            raw_x_ptr=raw_x_ptr,
        )
        dispatch_skips[dispatch_index] = _MoeDispatchSkipOp(
            layer_kind=op.layer_kind,
            layer=op.layer,
            gate_index=gate_index,
        )
        if moe_spec.layer_kind == "linear":
            linear_pairs += 1
        elif moe_spec.layer_kind == "qsa":
            qsa_pairs += 1
        else:
            return None

    if (
        linear_pairs != len(_LINEAR_LAYERS)
        or qsa_pairs != len(_QSA_LAYERS)
        or seen_dispatch_calls != _EXPECTED_DISPATCH_CALLS
        or set(dispatch_skips.keys()) != all_dispatch_indices
    ):
        return None
    return upgraded_ops, dispatch_skips


class _NativeLaunchPeer:
    """Launch peer wrapping a BoundProgram for MR-V100 native 2048-token prefill."""

    def __init__(
        self,
        wrapped: object,
        adapter: _Mr100NativePrefillAdapter,
        op: _DenseOp | _MoeGateOp | _MoeDownOp,
    ) -> None:
        self._wrapped = wrapped
        self._adapter = adapter
        self._op = op

    def __getattr__(self, name: str):
        return getattr(self._wrapped, name)

    def launch(self, *args, stream=None, **kwargs) -> None:
        adapter = self._adapter
        token_pos = adapter.token_arg_pos
        if adapter.packed_weights and (
            token_pos >= len(args) or not _is_plain_int(args[token_pos]) or args[token_pos] != _PREFILL_TOKENS
        ):
            raise RuntimeError("Packed MR100 projections require a full prefill chunk")
        if token_pos >= len(args):
            adapter.stats.fallbacks += 1
            self._wrapped.launch(*args, stream=stream, **kwargs)
            return
        tokens = args[token_pos]
        if not _is_plain_int(tokens) or tokens != _PREFILL_TOKENS:
            adapter.stats.fallbacks += 1
            self._wrapped.launch(*args, stream=stream, **kwargs)
            return
        adapter.launch_op(self._op, stream)


class _NativeDispatchSkipPeer:
    """No-op launch peer skipping confirmed MoE dispatch when direct gate is active."""

    def __init__(
        self,
        wrapped: object,
        adapter: _Mr100NativePrefillAdapter,
        op: _MoeDispatchSkipOp,
    ) -> None:
        self._wrapped = wrapped
        self._adapter = adapter
        self._op = op

    def __getattr__(self, name: str):
        return getattr(self._wrapped, name)

    def launch(self, *args, stream=None, **kwargs) -> None:
        adapter = self._adapter
        token_pos = adapter.token_arg_pos
        if token_pos >= len(args):
            self._wrapped.launch(*args, stream=stream, **kwargs)
            return
        tokens = args[token_pos]
        if not _is_plain_int(tokens) or tokens != _PREFILL_TOKENS:
            self._wrapped.launch(*args, stream=stream, **kwargs)
            return
        if not adapter.try_skip_moe_dispatch(self._op):
            self._wrapped.launch(*args, stream=stream, **kwargs)


class _Mr100NativePrefillAdapter:
    """Per-runtime MR-V100 native prefill bindings and pre-allocated scratch."""

    def __init__(
        self,
        *,
        torch,
        device,
        library: _NativeLibrary,
        stats: NativePrefillStats,
        token_arg_pos: int,
        pinned: _PinnedBuffers,
        ops: dict[int, _DenseOp | _MoeGateOp | _MoeDownOp],
        dispatch_skips: dict[int, _MoeDispatchSkipOp] | None = None,
        use_cublas_dense: bool = False,
        packed_weights: bool = False,
    ) -> None:
        self._torch = torch
        self._device = device
        self._library = library
        self.stats = stats
        self.token_arg_pos = token_arg_pos
        self._pinned = pinned
        self._ops = ops
        self._dispatch_skips = dispatch_skips or {}
        self._use_cublas_dense = use_cublas_dense
        self.packed_weights = packed_weights
        self._wrapped_direct_gates: set[int] = set()
        self._last_group_key: tuple[str, int, int] | None = None

    def wrap(self, index: int, program: object) -> object:
        op = self._ops.get(index)
        if op is not None:
            self.stats.registered += 1
            if isinstance(op, _DenseOp):
                self.stats.dense_registered += 1
            else:
                self.stats.moe_registered += 1
                if isinstance(op, _MoeGateOp) and op.raw_x_ptr is not None:
                    self._wrapped_direct_gates.add(index)
            return _NativeLaunchPeer(program, self, op)
        skip_op = self._dispatch_skips.get(index)
        if skip_op is not None:
            return _NativeDispatchSkipPeer(program, self, skip_op)
        return program

    def try_skip_moe_dispatch(self, op: _MoeDispatchSkipOp) -> bool:
        if self._library.fm_gate_direct is None:
            return False
        if op.gate_index not in self._wrapped_direct_gates:
            return False
        gate_op = self._ops.get(op.gate_index)
        if (
            not isinstance(gate_op, _MoeGateOp)
            or gate_op.layer_kind != op.layer_kind
            or gate_op.layer != op.layer
            or gate_op.raw_x_ptr is None
        ):
            return False
        self.stats.moe_dispatch_skips += 1
        return True

    def _launch_dense_op(self, op: _DenseOp, stream_arg: ctypes.c_void_p) -> None:
        if self._use_cublas_dense:
            cfg = 100 if op.can_cublas else 101
        else:
            mcfg = self._library.mma_dense_cfg
            if isinstance(mcfg, Mapping):
                cfg = int(mcfg.get((op.k, op.n), 0))
            elif mcfg is not None:
                cfg = int(mcfg)
            else:
                cfg = op.cfg
        rc = self._library.fm_dense(cfg, op.k, op.n, op.x_ptr, op.w_ptr, op.y_ptr, stream_arg)
        if rc != 0:
            raise RuntimeError(f"MR100 fm_dense failed with status {rc}")
        self.stats.launched += 1
        self.stats.dense_launched += 1

    def _launch_moe_gate_op(
        self,
        op: _MoeGateOp,
        stream_handle: int,
        stream_arg: ctypes.c_void_p,
        scratch_ptr: ctypes.c_void_p,
    ) -> None:
        gate_w_ptr = op.gate_w_ptr
        up_w_ptr = op.up_w_ptr
        if self._library.fm_pack_gate is not None:
            gate_w_ptr = self._pinned.pack0_ptr
            up_w_ptr = self._pinned.pack1_ptr
            rc = self._library.fm_pack_gate(op.gate_w_ptr, gate_w_ptr, stream_arg)
            if rc != 0:
                raise RuntimeError(f"MR100 fm_pack_gate(gate) failed with status {rc}")
            rc = self._library.fm_pack_gate(op.up_w_ptr, up_w_ptr, stream_arg)
            if rc != 0:
                raise RuntimeError(f"MR100 fm_pack_gate(up) failed with status {rc}")
        rc = self._library.fm_group(op.ids_ptr, scratch_ptr, stream_arg)
        if rc != 0:
            raise RuntimeError(f"MR100 fm_group failed with status {rc}")
        if op.raw_x_ptr is not None and self._library.fm_gate_direct is not None:
            rc = self._library.fm_gate_direct(
                op.raw_x_ptr, gate_w_ptr, up_w_ptr, scratch_ptr, op.y_ptr, stream_arg
            )
            if rc != 0:
                raise RuntimeError(f"MR100 fm_gate_direct failed with status {rc}")
            self.stats.moe_direct_launched += 1
        else:
            rc = self._library.fm_gate(op.x_ptr, gate_w_ptr, up_w_ptr, scratch_ptr, op.y_ptr, stream_arg)
            if rc != 0:
                raise RuntimeError(f"MR100 fm_gate failed with status {rc}")
        self._last_group_key = (op.layer_kind, op.layer, stream_handle)
        self.stats.launched += 1
        self.stats.moe_launched += 1

    def launch_op(self, op: _DenseOp | _MoeGateOp | _MoeDownOp, stream) -> None:
        stream_handle = _resolve_cuda_stream(self._torch, self._device, stream)
        stream_arg = ctypes.c_void_p(stream_handle)
        scratch_ptr = self._pinned.scratch_ptr
        if isinstance(op, _DenseOp):
            self._launch_dense_op(op, stream_arg)
            return
        if isinstance(op, _MoeGateOp):
            self._launch_moe_gate_op(op, stream_handle, stream_arg, scratch_ptr)
            return
        group_key = (op.layer_kind, op.layer, stream_handle)
        if self._last_group_key != group_key:
            rc = self._library.fm_group(op.ids_ptr, scratch_ptr, stream_arg)
            if rc != 0:
                raise RuntimeError(f"MR100 fm_group failed with status {rc}")
        self._last_group_key = None
        down_w_ptr = op.down_w_ptr
        if self._library.fm_pack_down is not None:
            down_w_ptr = self._pinned.pack0_ptr
            rc = self._library.fm_pack_down(op.down_w_ptr, down_w_ptr, stream_arg)
            if rc != 0:
                raise RuntimeError(f"MR100 fm_pack_down failed with status {rc}")
        rc = self._library.fm_down(op.x_ptr, down_w_ptr, scratch_ptr, op.y_ptr, stream_arg)
        if rc != 0:
            raise RuntimeError(f"MR100 fm_down failed with status {rc}")
        self.stats.launched += 1
        self.stats.moe_launched += 1


def _validate_root_buffers(
    torch,
    arguments: Sequence[object],
    resolved_device,
) -> tuple[object, object, _BufferBounds] | None:
    if len(arguments) <= max(_RDATA_ROOT_INDEX, _WORKSPACE_ROOT_INDEX, _TOKENS_ROOT_INDEX):
        return None
    rdata = arguments[_RDATA_ROOT_INDEX]
    workspace = arguments[_WORKSPACE_ROOT_INDEX]
    if not isinstance(rdata, torch.Tensor) or not isinstance(workspace, torch.Tensor):
        return None
    if not rdata.is_cuda or not workspace.is_cuda:
        return None
    if not rdata.is_contiguous() or not workspace.is_contiguous():
        return None
    if rdata.device != resolved_device or workspace.device != resolved_device:
        return None
    rdata_ptr = int(rdata.data_ptr())
    rdata_nbytes = int(rdata.numel()) * int(rdata.element_size())
    workspace_ptr = int(workspace.data_ptr())
    workspace_nbytes = int(workspace.numel()) * int(workspace.element_size())
    if rdata_ptr <= 0 or rdata_nbytes <= 0 or workspace_ptr <= 0 or workspace_nbytes <= 0:
        return None
    bounds = _BufferBounds(
        rdata_ptr=rdata_ptr,
        rdata_nbytes=rdata_nbytes,
        workspace_ptr=workspace_ptr,
        workspace_nbytes=workspace_nbytes,
    )
    return rdata, workspace, bounds


def _record_prepare_skip(stats: NativePrefillStats, reason: str) -> None:
    stats.prepare_skips += 1
    stats.skip_reason = reason


def _validate_prefill_contract(
    runtime,
    specs: Sequence[Mapping[str, object]],
    arguments: Sequence[object],
    config: _NativePrefillConfig,
    torch,
    resolved_device,
) -> tuple[
    tuple[int, object, object, dict[int, _DenseOp | _MoeGateOp | _MoeDownOp]] | None,
    str | None,
]:
    reason = _device_and_manifest_skip_reason(runtime, torch, resolved_device)
    if reason is not None:
        return None, reason
    codegen = runtime.codegen
    if not _verify_program_sources(codegen):
        return None, "program_source_hash_mismatch"
    table = _extract_offset_table(codegen)
    if table is None:
        return None, "invalid_offset_table"
    token_arg_pos = _extract_token_arg_pos(codegen)
    if token_arg_pos is None:
        return None, "invalid_token_arg_pos"
    validated = _validate_root_buffers(torch, arguments, resolved_device)
    if validated is None:
        return None, "invalid_root_buffers"
    rdata, workspace, bounds = validated
    ops = _build_op_plan(specs, config, table[0], table[1], bounds)
    if not ops:
        return None, "op_plan_validation_failed"
    return (token_arg_pos, rdata, workspace, ops), None


def _try_prepare_decode(
    runtime,
    specs: Sequence[Mapping[str, object]],
    arguments: Sequence[object],
    config: _NativePrefillConfig,
    device,
) -> tuple[bool, object | None]:
    want_qsa = config.qsa_decode and config.stats.qsa_decode is not None
    want_hc = config.hc_decode and config.stats.hc_decode is not None
    want_extra = config.extra_groups is not None
    if not want_qsa and not want_hc and not want_extra:
        return False, None
    if not isinstance(specs, Sequence) or isinstance(specs, (str, bytes)):
        return False, None
    from .mr100_qsa import QSA_DECODE_KERNEL_COUNT

    if len(specs) != QSA_DECODE_KERNEL_COUNT:
        return False, None
    adapter: object | None = None
    if want_qsa:
        from .mr100_qsa import prepare_native_qsa_decode

        adapter = prepare_native_qsa_decode(
            runtime,
            specs,
            arguments,
            device=device,
            library=config.load_qsa_library,
            stats=config.stats.qsa_decode,
            base_adapter=adapter,
        )
    if want_hc:
        from .mr100_hc import prepare_native_hc_decode

        skip_mix = bool(config.extra_groups is not None and getattr(config.extra_groups, "has_hc_up_mix4", False))
        hc_kwargs: dict[str, object] = {
            "device": device,
            "library": config.load_hc_library,
            "stats": config.stats.hc_decode,
            "base_adapter": adapter,
        }
        if skip_mix:
            hc_kwargs["skip_fused_mix"] = True
        adapter = prepare_native_hc_decode(runtime, specs, arguments, **hc_kwargs)
    if want_extra:
        adapter = config.extra_groups.prepare(
            runtime,
            specs,
            arguments,
            device=device,
            base_adapter=adapter,
        )
        if getattr(config.extra_groups, "inplace_fl_packed", False):
            adapter.required_prefill_chunk_size = _PREFILL_TOKENS
    return True, adapter


def _resolve_mma_attention_libs(config: _NativePrefillConfig) -> tuple[Path | None, Path | None]:
    if not config.mma:
        return None, None
    search_dirs: list[Path] = []
    if config.extra_libs_dir is not None:
        search_dirs.append(config.extra_libs_dir)
    if config.mma_dense_path is not None and config.mma_dense_path.parent not in search_dirs:
        search_dirs.append(config.mma_dense_path.parent)
    qsa_mma_path = next((d / "qsa_prefill_mma.so" for d in search_dirs if (d / "qsa_prefill_mma.so").is_file()), None)
    gdn_mma_path = next((d / "gdn_prefill_mma.so" for d in search_dirs if (d / "gdn_prefill_mma.so").is_file()), None)
    if config.extra_libs_dir is not None:
        if qsa_mma_path is None:
            raise FileNotFoundError(
                f"MR100 MMA attention missing required qsa_prefill_mma.so in {config.extra_libs_dir}"
            )
        if gdn_mma_path is None:
            raise FileNotFoundError(
                f"MR100 MMA attention missing required gdn_prefill_mma.so in {config.extra_libs_dir}"
            )
    return qsa_mma_path, gdn_mma_path


def prepare_native_prefill(
    runtime,
    specs: Sequence[Mapping[str, object]],
    arguments: Sequence[object],
    *,
    device,
) -> object | None:
    """Validate MR-V100 R39 prefill/decode contract and return an adapter when opted in."""
    config = _ACTIVE_CONFIG.get()
    if config is None:
        return None
    handled, decode_adapter = _try_prepare_decode(runtime, specs, arguments, config, device)
    if handled:
        return decode_adapter
    adapter = None
    if config.dense or config.moe:
        adapter = _prepare_projections(runtime, specs, arguments, device, config)
    if (
        len(specs) == _EXPECTED_KERNEL_COUNT
        and getattr(config.extra_groups, "inplace_fl_packed", False)
        and (not config.moe or adapter is None)
    ):
        raise RuntimeError("MR100 packed prefill requires a compatible MoE projection adapter")
    if config.stats.attention is not None:
        from .mr100_attention import prepare_native_attention

        qsa_mma_path, gdn_mma_path = _resolve_mma_attention_libs(config)
        attn_kwargs: dict[str, object] = {
            "device": device,
            "path": config._shared_cdll() or config.path,
            "stats": config.stats.attention,
            "base_adapter": adapter,
        }
        if qsa_mma_path is not None:
            attn_kwargs["qsa_lib_path"] = qsa_mma_path
        if gdn_mma_path is not None:
            attn_kwargs["gdn_lib_path"] = gdn_mma_path
        adapter = prepare_native_attention(runtime, specs, arguments, **attn_kwargs)
    if config.extra_groups is not None:
        adapter = config.extra_groups.prepare(
            runtime,
            specs,
            arguments,
            device=device,
            base_adapter=adapter,
        )
    return adapter


def _prepare_projections(runtime, specs, arguments, device, config):
    if len(specs) != _EXPECTED_KERNEL_COUNT or not _is_compatible_platform(runtime):
        return None
    torch = _torch()
    resolved_device = _resolve_cuda_device(torch, device)
    if resolved_device is None:
        _record_prepare_skip(config.stats, "cuda_device_unavailable")
        return None
    contract, skip_reason = _validate_prefill_contract(
        runtime,
        specs,
        arguments,
        config,
        torch,
        resolved_device,
    )
    if contract is None:
        _record_prepare_skip(config.stats, skip_reason or "contract_validation_failed")
        return None
    token_arg_pos, rdata, workspace, ops = contract
    library = config.load_library()
    scratch = torch.empty(_SCRATCH_ELEMENTS, dtype=torch.int32, device=resolved_device)
    if not scratch.is_contiguous():
        _record_prepare_skip(config.stats, "non_contiguous_scratch")
        return None
    scratch_addr = int(scratch.data_ptr())
    scratch_nbytes = int(scratch.numel()) * int(scratch.element_size())
    dispatch_skips: dict[int, _MoeDispatchSkipOp] = {}
    if config.moe and library.fm_gate_direct is not None:
        table = _extract_offset_table(runtime.codegen)
        validated = _validate_root_buffers(torch, arguments, resolved_device)
        if table is not None and validated is not None:
            direct_plan = _plan_moe_direct_ops(
                runtime.codegen,
                specs,
                ops,
                table[0],
                table[1],
                validated[2],
                scratch_bounds=(scratch_addr, scratch_nbytes),
            )
            if direct_plan is not None:
                ops, dispatch_skips = direct_plan
    pack0 = None
    pack1 = None
    pack0_ptr = None
    pack1_ptr = None
    if library.fm_pack_gate is not None or library.fm_pack_down is not None:
        pack0 = torch.empty(_MOE_WEIGHT_BYTES, dtype=torch.uint8, device=resolved_device)
        pack1 = torch.empty(_MOE_WEIGHT_BYTES, dtype=torch.uint8, device=resolved_device)
        pack0_ptr = ctypes.c_void_p(int(pack0.data_ptr()))
        pack1_ptr = ctypes.c_void_p(int(pack1.data_ptr()))
    config.stats.skip_reason = None
    pinned = _PinnedBuffers(
        rdata=rdata,
        workspace=workspace,
        scratch=scratch,
        scratch_ptr=ctypes.c_void_p(scratch_addr),
        pack0=pack0,
        pack1=pack1,
        pack0_ptr=pack0_ptr,
        pack1_ptr=pack1_ptr,
    )
    use_cublas_dense = False
    if config.mma and config.extra_groups is not None and getattr(config.extra_groups, "inplace_dense_unpacked", False):
        use_cublas_dense = bool(
            config.extra_groups.ensure_inplace_dense_unpacked(
                runtime, len(specs), arguments, resolved_device
            )
        )
    return _Mr100NativePrefillAdapter(
        torch=torch,
        device=resolved_device,
        library=library,
        stats=config.stats,
        token_arg_pos=token_arg_pos,
        pinned=pinned,
        ops=ops,
        dispatch_skips=dispatch_skips,
        use_cublas_dense=use_cublas_dense,
        packed_weights=bool(getattr(config.extra_groups, "inplace_fl_packed", False)),
    )
