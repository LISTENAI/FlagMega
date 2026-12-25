# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Opt-in MR-V100 direct bundle composition for the validated C++ adapter groups.

Zero global monkeypatching: composes per-entry launch peers directly inside
`prepare_native_prefill` via `compose_native_adapters`, preserving CUDA Graph
capture compatibility and exact R43 numerical semantics.
"""

from __future__ import annotations

import ctypes
import weakref
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from os import PathLike
from pathlib import Path

from .mr100_adapters import (
    compact_gemv,
    decfast,
    decfuse,
    dg68,
    extra70,
    gemv61,
    hc51,
    hcdown55,
    moe57,
    prefill_turbo,
    rope66,
    score49,
    shared56,
)
from .mr100_adapters.bindings import validate_libraries
from .mr100_qsa import QSA_DECODE_KERNEL_COUNT, compose_native_adapters

__all__ = (
    "EXTRA_LIB_FILENAMES",
    "MMA_LIB_FILENAMES",
    "Mr100ExtraGroups",
    "NativeExtraGroupsStats",
    "create_extra_groups",
)

_PREFILL_KERNEL_COUNT = 3049

EXTRA_LIB_FILENAMES: Mapping[str, str] = {
    "score": "score.so",
    "gemv": "gemv.so",
    "hcdown": "down.so",
    "shared": "shared.so",
    "moe": "dec.so",
    "hc": "hc0.so",
    "decgdn": "dg.so",
    "rope": "rope2.so",
    "extra": "extra.so",
}

MMA_LIB_FILENAMES: Mapping[str, str] = {
    "score": "score_flash.so",
    "gemv": "compact_gemv_mma.so",
    "hcdown": "dense_mma.so",
    "shared": "shared_mma.so",
    "moe": "decmoe_packed.so",
    "hc": "hc_prefill_mma.so",
    "decgdn": "decgdn.so",
    "rope": "rope.so",
    "extra": "dense_mma.so",
    "decfast": "decfast_mma.so",
    "compact_gemv": "compact_gemv_mma.so",
    "decfuse": "decfuse_mma.so",
    "prefill_turbo": "prefill_turbo.so",
    "dense_mma": "dense_mma.so",
    "moe_mma": "moe_mma.so",
    "qsa_prefill_mma": "qsa_prefill_mma.so",
    "gdn_prefill_mma": "gdn_prefill_mma.so",
}

_GEMV_CONFIGS: dict[int, int] = {
    i: 2
    for i in (6, 8, 13, 21, 28, 35, 82, 84, 89, 91, 96, 101, 103, 116, 123, 130, 60, 72, 158, 160, 165)
}
_MOE_CONFIGS: dict[int, int] = {44: 3, 45: 4, 53: 3, 54: 4, 139: 3, 140: 4, 148: 3, 149: 4}
_EXTRA_CONFIGS: dict[int, int] = {112: 2, 114: 2, 119: 2, 124: 2, 74: 4, 89: 2}
_HCDOWN_CFG = 1
_SHARED_GATE_CFG = 5
_SHARED_DOWN_CFG = 4
_HC_MODE = "fm_compat"
_DECGDN_CFG = 5
_COMPACT_GEMV_CFGS: dict[int, int] = {13: 0, 21: 2, 103: 0, 116: 2}
_COMPACT_MMA_CFGS: dict[int, int] = {13: 2, 21: 2, 103: 2, 116: 2}

_RDATA_FL_PACKED_STATE: dict[tuple[int, int, int], str] = {}
_RDATA_DENSE_UNPACKED_STATE: dict[tuple[int, int, int], str] = {}


def _rdata_key(rdata: object) -> tuple[int, int, int]:
    return (id(rdata), int(rdata.data_ptr()), int(rdata.numel()) * int(rdata.element_size()))


def _set_rdata_state(state_map: dict[tuple[int, int, int], str], rdata: object, state: str) -> None:
    key = _rdata_key(rdata)
    if key not in state_map:
        weakref.finalize(rdata, state_map.pop, key, None)
    state_map[key] = state


@dataclass
class NativeExtraGroupsStats:
    """Serializable aggregate statistics for the MR100 extra adapter groups."""

    score: score49.ScoreStats
    gemv: gemv61.GemvStats
    hcdown: hcdown55.HcDownStats
    shared: shared56.SharedStats
    moe: moe57.MoeStats
    hc: hc51.HcStats
    decgdn: dg68.DecGdnStats
    rope: rope66.RopeStats
    extra: extra70.ExtraStats
    decfast: decfast.DecFastStats | None = None
    compact_gemv: compact_gemv.CompactGemvStats | None = None
    decfuse: decfuse.DecFuseStats | None = None
    prefill_turbo: prefill_turbo.PrefillTurboStats | None = None


def _resolve_bundle_paths(resolved_dir: Path, *, mma: bool) -> tuple[dict[str, Path], Path | None, Path | None]:
    paths: dict[str, Path] = {}
    if mma:
        for key, filename in MMA_LIB_FILENAMES.items():
            lib_path = resolved_dir / filename
            if not lib_path.is_file():
                raise FileNotFoundError(f"Missing required MR100 MMA library '{filename}' in {resolved_dir}")
            paths[key] = lib_path
        compact_meta = resolved_dir / "compact_w8a16.json"
        compact_bin = resolved_dir / "compact_w8a16.bin"
        for req in (compact_meta, compact_bin):
            if not req.is_file():
                raise FileNotFoundError(f"Missing required MR100 compact weight file '{req.name}' in {resolved_dir}")
        validate_libraries(resolved_dir, set(MMA_LIB_FILENAMES.values()))
        return paths, compact_meta, compact_bin

    for key, filename in EXTRA_LIB_FILENAMES.items():
        lib_path = resolved_dir / filename
        if not lib_path.is_file():
            raise FileNotFoundError(f"Missing MR100 extra library '{filename}' in {resolved_dir}")
        paths[key] = lib_path
    compact_lib = resolved_dir / "compact_gemv.so"
    compact_meta = resolved_dir / "compact_w8a16.json"
    compact_bin = resolved_dir / "compact_w8a16.bin"
    if compact_lib.is_file() and compact_meta.is_file() and compact_bin.is_file():
        paths["compact_gemv"] = compact_lib
    else:
        compact_meta = None
        compact_bin = None
    for opt_key, opt_name in (("decfast", "decfast.so"), ("decfuse", "decfuse.so")):
        cand = resolved_dir / opt_name
        if cand.is_file():
            paths[opt_key] = cand
    return paths, compact_meta, compact_bin


def _extract_frame_bases(runtime, n_specs: int) -> tuple[list[int], list[int]] | None:
    codegen = getattr(runtime, "codegen", None)
    if not isinstance(codegen, Mapping):
        return None
    tables = codegen.get("function_offset_tables")
    if not isinstance(tables, Sequence) or not tables:
        return None
    t0 = tables[0]
    values = t0.get("values")
    strides = t0.get("linear_strides")
    if not isinstance(values, Sequence):
        return None
    if n_specs == QSA_DECODE_KERNEL_COUNT:
        if len(values) < 120:
            return None
        lin_frames = [int(values[i * 4 + 1]) for i in range(30)]
    elif n_specs == _PREFILL_KERNEL_COUNT:
        if not isinstance(strides, Sequence) or len(values) < 150 or len(strides) < 150:
            return None
        lin_frames = [int(values[i * 5 + 1]) + 2048 * int(strides[i * 5 + 1]) for i in range(30)]
    else:
        return None
    qsa_frames = [2680345856 + q * 2151126784 for q in range(10)]
    return lin_frames, qsa_frames


def _validate_rdata_for_inplace(
    arguments: Sequence[object],
    device,
    state_map: dict[tuple[int, int, int], str],
):
    if len(arguments) <= 18:
        return None, None, None, False
    from flagmega.runtime.entries.tensor_abi import _torch

    torch = _torch()
    rdata = arguments[18]
    if not isinstance(rdata, torch.Tensor) or not rdata.is_cuda or not rdata.is_contiguous():
        return None, None, None, False
    resolved = torch.device(device)
    if resolved.index is None:
        resolved = torch.device("cuda", torch.cuda.current_device())
    if rdata.device != resolved:
        return None, None, None, False
    prior = state_map.get(_rdata_key(rdata))
    if prior == "ready":
        return torch, resolved, rdata, True
    if prior in ("mutating", "corrupt"):
        raise RuntimeError(f"MR100 rdata tensor is in unsafe in-place mutation state: {prior}")
    with torch.cuda.device(resolved):
        if torch.cuda.is_current_stream_capturing():
            return None, None, None, False
    return torch, resolved, rdata, False


class Mr100ExtraGroups:
    """Explicit bundle of validated MR100 C++ adapter groups."""

    def __init__(self, directory: Path, *, mma: bool = False, bf16_routed_moe: bool = True) -> None:
        resolved_dir = Path(directory).resolve()
        if not resolved_dir.is_dir():
            raise FileNotFoundError(f"MR100 extra libraries directory not found: {resolved_dir}")
        self.directory = resolved_dir
        self._mma = bool(mma)
        self._bf16_routed_moe = bool(mma and bf16_routed_moe)

        paths, compact_meta, compact_bin = _resolve_bundle_paths(resolved_dir, mma=mma)
        self.inplace_fl_packed = bool(mma)
        self._pack_inplace_fn = None
        self.inplace_dense_unpacked = False
        self._unpack_dense_fn = None
        self.use_score_flash = bool(mma)
        self._hcdown_cfg = 98 if mma else _HCDOWN_CFG
        self._compact_blob_cache: list[object] = []
        self._compact_cfgs = dict(_COMPACT_MMA_CFGS if mma else _COMPACT_GEMV_CFGS)

        decfuse_lib = decfuse._load_library(paths["decfuse"]) if "decfuse" in paths else None
        self.has_hc_up_mix4 = bool(
            decfuse_lib is not None and decfuse_lib[8] is not None and decfuse_lib[9] is not None
        )
        excluded_gemv: set[int] = set()
        if "compact_gemv" in paths:
            excluded_gemv |= set(compact_gemv.COMPACT_ENTRY_IDS)
        if self.has_hc_up_mix4:
            excluded_gemv |= set(decfuse.DECFUSE_GEMV_ENTRY_IDS)
        gemv_cfgs = (
            {k: v for k, v in _GEMV_CONFIGS.items() if k not in excluded_gemv}
            if excluded_gemv
            else _GEMV_CONFIGS
        )
        self._gemv_selected = gemv61._normalize_configs(gemv_cfgs)
        self._moe_selected = moe57._normalize_configs(_MOE_CONFIGS)
        self._extra_configs = extra70._validate_configs(_EXTRA_CONFIGS)
        self._hc_mode_int, hc_mode_name = hc51._normalize_mode(_HC_MODE)

        self._libs = self._load_all_libs(paths, compact_meta, compact_bin, decfuse_lib)
        self._configure_inplace_hooks(decfuse_lib)
        gate_name, down_name = self._validate_shared_configs()
        self.stats = self._init_stats(hc_mode_name, gate_name, down_name)
        self._adapter_refs: list[weakref.ref] = []

    def _load_all_libs(
        self,
        paths: Mapping[str, Path],
        compact_meta: Path | None,
        compact_bin: Path | None,
        decfuse_lib,
    ) -> dict[str, object]:
        libs: dict[str, object] = {
            "score": score49._load_library(
                paths["score"],
                symbol="q4_score_flash" if self.use_score_flash else "q4_score",
            ),
            "gemv": gemv61._load_library(paths["gemv"], mma_bf16=self._mma),
            "hcdown": hcdown55._load_library(paths["hcdown"]),
            "shared": shared56._load_library(paths["shared"]),
            "moe": moe57._load_library(
                paths["moe"], strict_routes=self._mma and not self._bf16_routed_moe, require_sum=self._mma,
            ),
            "hc": hc51._load_library(paths["hc"]),
            "decgdn": dg68._load_library(paths["decgdn"]),
            "rope": rope66._load_library(paths["rope"]),
            "extra": extra70._load_library(paths["extra"]),
        }
        if "decfast" in paths:
            libs["decfast"] = decfast._load_library(paths["decfast"])
        if "compact_gemv" in paths and compact_meta is not None and compact_bin is not None:
            libs["compact_gemv"] = compact_gemv._load_library(paths["compact_gemv"], compact_meta, compact_bin)
        if decfuse_lib is not None:
            libs["decfuse"] = decfuse_lib
        if "prefill_turbo" in paths:
            libs["prefill_turbo"] = prefill_turbo._load_library(paths["prefill_turbo"])
        return libs

    def _configure_inplace_hooks(self, decfuse_lib) -> None:
        if self.inplace_fl_packed:
            fn = self._libs["moe"][0].fm_pack_q4_0_inplace
            fn.argtypes = (
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_void_p,
            )
            fn.restype = ctypes.c_int
            self._pack_inplace_fn = fn
        if self._mma and "compact_gemv" in self._libs and decfuse_lib is not None:
            unpack_fn = getattr(self._libs["hcdown"][0], "fm_unpack_tiled16_inplace", None)
            rm_hc_fn = getattr(decfuse_lib[0], "q4_df_uses_rowmajor_hc", None)
            if unpack_fn is not None and rm_hc_fn is not None:
                rm_hc_fn.argtypes = ()
                rm_hc_fn.restype = ctypes.c_int
                if int(rm_hc_fn()) == 1:
                    unpack_fn.argtypes = (
                        ctypes.c_void_p,
                        ctypes.c_void_p,
                        ctypes.c_int,
                        ctypes.c_int,
                        ctypes.c_void_p,
                    )
                    unpack_fn.restype = ctypes.c_int
                    self._unpack_dense_fn = unpack_fn
                    self.inplace_dense_unpacked = True
                    self._hcdown_cfg = 100

    def _validate_shared_configs(self) -> tuple[str, str]:
        shared_lib = self._libs["shared"]
        num_gate = int(shared_lib[1]())
        num_down = int(shared_lib[2]())
        if num_gate <= _SHARED_GATE_CFG or num_down <= _SHARED_DOWN_CFG:
            raise ValueError(
                f"MR100 shared.so config out of range: gate={_SHARED_GATE_CFG}/{num_gate}, "
                f"down={_SHARED_DOWN_CFG}/{num_down}"
            )
        raw_gname = shared_lib[3](_SHARED_GATE_CFG)
        raw_dname = shared_lib[4](_SHARED_DOWN_CFG)
        gate_name = raw_gname.decode("utf-8", errors="replace") if isinstance(raw_gname, bytes) else None
        down_name = raw_dname.decode("utf-8", errors="replace") if isinstance(raw_dname, bytes) else None
        if gate_name in (None, "invalid") or down_name in (None, "invalid"):
            raise ValueError("Unsupported MR100 shared-expert config in shared.so")
        return gate_name, down_name

    def _init_stats(self, hc_mode_name: str, gate_name: str, down_name: str) -> NativeExtraGroupsStats:
        return NativeExtraGroupsStats(
            score=score49.ScoreStats(enabled=True),
            gemv=gemv61.GemvStats(
                configs=dict(self._gemv_selected),
                enabled=True,
                registered_by_entry={eid: 0 for eid in self._gemv_selected},
                launched_by_entry={eid: 0 for eid in self._gemv_selected},
                captured_by_entry={eid: 0 for eid in self._gemv_selected},
                fallbacks_by_entry={eid: 0 for eid in self._gemv_selected},
            ),
            hcdown=hcdown55.HcDownStats(cfg=self._hcdown_cfg, enabled=True),
            shared=shared56.SharedStats(
                gate_cfg=_SHARED_GATE_CFG,
                down_cfg=_SHARED_DOWN_CFG,
                gate_cfg_name=gate_name,
                down_cfg_name=down_name,
                enabled=True,
            ),
            moe=moe57.MoeStats(
                configs=dict(self._moe_selected),
                enabled=True,
                registered_by_entry={eid: 0 for eid in self._moe_selected},
                launched_by_entry={eid: 0 for eid in self._moe_selected},
                captured_by_entry={eid: 0 for eid in self._moe_selected},
                fallbacks_by_entry={eid: 0 for eid in self._moe_selected},
            ),
            hc=hc51.HcStats(mode=self._hc_mode_int, mode_name=hc_mode_name, enabled=True),
            decgdn=dg68.DecGdnStats(cfg=_DECGDN_CFG, enabled=True),
            rope=rope66.RopeStats(enabled=True),
            extra=extra70.ExtraStats(
                configs=dict(self._extra_configs),
                enabled=True,
                by_entry=extra70._init_by_entry(self._extra_configs),
            ),
            decfast=decfast.DecFastStats(enabled=True) if "decfast" in self._libs else None,
            compact_gemv=compact_gemv.CompactGemvStats(enabled=True) if "compact_gemv" in self._libs else None,
            decfuse=decfuse.DecFuseStats(enabled=True) if "decfuse" in self._libs else None,
            prefill_turbo=prefill_turbo.PrefillTurboStats(enabled=True) if "prefill_turbo" in self._libs else None,
        )

    def ensure_inplace_fl_packed(
        self,
        runtime,
        n_specs: int,
        arguments: Sequence[object],
        device,
    ) -> bool:
        if not self.inplace_fl_packed or self._pack_inplace_fn is None:
            return False
        torch, resolved, rdata, already_ready = _validate_rdata_for_inplace(
            arguments, device, _RDATA_FL_PACKED_STATE
        )
        if already_ready:
            return True
        if rdata is None:
            return False
        frames = _extract_frame_bases(runtime, n_specs)
        if frames is None:
            return False
        lin_frames, qsa_frames = frames
        rdata_ptr = int(rdata.data_ptr())
        rdata_nbytes = int(rdata.numel()) * int(rdata.element_size())
        routed_bytes, shared_bytes = 256 * 589824, 589824
        tasks: list[tuple[int, int, int, int, int]] = []
        for wf in lin_frames:
            tasks.extend(
                (
                    (wf + 0, 256, 2048, 16, routed_bytes),
                    (wf + 151266304, 256, 512, 64, routed_bytes),
                    (wf + 302261248, 256, 512, 64, routed_bytes),
                    (wf + 538584064, 1, 512, 64, shared_bytes),
                    (wf + 539173888, 1, 512, 64, shared_bytes),
                    (wf + 539763712, 1, 2048, 16, shared_bytes),
                )
            )
        for wf in qsa_frames:
            tasks.extend(
                (
                    (wf + 0, 256, 2048, 16, routed_bytes),
                    (wf + 151003136, 256, 512, 64, routed_bytes),
                    (wf + 301998080, 256, 512, 64, routed_bytes),
                    (wf + 528296704, 1, 512, 64, shared_bytes),
                    (wf + 528886528, 1, 512, 64, shared_bytes),
                    (wf + 529476352, 1, 2048, 16, shared_bytes),
                )
            )
        if any(off < 0 or off + nb > rdata_nbytes for off, _, _, _, nb in tasks):
            return False

        stream_ptr = ctypes.c_void_p(int(torch.cuda.current_stream(resolved).cuda_stream))
        tmp = torch.empty(routed_bytes, dtype=torch.uint8, device=resolved)
        tmp_ptr = ctypes.c_void_p(int(tmp.data_ptr()))
        _set_rdata_state(_RDATA_FL_PACKED_STATE, rdata, "mutating")
        try:
            for off, e, n, g, _nb in tasks:
                rc = self._pack_inplace_fn(ctypes.c_void_p(rdata_ptr + off), tmp_ptr, e, n, g, stream_ptr)
                if rc != 0:
                    raise RuntimeError(
                        f"MR100 fm_pack_q4_0_inplace failed at off={off} (E={e},N={n},G={g}): rc={rc}"
                    )
            torch.cuda.synchronize(resolved)
        except Exception:
            _set_rdata_state(_RDATA_FL_PACKED_STATE, rdata, "corrupt")
            raise
        del tmp
        _set_rdata_state(_RDATA_FL_PACKED_STATE, rdata, "ready")
        return True

    def ensure_inplace_dense_unpacked(
        self,
        runtime,
        n_specs: int,
        arguments: Sequence[object],
        device,
    ) -> bool:
        if not self.inplace_dense_unpacked or self._unpack_dense_fn is None:
            return False
        torch, resolved, rdata, already_ready = _validate_rdata_for_inplace(
            arguments, device, _RDATA_DENSE_UNPACKED_STATE
        )
        if already_ready:
            return True
        if rdata is None:
            return False
        frames = _extract_frame_bases(runtime, n_specs)
        if frames is None:
            return False
        lin_frames, qsa_frames = frames
        rdata_ptr = int(rdata.data_ptr())
        rdata_nbytes = int(rdata.numel()) * int(rdata.element_size())
        tasks: list[tuple[int, int, int]] = []
        for wf in lin_frames:
            tasks.extend(
                (
                    (wf + 478422016, 2048, 12288),
                    (wf + 453256192, 4096, 2048),
                    (wf + 470033408, 256, 8192),
                    (wf + 474227712, 256, 8192),
                    (wf + 528753664, 8192, 264),
                    (wf + 533079040, 8192, 264),
                )
            )
        for wf in qsa_frames:
            tasks.extend(
                (
                    (wf + 452993024, 2048, 8192),
                    (wf + 490741760, 4096, 2048),
                    (wf + 507518976, 256, 8192),
                    (wf + 518529024, 8192, 264),
                    (wf + 522854400, 8192, 264),
                )
            )
        max_bytes = 0
        for off, k, n in tasks:
            nb = k * n * 2
            if off < 0 or off + nb > rdata_nbytes:
                return False
            if nb > max_bytes:
                max_bytes = nb

        stream_ptr = ctypes.c_void_p(int(torch.cuda.current_stream(resolved).cuda_stream))
        tmp = torch.empty(max_bytes, dtype=torch.uint8, device=resolved)
        tmp_ptr = ctypes.c_void_p(int(tmp.data_ptr()))
        _set_rdata_state(_RDATA_DENSE_UNPACKED_STATE, rdata, "mutating")
        try:
            for off, k, n in tasks:
                rc = self._unpack_dense_fn(ctypes.c_void_p(rdata_ptr + off), tmp_ptr, k, n, stream_ptr)
                if rc != 0:
                    raise RuntimeError(f"MR100 fm_unpack_tiled16_inplace failed at off={off} (K={k},N={n}): rc={rc}")
            torch.cuda.synchronize(resolved)
        except Exception:
            _set_rdata_state(_RDATA_DENSE_UNPACKED_STATE, rdata, "corrupt")
            raise
        del tmp
        _set_rdata_state(_RDATA_DENSE_UNPACKED_STATE, rdata, "ready")
        return True

    def _prepare_decode_groups(self, runtime, specs, arguments, device, track) -> list[object]:
        skip_moe_dispatch = "decfuse" in self._libs and self.stats.decfuse is not None
        fuse_routed_sum = bool(
            skip_moe_dispatch
            and self.inplace_fl_packed
            and len(self._libs["moe"]) > 3
            and self._libs["moe"][3] is not None
        )
        score_grp = track(
            score49._prepare_score_adapter, lib_tuple=self._libs["score"],
            stats=self.stats.score, flash_mode=self.use_score_flash,
        )
        gemv_grp = track(
            gemv61._prepare_gemv_adapter, lib_tuple=self._libs["gemv"],
            selected=self._gemv_selected, stats=self.stats.gemv,
        )
        moe_grp = track(
            moe57._prepare_moe_adapter, lib_tuple=self._libs["moe"],
            selected=self._moe_selected, stats=self.stats.moe,
            skip_dispatch=skip_moe_dispatch, fuse_routed_sum=fuse_routed_sum,
        )
        decgdn_grp = track(
            dg68._prepare_decgdn_adapter, lib_tuple=self._libs["decgdn"],
            cfg=_DECGDN_CFG, stats=self.stats.decgdn,
        )
        groups: list[object] = [g for g in (score_grp, gemv_grp, decgdn_grp) if g is not None]
        if "decfast" in self._libs and self.stats.decfast is not None:
            grp = track(
                decfast._prepare_decfast_adapter,
                lib_tuple=self._libs["decfast"], stats=self.stats.decfast,
            )
            if grp is not None:
                groups.append(grp)
        if "compact_gemv" in self._libs and self.stats.compact_gemv is not None:
            grp = track(
                compact_gemv._prepare_compact_gemv_adapter, lib_tuple=self._libs["compact_gemv"],
                cfgs=self._compact_cfgs, blob_cache=self._compact_blob_cache, stats=self.stats.compact_gemv,
            )
            if grp is not None:
                groups.append(grp)
                if self.inplace_dense_unpacked and self.stats.compact_gemv.verified_matrices == 80:
                    self.ensure_inplace_dense_unpacked(runtime, len(specs), arguments, device)
        decfuse_grp = None
        if "decfuse" in self._libs and self.stats.decfuse is not None:
            decfuse_grp = track(
                decfuse._prepare_decfuse_adapter, lib_tuple=self._libs["decfuse"],
                stats=self.stats.decfuse, skip_dispatch=skip_moe_dispatch, skip_routed_sum=fuse_routed_sum,
            )
        if (skip_moe_dispatch or fuse_routed_sum) and (moe_grp is None) != (decfuse_grp is None):
            if self.inplace_fl_packed:
                raise RuntimeError("MR100 packed decode requires paired MoE and decfuse adapters")
            if moe_grp is not None:
                moe_grp.uninstall()
                moe_grp = None
                self.stats.moe.prepare_skips += 1
                self.stats.moe.skip_reason = "decfuse_pairing_failed"
            if decfuse_grp is not None:
                decfuse_grp.uninstall()
                decfuse_grp = None
                if self.stats.decfuse is not None:
                    self.stats.decfuse.prepare_skips += 1
                    self.stats.decfuse.skip_reason = "moe_pairing_failed"
        if self.inplace_fl_packed and moe_grp is None:
            raise RuntimeError("MR100 packed decode requires a compatible MoE adapter")
        for grp in (moe_grp, decfuse_grp):
            if grp is not None:
                groups.append(grp)
        return groups

    def _prepare_prefill_groups(self, runtime, specs, arguments, device, track) -> list[object]:
        unpacked = False
        if self.inplace_dense_unpacked:
            unpacked = self.ensure_inplace_dense_unpacked(runtime, len(specs), arguments, device)
        hcdown_cfg = 100 if (self._hcdown_cfg == 100 and unpacked) else (98 if self._mma else _HCDOWN_CFG)
        self.stats.hcdown.cfg = hcdown_cfg
        candidates = [
            track(
                hcdown55._prepare_hcdown_adapter,
                lib_tuple=self._libs["hcdown"], cfg=hcdown_cfg, stats=self.stats.hcdown,
            ),
            track(
                shared56._prepare_shared_adapter, lib_tuple=self._libs["shared"],
                gate_cfg=_SHARED_GATE_CFG, down_cfg=_SHARED_DOWN_CFG, stats=self.stats.shared,
            ),
            track(
                hc51._prepare_hc_adapter,
                lib_tuple=self._libs["hc"], mode=self._hc_mode_int, stats=self.stats.hc,
            ),
            track(
                rope66._prepare_rope_adapter,
                lib_tuple=self._libs["rope"], stats=self.stats.rope,
            ),
            track(
                extra70._prepare_extra_adapter, lib_tuple=self._libs["extra"],
                configs=self._extra_configs, stats=self.stats.extra,
            ),
        ]
        if "prefill_turbo" in self._libs and self.stats.prefill_turbo is not None:
            candidates.append(
                track(
                    prefill_turbo._prepare_prefill_turbo_adapter, lib_tuple=self._libs["prefill_turbo"],
                    stats=self.stats.prefill_turbo, bf16_routed_moe=self._bf16_routed_moe,
                )
            )
        return [grp for grp in candidates if grp is not None]

    def prepare(
        self,
        runtime,
        specs: Sequence[Mapping[str, object]],
        arguments: Sequence[object],
        *,
        device,
        base_adapter: object | None = None,
    ) -> object | None:
        if not isinstance(specs, Sequence) or isinstance(specs, (str, bytes)):
            return base_adapter
        n_specs = len(specs)
        if n_specs not in (QSA_DECODE_KERNEL_COUNT, _PREFILL_KERNEL_COUNT):
            return base_adapter
        created: list[object] = []

        def track(factory, **kwargs):
            group = factory(runtime, specs, arguments, device=device, **kwargs)
            if group is not None:
                created.append(group)
            return group

        try:
            prepare_groups = (
                self._prepare_decode_groups if n_specs == QSA_DECODE_KERNEL_COUNT else self._prepare_prefill_groups
            )
            groups = prepare_groups(runtime, specs, arguments, device, track)
            adapter = base_adapter
            refs = []
            for grp in groups:
                refs.append(weakref.ref(grp))
                adapter = compose_native_adapters(adapter, grp)
            # Commit the MoE layout only after the adapters have been validated and composed.
            if self.inplace_fl_packed and not self.ensure_inplace_fl_packed(runtime, n_specs, arguments, device):
                raise RuntimeError("MR100 could not pack MoE weights in place")
        except Exception:
            for grp in reversed(created):
                if hasattr(grp, "uninstall") and not getattr(grp, "_uninstalled", False):
                    grp.uninstall()
            raise
        self._adapter_refs.extend(refs)
        return adapter

    def uninstall(self) -> None:
        for ref in reversed(self._adapter_refs):
            grp = ref()
            if grp is not None and hasattr(grp, "uninstall"):
                grp.uninstall()
        self._adapter_refs.clear()
        self._compact_blob_cache.clear()


def create_extra_groups(
    directory: str | PathLike[str],
    *,
    mma: bool = False,
    bf16_routed_moe: bool = True,
) -> Mr100ExtraGroups:
    """Create a validated MR100 extra-groups bundle from a directory of compiled .so files."""
    return Mr100ExtraGroups(Path(directory), mma=mma, bf16_routed_moe=bf16_routed_moe)
