# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Hexagon v81 ggml-flagos serve-only artifact schema, verification, export, and managed server backend."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import uuid
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from flagmega.artifacts.manifest import resolve_artifact_path
from flagmega.artifacts.serve_package import ServeExportResult, verify_serve_file_entries
from flagmega.errors import ArtifactError
from flagmega.io.file_integrity import hash_file, write_json_atomic
from flagmega.serving.ggml import LlamaServerSession, pick_free_port
from flagmega.serving.hardware import normalize_token

HEXAGON_GGML_SERVE_SCHEMA = "flagmega.hexagon-ggml-serve/v1"
HEXAGON_GGML_BACKEND = "hexagon-ggml"
_IGNORED_EXPORT_FILES = frozenset({"artifact.json", "SHA256SUMS.txt", ".gitattributes", ".gitignore"})


def is_hexagon_ggml_manifest(manifest: Mapping[str, Any] | None) -> bool:
    """Return True when ``manifest`` describes a Hexagon ggml-flagos serve-only artifact."""
    if not isinstance(manifest, Mapping):
        return False
    return (
        manifest.get("schema") == HEXAGON_GGML_SERVE_SCHEMA
        or str(manifest.get("codegen_backend") or "") == HEXAGON_GGML_BACKEND
    )


def _canonical_files_digest(files: Mapping[str, Mapping[str, Any]]) -> str:
    payload = json.dumps(
        {key: {"nbytes": int(val["nbytes"]), "sha256": str(val["sha256"])} for key, val in sorted(files.items())},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _parse_positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool):
        raise ArtifactError(f"Hexagon serve artifact {label} must be a positive integer, got {value!r}.")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as error:
        raise ArtifactError(f"Hexagon serve artifact {label} must be a positive integer, got {value!r}.") from error
    if parsed <= 0:
        raise ArtifactError(f"Hexagon serve artifact {label} must be a positive integer, got {parsed}.")
    return parsed


def _parse_quantization_label(value: Any, label: str) -> str:
    if not isinstance(value, str):
        raise ArtifactError(f"Hexagon serve artifact {label} must be a non-empty string, got {value!r}.")
    cleaned = value.strip()
    if not cleaned:
        raise ArtifactError(f"Hexagon serve artifact {label} must be a non-empty string, got {value!r}.")
    if not normalize_token(cleaned):
        raise ArtifactError(
            f"Hexagon serve artifact {label} must contain an alphanumeric token, got {value!r}."
        )
    return cleaned


def _resolve_quantization(rel_meta: Mapping[str, Any], quantization: Any) -> str:
    raw_declared = rel_meta.get("quantization")
    declared_quant = (
        _parse_quantization_label(raw_declared, "release.json quantization")
        if raw_declared is not None
        else None
    )
    requested_quant = (
        _parse_quantization_label(quantization, "quantization")
        if quantization is not None
        else None
    )
    if (
        requested_quant is not None
        and declared_quant is not None
        and normalize_token(requested_quant) != normalize_token(declared_quant)
    ):
        raise ArtifactError(
            f"Requested quantization {requested_quant!r} disagrees with release.json quantization {declared_quant!r}."
        )
    if declared_quant is not None:
        return declared_quant
    if requested_quant is not None:
        return requested_quant
    return "q4_k_m"


def _read_part_manifest_capacity(manifest_path: Path) -> int:
    if not manifest_path.is_file():
        raise ArtifactError(f"Hexagon serve artifact is missing subpart manifest {manifest_path}.")
    try:
        lines = manifest_path.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise ArtifactError(f"Failed to read subpart manifest {manifest_path}: {error}") from error
    for line in lines:
        parts = line.split()
        if len(parts) == 2 and parts[0] == "capacity":
            try:
                capacity = int(parts[1])
            except ValueError as error:
                raise ArtifactError(f"Invalid capacity line {line!r} in {manifest_path}.") from error
            if capacity <= 0:
                raise ArtifactError(f"Subpart manifest {manifest_path} capacity must be positive, got {capacity}.")
            return capacity
    raise ArtifactError(f"Subpart manifest {manifest_path} is missing a 'capacity <tokens>' entry.")


def _resolve_parts_context(parts_dir: Path, subparts: int) -> int:
    if subparts <= 0:
        raise ArtifactError(f"Hexagon serve artifact subparts must be positive, got {subparts}.")
    capacities: list[tuple[int, int]] = []
    for idx in range(subparts):
        manifest_file = parts_dir / f"decode-s{idx}" / "assets" / "ggml" / "manifest.txt"
        capacities.append((idx, _read_part_manifest_capacity(manifest_file)))
    expected = capacities[0][1]
    for idx, cap in capacities[1:]:
        if cap != expected:
            raise ArtifactError(
                f"Subpart context capacity mismatch: decode-s0 has {expected}, decode-s{idx} has {cap}."
            )
    return expected


_REQUIRED_BIN_FILES = ("ggml-flagos.dll", "flagmega_rt.dll", "flagmega_hexagon_host.dll")
_REQUIRED_NPU_FILES = ("libhexagon_buffer_runner_skel.so",)
_REQUIRED_PART_GGML_FILES = ("manifest.txt", "derived.bin", "init.bin")


def _join_rel(parent: str, name: str) -> str:
    return name if not parent or parent == "." else f"{parent}/{name}"


def _require_runtime_file(root: Path, files: Mapping[str, Any], rel_path: str, label: str) -> None:
    if rel_path not in files:
        raise ArtifactError(
            f"Hexagon serve artifact manifest 'files' is missing required {label} {rel_path!r}."
        )
    if not resolve_artifact_path(root, rel_path).is_file():
        raise ArtifactError(f"Hexagon serve artifact is missing required {label} {rel_path!r}.")


_FMR_MANIFEST_FORMAT = 2
_FMR_CHUNK_TABLE_MAGIC = 0x314B4E5548434D46
_FMR_CHUNK_TABLE_MAX = 4096
_U64_MAX = (1 << 64) - 1
_I64_MAX = (1 << 63) - 1
_I64_MIN = -(1 << 63)


def _parse_manifest_u64(token: str, base: int) -> int:
    if not token or token[0] in "+-":
        raise ValueError(f"invalid unsigned integer {token!r}")
    if base == 10:
        if not token.isascii() or not token.isdigit():
            raise ValueError(f"invalid unsigned decimal {token!r}")
        value = int(token, 10)
    elif base == 16:
        digits = token[2:] if token.lower().startswith("0x") else token
        if not digits or not all(ch in "0123456789abcdefABCDEF" for ch in digits):
            raise ValueError(f"invalid unsigned hex {token!r}")
        value = int(digits, 16)
    else:
        raise ValueError(f"unsupported base {base}")
    if value < 0 or value > _U64_MAX:
        raise ValueError(f"unsigned integer out of range: {token!r}")
    return value


def _parse_manifest_i64(token: str) -> int:
    if not token:
        raise ValueError("empty signed integer")
    digits = token[1:] if token[0] in "+-" else token
    if not digits or not digits.isascii() or not digits.isdigit():
        raise ValueError(f"invalid signed integer {token!r}")
    value = int(token, 10)
    if value < _I64_MIN or value > _I64_MAX:
        raise ValueError(f"signed integer out of range: {token!r}")
    return value


def _check_library_chunk_tables(data: bytes, cuts: list[int], library_path: Path, manifest_path: Path) -> None:
    magic_bytes = struct.pack("<Q", _FMR_CHUNK_TABLE_MAGIC)
    expected_chunks = len(cuts) - 1
    size = len(data)
    pos = 0
    while True:
        at = data.find(magic_bytes, pos)
        if at < 0 or at + 24 > size:
            break
        n_chunks = struct.unpack_from("<Q", data, at + 8)[0]
        word_count = 3 + 2 * n_chunks
        if n_chunks == 0 or n_chunks > _FMR_CHUNK_TABLE_MAX or (size - at) // 8 < word_count:
            pos = at + 1
            continue
        words = struct.unpack_from(f"<{word_count}Q", data, at)
        checksum = sum(words[:-1]) & _U64_MAX
        if words[-1] != ((~checksum) & _U64_MAX):
            pos = at + 1
            continue
        if n_chunks != expected_chunks:
            raise ArtifactError(
                f"Library {library_path.name!r} was built for {n_chunks} rdata chunks, "
                f"but {manifest_path} declares {expected_chunks}."
            )
        for idx in range(n_chunks):
            lo, hi = words[2 + 2 * idx], words[3 + 2 * idx]
            if lo != cuts[idx] or hi != cuts[idx + 1]:
                raise ArtifactError(
                    f"Library {library_path.name!r} chunk {idx} is [{lo}, {hi}), "
                    f"but {manifest_path} declares [{cuts[idx]}, {cuts[idx + 1]})."
                )
        pos = at + 8 * (word_count - 1)


@dataclass
class _PartManifestState:
    target: str | None = None
    artifact_version: str | None = None
    kv_layout: str | None = None
    block_count: int = 0
    capacity: int = 0
    library_name: str | None = None
    library_crc: int = 0
    library_bytes: int = 0
    rdata_bytes: int = 0
    cuts: list[int] | None = None
    weights: list[tuple[str, int, int, int]] | None = None
    derived_records: list[tuple[int, int, int]] | None = None
    programs: list[dict[str, Any]] | None = None

    def __post_init__(self) -> None:
        self.cuts = []
        self.weights = []
        self.derived_records = []
        self.programs = []


def _require_fields(parts: list[str], count: int, manifest_path: Path, line_no: int) -> None:
    if len(parts) != count:
        raise ArtifactError(
            f"{manifest_path}:{line_no}: record {parts[0]!r} takes {count - 1} fields, has {len(parts) - 1}."
        )


def _set_unique_field(
    state: _PartManifestState, attr: str, value: str, manifest_path: Path, line_no: int, key: str,
) -> None:
    if getattr(state, attr) is not None:
        raise ArtifactError(f"{manifest_path}:{line_no}: record {key!r} repeated.")
    setattr(state, attr, value)


def _parse_bounded_u64(
    token: str, *, base: int, lo: int, hi: int, label: str, manifest_path: Path, line_no: int,
) -> int:
    try:
        parsed = _parse_manifest_u64(token, base)
    except ValueError as error:
        raise ArtifactError(f"{manifest_path}:{line_no}: bad {label} {token!r}.") from error
    if parsed < lo or parsed > hi:
        raise ArtifactError(f"{manifest_path}:{line_no}: bad {label} {token!r}.")
    return parsed


def _record_manifest_chunk(state: _PartManifestState, parts: list[str], manifest_path: Path, line_no: int) -> None:
    assert state.cuts is not None
    lo = _parse_bounded_u64(
        parts[1], base=10, lo=0, hi=_U64_MAX, label="chunk", manifest_path=manifest_path, line_no=line_no,
    )
    hi = _parse_bounded_u64(
        parts[2], base=10, lo=0, hi=_U64_MAX, label="chunk", manifest_path=manifest_path, line_no=line_no,
    )
    if not state.cuts:
        if lo != 0:
            raise ArtifactError(f"{manifest_path}:{line_no}: chunk {lo} {hi} does not continue from 0.")
        state.cuts.extend((0, hi))
    elif lo != state.cuts[-1] or hi <= lo:
        raise ArtifactError(f"{manifest_path}:{line_no}: chunk {lo} {hi} does not continue the chunks before it.")
    else:
        state.cuts.append(hi)


def _record_manifest_program(state: _PartManifestState, parts: list[str], manifest_path: Path, line_no: int) -> None:
    assert state.programs is not None
    prog_id = _parse_bounded_u64(
        parts[1], base=10, lo=0, hi=_U64_MAX, label="program", manifest_path=manifest_path, line_no=line_no,
    )
    rows = _parse_bounded_u64(
        parts[2], base=10, lo=1, hi=1_000_000, label="program", manifest_path=manifest_path, line_no=line_no,
    )
    if prog_id != len(state.programs):
        raise ArtifactError(f"{manifest_path}:{line_no}: bad program record (ids count from 0 in order, rows > 0).")
    state.programs.append({"id": prog_id, "rows": rows, "artifact": parts[3], "has_flags": False, "args": []})


def _record_manifest_arg(state: _PartManifestState, parts: list[str], manifest_path: Path, line_no: int) -> None:
    assert state.programs is not None
    if not state.programs:
        raise ArtifactError(f"{manifest_path}:{line_no}: arg record before any program.")
    nbytes = _parse_bounded_u64(
        parts[3], base=10, lo=0, hi=_U64_MAX, label="arg", manifest_path=manifest_path, line_no=line_no,
    )
    try:
        init_off = _parse_manifest_i64(parts[4])
    except ValueError as error:
        raise ArtifactError(f"{manifest_path}:{line_no}: bad arg record for {parts[1]!r}.") from error
    if init_off < -1:
        raise ArtifactError(f"{manifest_path}:{line_no}: bad arg record for {parts[1]!r}.")
    state.programs[-1]["args"].append((parts[1], nbytes, init_off))


def _apply_manifest_record(state: _PartManifestState, parts: list[str], manifest_path: Path, line_no: int) -> None:
    assert state.weights is not None and state.derived_records is not None and state.programs is not None
    key = parts[0]
    expected_counts = {
        "target": 2, "artifact": 3, "kv_layout": 2, "block_count": 2, "capacity": 2,
        "library": 4, "rdata": 2, "chunk": 3, "weight": 5, "derived": 4, "program": 4, "flags": 2, "arg": 6,
    }
    if key not in expected_counts:
        raise ArtifactError(f"{manifest_path}:{line_no}: unknown record {key!r}.")
    _require_fields(parts, expected_counts[key], manifest_path, line_no)
    if key in ("target", "kv_layout"):
        _set_unique_field(state, key, parts[1], manifest_path, line_no, key)
    elif key == "artifact":
        _set_unique_field(state, "artifact_version", parts[1], manifest_path, line_no, key)
    elif key == "block_count":
        state.block_count = _parse_bounded_u64(
            parts[1], base=10, lo=1, hi=1_000_000, label="block_count", manifest_path=manifest_path, line_no=line_no,
        )
    elif key == "capacity":
        state.capacity = _parse_bounded_u64(
            parts[1], base=10, lo=1, hi=_I64_MAX, label="capacity", manifest_path=manifest_path, line_no=line_no,
        )
    elif key == "library":
        _set_unique_field(state, "library_name", parts[3], manifest_path, line_no, key)
        state.library_crc = _parse_bounded_u64(
            parts[1], base=16, lo=0, hi=0xFFFFFFFF, label="library", manifest_path=manifest_path, line_no=line_no,
        )
        state.library_bytes = _parse_bounded_u64(
            parts[2], base=10, lo=1, hi=_U64_MAX, label="library", manifest_path=manifest_path, line_no=line_no,
        )
    elif key == "rdata":
        if state.rdata_bytes != 0:
            raise ArtifactError(f"{manifest_path}:{line_no}: bad or repeated rdata record.")
        state.rdata_bytes = _parse_bounded_u64(
            parts[1], base=10, lo=1, hi=_U64_MAX, label="rdata", manifest_path=manifest_path, line_no=line_no,
        )
    elif key == "chunk":
        _record_manifest_chunk(state, parts, manifest_path, line_no)
    elif key == "weight":
        off = _parse_bounded_u64(
            parts[2], base=10, lo=0, hi=_U64_MAX, label="weight", manifest_path=manifest_path, line_no=line_no,
        )
        nbytes = _parse_bounded_u64(
            parts[3], base=10, lo=1, hi=_U64_MAX, label="weight", manifest_path=manifest_path, line_no=line_no,
        )
        crc_val = _parse_bounded_u64(
            parts[4], base=16, lo=0, hi=0xFFFFFFFF, label="weight", manifest_path=manifest_path, line_no=line_no,
        )
        state.weights.append((parts[1], off, nbytes, crc_val))
    elif key == "derived":
        off = _parse_bounded_u64(
            parts[1], base=10, lo=0, hi=_U64_MAX, label="derived", manifest_path=manifest_path, line_no=line_no,
        )
        nbytes = _parse_bounded_u64(
            parts[2], base=10, lo=1, hi=_U64_MAX, label="derived", manifest_path=manifest_path, line_no=line_no,
        )
        blob_off = _parse_bounded_u64(
            parts[3], base=10, lo=0, hi=_U64_MAX, label="derived", manifest_path=manifest_path, line_no=line_no,
        )
        state.derived_records.append((off, nbytes, blob_off))
    elif key == "program":
        _record_manifest_program(state, parts, manifest_path, line_no)
    elif key == "flags":
        if not state.programs or state.programs[-1]["has_flags"]:
            raise ArtifactError(f"{manifest_path}:{line_no}: flags record not right after its program line.")
        state.programs[-1]["has_flags"] = True
    else:
        _record_manifest_arg(state, parts, manifest_path, line_no)


def _parse_part_manifest(manifest_path: Path) -> _PartManifestState:
    try:
        raw_lines = manifest_path.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise ArtifactError(f"Failed to read subpart manifest {manifest_path}: {error}") from error
    state = _PartManifestState()
    header_seen = False
    for line_no, line in enumerate(raw_lines, start=1):
        parts = line.split()
        if not parts:
            continue
        if not header_seen:
            try:
                version = _parse_manifest_u64(parts[1], 10) if len(parts) == 2 else -1
            except ValueError:
                version = -1
            if len(parts) != 2 or parts[0] != "flagmega-ggml-manifest" or version != _FMR_MANIFEST_FORMAT:
                raise ArtifactError(
                    f"{manifest_path}: not a version-{_FMR_MANIFEST_FORMAT} FlagMega ggml manifest."
                )
            header_seen = True
            continue
        if len(parts) > 7:
            raise ArtifactError(f"{manifest_path}:{line_no}: too many fields.")
        _apply_manifest_record(state, parts, manifest_path, line_no)
    if not header_seen:
        raise ArtifactError(f"{manifest_path}: subpart manifest is empty.")
    return state


def _validate_part_manifest_state(
    state: _PartManifestState, manifest_path: Path, *, derived_size: int, init_size: int,
) -> None:
    assert state.cuts is not None and state.weights is not None
    assert state.derived_records is not None and state.programs is not None
    missing = [
        label
        for label, present in (
            ("target", state.target is not None),
            ("artifact", state.artifact_version is not None),
            ("kv_layout", state.kv_layout is not None),
            ("block_count", state.block_count > 0),
            ("capacity", state.capacity > 0),
            ("library", state.library_name is not None),
            ("rdata", state.rdata_bytes > 0),
            ("chunk", len(state.cuts) >= 2),
            ("program", len(state.programs) > 0),
        )
        if not present
    ]
    if missing:
        raise ArtifactError(f"{manifest_path}: required manifest record(s) missing: {', '.join(missing)}.")
    if state.cuts[-1] != state.rdata_bytes:
        raise ArtifactError(
            f"{manifest_path}: the chunks end at {state.cuts[-1]}, but rdata is {state.rdata_bytes} bytes."
        )
    seen_weights: set[str] = set()
    for name, off, nbytes, _crc in state.weights:
        chunk_idx = 0
        while chunk_idx + 1 < len(state.cuts) and state.cuts[chunk_idx + 1] <= off:
            chunk_idx += 1
        if chunk_idx + 1 >= len(state.cuts) or off + nbytes > state.cuts[chunk_idx + 1]:
            raise ArtifactError(f"{manifest_path}: weight {name!r} [{off}, +{nbytes}) is not inside one chunk.")
        if name in seen_weights:
            raise ArtifactError(f"{manifest_path}: weight {name!r} listed twice.")
        seen_weights.add(name)
    for idx, (off, nbytes, blob_off) in enumerate(state.derived_records):
        if off + nbytes > state.rdata_bytes or blob_off + nbytes > derived_size:
            raise ArtifactError(
                f"{manifest_path}: derived constant {idx} [{off}, +{nbytes}) / blob [{blob_off}, +{nbytes}) "
                f"exceeds rdata ({state.rdata_bytes} bytes) or derived.bin ({derived_size} bytes)."
            )
    for prog in state.programs:
        if not prog["has_flags"]:
            raise ArtifactError(f"{manifest_path}: program {prog['id']} has no flags record.")
        for arg_name, nbytes, init_off in prog["args"]:
            if init_off >= 0 and init_off + nbytes > init_size:
                raise ArtifactError(
                    f"{manifest_path}: arg {arg_name!r} init range [{init_off}, +{nbytes}) "
                    f"exceeds init.bin size ({init_size} bytes)."
                )


def _verify_part_manifest_assets(
    manifest_path: Path,
    library_path: Path,
    derived_path: Path,
    init_path: Path,
    *,
    verify_payloads: bool,
) -> _PartManifestState:
    """Validate ``assets/ggml/manifest.txt`` against the native ``fmr_manifest_open`` contract."""
    state = _parse_part_manifest(manifest_path)
    _validate_part_manifest_state(
        state, manifest_path, derived_size=derived_path.stat().st_size, init_size=init_path.stat().st_size,
    )
    assert state.library_name is not None and state.cuts is not None
    if state.library_name != library_path.name:
        raise ArtifactError(
            f"Subpart manifest {manifest_path} expects library {state.library_name!r}, "
            f"but runtime.library is {library_path.name!r}."
        )
    actual_bytes = library_path.stat().st_size
    if actual_bytes != state.library_bytes:
        raise ArtifactError(
            f"Subpart manifest {manifest_path} expects library size {state.library_bytes} bytes, "
            f"got {actual_bytes} bytes for {library_path.name!r}."
        )
    if verify_payloads:
        lib_data = library_path.read_bytes()
        actual_crc = zlib.crc32(lib_data) & 0xFFFFFFFF
        if actual_crc != state.library_crc:
            raise ArtifactError(
                f"Subpart manifest {manifest_path} expects library CRC-32 {state.library_crc:08x}, "
                f"got {actual_crc:08x} for {library_path.name!r}."
            )
        _check_library_chunk_tables(lib_data, state.cuts, library_path, manifest_path)
    return state


def _verify_bundle_part_compatibility(
    part_states: Sequence[_PartManifestState],
    *,
    expected_target: str | None,
    runtime_context: int,
) -> None:
    """Enforce whole-bundle provider invariants matching ``ggml-flagos`` ``load_manifest_sub``."""
    first = part_states[0]
    for idx, state in enumerate(part_states):
        if state.kv_layout != "llama":
            raise ArtifactError(
                f"Subpart decode-s{idx} uses unsupported kv_layout {state.kv_layout!r}; "
                "ggml-flagos Hexagon provider requires 'llama'."
            )
        if expected_target and state.target != expected_target:
            raise ArtifactError(
                f"Subpart decode-s{idx} target {state.target!r} disagrees with bundle target {expected_target!r}."
            )
        if state.target != first.target:
            raise ArtifactError(
                f"Subpart target mismatch: decode-s0 has {first.target!r}, decode-s{idx} has {state.target!r}."
            )
        if state.block_count != first.block_count:
            raise ArtifactError(
                f"Subpart block_count mismatch: decode-s0 has {first.block_count}, "
                f"decode-s{idx} has {state.block_count}."
            )
        if state.capacity != first.capacity:
            raise ArtifactError(
                f"Subpart context capacity mismatch: decode-s0 has {first.capacity}, "
                f"decode-s{idx} has {state.capacity}."
            )
    if runtime_context != first.capacity:
        raise ArtifactError(
            f"Hexagon serve artifact runtime.context ({runtime_context}) disagrees with compiled part manifest "
            f"capacity ({first.capacity})."
        )


def _verify_runtime_entries(
    root: Path,
    runtime: Mapping[str, Any],
    files: Mapping[str, Any],
    *,
    expected_target: str | None = None,
    verify_payloads: bool = False,
) -> None:
    server_rel = str(runtime["server_binary"])
    library_rel = str(runtime["library"])
    _require_runtime_file(root, files, server_rel, "runtime file")
    _require_runtime_file(root, files, library_rel, "runtime file")

    bin_dir_rel = Path(server_rel).parent.as_posix()
    for name in _REQUIRED_BIN_FILES:
        _require_runtime_file(root, files, _join_rel(bin_dir_rel, name), "launcher/provider library")

    npu_dir_rel = Path(library_rel).parent.as_posix()
    for name in _REQUIRED_NPU_FILES:
        _require_runtime_file(root, files, _join_rel(npu_dir_rel, name), "Hexagon DSP skeleton")

    catalog_rel = str(runtime.get("catalog") or "").strip()
    if not catalog_rel:
        raise ArtifactError("Hexagon serve artifact runtime section is missing 'catalog'.")
    _require_runtime_file(root, files, catalog_rel, "Windows catalog file")

    for optional_key, label in (("certificate", "certificate file"), ("enable_script", "enable script")):
        rel_value = runtime.get(optional_key)
        if rel_value:
            _require_runtime_file(root, files, str(rel_value), label)

    subparts = _parse_positive_int(runtime["subparts"], "runtime.subparts")
    parts_rel = str(runtime["parts_dir"]).strip("/")
    parts_dir = resolve_artifact_path(root, parts_rel)
    library_path = resolve_artifact_path(root, library_rel)
    part_states: list[_PartManifestState] = []
    for idx in range(subparts):
        part_ggml_rel = f"{parts_rel}/decode-s{idx}/assets/ggml"
        for filename in _REQUIRED_PART_GGML_FILES:
            _require_runtime_file(root, files, f"{part_ggml_rel}/{filename}", "subpart asset")
        part_ggml_dir = parts_dir / f"decode-s{idx}" / "assets" / "ggml"
        part_states.append(
            _verify_part_manifest_assets(
                part_ggml_dir / "manifest.txt",
                library_path,
                part_ggml_dir / "derived.bin",
                part_ggml_dir / "init.bin",
                verify_payloads=verify_payloads,
            )
        )

    runtime_context = _parse_positive_int(runtime["context"], "runtime.context")
    _verify_bundle_part_compatibility(
        part_states,
        expected_target=expected_target,
        runtime_context=runtime_context,
    )
    gguf_meta = runtime.get("gguf")
    if isinstance(gguf_meta, Mapping) and gguf_meta.get("path"):
        rel_gguf = str(gguf_meta["path"])
        if rel_gguf not in files:
            raise ArtifactError(f"Hexagon serve artifact manifest 'files' is missing bundled GGUF {rel_gguf!r}.")
        expected = str(gguf_meta.get("sha256") or "").strip().lower()
        recorded = str(files[rel_gguf]["sha256"]).strip().lower()
        if expected and expected != recorded:
            raise ArtifactError(f"Hexagon serve artifact runtime.gguf.sha256 disagrees with files[{rel_gguf!r}].")


def verify_hexagon_ggml_artifact(
    artifact_dir: str | Path,
    *,
    verify_payloads: bool = True,
    trust_verified: bool = False,
) -> dict[str, Any]:
    """Verify a ``flagmega.hexagon-ggml-serve/v1`` directory and its file digests."""
    root = Path(artifact_dir).expanduser().resolve()
    manifest_path = root / "artifact.json"
    if not manifest_path.is_file():
        raise ArtifactError(f"Hexagon serve artifact is missing artifact.json under {root}.")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ArtifactError(f"Invalid JSON in {manifest_path}: {error}") from error
    if not isinstance(manifest, dict) or manifest.get("schema") != HEXAGON_GGML_SERVE_SCHEMA:
        raise ArtifactError(f"Expected {HEXAGON_GGML_SERVE_SCHEMA} in {manifest_path}.")
    if manifest.get("status") != "executable":
        raise ArtifactError(f"Hexagon serve artifact status must be 'executable', got {manifest.get('status')!r}.")
    runtime = manifest.get("runtime")
    if not isinstance(runtime, Mapping):
        raise ArtifactError("Hexagon serve artifact manifest is missing the 'runtime' section.")
    for required_key in ("server_binary", "library", "parts_dir", "subparts", "context"):
        if required_key not in runtime:
            raise ArtifactError(f"Hexagon serve artifact runtime section is missing {required_key!r}.")

    files = manifest.get("files")
    if not isinstance(files, Mapping) or not files:
        raise ArtifactError("Hexagon serve artifact manifest must declare a non-empty 'files' map.")
    verify_serve_file_entries(root, files, verify_payloads=verify_payloads, trust_verified=trust_verified)
    recorded_hash = manifest.get("artifact_semantic_hash")
    expected_hash = _canonical_files_digest(files)
    if recorded_hash != expected_hash:
        raise ArtifactError(
            f"Hexagon serve artifact semantic hash mismatch: expected {expected_hash}, got {recorded_hash!r}."
        )
    expected_target = str(manifest.get("target") or "").strip() or None
    _verify_runtime_entries(
        root,
        runtime,
        files,
        expected_target=expected_target,
        verify_payloads=verify_payloads and not trust_verified,
    )
    return manifest


def _copy_or_link(src: Path, dst: Path, *, hardlink: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    if hardlink:
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def _paths_overlap(first: Path, second: Path) -> bool:
    return first == second or first.is_relative_to(second) or second.is_relative_to(first)


def _collect_exported_files(
    dst: Path,
    resolved_gguf: Path | None,
    gguf_meta: Mapping[str, Any],
    gguf_sha256: str | None,
    *,
    verify: bool = True,
) -> dict[str, dict[str, Any]]:
    files: dict[str, dict[str, Any]] = {}
    for item in sorted(p for p in dst.rglob("*") if p.is_file()):
        rel = item.relative_to(dst).as_posix()
        if rel in _IGNORED_EXPORT_FILES:
            continue
        size = item.stat().st_size
        if resolved_gguf is not None and rel == gguf_meta.get("path"):
            expected_sha = (
                gguf_sha256.strip().lower()
                if gguf_sha256
                else (str(gguf_meta["sha256"]).strip().lower() if gguf_meta.get("sha256") else None)
            )
            if verify:
                actual_sha = hash_file(item).lower()
                if expected_sha and actual_sha != expected_sha:
                    raise ArtifactError(
                        f"SHA-256 digest mismatch for {rel!r}: expected {expected_sha}, got {actual_sha}."
                    )
                digest = actual_sha
            else:
                digest = expected_sha or hash_file(item).lower()
        else:
            digest = hash_file(item).lower()
        files[rel] = {"nbytes": size, "sha256": digest}
    return files


def _replace_directory_atomic(staging: Path, dst: Path) -> None:
    backup: Path | None = None
    if dst.exists():
        backup = dst.parent / f".{dst.name}.backup-{uuid.uuid4().hex[:12]}"
        dst.rename(backup)
    try:
        staging.rename(dst)
    except BaseException:
        if backup is not None and backup.exists() and not dst.exists():
            backup.rename(dst)
        raise
    if backup is not None and backup.exists():
        shutil.rmtree(backup, ignore_errors=True)


def _load_release_metadata(src: Path) -> dict[str, Any]:
    release_json = src / "release.json"
    if not release_json.is_file():
        raise ArtifactError(f"Expected release.json inside unpacked Hexagon runtime directory {src}.")
    try:
        rel_meta = json.loads(release_json.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as error:
        raise ArtifactError(f"Invalid JSON in {release_json}: {error}") from error
    if not isinstance(rel_meta, dict):
        raise ArtifactError(f"Expected a JSON object in {release_json}.")
    for required_key in ("library", "subparts"):
        if required_key not in rel_meta:
            raise ArtifactError(f"Missing required field {required_key!r} in {release_json}.")
    return rel_meta


def _stage_runtime_bundle(
    src: Path,
    staging: Path,
    rel_meta: Mapping[str, Any],
    resolved_gguf: Path | None,
    *,
    hardlink_gguf: bool,
) -> dict[str, Any]:
    assets_dir = staging / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    for folder in ("bin", "npu", "parts", "licenses"):
        src_folder = src / folder
        if src_folder.is_dir():
            shutil.copytree(src_folder, assets_dir / folder)
    for root_file in ("flagmega-test.cer", "enable-npu.ps1", "run.ps1"):
        candidate = src / root_file
        if candidate.is_file():
            shutil.copy2(candidate, assets_dir / root_file)

    gguf_meta = dict(rel_meta.get("gguf") or {})
    if resolved_gguf is not None:
        rel_gguf = f"assets/model/{resolved_gguf.name}"
        _copy_or_link(resolved_gguf, staging / rel_gguf, hardlink=hardlink_gguf)
        gguf_meta["path"] = rel_gguf
        gguf_meta["file"] = resolved_gguf.name
        gguf_meta["bytes"] = resolved_gguf.stat().st_size

    # Keep a standalone release.json alongside assets/run.ps1 so users without `flagmega` can still run it.
    if (assets_dir / "run.ps1").is_file():
        standalone_rel = dict(rel_meta)
        standalone_gguf = dict(gguf_meta)
        if resolved_gguf is not None:
            standalone_gguf["file"] = f"model/{resolved_gguf.name}"
        standalone_rel["gguf"] = standalone_gguf
        write_json_atomic(assets_dir / "release.json", standalone_rel)
    return gguf_meta


def export_hexagon_ggml_artifact(
    source_runtime_dir: str | Path,
    output_dir: str | Path,
    *,
    hardware: str,
    quantization: str | None = None,
    gguf_path: str | Path | None = None,
    gguf_sha256: str | None = None,
    target: str = "hexagon-v81",
    model_family: str | None = None,
    parameter_size: str | None = None,
    extra_args: Sequence[str] | None = None,
    hardlink_gguf: bool = True,
    verify: bool = True,
) -> ServeExportResult:
    """Assemble a verified ``flagmega.hexagon-ggml-serve/v1`` directory from an unpacked Hexagon runtime bundle."""
    src = Path(source_runtime_dir).expanduser().resolve()
    dst = Path(output_dir).expanduser().resolve()
    if not src.is_dir():
        raise ArtifactError(f"Source Hexagon runtime directory does not exist: {src}")
    if _paths_overlap(src, dst):
        raise ArtifactError(f"Output directory {dst} must not overlap source Hexagon runtime directory {src}.")
    if dst.exists() and not dst.is_dir():
        raise ArtifactError(f"Output path {dst} exists and is not a directory.")

    rel_meta = _load_release_metadata(src)
    resolved_quant = _resolve_quantization(rel_meta, quantization)
    subparts = _parse_positive_int(rel_meta["subparts"], "release.json subparts")
    parts_context = _resolve_parts_context(src / "parts", subparts)
    if rel_meta.get("context") is not None:
        declared_context = _parse_positive_int(rel_meta["context"], "release.json context")
        if declared_context != parts_context:
            raise ArtifactError(
                f"release.json context ({declared_context}) disagrees with compiled part manifest capacity "
                f"({parts_context})."
            )
    rel_meta = {**rel_meta, "context": parts_context}
    resolved_gguf: Path | None = None
    if gguf_path is not None:
        resolved_gguf = Path(gguf_path).expanduser().resolve()
        if not resolved_gguf.is_file():
            raise ArtifactError(f"GGUF model file not found: {resolved_gguf}")
        if resolved_gguf.is_relative_to(dst):
            raise ArtifactError(f"Output directory {dst} must not contain source GGUF file {resolved_gguf}.")
    elif gguf_sha256:
        raise ArtifactError("--gguf-sha256 requires --gguf.")

    dst.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{dst.name}.staging-", dir=dst.parent))
    try:
        gguf_meta = _stage_runtime_bundle(src, staging, rel_meta, resolved_gguf, hardlink_gguf=hardlink_gguf)
        files = _collect_exported_files(staging, resolved_gguf, gguf_meta, gguf_sha256, verify=verify)
        if resolved_gguf is not None and gguf_meta.get("path") in files:
            gguf_meta["sha256"] = files[gguf_meta["path"]]["sha256"]

        cert_rel = "assets/flagmega-test.cer" if (staging / "assets" / "flagmega-test.cer").is_file() else None
        enable_rel = "assets/enable-npu.ps1" if (staging / "assets" / "enable-npu.ps1").is_file() else None
        library_name = str(rel_meta["library"])
        resolved_family = model_family or (
            str(rel_meta["model_family"]) if rel_meta.get("model_family") else None
        )
        resolved_params = parameter_size or (
            str(rel_meta["parameter_size"]) if rel_meta.get("parameter_size") else None
        )
        metadata: dict[str, Any] = {
            "hardware": hardware,
            "quantization": resolved_quant,
            "model": str(rel_meta.get("model") or ""),
            "versions": dict(rel_meta.get("versions") or {}),
        }
        if resolved_family:
            metadata["model_family"] = resolved_family
        if resolved_params:
            metadata["parameter_size"] = resolved_params
        manifest: dict[str, Any] = {
            "schema": HEXAGON_GGML_SERVE_SCHEMA,
            "status": "executable",
            "target": target,
            "codegen_backend": HEXAGON_GGML_BACKEND,
            "artifact_semantic_hash": _canonical_files_digest(files),
            "metadata": metadata,
            "runtime": {
                "server_binary": "assets/bin/llama-server.exe",
                "library": f"assets/npu/{library_name}",
                "catalog": "assets/npu/flagmega.cat",
                "certificate": cert_rel,
                "enable_script": enable_rel,
                "parts_dir": "assets/parts",
                "subparts": int(rel_meta["subparts"]),
                "context": int(rel_meta["context"]),
                "threads": 12,
                "batch_size": 1024,
                "ubatch_size": 1024,
                "cpu_tensors": list(rel_meta.get("cpu_tensors") or ()),
                "extra_args": list(extra_args) if extra_args is not None else ["-lzm", "on"],
                "gguf": gguf_meta,
            },
            "files": files,
        }
        write_json_atomic(staging / "artifact.json", manifest)
        if verify:
            verify_hexagon_ggml_artifact(staging, verify_payloads=True, trust_verified=False)
        else:
            _verify_runtime_entries(staging, manifest["runtime"], files, expected_target=target)
        _replace_directory_atomic(staging, dst)
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        raise

    manifest_path = dst / "artifact.json"
    total_bytes = sum(int(entry["nbytes"]) for entry in files.values()) + manifest_path.stat().st_size
    rdata_bytes = int(gguf_meta.get("bytes") or 0)
    return ServeExportResult(
        source_dir=src,
        output_dir=dst,
        file_count=len(files) + 1,
        total_bytes=total_bytes,
        manifest_bytes=manifest_path.stat().st_size,
        rdata_bytes=rdata_bytes,
        artifact_schema=HEXAGON_GGML_SERVE_SCHEMA,
    )


def _find_hexagon_driver_dir() -> Path:
    repo = Path(r"C:\Windows\System32\DriverStore\FileRepository")
    if repo.is_dir():
        candidates = sorted(
            (entry for entry in repo.glob("qcnspmcdm*") if entry.is_dir()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if candidates:
            return candidates[0]
    raise ArtifactError("Hexagon NPU driver (qcnspmcdm*) not found: install the Snapdragon NPU driver first.")


def _check_windows_catalog_signature(catalog_path: Path, enable_script: Path) -> None:
    if sys.platform != "win32" or not catalog_path.is_file():
        return
    cmd = [
        "powershell",
        "-NoProfile",
        "-Command",
        f"(Get-AuthenticodeSignature -LiteralPath '{catalog_path}').Status",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=False)
    except OSError:
        return
    status = proc.stdout.strip()
    if status and status != "Valid":
        raise ArtifactError(
            f"The Hexagon NPU catalog signature is {status!r}. "
            f"Run '{enable_script}' once in an administrator PowerShell and restart Windows."
        )


def _check_no_competing_llama_process() -> None:
    if sys.platform != "win32":
        return
    cmd = [
        "powershell",
        "-NoProfile",
        "-Command",
        "(Get-Process -Name 'llama-*' -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Id) -join ','",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=False)
    except OSError:
        return
    pids = proc.stdout.strip()
    if pids:
        raise ArtifactError(
            f"Another llama.cpp NPU process is already running (PID {pids}). "
            "Only one Hexagon NPU process may run at a time."
        )


def _resolve_gguf_path(artifact_dir: Path, runtime: Mapping[str, Any], override: Path | None) -> Path:
    gguf_meta = runtime.get("gguf") if isinstance(runtime.get("gguf"), Mapping) else {}
    expected_name = str(gguf_meta.get("file") or "")
    rel_bundled = str(gguf_meta.get("path") or "")

    candidates: list[Path] = []
    if override is not None:
        if override.is_file():
            candidates.append(override)
        elif override.is_dir() and expected_name:
            candidates.append(override / expected_name)
    if rel_bundled:
        candidates.append(artifact_dir / rel_bundled)
    if expected_name:
        candidates.append(artifact_dir / expected_name)
        candidates.append(artifact_dir.parent / expected_name)

    for candidate in candidates:
        if candidate.is_file():
            expected_bytes = int(gguf_meta.get("bytes") or 0)
            actual_bytes = candidate.stat().st_size
            if expected_bytes > 0 and actual_bytes != expected_bytes:
                raise ArtifactError(
                    f"GGUF file {candidate} has {actual_bytes} bytes, expected {expected_bytes} bytes "
                    f"({gguf_meta.get('source') or expected_name})."
                )
            return candidate.resolve()

    raise ArtifactError(
        f"GGUF model file {expected_name or '<gguf>'} not found under {artifact_dir}. "
        "Bundle it in the variant branch or pass --checkpoint <path-to-gguf>."
    )


class HexagonGgmlServerSession(LlamaServerSession):
    """Managed ``llama-server`` subprocess backing ``flagmega serve`` for Hexagon v81 ``ggml-flagos`` artifacts."""

    def __init__(
        self,
        artifact_dir: Path,
        manifest: Mapping[str, Any],
        *,
        gguf_override: Path | None = None,
        ctx_size: int | None = None,
        startup_timeout_s: float = 600.0,
        base_url: str | None = None,
    ) -> None:
        self.artifact_dir = artifact_dir.expanduser().resolve()
        self.manifest = dict(manifest)
        self.runtime = dict(manifest["runtime"])
        compiled_context = _parse_positive_int(self.runtime["context"], "runtime.context")
        if ctx_size is not None:
            requested_context = _parse_positive_int(ctx_size, "ctx_size")
            if requested_context != compiled_context:
                raise ArtifactError(
                    f"Requested ctx_size ({requested_context}) does not match compiled Hexagon artifact context "
                    f"({compiled_context})."
                )
        super().__init__(
            backend=HEXAGON_GGML_BACKEND,
            target=manifest.get("target"),
            capacity=compiled_context,
            vocab_size=int(self.runtime.get("vocab_size") or 0) or None,
            num_layers=int(self.runtime.get("num_layers") or 0) or None,
            allocated_bytes=int((self.runtime.get("gguf") or {}).get("bytes") or 0),
            base_url=base_url or "",
        )
        self._parts_file: Path | None = None
        if not self._base_url:
            try:
                self._start_process(gguf_override=gguf_override, startup_timeout_s=startup_timeout_s)
            except BaseException:
                self.close()
                raise

    @classmethod
    def load(
        cls,
        artifact_dir: str | Path,
        *,
        gguf_override: Path | None = None,
        ctx_size: int | None = None,
        trust_verified: bool = False,
        startup_timeout_s: float = 600.0,
    ) -> HexagonGgmlServerSession:
        root = Path(artifact_dir).expanduser().resolve()
        manifest = verify_hexagon_ggml_artifact(root, verify_payloads=not trust_verified, trust_verified=trust_verified)
        return cls(
            root,
            manifest,
            gguf_override=gguf_override,
            ctx_size=ctx_size,
            startup_timeout_s=startup_timeout_s,
        )

    def _start_process(self, *, gguf_override: Path | None, startup_timeout_s: float) -> None:
        if sys.platform != "win32":
            raise ArtifactError("Hexagon ggml-flagos serving requires Windows 11 ARM64 with the Qualcomm NPU driver.")
        _check_no_competing_llama_process()
        driver_dir = _find_hexagon_driver_dir()
        catalog = self.artifact_dir / str(self.runtime.get("catalog") or "assets/npu/flagmega.cat")
        enable_script = self.artifact_dir / str(self.runtime.get("enable_script") or "assets/enable-npu.ps1")
        _check_windows_catalog_signature(catalog, enable_script)
        gguf_path = _resolve_gguf_path(self.artifact_dir, self.runtime, gguf_override)

        server_exe = self.artifact_dir / str(self.runtime["server_binary"])
        library_path = self.artifact_dir / str(self.runtime["library"])
        bin_dir = server_exe.parent
        npu_dir = library_path.parent
        parts_root = self.artifact_dir / str(self.runtime["parts_dir"])
        subparts = int(self.runtime["subparts"])

        fd, parts_tmp = tempfile.mkstemp(prefix="flagmega-hexagon-parts-", suffix=".txt")
        os.close(fd)
        self._parts_file = Path(parts_tmp)
        self._parts_file.write_text(
            "\n".join(str(parts_root / f"decode-s{idx}") for idx in range(subparts)) + "\n",
            encoding="utf-8",
        )

        port = pick_free_port()
        self._base_url = f"http://127.0.0.1:{port}"
        env = os.environ.copy()
        env["PATH"] = f"{bin_dir};{driver_dir};{env.get('PATH', '')}"
        env["ADSP_LIBRARY_PATH"] = f"{npu_dir};{driver_dir / 'CDSP'};{driver_dir}"
        env["GGML_BACKEND_PATH"] = str(bin_dir / "ggml-flagos.dll")
        env["FLAGMEGA_RT_LIBRARY"] = str(bin_dir / "flagmega_rt.dll")
        env["FLAGMEGA_HEXAGON_HOST_LIBRARY"] = str(bin_dir / "flagmega_hexagon_host.dll")
        env["FLAGOS_HEXAGON_LIBS"] = str(library_path)
        env["FLAGOS_HEXAGON_DEVICES"] = "1"
        env["FLAGOS_HEXAGON_PARTS"] = f"@{self._parts_file}"

        cpu_tensors = [str(item) for item in self.runtime.get("cpu_tensors") or ()]
        cmd = [
            str(server_exe),
            "-m",
            str(gguf_path),
            "-dev",
            "FlagOS:Hexagon:0",
            "-ngl",
            "99",
            "-t",
            str(int(self.runtime.get("threads") or 12)),
            "-b",
            str(int(self.runtime.get("batch_size") or 1024)),
            "-ub",
            str(int(self.runtime.get("ubatch_size") or 1024)),
            "-c",
            str(self.capacity),
            "-np",
            "1",
            "-fit",
            "off",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ]
        if cpu_tensors:
            cmd.extend(["-ot", ",".join(f"{pattern}=CPU" for pattern in cpu_tensors)])
        for extra in self.runtime.get("extra_args") or ():
            cmd.append(str(extra))

        self._proc = subprocess.Popen(
            cmd,
            env=env,
            cwd=str(bin_dir.parent),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        self._wait_ready(max(5.0, startup_timeout_s))

    def close(self) -> None:
        super().close()
        if self._parts_file is not None:
            with contextlib.suppress(OSError):
                self._parts_file.unlink(missing_ok=True)
            self._parts_file = None


__all__ = [
    "HEXAGON_GGML_BACKEND",
    "HEXAGON_GGML_SERVE_SCHEMA",
    "HexagonGgmlServerSession",
    "export_hexagon_ggml_artifact",
    "is_hexagon_ggml_manifest",
    "verify_hexagon_ggml_artifact",
]
