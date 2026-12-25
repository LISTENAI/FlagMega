# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import hashlib
import json
import os
import stat
from dataclasses import dataclass
from pathlib import Path

from flagmega.abi.native.ggml import MANIFEST_HEADER, SHARE_MAP_HEADER
from flagmega.artifacts.reader import read_artifact_manifest
from flagmega.artifacts.serve_package import SERVE_ARTIFACT_SCHEMA, ServeIRModuleProxy, verify_serve_artifact
from flagmega.errors import ArtifactError
from flagmega.io.artifact_paths import resolve_artifact_path
from flagmega.io.file_integrity import hash_file

ARM_GGML_BACKEND = "arm-ggml"
ARM_GGML_MANIFEST = "arm-ggml.json"
ARM_GGML_HARDWARE = "armv9-cix-p1"
_HEX = frozenset("0123456789abcdef")
_EXPECTED_META: dict[str, object] = {
    "schema": "flagmega.arm-ggml/v1",
    "hardware": ARM_GGML_HARDWARE,
    "target": "cpu-aarch64",
    "context": 2048,
    "workers": 8,
    "rows": [1, 512, 128, 32, 8],
    "quantization": "q4_0",
}
_PROGRAMS: tuple[tuple[int, int, str], ...] = (
    (0, 1, "libflagmega_generated.so"),
    (1, 512, "buckets/prefill512/libflagmega_generated.so"),
    (2, 128, "buckets/prefill128/libflagmega_generated.so"),
    (3, 32, "buckets/prefill32/libflagmega_generated.so"),
    (4, 8, "buckets/prefill8/libflagmega_generated.so"),
)
_EXPECTED_FILES = frozenset(
    {
        "artifact.json",
        "assets/rdata.bin",
        "assets/arm/ggml-cpu.manifest.in",
        "assets/arm/share.map.in",
        *(rel for _, _, rel in _PROGRAMS),
    }
)


def has_arm_ggml(root: Path) -> bool:
    companion = root / ARM_GGML_MANIFEST
    return companion.exists() or companion.is_symlink()


def _exact_eq(actual: object, expected: object) -> bool:
    if isinstance(expected, int) and isinstance(actual, bool):
        return False
    if isinstance(expected, list):
        return (
            isinstance(actual, list)
            and len(actual) == len(expected)
            and all(_exact_eq(a, b) for a, b in zip(actual, expected, strict=True))
        )
    return isinstance(actual, type(expected)) and actual == expected


def _resolve_inputs(root: Path, gguf: Path) -> tuple[Path, Path]:
    try:
        root_abs, gguf_abs = root.resolve(strict=True), gguf.resolve(strict=True)
    except OSError as exc:
        raise ArtifactError(f"invalid root or gguf path: {exc}") from exc
    if not root_abs.is_dir() or not gguf_abs.is_file():
        raise ArtifactError("root must be a directory and gguf a regular file")
    return root_abs, gguf_abs


def _safe_path(root: Path, rel: str) -> Path:
    try:
        resolved = resolve_artifact_path(root, rel)
    except (OSError, RuntimeError) as exc:
        raise ArtifactError(f"invalid artifact path: {rel}") from exc
    if not resolved.is_file():
        raise ArtifactError(f"missing artifact file: {rel}")
    return resolved


def _parse_spec(spec: object, label: str) -> tuple[int, str]:
    if not isinstance(spec, dict):
        raise ArtifactError(f"invalid entry spec for {label}")
    nbytes, digest = spec.get("nbytes"), spec.get("sha256")
    if (
        isinstance(nbytes, bool)
        or not isinstance(nbytes, int)
        or nbytes < 0
        or not isinstance(digest, str)
        or len(digest) != 64
        or any(ch not in _HEX for ch in digest)
    ):
        raise ArtifactError(f"invalid nbytes/sha256 for {label}")
    return nbytes, digest


def _check_file(path: Path, spec: object, label: str) -> None:
    expected_bytes, expected_sha = _parse_spec(spec, label)
    try:
        matches = path.stat().st_size == expected_bytes and hash_file(path) == expected_sha
    except OSError as exc:
        raise ArtifactError(f"failed reading {label}: {exc}") from exc
    if not matches:
        raise ArtifactError(f"integrity mismatch for {label}")


def _check_manifest(manifest: object) -> dict:
    if not isinstance(manifest, dict):
        raise ArtifactError("manifest must be a JSON object")
    for key, expected in _EXPECTED_META.items():
        if not _exact_eq(manifest.get(key), expected):
            raise ArtifactError(f"manifest field {key!r} mismatch")
    files = manifest.get("files")
    if not isinstance(files, dict) or set(files) != _EXPECTED_FILES:
        raise ArtifactError("manifest files must match the exact 9 required entries")
    return manifest


def verify_arm_ggml(root: Path, gguf: Path, pin: str) -> dict:
    if not isinstance(pin, str) or len(pin) != 64 or any(c not in _HEX for c in pin):
        raise ArtifactError("invalid manifest sha256 pin")
    root_abs, gguf_abs = _resolve_inputs(root, gguf)
    manifest_path = _safe_path(root_abs, ARM_GGML_MANIFEST)
    try:
        raw = manifest_path.read_bytes()
    except OSError as exc:
        raise ArtifactError(f"failed reading arm-ggml.json: {exc}") from exc
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ArtifactError("arm-ggml.json sha256 does not match pin")
    try:
        manifest = _check_manifest(json.loads(raw.decode("utf-8")))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ArtifactError(f"invalid arm-ggml.json: {exc}") from exc
    for rel in sorted(_EXPECTED_FILES):
        _check_file(_safe_path(root_abs, rel), manifest["files"][rel], rel)
    _check_file(gguf_abs, manifest.get("gguf"), "gguf")
    return manifest


def require_arm_file(name: str) -> Path:
    path = Path(os.environ.get(name, "").strip())
    if not path.is_absolute() or not path.is_file():
        raise ArtifactError(f"{name} must point to an existing file by absolute path.")
    return path.resolve()


@dataclass(frozen=True)
class VerifiedArmGgml:
    gguf: Path
    pin: str
    provider: dict
    artifact: dict
    module: ServeIRModuleProxy


def verify_configured_arm_ggml(root: Path) -> VerifiedArmGgml:
    """Verify the pinned provider files and the native serve descriptor they accompany."""
    gguf = require_arm_file("FLAGMEGA_ARM_GGUF")
    pin = os.environ.get("FLAGMEGA_ARM_MANIFEST_SHA256", "").strip()
    if not pin:
        raise ArtifactError("FLAGMEGA_ARM_MANIFEST_SHA256 must be set to the trusted ARM bundle digest.")
    root = root.resolve()
    provider = verify_arm_ggml(root, gguf, pin)
    descriptor = read_artifact_manifest(root)
    if (descriptor.get("schema"), descriptor.get("target"), descriptor.get("codegen_backend")) != (
        SERVE_ARTIFACT_SCHEMA, provider["target"], "cpp",
    ):
        raise ArtifactError("ARM ggml requires a matching C++ serve artifact descriptor.")
    files = descriptor.get("files")
    if not isinstance(files, dict) or any(
        name not in provider["files"] or _parse_spec(spec, name) != _parse_spec(provider["files"][name], name)
        for name, spec in files.items()
    ):
        raise ArtifactError("C++ serve artifact files disagree with the pinned ARM ggml manifest.")
    native, module, _ = verify_serve_artifact(root, verify_payloads=False)
    _render_templates(root, gguf, root, provider)
    return VerifiedArmGgml(gguf, pin, provider, native, module)


def _write_private(path: Path, text: str) -> None:
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
    except OSError as exc:
        raise ArtifactError(f"failed writing {path}: {exc}") from exc


def _validate_state_directory(state: Path) -> None:
    if state.is_symlink():
        raise ArtifactError("state directory must not be a symlink")
    if state.exists():
        if not state.is_dir():
            raise ArtifactError("state path must be a directory")
        st = state.stat()
        if st.st_uid != os.getuid() or stat.S_IMODE(st.st_mode) & 0o077:
            raise ArtifactError("state directory must be private (0700)")
        if any(state.iterdir()):
            raise ArtifactError("state directory must be empty")


def render_arm_ggml(root: Path, gguf: Path, state: Path, manifest: dict) -> None:
    _check_manifest(manifest)
    root_abs, gguf_abs = _resolve_inputs(root, gguf)
    _validate_state_directory(state)
    state_abs = state.resolve()
    rendered = _render_templates(root_abs, gguf_abs, state_abs, manifest)
    if not state.exists():
        try:
            state.mkdir(parents=True, mode=0o700)
            os.chmod(state, 0o700)
        except OSError as exc:
            raise ArtifactError(f"failed creating state directory: {exc}") from exc
    for name, text in rendered.items():
        _write_private(state_abs / name, text)


def _render_templates(root: Path, gguf: Path, state: Path, manifest: dict) -> dict[str, str]:
    paths = (root, gguf, state)
    if any(ch.isspace() for p in paths for ch in str(p)):
        raise ArtifactError("root, gguf, and state paths must not contain whitespace")
    replacements = {
        "@ROOT@": str(root),
        "@GGUF@": str(gguf),
        "@STATE@": str(state),
    }
    files = manifest["files"]
    rendered: dict[str, str] = {}
    for name, rel in (
        ("share.map", "assets/arm/share.map.in"),
        ("ggml-cpu.manifest", "assets/arm/ggml-cpu.manifest.in"),
    ):
        try:
            data = _safe_path(root, rel).read_bytes()
            if (len(data), hashlib.sha256(data).hexdigest()) != _parse_spec(files[rel], rel):
                raise ArtifactError(f"integrity mismatch for {rel}")
            text = data.decode("utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise ArtifactError(f"failed reading {rel}: {exc}") from exc
        for token, value in replacements.items():
            text = text.replace(token, value)
        if any(token in text for token in replacements):
            raise ArtifactError(f"unresolved placeholder in {rel}")
        rendered[name] = text
    rdata_bytes, rdata_sha = _parse_spec(files["assets/rdata.bin"], "assets/rdata.bin")
    gguf_bytes, _ = _parse_spec(manifest.get("gguf"), "gguf")
    expected_head = [
        SHARE_MAP_HEADER,
        f"rdata {root / 'assets/rdata.bin'} {rdata_bytes}",
        f"gguf {gguf} {gguf_bytes}",
    ]
    if rendered["share.map"].splitlines()[:3] != expected_head:
        raise ArtifactError("rendered share.map header mismatch")
    expected_progs = [
        [
            "program",
            str(idx),
            str(rows),
            "1",
            str(root / rel),
            _parse_spec(files[rel], rel)[1],
        ]
        for idx, rows, rel in _PROGRAMS
    ]
    lines = rendered["ggml-cpu.manifest"].splitlines()
    expected_header = [
        MANIFEST_HEADER,
        f"policy cpu-worker/v1 {manifest['workers']}",
        "kv_layout llama",
        f"capacity {manifest['context']}",
        f"rdata {rdata_bytes} {rdata_sha}",
        f"share_map {state / 'share.map'}",
    ]
    if lines[:len(expected_header)] != expected_header:
        raise ArtifactError("rendered ggml-cpu.manifest header mismatch")
    progs = [line.split() for line in lines[len(expected_header):] if line.startswith("program ")]
    if progs != expected_progs:
        raise ArtifactError("rendered ggml-cpu.manifest program lines mismatch")
    if any(not line.startswith(("program ", "arg ")) for line in lines[len(expected_header):]):
        raise ArtifactError("unexpected record in rendered ggml-cpu.manifest")
    return rendered
