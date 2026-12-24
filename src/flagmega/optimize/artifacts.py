# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Publish and verify lightweight, reviewable compiler artifacts without binary weights.

Executable builds under ``.local/optimize/artifacts/`` carry multi-gigabyte
packed weight images (``assets/*.bin``) and full manifests that do not belong in
git.  ``flagmega opt artifact publish`` exports only the human- and CI-reviewable
compiler outputs — stage Python/text IR checkpoints, the bufferized TIR
``.script`` dump, and generated Python or C++ kernels — into ``<work_dir>/artifacts/``
(or an explicit ``--output`` / ``--subdir``), removes stale ``.gitkeep`` and
``__pycache__`` clutter, and pins every exported file by sha256 in
``published.json`` against the verified executable artifact's ``artifact.json``
digest.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from collections.abc import Mapping, Sequence
from itertools import pairwise
from pathlib import Path
from typing import Any

import flagmega as fm
from flagmega.artifacts.manifest import resolve_artifact_path
from flagmega.codegen.registry import default_codegen_backends
from flagmega.diagnostics.paths import encode_file_component
from flagmega.errors import ArtifactError
from flagmega.ir import companion_suffix, emit_module
from flagmega.optimize import jobs, stage_ir
from flagmega.optimize import state as state_mod
from flagmega.optimize.errors import TaskError

PUBLISHED_SCHEMA = "flagmega.optimize.published-artifacts/v1"
PUBLISHED_FILENAME = "published.json"
_PUBLISHED_KERNELS = {backend: Path("generated") / f"generated_kernels.{suffix}"
                      for backend, suffix in (("triton", "py"), ("cpp", "cpp"))}
FORBIDDEN_SUFFIXES = frozenset({
    ".bin", ".gguf", ".pt", ".pth", ".safetensors", ".pyc", ".pyo", ".so", ".cubin", ".o", ".a", ".bflt",
})
FORBIDDEN_NAMES = frozenset({".gitkeep", ".DS_Store"})
_SHA256 = re.compile(r"[0-9a-f]{64}")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _protected_output(target: Path) -> bool:
    for candidate in (target.absolute(), target.resolve()):
        parts = candidate.parts
        pairs = set(pairwise(parts))
        if ("optimize", "state") in pairs or ("optimize", "jobs") in pairs:
            return True
        if (
            candidate.name in ("task.yaml", "task.frozen.yaml", "task.frozen.sha256")
            and candidate.parent.name == "optimize"
        ):
            return True
    return False


def _atomic_write_bytes(target: Path, payload: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        temp.write_bytes(payload)
        os.replace(temp, target)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise


def resolve_best_artifact(state: Mapping[str, Any]) -> tuple[Path, str]:
    """Return ``(path, sha256)`` for the run's verified best executable artifact."""

    best = (state.get("measurements") or {}).get("best")
    digest = best.get("artifact_sha256") if isinstance(best, Mapping) else None
    if not isinstance(digest, str) or not digest:
        raise TaskError(
            "the run has no verified best measurement bound to an artifact digest; "
            "pass `--artifact <dir>` explicitly"
        )
    loops = ((state.get("artifacts") or {}).get("loops") or {})
    for _, record in sorted(loops.items()):
        if not isinstance(record, Mapping) or not record.get("verified"):
            continue
        if record.get("artifact_sha256") == digest and record.get("path"):
            candidate = Path(str(record["path"])).expanduser().resolve()
            if (candidate / "artifact.json").is_file():
                return candidate, digest
    raise TaskError(
        f"no recorded artifact directory on disk matches best digest {digest[:12]}; "
        "pass `--artifact <dir>` explicitly"
    )


def _parse_stage_checkpoints(items: Sequence[str]) -> list[tuple[str, Path]]:
    parsed: list[tuple[str, Path]] = []
    for raw in items:
        stage, sep, path_text = str(raw).partition("=")
        stage = stage.strip()
        path_text = path_text.strip()
        if not sep or not stage or not path_text:
            raise TaskError(
                f"invalid --stage-checkpoint {raw!r}; expected STAGE=PATH (for example "
                "unused_functions_removed=/path/to/final.py)"
            )
        path = Path(path_text).expanduser().resolve()
        if not path.is_file():
            raise TaskError(f"--stage-checkpoint {stage}: {path} does not exist")
        parsed.append((stage, path))
    return parsed


def _clean_scope(scope: Path, keep_files: set[Path], *, preserve_subdirs: set[str] | None = None) -> None:
    if not scope.is_dir():
        return
    keep_resolved = {path.resolve() for path in keep_files}
    preserve = preserve_subdirs or set()
    for root_text, dirs, files in os.walk(scope, topdown=True):
        current = Path(root_text)
        if current == scope and preserve:
            dirs[:] = [d for d in dirs if d not in preserve]
        for directory in list(dirs):
            if directory == "__pycache__":
                shutil.rmtree(current / directory, ignore_errors=True)
                dirs.remove(directory)
        for filename in files:
            candidate = current / filename
            if candidate.resolve() not in keep_resolved:
                candidate.unlink(missing_ok=True)
    for root_text, _dirs, _files in os.walk(scope, topdown=False):
        current = Path(root_text)
        if current == scope:
            continue
        if preserve and current.parent == scope and current.name in preserve:
            continue
        if not any(current.iterdir()):
            current.rmdir()


def _verify_superseded_kernels(
    entry: Any, digest: str, bundle_root: Path, kernels_path: Path, kernels_sha256: str,
) -> None:
    if not isinstance(entry, Mapping) or digest not in (
        entry.get("artifact_sha256"), entry.get("supersedes_artifact_sha256"),
    ):
        raise TaskError(f"--supersedes-artifact-sha256 {digest} must match the prior publication digest for this entry")

    files = entry.get("files")
    relative_path = kernels_path.relative_to(bundle_root).as_posix()
    if (
        not isinstance(files, Mapping)
        or files.get(relative_path) != kernels_sha256
        or not kernels_path.is_file()
        or _sha256_file(kernels_path) != kernels_sha256
        or (
            entry.get("artifact_sha256") != digest
            and entry.get("supersedes_kernels_sha256") != kernels_sha256
        )
    ):
        raise TaskError(
            f"--supersedes-artifact-sha256 {digest} requires verified, identical kernel source "
            f"in the prior publication at {kernels_path}"
        )


def _verified_cpp_source(artifact_dir, manifest, anchor_bucket=None):
    try:
        backend = default_codegen_backends().get(manifest["codegen_backend"])
        verified, _ = fm.load_artifact(artifact_dir, backend=backend)
        if verified != manifest or verified["status"] != "executable":
            raise ArtifactError("Expected the verified executable manifest read for publication.")
        sections = verified["sections"]
        if anchor_bucket is not None:
            bucket = next(
                (entry for entry in verified.get("buckets", ()) if entry.get("id") == anchor_bucket.get("id")),
                None,
            )
            if bucket is None:
                raise ArtifactError(f"Anchor bucket {anchor_bucket.get('id')!r} missing after verification.")
            sections = bucket.get("sections", ())
        source = next((section for section in sections if section["name"] == "codegen.source"), None)
        if source is None:
            raise ArtifactError("Verified C++ artifact does not declare a codegen.source section.")
        kernels = resolve_artifact_path(artifact_dir, source["path"]).read_bytes()
        if _sha256_bytes(kernels) != source["sha256"]:
            raise ArtifactError("C++ codegen source changed after artifact verification.")
        return kernels
    except (ArtifactError, OSError) as error:
        raise TaskError(f"{artifact_dir}: cannot publish verified C++ source: {error}") from error


def _publication_source(artifact_dir, manifest, relative_kernels, anchor_bucket=None):
    if manifest.get("codegen_backend") == "cpp":
        return _verified_cpp_source(artifact_dir, manifest, anchor_bucket=anchor_bucket)
    return _resolve_kernels_source(artifact_dir, anchor_bucket, relative_kernels).read_bytes()


def publish(
    work_dir: str | Path,
    *,
    artifact: str | Path | None = None,
    output: str | Path | None = None,
    subdir: str | None = None,
    stage_checkpoints: Sequence[str] = (),
    clean: bool = True,
    supersedes_artifact_sha256: str | None = None,
) -> dict[str, Any]:
    """Export lightweight compiler checkpoints from ``artifact`` into ``output``."""

    if (
        (supersedes_artifact_sha256 is not None)
        and (not isinstance(supersedes_artifact_sha256, str) or not _SHA256.fullmatch(supersedes_artifact_sha256))
    ):
        raise TaskError("--supersedes-artifact-sha256 requires 64 lowercase hexadecimal characters")

    root = Path(work_dir).expanduser().resolve()
    state = state_mod.load_state(root)
    if artifact is not None:
        artifact_dir = Path(artifact).expanduser().resolve()
    elif state is not None:
        artifact_dir, _ = resolve_best_artifact(state)
    else:
        raise TaskError("no active run state; pass `--artifact <dir>` explicitly")

    manifest_path = artifact_dir / "artifact.json"
    if not manifest_path.is_file():
        raise TaskError(f"{artifact_dir}: missing artifact.json; pass an executable artifact directory")
    try:
        manifest_bytes = manifest_path.read_bytes()
        manifest = json.loads(manifest_bytes)
    except (OSError, ValueError) as error:
        raise TaskError(f"{manifest_path}: unreadable artifact manifest: {error}") from error
    digest = _sha256_bytes(manifest_bytes)
    target_info = manifest.get("target")
    target_id = target_info.get("id") if isinstance(target_info, Mapping) else str(target_info or "")

    bundle_root = Path(output).expanduser().resolve() if output is not None else (root / "artifacts")
    if _protected_output(bundle_root):
        raise TaskError(
            "the output would write the run state; publish artifacts outside optimize/state and optimize/jobs"
        )

    entry_key = "."
    scope = bundle_root
    if subdir is not None:
        cleaned_sub = subdir.strip().strip("/")
        if not cleaned_sub or ".." in Path(cleaned_sub).parts:
            raise TaskError(f"invalid --subdir {subdir!r}")
        entry_key = Path(cleaned_sub).as_posix()
        scope = bundle_root / entry_key

    manifest_file = bundle_root / PUBLISHED_FILENAME
    existing_entries = _read_existing_publication(manifest_file)

    written: list[Path] = []

    # 1. Generated kernel source (no binary weights).
    anchor_bucket = _v3_anchor_bucket(manifest)
    backend = manifest.get("codegen_backend", "triton")
    relative_kernels = _PUBLISHED_KERNELS.get(backend)
    if relative_kernels is None:
        raise TaskError(f"{artifact_dir}: unsupported publication codegen backend {backend!r}")
    kernels = _publication_source(artifact_dir, manifest, relative_kernels, anchor_bucket=anchor_bucket)
    kernels_dst = scope / relative_kernels
    provenance = {}
    if supersedes_artifact_sha256 is not None:
        kernels_sha256 = _sha256_bytes(kernels)
        _verify_superseded_kernels(
            existing_entries.get(entry_key), supersedes_artifact_sha256, bundle_root, kernels_dst, kernels_sha256,
        )
        provenance = {
            "supersedes_artifact_sha256": supersedes_artifact_sha256,
            "supersedes_kernels_sha256": kernels_sha256,
        }
    _atomic_write_bytes(kernels_dst, kernels)
    written.append(kernels_dst)

    # 2. Bufferized TIR script dump.
    _write_bufferized_scripts(artifact_dir, manifest, anchor_bucket, scope, written)

    # 3. Captured stage IR checkpoints from the job table, if any.
    jobs_dir = jobs.jobs_root(root)
    _archive_published_job_evidence(jobs_dir, digest, scope, written)

    # 4. Explicit stage checkpoints (verified and re-emitted cleanly with companion .il / .script).
    for stage_name, chk_path in _parse_stage_checkpoints(stage_checkpoints):
        module = fm.load_module(chk_path, expected_stage=stage_name)
        dst_chk = scope / "ir" / encode_file_component(stage_name) / "final.py"
        dst_chk.parent.mkdir(parents=True, exist_ok=True)
        emit_module(module, dst_chk)
        dst_comp = dst_chk.with_suffix(companion_suffix(module))
        written.append(dst_chk)
        if dst_comp.is_file():
            written.append(dst_comp)

    _prune_unpublished_paths(
        clean, entry_key, existing_entries, bundle_root, stage_checkpoints, subdir, written, manifest_file, scope
    )

    rel_files = {
        path.resolve().relative_to(bundle_root.resolve()).as_posix(): _sha256_file(path)
        for path in sorted({p.resolve() for p in written})
    }
    existing_entries[entry_key] = {
        "artifact_path": str(artifact_dir),
        "artifact_sha256": digest,
        "target": target_id,
        "files": rel_files,
        **provenance,
    }
    # Prune entries whose files were removed.
    existing_entries = {
        key: val
        for key, val in sorted(existing_entries.items())
        if isinstance(val, Mapping)
        and isinstance(val.get("files"), Mapping)
        and val["files"]
        and all((bundle_root / rel).is_file() for rel in val["files"])
    }
    published_doc = {
        "schema": PUBLISHED_SCHEMA,
        "entries": existing_entries,
    }
    _atomic_write_bytes(
        manifest_file,
        (json.dumps(published_doc, indent=2, sort_keys=True) + "\n").encode("utf-8"),
    )

    if state is not None and bundle_root == (root / "artifacts").resolve():
        state_mod.apply_event(
            root,
            {
                "type": "publish_artifact",
                "entry": entry_key,
                "output": str(bundle_root),
                "artifact_path": str(artifact_dir),
                "artifact_sha256": digest,
                "files": rel_files,
            },
        )

    return {
        "output": str(bundle_root),
        "entry": entry_key,
        "artifact_path": str(artifact_dir),
        "artifact_sha256": digest,
        "target": target_id,
        "manifest": str(manifest_file),
        "files": sorted(rel_files),
        **provenance,
    }


def _v3_anchor_bucket(manifest: Mapping[str, Any]) -> Mapping[str, Any] | None:
    if manifest.get("schema") != "flagmega.artifact/v3":
        return None
    anchor_id = manifest.get("anchor_bucket_id")
    buckets = manifest.get("buckets")
    if isinstance(buckets, (list, tuple)):
        for bucket in buckets:
            if isinstance(bucket, Mapping) and bucket.get("id") == anchor_id:
                return bucket
    return None


def _resolve_artifact_file(artifact_dir: Path, relative: Any) -> Path | None:
    if not isinstance(relative, str) or not relative:
        return None
    candidate = (artifact_dir / relative).resolve()
    return candidate if candidate.is_relative_to(artifact_dir) and candidate.is_file() else None


def _resolve_kernels_source(
    artifact_dir: Path, anchor_bucket: Mapping[str, Any] | None, relative_kernels: Path,
) -> Path:
    for candidate in (artifact_dir / relative_kernels.name, artifact_dir / relative_kernels):
        if candidate.is_file():
            return candidate
    if anchor_bucket is not None:
        codegen = anchor_bucket.get("codegen")
        resolved = _resolve_artifact_file(
            artifact_dir, codegen.get("source") if isinstance(codegen, Mapping) else None
        )
        if resolved is not None:
            return resolved
    raise TaskError(f"{artifact_dir}: missing {relative_kernels.name}")


def _write_bufferized_scripts(
    artifact_dir: Path,
    manifest: Mapping[str, Any],
    anchor_bucket: Mapping[str, Any] | None,
    scope: Path,
    written: list[Path],
) -> None:
    script_src = next(
        (
            path
            for path in (
                artifact_dir / "ir" / "final.script",
                artifact_dir / "ir" / "bufferized_tir" / "final.script",
            )
            if path.is_file()
        ),
        None,
    )
    if script_src is None and anchor_bucket is not None:
        script_src = _resolve_artifact_file(artifact_dir, anchor_bucket.get("final_text"))
    if script_src is not None:
        script_dst = scope / "ir" / "bufferized_tir" / "final.script"
        _atomic_write_bytes(script_dst, script_src.read_bytes())
        written.append(script_dst)
    if anchor_bucket is None:
        return
    for bucket in manifest.get("buckets") or ():
        if not isinstance(bucket, Mapping):
            continue
        bucket_id = str(bucket.get("id") or "")
        candidate = _resolve_artifact_file(artifact_dir, bucket.get("final_text")) if bucket_id else None
        if candidate is None:
            continue
        bucket_dst = (
            scope / "ir" / "buckets" / encode_file_component(bucket_id) / "bufferized_tir" / "final.script"
        )
        _atomic_write_bytes(bucket_dst, candidate.read_bytes())
        written.append(bucket_dst)


def _read_existing_publication(manifest_file):
    if manifest_file.is_file():
        try:
            prev = json.loads(manifest_file.read_text(encoding="utf-8"))
            if (
                isinstance(prev, Mapping)
                and prev.get("schema") == PUBLISHED_SCHEMA
                and isinstance(prev.get("entries"), Mapping)
            ):
                return dict(prev["entries"])
        except (OSError, json.JSONDecodeError):
            return {}
    return {}


def _archive_published_job_evidence(jobs_dir, digest, scope, written):
    if jobs_dir.is_dir():
        stage_manifest = stage_ir.find_manifest(jobs_dir, digest)
        if stage_manifest is not None:
            stage_doc = json.loads(stage_manifest.read_text(encoding="utf-8"))
            base = stage_manifest.parent
            for item in stage_doc.get("stages") or []:
                stage_name = str(item.get("stage") or "")
                if not stage_name or stage_name == "bufferized_tir":
                    continue
                chk = base / str(item.get("checkpoint") or "")
                comp = base / str(item.get("companion") or "")
                if chk.is_file():
                    dst_chk = scope / "ir" / encode_file_component(stage_name) / "final.py"
                    _atomic_write_bytes(dst_chk, chk.read_bytes())
                    written.append(dst_chk)
                if comp.is_file():
                    dst_comp = scope / "ir" / encode_file_component(stage_name) / comp.name
                    _atomic_write_bytes(dst_comp, comp.read_bytes())
                    written.append(dst_comp)


def _prune_unpublished_paths(
    clean, entry_key, existing_entries, bundle_root, stage_checkpoints, subdir, written, manifest_file, scope
):
    if clean:
        if entry_key == ".":
            preserved = {k.split("/", 1)[0] for k in existing_entries if k != "." and (bundle_root / k).is_dir()}
            if not stage_checkpoints and subdir is None:
                # Full root clean removes stale top-level files while preserving explicitly published subdirs
                # only if their files still exist; wipe unreferenced clutter (.gitkeep, __pycache__).
                pass
            _clean_scope(bundle_root, {*written, manifest_file}, preserve_subdirs=preserved)
        else:
            _clean_scope(scope, set(written))
            for clutter in (bundle_root / ".gitkeep", bundle_root / "__pycache__"):
                if clutter.is_dir():
                    shutil.rmtree(clutter, ignore_errors=True)
                elif clutter.is_file():
                    clutter.unlink(missing_ok=True)


def verify_published(
    bundle_root: str | Path,
    *,
    expected_best_sha256: str | None = None,
    allow_superseded: bool = False,
) -> list[str]:
    """Verify an export, optionally accepting a historical digest with matching kernel source."""

    root = Path(bundle_root).expanduser().resolve()
    if not root.is_dir():
        return [f"{root}: published artifacts directory is missing"]

    problems: list[str] = []
    manifest_file = root / PUBLISHED_FILENAME
    if not manifest_file.is_file():
        problems.append(
            f"{manifest_file}: missing published artifacts manifest; run `flagmega opt artifact publish`"
        )
        return problems

    try:
        document = json.loads(manifest_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        return [f"{manifest_file}: invalid JSON ({error})"]

    if not isinstance(document, Mapping) or document.get("schema") != PUBLISHED_SCHEMA:
        return [f"{manifest_file}: expected schema {PUBLISHED_SCHEMA!r}"]

    entries = document.get("entries")
    if not isinstance(entries, Mapping) or not entries:
        return [f"{manifest_file}: records no published artifact entries"]

    tracked_files: set[str] = {PUBLISHED_FILENAME}
    digests: set[str] = set()
    _verify_published_entries(entries, problems, digests, allow_superseded, tracked_files, root)

    _verify_publication_paths(root, problems, tracked_files)

    if expected_best_sha256 and expected_best_sha256 not in digests:
        problems.append(
            f"{PUBLISHED_FILENAME} pins {[d[:12] for d in sorted(digests)]}, "
            f"missing final best artifact {expected_best_sha256[:12]}; run `flagmega opt artifact publish`"
        )
    return problems


def _verify_published_entries(entries, problems, digests, allow_superseded, tracked_files, root):
    for key, entry in sorted(entries.items()):
        if not isinstance(entry, Mapping):
            problems.append(f"entry {key!r} is not an object")
            continue
        sha = entry.get("artifact_sha256")
        if isinstance(sha, str) and sha:
            digests.add(sha)
        files = entry.get("files")
        if not isinstance(files, Mapping) or not files:
            problems.append(f"entry {key!r} lists no exported files")
            continue
        if "supersedes_artifact_sha256" in entry:
            supersedes = entry["supersedes_artifact_sha256"]
            if not isinstance(supersedes, str) or not _SHA256.fullmatch(supersedes):
                problems.append(f"entry {key!r} has an invalid supersedes_artifact_sha256")
            elif allow_superseded:
                kernels_sha256 = entry.get("supersedes_kernels_sha256")
                kernels_rel = [(Path(key) / path).as_posix() for path in _PUBLISHED_KERNELS.values()]
                if (
                    isinstance(kernels_sha256, str)
                    and _SHA256.fullmatch(kernels_sha256)
                    and sum(files.get(path) == kernels_sha256 for path in kernels_rel) == 1
                ):
                    digests.add(supersedes)
                else:
                    problems.append(f"entry {key!r} has no matching supersedes_kernels_sha256 for its kernel source")
        for rel, expected_sha in sorted(files.items()):
            tracked_files.add(str(rel))
            target = root / str(rel)
            if not target.is_file():
                problems.append(f"{rel}: listed in {PUBLISHED_FILENAME} but missing on disk")
            elif _sha256_file(target) != expected_sha:
                problems.append(
                    f"{rel}: on-disk bytes differ from {PUBLISHED_FILENAME}; re-run `flagmega opt artifact publish`"
                )


def _verify_publication_paths(root, problems, tracked_files):
    for path in sorted(root.rglob("*")):
        if path.is_dir():
            if path.name == "__pycache__":
                problems.append(f"{path.relative_to(root).as_posix()}: __pycache__ clutter in published artifacts")
            continue
        rel = path.relative_to(root).as_posix()
        if (path.name in FORBIDDEN_NAMES or path.suffix.lower() in FORBIDDEN_SUFFIXES
                or (path.is_file() and _has_flat_binary_magic(path))):
            problems.append(f"{rel}: forbidden binary or clutter file in published artifacts")
        elif rel not in tracked_files:
            problems.append(f"{rel}: untracked stale file not in {PUBLISHED_FILENAME}")


def _has_flat_binary_magic(path):
    with path.open("rb") as handle:
        return handle.read(4) == b"bFLT"
