# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Local Ollama-style model store for downloaded and registered FlagMega artifacts."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from flagmega.errors import ArtifactError
from flagmega.io.file_integrity import write_json_atomic
from flagmega.serving.hardware import HardwareProfile
from flagmega.serving.hub import (
    ProgressCallback,
    download_hub_artifact,
    parse_model_ref,
    verify_artifact_directory,
)

REGISTRY_SCHEMA = "flagmega.serve-registry/v1"


def default_models_dir() -> Path:
    configured = os.environ.get("FLAGMEGA_MODELS_DIR")
    if configured:
        return Path(configured).expanduser().resolve()
    return (Path.home() / ".cache" / "flagmega" / "models").resolve()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _directory_size(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for item in path.rglob("*"):
        if item.is_file():
            total += item.stat().st_size
    return total


def _safe_store_key(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", name).strip("_")[:64] or "model"
    suffix = hashlib.sha256(name.encode("utf-8")).hexdigest()[:12]
    return f"{slug}-{suffix}"


def _extract_manifest_details(manifest: Mapping[str, Any]) -> dict[str, Any]:
    metadata = manifest.get("metadata") if isinstance(manifest.get("metadata"), Mapping) else {}
    digest = str(manifest.get("artifact_semantic_hash") or manifest.get("semantic_hash") or "")
    entry = manifest.get("entry") or manifest.get("default_entry")
    if not metadata and isinstance(manifest.get("serve_ir"), Mapping):
        serve_meta = manifest["serve_ir"].get("metadata")
        if isinstance(serve_meta, Mapping):
            metadata = serve_meta
        entry = entry or manifest["serve_ir"].get("entry")
    if (not digest or not metadata) and isinstance(manifest.get("buckets"), list):
        anchor_id = manifest.get("anchor_bucket_id")
        anchor = next(
            (b for b in manifest["buckets"] if isinstance(b, Mapping) and b.get("id") == anchor_id),
            manifest["buckets"][0] if manifest["buckets"] else None,
        )
        if isinstance(anchor, Mapping):
            if not digest:
                digest = str(anchor.get("semantic_hash") or "")
            if not metadata and isinstance(anchor.get("metadata"), Mapping):
                metadata = anchor["metadata"]
            elif not metadata and isinstance(anchor.get("serve_ir"), Mapping):
                serve_meta = anchor["serve_ir"].get("metadata")
                if isinstance(serve_meta, Mapping):
                    metadata = serve_meta
                if not entry:
                    entry = anchor["serve_ir"].get("entry")
            if not entry:
                entry = anchor.get("entry")
    family = str(metadata.get("model_family") or metadata.get("model_type") or metadata.get("architecture") or "")
    quantization = str(metadata.get("quantization") or metadata.get("weight_format") or "")
    parameter_size = str(metadata.get("parameter_size") or "")
    if digest and not digest.startswith("sha256:"):
        digest = f"sha256:{digest}"
    return {
        "target": str(manifest.get("target") or ""),
        "backend": str(manifest.get("codegen_backend") or "triton"),
        "family": family,
        "quantization": quantization,
        "parameter_size": parameter_size,
        "digest": digest,
        "artifact_version": manifest.get("flagmega_artifact_version"),
        "entry": entry,
    }


def _find_local_tokenizer(artifact_dir: Path, explicit_checkpoint: str | Path | None = None) -> Path | None:
    if explicit_checkpoint is not None:
        candidate = Path(explicit_checkpoint).expanduser().resolve()
        if not candidate.exists():
            raise ArtifactError(f"Checkpoint path does not exist: {candidate}")
        return candidate
    for candidate in (artifact_dir / "tokenizer", artifact_dir, artifact_dir.parent / "tokenizer"):
        if candidate.is_dir() and any(
            (candidate / filename).is_file()
            for filename in ("tokenizer.json", "tokenizer_config.json", "tokenizer.model")
        ):
            return candidate.resolve()
        if (candidate / "tokenizer-compat" / "tokenizer.json").is_file():
            return candidate.resolve()
    return None


@dataclass(frozen=True)
class InstalledModel:
    """Metadata record for an artifact available in the local FlagMega serving store."""

    name: str
    artifact_dir: Path
    tokenizer_dir: Path | None
    target: str
    hardware: str
    variant: str
    source: str
    hub: str
    revision: str | None
    digest: str
    size: int
    modified_at: str
    family: str = ""
    quantization: str = ""
    parameter_size: str = ""
    backend: str = "triton"
    managed: bool = True

    def to_registry_entry(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "artifact_dir": str(self.artifact_dir),
            "tokenizer_dir": None if self.tokenizer_dir is None else str(self.tokenizer_dir),
            "target": self.target,
            "hardware": self.hardware,
            "variant": self.variant,
            "source": self.source,
            "hub": self.hub,
            "revision": self.revision,
            "digest": self.digest,
            "size": self.size,
            "modified_at": self.modified_at,
            "family": self.family,
            "quantization": self.quantization,
            "parameter_size": self.parameter_size,
            "backend": self.backend,
            "managed": self.managed,
        }

    @classmethod
    def from_registry_entry(cls, data: Mapping[str, Any]) -> InstalledModel:
        tok = data.get("tokenizer_dir")
        return cls(
            name=str(data["name"]),
            artifact_dir=Path(str(data["artifact_dir"])),
            tokenizer_dir=None if not tok else Path(str(tok)),
            target=str(data.get("target") or ""),
            hardware=str(data.get("hardware") or ""),
            variant=str(data.get("variant") or "default"),
            source=str(data.get("source") or ""),
            hub=str(data.get("hub") or "local"),
            revision=str(data["revision"]) if data.get("revision") else None,
            digest=str(data.get("digest") or ""),
            size=int(data.get("size") or 0),
            modified_at=str(data.get("modified_at") or _utc_now_iso()),
            family=str(data.get("family") or ""),
            quantization=str(data.get("quantization") or ""),
            parameter_size=str(data.get("parameter_size") or ""),
            backend=str(data.get("backend") or "triton"),
            managed=bool(data.get("managed", True)),
        )

    def to_ollama_tag(self) -> dict[str, Any]:
        families = [self.family] if self.family else []
        return {
            "name": self.name,
            "model": self.name,
            "modified_at": self.modified_at,
            "size": self.size,
            "digest": self.digest,
            "details": {
                "parent_model": "",
                "format": "flagmega",
                "family": self.family or "flagmega",
                "families": families or ["flagmega"],
                "parameter_size": self.parameter_size or "unknown",
                "quantization_level": self.quantization or "unknown",
                "target": self.target,
                "hardware": self.hardware,
                "variant": self.variant,
                "backend": self.backend,
            },
        }


class ModelStore:
    """Thread-safe local registry of downloaded and registered FlagMega artifacts."""

    def __init__(self, root: str | Path | None = None, *, strict_full_verify: bool = True) -> None:
        self.root = default_models_dir() if root is None else Path(root).expanduser().resolve()
        self.strict_full_verify = strict_full_verify
        self.store_dir = self.root / "store"
        self.registry_path = self.root / "registry.json"
        self._lock = threading.RLock()
        self.root.mkdir(parents=True, exist_ok=True)
        self.store_dir.mkdir(parents=True, exist_ok=True)

    def _read_registry(self) -> dict[str, InstalledModel]:
        if not self.registry_path.is_file():
            return {}
        try:
            payload = json.loads(self.registry_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise ArtifactError(f"Corrupt serving model registry {self.registry_path}: {error}") from error
        models = payload.get("models", {}) if isinstance(payload, Mapping) else {}
        result: dict[str, InstalledModel] = {}
        for name, entry in models.items():
            if isinstance(entry, Mapping):
                result[str(name)] = InstalledModel.from_registry_entry(entry)
        return result

    def _write_registry(self, models: Mapping[str, InstalledModel]) -> None:
        payload = {
            "schema": REGISTRY_SCHEMA,
            "models": {name: model.to_registry_entry() for name, model in sorted(models.items())},
        }
        write_json_atomic(self.registry_path, payload)

    def list_models(self) -> list[InstalledModel]:
        with self._lock:
            return [model for _, model in sorted(self._read_registry().items())]

    def get_model(self, name: str) -> InstalledModel | None:
        with self._lock:
            models = self._read_registry()
            if name in models:
                return models[name]
            if ":" not in name and f"{name}:latest" in models:
                return models[f"{name}:latest"]
            if name.endswith(":latest"):
                bare = name.removesuffix(":latest")
                if bare in models:
                    return models[bare]
            # Fallback match by source or suffix when unique.
            matches = [item for item in models.values() if item.source == name]
            if len(matches) == 1:
                return matches[0]
            return None

    def register_local(
        self,
        path: str | Path,
        *,
        name: str | None = None,
        checkpoint: str | Path | None = None,
        profile: HardwareProfile | None = None,
    ) -> InstalledModel:
        """Verify and register an existing local FlagMega artifact directory."""
        from flagmega.serving.arm_ggml import (
            ARM_GGML_BACKEND,
            ARM_GGML_HARDWARE,
            has_arm_ggml,
            verify_configured_arm_ggml,
        )

        artifact_dir = Path(path).expanduser().resolve()
        if not artifact_dir.exists():
            raise ArtifactError(f"Local artifact path does not exist: {artifact_dir}")
        if not (artifact_dir / "artifact.json").is_file():
            raise ArtifactError(f"Directory {artifact_dir} does not contain artifact.json.")

        if has_arm_ggml(artifact_dir):
            if profile is not None and (profile.hardware != ARM_GGML_HARDWARE or profile.device != "cpu"):
                raise ArtifactError(f"ARM ggml bundle requires {ARM_GGML_HARDWARE} with device cpu.")
            bundle = verify_configured_arm_ggml(artifact_dir)
            details = _extract_manifest_details(bundle.artifact)
            details.update(
                backend=ARM_GGML_BACKEND, quantization=bundle.provider["quantization"], digest=f"sha256:{bundle.pin}",
            )
            hardware_id = ARM_GGML_HARDWARE
        else:
            manifest = verify_artifact_directory(
                artifact_dir,
                expected_profile=profile,
                strict_full_verify=self.strict_full_verify,
            )
            details = _extract_manifest_details(manifest)
            hardware_id = (profile.hardware if profile is not None else "") or details["target"]
        tok_dir = _find_local_tokenizer(artifact_dir, checkpoint)
        model_name = name or artifact_dir.name
        record = InstalledModel(
            name=model_name,
            artifact_dir=artifact_dir,
            tokenizer_dir=tok_dir,
            target=details["target"],
            hardware=hardware_id,
            variant="local",
            source=str(artifact_dir),
            hub="local",
            revision=None,
            digest=details["digest"],
            size=_directory_size(artifact_dir),
            modified_at=_utc_now_iso(),
            family=details["family"],
            quantization=details["quantization"],
            parameter_size=details["parameter_size"],
            backend=details["backend"],
            managed=False,
        )
        with self._lock:
            models = self._read_registry()
            models[model_name] = record
            self._write_registry(models)
        return record

    def pull_model(
        self,
        ref_str: str,
        profile: HardwareProfile,
        *,
        name: str | None = None,
        hub: str = "auto",
        revision: str | None = None,
        token: str | None = None,
        checkpoint: str | Path | None = None,
        client: Any = None,
        progress: ProgressCallback | None = None,
    ) -> InstalledModel:
        """Pull, verify, and register a hardware-matched FlagMega artifact from a Hub branch."""
        ref = parse_model_ref(ref_str, hub=hub, revision=revision)
        if ref.kind == "local" and ref.local_path:
            return self.register_local(
                ref.local_path, name=name, checkpoint=checkpoint, profile=profile,
            )
        if ref.kind == "installed":
            existing = self.get_model(ref.raw)
            if existing is not None:
                if progress is not None:
                    progress("success", existing.digest, None, None)
                return existing
            raise ArtifactError(
                f"Model {ref_str!r} is not installed locally and does not look like a Hub repo "
                "(use owner/repo, hf://owner/repo, ms://owner/repo, or a Hugging Face / ModelScope URL)."
            )

        model_name = name or ref.canonical_name
        slot = self.store_dir / _safe_store_key(f"{model_name}@{profile.hardware}")
        with tempfile.TemporaryDirectory(prefix="flagmega-stage-", dir=self.store_dir) as staging:
            stage_root = Path(staging)
            downloaded = download_hub_artifact(
                ref,
                profile,
                stage_root,
                token=token,
                client=client,
                progress=progress,
                strict_full_verify=self.strict_full_verify,
            )
            with self._lock:
                if slot.exists():
                    shutil.rmtree(slot)
                shutil.move(str(stage_root), str(slot))
                # Recreate the temporary directory so TemporaryDirectory cleanup succeeds cleanly.
                stage_root.mkdir(parents=True, exist_ok=True)

        artifact_dir = slot / "artifact"
        bundled_tok = None
        if downloaded.tokenizer_dir is not None:
            if downloaded.tokenizer_dir.name == "tokenizer":
                bundled_tok = slot / "tokenizer"
            elif downloaded.tokenizer_dir.name == "artifact":
                bundled_tok = artifact_dir
            else:
                bundled_tok = downloaded.tokenizer_dir
        tok_dir = _find_local_tokenizer(artifact_dir, checkpoint or bundled_tok)
        details = _extract_manifest_details(downloaded.manifest)
        quant = downloaded.variant.quantization or details["quantization"]
        hw = (downloaded.variant.hardware[0] if downloaded.variant.hardware else "") or profile.hardware
        record = InstalledModel(
            name=model_name,
            artifact_dir=artifact_dir,
            tokenizer_dir=tok_dir,
            target=details["target"] or profile.target,
            hardware=hw,
            variant=downloaded.variant.id,
            source=ref.raw,
            hub=ref.kind,
            revision=downloaded.variant.revision or ref.revision,
            digest=details["digest"],
            size=_directory_size(slot),
            modified_at=_utc_now_iso(),
            family=details["family"],
            quantization=quant,
            parameter_size=details["parameter_size"],
            backend=details["backend"] or downloaded.variant.backend or "triton",
            managed=True,
        )
        with self._lock:
            models = self._read_registry()
            models[model_name] = record
            self._write_registry(models)
        return record

    def delete_model(self, name: str) -> InstalledModel:
        """Delete a model from the local store (removing downloaded files if managed)."""
        with self._lock:
            models = self._read_registry()
            target_key = name
            if target_key not in models:
                found = self.get_model(name)
                if found is None:
                    raise ArtifactError(f"Model {name!r} not found.")
                target_key = found.name
            record = models.pop(target_key)
            self._write_registry(models)
        if record.managed:
            parent = record.artifact_dir.parent
            if parent.parent == self.store_dir and parent.exists():
                shutil.rmtree(parent, ignore_errors=True)
        return record


__all__ = [
    "InstalledModel",
    "ModelStore",
    "REGISTRY_SCHEMA",
    "default_models_dir",
]
