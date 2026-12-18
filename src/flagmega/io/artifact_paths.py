# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Validate relative paths within a published artifact."""

from pathlib import Path

from flagmega.errors import ArtifactError


def resolve_artifact_path(root: str | Path, relative: str) -> Path:
    _validate_relative_path(relative)
    artifact = Path(root).resolve()
    path = (artifact / relative).resolve()
    try:
        path.relative_to(artifact)
    except ValueError as error:
        raise ArtifactError(f"Artifact path {relative!r} escapes {artifact}.") from error
    return path


def _validate_relative_path(value: str) -> None:
    path = Path(value)
    if not value or path.is_absolute() or ".." in path.parts or path == Path("."):
        raise ArtifactError(f"Artifact section path must be a safe relative path, got {value!r}.")
