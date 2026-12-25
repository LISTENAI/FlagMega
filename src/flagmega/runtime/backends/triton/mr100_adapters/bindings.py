# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Pinned call identities for the experimental MR100 artifact only."""

import json
from importlib.resources import files
from pathlib import Path
from types import MappingProxyType

from flagmega.io.file_integrity import hash_file

_BINDING = json.loads(files(__package__).joinpath("bindings.json").read_text(encoding="utf-8"))
ARTIFACT_SHA256 = _BINDING["artifact_sha256"]
DECODE_HASH = _BINDING["decode_semantic_hash"]
PREFILL_HASH = _BINDING["prefill_semantic_hash"]
CALLS = MappingProxyType(_BINDING["calls"])

BUILD_INPUTS_SCHEMA = "flagmega.mr100-mma-build-inputs/v1"


def validate_libraries(directory: Path, filenames: set[str]) -> None:
    """Check the complete MMA bundle before the first native library is opened."""
    stamp = directory / "build_inputs.json"
    manifest = json.loads(stamp.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("schema") != BUILD_INPUTS_SCHEMA:
        raise ValueError(f"Invalid MR100 build manifest at {stamp}")
    targets = manifest.get("targets")
    if not isinstance(targets, dict):
        raise ValueError(f"Missing MR100 build targets in {stamp}")
    for filename in sorted(filenames):
        path = directory / filename
        record = targets.get(path.stem)
        if (
            not isinstance(record, dict)
            or record.get("name") != path.stem
            or record.get("so_name") != filename
            or path.is_symlink()
            or not path.is_file()
            or not path.stat().st_size
            or record.get("so_sha256") != hash_file(path)
        ):
            raise ValueError(f"Missing or mismatched MR100 build output {path}. Rebuild the MMA libraries.")


def validate_tuned_library(path: Path) -> None:
    stamp = path.with_suffix(path.suffix + ".json")
    record = json.loads(stamp.read_text(encoding="utf-8"))
    if not isinstance(record, dict) or record != {
        "name": path.name, "sha256": hash_file(path), "target": "iluvatar-mr100",
    }:
        raise ValueError(f"MR100 tuned library does not match {stamp}")
