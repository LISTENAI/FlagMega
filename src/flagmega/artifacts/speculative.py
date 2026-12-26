# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Manifest and asset contract for speculative decoding in a serve bundle."""

import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from flagmega.artifacts.manifest import hash_file
from flagmega.errors import ArtifactError

_DFLASH2_FILES = {
    "config": "assets/speculative/config.json",
    "weights": "assets/speculative/model.safetensors",
    "vocab": "assets/speculative/draft_vocab.txt",
    "target_head": "assets/speculative/target_head.safetensors",
}


def speculative_files(manifest: Mapping[str, Any]) -> tuple[str, ...]:
    """Validate a declared provider and return the files its loader requires."""
    if "speculative_decoding" not in manifest:
        return ()
    descriptor = manifest["speculative_decoding"]
    if descriptor != {"method": "dflash2", **_DFLASH2_FILES}:
        raise ArtifactError("Invalid serve artifact speculative decoding descriptor.")
    if not set(_DFLASH2_FILES.values()) <= manifest["files"].keys():
        raise ArtifactError("Serve artifact speculative decoding requires all assets in its verified files table.")
    if manifest.get("target") != "nvidia-sm120" or manifest.get("codegen_backend") != "triton":
        raise ArtifactError("The DFlash2 serve provider requires the nvidia-sm120 Triton target.")
    verify_buckets = [bucket for bucket in manifest.get("buckets", ()) if bucket.get("role") == "speculative_verify"]
    if len(verify_buckets) != 1:
        raise ArtifactError("The DFlash2 serve provider requires one speculative verification bucket.")
    metadata = verify_buckets[0]["serve_ir"]["metadata"]
    if not metadata.get("dflash_tap_layers") or not metadata.get("dflash_head_key"):
        raise ArtifactError("The DFlash2 verification bucket must declare its tap layers and target head.")
    return tuple(_DFLASH2_FILES.values())


def add_dflash2_assets(
    root: Path, manifest: dict[str, Any], metadata: Mapping[str, Any], checkpoint: Path, vocab: Path,
) -> None:
    """Package a local drafter and the target's BF16 head in the verified file table."""
    import torch
    from safetensors.torch import save_file

    from flagmega.io.checkpoint_storage import SafetensorsStorage

    files = manifest["files"]
    sources = {"config": checkpoint / "config.json", "weights": checkpoint / "model.safetensors", "vocab": vocab}
    for path in sources.values():
        if not path.is_file():
            raise ArtifactError(f"Missing local DFlash2 asset {path}.")
    head_key, target = metadata.get("dflash_head_key"), metadata.get("checkpoint_path")
    if not head_key or not target:
        raise ArtifactError("DFlash2 export requires the compiled artifact's target safetensors checkpoint.")
    head = SafetensorsStorage(target).load_tensor(head_key)
    if head.dtype != torch.bfloat16 or tuple(head.shape) != (metadata["vocab_size"], metadata["hidden_size"]):
        raise ArtifactError("DFlash2 export requires the target's BF16 vocabulary-by-hidden LM head.")
    for field, relative in _DFLASH2_FILES.items():
        dest = root / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        if field == "target_head":
            save_file({head_key: head.contiguous()}, str(dest))
        else:
            shutil.copyfile(sources[field], dest)
        files[relative] = {"nbytes": dest.stat().st_size, "sha256": hash_file(dest)}
    manifest["speculative_decoding"] = {"method": "dflash2", **_DFLASH2_FILES}
    speculative_files(manifest)
