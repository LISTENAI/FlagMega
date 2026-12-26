# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Publish serve-only FlagMega artifacts to Hugging Face in branch-per-variant layout."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from flagmega._version import __version__
from flagmega.abi.programs import g32_decode
from flagmega.artifacts.reader import read_artifact_manifest
from flagmega.artifacts.serve_package import SERVE_ARTIFACT_SCHEMA, ServeExportResult, verify_serve_artifact
from flagmega.errors import ArtifactError
from flagmega.runtime.backends.triton.precompiled_cubins import (
    PrecompileCaptureSummary,
    capture_precompiled_cubins,
)
from flagmega.serving.backend import ArtifactBackend
from flagmega.serving.hardware import normalize_token, resolve_hardware
from flagmega.serving.hexagon_ggml import (
    HEXAGON_GGML_SERVE_SCHEMA,
    is_hexagon_ggml_manifest,
    verify_hexagon_ggml_artifact,
)
from flagmega.serving.hub import HUB_INDEX_FILENAME, HUB_INDEX_SCHEMA, parse_hub_index
from flagmega.serving.serve_export import export_serve_artifact

_TOKENIZER_FILES = (
    "config.json",
    "genai_config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "tokenizer.model",
    "spiece.model",
    "chat_template.jinja",
)


@dataclass(frozen=True)
class PublishResult:
    """Summary of publishing a serve-only FlagMega artifact variant to a Hub repo."""

    repo_id: str
    endpoint: str
    private: bool
    variant_id: str
    branch: str
    hardware: str
    target: str
    quantization: str
    export: ServeExportResult
    dry_run: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "repo_id": self.repo_id,
            "endpoint": self.endpoint,
            "private": self.private,
            "variant_id": self.variant_id,
            "branch": self.branch,
            "hardware": self.hardware,
            "target": self.target,
            "quantization": self.quantization,
            "export": self.export.to_dict(),
            "dry_run": self.dry_run,
        }


def _copy_tokenizer_bundle(checkpoint_dir: Path, destination: Path) -> int:
    destination.mkdir(parents=True, exist_ok=True)
    copied = 0
    for filename in _TOKENIZER_FILES:
        src = checkpoint_dir / filename
        if src.is_file():
            shutil.copy2(src, destination / filename)
            copied += 1
    compat = checkpoint_dir / "tokenizer-compat"
    if compat.is_dir():
        shutil.copytree(compat, destination / "tokenizer-compat", dirs_exist_ok=True)
        copied += sum(1 for item in compat.rglob("*") if item.is_file())
    if copied == 0:
        raise ArtifactError(f"No tokenizer/config files found under checkpoint {checkpoint_dir}.")
    return copied


def _render_model_card(repo_id: str, model_name: str, variants: list[Mapping[str, Any]], endpoint: str) -> str:
    rows = []
    for item in variants:
        hw = ", ".join(item.get("hardware", ()))
        target = item.get("target", "")
        quant = item.get("quantization", "")
        rev = item.get("revision", "")
        cmd = f"flagmega serve {endpoint.rstrip('/')}/{repo_id}"
        if quant:
            cmd = f"{cmd}  # or :{quant}"
        rows.append(
            f"| `{hw}` | `{target}` | `{quant}` | [`{rev}`]({endpoint.rstrip('/')}/{repo_id}/tree/{rev}) | `{cmd}` |"
        )
    table = "\n".join(rows)
    return (
        "---\n"
        "tags:\n"
        "  - flagmega\n"
        "---\n\n"
        f"# {model_name} (FlagMega)\n\n"
        "Precompiled FlagMega artifacts organized in branch-per-variant layout (`flagmega.hub-index/v1`).\n"
        "Only runtime-required files are published; unreferenced raw checkpoint weights are stripped.\n\n"
        "| Card Model | Target | Quantization | Branch | Serve Command |\n"
        "| --- | --- | --- | --- | --- |\n"
        f"{table}\n"
    )


def _merge_hub_index(
    existing: Mapping[str, Any] | None,
    *,
    model_name: str,
    variant_entry: dict[str, Any],
    default_tokenizer_path: str | None,
    tokenizer_repo: str | None,
) -> dict[str, Any]:
    variants: list[dict[str, Any]] = []
    if isinstance(existing, Mapping) and existing.get("schema") == HUB_INDEX_SCHEMA:
        for item in existing.get("variants", ()):
            if isinstance(item, Mapping) and str(item.get("id")) != variant_entry["id"]:
                variants.append(dict(item))
    variants.append(variant_entry)
    index: dict[str, Any] = {
        "schema": HUB_INDEX_SCHEMA,
        "model": model_name or (existing.get("model") if isinstance(existing, Mapping) else "") or "",
        "variants": variants,
    }
    tok_path = default_tokenizer_path or (
        existing.get("default_tokenizer_path") if isinstance(existing, Mapping) else None
    )
    tok_repo = tokenizer_repo or (existing.get("tokenizer_repo") if isinstance(existing, Mapping) else None)
    if tok_path:
        index["default_tokenizer_path"] = tok_path
    if tok_repo:
        index["tokenizer_repo"] = tok_repo
    # Validate strictly against Option B schema before publishing.
    parse_hub_index(index)
    return index


def _load_existing_index(api: Any, repo_id: str, index_branch: str) -> dict[str, Any] | None:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        return None
    try:
        path = hf_hub_download(
            repo_id=repo_id,
            filename=HUB_INDEX_FILENAME,
            revision=index_branch,
            endpoint=api.endpoint,
            token=api.token,
        )
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return None


def _prune_stale_branch_files(api: Any, repo_id: str, branch: str, expected_files: set[str]) -> list[str]:
    from huggingface_hub import CommitOperationDelete

    remote_files = api.list_repo_files(repo_id=repo_id, revision=branch, repo_type="model")
    stale = [path for path in remote_files if path not in expected_files and path != ".gitattributes"]
    if stale:
        api.create_commit(
            repo_id=repo_id,
            repo_type="model",
            revision=branch,
            operations=[CommitOperationDelete(path_in_repo=path) for path in stale],
            commit_message=f"Prune obsolete/raw files from {branch}",
        )
    return stale


def precompile_artifact_cubins(
    artifact_dir: str | Path,
    *,
    device: str = "cuda:0",
    trust_verified: bool = False,
) -> PrecompileCaptureSummary:
    """Precompile and bundle all kernel binaries (.cubin/.hsaco) into assets/cubins/."""
    target_dir = Path(artifact_dir).expanduser().resolve()
    with capture_precompiled_cubins(target_dir) as recorder:
        backend = ArtifactBackend.load(
            target_dir,
            device=device,
            cuda_graph=False,
            warmups=1,
            trust_verified=trust_verified,
        )
        try:
            # Exercise decode, small-T widths (odd > 1 to avoid tt.equal_to=1 / divisibility locks),
            # and every prefill bucket so all graph + helper kernel specializations are captured.
            backend.append(0)
            runtime = getattr(backend, "runtime", None) or getattr(backend, "model", None)
            if getattr(runtime, "has_dflash2_verify", False):
                backend.reset()
                for small_probe in (3, 5):
                    if small_probe <= backend.capacity:
                        backend.reset()
                        backend.prefill((0,) * small_probe)
                        backend.reset()
            prefill_ids = getattr(runtime, "_prefill_bucket_ids", None)
            descriptors = getattr(runtime, "_descriptors", None)
            if prefill_ids and isinstance(descriptors, Mapping):
                verify_limit = int(os.environ.get("FLAGMEGA_VERIFY_PREFILL_MAX_TOKENS", "64"))
                for bucket_id in prefill_ids:
                    lo, hi = (int(v) for v in descriptors[bucket_id]["ranges"]["tokens"])
                    probe = min(hi, max(lo, verify_limit + 1))
                    if probe <= backend.capacity:
                        backend.reset()
                        backend.prefill((0,) * probe)
                # Also probe once with CPU cold share disabled so prefill CLOCK warmup helper
                # kernels are captured when the artifact supports GPU-only large-prompt warmup.
                last_lo, last_hi = (int(v) for v in descriptors[prefill_ids[-1]]["ranges"]["tokens"])
                clock_probe = min(last_hi, max(last_lo, 2049))
                if clock_probe <= backend.capacity:
                    prev_share = os.environ.get("FLAGMEGA_PREFILL_CPU_COLD_SHARE")
                    os.environ["FLAGMEGA_PREFILL_CPU_COLD_SHARE"] = "0"
                    try:
                        backend.reset()
                        backend.prefill((0,) * clock_probe)
                    finally:
                        if prev_share is None:
                            os.environ.pop("FLAGMEGA_PREFILL_CPU_COLD_SHARE", None)
                        else:
                            os.environ["FLAGMEGA_PREFILL_CPU_COLD_SHARE"] = prev_share
            elif backend.capacity >= 2:
                backend.reset()
                backend.prefill((0, 0))
            backend.synchronize()
        finally:
            backend.close()
        return recorder.finalize()


def _check_quantization(manifest: Mapping[str, Any], requested: str) -> None:
    """Check explicit variant labels and the model's weight format before staging."""
    for part in (manifest, *manifest.get("buckets", ())):
        metadata = part.get("metadata") if isinstance(part, Mapping) else None
        if not isinstance(metadata, Mapping):
            continue
        declared = metadata.get("quantization")
        if declared is not None and (not isinstance(declared, str) or normalize_token(declared) != requested):
            raise ArtifactError(f"Artifact quantization {declared!r} does not match --quantization {requested!r}.")
        contracts = (g32_decode.REFERENCE, g32_decode.BF16_ROUTED, g32_decode.FP32_ROUTED)
        if metadata.get("numerical_contract") in contracts and requested != "w4a16":
            raise ArtifactError(f"G32 W4A16 weights do not match --quantization {requested!r}.")


def publish_artifact_to_hub(
    artifact_dir: str | Path,
    *,
    repo_id: str,
    hardware: str,
    quantization: str,
    model_name: str | None = None,
    branch: str | None = None,
    checkpoint: str | Path | None = None,
    tokenizer_repo: str | None = None,
    min_vram_gb: float | None = None,
    flagtree_ref: str | None = None,
    private: bool = True,
    endpoint: str = "https://huggingface.co",
    token: str | None = None,
    staging_dir: str | Path | None = None,
    prefill_artifacts: tuple[str | Path, ...] = (),
    num_workers: int = 8,
    verify: bool = True,
    device: str = "cuda:0",
    dry_run: bool = False,
) -> PublishResult:
    """Export a precompiled minimal serve-only artifact and publish it to an Option B HF branch."""
    profile = resolve_hardware(hardware=hardware)
    quant_norm = normalize_token(quantization)
    if not quant_norm:
        raise ArtifactError("quantization must be a non-empty string (for example: nvfp4, iq4_xs, bf16).")

    src = Path(artifact_dir).expanduser().resolve()
    manifest = read_artifact_manifest(src)
    is_hexagon_src = is_hexagon_ggml_manifest(manifest)
    _check_quantization(manifest, quant_norm)
    if is_hexagon_src and prefill_artifacts:
        raise ArtifactError("--prefill-artifact requires a compiled C++ artifact or C++ serve bundle.")
    artifact_target = str(manifest.get("target") or "")
    if artifact_target and normalize_token(artifact_target) != normalize_token(profile.target):
        raise ArtifactError(
            f"Artifact target {artifact_target!r} does not match --hardware {profile.hardware!r} "
            f"(target {profile.target!r})."
        )

    variant_branch = branch or f"{profile.hardware}-{quant_norm}"
    variant_id = branch or f"{profile.hardware}-{quant_norm}"
    resolved_model_name = model_name or repo_id.split("/")[-1]
    backend = str(manifest.get("codegen_backend") or "triton")
    variant_entry: dict[str, Any] = {
        "id": variant_id,
        "hardware": [profile.hardware],
        "target": profile.target,
        "quantization": quantization,
        "revision": variant_branch,
        "backend": backend,
        "flagmega_version": __version__,
    }
    if min_vram_gb is not None:
        variant_entry["min_vram_gb"] = min_vram_gb
    if flagtree_ref:
        variant_entry["flagtree_ref"] = flagtree_ref

    stage_parent = Path(staging_dir).expanduser().resolve() if staging_dir is not None else src.parent
    stage_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".flagmega-publish-", dir=stage_parent) as tmp:
        tmp_path = Path(tmp)
        is_minimal_src = manifest.get("schema") == SERVE_ARTIFACT_SCHEMA
        cubin_manifest_path = src / "assets" / "cubins" / "manifest.json"
        has_direct_cubins = False
        if cubin_manifest_path.is_file():
            try:
                cubin_payload = json.loads(cubin_manifest_path.read_text(encoding="utf-8"))
                has_direct_cubins = bool(cubin_payload.get("direct_launch"))
            except (OSError, ValueError):
                has_direct_cubins = False

        if is_hexagon_src:
            if verify:
                verify_hexagon_ggml_artifact(src, verify_payloads=True, trust_verified=False)
            publish_dir = src
            all_files = [p for p in src.rglob("*") if p.is_file()]
            gguf_info = (manifest.get("runtime") or {}).get("gguf") or {}
            export_result = ServeExportResult(
                source_dir=src,
                output_dir=src,
                file_count=len(all_files),
                total_bytes=sum(p.stat().st_size for p in all_files),
                manifest_bytes=(src / "artifact.json").stat().st_size,
                rdata_bytes=int(gguf_info.get("bytes") or 0),
                artifact_schema=HEXAGON_GGML_SERVE_SCHEMA,
            )
        elif is_minimal_src and not prefill_artifacts:
            if verify:
                verify_serve_artifact(src, verify_payloads=True, trust_verified=False)
            publish_dir = src
            all_files = [p for p in src.rglob("*") if p.is_file()]
            export_result = ServeExportResult(
                source_dir=src,
                output_dir=src,
                file_count=len(all_files),
                total_bytes=sum(p.stat().st_size for p in all_files),
                manifest_bytes=(src / "artifact.json").stat().st_size,
                rdata_bytes=int((manifest.get("shared_readonly") or {}).get("nbytes", 0)),
            )
        else:
            if backend != "cpp" and not has_direct_cubins:
                precompile_artifact_cubins(src, device=device, trust_verified=not verify)
            publish_dir = tmp_path / "serve-artifact"
            export_result = export_serve_artifact(
                src,
                publish_dir,
                prefill_artifacts=prefill_artifacts,
                device=device,
                verify=verify,
                trust_verified=not verify,
            )
        expected_files = {
            item.relative_to(publish_dir).as_posix()
            for item in publish_dir.rglob("*")
            if item.is_file()
        }
        if dry_run:
            return PublishResult(
                repo_id=repo_id,
                endpoint=endpoint,
                private=private,
                variant_id=variant_id,
                branch=variant_branch,
                hardware=profile.hardware,
                target=profile.target,
                quantization=quantization,
                export=export_result,
                dry_run=True,
            )

        try:
            from huggingface_hub import HfApi
        except ImportError as error:
            raise ArtifactError("Publishing to Hugging Face requires `huggingface_hub` to be installed.") from error

        auth_token = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        api = HfApi(endpoint=endpoint.rstrip("/"), token=auth_token)
        api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
        info = api.repo_info(repo_id=repo_id, repo_type="model")
        if private and not info.private:
            raise ArtifactError(
                f"Refusing to publish to {repo_id!r}: --private was requested, but the existing repository is public."
            )

        api.create_branch(repo_id=repo_id, branch=variant_branch, repo_type="model", exist_ok=True)
        _prune_stale_branch_files(api, repo_id, variant_branch, expected_files)
        api.upload_large_folder(
            repo_id=repo_id,
            folder_path=str(publish_dir),
            repo_type="model",
            revision=variant_branch,
            private=private,
            num_workers=max(1, int(num_workers)),
            print_report=True,
            print_report_every=30,
        )

        # Update main branch with flagmega-hub.json, optional tokenizer/, root config.json, and README.md.
        main_stage = tmp_path / "main"
        main_stage.mkdir()
        tok_path: str | None = None
        if checkpoint is not None:
            _copy_tokenizer_bundle(Path(checkpoint).expanduser().resolve(), main_stage / "tokenizer")
            tok_path = "tokenizer"
            tok_config = main_stage / "tokenizer" / "config.json"
            if tok_config.is_file():
                # Mirror config.json at repo root so Hugging Face Hub tracks monthly download stats.
                shutil.copy2(tok_config, main_stage / "config.json")
        existing_index = _load_existing_index(api, repo_id, "main")
        merged_index = _merge_hub_index(
            existing_index,
            model_name=resolved_model_name,
            variant_entry=variant_entry,
            default_tokenizer_path=tok_path,
            tokenizer_repo=tokenizer_repo,
        )
        (main_stage / HUB_INDEX_FILENAME).write_text(
            json.dumps(merged_index, indent=2) + "\n", encoding="utf-8",
        )
        (main_stage / "README.md").write_text(
            _render_model_card(repo_id, resolved_model_name, merged_index["variants"], endpoint),
            encoding="utf-8",
        )
        api.upload_folder(
            repo_id=repo_id,
            repo_type="model",
            folder_path=str(main_stage),
            revision="main",
            commit_message=f"Publish {variant_id} ({variant_branch}) to {HUB_INDEX_FILENAME}",
        )

    return PublishResult(
        repo_id=repo_id,
        endpoint=endpoint,
        private=private,
        variant_id=variant_id,
        branch=variant_branch,
        hardware=profile.hardware,
        target=profile.target,
        quantization=quantization,
        export=export_result,
        dry_run=False,
    )


__all__ = [
    "PublishResult",
    "precompile_artifact_cubins",
    "publish_artifact_to_hub",
]
