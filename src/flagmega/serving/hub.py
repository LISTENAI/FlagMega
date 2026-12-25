# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Model hub resolution and branch-per-variant (Option B) FlagMega artifact downloading."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import threading
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from flagmega.artifacts.manifest import parse_sections, verify_sections
from flagmega.artifacts.reader import load_artifact, read_artifact_manifest
from flagmega.errors import ArtifactError
from flagmega.serving.hardware import (
    HardwareProfile,
    canonicalize_hardware_id,
    normalize_token,
    select_matching_variant,
)
from flagmega.serving.hexagon_ggml import is_hexagon_ggml_manifest, verify_hexagon_ggml_artifact

HUB_INDEX_SCHEMA = "flagmega.hub-index/v1"
HUB_INDEX_FILENAME = "flagmega-hub.json"
_TOKENIZER_FILENAMES = frozenset({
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
})
_IGNORED_BRANCH_FILES = frozenset({".gitattributes", ".gitignore", "README.md", HUB_INDEX_FILENAME})
_DEFAULT_HF_ENDPOINT = "https://huggingface.co"
_DEFAULT_MS_ENDPOINT = "https://modelscope.cn"
_CHUNK_BYTES = 1024 * 1024
_USER_AGENT = "FlagMega-Serve/1.0"
_NEXT_LINK_RE = re.compile(r'<([^>]+)>;\s*rel="next"')
_DOWNLOAD_WORKERS = 8

ProgressCallback = Callable[[str, str | None, int | None, int | None], None]


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Strip auth headers when redirecting across origins (for example HF -> CDN)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is None:
            return None
        old_host = urllib.parse.urlsplit(req.full_url).netloc
        new_host = urllib.parse.urlsplit(newurl).netloc
        if old_host != new_host:
            redirected.remove_header("Authorization")
            redirected.remove_header("authorization")
        return redirected


_HTTP_OPENER = urllib.request.build_opener(_SafeRedirectHandler)


@dataclass(frozen=True)
class ParsedModelRef:
    """Normalized model reference parsed from CLI arguments or Ollama API payloads."""

    raw: str
    kind: str  # "local", "huggingface", "modelscope", "installed"
    repo_id: str | None = None
    endpoint: str | None = None
    revision: str | None = None
    explicit_revision: bool = False
    variant: str | None = None
    local_path: str | None = None
    canonical_name: str = ""


@dataclass(frozen=True)
class ArtifactVariant:
    """One branch-backed hardware/dtype FlagMega artifact variant from flagmega-hub.json."""

    id: str
    revision: str
    hardware: tuple[str, ...]
    target: str | None = None
    tokenizer_path: str | None = None
    tokenizer_repo: str | None = None
    quantization: str | None = None
    backend: str | None = None
    min_vram_gb: float | None = None
    flagmega_version: str | None = None
    metadata: Mapping[str, Any] = ()

    def to_mapping(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "revision": self.revision,
            "hardware": list(self.hardware),
            "target": self.target,
            "tokenizer_path": self.tokenizer_path,
            "tokenizer_repo": self.tokenizer_repo,
            "quantization": self.quantization,
            "backend": self.backend,
            "min_vram_gb": self.min_vram_gb,
            "flagmega_version": self.flagmega_version,
            "metadata": dict(self.metadata) if isinstance(self.metadata, Mapping) else {},
        }


@dataclass(frozen=True)
class DownloadedArtifact:
    """Result of downloading and verifying a FlagMega artifact into a target directory."""

    artifact_dir: Path
    tokenizer_dir: Path | None
    variant: ArtifactVariant
    source_ref: ParsedModelRef
    manifest: Mapping[str, Any]


def _default_hub() -> str:
    env_hub = os.environ.get("FLAGMEGA_HUB", "huggingface").strip().casefold()
    return _normalize_hub_name(env_hub or "huggingface")


def _normalize_hub_name(hub: str) -> str:
    lowered = hub.strip().casefold()
    if lowered in {"auto", ""}:
        return "auto"
    if lowered in {"hf", "huggingface", "hugging-face"}:
        return "huggingface"
    if lowered in {"ms", "modelscope", "model-scope"}:
        return "modelscope"
    if lowered == "local":
        return "local"
    raise ArtifactError(f"Unsupported hub {hub!r}. Expected one of: auto, huggingface, modelscope, local.")


def _split_repo_tag_rev(spec: str) -> tuple[str, str | None, str | None]:
    revision = None
    variant = None
    body = spec.strip()
    if "@" in body:
        body, revision = body.rsplit("@", 1)
    if ":" in body:
        body, variant = body.rsplit(":", 1)
    clean_variant = (variant.strip() or None) if variant else None
    clean_rev = (revision.strip() or None) if revision else None
    return body.strip("/"), clean_variant, clean_rev


def _parse_repo_tail(tail: Sequence[str]) -> str | None:
    if len(tail) >= 2 and tail[0] in {"tree", "blob", "resolve"}:
        return tail[1]
    return None


def _parse_http_url(ref: str, *, hub: str, revision: str | None) -> ParsedModelRef:
    parsed = urllib.parse.urlsplit(ref)
    host = (parsed.hostname or "").casefold()
    origin = f"{parsed.scheme}://{parsed.netloc}"
    parts = [part for part in parsed.path.split("/") if part]

    is_ms = hub == "modelscope" or host in {
        "modelscope.cn", "www.modelscope.cn", "modelscope.com", "www.modelscope.com",
    }
    is_hf = hub == "huggingface" or host in {"huggingface.co", "www.huggingface.co", "hf-mirror.com", "hf.co"}
    if not is_ms and not is_hf:
        # Allow custom Hugging Face-compatible mirror domains with /owner/repo paths.
        is_hf = len(parts) >= 2

    kind = "modelscope" if is_ms else "huggingface"
    offset = 1 if parts and parts[0] == "models" else 0
    if len(parts) - offset < 2:
        raise ArtifactError(
            f"Expected a Hugging Face or ModelScope repository URL (<origin>/<owner>/<repo>), got {ref!r}."
        )
    repo_id = f"{parts[offset]}/{parts[offset + 1]}"
    url_rev = _parse_repo_tail(parts[offset + 2:])
    default_rev = "master" if kind == "modelscope" else "main"
    explicit = revision is not None or url_rev is not None
    return ParsedModelRef(
        raw=ref,
        kind=kind,
        repo_id=repo_id,
        endpoint=origin,
        revision=revision or url_rev or default_rev,
        explicit_revision=explicit,
        canonical_name=repo_id,
    )


def parse_model_ref(ref: str, *, hub: str = "auto", revision: str | None = None) -> ParsedModelRef:
    """Classify a model reference into local path, Hugging Face, ModelScope, or installed name."""
    raw = ref.strip()
    if not raw:
        raise ArtifactError("Model reference must be non-empty.")
    hub_kind = _normalize_hub_name(hub)

    if raw.startswith(("http://", "https://")):
        return _parse_http_url(raw, hub=hub_kind, revision=revision)

    for scheme, kind in (("hf://", "huggingface"), ("ms://", "modelscope"), ("modelscope://", "modelscope")):
        if raw.startswith(scheme):
            body, variant, parsed_rev = _split_repo_tag_rev(raw[len(scheme):])
            parts = [part for part in body.split("/") if part]
            if len(parts) != 2:
                raise ArtifactError(f"Expected {scheme}<owner>/<repo>[:variant][@revision], got {raw!r}.")
            repo_id = f"{parts[0]}/{parts[1]}"
            default_rev = "master" if kind == "modelscope" else "main"
            return ParsedModelRef(
                raw=raw,
                kind=kind,
                repo_id=repo_id,
                revision=revision or parsed_rev or default_rev,
                explicit_revision=(revision is not None or parsed_rev is not None),
                variant=variant,
                canonical_name=f"{repo_id}:{variant}" if variant else repo_id,
            )

    expanded = Path(raw).expanduser()
    if hub_kind == "local" or raw.startswith(("/", "./", "../", "~")) or expanded.exists():
        resolved = expanded.resolve()
        return ParsedModelRef(
            raw=raw,
            kind="local",
            local_path=str(resolved),
            canonical_name=resolved.name,
        )

    body, variant, parsed_rev = _split_repo_tag_rev(raw)
    if "/" in body:
        parts = [part for part in body.split("/") if part]
        if len(parts) != 2:
            raise ArtifactError(f"Expected <owner>/<repo>[:variant][@revision], got {raw!r}.")
        resolved_hub = _default_hub() if hub_kind == "auto" else hub_kind
        if resolved_hub not in {"huggingface", "modelscope"}:
            resolved_hub = "huggingface"
        repo_id = f"{parts[0]}/{parts[1]}"
        default_rev = "master" if resolved_hub == "modelscope" else "main"
        return ParsedModelRef(
            raw=raw,
            kind=resolved_hub,
            repo_id=repo_id,
            revision=revision or parsed_rev or default_rev,
            explicit_revision=(revision is not None or parsed_rev is not None),
            variant=variant,
            canonical_name=f"{repo_id}:{variant}" if variant else repo_id,
        )

    return ParsedModelRef(
        raw=raw,
        kind="installed",
        variant=variant,
        canonical_name=raw,
    )


def _http_headers(token: str | None = None) -> dict[str, str]:
    headers = {"User-Agent": _USER_AGENT}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _http_get_bytes(url: str, *, token: str | None = None, timeout: float = 30.0) -> bytes:
    request = urllib.request.Request(url, headers=_http_headers(token))
    try:
        with _HTTP_OPENER.open(request, timeout=timeout) as response:
            return response.read()
    except urllib.error.HTTPError as error:
        raise ArtifactError(f"HTTP {error.code} fetching {url}: {error.reason}") from error
    except urllib.error.URLError as error:
        raise ArtifactError(f"Network error fetching {url}: {error.reason}") from error


def _http_head_best_effort(url: str, *, token: str | None = None, timeout: float = 5.0) -> None:
    """Issue a best-effort HEAD request (e.g. for Hub download stats); never raises."""
    request = urllib.request.Request(url, headers=_http_headers(token), method="HEAD")
    try:
        with _HTTP_OPENER.open(request, timeout=timeout):
            pass
    except (urllib.error.HTTPError, urllib.error.URLError, OSError, TimeoutError):
        return


def _http_get_json_with_next(
    url: str, *, token: str | None = None, timeout: float = 30.0,
) -> tuple[Any, str | None]:
    request = urllib.request.Request(url, headers=_http_headers(token))
    try:
        with _HTTP_OPENER.open(request, timeout=timeout) as response:
            payload = response.read()
            link = response.headers.get("Link") or ""
    except urllib.error.HTTPError as error:
        raise ArtifactError(f"HTTP {error.code} fetching {url}: {error.reason}") from error
    except urllib.error.URLError as error:
        raise ArtifactError(f"Network error fetching {url}: {error.reason}") from error
    try:
        parsed = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as error:
        raise ArtifactError(f"Invalid JSON response from {url}: {error}") from error
    match = _NEXT_LINK_RE.search(link)
    next_url = urllib.parse.urljoin(url, match.group(1)) if match else None
    return parsed, next_url


def _http_get_json(url: str, *, token: str | None = None, timeout: float = 30.0) -> Any:
    parsed, _ = _http_get_json_with_next(url, token=token, timeout=timeout)
    return parsed


def _http_download_file(
    url: str,
    destination: Path,
    *,
    token: str | None = None,
    expected_sha256: str | None = None,
    status_label: str | None = None,
    progress: ProgressCallback | None = None,
    timeout: float = 60.0,
) -> tuple[int, str]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers=_http_headers(token))
    hasher = hashlib.sha256()
    completed = 0
    label = status_label or f"downloading {destination.name}"
    try:
        with _HTTP_OPENER.open(request, timeout=timeout) as response:
            raw_length = response.headers.get("Content-Length")
            total = int(raw_length) if raw_length and raw_length.isdigit() else None
            if progress is not None:
                progress(label, expected_sha256, total, 0)
            with destination.open("wb") as handle:
                while True:
                    chunk = response.read(_CHUNK_BYTES)
                    if not chunk:
                        break
                    handle.write(chunk)
                    hasher.update(chunk)
                    completed += len(chunk)
                    if progress is not None:
                        progress(label, expected_sha256, total, completed)
    except urllib.error.HTTPError as error:
        raise ArtifactError(f"HTTP {error.code} downloading {url}: {error.reason}") from error
    except urllib.error.URLError as error:
        raise ArtifactError(f"Network error downloading {url}: {error.reason}") from error

    digest = hasher.hexdigest()
    if expected_sha256 is not None and digest != expected_sha256.casefold():
        destination.unlink(missing_ok=True)
        raise ArtifactError(
            f"SHA-256 mismatch for {destination.name}: expected {expected_sha256}, got {digest}."
        )
    return completed, digest


class _BaseHubClient:
    def list_files(self, repo_id: str, *, revision: str, subpath: str | None = None) -> list[str]:
        raise NotImplementedError

    def read_bytes(self, repo_id: str, file_path: str, *, revision: str) -> bytes:
        raise NotImplementedError

    def download_file(
        self,
        repo_id: str,
        file_path: str,
        destination: Path,
        *,
        revision: str,
        expected_sha256: str | None = None,
        progress: ProgressCallback | None = None,
    ) -> tuple[int, str]:
        raise NotImplementedError


    def download_snapshot(
        self,
        repo_id: str,
        destination: Path,
        *,
        revision: str,
        allow_patterns: Sequence[str] | None = None,
        ignore_patterns: Sequence[str] | None = None,
        progress: ProgressCallback | None = None,
    ) -> bool:
        return False

    def record_download(self, repo_id: str, *, revision: str) -> None:
        """Optional hook to register a verified artifact download with the remote Hub."""
        return None


class HuggingFaceHubClient(_BaseHubClient):
    """Hugging Face Hub client (uses huggingface_hub/Xet when available, with stdlib REST fallback)."""

    def __init__(self, *, endpoint: str | None = None, token: str | None = None) -> None:
        raw_endpoint = endpoint or os.environ.get("HF_ENDPOINT") or _DEFAULT_HF_ENDPOINT
        self.endpoint = raw_endpoint.rstrip("/")
        self.token = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    def _file_url(self, repo_id: str, file_path: str, revision: str) -> str:
        quoted_rev = urllib.parse.quote(revision, safe="")
        quoted_path = urllib.parse.quote(file_path.lstrip("/"), safe="/")
        return f"{self.endpoint}/{repo_id}/resolve/{quoted_rev}/{quoted_path}"

    def _is_local_mock(self) -> bool:
        host = (urllib.parse.urlsplit(self.endpoint).hostname or "").casefold()
        return host in {"127.0.0.1", "localhost", "::1"}

    def list_files(self, repo_id: str, *, revision: str, subpath: str | None = None) -> list[str]:
        quoted_rev = urllib.parse.quote(revision, safe="")
        suffix = f"/{urllib.parse.quote(subpath.strip('/'), safe='/')}" if subpath else ""
        next_url: str | None = f"{self.endpoint}/api/models/{repo_id}/tree/{quoted_rev}{suffix}?recursive=true"
        files: list[str] = []
        seen_urls: set[str] = set()
        while next_url and next_url not in seen_urls:
            seen_urls.add(next_url)
            entries, next_url = _http_get_json_with_next(next_url, token=self.token)
            if not isinstance(entries, list):
                raise ArtifactError(f"Unexpected Hugging Face tree response for {repo_id!r}.")
            for entry in entries:
                if isinstance(entry, Mapping) and entry.get("type", "file") == "file":
                    path = entry.get("path")
                    if isinstance(path, str) and path:
                        files.append(path)
        return sorted(set(files))

    def download_snapshot(
        self,
        repo_id: str,
        destination: Path,
        *,
        revision: str,
        allow_patterns: Sequence[str] | None = None,
        ignore_patterns: Sequence[str] | None = None,
        progress: ProgressCallback | None = None,
    ) -> bool:
        if self._is_local_mock():
            return False
        try:
            from huggingface_hub import snapshot_download
        except ImportError:
            return False
        if progress is not None:
            progress(f"downloading {repo_id}@{revision} via huggingface_hub", None, None, None)
        destination.mkdir(parents=True, exist_ok=True)
        try:
            snapshot_download(
                repo_id=repo_id,
                revision=revision,
                local_dir=str(destination),
                endpoint=self.endpoint,
                token=self.token,
                allow_patterns=list(allow_patterns) if allow_patterns else None,
                ignore_patterns=list(ignore_patterns) if ignore_patterns else None,
                max_workers=_DOWNLOAD_WORKERS,
            )
        except Exception as error:
            raise ArtifactError(f"Failed to download {repo_id}@{revision}: {error}") from error
        cache_dir = destination / ".cache"
        if cache_dir.exists():
            shutil.rmtree(cache_dir, ignore_errors=True)
        return True

    def read_bytes(self, repo_id: str, file_path: str, *, revision: str) -> bytes:
        return _http_get_bytes(self._file_url(repo_id, file_path, revision), token=self.token)

    def download_file(
        self,
        repo_id: str,
        file_path: str,
        destination: Path,
        *,
        revision: str,
        expected_sha256: str | None = None,
        progress: ProgressCallback | None = None,
    ) -> tuple[int, str]:
        return _http_download_file(
            self._file_url(repo_id, file_path, revision),
            destination,
            token=self.token,
            expected_sha256=expected_sha256,
            status_label=f"downloading {file_path}",
            progress=progress,
        )

    def record_download(self, repo_id: str, *, revision: str) -> None:
        # Hugging Face counts downloads on requests to root query files such as config.json.
        _http_head_best_effort(self._file_url(repo_id, "config.json", revision), token=self.token)


class ModelScopeHubClient(_BaseHubClient):
    """ModelScope Hub client using the public REST API."""

    def __init__(self, *, endpoint: str | None = None, token: str | None = None) -> None:
        raw_endpoint = endpoint or os.environ.get("MODELSCOPE_ENDPOINT") or _DEFAULT_MS_ENDPOINT
        self.endpoint = raw_endpoint.rstrip("/")
        self.token = token or os.environ.get("MODELSCOPE_API_TOKEN")

    def _file_url(self, repo_id: str, file_path: str, revision: str) -> str:
        quoted_rev = urllib.parse.quote(revision, safe="")
        quoted_path = urllib.parse.quote(file_path.lstrip("/"), safe="/")
        return f"{self.endpoint}/models/{repo_id}/resolve/{quoted_rev}/{quoted_path}"

    def list_files(self, repo_id: str, *, revision: str, subpath: str | None = None) -> list[str]:
        query = {"Revision": revision, "Recursive": "True"}
        if subpath:
            query["Root"] = subpath.strip("/")
        url = f"{self.endpoint}/api/v1/models/{repo_id}/repo/files?{urllib.parse.urlencode(query)}"
        payload = _http_get_json(url, token=self.token)
        data = payload.get("Data", payload) if isinstance(payload, Mapping) else payload
        raw_files = data.get("Files", []) if isinstance(data, Mapping) else data
        if not isinstance(raw_files, list):
            raise ArtifactError(f"Unexpected ModelScope file listing response for {repo_id!r}.")
        files: list[str] = []
        for entry in raw_files:
            if not isinstance(entry, Mapping):
                continue
            if str(entry.get("Type", "blob")).casefold() in {"tree", "dir", "directory"}:
                continue
            path = entry.get("Path") or entry.get("Name")
            if isinstance(path, str) and path:
                files.append(path.lstrip("/"))
        return sorted(files)

    def read_bytes(self, repo_id: str, file_path: str, *, revision: str) -> bytes:
        return _http_get_bytes(self._file_url(repo_id, file_path, revision), token=self.token)

    def download_file(
        self,
        repo_id: str,
        file_path: str,
        destination: Path,
        *,
        revision: str,
        expected_sha256: str | None = None,
        progress: ProgressCallback | None = None,
    ) -> tuple[int, str]:
        return _http_download_file(
            self._file_url(repo_id, file_path, revision),
            destination,
            token=self.token,
            expected_sha256=expected_sha256,
            status_label=f"downloading {file_path}",
            progress=progress,
        )

    def record_download(self, repo_id: str, *, revision: str) -> None:
        # Hugging Face counts downloads on requests to root query files such as config.json.
        _http_head_best_effort(self._file_url(repo_id, "config.json", revision), token=self.token)


def _client_for_ref(ref: ParsedModelRef, *, token: str | None = None) -> _BaseHubClient:
    if ref.kind == "huggingface":
        return HuggingFaceHubClient(endpoint=ref.endpoint, token=token)
    if ref.kind == "modelscope":
        return ModelScopeHubClient(endpoint=ref.endpoint, token=token)
    raise ArtifactError(f"Model reference {ref.raw!r} is not a Hub repository.")


def _parse_variant_entry(
    raw: Mapping[str, Any],
    *,
    index: int,
    default_tok_path: str | None,
    default_tok_repo: str | None,
) -> ArtifactVariant:
    variant_id = str(raw.get("id") or raw.get("name") or f"variant-{index}").strip()
    for forbidden in ("path", "archive", "url"):
        val = raw.get(forbidden)
        if val not in (None, ""):
            raise ArtifactError(
                f"Variant {variant_id!r} sets unsupported field {forbidden!r}. "
                "FlagMega Hub repositories use branch-per-variant layout: each variant must set "
                "'revision' pointing to a branch whose root contains artifact.json."
            )
    revision = str(raw.get("revision") or "").strip()
    if not revision:
        raise ArtifactError(
            f"Variant {variant_id!r} is missing required 'revision' (branch name containing artifact.json at root)."
        )
    hardware_field = raw.get("hardware", ())
    if isinstance(hardware_field, str):
        hardware_tuple = (hardware_field.strip(),) if hardware_field.strip() else ()
    elif isinstance(hardware_field, Sequence):
        hardware_tuple = tuple(item.strip() for item in hardware_field if isinstance(item, str) and item.strip())
    else:
        hardware_tuple = ()
    if not hardware_tuple:
        raise ArtifactError(f"Variant {variant_id!r} must declare at least one exact card model in 'hardware'.")
    tok_path = raw.get("tokenizer_path", default_tok_path)
    tok_repo = raw.get("tokenizer_repo") or default_tok_repo
    return ArtifactVariant(
        id=variant_id,
        revision=revision,
        hardware=hardware_tuple,
        target=str(raw["target"]) if raw.get("target") else None,
        tokenizer_path=str(tok_path).strip("/") if isinstance(tok_path, str) and tok_path.strip("/") else None,
        tokenizer_repo=str(tok_repo) if isinstance(tok_repo, str) and tok_repo.strip() else None,
        quantization=str(raw["quantization"]) if raw.get("quantization") else None,
        backend=str(raw["backend"]) if raw.get("backend") else None,
        min_vram_gb=float(raw["min_vram_gb"]) if raw.get("min_vram_gb") is not None else None,
        flagmega_version=str(raw["flagmega_version"]) if raw.get("flagmega_version") else None,
        metadata={
            k: v for k, v in raw.items()
            if k not in {"id", "revision", "hardware", "target", "tokenizer_path", "tokenizer_repo"}
        },
    )


def parse_hub_index(data: Mapping[str, Any]) -> tuple[list[ArtifactVariant], dict[str, Any]]:
    """Parse a strict branch-per-variant flagmega.hub-index/v1 JSON document."""
    if not isinstance(data, Mapping) or data.get("schema") != HUB_INDEX_SCHEMA or not isinstance(
        data.get("variants"), list
    ):
        raise ArtifactError(f"Expected {HUB_INDEX_SCHEMA} with a variants list.")

    default_tok_path = data.get("default_tokenizer_path") or data.get("tokenizer_path")
    default_tok_repo = data.get("tokenizer_repo")
    variants = [
        _parse_variant_entry(
            raw,
            index=index,
            default_tok_path=str(default_tok_path) if isinstance(default_tok_path, str) else None,
            default_tok_repo=str(default_tok_repo) if isinstance(default_tok_repo, str) else None,
        )
        for index, raw in enumerate(data["variants"])
        if isinstance(raw, Mapping)
    ]
    if not variants:
        raise ArtifactError(f"{HUB_INDEX_FILENAME} must define at least one variant.")
    return variants, {
        "schema": HUB_INDEX_SCHEMA,
        "model": data.get("model"),
        "default_tokenizer_path": default_tok_path,
        "tokenizer_repo": default_tok_repo,
    }


def discover_repo_variants(
    client: _BaseHubClient,
    ref: ParsedModelRef,
) -> tuple[list[ArtifactVariant], dict[str, Any]]:
    """Read flagmega-hub.json on the index branch (or inspect an explicit variant branch)."""
    assert ref.repo_id is not None
    revision = ref.revision or ("master" if ref.kind == "modelscope" else "main")
    try:
        raw_index = client.read_bytes(ref.repo_id, HUB_INDEX_FILENAME, revision=revision)
    except ArtifactError as index_error:
        if not ref.explicit_revision:
            raise ArtifactError(
                f"Repository {ref.repo_id!r} (branch {revision!r}) is missing {HUB_INDEX_FILENAME}. "
                f"Publish {HUB_INDEX_FILENAME} ({HUB_INDEX_SCHEMA}) on {revision!r} listing each "
                "hardware/dtype variant's branch in 'revision'."
            ) from index_error
        return _discover_explicit_variant_branch(client, ref, revision, index_error)

    try:
        parsed = json.loads(raw_index.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as error:
        raise ArtifactError(f"Invalid JSON in {HUB_INDEX_FILENAME} on {ref.repo_id}@{revision}: {error}") from error
    return parse_hub_index(parsed)


def _discover_explicit_variant_branch(
    client: _BaseHubClient,
    ref: ParsedModelRef,
    revision: str,
    cause: Exception,
) -> tuple[list[ArtifactVariant], dict[str, Any]]:
    assert ref.repo_id is not None
    try:
        raw_manifest = client.read_bytes(ref.repo_id, "artifact.json", revision=revision)
        manifest = json.loads(raw_manifest.decode("utf-8"))
    except (ArtifactError, UnicodeDecodeError, ValueError) as error:
        raise ArtifactError(
            f"Branch {revision!r} in {ref.repo_id!r} has neither {HUB_INDEX_FILENAME} nor root artifact.json."
        ) from (error or cause)
    metadata = manifest.get("metadata") if isinstance(manifest.get("metadata"), Mapping) else {}
    hw = metadata.get("hardware") or metadata.get("topology")
    hw_tuple = (str(hw),) if isinstance(hw, str) and hw.strip() else ()
    if not hw_tuple:
        raise ArtifactError(
            f"Root artifact.json on {ref.repo_id}@{revision} does not record metadata.hardware; "
            f"reference the repository's {HUB_INDEX_FILENAME} branch instead."
        )
    variant = ArtifactVariant(
        id=revision,
        revision=revision,
        hardware=hw_tuple,
        target=str(manifest.get("target") or "") or None,
        tokenizer_repo=str(metadata["tokenizer_repo"]) if isinstance(metadata.get("tokenizer_repo"), str) else None,
        quantization=str(metadata["quantization"]) if isinstance(metadata.get("quantization"), str) else None,
        backend=str(manifest.get("codegen_backend") or "") or None,
    )
    return [variant], {"schema": "branch/direct"}


def verify_artifact_directory(
    artifact_dir: Path,
    *,
    expected_profile: HardwareProfile | None = None,
    strict_full_verify: bool = True,
) -> dict[str, Any]:
    """Verify a FlagMega executable artifact directory before registering or running it."""
    manifest = read_artifact_manifest(artifact_dir)
    if manifest.get("status") != "executable":
        raise ArtifactError(
            f"Artifact at {artifact_dir} has status {manifest.get('status')!r}; "
            "serving requires an executable artifact."
        )
    artifact_target = str(manifest.get("target") or "")
    if (
        expected_profile is not None
        and expected_profile.target
        and expected_profile.target != "cpu"
        and artifact_target
        and normalize_token(artifact_target) != normalize_token(expected_profile.target)
    ):
        raise ArtifactError(
            f"Downloaded artifact targets {artifact_target!r}, which does not match "
            f"hardware card model {expected_profile.hardware!r} (target {expected_profile.target!r})."
        )
    metadata = manifest.get("metadata") if isinstance(manifest.get("metadata"), Mapping) else {}
    declared_hw = metadata.get("hardware") or metadata.get("topology")
    if (
        expected_profile is not None
        and expected_profile.hardware
        and expected_profile.hardware != "cpu"
        and isinstance(declared_hw, str)
        and declared_hw.strip()
    ):
        declared_canonical = canonicalize_hardware_id(declared_hw) or normalize_token(declared_hw)
        expected_canonical = canonicalize_hardware_id(expected_profile.hardware) or normalize_token(
            expected_profile.hardware
        )
        if declared_canonical != expected_canonical:
            raise ArtifactError(
                f"Downloaded artifact was built for hardware card {declared_hw!r}, which does not match "
                f"requested/detected card model {expected_profile.hardware!r}."
            )
    if is_hexagon_ggml_manifest(manifest):
        return verify_hexagon_ggml_artifact(artifact_dir, verify_payloads=strict_full_verify)
    if strict_full_verify:
        verified_manifest, _ = load_artifact(artifact_dir)
        return dict(verified_manifest)
    from flagmega.artifacts.serve_package import SERVE_ARTIFACT_SCHEMA, verify_serve_artifact

    if manifest.get("schema") == SERVE_ARTIFACT_SCHEMA:
        verified_manifest, _, _ = verify_serve_artifact(
            artifact_dir, verify_payloads=True, trust_verified=False,
        )
        return dict(verified_manifest)
    sections = parse_sections(
        manifest.get("sections", []),
        allow_shared_programs=manifest.get("flagmega_artifact_version") == 3,
    )
    verify_sections(artifact_dir, sections)
    return dict(manifest)


def _download_files(
    client: _BaseHubClient,
    repo_id: str,
    revision: str,
    files: Sequence[str],
    destination: Path,
    *,
    prefix: str = "",
    ignore_root_files: frozenset[str] = frozenset(),
    only_filenames: frozenset[str] | None = None,
    progress: ProgressCallback | None = None,
) -> int:
    clean_prefix = prefix.strip("/")
    tasks: list[tuple[str, Path]] = []
    for file_path in files:
        if clean_prefix:
            if not (file_path == clean_prefix or file_path.startswith(clean_prefix + "/")):
                continue
            if file_path.startswith(clean_prefix + "/"):
                rel = file_path[len(clean_prefix) + 1:]
            else:
                rel = Path(file_path).name
        else:
            rel = file_path
        if not rel or rel.startswith("..") or ("/" not in rel and rel in ignore_root_files):
            continue
        if only_filenames is not None and Path(rel).name not in only_filenames:
            continue
        tasks.append((file_path, destination / rel))

    if len(tasks) <= 1:
        for file_path, target in tasks:
            client.download_file(repo_id, file_path, target, revision=revision, progress=progress)
        return len(tasks)

    progress_lock = threading.Lock()

    def safe_progress(status: str, digest: str | None, total: int | None, completed: int | None) -> None:
        if progress is not None:
            with progress_lock:
                progress(status, digest, total, completed)

    with ThreadPoolExecutor(max_workers=min(_DOWNLOAD_WORKERS, len(tasks))) as pool:
        futures = [
            pool.submit(
                client.download_file,
                repo_id,
                file_path,
                target,
                revision=revision,
                progress=safe_progress if progress is not None else None,
            )
            for file_path, target in tasks
        ]
        for future in futures:
            future.result()
    return len(tasks)


def _has_tokenizer_files(directory: Path | None) -> bool:
    if directory is None or not directory.is_dir():
        return False
    return (
        (directory / "tokenizer.json").is_file()
        or (directory / "tokenizer_config.json").is_file()
        or (directory / "tokenizer.model").is_file()
        or (directory / "tokenizer-compat" / "tokenizer.json").is_file()
    )


def _resolve_remote_tokenizer(
    client: _BaseHubClient,
    ref: ParsedModelRef,
    variant: ArtifactVariant,
    index_revision: str,
    artifact_dest: Path,
    tokenizer_dest: Path,
    *,
    token: str | None = None,
    progress: ProgressCallback | None = None,
) -> Path | None:
    if _has_tokenizer_files(artifact_dest):
        return artifact_dest
    if _has_tokenizer_files(artifact_dest / "tokenizer"):
        return artifact_dest / "tokenizer"
    if variant.tokenizer_path and ref.repo_id:
        index_files = client.list_files(ref.repo_id, revision=index_revision, subpath=variant.tokenizer_path)
        count = _download_files(
            client,
            ref.repo_id,
            index_revision,
            index_files,
            tokenizer_dest,
            prefix=variant.tokenizer_path,
            only_filenames=_TOKENIZER_FILENAMES,
            progress=progress,
        )
        if count > 0 and _has_tokenizer_files(tokenizer_dest):
            return tokenizer_dest
    if variant.tokenizer_repo:
        tok_ref = parse_model_ref(variant.tokenizer_repo, hub=ref.kind)
        if tok_ref.kind == "local" and tok_ref.local_path:
            local_dir = Path(tok_ref.local_path)
            return local_dir if _has_tokenizer_files(local_dir) else None
        if tok_ref.kind in {"huggingface", "modelscope"} and tok_ref.repo_id:
            tok_client = _client_for_ref(tok_ref, token=token)
            tok_rev = tok_ref.revision or ("master" if tok_ref.kind == "modelscope" else "main")
            tok_files = tok_client.list_files(tok_ref.repo_id, revision=tok_rev)
            count = _download_files(
                tok_client,
                tok_ref.repo_id,
                tok_rev,
                tok_files,
                tokenizer_dest,
                only_filenames=_TOKENIZER_FILENAMES,
                progress=progress,
            )
            if count > 0 and _has_tokenizer_files(tokenizer_dest):
                return tokenizer_dest
    return None


def download_hub_artifact(
    ref: ParsedModelRef,
    profile: HardwareProfile,
    dest_root: Path,
    *,
    token: str | None = None,
    client: _BaseHubClient | None = None,
    progress: ProgressCallback | None = None,
    strict_full_verify: bool = True,
) -> DownloadedArtifact:
    """Resolve the matching card-model branch from flagmega-hub.json and download its root artifact."""
    if ref.kind not in {"huggingface", "modelscope"} or not ref.repo_id:
        raise ArtifactError(f"Cannot download from non-Hub reference {ref.raw!r}.")

    hub_client = client or _client_for_ref(ref, token=token)
    index_revision = ref.revision or ("master" if ref.kind == "modelscope" else "main")
    if progress is not None:
        progress(f"resolving variants for {profile.hardware}", None, None, None)
    variants, _ = discover_repo_variants(hub_client, ref)
    chosen_map = select_matching_variant(
        [item.to_mapping() for item in variants],
        profile,
        variant_hint=ref.variant,
    )
    chosen = next(item for item in variants if item.id == chosen_map["id"])

    artifact_dest = dest_root / "artifact"
    tokenizer_dest = dest_root / "tokenizer"
    if artifact_dest.exists():
        shutil.rmtree(artifact_dest)
    artifact_dest.mkdir(parents=True, exist_ok=True)
    used_snapshot = hub_client.download_snapshot(
        ref.repo_id,
        artifact_dest,
        revision=chosen.revision,
        ignore_patterns=sorted(_IGNORED_BRANCH_FILES),
        progress=progress,
    )
    if used_snapshot:
        if not (artifact_dest / "artifact.json").is_file():
            raise ArtifactError(
                f"Variant branch {ref.repo_id}@{chosen.revision} is missing root artifact.json."
            )
    else:
        if progress is not None:
            progress(f"listing branch {chosen.revision}", None, None, None)
        branch_files = hub_client.list_files(ref.repo_id, revision=chosen.revision)
        if "artifact.json" not in branch_files:
            raise ArtifactError(
                f"Variant branch {ref.repo_id}@{chosen.revision} is missing root artifact.json."
            )
        count = _download_files(
            hub_client,
            ref.repo_id,
            chosen.revision,
            branch_files,
            artifact_dest,
            ignore_root_files=_IGNORED_BRANCH_FILES,
            progress=progress,
        )
        if count == 0:
            raise ArtifactError(f"No files downloaded from branch {ref.repo_id}@{chosen.revision}.")

    tok_dir = _resolve_remote_tokenizer(
        hub_client, ref, chosen, index_revision, artifact_dest, tokenizer_dest, token=token, progress=progress,
    )
    if progress is not None:
        progress("verifying artifact", None, None, None)
    manifest = verify_artifact_directory(
        artifact_dest, expected_profile=profile, strict_full_verify=strict_full_verify,
    )
    record_download = getattr(hub_client, "record_download", None)
    if callable(record_download):
        record_download(ref.repo_id, revision=index_revision)
    if progress is not None:
        progress("success", None, None, None)
    return DownloadedArtifact(artifact_dest, tok_dir, chosen, ref, manifest)


__all__ = [
    "ArtifactVariant",
    "DownloadedArtifact",
    "HUB_INDEX_FILENAME",
    "HUB_INDEX_SCHEMA",
    "HuggingFaceHubClient",
    "ModelScopeHubClient",
    "ParsedModelRef",
    "discover_repo_variants",
    "download_hub_artifact",
    "parse_hub_index",
    "parse_model_ref",
    "verify_artifact_directory",
]
