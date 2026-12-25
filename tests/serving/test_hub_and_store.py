# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
import hashlib
import json
import threading
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from flagmega.errors import ArtifactError
from flagmega.serving.hardware import resolve_hardware
from flagmega.serving.hub import (
    HUB_INDEX_SCHEMA,
    HuggingFaceHubClient,
    ModelScopeHubClient,
    parse_hub_index,
    parse_model_ref,
)
from flagmega.serving.store import ModelStore


def _make_fake_executable_artifact(root: Path, *, target: str, hardware: str, quantization: str = "nvfp4") -> Path:
    """Create a section-verifiable FlagMega v2 executable artifact directory."""
    root.mkdir(parents=True, exist_ok=True)
    ir_dir = root / "ir"
    ir_dir.mkdir(exist_ok=True)
    files = {
        "ir.python": ("ir.python/v1", "ir/final.py", b"# fake ir\n"),
        "ir.text": ("ir.text/v1", "ir/final.script", b"# fake script\n"),
        "codegen.source": ("codegen.triton-python/v1", "generated_kernels.py", b"# fake triton\n"),
    }
    sections = []
    for name, (kind, rel, data) in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        sections.append({
            "name": name,
            "kind": kind,
            "path": rel,
            "nbytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        })
    semantic_hash = hashlib.sha256(f"{target}:{hardware}:{quantization}".encode()).hexdigest()
    manifest = {
        "flagmega_artifact_version": 2,
        "schema": "flagmega.artifact/v2",
        "status": "executable",
        "target": target,
        "entry": "main",
        "dialect": "bufferized_tir",
        "stage": "bufferized_tir",
        "semantic_hash": semantic_hash,
        "codegen_backend": "triton",
        "final_ir": "ir/final.py",
        "final_text": "ir/final.script",
        "sections": sections,
        "metadata": {
            "model_family": "qwen3.5_moe",
            "hardware": hardware,
            "quantization": quantization,
            "parameter_size": "35B",
        },
        "codegen": {
            "kind": "triton",
            "symbol": "main",
            "source": "generated_kernels.py",
            "source_sha256": sections[2]["sha256"],
        },
    }
    (root / "artifact.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return root


def _make_tokenizer_dir(root: Path, *, vocab_size: int = 32, num_layers: int = 2) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps({"vocab_size": vocab_size, "num_hidden_layers": num_layers}))
    (root / "tokenizer.json").write_text(json.dumps({"version": "1.0"}))
    (root / "tokenizer_config.json").write_text(json.dumps({"eos_token": "</s>"}))
    return root


def _collect_repo_bytes(root: Path) -> dict[str, bytes]:
    return {
        item.relative_to(root).as_posix(): item.read_bytes()
        for item in sorted(root.rglob("*"))
        if item.is_file()
    }


def _start_mock_hub_server(branches: dict[tuple[str, str], dict[str, bytes]]):
    """Serve branch-aware mock Hugging Face and ModelScope Hub APIs on localhost."""
    requested_paths: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def _send(self, status, data: bytes, content_type="application/octet-stream"):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_HEAD(self):
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path
            requested_paths.append(f"HEAD {self.path}")
            if "/resolve/" in path:
                repo_id, tail = path.lstrip("/").split("/resolve/", 1)
                rev, file_path = tail.split("/", 1)
                rev = urllib.parse.unquote(rev)
                file_path = urllib.parse.unquote(file_path)
                data = branches.get((repo_id, rev), {}).get(file_path)
                if data is None:
                    self.send_response(HTTPStatus.NOT_FOUND)
                    self.end_headers()
                    return
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                return
            self.send_response(HTTPStatus.NOT_FOUND)
            self.end_headers()

        def do_GET(self):
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path
            query = urllib.parse.parse_qs(parsed.query)
            requested_paths.append(self.path)

            # Hugging Face tree listing: /api/models/<owner>/<repo>/tree/<rev>[/<subpath>]
            if path.startswith("/api/models/") and "/tree/" in path:
                repo_id, tail = path[len("/api/models/"):].split("/tree/", 1)
                parts = tail.split("/", 1)
                rev = urllib.parse.unquote(parts[0])
                sub = urllib.parse.unquote(parts[1]).strip("/") if len(parts) > 1 else ""
                files = branches.get((repo_id, rev))
                if files is None:
                    self._send(HTTPStatus.NOT_FOUND, b"not found")
                    return
                entries = [
                    {"type": "file", "path": rel}
                    for rel in sorted(files)
                    if not sub or rel == sub or rel.startswith(sub + "/")
                ]
                self._send(HTTPStatus.OK, json.dumps(entries).encode("utf-8"), "application/json")
                return

            # ModelScope listing: /api/v1/models/<owner>/<repo>/repo/files?Revision=<rev>&Root=<subpath>
            if path.startswith("/api/v1/models/") and path.endswith("/repo/files"):
                repo_id = path[len("/api/v1/models/") : -len("/repo/files")]
                rev = query.get("Revision", ["master"])[0]
                sub = query.get("Root", [""])[0].strip("/")
                files = branches.get((repo_id, rev))
                if files is None:
                    self._send(HTTPStatus.NOT_FOUND, b"not found")
                    return
                entries = [
                    {"Type": "blob", "Path": rel}
                    for rel in sorted(files)
                    if not sub or rel == sub or rel.startswith(sub + "/")
                ]
                self._send(
                    HTTPStatus.OK,
                    json.dumps({"Data": {"Files": entries}}).encode("utf-8"),
                    "application/json",
                )
                return

            # ModelScope file download: /models/<owner>/<repo>/resolve/<rev>/<file>
            if path.startswith("/models/") and "/resolve/" in path:
                repo_id, tail = path[len("/models/"):].split("/resolve/", 1)
                rev, file_path = tail.split("/", 1)
                rev = urllib.parse.unquote(rev)
                file_path = urllib.parse.unquote(file_path)
                data = branches.get((repo_id, rev), {}).get(file_path)
                if data is None:
                    self._send(HTTPStatus.NOT_FOUND, b"not found")
                    return
                self._send(HTTPStatus.OK, data)
                return

            # Hugging Face file download: /<owner>/<repo>/resolve/<rev>/<file>
            if "/resolve/" in path:
                repo_id, tail = path.lstrip("/").split("/resolve/", 1)
                rev, file_path = tail.split("/", 1)
                rev = urllib.parse.unquote(rev)
                file_path = urllib.parse.unquote(file_path)
                data = branches.get((repo_id, rev), {}).get(file_path)
                if data is None:
                    self._send(HTTPStatus.NOT_FOUND, b"not found")
                    return
                self._send(HTTPStatus.OK, data)
                return

            self._send(HTTPStatus.NOT_FOUND, b"not found")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    return server, f"http://{host}:{port}", requested_paths


def test_parse_model_ref_formats(tmp_path, monkeypatch):
    hf_url = parse_model_ref("https://huggingface.co/flagos/qwen4-artifact/tree/nvidia-rtx5060ti-nvfp4")
    assert hf_url.kind == "huggingface"
    assert hf_url.repo_id == "flagos/qwen4-artifact"
    assert hf_url.revision == "nvidia-rtx5060ti-nvfp4"
    assert hf_url.explicit_revision is True
    assert hf_url.endpoint == "https://huggingface.co"

    mirror = parse_model_ref("https://hf-mirror.com/flagos/qwen4")
    assert mirror.kind == "huggingface"
    assert mirror.endpoint == "https://hf-mirror.com"
    assert mirror.explicit_revision is False

    ms_url = parse_model_ref("https://modelscope.cn/models/flagos/qwen4")
    assert ms_url.kind == "modelscope"
    assert ms_url.repo_id == "flagos/qwen4"
    assert ms_url.revision == "master"

    hf_scheme = parse_model_ref("hf://flagos/qwen4:iq4_xs@release-1")
    assert hf_scheme.kind == "huggingface"
    assert hf_scheme.repo_id == "flagos/qwen4"
    assert hf_scheme.variant == "iq4_xs"
    assert hf_scheme.revision == "release-1"
    assert hf_scheme.explicit_revision is True

    ms_scheme = parse_model_ref("ms://flagos/qwen4:iq4_xs")
    assert ms_scheme.kind == "modelscope"
    assert ms_scheme.variant == "iq4_xs"

    monkeypatch.setenv("FLAGMEGA_HUB", "modelscope")
    short = parse_model_ref("flagos/qwen4")
    assert short.kind == "modelscope"

    local = parse_model_ref(str(tmp_path))
    assert local.kind == "local"

    installed = parse_model_ref("qwen4:latest")
    assert installed.kind == "installed"


def test_parse_hub_index_enforces_option_b_branch_layout():
    valid = {
        "schema": HUB_INDEX_SCHEMA,
        "default_tokenizer_path": "tokenizer",
        "variants": [
            {
                "id": "nvidia-rtx5060ti-nvfp4",
                "hardware": ["nvidia-rtx5060ti"],
                "target": "nvidia-sm120",
                "quantization": "nvfp4",
                "revision": "nvidia-rtx5060ti-nvfp4",
            },
        ],
    }
    variants, _ = parse_hub_index(valid)
    assert len(variants) == 1 and variants[0].revision == "nvidia-rtx5060ti-nvfp4"

    # Reject subdirectory path, archive, url, missing revision, and missing hardware.
    for bad_variant, match in (
        ({"id": "v", "hardware": ["nvidia-rtx5060ti"], "path": "artifacts/5060ti", "revision": "main"}, "path"),
        ({"id": "v", "hardware": ["nvidia-rtx5060ti"], "archive": "5060ti.tar.gz", "revision": "main"}, "archive"),
        ({"id": "v", "hardware": ["nvidia-rtx5060ti"], "url": "https://example.com/a.tar.gz"}, "url"),
        ({"id": "v", "hardware": ["nvidia-rtx5060ti"]}, "missing required 'revision'"),
        ({"id": "v", "revision": "rtx5060ti"}, "exact card model in 'hardware'"),
    ):
        with pytest.raises(ArtifactError, match=match):
            parse_hub_index({"schema": HUB_INDEX_SCHEMA, "variants": [bad_variant]})


def test_pull_from_hf_branch_per_variant_downloads_only_matching_branch(tmp_path):
    main_root = tmp_path / "branch_main"
    _make_tokenizer_dir(main_root / "tokenizer")
    (main_root / "README.md").write_text("# Qwen4 FlagMega\n", encoding="utf-8")
    index = {
        "schema": HUB_INDEX_SCHEMA,
        "model": "Qwen4-Test",
        "default_tokenizer_path": "tokenizer",
        "variants": [
            {
                "id": "nvidia-rtx5060ti-nvfp4",
                "target": "nvidia-sm120",
                "hardware": ["nvidia-rtx5060ti"],
                "quantization": "nvfp4",
                "revision": "nvidia-rtx5060ti-nvfp4",
            },
            {
                "id": "nvidia-rtx5060ti-iq4_xs",
                "target": "nvidia-sm120",
                "hardware": ["nvidia-rtx5060ti"],
                "quantization": "iq4_xs",
                "revision": "nvidia-rtx5060ti-iq4_xs",
            },
            {
                "id": "nvidia-h800-sxm-bf16",
                "target": "nvidia-sm90",
                "hardware": ["nvidia-h800-sxm"],
                "quantization": "bf16",
                "revision": "nvidia-h800-sxm-bf16",
            },
        ],
    }
    (main_root / "flagmega-hub.json").write_text(json.dumps(index), encoding="utf-8")

    b_nvfp4 = _make_fake_executable_artifact(
        tmp_path / "b_nvfp4", target="nvidia-sm120", hardware="nvidia-rtx5060ti", quantization="nvfp4"
    )
    b_iq4 = _make_fake_executable_artifact(
        tmp_path / "b_iq4", target="nvidia-sm120", hardware="nvidia-rtx5060ti", quantization="iq4_xs"
    )
    b_h800 = _make_fake_executable_artifact(
        tmp_path / "b_h800", target="nvidia-sm90", hardware="nvidia-h800-sxm", quantization="bf16"
    )

    server, base_url, requests = _start_mock_hub_server({
        ("flagos/qwen4", "main"): _collect_repo_bytes(main_root),
        ("flagos/qwen4", "nvidia-rtx5060ti-nvfp4"): _collect_repo_bytes(b_nvfp4),
        ("flagos/qwen4", "nvidia-rtx5060ti-iq4_xs"): _collect_repo_bytes(b_iq4),
        ("flagos/qwen4", "nvidia-h800-sxm-bf16"): _collect_repo_bytes(b_h800),
    })
    try:
        store = ModelStore(tmp_path / "models", strict_full_verify=False)
        client = HuggingFaceHubClient(endpoint=base_url)
        profile = resolve_hardware(hardware="nvidia-rtx5060ti")
        events = []
        record = store.pull_model(
            "flagos/qwen4",
            profile,
            client=client,
            progress=lambda status, digest, total, completed: events.append(status),
        )
        assert record.name == "flagos/qwen4"
        assert record.target == "nvidia-sm120"
        assert record.hardware == "nvidia-rtx5060ti"
        assert record.variant == "nvidia-rtx5060ti-nvfp4"
        assert record.revision == "nvidia-rtx5060ti-nvfp4"
        assert record.tokenizer_dir is not None and (record.tokenizer_dir / "tokenizer.json").is_file()
        assert (record.artifact_dir / "artifact.json").is_file()
        assert "success" in events
        # Crucially: H800 and IQ4 branches must NOT have been requested.
        assert not any("nvidia-h800-sxm-bf16" in req for req in requests)
        assert not any("nvidia-rtx5060ti-iq4_xs" in req for req in requests)

        # Selecting a different dtype via :iq4_xs pulls the iq4_xs branch for the same card.
        rec_iq4 = store.pull_model("flagos/qwen4:iq4_xs", profile, client=client)
        assert rec_iq4.variant == "nvidia-rtx5060ti-iq4_xs"
        assert rec_iq4.revision == "nvidia-rtx5060ti-iq4_xs"
        assert rec_iq4.quantization == "iq4_xs"

        # Explicitly referencing a variant branch directly via @branch works and validates card model.
        rec_direct = store.pull_model(
            "hf://flagos/qwen4@nvidia-rtx5060ti-nvfp4", profile, name="direct-branch", client=client
        )
        assert rec_direct.revision == "nvidia-rtx5060ti-nvfp4"

        deleted = store.delete_model("flagos/qwen4")
        assert deleted.name == "flagos/qwen4"
        assert not record.artifact_dir.exists()
    finally:
        server.shutdown()
        server.server_close()


def test_pull_from_modelscope_branch_per_variant(tmp_path):
    master_root = tmp_path / "ms_master"
    _make_tokenizer_dir(master_root / "tokenizer")
    (master_root / "flagmega-hub.json").write_text(json.dumps({
        "schema": HUB_INDEX_SCHEMA,
        "default_tokenizer_path": "tokenizer",
        "variants": [
            {
                "id": "amd-r9700-iq4_xs",
                "target": "amd-gfx1201",
                "hardware": ["amd-r9700"],
                "quantization": "iq4_xs",
                "revision": "amd-r9700-iq4_xs",
            },
            {
                "id": "nvidia-h800-sxm-bf16",
                "target": "nvidia-sm90",
                "hardware": ["nvidia-h800-sxm"],
                "quantization": "bf16",
                "revision": "nvidia-h800-sxm-bf16",
            },
        ],
    }))
    b_r9700 = _make_fake_executable_artifact(
        tmp_path / "b_r9700", target="amd-gfx1201", hardware="amd-r9700", quantization="iq4_xs"
    )
    b_h800 = _make_fake_executable_artifact(
        tmp_path / "b_h800", target="nvidia-sm90", hardware="nvidia-h800-sxm", quantization="bf16"
    )

    server, base_url, requests = _start_mock_hub_server({
        ("flagos/qwen3-ms", "master"): _collect_repo_bytes(master_root),
        ("flagos/qwen3-ms", "amd-r9700-iq4_xs"): _collect_repo_bytes(b_r9700),
        ("flagos/qwen3-ms", "nvidia-h800-sxm-bf16"): _collect_repo_bytes(b_h800),
    })
    try:
        store = ModelStore(tmp_path / "models", strict_full_verify=False)
        client = ModelScopeHubClient(endpoint=base_url)
        profile = resolve_hardware(hardware="amd-r9700")
        record = store.pull_model("ms://flagos/qwen3-ms", profile, client=client)
        assert record.hub == "modelscope"
        assert record.target == "amd-gfx1201"
        assert record.hardware == "amd-r9700"
        assert record.revision == "amd-r9700-iq4_xs"
        assert not any("nvidia-h800-sxm-bf16" in req for req in requests)
    finally:
        server.shutdown()
        server.server_close()


def test_missing_hub_index_tampered_section_and_card_mismatch_are_rejected(tmp_path):
    # Repo without flagmega-hub.json on main is rejected.
    empty_main = tmp_path / "no_index"
    empty_main.mkdir()
    (empty_main / "README.md").write_text("# missing index\n")

    tampered_main = tmp_path / "tampered_main"
    tampered_main.mkdir()
    (tampered_main / "flagmega-hub.json").write_text(json.dumps({
        "schema": HUB_INDEX_SCHEMA,
        "variants": [
            {
                "id": "nvidia-rtx5060ti-nvfp4",
                "hardware": ["nvidia-rtx5060ti"],
                "target": "nvidia-sm120",
                "revision": "nvidia-rtx5060ti-nvfp4",
            },
        ],
    }))
    bad_branch = _make_fake_executable_artifact(
        tmp_path / "bad_branch", target="nvidia-sm120", hardware="nvidia-rtx5060ti"
    )
    (bad_branch / "generated_kernels.py").write_bytes(b"# tampered payload!\n")

    server, base_url, _ = _start_mock_hub_server({
        ("flagos/no-index", "main"): _collect_repo_bytes(empty_main),
        ("flagos/bad", "main"): _collect_repo_bytes(tampered_main),
        ("flagos/bad", "nvidia-rtx5060ti-nvfp4"): _collect_repo_bytes(bad_branch),
    })
    try:
        store = ModelStore(tmp_path / "models", strict_full_verify=False)
        client = HuggingFaceHubClient(endpoint=base_url)
        profile = resolve_hardware(hardware="nvidia-rtx5060ti")

        with pytest.raises(ArtifactError, match="missing flagmega-hub.json"):
            store.pull_model("flagos/no-index", profile, client=client)

        with pytest.raises(ArtifactError, match="size does not match|digest"):
            store.pull_model("flagos/bad", profile, client=client)
        assert store.list_models() == []
    finally:
        server.shutdown()
        server.server_close()

    # Card-model mismatch check on local registration (even on the same SM90 architecture!).
    local_h800 = _make_fake_executable_artifact(
        tmp_path / "local_h800", target="nvidia-sm90", hardware="nvidia-h800-sxm"
    )
    store = ModelStore(tmp_path / "models2", strict_full_verify=False)
    with pytest.raises(ArtifactError, match="does not match"):
        store.register_local(local_h800, profile=resolve_hardware(hardware="nvidia-rtx5060ti"))
    with pytest.raises(ArtifactError, match="does not match"):
        store.register_local(local_h800, profile=resolve_hardware(hardware="nvidia-h20-sxm"))

    # Valid unmanaged local registration does not delete user files on delete_model.
    record = store.register_local(local_h800, name="my-local", profile=resolve_hardware(hardware="nvidia-h800-sxm"))
    assert record.managed is False
    store.delete_model("my-local")
    assert local_h800.exists()


def test_hf_download_records_root_config_head_best_effort(tmp_path):
    main_with_cfg = tmp_path / "main_with_cfg"
    _make_tokenizer_dir(main_with_cfg / "tokenizer")
    (main_with_cfg / "config.json").write_bytes((main_with_cfg / "tokenizer" / "config.json").read_bytes())
    index = {
        "schema": HUB_INDEX_SCHEMA,
        "model": "Qwen4-Test",
        "default_tokenizer_path": "tokenizer",
        "variants": [
            {
                "id": "nvidia-rtx5060ti-nvfp4",
                "target": "nvidia-sm120",
                "hardware": ["nvidia-rtx5060ti"],
                "quantization": "nvfp4",
                "revision": "nvidia-rtx5060ti-nvfp4",
            },
        ],
    }
    (main_with_cfg / "flagmega-hub.json").write_text(json.dumps(index), encoding="utf-8")

    main_without_cfg = tmp_path / "main_without_cfg"
    _make_tokenizer_dir(main_without_cfg / "tokenizer")
    (main_without_cfg / "flagmega-hub.json").write_text(json.dumps(index), encoding="utf-8")

    branch = _make_fake_executable_artifact(
        tmp_path / "branch_nvfp4", target="nvidia-sm120", hardware="nvidia-rtx5060ti", quantization="nvfp4"
    )
    server, base_url, requests = _start_mock_hub_server({
        ("flagos/with-cfg", "main"): _collect_repo_bytes(main_with_cfg),
        ("flagos/with-cfg", "nvidia-rtx5060ti-nvfp4"): _collect_repo_bytes(branch),
        ("flagos/no-cfg", "main"): _collect_repo_bytes(main_without_cfg),
        ("flagos/no-cfg", "nvidia-rtx5060ti-nvfp4"): _collect_repo_bytes(branch),
    })
    try:
        store = ModelStore(tmp_path / "models", strict_full_verify=False)
        client = HuggingFaceHubClient(endpoint=base_url)
        profile = resolve_hardware(hardware="nvidia-rtx5060ti")

        store.pull_model("flagos/with-cfg", profile, client=client)
        assert "HEAD /flagos/with-cfg/resolve/main/config.json" in requests

        # Missing root config.json returns 404 on HEAD and must not break the download.
        rec = store.pull_model("flagos/no-cfg", profile, client=client)
        assert (rec.artifact_dir / "artifact.json").is_file()
        assert "HEAD /flagos/no-cfg/resolve/main/config.json" in requests
    finally:
        server.shutdown()
        server.server_close()
