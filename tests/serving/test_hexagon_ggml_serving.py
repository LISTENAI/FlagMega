# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for Hexagon ggml-flagos serve-only export, verification, publishing, and Ollama/OpenAI bridging."""

from __future__ import annotations

import ctypes
import json
import shutil
import subprocess
import sys
import threading
import urllib.error
import urllib.request
import zlib
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from flagmega.errors import ArtifactError
from flagmega.serving.hardware import HardwareProfile
from flagmega.serving.hexagon_ggml import (
    HEXAGON_GGML_BACKEND,
    HEXAGON_GGML_SERVE_SCHEMA,
    HexagonGgmlServerSession,
    export_hexagon_ggml_artifact,
    verify_hexagon_ggml_artifact,
)
from flagmega.serving.hub import verify_artifact_directory
from flagmega.serving.manager import ModelManager, ServeConfig
from flagmega.serving.publish import publish_artifact_to_hub
from flagmega.serving.server import OllamaServer
from flagmega.serving.store import ModelStore


def _valid_part_manifest_lines(
    lib_bytes: bytes,
    *,
    lib_name: str = "libqwen4_35b_ggml.so",
    capacity: int = 33792,
    target: str = "hexagon-v81",
) -> list[str]:
    crc = zlib.crc32(lib_bytes) & 0xFFFFFFFF
    return [
        "flagmega-ggml-manifest 2",
        f"target {target}",
        "artifact 2 deadbeef",
        "kv_layout llama",
        "block_count 1",
        f"capacity {capacity}",
        f"library {crc:08x} {len(lib_bytes)} {lib_name}",
        "rdata 1024",
        "chunk 0 0",
        "chunk 0 512",
        "chunk 512 1024",
        "weight blk.0.attn_norm.weight 0 512 0000abcd",
        "derived 512 16 0",
        "program 0 1 decode-s0",
        "flags -",
        "arg x input 4 -1 -",
        "arg kv state 8 0 paged_attention_kv_cache.seq_lens",
    ]


def _make_fake_unpacked_release(root: Path) -> tuple[Path, Path]:
    runtime_dir = root / "unpacked"
    (runtime_dir / "bin").mkdir(parents=True)
    (runtime_dir / "npu").mkdir(parents=True)
    (runtime_dir / "parts" / "decode-s0" / "assets" / "ggml").mkdir(parents=True)
    (runtime_dir / "licenses").mkdir(parents=True)

    lib_bytes = b"\x7fELFFAKEHEXAGON"
    (runtime_dir / "bin" / "llama-server.exe").write_bytes(b"FAKE-LLAMA-SERVER")
    (runtime_dir / "bin" / "ggml-flagos.dll").write_bytes(b"FAKE-GGML-FLAGOS")
    (runtime_dir / "bin" / "flagmega_rt.dll").write_bytes(b"FAKE-FLAGMEGA-RT")
    (runtime_dir / "bin" / "flagmega_hexagon_host.dll").write_bytes(b"FAKE-HEXAGON-HOST")
    (runtime_dir / "npu" / "libqwen4_35b_ggml.so").write_bytes(lib_bytes)
    (runtime_dir / "npu" / "libhexagon_buffer_runner_skel.so").write_bytes(b"\x7fELFFAKESKEL")
    (runtime_dir / "npu" / "flagmega.cat").write_bytes(b"FAKE-CAT")
    (runtime_dir / "parts" / "decode-s0" / "assets" / "ggml" / "manifest.txt").write_text(
        "\n".join(_valid_part_manifest_lines(lib_bytes)) + "\n",
        encoding="utf-8",
    )
    (runtime_dir / "parts" / "decode-s0" / "assets" / "ggml" / "init.bin").write_bytes(b"\x00" * 16)
    (runtime_dir / "parts" / "decode-s0" / "assets" / "ggml" / "derived.bin").write_bytes(b"\x01" * 16)
    (runtime_dir / "flagmega-test.cer").write_bytes(b"FAKE-CER")
    (runtime_dir / "enable-npu.ps1").write_text("# enable\n", encoding="utf-8")
    (runtime_dir / "licenses" / "FlagMega-LICENSE.txt").write_text("Apache-2.0\n", encoding="utf-8")

    gguf = root / "Qwen4-35B-A3B-Q4_K_M.gguf"
    gguf.write_bytes(b"GGUF" + b"\x00" * 124)

    release_json = {
        "name": "flagos-qwen4-35b-a3b-q4_k_m-x2ee-win-arm64-20261221",
        "model": "Qwen4-35B-A3B",
        "library": "libqwen4_35b_ggml.so",
        "subparts": 1,
        "context": 33792,
        "cpu_tensors": ["^token_embd\\.weight", "^output.*"],
        "versions": {"FlagMega": "kevinzs2048/FlagMega x2ee 1fe9ab6"},
        "gguf": {"file": gguf.name, "bytes": gguf.stat().st_size, "source": "bartowski/Qwen4-35B-A3B-GGUF"},
    }
    (runtime_dir / "release.json").write_text(json.dumps(release_json), encoding="utf-8")
    return runtime_dir, gguf


def test_export_verify_and_dry_run_publish_hexagon_ggml(tmp_path):
    src_runtime, gguf = _make_fake_unpacked_release(tmp_path)
    out_dir = tmp_path / "serve-hexagon"

    exported = export_hexagon_ggml_artifact(
        src_runtime,
        out_dir,
        hardware="qualcomm-x2-elite-extreme",
        quantization="q4_k_m",
        gguf_path=gguf,
        verify=True,
    )
    assert exported.file_count >= 10
    assert exported.rdata_bytes == gguf.stat().st_size

    x2ee = HardwareProfile("qualcomm", "hexagon-v81", "qualcomm-x2-elite-extreme", "v81", "hexagon:0", detected=True)
    manifest = verify_artifact_directory(out_dir, expected_profile=x2ee, strict_full_verify=True)
    assert manifest["schema"] == HEXAGON_GGML_SERVE_SCHEMA
    assert manifest["codegen_backend"] == HEXAGON_GGML_BACKEND

    # Dry-run publish matches FlagRelease/Qwen4-35B-A3B-FlagMega branch layout.
    pub = publish_artifact_to_hub(
        out_dir,
        repo_id="FlagRelease/Qwen4-35B-A3B-FlagMega",
        hardware="qualcomm-x2-elite-extreme",
        quantization="q4_k_m",
        branch="qualcomm-x2-elite-extreme-q4_k_m",
        min_vram_gb=48.0,
        private=False,
        dry_run=True,
    )
    assert pub.dry_run is True
    assert pub.variant_id == "qualcomm-x2-elite-extreme-q4_k_m"
    assert pub.branch == "qualcomm-x2-elite-extreme-q4_k_m"
    assert pub.hardware == "qualcomm-x2-elite-extreme"
    assert pub.target == "hexagon-v81"

    # Simulated Hub pull from flagmega-hub.json -> branch -> full SHA-256 verify -> store register.
    class _FakeHubClient:
        def __init__(self, branch_dir: Path) -> None:
            self._branch_dir = branch_dir
            self._index = json.dumps({
                "schema": "flagmega.hub-index/v1",
                "model": "Qwen4-35B-A3B-FlagMega",
                "variants": [
                    {
                        "id": "qualcomm-x2-elite-extreme-q4_k_m",
                        "hardware": ["qualcomm-x2-elite-extreme"],
                        "target": "hexagon-v81",
                        "quantization": "q4_k_m",
                        "revision": "qualcomm-x2-elite-extreme-q4_k_m",
                        "backend": "hexagon-ggml",
                        "min_vram_gb": 48.0,
                    }
                ],
            }).encode("utf-8")

        def record_download(self, repo_id: str, *, revision: str) -> None:
            assert repo_id == "FlagRelease/Qwen4-35B-A3B-FlagMega"
            assert revision == "main"

        def read_bytes(self, repo_id: str, path: str, *, revision: str) -> bytes:
            assert path == "flagmega-hub.json"
            return self._index

        def download_snapshot(self, repo_id: str, destination: Path, *, revision: str, ignore_patterns=(), progress=None) -> bool:
            return False

        def list_files(self, repo_id: str, *, revision: str, subpath: str = "") -> list[str]:
            return sorted(p.relative_to(self._branch_dir).as_posix() for p in self._branch_dir.rglob("*") if p.is_file())

        def download_file(self, repo_id: str, path: str, destination: Path, *, revision: str, progress=None) -> None:
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes((self._branch_dir / path).read_bytes())

    pull_store = ModelStore(tmp_path / "pull-store")
    pulled = pull_store.pull_model(
        "FlagRelease/Qwen4-35B-A3B-FlagMega",
        x2ee,
        hub="huggingface",
        client=_FakeHubClient(out_dir),
    )
    assert pulled.backend == HEXAGON_GGML_BACKEND
    assert pulled.variant == "qualcomm-x2-elite-extreme-q4_k_m"
    assert pulled.hardware == "qualcomm-x2-elite-extreme"

    # Top-level branch layout matches NVIDIA serve artifacts: only artifact.json + assets/.
    assert sorted(p.name for p in out_dir.iterdir()) == ["artifact.json", "assets"]

    # Tampering a file must fail SHA-256 verification.
    so_path = out_dir / "assets" / "npu" / "libqwen4_35b_ggml.so"
    so_path.write_bytes(b"\x7fELFTAMPERED!!!")
    with pytest.raises(ArtifactError, match="SHA-256 digest mismatch"):
        verify_hexagon_ggml_artifact(out_dir, verify_payloads=True)


def test_ollama_and_openai_bridge_with_hexagon_ggml_session(tmp_path):
    src_runtime, gguf = _make_fake_unpacked_release(tmp_path)
    art_dir = tmp_path / "serve-hexagon"
    export_hexagon_ggml_artifact(
        src_runtime, art_dir, hardware="qualcomm-x2-elite-extreme", quantization="q4_k_m", gguf_path=gguf,
    )
    manifest = verify_hexagon_ggml_artifact(art_dir, verify_payloads=True)

    class _FakeLlamaHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def do_POST(self):  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            if self.path == "/completion":
                if "OVERFLOW" in str(body.get("prompt", "")):
                    msg = json.dumps({"error": {"type": "exceed_context_size_error", "message": "exceeds context"}}).encode()
                    self.send_response(HTTPStatus.BAD_REQUEST)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(msg)))
                    self.end_headers()
                    self.wfile.write(msg)
                    return
                events = [
                    {"content": " Paris", "stop": False},
                    {
                        "content": ".",
                        "stop": True,
                        "stopped_eos": True,
                        "tokens_evaluated": 6,
                        "tokens_predicted": 2,
                        "timings": {"prompt_n": 6, "prompt_ms": 12.0, "predicted_n": 2, "predicted_ms": 70.0},
                    },
                ]
            elif self.path == "/tokenize":
                toks = json.dumps({"tokens": [1, 2, 3, 4, 5]}).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(toks)))
                self.end_headers()
                self.wfile.write(toks)
                return
            else:
                events = [
                    {"choices": [{"index": 0, "delta": {"reasoning_content": "Recall France."}, "finish_reason": None}]},
                    {"choices": [{"index": 0, "delta": {"content": "Paris"}, "finish_reason": None}]},
                    {
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 8, "completion_tokens": 3},
                        "timings": {"prompt_n": 8, "prompt_ms": 15.0, "predicted_n": 3, "predicted_ms": 35.0},
                    },
                ]
            payload = "".join(f"data: {json.dumps(ev)}\n\n" for ev in events) + "data: [DONE]\n\n"
            raw = payload.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    fake_llama = ThreadingHTTPServer(("127.0.0.1", 0), _FakeLlamaHandler)
    fake_url = f"http://127.0.0.1:{fake_llama.server_port}"
    llama_thread = threading.Thread(target=fake_llama.serve_forever, daemon=True)
    llama_thread.start()

    x2ee = HardwareProfile("qualcomm", "hexagon-v81", "qualcomm-x2-elite-extreme", "v81", "hexagon:0", detected=True)
    store = ModelStore(tmp_path / "store")
    store.register_local(art_dir, name="qwen4-x2ee", profile=x2ee)

    def fake_loader(record, config):
        return HexagonGgmlServerSession(record.artifact_dir, manifest, base_url=fake_url)

    manager = ModelManager(store, ServeConfig(hardware=x2ee), backend_loader=fake_loader)
    server = OllamaServer(("127.0.0.1", 0), manager)
    srv_url = f"http://127.0.0.1:{server.server_port}"
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()
    try:
        # 1. /api/generate (non-stream)
        req = urllib.request.Request(
            f"{srv_url}/api/generate",
            data=json.dumps({"model": "qwen4-x2ee", "prompt": "The capital of France is", "stream": False}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            gen_data = json.loads(resp.read().decode("utf-8"))
        assert gen_data["response"] == " Paris."
        assert gen_data["prompt_eval_count"] == 6
        assert gen_data["eval_count"] == 2

        # 2. /v1/chat/completions (non-stream)
        req = urllib.request.Request(
            f"{srv_url}/v1/chat/completions",
            data=json.dumps({"model": "qwen4-x2ee", "messages": [{"role": "user", "content": "Capital of France?"}]}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            chat_data = json.loads(resp.read().decode("utf-8"))
        assert chat_data["choices"][0]["message"]["content"] == "Paris"

        # 3. /v1/messages (Anthropic Messages API with thinking block) + /v1/messages/count_tokens
        req = urllib.request.Request(
            f"{srv_url}/v1/messages",
            data=json.dumps({
                "model": "qwen4-x2ee",
                "max_tokens": 32,
                "messages": [{"role": "user", "content": "Capital of France?"}],
            }).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            anth_data = json.loads(resp.read().decode("utf-8"))
        assert anth_data["type"] == "message"
        assert anth_data["content"][0] == {"type": "thinking", "thinking": "Recall France."}
        assert anth_data["content"][1] == {"type": "text", "text": "Paris"}

        req = urllib.request.Request(
            f"{srv_url}/v1/messages/count_tokens",
            data=json.dumps({
                "model": "qwen4-x2ee",
                "messages": [{"role": "user", "content": "Capital of France?"}],
            }).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            cnt_data = json.loads(resp.read().decode("utf-8"))
        assert cnt_data == {"input_tokens": 5}

        # 4. Context overflow maps to OpenAI context_length_exceeded 400 error
        req = urllib.request.Request(
            f"{srv_url}/v1/completions",
            data=json.dumps({"model": "qwen4-x2ee", "prompt": "OVERFLOW"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req, timeout=10)
        assert exc_info.value.code == 400
        err_body = json.loads(exc_info.value.read().decode("utf-8"))
        assert err_body["error"]["code"] == "context_length_exceeded"
    finally:
        server.shutdown()
        server.server_close()
        manager.close()
        fake_llama.shutdown()
        fake_llama.server_close()


def test_export_hexagon_ggml_is_transactional_and_verifies_gguf_sha256(tmp_path):
    from flagmega.cli import main as cli_main

    src_runtime, gguf = _make_fake_unpacked_release(tmp_path)
    out_dir = tmp_path / "serve-hexagon"

    # Overlapping source and destination paths are rejected before touching anything.
    for bad_dst in (src_runtime, src_runtime / "nested", tmp_path):
        with pytest.raises(ArtifactError, match="overlap"):
            export_hexagon_ggml_artifact(
                src_runtime, bad_dst, hardware="qualcomm-x2-elite-extreme", quantization="q4_k_m", gguf_path=gguf,
            )
    assert (src_runtime / "release.json").is_file()

    # Initial valid export succeeds and agrees across export, artifact verify CLI, and publish --dry-run.
    export_hexagon_ggml_artifact(
        src_runtime, out_dir, hardware="qualcomm-x2-elite-extreme", quantization="q4_k_m", gguf_path=gguf, verify=True,
    )
    sentinel = out_dir / "assets" / "sentinel.txt"
    sentinel.write_text("keep-me", encoding="utf-8")
    original_manifest = (out_dir / "artifact.json").read_text(encoding="utf-8")

    # A mismatched --gguf-sha256 must fail verify=True and leave the existing output directory intact.
    with pytest.raises(ArtifactError, match="SHA-256 digest mismatch"):
        export_hexagon_ggml_artifact(
            src_runtime,
            out_dir,
            hardware="qualcomm-x2-elite-extreme",
            quantization="q4_k_m",
            gguf_path=gguf,
            gguf_sha256="0" * 64,
            verify=True,
        )
    assert sentinel.read_text(encoding="utf-8") == "keep-me"
    assert (out_dir / "artifact.json").read_text(encoding="utf-8") == original_manifest
    assert not list(tmp_path.glob(".serve-hexagon.staging-*"))
    assert not list(tmp_path.glob(".serve-hexagon.backup-*"))
    sentinel.unlink()

    # `flagmega artifact verify` verifies flagmega.hexagon-ggml-serve/v1 with the same verifier.
    assert cli_main(["artifact", "verify", str(out_dir), "--json"]) == 0
    pub = publish_artifact_to_hub(
        out_dir,
        repo_id="FlagRelease/Qwen4-35B-A3B-FlagMega",
        hardware="qualcomm-x2-elite-extreme",
        quantization="q4_k_m",
        dry_run=True,
    )
    assert pub.dry_run is True

    # Tampering a payload file makes `flagmega artifact verify` and `publish --dry-run` fail identically.
    so_path = out_dir / "assets" / "npu" / "libqwen4_35b_ggml.so"
    so_path.write_bytes(b"\x7fELFTAMPERED!!!")
    assert cli_main(["artifact", "verify", str(out_dir), "--json"]) != 0
    with pytest.raises(ArtifactError, match="SHA-256 digest mismatch"):
        publish_artifact_to_hub(
            out_dir,
            repo_id="FlagRelease/Qwen4-35B-A3B-FlagMega",
            hardware="qualcomm-x2-elite-extreme",
            quantization="q4_k_m",
            dry_run=True,
        )


def test_hexagon_ggml_derives_and_validates_context_from_compiled_parts(tmp_path):
    from flagmega.cli import main as cli_main

    src_runtime, gguf = _make_fake_unpacked_release(tmp_path)
    rel_path = src_runtime / "release.json"
    rel_data = json.loads(rel_path.read_text(encoding="utf-8"))

    # 1. Explicit release.json context disagreeing with compiled part manifest (33792) must fail export.
    rel_path.write_text(json.dumps({**rel_data, "context": 2048}), encoding="utf-8")
    with pytest.raises(ArtifactError, match="disagrees with compiled part manifest capacity"):
        export_hexagon_ggml_artifact(
            src_runtime,
            tmp_path / "bad-ctx",
            hardware="qualcomm-x2-elite-extreme",
            quantization="q4_k_m",
            gguf_path=gguf,
        )

    # 2. Omitting context from release.json derives it directly from compiled part manifests.
    rel_no_ctx = {k: v for k, v in rel_data.items() if k != "context"}
    rel_path.write_text(json.dumps(rel_no_ctx), encoding="utf-8")
    out_dir = tmp_path / "derived-ctx"
    export_hexagon_ggml_artifact(
        src_runtime,
        out_dir,
        hardware="qualcomm-x2-elite-extreme",
        quantization="q4_k_m",
        gguf_path=gguf,
    )
    manifest = verify_hexagon_ggml_artifact(out_dir, verify_payloads=True)
    assert manifest["runtime"]["context"] == 33792

    # 3. Serving session rejects any ctx_size override that disagrees with the compiled context.
    with pytest.raises(ArtifactError, match="does not match compiled Hexagon artifact context"):
        HexagonGgmlServerSession(out_dir, manifest, ctx_size=2048, base_url="http://127.0.0.1:1")

    # 4. Tampering runtime.context in artifact.json fails both verify_hexagon_ggml_artifact and CLI verify.
    tampered = json.loads((out_dir / "artifact.json").read_text(encoding="utf-8"))
    tampered["runtime"]["context"] = 2048
    (out_dir / "artifact.json").write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ArtifactError, match="disagrees with compiled part manifest capacity"):
        verify_hexagon_ggml_artifact(out_dir, verify_payloads=True)
    assert cli_main(["artifact", "verify", str(out_dir), "--json"]) != 0

    # 5. Disagreement across subparts fails export.
    lib_bytes = (src_runtime / "npu" / "libqwen4_35b_ggml.so").read_bytes()
    part1 = src_runtime / "parts" / "decode-s1" / "assets" / "ggml"
    part1.mkdir(parents=True)
    (part1 / "manifest.txt").write_text(
        "\n".join(_valid_part_manifest_lines(lib_bytes, capacity=2048)) + "\n", encoding="utf-8",
    )
    (part1 / "init.bin").write_bytes(b"\x00" * 16)
    (part1 / "derived.bin").write_bytes(b"\x01" * 16)
    rel_path.write_text(json.dumps({**rel_no_ctx, "subparts": 2}), encoding="utf-8")
    with pytest.raises(ArtifactError, match="Subpart context capacity mismatch"):
        export_hexagon_ggml_artifact(
            src_runtime,
            tmp_path / "mismatch-parts",
            hardware="qualcomm-x2-elite-extreme",
            quantization="q4_k_m",
            gguf_path=gguf,
        )


@pytest.mark.parametrize(
    "missing_rel",
    [
        "bin/ggml-flagos.dll",
        "bin/flagmega_rt.dll",
        "bin/flagmega_hexagon_host.dll",
        "npu/libhexagon_buffer_runner_skel.so",
        "npu/flagmega.cat",
        "parts/decode-s0/assets/ggml/derived.bin",
        "parts/decode-s0/assets/ggml/init.bin",
    ],
)
def test_hexagon_ggml_rejects_incomplete_bundle(tmp_path, missing_rel):
    from flagmega.cli import main as cli_main
    from flagmega.serving.hexagon_ggml import _canonical_files_digest

    # 1. Removing any required file from the source bundle fails export (both verify=True and verify=False).
    src_runtime, gguf = _make_fake_unpacked_release(tmp_path / "export-case")
    (src_runtime / missing_rel).unlink()
    for verify_flag in (True, False):
        with pytest.raises(ArtifactError, match="missing required"):
            export_hexagon_ggml_artifact(
                src_runtime,
                tmp_path / f"out-{verify_flag}",
                hardware="qualcomm-x2-elite-extreme",
                quantization="q4_k_m",
                gguf_path=gguf,
                verify=verify_flag,
            )

    # 2. Removing the file and rewriting files/semantic hash on an exported bundle still fails verify & CLI verify.
    full_src, full_gguf = _make_fake_unpacked_release(tmp_path / "verify-case")
    exported = tmp_path / "exported"
    export_hexagon_ggml_artifact(
        full_src,
        exported,
        hardware="qualcomm-x2-elite-extreme",
        quantization="q4_k_m",
        gguf_path=full_gguf,
        verify=True,
    )
    asset_rel = f"assets/{missing_rel}"
    (exported / asset_rel).unlink()
    manifest_path = exported / "artifact.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"].pop(asset_rel, None)
    manifest["artifact_semantic_hash"] = _canonical_files_digest(manifest["files"])
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ArtifactError, match="missing required"):
        verify_hexagon_ggml_artifact(exported, verify_payloads=True)
    assert cli_main(["artifact", "verify", str(exported), "--json"]) != 0


def test_hexagon_ggml_rejects_part_manifest_library_mismatch(tmp_path):
    src_runtime, gguf = _make_fake_unpacked_release(tmp_path / "lib-check")
    lib_bytes = (src_runtime / "npu" / "libqwen4_35b_ggml.so").read_bytes()
    manifest_file = src_runtime / "parts" / "decode-s0" / "assets" / "ggml" / "manifest.txt"
    base_lines = _valid_part_manifest_lines(lib_bytes)

    # 1. Wrong library basename fails export.
    manifest_file.write_text(
        "\n".join(_valid_part_manifest_lines(lib_bytes, lib_name="other.so")) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ArtifactError, match="expects library 'other.so'"):
        export_hexagon_ggml_artifact(
            src_runtime,
            tmp_path / "bad-name",
            hardware="qualcomm-x2-elite-extreme",
            quantization="q4_k_m",
            gguf_path=gguf,
        )

    # 2. Wrong library CRC-32 fails verified export.
    bad_crc_lines = [
        f"library deadbeef {len(lib_bytes)} libqwen4_35b_ggml.so" if line.startswith("library ") else line
        for line in base_lines
    ]
    manifest_file.write_text("\n".join(bad_crc_lines) + "\n", encoding="utf-8")
    with pytest.raises(ArtifactError, match="expects library CRC-32 deadbeef"):
        export_hexagon_ggml_artifact(
            src_runtime,
            tmp_path / "bad-crc",
            hardware="qualcomm-x2-elite-extreme",
            quantization="q4_k_m",
            gguf_path=gguf,
            verify=True,
        )

    # 3. Truncated derived.bin or init.bin referenced by manifest.txt fails export.
    bad_derived_lines = [
        "derived 512 32 0" if line.startswith("derived ") else line for line in base_lines
    ]
    manifest_file.write_text("\n".join(bad_derived_lines) + "\n", encoding="utf-8")
    with pytest.raises(ArtifactError, match="exceeds rdata .* or derived\\.bin"):
        export_hexagon_ggml_artifact(
            src_runtime,
            tmp_path / "bad-derived",
            hardware="qualcomm-x2-elite-extreme",
            quantization="q4_k_m",
            gguf_path=gguf,
        )

    bad_init_lines = [
        "arg kv state 32 0 paged_attention_kv_cache.seq_lens" if line.startswith("arg kv ") else line
        for line in base_lines
    ]
    manifest_file.write_text("\n".join(bad_init_lines) + "\n", encoding="utf-8")
    with pytest.raises(ArtifactError, match="exceeds init\\.bin size"):
        export_hexagon_ggml_artifact(
            src_runtime,
            tmp_path / "bad-init",
            hardware="qualcomm-x2-elite-extreme",
            quantization="q4_k_m",
            gguf_path=gguf,
        )

    # 4. --gguf-sha256 without --gguf is rejected.
    manifest_file.write_text("\n".join(base_lines) + "\n", encoding="utf-8")
    with pytest.raises(ArtifactError, match="--gguf-sha256 requires --gguf"):
        export_hexagon_ggml_artifact(
            src_runtime,
            tmp_path / "bad-sha-no-gguf",
            hardware="qualcomm-x2-elite-extreme",
            quantization="q4_k_m",
            gguf_sha256="0" * 64,
        )


@pytest.mark.parametrize(
    ("mutator", "pattern"),
    [
        (lambda lines: [line for line in lines if not line.startswith("target ")], "required manifest record"),
        (lambda lines: [line for line in lines if not line.startswith("artifact ")], "required manifest record"),
        (lambda lines: [line for line in lines if not line.startswith("kv_layout ")], "required manifest record"),
        (lambda lines: [line for line in lines if not line.startswith("block_count ")], "required manifest record"),
        (lambda lines: [line for line in lines if not line.startswith("library ")], "required manifest record"),
        (lambda lines: [line for line in lines if not line.startswith("rdata ")], "required manifest record"),
        (lambda lines: [line for line in lines if not line.startswith("chunk ")], "required manifest record"),
        (
            lambda lines: [
                line for line in lines if not line.startswith(("program ", "flags ", "arg "))
            ],
            "required manifest record",
        ),
        (lambda lines: [line for line in lines if not line.startswith("flags ")], "has no flags record"),
        (lambda lines: ["flagmega-ggml-manifest 3", *lines[1:]], "version-2"),
        (lambda lines: [*lines, "unknown_key 123"], "unknown record"),
        (
            lambda lines: [line.replace("chunk 512 1024", "chunk 520 1024") for line in lines],
            "does not continue",
        ),
        (
            lambda lines: [
                line.replace("weight blk.0.attn_norm.weight 0 512", "weight blk.0.attn_norm.weight 256 512")
                for line in lines
            ],
            "not inside one chunk",
        ),
        (
            lambda lines: [*lines, "weight blk.0.attn_norm.weight 512 64 00001234"],
            "listed twice",
        ),
    ],
)
def test_hexagon_ggml_rejects_native_manifest_contract_violations(tmp_path, mutator, pattern):
    from flagmega.cli import main as cli_main
    from flagmega.io.file_integrity import hash_file
    from flagmega.serving.hexagon_ggml import _canonical_files_digest

    # 1. Rejected on export (both verify=True and verify=False).
    src_runtime, gguf = _make_fake_unpacked_release(tmp_path / "export")
    manifest_file = src_runtime / "parts" / "decode-s0" / "assets" / "ggml" / "manifest.txt"
    base_lines = manifest_file.read_text(encoding="utf-8").splitlines()
    manifest_file.write_text("\n".join(mutator(base_lines)) + "\n", encoding="utf-8")
    for verify_flag in (True, False):
        with pytest.raises(ArtifactError, match=pattern):
            export_hexagon_ggml_artifact(
                src_runtime,
                tmp_path / f"bad-{verify_flag}",
                hardware="qualcomm-x2-elite-extreme",
                quantization="q4_k_m",
                gguf_path=gguf,
                verify=verify_flag,
            )

    # 2. Rejected on verify and public CLI verify even if artifact.json hashes are recomputed.
    good_src, good_gguf = _make_fake_unpacked_release(tmp_path / "verify")
    exported = tmp_path / "exported"
    export_hexagon_ggml_artifact(
        good_src,
        exported,
        hardware="qualcomm-x2-elite-extreme",
        quantization="q4_k_m",
        gguf_path=good_gguf,
        verify=True,
    )
    rel = "assets/parts/decode-s0/assets/ggml/manifest.txt"
    exported_manifest = exported / rel
    exported_manifest.write_text("\n".join(mutator(base_lines)) + "\n", encoding="utf-8")
    art_json = exported / "artifact.json"
    art = json.loads(art_json.read_text(encoding="utf-8"))
    art["files"][rel] = {"nbytes": exported_manifest.stat().st_size, "sha256": hash_file(exported_manifest)}
    art["artifact_semantic_hash"] = _canonical_files_digest(art["files"])
    art_json.write_text(json.dumps(art), encoding="utf-8")

    with pytest.raises(ArtifactError, match=pattern):
        verify_hexagon_ggml_artifact(exported, verify_payloads=True)
    assert cli_main(["artifact", "verify", str(exported), "--json"]) != 0


def _build_native_rt_lib(tmp_path: Path) -> Path | None:
    import os
    from flagmega.runtime import native_rt

    env_lib = os.environ.get("FLAGMEGA_RT_LIBRARY")
    if env_lib and Path(env_lib).is_file():
        return Path(env_lib)
    tmp_path.mkdir(parents=True, exist_ok=True)
    native_dir = Path(native_rt.__file__).with_name("native")
    if sys.platform != "win32" and shutil.which("cc") and shutil.which("bash"):
        out = tmp_path / "libflagmega_rt.so"
        subprocess.run(
            ["bash", str(native_dir / "build.sh"), str(out)],
            check=True,
            capture_output=True,
            text=True,
        )
        return out
    clang_cl = shutil.which("clang-cl") or (
        r"C:\Program Files\LLVM\bin\clang-cl.exe"
        if Path(r"C:\Program Files\LLVM\bin\clang-cl.exe").is_file()
        else None
    )
    if sys.platform == "win32" and clang_cl:
        out = tmp_path / "flagmega_rt.dll"
        proc = subprocess.run(
            [
                clang_cl,
                "/nologo",
                "/O2",
                "/std:c11",
                "/DFMR_BUILDING_DLL",
                "/LD",
                str(native_dir / "flagmega_rt_plan.c"),
                str(native_dir / "flagmega_rt_kv.c"),
                str(native_dir / "flagmega_rt_manifest.c"),
                f"/Fe:{out}",
            ],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and out.is_file():
            return out
    return None


def test_hexagon_ggml_exported_fixture_accepted_by_native_fmr_manifest_open(tmp_path):
    """Positive native contract check: exported fixture part passes fmr_manifest_open + fmr_manifest_check_library."""
    from flagmega.cli import main as cli_main

    lib_path = _build_native_rt_lib(tmp_path / "rt-build")
    if lib_path is None:
        pytest.skip("no host C compiler available to build flagmega_rt")

    src_runtime, gguf = _make_fake_unpacked_release(tmp_path / "src")
    exported = tmp_path / "exported"
    export_hexagon_ggml_artifact(
        src_runtime,
        exported,
        hardware="qualcomm-x2-elite-extreme",
        quantization="q4_k_m",
        gguf_path=gguf,
        verify=True,
    )
    assert cli_main(["artifact", "verify", str(exported), "--json"]) == 0

    try:
        rt = ctypes.CDLL(str(lib_path))
    except OSError as error:
        if sys.platform == "win32":
            pytest.skip(f"host flagmega_rt.dll architecture does not match Python interpreter: {error}")
        raise
    rt.fmr_manifest_open.restype = ctypes.c_void_p
    rt.fmr_manifest_open.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
    rt.fmr_manifest_check_library.restype = ctypes.c_int
    rt.fmr_manifest_check_library.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
    rt.fmr_manifest_close.argtypes = [ctypes.c_void_p]

    err = ctypes.create_string_buffer(512)
    part_ggml_dir = exported / "assets" / "parts" / "decode-s0" / "assets" / "ggml"
    manifest_ptr = rt.fmr_manifest_open(str(part_ggml_dir).encode("utf-8"), err, len(err))
    assert manifest_ptr, f"native fmr_manifest_open rejected exported fixture: {err.value.decode()}"
    try:
        dsp_lib = exported / "assets" / "npu" / "libqwen4_35b_ggml.so"
        rc = rt.fmr_manifest_check_library(manifest_ptr, str(dsp_lib).encode("utf-8"), err, len(err))
        assert rc == 0, f"native fmr_manifest_check_library rejected exported fixture: {err.value.decode()}"
    finally:
        rt.fmr_manifest_close(manifest_ptr)


def test_v81_flagmega_serve_cli_smoke_check(monkeypatch, tmp_path):
    """Launch an exported v81 bundle through `flagmega serve` (`run_serve_command`) and serve one request."""
    from flagmega import cli
    from flagmega.serving import server as serve_mod

    src_runtime, gguf = _make_fake_unpacked_release(tmp_path)
    exported = tmp_path / "serve-qwen4-x2ee"
    export_hexagon_ggml_artifact(
        src_runtime,
        exported,
        hardware="qualcomm-x2-elite-extreme",
        quantization="q4_k_m",
        gguf_path=gguf,
        verify=True,
    )
    manifest = verify_hexagon_ggml_artifact(exported, verify_payloads=True)

    class _FakeLlamaHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def do_POST(self):  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            events = [
                {"choices": [{"index": 0, "delta": {"content": "Paris"}, "finish_reason": None}]},
                {
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 1},
                    "timings": {"prompt_n": 5, "prompt_ms": 10.0, "predicted_n": 1, "predicted_ms": 20.0},
                },
            ]
            raw = ("".join(f"data: {json.dumps(ev)}\n\n" for ev in events) + "data: [DONE]\n\n").encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    fake_llama = ThreadingHTTPServer(("127.0.0.1", 0), _FakeLlamaHandler)
    fake_url = f"http://127.0.0.1:{fake_llama.server_port}"
    threading.Thread(target=fake_llama.serve_forever, daemon=True).start()

    ready = threading.Event()
    server_box: list[OllamaServer] = []
    real_ollama_server = serve_mod.OllamaServer

    class _CapturingOllamaServer(real_ollama_server):
        def __init__(self, server_address, manager, default_model=None):
            super().__init__(server_address, manager, default_model=default_model)
            server_box.append(self)

        def serve_forever(self, poll_interval=0.5):
            ready.set()
            super().serve_forever(poll_interval=0.05)

    monkeypatch.setattr(serve_mod, "OllamaServer", _CapturingOllamaServer)

    smoke_models = tmp_path / "smoke-models"
    loaded_dirs: list[Path] = []
    args = cli._parser().parse_args([
        "serve",
        str(exported),
        "--name",
        "qwen4-x2ee",
        "--models-dir",
        str(smoke_models),
        "--hardware",
        "qualcomm-x2-elite-extreme",
        "--host",
        "127.0.0.1",
        "--port",
        "0",
    ])
    rc_box: list[int] = []

    def _backend_loader(rec, _c):
        loaded_dirs.append(rec.artifact_dir.resolve())
        return HexagonGgmlServerSession(rec.artifact_dir, manifest, base_url=fake_url)

    def _run():
        rc_box.append(
            serve_mod.run_serve_command(
                args,
                manager_factory=lambda st, cfg: ModelManager(st, cfg, backend_loader=_backend_loader),
            )
        )

    srv_thread = threading.Thread(target=_run, daemon=True)
    srv_thread.start()
    try:
        assert ready.wait(timeout=10.0), "flagmega serve did not start listening"
        srv_port = server_box[0].server_port
        req = urllib.request.Request(
            f"http://127.0.0.1:{srv_port}/v1/chat/completions",
            data=json.dumps({
                "model": "qwen4-x2ee",
                "messages": [{"role": "user", "content": "The capital of France is"}],
                "max_tokens": 16,
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        assert body["choices"][0]["message"]["content"] == "Paris"
    finally:
        if server_box:
            server_box[0].shutdown()
        srv_thread.join(timeout=10.0)
        fake_llama.shutdown()
        fake_llama.server_close()

    assert rc_box == [0]
    assert loaded_dirs == [exported.resolve()]


def test_cli_artifact_export_serve_preserves_identity_and_schema(tmp_path, capsys):
    """`flagmega artifact export-serve` exports Hexagon bundles, reports both schemas, and preserves model identity."""
    from flagmega.cli import main as cli_main

    src_runtime, _ = _make_fake_unpacked_release(tmp_path / "minicpm5")
    minicpm_gguf = tmp_path / "MiniCPM5-Q4_K_M.gguf"
    minicpm_gguf.write_bytes(b"GGUF" + b"\x02" * 124)
    rel_path = src_runtime / "release.json"
    rel_data = json.loads(rel_path.read_text(encoding="utf-8"))
    rel_data["model"] = "MiniCPM5-15B-A2B"
    rel_data["gguf"] = {
        "file": minicpm_gguf.name,
        "bytes": minicpm_gguf.stat().st_size,
        "source": "ModelScope: openbmb/MiniCPM5-15B-A2B-GGUF",
    }
    rel_data.pop("model_family", None)
    rel_data.pop("parameter_size", None)
    rel_path.write_text(json.dumps(rel_data), encoding="utf-8")

    out_dir = tmp_path / "serve-minicpm5"
    rc = cli_main([
        "artifact",
        "export-serve",
        str(src_runtime),
        "--output",
        str(out_dir),
        "--hardware",
        "qualcomm-x2-elite-extreme",
        "--quantization",
        "q4_k_m",
        "--gguf",
        str(minicpm_gguf),
        "--json",
    ])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["schema"] == "flagmega.cli/v1"
    assert payload["command"] == "artifact.export-serve"
    assert payload["artifact_schema"] == HEXAGON_GGML_SERVE_SCHEMA

    manifest = verify_hexagon_ggml_artifact(out_dir, verify_payloads=True)
    assert manifest["metadata"]["model"] == "MiniCPM5-15B-A2B"
    assert "model_family" not in manifest["metadata"]
    assert "parameter_size" not in manifest["metadata"]
    assert manifest["runtime"]["gguf"]["source"] == "ModelScope: openbmb/MiniCPM5-15B-A2B-GGUF"


def test_cli_hexagon_export_rejects_cpp_prefill_artifacts(tmp_path, capsys):
    from flagmega.cli import main as cli_main

    src_runtime, _ = _make_fake_unpacked_release(tmp_path / "runtime")
    output = tmp_path / "serve"
    rc = cli_main([
        "artifact", "export-serve", str(src_runtime), "--output", str(output),
        "--prefill-artifact", str(tmp_path / "compiled-prefill"), "--json",
    ])

    assert rc == 50
    payload = json.loads(capsys.readouterr().out)
    assert "--prefill-artifact requires a compiled C++ artifact" in payload["error"]["message"]
    assert not output.exists()


_UNSET = object()


@pytest.mark.parametrize(
    ("declared", "requested", "expected"),
    [
        (_UNSET, None, "q4_k_m"),
        (None, None, "q4_k_m"),
        (_UNSET, "q8_0", "q8_0"),
        ("q8_0", None, "q8_0"),
        ("q8_0", "Q8_0", "q8_0"),
        ("q8_0", "q8-0", "q8_0"),
        (" Q4_K_M ", " q4-k-m ", "Q4_K_M"),
    ],
)
def test_hexagon_ggml_quantization_resolution(tmp_path, capsys, declared, requested, expected):
    from flagmega.cli import main as cli_main

    src_runtime, gguf = _make_fake_unpacked_release(tmp_path / "src")
    rel_path = src_runtime / "release.json"
    rel_data = json.loads(rel_path.read_text(encoding="utf-8"))
    if declared is not _UNSET:
        rel_data["quantization"] = declared
        rel_path.write_text(json.dumps(rel_data), encoding="utf-8")

    out_dir = tmp_path / "out"
    argv = ["artifact", "export-serve", str(src_runtime), "--output", str(out_dir), "--gguf", str(gguf), "--json"]
    if requested is not None:
        argv.extend(["--quantization", requested])
    assert cli_main(argv) == 0
    _ = capsys.readouterr()
    manifest = verify_hexagon_ggml_artifact(out_dir, verify_payloads=True)
    assert manifest["metadata"]["quantization"] == expected


@pytest.mark.parametrize(
    ("declared", "requested", "pattern"),
    [
        ("q8_0", "q4_k_m", "disagrees with release.json quantization"),
        ("", None, "release.json quantization must be a non-empty string"),
        ("   ", None, "release.json quantization must be a non-empty string"),
        ("---", None, "release.json quantization must contain an alphanumeric token"),
        (False, None, "release.json quantization must be a non-empty string"),
        (0, None, "release.json quantization must be a non-empty string"),
        ([], None, "release.json quantization must be a non-empty string"),
        (["q8_0"], None, "release.json quantization must be a non-empty string"),
        ({}, None, "release.json quantization must be a non-empty string"),
        (_UNSET, "", "quantization must be a non-empty string"),
        (_UNSET, "   ", "quantization must be a non-empty string"),
        ("q8_0", "", "quantization must be a non-empty string"),
        (_UNSET, "---", "quantization must contain an alphanumeric token"),
        (_UNSET, "___", "quantization must contain an alphanumeric token"),
        (_UNSET, False, "quantization must be a non-empty string"),
        (_UNSET, ["q8_0"], "quantization must be a non-empty string"),
    ],
)
def test_hexagon_ggml_quantization_validation_errors(tmp_path, capsys, declared, requested, pattern):
    from flagmega.cli import main as cli_main

    src_runtime, gguf = _make_fake_unpacked_release(tmp_path / "src")
    rel_path = src_runtime / "release.json"
    rel_data = json.loads(rel_path.read_text(encoding="utf-8"))
    if declared is not _UNSET:
        rel_data["quantization"] = declared
        rel_path.write_text(json.dumps(rel_data), encoding="utf-8")

    out_dir = tmp_path / "out"
    if isinstance(requested, str) or requested is None:
        argv = ["artifact", "export-serve", str(src_runtime), "--output", str(out_dir), "--gguf", str(gguf), "--json"]
        if requested is not None:
            argv.append(f"--quantization={requested}")
        assert cli_main(argv) != 0
        payload = json.loads(capsys.readouterr().out)
        assert pattern in payload["error"]["message"]
    else:
        with pytest.raises(ArtifactError, match=pattern):
            export_hexagon_ggml_artifact(
                src_runtime,
                out_dir,
                hardware="qualcomm-x2-elite-extreme",
                quantization=requested,
                gguf_path=gguf,
            )


def test_hexagon_publish_checks_artifact_quantization(tmp_path, capsys):
    from flagmega.cli import main as cli_main

    source, gguf = _make_fake_unpacked_release(tmp_path)
    artifact = tmp_path / "serve"
    export_hexagon_ggml_artifact(
        source, artifact, hardware="qualcomm-x2-elite-extreme", quantization="q8_0", gguf_path=gguf,
    )
    args = [
        "artifact", "publish", str(artifact), "--repo", "FlagRelease/Fixture",
        "--hardware", "qualcomm-x2-elite-extreme", "--dry-run", "--json",
    ]
    assert cli_main([*args, "--quantization", "q4_k_m"]) != 0
    assert "does not match" in json.loads(capsys.readouterr().out)["error"]["message"]
    assert cli_main([
        *args, "--quantization", "q8_0", "--prefill-artifact", str(tmp_path / "compiled-prefill"),
    ]) == 50
    assert "--prefill-artifact requires a compiled C++ artifact" in json.loads(capsys.readouterr().out)["error"]["message"]
    assert cli_main([*args, "--quantization", "Q8-0"]) == 0
    assert json.loads(capsys.readouterr().out)["branch"] == "qualcomm-x2-elite-extreme-q8-0"


def test_hexagon_ggml_rejects_whole_bundle_provider_incompatibilities(tmp_path):
    """Reject kv_layout != llama, target mismatch vs bundle/parts, and block_count mismatch across subparts."""
    from flagmega.cli import main as cli_main
    from flagmega.io.file_integrity import hash_file
    from flagmega.serving.hexagon_ggml import _canonical_files_digest
    from flagmega.serving.serve_export import export_serve_artifact

    # 1. kv_layout != llama rejected on export and verify.
    src_paged, gguf_paged = _make_fake_unpacked_release(tmp_path / "paged")
    m_paged = src_paged / "parts" / "decode-s0" / "assets" / "ggml" / "manifest.txt"
    m_paged.write_text(m_paged.read_text(encoding="utf-8").replace("kv_layout llama", "kv_layout paged"), encoding="utf-8")
    with pytest.raises(ArtifactError, match="unsupported kv_layout 'paged'"):
        export_serve_artifact(src_paged, tmp_path / "out-paged", gguf_path=gguf_paged)

    # 2. Part target disagreeing with bundle target rejected on export.
    src_tgt, gguf_tgt = _make_fake_unpacked_release(tmp_path / "bad-target")
    m_tgt = src_tgt / "parts" / "decode-s0" / "assets" / "ggml" / "manifest.txt"
    m_tgt.write_text(m_tgt.read_text(encoding="utf-8").replace("target hexagon-v81", "target hexagon-v73"), encoding="utf-8")
    with pytest.raises(ArtifactError, match="disagrees with bundle target 'hexagon-v81'"):
        export_serve_artifact(src_tgt, tmp_path / "out-target", gguf_path=gguf_tgt)

    # 3. Subpart block_count mismatch across decode-s0 / decode-s1 rejected on export and verify.
    src_bc, gguf_bc = _make_fake_unpacked_release(tmp_path / "bad-blocks")
    lib_bytes = (src_bc / "npu" / "libqwen4_35b_ggml.so").read_bytes()
    part1 = src_bc / "parts" / "decode-s1" / "assets" / "ggml"
    part1.mkdir(parents=True)
    lines_p1 = [
        "block_count 2" if line.startswith("block_count ") else line
        for line in _valid_part_manifest_lines(lib_bytes)
    ]
    (part1 / "manifest.txt").write_text("\n".join(lines_p1) + "\n", encoding="utf-8")
    (part1 / "init.bin").write_bytes(b"\x00" * 16)
    (part1 / "derived.bin").write_bytes(b"\x01" * 16)
    rel_path = src_bc / "release.json"
    rel = json.loads(rel_path.read_text(encoding="utf-8"))
    rel["subparts"] = 2
    rel_path.write_text(json.dumps(rel), encoding="utf-8")
    with pytest.raises(ArtifactError, match="Subpart block_count mismatch"):
        export_serve_artifact(src_bc, tmp_path / "out-bc", gguf_path=gguf_bc)

    # 4. Mutating kv_layout or block_count in an exported bundle (with recomputed hashes) still fails verify & CLI.
    (part1 / "manifest.txt").write_text("\n".join(_valid_part_manifest_lines(lib_bytes)) + "\n", encoding="utf-8")
    exported = tmp_path / "good-2part"
    export_serve_artifact(src_bc, exported, gguf_path=gguf_bc)
    for rel_sub, old, new, pattern in (
        ("assets/parts/decode-s0/assets/ggml/manifest.txt", "kv_layout llama", "kv_layout paged", "unsupported kv_layout"),
        ("assets/parts/decode-s1/assets/ggml/manifest.txt", "block_count 1", "block_count 2", "Subpart block_count mismatch"),
        ("assets/parts/decode-s1/assets/ggml/manifest.txt", "target hexagon-v81", "target hexagon-v73", "disagrees with bundle target"),
    ):
        copy_dir = tmp_path / f"mut-{new.replace(' ', '_')}"
        shutil.copytree(exported, copy_dir)
        mf = copy_dir / rel_sub
        mf.write_text(mf.read_text(encoding="utf-8").replace(old, new), encoding="utf-8")
        art_json = copy_dir / "artifact.json"
        art = json.loads(art_json.read_text(encoding="utf-8"))
        art["files"][rel_sub] = {"nbytes": mf.stat().st_size, "sha256": hash_file(mf)}
        art["artifact_semantic_hash"] = _canonical_files_digest(art["files"])
        art_json.write_text(json.dumps(art), encoding="utf-8")
        with pytest.raises(ArtifactError, match=pattern):
            verify_hexagon_ggml_artifact(copy_dir, verify_payloads=True)
        assert cli_main(["artifact", "verify", str(copy_dir), "--json"]) != 0
