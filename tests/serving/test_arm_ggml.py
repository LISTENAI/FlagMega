# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
import hashlib
import json
import socket
import sys
import textwrap
from pathlib import Path
import pytest
from flagmega.__main__ import main
from flagmega.errors import ArtifactError
from flagmega.serving.arm_ggml import render_arm_ggml, verify_arm_ggml
from flagmega.serving.arm_ggml.session import ArmGgmlSession
from flagmega.serving.hardware import resolve_hardware
from flagmega.serving.manager import ModelManager, ServeConfig
from flagmega.serving.store import ModelStore

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="ARM ggml serving uses Linux file permissions")

ROWS = [1, 512, 128, 32, 8]
PROGS = ["libflagmega_generated.so", *(f"buckets/prefill{r}/libflagmega_generated.so" for r in ROWS[1:])]


def _write(path: Path, data: bytes) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return {"nbytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


@pytest.fixture
def bundle(tmp_path: Path):
    base = tmp_path.resolve()
    root, gguf, state = base / "bundle", base / "model.gguf", base / "state"
    state.mkdir(mode=0o700)
    gguf_meta = _write(gguf, b"GGUF\x03\x00\x00\x00tiny-q4_0")
    files = {
        "assets/rdata.bin": _write(root / "assets/rdata.bin", b"\x01\x02\x03\x04rdata"),
    }
    for rel in PROGS:
        files[rel] = _write(root / rel, f"ELF-{rel}".encode())
    native_files = {rel: files[rel] for rel in (PROGS[0], "assets/rdata.bin")}
    native = {
        "schema": "flagmega.serve-artifact/v1",
        "status": "executable",
        "target": "cpu-aarch64",
        "codegen_backend": "cpp",
        "codegen": {"library": PROGS[0], "library_sha256": files[PROGS[0]]["sha256"]},
        "shared_readonly": {"dense_image": "assets/rdata.bin", **files["assets/rdata.bin"]},
        "files": native_files,
        "serve_ir": {"entry": "main", "semantic_hash": "a" * 64},
        "serve_plan": {},
    }
    files["artifact.json"] = _write(root / "artifact.json", json.dumps(native).encode())
    share_in = f"FMSHARE 1\nrdata @ROOT@/assets/rdata.bin {files['assets/rdata.bin']['nbytes']}\ngguf @GGUF@ {gguf_meta['nbytes']}\n"
    manifest_in = (
        "\n".join(
            [
                "flagmega-ggml-cpu-manifest 2",
                "policy cpu-worker/v1 8",
                "kv_layout llama",
                "capacity 2048",
                f"rdata {files['assets/rdata.bin']['nbytes']} {files['assets/rdata.bin']['sha256']}",
                "share_map @STATE@/share.map",
                *(
                    f"program {i} {r} 1 @ROOT@/{p} {files[p]['sha256']}"
                    for i, (r, p) in enumerate(zip(ROWS, PROGS, strict=True))
                ),
            ]
        )
        + "\n"
    )
    files["assets/arm/share.map.in"] = _write(root / "assets/arm/share.map.in", share_in.encode())
    files["assets/arm/ggml-cpu.manifest.in"] = _write(root / "assets/arm/ggml-cpu.manifest.in", manifest_in.encode())
    doc = {
        "schema": "flagmega.arm-ggml/v1",
        "hardware": "armv9-cix-p1",
        "target": "cpu-aarch64",
        "context": 2048,
        "workers": 8,
        "rows": ROWS,
        "quantization": "q4_0",
        "files": files,
        "gguf": gguf_meta,
    }
    pin = _write(root / "arm-ggml.json", json.dumps(doc, sort_keys=True).encode())["sha256"]
    return root, gguf, state, pin


def test_verify_and_render_ok(bundle):
    root, gguf, state, pin = bundle
    manifest = verify_arm_ggml(root, gguf, pin)
    assert manifest["schema"] == "flagmega.arm-ggml/v1" and manifest["rows"] == ROWS and len(manifest["files"]) == 9
    render_arm_ggml(root, gguf, state, manifest)
    share = (state / "share.map").read_text().splitlines()
    assert share[:3] == [
        "FMSHARE 1",
        f"rdata {root}/assets/rdata.bin {manifest['files']['assets/rdata.bin']['nbytes']}",
        f"gguf {gguf} {manifest['gguf']['nbytes']}",
    ]
    lines = (state / "ggml-cpu.manifest").read_text().splitlines()
    assert lines[5] == f"share_map {state}/share.map"
    assert lines[6:] == [
        f"program {i} {r} 1 {root}/{p} {manifest['files'][p]['sha256']}"
        for i, (r, p) in enumerate(zip(ROWS, PROGS, strict=True))
    ]
    assert all(tok not in "\n".join(share + lines) for tok in ("@ROOT@", "@GGUF@", "@STATE@"))


def test_truncated_file(bundle):
    root, gguf, _, pin = bundle
    (root / "assets/rdata.bin").write_bytes(b"\x01")
    with pytest.raises(ArtifactError):
        verify_arm_ggml(root, gguf, pin)


def test_swapped_gguf(bundle):
    root, gguf, _, pin = bundle
    other = gguf.with_name("other.gguf")
    other.write_bytes(b"GGUF\x03\x00\x00\x00other-q4")
    with pytest.raises(ArtifactError):
        verify_arm_ggml(root, other, pin)


def test_wrong_pin(bundle):
    root, gguf, _, pin = bundle
    with pytest.raises(ArtifactError):
        verify_arm_ggml(root, gguf, ("0" if pin[0] != "0" else "1") + pin[1:])


def test_path_escape(bundle):
    root, gguf, _, pin = bundle
    outside, target = root.parent / "escape.bin", root / "assets/rdata.bin"
    outside.write_bytes(target.read_bytes())
    target.unlink()
    target.symlink_to(outside)
    with pytest.raises(ArtifactError):
        verify_arm_ggml(root, gguf, pin)
    doc = json.loads((root / "arm-ggml.json").read_text())
    doc["files"]["../escape.bin"] = doc["files"].pop("assets/rdata.bin")
    pin2 = _write(root / "arm-ggml.json", json.dumps(doc).encode())["sha256"]
    with pytest.raises(ArtifactError):
        verify_arm_ggml(root, gguf, pin2)


def _configure_arm(bundle, monkeypatch):
    root, gguf, _, pin = bundle
    monkeypatch.setenv("FLAGMEGA_ARM_GGUF", str(gguf))
    monkeypatch.setenv("FLAGMEGA_ARM_MANIFEST_SHA256", pin)
    for name in ("FLAGMEGA_ARM_SERVER", "GGML_BACKEND_PATH", "FLAGMEGA_RT_LIBRARY"):
        monkeypatch.setenv(name, str(root / PROGS[0]))


def test_cli_verifies_arm_provider_files(bundle, monkeypatch, capsys):
    root, _, _, _ = bundle
    _configure_arm(bundle, monkeypatch)
    args = ["artifact", "verify", str(root), "--json"]
    assert main(args) == 0
    reply = json.loads(capsys.readouterr().out)
    assert reply["ok"] and reply["provider_manifest"]["rows"] == ROWS
    (root / PROGS[1]).unlink()
    assert main(args) == 50
    assert PROGS[1] in json.loads(capsys.readouterr().out)["error"]["message"]


def test_arm_session_context_may_fit_within_compiled_capacity(bundle, monkeypatch):
    root, _, _, _ = bundle
    _configure_arm(bundle, monkeypatch)
    monkeypatch.setattr(ArmGgmlSession, "_start_process", lambda *args, **kwargs: None)
    session = ArmGgmlSession(root, ctx_size=1024)
    try:
        assert session.capacity == session.engine_view.capacity == 1024
    finally:
        session.close()
    with pytest.raises(ArtifactError, match="2048"):
        ArmGgmlSession(root, ctx_size=2049)


def test_busy_serving_port_does_not_start_arm_provider(bundle, tmp_path, monkeypatch):
    root, _, _, _ = bundle
    _configure_arm(bundle, monkeypatch)
    launches = []
    monkeypatch.setattr(ArmGgmlSession, "_start_process", lambda self, **kwargs: launches.append(self))
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        assert main([
            "serve", str(root), "--hardware", "cix-p1", "--port", str(listener.getsockname()[1]),
            "--models-dir", str(tmp_path / "store"), "--json",
        ]) == 1
    assert not launches


def test_configured_local_arm_serve(bundle, tmp_path, monkeypatch, capsys):
    root, _, _, pin = bundle
    _configure_arm(bundle, monkeypatch)
    args = ["serve", str(root), "--name", "test-arm", "--hardware", "cix-p1", "--device", "cpu",
            "--models-dir", str(tmp_path / "store"), "--pull-only", "--json"]
    monkeypatch.delenv("FLAGMEGA_ARM_MANIFEST_SHA256")
    assert main(args) == 50
    assert "FLAGMEGA_ARM_MANIFEST_SHA256" in json.loads(capsys.readouterr().out)["error"]["message"]
    monkeypatch.setenv("FLAGMEGA_ARM_MANIFEST_SHA256", pin)
    assert main(args) == 0
    registered = json.loads(capsys.readouterr().out)["model"]
    assert (registered["backend"], registered["digest"], registered["quantization"]) == (
        "arm-ggml", f"sha256:{pin}", "q4_0",
    )

    server = tmp_path / "llama-server"
    server.write_text(f"#!{sys.executable}\n" + textwrap.dedent('''\
        import json
        import os
        import sys
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from pathlib import Path

        assert sys.argv[sys.argv.index("-c") + 1] == "1024"
        for key in ("FLAGOS_CPU_AARCH64_FM_MANIFEST", "FLAGOS_CPU_AARCH64_SHARE_MAP"):
            assert Path(os.environ[key]).stat().st_mode & 0o777 == 0o600

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                assert self.path == "/health"
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"status":"ok"}')

            def do_POST(self):
                assert self.path == "/completion"
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                assert payload["prompt"] == "Hello"
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'data: {"content":"Fixture reply","stop":true,"tokens_predicted":1}\\n\\n')

        port = int(sys.argv[sys.argv.index("--port") + 1])
        ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
        '''), encoding="utf-8")
    server.chmod(0o700)
    monkeypatch.setenv("FLAGMEGA_ARM_SERVER", str(server))
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
    monkeypatch.setenv("no_proxy", "")
    manager = ModelManager(ModelStore(tmp_path / "store"), ServeConfig(
        hardware=resolve_hardware(hardware="cix-p1"), ctx_size=1024,
    ))
    try:
        loaded, _ = manager.ensure_loaded("test-arm")
        state = loaded.backend._state_path
        process = loaded.backend._proc
        result = manager.generate("test-arm", "Hello")
        assert result.text == "Fixture reply"
        assert manager.show_model("test-arm")["model_info"]["flagmega.context_length"] == 1024
    finally:
        manager.close()
    assert process.poll() is not None and not state.exists()
