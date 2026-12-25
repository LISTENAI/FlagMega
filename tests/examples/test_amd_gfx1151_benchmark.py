# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import json
import runpy
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree

import pytest


EXAMPLE = (Path(__file__).resolve().parents[2] / "examples/04-qwen4-35b-a3b/amd-ryzen-ai-max-395-int4-gs32")


def test_amd_figure_uses_recorded_hardware_and_rocm(tmp_path):
    benchmark = runpy.run_path(str(EXAMPLE / "benchmark/benchmark.py"))
    data = json.loads((EXAMPLE / "figures/benchmark-results.json").read_text())
    data["software"]["rocm_hip"] = "7.3.0-test"
    data["hardware"]["device"] = "AMD test device"
    data["device"] = "cuda:1"
    data["synthetic"] = True
    source = tmp_path / "results.json"
    source.write_text(json.dumps(data))
    output = tmp_path / "comparison.svg"

    benchmark["render_comparison_svg"](source, output)

    figure = ElementTree.parse(output)
    text = " ".join(figure.getroot().itertext())
    assert "AMD test device" in text
    assert "cuda:1" in text
    assert "ROCm 7.3.0-test" in text
    assert "ROCm 7.2" not in text
    metadata = json.loads(figure.findtext("{http://www.w3.org/2000/svg}metadata"))
    assert metadata["synthetic"] is True
    assert "results.json" in metadata["render_command"]


def test_amd_benchmark_requires_common_artifact_checkpoint_provenance():
    checkpoint_of = runpy.run_path(str(EXAMPLE / "benchmark/benchmark.py"))["_bundle_checkpoint"]
    provenance = {"format": "onnx-int4-gs32", "declared_revision": "fixture-revision", "genai_config_sha256": "a" * 64}
    program = {"serve_ir": {"metadata": {"checkpoint_provenance": provenance}}}
    assert checkpoint_of([program, program]) == provenance
    assert checkpoint_of([program, {"serve_ir": {"metadata": {}}}]) is None


def test_amd_benchmark_records_loaded_artifact_and_selected_device(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from flagmega.serving.backend import ArtifactBackend

    benchmark = runpy.run_path(str(EXAMPLE / "benchmark/benchmark.py"))
    manifest = {
        "schema": "flagmega.serve-artifact/v1", "target": "amd-gfx1151", "codegen_backend": "cpp",
        "shared_leading_rdata": {"nbytes": 4096},
        "programs": [
            {"id": f"s{tokens}", "tokens": tokens, "serve_ir": {"metadata": {}}}
            for tokens in (1, 256, 1024, 4096)
        ],
    }
    payload = json.dumps(manifest).encode()
    (tmp_path / "artifact.json").write_bytes(payload)
    fake_device = SimpleNamespace(name="AMD test device", total_memory=2**36, multi_processor_count=36)
    backend = SimpleNamespace(
        model=SimpleNamespace(manifest=manifest), logits=torch.zeros(1), capacity=32768,
        reset=lambda: None, prefill=lambda _: None, sample=lambda: 1, append=lambda _: None, close=lambda: None,
    )
    devices = []
    monkeypatch.setattr(torch.version, "hip", "7.3.0-test")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: fake_device)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: devices.append(str(device)))
    monkeypatch.setattr(ArtifactBackend, "load", lambda path, *, device: backend)

    result = benchmark["_run_benchmark"](tmp_path, device="cuda:1", runs=2, compiled_revision="fixture-revision")

    assert result["artifact_manifest_sha256"] == sha256(payload).hexdigest()
    assert result["programs"] == ["s1", "s256", "s1024", "s4096"]
    assert result["shared_leading_bytes"] == 4096
    assert result["checkpoint"] is None
    assert result["hardware"] == {
        "device": "AMD test device", "target": "amd-gfx1151", "visible_memory_bytes": 2**36,
        "multiprocessor_count": 36,
    }
    assert result["software"]["rocm_hip"] == "7.3.0-test"
    assert devices and set(devices) == {"cuda:1"}

    backend.capacity = 16384
    with pytest.raises(ValueError, match="32768-token context"):
        benchmark["_run_benchmark"](tmp_path, device="cuda:1", runs=2, compiled_revision="fixture-revision")
    backend.capacity = 32768
    manifest["programs"].pop()
    (tmp_path / "artifact.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="fixed-token programs of sizes"):
        benchmark["_run_benchmark"](tmp_path, device="cuda:1", runs=2, compiled_revision="fixture-revision")
