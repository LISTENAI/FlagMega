# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import sys

import pytest
import torch
from safetensors.torch import save_file

from flagmega import ir
from flagmega.cli import main
from flagmega.codegen.cpp.build import toolchain_available
from flagmega.optimize import artifacts, figures, jobs, task


def test_inference_task_dispatches_without_gpu(harness, monkeypatch):
    run = harness(
        device={"vendor": "espressif", "model": "ESP32-P4"},
        workload={"mode": "inference"},
        metric={"name": "latency_ms", "direction": "lower", "unit": "ms/step"},
    )
    monkeypatch.setattr(jobs.resources, "detect_devices", lambda **_: pytest.fail("Unexpected GPU probe"))
    record = jobs.dispatch(run.work, {"kind": "command", "id": "board", "argv": [sys.executable, "-c", "pass"]})
    report = jobs.wait(run.work, [record["id"]], timeout=60)
    assert report["jobs"][0]["status"] == "succeeded"


def test_inference_comparison_uses_policy_latency(tmp_path, manifest):
    contract = manifest(
        device={"vendor": "espressif", "model": "ESP32-P4"},
        workload={"mode": "inference"},
        metric={"name": "latency_ms", "direction": "lower", "unit": "ms/step"},
    )
    assert task.validate_task(contract) == contract
    metric = contract["metric"]
    baseline = {
        "id": "b", "value": 90.0, "runs_ms": [89.0, 91.0], "runs": [89.0, 91.0],
        "status": "verified", "numerics": "pass", "metric": metric["name"], "unit": metric["unit"],
        "direction": "lower", "boundary": metric["boundary"], "hardware": "ESP32-P4",
    }
    state = {
        "task": "dreamwaq",
        "policy": {"metric": metric["name"], "workload": contract["workload"], **metric},
        "measurements": {"best": baseline, "baseline": baseline},
    }
    snapshot = tmp_path / "state.json"
    snapshot.write_text(json.dumps(state))
    for figure in (figures._history, figures._comparison):
        document = figure(state, snapshot, tmp_path)
        assert document["unit"] == "ms/step"
        assert document["rows"][0]["value"] == 90.0


@pytest.fixture
def cpp_artifact(tmp_path):
    target = "espressif-esp32p4"
    if not toolchain_available(target):
        pytest.skip("ESP32-P4 C++ and bFLT toolchains are unavailable")
    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    tensor = ir.tensor_type("float32", (1, 4))
    x = builder.var("x", tensor, id="x")
    bias = builder.weight("bias", tensor, source="safetensors", key="bias", id="bias")
    shifted = builder.call("math.add", (x, bias), tensor, id="shifted")
    y = builder.call("nn.elu", (shifted,), tensor, id="y")
    builder.function("main", (x,), (y,))
    imported = tmp_path / "imported.py"
    ir.emit_module(builder.build(entry="main"), imported)
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text("{}")
    save_file({"bias": torch.ones(1, 4)}, checkpoint / "model.safetensors")
    artifact = tmp_path / "artifact"
    assert main([
        "compile", "--input", str(imported), "--checkpoint", str(checkpoint), "--target", target,
        "--emit-executable", "--output", str(artifact), "--json",
    ]) == 0
    assert main(["artifact", "verify", str(artifact), "--json"]) == 0
    return artifact


def test_publish_cpp_excludes_flat_binaries(tmp_path, cpp_artifact):
    bundle = tmp_path / "published"
    artifacts.publish(tmp_path, artifact=cpp_artifact, output=bundle)
    assert (bundle / "generated/generated_kernels.cpp").read_bytes() == (
        cpp_artifact / "generated_kernels.cpp"
    ).read_bytes()
    assert artifacts.verify_published(bundle) == []
    for name in ("runner", "runner.bflt", "kernels.o", "kernels.a"):
        (bundle / name).write_bytes(b"bFLT" if name == "runner" else b"not source")
    problems = artifacts.verify_published(bundle)
    assert len(problems) == 4
    assert all("forbidden binary" in problem for problem in problems)


@pytest.mark.parametrize("modified", ["source", "descriptor"])
def test_publish_cpp_rejects_post_build_changes(tmp_path, cpp_artifact, modified, capsys):
    if modified == "source":
        source = cpp_artifact / "generated_kernels.cpp"
        original = source.read_bytes()
        source.write_bytes(bytes([original[0] ^ 1]) + original[1:])
    else:
        manifest = cpp_artifact / "artifact.json"
        document = json.loads(manifest.read_text())
        document["codegen"]["source_sha256"] = "0" * 64
        manifest.write_text(json.dumps(document))

    bundle = tmp_path / "published"
    capsys.readouterr()
    assert main([
        "opt", "artifact", "publish", "--work-dir", str(tmp_path),
        "--artifact", str(cpp_artifact), "--output", str(bundle), "--json",
    ]) != 0
    report = json.loads(capsys.readouterr().out)
    assert "source" in report["error"]["message"]
    assert not bundle.exists()


@pytest.mark.parametrize(
    ("section_name", "expected_error"),
    [("codegen.library", "runner must be in bFLT format"), ("rdata.image", "Rdata image hash does not match")],
)
def test_publish_cpp_rejects_tampered_payload(tmp_path, cpp_artifact, section_name, expected_error, capsys):
    manifest = cpp_artifact / "artifact.json"
    document = json.loads(manifest.read_text())
    section = next(section for section in document["sections"] if section["name"] == section_name)
    payload = cpp_artifact / section["path"]
    original = payload.read_bytes()
    tampered = bytes([original[0] ^ 1]) + original[1:]
    payload.write_bytes(tampered)
    if section_name == "codegen.library":
        # Keep the generic artifact hashes consistent so the backend must reject the runner.
        from flagmega.abi.native.cpu_policy import codegen_content_sha256

        section["sha256"] = hashlib.sha256(tampered).hexdigest()
        document["codegen"]["library_sha256"] = section["sha256"]
        if "codegen_content_sha256" in document["codegen"]:
            document["codegen"]["codegen_content_sha256"] = codegen_content_sha256(document["codegen"])
        manifest.write_text(json.dumps(document))

    capsys.readouterr()
    assert main(["artifact", "verify", str(cpp_artifact), "--json"]) == 50
    verification = json.loads(capsys.readouterr().out)
    assert expected_error in verification["error"]["message"]

    bundle = tmp_path / "published"
    assert main([
        "opt", "artifact", "publish", "--work-dir", str(tmp_path),
        "--artifact", str(cpp_artifact), "--output", str(bundle), "--json",
    ]) != 0
    publication = json.loads(capsys.readouterr().out)
    assert verification["error"]["message"] in publication["error"]["message"]
    assert not bundle.exists()
