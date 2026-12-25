# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""The int8 activation mode in the manifest must agree with the build command.

A rebuilt or tampered Artifact cannot relabel a BF16 build as dynamic int8 (or
vice versa): the cpu_execution.activation_quantization field and the
-DFTT_CPU_INT8_ACTIVATIONS macro in build_provenance.argv are checked together.
"""

import json
import platform

import pytest

from flagmega.abi.native.cpu_policy import codegen_content_sha256
from flagmega.artifacts import load_artifact
from flagmega.codegen.cpp import toolchain_available
from flagmega.errors import ArtifactError
from tests.codegen.cpp.test_cpu_artifact_runtime import _add_module, _compile, _write


TARGET = "cpu-aarch64"
INT8_FLAG = "-DFTT_CPU_INT8_ACTIVATIONS"
pytestmark = pytest.mark.skipif(
    platform.machine().lower() not in {"arm64", "aarch64"}
    or not toolchain_available(TARGET),
    reason="An AArch64 CPU C++ toolchain is required",
)


def _codegen(artifact):
    return json.loads((artifact / "artifact.json").read_text("utf-8"))["codegen"]


def _rehash_and_save(artifact, manifest):
    manifest["codegen"]["codegen_content_sha256"] = codegen_content_sha256(manifest["codegen"])
    (artifact / "artifact.json").write_text(json.dumps(manifest), encoding="utf-8")


def _manifest(artifact):
    return json.loads((artifact / "artifact.json").read_text("utf-8"))


def test_default_bf16_build_has_no_int8_activation_mode(tmp_path):
    artifact = _write(_compile(_add_module()), tmp_path / "bf16")
    codegen = _codegen(artifact)
    assert "activation_quantization" not in codegen["cpu_execution"]
    assert INT8_FLAG not in codegen["build_provenance"]["argv"]
    load_artifact(artifact)


def test_int8_build_records_mode_and_macro_and_loads(tmp_path, monkeypatch):
    monkeypatch.setenv("FLAGMEGA_CPU_INT8_ACTIVATIONS", "1")
    artifact = _write(_compile(_add_module()), tmp_path / "int8")
    codegen = _codegen(artifact)
    assert codegen["cpu_execution"]["activation_quantization"] == "dynamic_int8"
    assert INT8_FLAG in codegen["build_provenance"]["argv"]
    load_artifact(artifact)


def test_unsupported_activation_mode_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setenv("FLAGMEGA_CPU_INT8_ACTIVATIONS", "1")
    artifact = _write(_compile(_add_module()), tmp_path / "int8")
    manifest = _manifest(artifact)
    manifest["codegen"]["cpu_execution"]["activation_quantization"] = "static_int8"
    _rehash_and_save(artifact, manifest)
    with pytest.raises(ArtifactError, match="unsupported activation quantization"):
        load_artifact(artifact)


def test_int8_mode_without_build_macro_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setenv("FLAGMEGA_CPU_INT8_ACTIVATIONS", "1")
    artifact = _write(_compile(_add_module()), tmp_path / "int8")
    manifest = _manifest(artifact)
    argv = manifest["codegen"]["build_provenance"]["argv"]
    manifest["codegen"]["build_provenance"]["argv"] = [a for a in argv if a != INT8_FLAG]
    _rehash_and_save(artifact, manifest)
    with pytest.raises(ArtifactError, match="activation quantization is inconsistent"):
        load_artifact(artifact)


def test_build_macro_without_int8_mode_is_rejected(tmp_path):
    artifact = _write(_compile(_add_module()), tmp_path / "bf16")
    manifest = _manifest(artifact)
    manifest["codegen"]["build_provenance"]["argv"].append(INT8_FLAG)
    _rehash_and_save(artifact, manifest)
    with pytest.raises(ArtifactError, match="activation quantization is inconsistent"):
        load_artifact(artifact)


def test_restoring_consistent_contract_loads_again(tmp_path, monkeypatch):
    monkeypatch.setenv("FLAGMEGA_CPU_INT8_ACTIVATIONS", "1")
    artifact = _write(_compile(_add_module()), tmp_path / "int8")
    manifest = _manifest(artifact)
    manifest["codegen"]["cpu_execution"]["activation_quantization"] = "static_int8"
    _rehash_and_save(artifact, manifest)
    with pytest.raises(ArtifactError):
        load_artifact(artifact)
    manifest["codegen"]["cpu_execution"]["activation_quantization"] = "dynamic_int8"
    _rehash_and_save(artifact, manifest)
    load_artifact(artifact)