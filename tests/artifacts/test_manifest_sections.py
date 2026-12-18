# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest

from flagmega import cli, emit_module, load
from flagmega.artifacts import ARTIFACT_SCHEMA, ARTIFACT_VERSION, load_artifact, write_artifact
from flagmega.compiler import Compiler
from flagmega.errors import ArtifactError
from flagmega.artifacts.manifest import record_section, verify_sections

from .helpers import make_add_module


def _write(tmp_path, *, executable: bool = False):
    module = Compiler().compile(make_add_module()).module
    root = write_artifact(
        module,
        tmp_path / "artifact",
        target="nvidia-sm90",
        emit_executable=executable,
    )
    return root, module


def _manifest(root):
    return json.loads((root / "artifact.json").read_text(encoding="utf-8"))


def _replace_manifest(root, manifest):
    (root / "artifact.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def test_v2_manifest_indexes_ir_sections_and_runtime_abi(tmp_path):
    root, module = _write(tmp_path)
    manifest, loaded = load_artifact(root)

    assert manifest["flagmega_artifact_version"] == ARTIFACT_VERSION == 2
    assert manifest["schema"] == ARTIFACT_SCHEMA
    assert {value["name"] for value in manifest["sections"]} == {"ir.python", "ir.text"}
    assert manifest["abi"]["entry"] == "main"
    assert manifest["abi"]["functions"][0]["parameters"][0]["type"]["kind"] == "tensor"
    assert loaded.semantic_hash == module.semantic_hash


def test_manifest_rejects_tampered_section_before_loading_python(tmp_path):
    root, _ = _write(tmp_path)
    (root / "ir" / "final.py").write_text("raise AssertionError('must not execute')\n", encoding="utf-8")

    with pytest.raises(ArtifactError, match="ir.python.*(size|hash)"):
        load_artifact(root)


def test_manifest_rejects_path_escape(tmp_path):
    root, _ = _write(tmp_path)
    manifest = _manifest(root)
    manifest["sections"][0]["path"] = "../outside.py"
    _replace_manifest(root, manifest)

    with pytest.raises(ArtifactError, match="safe relative path"):
        load_artifact(root)


def test_manifest_abi_is_verified_independently_of_section_hashes(tmp_path):
    root, _ = _write(tmp_path)
    manifest = _manifest(root)
    manifest["abi"]["functions"][0]["parameters"][0]["name"] = "forged"
    _replace_manifest(root, manifest)

    with pytest.raises(ArtifactError, match="runtime ABI"):
        load_artifact(root)


def test_executable_codegen_descriptor_must_match_source_section(tmp_path):
    root, _ = _write(tmp_path, executable=True)
    manifest = _manifest(root)
    manifest["codegen"]["source_sha256"] = "0" * 64
    _replace_manifest(root, manifest)

    with pytest.raises(ArtifactError, match="codegen descriptor"):
        load_artifact(root)


def test_resume_source_only_artifact_verifies_generated_source(tmp_path, capsys):
    _, module = _write(tmp_path)
    checkpoint = emit_module(module, tmp_path / "source.py")
    output = tmp_path / "source-only"
    assert cli.main([
        "resume", "--input", str(checkpoint), "--target", "nvidia-sm90", "--emit-source",
        "--output", str(output), "--json",
    ]) == 0, capsys.readouterr().out
    manifest, restored = load_artifact(output)
    assert restored.semantic_hash == module.semantic_hash
    assert manifest["status"] == "compiler_ir"
    assert manifest["codegen"] is None and manifest["rdata"] is None

    source, = (section for section in manifest["sections"] if section["name"] == "codegen.source")
    path = output / source["path"]
    path.write_bytes(path.read_bytes() + b"# tampered\n")
    assert cli.main(["artifact", "verify", str(output), "--json"]) == 50


def test_v1_artifact_is_rejected(tmp_path):
    root, _ = _write(tmp_path)
    manifest = _manifest(root)
    assert manifest["flagmega_artifact_version"] == 2
    manifest["flagmega_artifact_version"] = 1
    manifest.pop("schema")
    manifest.pop("sections")
    manifest.pop("abi")
    _replace_manifest(root, manifest)

    with pytest.raises(ArtifactError, match="Unsupported FlagMega artifact version"):
        load_artifact(root)
    assert cli.main(["artifact", "verify", str(root), "--json"]) == 50


def test_section_hashing_streams_instead_of_using_read_bytes(tmp_path, monkeypatch):
    root = tmp_path / "artifact"
    root.mkdir()
    payload = root / "payload.bin"
    payload.write_bytes(b"stream me")

    def reject_unbounded_read_bytes(_path):
        raise AssertionError("section hashing must use bounded streaming reads")

    monkeypatch.setattr(Path, "read_bytes", reject_unbounded_read_bytes)
    section = record_section(root, payload, name="payload", kind="test/v1")
    verify_sections(root, (section, ))

    assert section.nbytes == len(b"stream me")


def test_record_section_accepts_a_producer_digest_without_rehashing(tmp_path, monkeypatch):
    root = tmp_path / "artifact"
    root.mkdir()
    payload = root / "payload.bin"
    payload.write_bytes(b"producer-owned digest")

    import flagmega.artifacts.manifest as manifest_module

    monkeypatch.setattr(
        manifest_module,
        "hash_file",
        lambda _path: (_ for _ in ()).throw(AssertionError("must not rehash")),
    )
    section = record_section(
        root,
        payload,
        name="payload",
        kind="test/v1",
        known_nbytes=payload.stat().st_size,
        known_sha256="0" * 64,
    )

    assert section.sha256 == "0" * 64


def test_deferred_section_hash_still_checks_size(tmp_path):
    root = tmp_path / "artifact"
    root.mkdir()
    payload = root / "payload.bin"
    payload.write_bytes(b"original")
    section = record_section(root, payload, name="payload", kind="test/v1")
    payload.write_bytes(b"changed!")

    verify_sections(root, (section, ), defer_hashes=frozenset({"payload"}))
    payload.write_bytes(b"wrong size")
    with pytest.raises(ArtifactError, match="size"):
        verify_sections(root, (section, ), defer_hashes=frozenset({"payload"}))


@pytest.mark.parametrize("status", [["executable"], {"bad": 1}])
def test_verify_invalid_status_has_artifact_exit_code(tmp_path, capsys, status):
    root, _ = _write(tmp_path)
    manifest = _manifest(root)
    manifest["status"] = status
    _replace_manifest(root, manifest)

    exit_code = cli.main(["artifact", "verify", str(root), "--json"])
    error = json.loads(capsys.readouterr().out)["error"]
    assert exit_code == 50, error
    assert error["code"] == "artifact_error"
    assert "Unsupported artifact status" in error["message"]


@pytest.mark.parametrize("split_sources", [False, True])
@pytest.mark.parametrize("retired_paths", [False, True])
def test_triton_artifact_imports_require_canonical_jit_helpers(tmp_path, capsys, split_sources, retired_paths):
    from triton.runtime.jit import JITFunction

    root, _ = _write(tmp_path, executable=True)
    manifest = _manifest(root)
    codegen = manifest["codegen"]
    helpers = (
        ("ggml_quantization", "portable.ggml_dequant", "q8_1_quantize"),
        ("kernels.gdn_recurrent.whole_head_sm90_phased",
         "nvidia.sm90.gdn_whole_head_phased", "whole_head_sm90_prep_v4"),
        ("iq4_q8_warp_row", "nvidia.sm120.iq4_xs_q8_1.warp_row", "iq4_q8_gemv_warp_row"),
    )
    prefix = "flagmega.codegen.triton." if retired_paths else "flagmega.runtime.backends.triton.kernels."
    imports = "".join(
        f"from {prefix}{legacy if retired_paths else canonical} import {name}\n"
        for legacy, canonical, name in helpers
    )
    source = root / codegen["source"]
    source.write_text(source.read_text() + "\n" + imports)
    records = codegen.pop("program_sources", [])
    codegen.pop("program_source_layout", None)
    codegen.pop("program_entry_aliases", None)
    manifest["sections"] = [
        section for section in manifest["sections"]
        if not section["name"].startswith("codegen.program.") and section["name"] != "codegen.source"
    ]
    section = record_section(root, source, name="codegen.source", kind="codegen.triton-python/v1")
    manifest["sections"].append(section.to_data())
    codegen["source_sha256"] = section.sha256
    if split_sources:
        assert len(records) == 1
        [record] = records
        program = root / record["source"]
        program.write_text(program.read_text() + "\n" + imports)
        section = record_section(
            root, program, name=f"codegen.program.{record['symbol']}", kind="codegen.triton-program/v1",
        )
        manifest["sections"].append(section.to_data())
        record["source_sha256"] = section.sha256
        codegen.update(program_source_layout="flagmega.triton-program-sources/v2", program_sources=records)
    _replace_manifest(root, manifest)

    assert cli.main(["artifact", "verify", str(root), "--json"]) == 0, capsys.readouterr().out
    if retired_paths:
        with pytest.raises(ArtifactError, match="Cannot import generated kernel source") as error:
            load(root)
        assert isinstance(error.value.__cause__, ModuleNotFoundError)
        return
    generated = load(root).kernel
    assert isinstance(generated, JITFunction)
    for _, canonical, name in helpers:
        symbol = getattr(importlib.import_module(prefix + canonical), name)
        assert isinstance(symbol, JITFunction)
        assert generated.fn.__globals__[name] is symbol


@pytest.mark.parametrize("tamper_all_sources", [False, True])
def test_verify_vectorized_q8_artifact_rejects_tampering(tmp_path, capsys, tamper_all_sources):
    import numpy as np

    from flagmega import ir as fm
    from flagmega.codegen.triton.programs.kernel_programs import verify_q8_schedule_export

    gguf = pytest.importorskip("gguf")
    n, k = 512, 2048
    weight_shape = (n, 34 * (k // 32))

    class Projection(fm.Module):
        def forward(self):
            value = self.input("value", fm.tensor_type("float32", (1, k)))
            weight = self.weight("weight", fm.tensor_type("uint8", weight_shape),
                                 source="gguf", key="token_embd.weight")
            scale = self.input("scale", fm.tensor_type("float32", (n, k // 32)))
            activation = fm.F.math.silu(value, name="activation")
            result = fm.F.math.block_scaled_matmul(
                activation, weight, scale, weight_encoding="Q8_0", activation_quantization="dynamic_fp8",
                weight_block_n=1, weight_block_k=32, name="projection",
            )
            self.function("main", (value, scale), (fm.F.math.silu(result, name="output"),))

    module = Projection(
        dialect="high_level", stage="imported", entry="main",
        metadata={
            "tokens_per_call": 1,
            "q8_schedule": {"requested": "vectorized"},
            "kernel_program_partition": [{
                "symbol": "decode",
                "calls": ["activation.vectorized.compute", "projection.packed", "output.vectorized.compute"],
                "grid": [1, 1, 1], "num_warps": 4,
                "execution_mesh": fm.ExecutionMesh.fixed((1,)).to_data(),
                "program_kind": "ordinary",
                "data_placement": fm.Placement((1,), "x", "b").to_data(),
            }],
        },
    ).build()
    ir_path = emit_module(module, tmp_path / "projection.py")
    checkpoint = tmp_path / "weights.gguf"
    writer = gguf.GGUFWriter(checkpoint, arch="qwen3")
    for key, value in (("embedding_length", k), ("feed_forward_length", n), ("attention.head_count", 16),
                       ("block_count", 1), ("context_length", 32)):
        writer.add_uint32(f"qwen3.{key}", value)
    writer.add_tensor("token_embd.weight", np.zeros(weight_shape, dtype=np.uint8),
                      raw_dtype=gguf.GGMLQuantizationType.Q8_0)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    root = tmp_path / "artifact"
    assert cli.main([
        "verify", str(ir_path), "--expect-stage", "imported", "--expect-dialect", "high_level", "--json",
    ]) == 0, capsys.readouterr().out
    capsys.readouterr()
    assert cli.main([
        "resume", "--input", str(ir_path), "--checkpoint", str(checkpoint), "--target", "nvidia-sm120",
        "--placement", "x=1/b", "--emit-executable", "--output", str(root), "--json",
    ]) == 0, capsys.readouterr().out
    capsys.readouterr()
    verify = ["artifact", "verify", str(root), "--json"]
    assert cli.main(verify) == 0, capsys.readouterr().out
    capsys.readouterr()

    manifest, final_module = load_artifact(root)
    codegen = manifest["codegen"]
    records = codegen["program_sources"]
    verify_q8_schedule_export(manifest, final_module, records)
    assert manifest["status"] == "executable"
    schedule = codegen["q8_schedule"]
    assert schedule["resolved"] == "vectorized"
    [launch] = [kernel for kernel in codegen["kernels"] if kernel["calls"] == schedule["vectorized_calls"]]
    current_import = b"from flagmega.runtime.backends.triton.kernels.portable.ggml_dequant import "
    [program] = [record for record in codegen["program_sources"] if record["symbol"] == launch["symbol"]]
    assert (root / program["source"]).read_bytes().count(current_import) >= 2

    def update_source(record, section_name, contents):
        path = root / record["source"]
        path.write_bytes(contents)
        [section] = [item for item in manifest["sections"] if item["name"] == section_name]
        updated = record_section(root, path, name=section_name, kind=section["kind"])
        section.update(updated.to_data())
        record["source_sha256"] = updated.sha256

    from copy import deepcopy

    from tests.artifacts.test_launch_verification import strip_program_attestation

    incomplete = deepcopy(manifest)
    strip_program_attestation(incomplete)
    _replace_manifest(root, incomplete)
    with pytest.raises(ArtifactError, match="package_abi"):
        load_artifact(root)
    assert cli.main(verify) == 50
    capsys.readouterr()

    sources = [(program, f"codegen.program.{program['symbol']}")]
    if tamper_all_sources:
        sources = [(codegen, "codegen.source"), *(
            (record, f"codegen.program.{record['symbol']}") for record in records
        )]
    for record, section_name in sources:
        source = (root / record["source"]).read_bytes()
        assert b"# Generated by " in source
        update_source(record, section_name, source.replace(b"# Generated by ", b"# generated by ", 1))
    with pytest.raises(ArtifactError, match="Q8_0 source differs from the resolved schedule"):
        verify_q8_schedule_export(manifest, final_module, records)
    _replace_manifest(root, manifest)
    assert cli.main(verify) == 50
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["code"] == "artifact_error"
    assert "Q8_0 source differs from the resolved schedule" in error["message"]
