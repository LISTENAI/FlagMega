# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for minimal serve-only binary artifact verification and Hub publishing."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from flagmega.artifacts import serve_package
from flagmega.artifacts.serve_package import SERVE_ARTIFACT_SCHEMA, verify_serve_artifact
from flagmega.errors import ArtifactError
from flagmega.ir.bufferization.memory_pool import NVFP4ExpertLayout, nvfp4_bank
from flagmega.runtime.backends.triton import cpu_nvfp4_experts
from flagmega.runtime.backends.triton.precompiled_cubins import (
    CUBIN_BLOB_NAME,
    CUBIN_MANIFEST_NAME,
    PRECOMPILED_CUBIN_SCHEMA,
    canonical_function_offset_sha256,
)
from flagmega.serving.publish import publish_artifact_to_hub


def _create_minimal_serve_artifact(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    rdata = b"\x01\x02\x03\x04" * 64
    (root / "assets").mkdir(parents=True, exist_ok=True)
    rdata_path = root / "assets" / "rdata.bin"
    rdata_path.write_bytes(rdata)

    cubin_bytes = b"\x7fELFFAKECUBIN"
    meta_bytes = json.dumps({"name": "flagmega_main_program_0", "num_warps": 4, "shared": 0}).encode("utf-8")
    blob_bytes = cubin_bytes + meta_bytes
    cubins_dir = root / "assets" / "cubins"
    cubins_dir.mkdir(parents=True, exist_ok=True)
    blob_path = cubins_dir / CUBIN_BLOB_NAME
    blob_path.write_bytes(blob_bytes)

    root_hash = "a" * 64
    bucket_hash = "b" * 64
    cubin_manifest = {
        "schema": PRECOMPILED_CUBIN_SCHEMA,
        "artifact_semantic_hash": root_hash,
        "direct_launch": True,
        "blob": CUBIN_BLOB_NAME,
        "blob_nbytes": len(blob_bytes),
        "blob_sha256": hashlib.sha256(blob_bytes).hexdigest(),
        "count": 1,
        "buckets": {
            bucket_hash: {
                "launch_contract_sha256": "c" * 64,
                "function_offset_tables_sha256": canonical_function_offset_sha256(()),
                "kernel_arg_names": {"flagmega_main_program_0": ["x", "y"]},
                "cold_stages": {},
            }
        },
        "direct_index": {},
        "entries": {},
    }
    cubin_manifest_path = cubins_dir / CUBIN_MANIFEST_NAME
    cubin_manifest_bytes = json.dumps(cubin_manifest, sort_keys=True).encode("utf-8")
    cubin_manifest_path.write_bytes(cubin_manifest_bytes)

    serve_ir = {
        "entry": "main",
        "semantic_hash": bucket_hash,
        "dialect": "tir",
        "stage": "bufferized_tir",
        "metadata": {"vocab_size": 32},
        "function_map": {"main": {"parameters": ["p0"], "outputs": ["o0"]}},
        "node_map": {
            "p0": {
                "op": "core.parameter",
                "type": {"kind": "tensor", "dtype": "int32", "shape": [{"kind": "fixed", "value": 1}], "layout": {}},
                "attrs": {"name": "input_ids"},
            },
            "o0": {
                "op": "core.output",
                "type": {
                    "kind": "tensor",
                    "dtype": "float32",
                    "shape": [{"kind": "fixed", "value": 1}, {"kind": "fixed", "value": 32}],
                    "layout": {},
                },
                "attrs": {"name": "logits"},
            },
        },
    }
    serve_plan = {
        "alignment": 256,
        "default_workspace": "workspace",
        "function_map": {"main": {"parameters": [["p0", ["b0"]]], "outputs": [["o0", ["b1"]]]}},
        "memory_space_map": {
            "workspace": {"kind": "global", "allocation_scope": "function", "supports_lifetime_reuse": True}
        },
        "zeroed_views": {},
    }
    manifest = {
        "schema": SERVE_ARTIFACT_SCHEMA,
        "status": "executable",
        "target": "nvidia-sm120",
        "codegen_backend": "triton",
        "artifact_semantic_hash": root_hash,
        "semantic_hash": bucket_hash,
        "launch_contract_sha256": "c" * 64,
        "shared_readonly": {
            "dense_image": "assets/rdata.bin",
            "segment_nbytes": len(rdata),
            "nbytes": len(rdata),
            "sha256": hashlib.sha256(rdata).hexdigest(),
        },
        "files": {
            "assets/rdata.bin": {"nbytes": len(rdata), "sha256": hashlib.sha256(rdata).hexdigest()},
            "assets/cubins/kernels.bin": {"nbytes": len(blob_bytes), "sha256": hashlib.sha256(blob_bytes).hexdigest()},
            "assets/cubins/manifest.json": {
                "nbytes": len(cubin_manifest_bytes),
                "sha256": hashlib.sha256(cubin_manifest_bytes).hexdigest(),
            },
        },
        "codegen": {
            "kind": "triton_tir_call_graph",
            "symbol": "flagmega_main_program_0",
            "num_warps": 4,
            "runtime_binding": {"signature": ["x", "y"], "pools": [], "arguments": []},
        },
        "serve_ir": serve_ir,
        "serve_plan": serve_plan,
    }
    (root / "artifact.json").write_text(json.dumps(manifest, separators=(",", ":")), encoding="utf-8")
    return root


def test_verify_serve_artifact_accepts_valid_and_rejects_tampered(tmp_path):
    art = _create_minimal_serve_artifact(tmp_path / "serve-art")
    manifest, ir_proxy, package = verify_serve_artifact(art, verify_payloads=True)
    assert manifest["schema"] == SERVE_ARTIFACT_SCHEMA
    assert ir_proxy.is_serve_artifact is True
    assert ir_proxy.metadata["vocab_size"] == 32
    assert package is None

    # Corrupt a byte in assets/rdata.bin -> must fail SHA-256 check.
    rdata = art / "assets" / "rdata.bin"
    raw = bytearray(rdata.read_bytes())
    raw[0] ^= 0xFF
    rdata.write_bytes(bytes(raw))
    with pytest.raises(ArtifactError, match="SHA-256 digest mismatch"):
        verify_serve_artifact(art, verify_payloads=True)


def test_verify_serve_artifact_rejects_speculation_without_verified_assets(tmp_path):
    art = _create_minimal_serve_artifact(tmp_path / "serve-art")
    manifest_path = art / "artifact.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["speculative_decoding"] = {
        "method": "dflash2",
        "config": "assets/speculative/config.json",
        "weights": "assets/speculative/model.safetensors",
        "vocab": "assets/speculative/draft_vocab.txt",
        "target_head": "assets/speculative/target_head.safetensors",
    }
    manifest_path.write_text(json.dumps(manifest))

    with pytest.raises(ArtifactError, match="speculative.*files"):
        verify_serve_artifact(art, trust_verified=True)


@pytest.fixture
def exported_nvfp4_host_source(tmp_path, monkeypatch):
    source = _create_minimal_serve_artifact(tmp_path / "source")
    manifest = json.loads((source / "artifact.json").read_text())
    bank = nvfp4_bank(NVFP4ExpertLayout(1, 256, 8, 2048, 512, 24))
    metadata = {"expert_bank": bank.to_data()}
    anchor = SimpleNamespace(metadata=metadata)
    ir = {**manifest["serve_ir"], "metadata": metadata}
    monkeypatch.setattr(serve_package, "_extract_serve_ir_and_plan",
                        lambda module, **kwargs: (ir, manifest["serve_plan"]))
    cold_path = "assets/expert-bank/cold.bin"
    (source / cold_path).parent.mkdir()
    (source / cold_path).write_bytes(b"cold fixture")
    output = tmp_path / "export"
    serve_package.write_serve_artifact(
        source, output,
        source_manifest={
            "target": manifest["target"], "semantic_hash": manifest["semantic_hash"], "codegen": manifest["codegen"],
            "expert_bank": {"cold_bytes": bank.cold_bytes, "roots": {"cold_mapped_base": {"path": cold_path}}},
        },
        anchor_module=anchor, multi_bucket_package=None, bucket_runtime_facts={},
        artifact_semantic_hash=manifest["artifact_semantic_hash"],
    )
    return output


def test_serve_export_verifies_nvfp4_host_source(exported_nvfp4_host_source):
    output = exported_nvfp4_host_source
    manifest, _, _ = verify_serve_artifact(output)
    source = "assets/host_kernels/cpu_nvfp4_experts.c"
    assert manifest["host_kernels"] == {"nvfp4_experts": source}
    assert manifest["files"][source] == {
        "nbytes": (output / source).stat().st_size,
        "sha256": hashlib.sha256((output / source).read_bytes()).hexdigest(),
    }
    original = (output / source).read_bytes()
    (output / source).write_bytes(b" " + original[1:])
    with pytest.raises(ArtifactError, match="SHA-256 digest mismatch.*cpu_nvfp4_experts.c"):
        verify_serve_artifact(output, verify_payloads=False, trust_verified=True)


def test_native_nvfp4_loader_compiles_artifact_source(exported_nvfp4_host_source, monkeypatch):
    if shutil.which("gcc") is None:
        pytest.skip("GCC is required to compile the embedded source.")
    output = exported_nvfp4_host_source
    manifest, _, _ = verify_serve_artifact(output)
    path = output / manifest["host_kernels"]["nvfp4_experts"]
    calls = []
    run = cpu_nvfp4_experts.subprocess.run

    def compile_source(command, **options):
        calls.append(options["input"])
        return run(command, **options)

    monkeypatch.setattr(cpu_nvfp4_experts.Path, "home", staticmethod(lambda: output))
    monkeypatch.setattr(cpu_nvfp4_experts.subprocess, "run", compile_source)
    cpu_nvfp4_experts._compile_native.cache_clear()
    try:
        native = cpu_nvfp4_experts._load_native(source_path=path)
        assert native is not None
        assert cpu_nvfp4_experts._load_native(source_path=path) is native
        assert calls == [path.read_bytes()]
    finally:
        cpu_nvfp4_experts._compile_native.cache_clear()


@pytest.mark.parametrize("missing, reason", [(True, "gcc"), (False, "invalid compiler input")])
def test_native_nvfp4_serve_warns_on_compiler_failure(
    exported_nvfp4_host_source, monkeypatch, caplog, missing, reason,
):
    output = exported_nvfp4_host_source
    manifest, _, _ = verify_serve_artifact(output)
    path = output / manifest["host_kernels"]["nvfp4_experts"]
    monkeypatch.setattr(cpu_nvfp4_experts.Path, "home", staticmethod(lambda: output))

    def failed_compiler(command, **kwargs):
        if missing:
            raise FileNotFoundError("gcc")
        raise cpu_nvfp4_experts.subprocess.CalledProcessError(1, command, stderr=b"invalid compiler input")

    monkeypatch.setattr(cpu_nvfp4_experts.subprocess, "run", failed_compiler)
    cpu_nvfp4_experts._compile_native.cache_clear()
    try:
        fallback = cpu_nvfp4_experts.NativeExpertFallback()
        message = rf"{reason}.*falling back to pure-GPU cold-expert transfer"
        with pytest.warns(RuntimeWarning, match=message) as emitted:
            assert not fallback.available(path)
            assert not fallback.available(path)
        assert len(emitted) == 1
        assert caplog.text.count("falling back to pure-GPU cold-expert transfer") == 1
    finally:
        cpu_nvfp4_experts._compile_native.cache_clear()


def test_native_nvfp4_serve_warns_once_when_using_scalar_kernel(
    exported_nvfp4_host_source, monkeypatch, caplog,
):
    if shutil.which("gcc") is None:
        pytest.skip("GCC is required to compile the embedded source.")
    output = exported_nvfp4_host_source
    manifest, _, _ = verify_serve_artifact(output)
    source = output / manifest["host_kernels"]["nvfp4_experts"]
    monkeypatch.setattr(cpu_nvfp4_experts.Path, "home", staticmethod(lambda: output))
    compile_native = cpu_nvfp4_experts._compile_native

    def compile_portable(code, arch, flags):
        return compile_native(code, arch, (*flags, "-U__AVX2__"))

    monkeypatch.setattr(cpu_nvfp4_experts, "_compile_native", compile_portable)
    fallback = cpu_nvfp4_experts.NativeExpertFallback()
    with pytest.warns(RuntimeWarning, match="scalar host kernel") as emitted:
        assert fallback.available(source)
        assert fallback.available(source)
    assert len(emitted) == 1
    assert caplog.text.count("scalar host kernel") == 1


def test_publish_dry_run_on_minimal_serve_artifact(tmp_path):
    art = _create_minimal_serve_artifact(tmp_path / "serve-art")
    res = publish_artifact_to_hub(
        art,
        repo_id="FlagRelease/TestModel",
        hardware="nvidia-rtx5060ti",
        quantization="nvfp4",
        private=True,
        dry_run=True,
    )
    assert res.dry_run is True
    assert res.private is True
    assert res.branch == "nvidia-rtx5060ti-nvfp4"
    assert res.export.file_count == 4  # artifact.json, rdata.bin, kernels.bin, cubins/manifest.json


def test_publish_rejects_hardware_target_mismatch(tmp_path):
    art = _create_minimal_serve_artifact(tmp_path / "serve-art")
    with pytest.raises(ArtifactError, match="does not match --hardware"):
        publish_artifact_to_hub(
            art,
            repo_id="FlagRelease/TestModel",
            hardware="nvidia-h100",
            quantization="nvfp4",
            dry_run=True,
        )


@pytest.mark.parametrize("metadata", [
    {"quantization": "w8a16"},
    {"quantization": 4},
    {"numerical_contract": "qwen4-gguf-w4a16-g32"},
])
def test_publish_rejects_mislabeled_quantization_before_staging(tmp_path, monkeypatch, metadata):
    from flagmega.serving import publish

    manifest = {"target": "iluvatar-mr100", "buckets": [{"metadata": {}}, {"metadata": metadata}]}
    monkeypatch.setattr(publish, "read_artifact_manifest", lambda _: manifest)
    stage = tmp_path / "stage"
    with pytest.raises(ArtifactError, match="--quantization"):
        publish_artifact_to_hub(
            tmp_path / "artifact", repo_id="FlagRelease/TestModel", hardware="iluvatar-mr100",
            quantization="bf16", staging_dir=stage, dry_run=True,
        )
    assert not stage.exists()


def test_publish_checks_top_level_and_bucket_quantization():
    from flagmega.serving.publish import _check_quantization

    manifest = {
        "metadata": {"quantization": "W4A16"},
        "buckets": [{"metadata": {"numerical_contract": "qwen4-gguf-w4a16-g32+bf16-routed-moe"}}],
    }
    _check_quantization(manifest, "w4a16")
    manifest["metadata"]["quantization"] = "bf16"
    with pytest.raises(ArtifactError, match="--quantization"):
        _check_quantization(manifest, "w4a16")


@pytest.mark.parametrize("space, view", [("unknown", [0, 1]), ("workspace", [-1, 1]), ("workspace", [0, 0])])
def test_invalid_zeroed_views(space, view):
    from flagmega.artifacts.serve_package import ServeBufferPlanProxy

    plan = {
        "memory_space_map": {"workspace": {"kind": "global", "allocation_scope": "function"}},
        "zeroed_views": {space: [view]},
    }
    with pytest.raises(ArtifactError, match="zeroed_views"):
        ServeBufferPlanProxy(plan, expert_bank_data=None)


def _add_host_embedding(manifest, root):
    path = "assets/embedding.bin"
    blob = bytes(32 * 2)
    (root / path).write_bytes(blob)
    manifest["files"][path] = {"nbytes": len(blob), "sha256": hashlib.sha256(blob).hexdigest()}
    manifest["host_staging"] = {
        "schema": "flagmega.host-staging/v1", "vocab_size": 32, "eos_token_id": 0,
        "ngram_size": 2, "ngram_heads": 1, "heads_per_ngram": 1,
        "sources": [{"path": path, **manifest["files"][path]}], "tables": [],
        "token_embedding": {
            "source": 0, "offset": 0, "nbytes": len(blob), "rows_parameter_index": 4,
            "host_shape": [1, 1], "padding_idx": None,
        },
    }
    for program in manifest["programs"]:
        ir = program["serve_ir"]
        tokens = program["tokens"]
        ir["metadata"].update(rollback_slots=0, host_token_embedding={"width": 1, "padding_idx": None})
        entry = ir["function_map"]["main"]
        nodes = ir["node_map"]
        while len(entry["parameters"]) < 4:
            name = f"state_{len(entry['parameters'])}"
            nodes[name] = {**nodes[entry["parameters"][0]], "attrs": {"name": name}}
            entry["parameters"].append(name)
        if "token_embedding_row" not in entry["parameters"]:
            entry["parameters"].append("token_embedding_row")
        nodes["token_embedding_row"] = {
            "op": "core.parameter", "attrs": {"name": "token_embedding_row"},
            "type": {"kind": "tensor", "dtype": "bfloat16", "layout": {},
                     "shape": [{"kind": "fixed", "value": value} for value in (tokens, 1)]},
        }
        entry["outputs"] = ["o0", *entry["parameters"][:4]]
        if tokens > 1:
            entry["outputs"].append("token_embedding_row")


@pytest.fixture
def cpp_serve_bundle(tmp_path):
    """Create a bundle with small payloads and ELF placeholders for packaging tests."""
    root = tmp_path / "amd-cpp-bundle"
    (root / "assets").mkdir(parents=True)
    (root / "programs" / "s1").mkdir(parents=True)
    (root / "programs" / "s4096").mkdir(parents=True)

    leading = b"\xAA" * 1024
    tail_s1 = b"\x11" * 128
    tail_s4096 = b"\x22" * 256
    so_s1 = b"\x7fELF_S1"
    so_s4096 = b"\x7fELF_S4096"

    file_blobs = {
        "assets/rdata_leading.bin": leading,
        "programs/s1/rdata_tail.bin": tail_s1,
        "programs/s1/libflagmega_generated.so": so_s1,
        "programs/s4096/rdata_tail.bin": tail_s4096,
        "programs/s4096/libflagmega_generated.so": so_s4096,
    }
    files_table = {}
    for rel, data in file_blobs.items():
        (root / rel).write_bytes(data)
        files_table[rel] = {"nbytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}

    def _prog(pid, tokens, tail_rel, lib_rel, tail_bytes):
        serve_ir = {
            "entry": "main",
            "semantic_hash": pid * 16,
            "dialect": "tir",
            "stage": "bufferized_tir",
            "metadata": {"vocab_size": 32, "tokens_per_call": tokens, "ple_layer_ids": [1]},
            "function_map": {"main": {"parameters": ["p0"], "outputs": ["o0"]}},
            "node_map": {
                "p0": {
                    "op": "core.parameter",
                    "type": {"kind": "tensor", "dtype": "int32", "shape": [{"kind": "fixed", "value": tokens}], "layout": {}},
                    "attrs": {"name": "input_ids"},
                },
                "o0": {
                    "op": "core.output",
                    "type": {
                        "kind": "tensor",
                        "dtype": "float32",
                        "shape": [{"kind": "fixed", "value": 1}, {"kind": "fixed", "value": 32}],
                        "layout": {},
                    },
                    "attrs": {"name": "logits"},
                },
            },
        }
        serve_plan = {
            "alignment": 256,
            "default_workspace": "workspace",
            "function_map": {"main": {"parameters": [["p0", ["b0"]]], "outputs": [["o0", ["b1"]]]}},
            "memory_space_map": {
                "workspace": {"kind": "global", "allocation_scope": "function", "supports_lifetime_reuse": True}
            },
            "zeroed_views": {},
        }
        return {
            "id": pid,
            "tokens": tokens,
            "semantic_hash": hashlib.sha256(pid.encode()).hexdigest(),
            "launch_contract_sha256": "d" * 64,
            "target": "amd-gfx1151",
            "status": "executable",
            "codegen_backend": "cpp",
            "rdata": {
                "leading_image": "assets/rdata_leading.bin",
                "leading_nbytes": len(leading),
                "leading_sha256": files_table["assets/rdata_leading.bin"]["sha256"],
                "tail_image": tail_rel,
                "tail_nbytes": len(tail_bytes),
                "tail_sha256": files_table[tail_rel]["sha256"],
                "segment_nbytes": len(leading) + len(tail_bytes),
                "nbytes": len(leading) + len(tail_bytes),
            },
            "codegen": {
                "kind": "tir_call_graph_cpp/v1",
                "library": lib_rel,
                "library_sha256": files_table[lib_rel]["sha256"],
                "source_sha256": "e" * 64,
                "num_warps": 4,
                "runtime_binding": {"signature": ["x", "y"], "pools": [], "arguments": []},
            },
            "serve_ir": serve_ir,
            "serve_plan": serve_plan,
        }

    p1 = _prog("s1", 1, "programs/s1/rdata_tail.bin", "programs/s1/libflagmega_generated.so", tail_s1)
    p4096 = _prog("s4096", 4096, "programs/s4096/rdata_tail.bin", "programs/s4096/libflagmega_generated.so", tail_s4096)
    manifest = {
        "schema": SERVE_ARTIFACT_SCHEMA,
        "status": "executable",
        "target": "amd-gfx1151",
        "codegen_backend": "cpp",
        "artifact_semantic_hash": p1["semantic_hash"],
        "decode_program_id": "s1",
        "shared_leading_rdata": {
            "path": "assets/rdata_leading.bin",
            "nbytes": len(leading),
            "sha256": files_table["assets/rdata_leading.bin"]["sha256"],
        },
        "shared_readonly": {
            "leading_image": "assets/rdata_leading.bin",
            "nbytes": len(leading) + len(tail_s1) + len(tail_s4096),
            "leading_nbytes": len(leading),
            "sha256": files_table["assets/rdata_leading.bin"]["sha256"],
        },
        "files": files_table,
        "programs": [p1, p4096],
        "semantic_hash": p1["semantic_hash"],
        "launch_contract_sha256": p1["launch_contract_sha256"],
        "codegen": p1["codegen"],
        "serve_ir": p1["serve_ir"],
        "serve_plan": p1["serve_plan"],
    }
    return root, manifest


def test_verify_and_publish_cpp_multi_program_serve_bundle(cpp_serve_bundle):
    from flagmega.artifacts.reader import VerifiedCppProgramBundle

    root, manifest = cpp_serve_bundle
    p4096 = manifest["programs"][1]
    (root / "artifact.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ArtifactError, match="missing its host_staging descriptor"):
        verify_serve_artifact(root, verify_payloads=True)
    _add_host_embedding(manifest, root)
    pool = {"storage": "workspace", "nbytes": 8192, "scope_nbytes": 4096, "scope_count": 2}
    p4096["codegen"]["runtime_binding"]["pools"] = [pool]
    for offset, count in ((4096, 2), (4080, 2), (0, 3)):
        pool["scope_count"] = count
        p4096["serve_plan"]["zeroed_views"] = {"workspace": [[offset, 64]]}
        (root / "artifact.json").write_text(json.dumps(manifest), encoding="utf-8")
        with pytest.raises(ArtifactError, match="zeroed_views"):
            verify_serve_artifact(root, verify_payloads=True)
    pool["scope_count"] = 2
    p4096["serve_plan"]["zeroed_views"] = {"workspace": [[4032, 64]]}
    (root / "artifact.json").write_text(json.dumps(manifest, separators=(",", ":")), encoding="utf-8")

    verified_manifest, decode_ir, bundle = verify_serve_artifact(root, verify_payloads=True)
    assert verified_manifest["codegen_backend"] == "cpp"
    assert decode_ir.metadata["vocab_size"] == 32
    assert isinstance(bundle, VerifiedCppProgramBundle)
    assert [p.tokens for p in bundle.programs] == [1, 4096]

    res = publish_artifact_to_hub(
        root,
        repo_id="FlagRelease/Qwen4-35B-A3B-FlagMega",
        hardware="amd-ryzen-ai-max-395",
        quantization="int4-gs32",
        private=True,
        dry_run=True,
    )
    assert res.dry_run is True
    assert res.branch == "amd-ryzen-ai-max-395-int4-gs32"
    assert res.hardware == "amd-ryzen-ai-max-395"
    assert res.target == "amd-gfx1151"
    assert res.export.file_count == 7

    # verify_artifact_directory with strict_full_verify=False must still validate serve-artifact files.
    from flagmega.serving.hub import _TOKENIZER_FILENAMES, verify_artifact_directory
    from flagmega.serving.publish import _TOKENIZER_FILES

    # Hub tokenizer downloads must preserve every file publish bundles (including ONNX genai_config.json).
    assert set(_TOKENIZER_FILES).issubset(_TOKENIZER_FILENAMES)
    assert "genai_config.json" in _TOKENIZER_FILENAMES

    # CLI `flagmega artifact verify <serve-bundle> --json` must work cleanly on serve artifacts.
    from flagmega import cli as flagmega_cli

    assert flagmega_cli.main(["artifact", "verify", str(root), "--json"]) == 0

    verified_fast = verify_artifact_directory(root, strict_full_verify=False)
    assert verified_fast["schema"] == SERVE_ARTIFACT_SCHEMA
    (root / "programs" / "s4096" / "libflagmega_generated.so").unlink()
    with pytest.raises(ArtifactError, match="Missing serve artifact file"):
        verify_artifact_directory(root, strict_full_verify=False)


def test_serve_explicit_cpp_bundle_replaces_registered_alias(tmp_path, cpp_serve_bundle, monkeypatch):
    from shutil import copytree

    from flagmega import cli
    from flagmega.serving import server
    from flagmega.serving.hardware import resolve_hardware
    from flagmega.serving.store import ModelStore

    old, manifest = cpp_serve_bundle
    _add_host_embedding(manifest, old)
    (old / "artifact.json").write_text(json.dumps(manifest), encoding="utf-8")
    new = tmp_path / "new-bundle"
    copytree(old, new)
    store = ModelStore(tmp_path / "models")
    profile = resolve_hardware(hardware="amd-ryzen-ai-max-395")
    store.register_local(old, name="qwen4-amd", profile=profile)
    served_paths = []

    class _Server:
        def __init__(self, address, manager, *, default_model):
            self.server_address = address
            served_paths.append(manager.store.get_model(default_model).artifact_dir)

        def serve_forever(self):
            pass

        def server_close(self):
            pass

    monkeypatch.setattr(server, "OllamaServer", _Server)
    assert cli.main([
        "serve", str(new), "--hardware", profile.hardware, "--models-dir", str(store.root),
        "--name", "qwen4-amd", "--no-preload",
    ]) == 0
    assert served_paths == [new]
    assert store.get_model("qwen4-amd").artifact_dir == new


def test_export_serve_extends_json_bundle_with_compiled_metadata(tmp_path, cpp_serve_bundle, monkeypatch, capsys):
    from copy import deepcopy

    from flagmega import cli
    from flagmega.artifacts.rdata import RDATA_INDEX_SCHEMA_V2
    from flagmega.artifacts.serve_package import ServeIRModuleProxy
    from flagmega.serving import serve_export

    root, manifest = cpp_serve_bundle
    _add_host_embedding(manifest, root)
    for entry in manifest["programs"]:
        entry["serve_ir"]["metadata"]["host_staging_tables"] = {"tables": [{"shape": [1, 32]}]}
    (root / "artifact.json").write_text(json.dumps(manifest), encoding="utf-8")

    source = tmp_path / "compiled-prefill"
    assets = source / "assets"
    assets.mkdir(parents=True)
    leading = (root / manifest["shared_leading_rdata"]["path"]).read_bytes()
    payload = leading + b"private tail"
    (assets / "rdata.bin").write_bytes(payload)
    (assets / "rdata.index.json").write_text(json.dumps({
        "schema": RDATA_INDEX_SCHEMA_V2, "image": "rdata.bin", "nbytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(), "entries": [],
    }), encoding="utf-8")
    (source / "kernel.so").write_bytes(b"\x7fELF_S256")
    prefill = deepcopy(manifest["programs"][1])
    prefill["codegen"] = {**prefill["codegen"], "library": "kernel.so",
                         "library_sha256": hashlib.sha256(b"\x7fELF_S256").hexdigest()}
    prefill["host_staging"] = manifest["host_staging"]
    ir = prefill["serve_ir"]
    ir["metadata"].update(tokens_per_call=256, ple_layer_ids=(1,),
                          host_staging_tables={"tables": ({"shape": (1, 32)},)})
    ir["node_map"]["p0"]["type"]["shape"][0]["value"] = 256
    ir["node_map"]["token_embedding_row"]["type"]["shape"][0]["value"] = 256
    module = ServeIRModuleProxy(ir, prefill["serve_plan"])

    read_artifact = serve_export._read_artifact

    def read(path, **kwargs):
        if path == source:
            return prefill, module, None
        return read_artifact(path, **kwargs)

    # Provide the canonical IR and buffer plan without compiling a HIP library on the test host.
    monkeypatch.setattr(serve_export, "_read_artifact", read)
    monkeypatch.setattr(serve_export, "_resolve_bucket_facts", lambda *args, **kwargs: {})
    monkeypatch.setattr("flagmega.artifacts.serve_package.verify_buffer_plan", lambda _: module.serve_buffer_plan)
    output = tmp_path / "extended"
    args = ["artifact", "export-serve", str(root), "--prefill-artifact", str(source),
            "--output", str(output), "--json"]
    assert cli.main(args) == 0, capsys.readouterr()
    _, _, bundle = verify_serve_artifact(output)
    assert [program.tokens for program in bundle.programs] == [1, 256, 4096]
    assert (output / "programs/s256/rdata_tail.bin").read_bytes() == b"private tail"
    assert (output / "assets/rdata_leading.bin").read_bytes() == leading

    capsys.readouterr()
    module.metadata["ple_layer_ids"] = (2,)
    assert cli.main(args) == 50
    assert "metadata 'ple_layer_ids'" in json.loads(capsys.readouterr().out)["error"]["message"]
    _, _, bundle = verify_serve_artifact(output)
    assert [program.tokens for program in bundle.programs] == [1, 256, 4096]


def test_cli_artifact_verify_accepts_triton_serve_artifact(tmp_path):
    from flagmega import cli as flagmega_cli

    art = _create_minimal_serve_artifact(tmp_path / "serve-art")
    assert flagmega_cli.main(["artifact", "verify", str(art), "--json"]) == 0


def test_serve_export_rejects_overlapping_paths_and_preserves_existing_dst_on_failure(tmp_path):
    from flagmega.artifacts.serve_package import extend_cpp_serve_bundle, write_serve_artifact

    src = tmp_path / "src-art"
    src.mkdir()
    prefill = tmp_path / "prefill-art"
    prefill.mkdir()
    existing_dst = tmp_path / "existing-dst"
    existing_dst.mkdir()
    sentinel = existing_dst / "keep.txt"
    sentinel.write_text("preserved", encoding="utf-8")

    # Reject dst == src, dst inside src, src inside dst, and dst overlapping extra_cpp_programs.
    for bad_dst in (src, src / "nested", tmp_path, prefill, prefill / "nested"):
        with pytest.raises(ArtifactError, match="must not overlap"):
            write_serve_artifact(
                src,
                bad_dst,
                source_manifest={"codegen_backend": "cpp", "target": "amd-gfx1151"},
                anchor_module=object(),
                multi_bucket_package=None,
                bucket_runtime_facts={},
                artifact_semantic_hash="0" * 64,
                extra_cpp_programs=[("s256", prefill, {}, object(), {})],
            )

    # Reject overlapping paths in extend_cpp_serve_bundle too.
    with pytest.raises(ArtifactError, match="must not overlap"):
        extend_cpp_serve_bundle(
            src,
            src / "sub",
            existing_manifest={"schema": SERVE_ARTIFACT_SCHEMA, "codegen_backend": "cpp"},
            extra_cpp_programs=[("s256", prefill, {}, object(), {})],
        )

    # A failing write_serve_artifact must NOT delete an existing output directory.
    with pytest.raises(ArtifactError):
        write_serve_artifact(
            src,
            existing_dst,
            source_manifest={
                "codegen_backend": "triton",
                "target": "nvidia-sm120",
                "semantic_hash": "a" * 64,
                "codegen": {},
            },
            anchor_module=object(),
            multi_bucket_package=None,
            bucket_runtime_facts={},
            artifact_semantic_hash="0" * 64,
        )
    assert sentinel.read_text(encoding="utf-8") == "preserved"
    assert not [p for p in tmp_path.iterdir() if ".staging-" in p.name]


def test_cpp_bundle_verifier_rejects_state_context_and_rdata_mismatches(tmp_path):
    """Negative tests built from otherwise valid decode/prefill entries."""
    root = tmp_path / "amd-cpp-bundle"
    (root / "assets").mkdir(parents=True)
    (root / "programs" / "s1").mkdir(parents=True)
    (root / "programs" / "s256").mkdir(parents=True)

    leading = b"\xAA" * 1024
    tail_s1 = b"\x11" * 128
    tail_s256 = b"\x22" * 256
    so_s1 = b"\x7fELF_S1"
    so_s256 = b"\x7fELF_S256"
    file_blobs = {
        "assets/rdata_leading.bin": leading,
        "programs/s1/rdata_tail.bin": tail_s1,
        "programs/s1/libflagmega_generated.so": so_s1,
        "programs/s256/rdata_tail.bin": tail_s256,
        "programs/s256/libflagmega_generated.so": so_s256,
    }
    files_table = {}
    for rel, data in file_blobs.items():
        (root / rel).write_bytes(data)
        files_table[rel] = {"nbytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}

    def _make_prog(
        pid: str,
        tokens: int,
        tail_rel: str,
        lib_rel: str,
        tail_bytes: bytes,
        *,
        ctx_len: int = 32768,
        kv_pages: int = 1024,
        ple_hist_rows: int = 9,
        seg_override: int | None = None,
        with_host_staging_meta: bool = False,
    ):
        seg_nbytes = (len(leading) + len(tail_bytes)) if seg_override is None else seg_override
        meta: dict[str, object] = {
            "vocab_size": 32,
            "context_length": ctx_len,
            "tokens_per_call": tokens,
        }
        if with_host_staging_meta:
            meta["host_staging_tables"] = [{"name": "engram", "rows": 64}]
        serve_ir = {
            "entry": "main",
            "semantic_hash": hashlib.sha256(pid.encode()).hexdigest(),
            "dialect": "tir",
            "stage": "bufferized_tir",
            "metadata": meta,
            "function_map": {
                "main": {
                    "parameters": ["input_ids", "paged_state", "ple_rows_1", "ple_history_1"],
                    "outputs": ["o0"],
                }
            },
            "node_map": {
                "input_ids": {
                    "op": "core.parameter",
                    "type": {
                        "kind": "tensor", "dtype": "int32",
                        "shape": [{"kind": "fixed", "value": tokens}], "layout": {},
                    },
                    "attrs": {"name": "input_ids"},
                },
                "paged_state": {
                    "op": "core.parameter",
                    "type": {
                        "kind": "ref",
                        "name": "paged_attention_kv_cache",
                        "fields": [{
                            "name": "k_cache",
                            "type": {
                                "kind": "tensor", "dtype": "float16",
                                "shape": [{"kind": "fixed", "value": kv_pages}, {"kind": "fixed", "value": 32}],
                                "layout": {},
                            },
                        }],
                        "parameters": {"max_sequence_length": [ctx_len]},
                    },
                    "attrs": {"name": "paged_state"},
                },
                "ple_rows_1": {
                    "op": "core.parameter",
                    "type": {
                        "kind": "tensor", "dtype": "float32",
                        "shape": [{"kind": "fixed", "value": tokens}, {"kind": "fixed", "value": 16}], "layout": {},
                    },
                    "attrs": {"name": "ple_rows_1"},
                },
                "ple_history_1": {
                    "op": "core.parameter",
                    "type": {
                        "kind": "tensor", "dtype": "float32",
                        "shape": [{"kind": "fixed", "value": ple_hist_rows}, {"kind": "fixed", "value": 64}],
                        "layout": {},
                    },
                    "attrs": {"name": "ple_history_1"},
                },
                "o0": {
                    "op": "core.output",
                    "type": {
                        "kind": "tensor", "dtype": "float32",
                        "shape": [{"kind": "fixed", "value": 1}, {"kind": "fixed", "value": 32}], "layout": {},
                    },
                    "attrs": {"name": "logits"},
                },
            },
        }
        serve_plan = {
            "alignment": 256,
            "default_workspace": "workspace",
            "function_map": {"main": {"parameters": [["input_ids", ["b0"]]], "outputs": [["o0", ["b1"]]]}},
            "memory_space_map": {
                "workspace": {"kind": "global", "allocation_scope": "function", "supports_lifetime_reuse": True}
            },
            "zeroed_views": {},
        }
        return {
            "id": pid,
            "tokens": tokens,
            "semantic_hash": hashlib.sha256(pid.encode()).hexdigest(),
            "launch_contract_sha256": "d" * 64,
            "target": "amd-gfx1151",
            "status": "executable",
            "codegen_backend": "cpp",
            "rdata": {
                "leading_image": "assets/rdata_leading.bin",
                "leading_nbytes": len(leading),
                "leading_sha256": files_table["assets/rdata_leading.bin"]["sha256"],
                "tail_image": tail_rel,
                "tail_nbytes": len(tail_bytes),
                "tail_sha256": files_table[tail_rel]["sha256"],
                "segment_nbytes": seg_nbytes,
                "nbytes": seg_nbytes,
            },
            "codegen": {
                "kind": "tir_call_graph_cpp/v1",
                "library": lib_rel,
                "library_sha256": files_table[lib_rel]["sha256"],
                "source_sha256": "e" * 64,
                "num_warps": 4,
                "runtime_binding": {"signature": ["x", "y"], "pools": [], "arguments": []},
            },
            "serve_ir": serve_ir,
            "serve_plan": serve_plan,
        }

    def _write_manifest(p1, p256):
        manifest = {
            "schema": SERVE_ARTIFACT_SCHEMA,
            "status": "executable",
            "target": "amd-gfx1151",
            "codegen_backend": "cpp",
            "artifact_semantic_hash": p1["semantic_hash"],
            "decode_program_id": "s1",
            "shared_leading_rdata": {
                "path": "assets/rdata_leading.bin",
                "nbytes": len(leading),
                "sha256": files_table["assets/rdata_leading.bin"]["sha256"],
            },
            "shared_readonly": {
                "leading_image": "assets/rdata_leading.bin",
                "nbytes": len(leading) + len(tail_s1) + len(tail_s256),
                "leading_nbytes": len(leading),
                "sha256": files_table["assets/rdata_leading.bin"]["sha256"],
            },
            "files": files_table,
            "programs": [p1, p256],
            "semantic_hash": p1["semantic_hash"],
            "launch_contract_sha256": p1["launch_contract_sha256"],
            "codegen": p1["codegen"],
            "serve_ir": p1["serve_ir"],
            "serve_plan": p1["serve_plan"],
        }
        if "host_staging_tables" not in p1["serve_ir"]["metadata"]:
            _add_host_embedding(manifest, root)
        (root / "artifact.json").write_text(json.dumps(manifest, separators=(",", ":")), encoding="utf-8")

    # Missing host_staging descriptor when host_staging_tables is declared -> rejected.
    p1_hs = _make_prog(
        "s1", 1, "programs/s1/rdata_tail.bin", "programs/s1/libflagmega_generated.so", tail_s1,
        with_host_staging_meta=True,
    )
    p256_hs = _make_prog(
        "s256", 256, "programs/s256/rdata_tail.bin", "programs/s256/libflagmega_generated.so", tail_s256,
        with_host_staging_meta=True,
    )
    _write_manifest(p1_hs, p256_hs)
    with pytest.raises(ArtifactError, match="missing its host_staging descriptor"):
        verify_serve_artifact(root, verify_payloads=True)

    # Baseline valid bundle passes.
    p1 = _make_prog("s1", 1, "programs/s1/rdata_tail.bin", "programs/s1/libflagmega_generated.so", tail_s1)
    p256 = _make_prog("s256", 256, "programs/s256/rdata_tail.bin", "programs/s256/libflagmega_generated.so", tail_s256)
    _write_manifest(p1, p256)
    verify_serve_artifact(root, verify_payloads=True)

    # 1. Mismatched context_length -> rejected.
    bad_ctx = _make_prog(
        "s256", 256, "programs/s256/rdata_tail.bin", "programs/s256/libflagmega_generated.so", tail_s256, ctx_len=8192
    )
    _write_manifest(p1, bad_ctx)
    with pytest.raises(ArtifactError, match="context_length"):
        verify_serve_artifact(root, verify_payloads=True)

    # 2. segment_nbytes != leading_nbytes + tail_nbytes -> rejected.
    bad_seg = _make_prog(
        "s256", 256, "programs/s256/rdata_tail.bin", "programs/s256/libflagmega_generated.so", tail_s256,
        seg_override=len(leading) + len(tail_s256) + 64,
    )
    _write_manifest(p1, bad_seg)
    with pytest.raises(ArtifactError, match="readonly split layout"):
        verify_serve_artifact(root, verify_payloads=True)

    # 3. Mismatched RefType state ABI (different KV page count) -> rejected.
    bad_kv = _make_prog(
        "s256", 256, "programs/s256/rdata_tail.bin", "programs/s256/libflagmega_generated.so", tail_s256, kv_pages=512
    )
    _write_manifest(p1, bad_kv)
    with pytest.raises(ArtifactError, match="ref_params"):
        verify_serve_artifact(root, verify_payloads=True)

    # 4. Mismatched PLE history shape -> rejected.
    bad_ple = _make_prog(
        "s256", 256, "programs/s256/rdata_tail.bin", "programs/s256/libflagmega_generated.so", tail_s256,
        ple_hist_rows=16,
    )
    _write_manifest(p1, bad_ple)
    with pytest.raises(ArtifactError, match="ple_history"):
        verify_serve_artifact(root, verify_payloads=True)

    # 5. Export path (write_serve_artifact) also rejects otherwise-valid decode/prefill artifacts
    #    whose context capacity or RefType state ABI disagrees before writing any output.
    from flagmega.artifacts.serve_package import ServeIRModuleProxy, write_serve_artifact

    dec_src = tmp_path / "src_s1"
    pre_src = tmp_path / "src_s256"
    dec_src.mkdir()
    pre_src.mkdir()
    dec_proxy = ServeIRModuleProxy(p1["serve_ir"], p1["serve_plan"])
    bad_kv_proxy = ServeIRModuleProxy(bad_kv["serve_ir"], bad_kv["serve_plan"])
    with pytest.raises(ArtifactError, match="ref_params"):
        write_serve_artifact(
            dec_src,
            tmp_path / "out_bad_export",
            source_manifest={"codegen_backend": "cpp", "target": "amd-gfx1151", "semantic_hash": p1["semantic_hash"]},
            anchor_module=dec_proxy,
            multi_bucket_package=None,
            bucket_runtime_facts={},
            artifact_semantic_hash=p1["semantic_hash"],
            extra_cpp_programs=[(
                "s256",
                pre_src,
                {"codegen_backend": "cpp", "target": "amd-gfx1151", "semantic_hash": bad_kv["semantic_hash"]},
                bad_kv_proxy,
                {},
            )],
        )
    assert not (tmp_path / "out_bad_export").exists()


def test_split_cpp_source_rdata_verifies_tail_digests_and_rejects_source_composed(tmp_path):
    from flagmega.artifacts.rdata import RDATA_INDEX_SCHEMA_V2
    from flagmega.artifacts.serve_package import _verify_source_rdata_for_split
    from flagmega.artifacts.source_layout import SOURCE_LAYOUT_DIGEST, SOURCE_LAYOUT_SCHEMA

    prog = tmp_path / "prog"
    assets = prog / "assets"
    assets.mkdir(parents=True)
    payload = b"\x01" * 1024 + b"\x02" * 256
    img = assets / "rdata.bin"
    img.write_bytes(payload)
    index = {
        "schema": RDATA_INDEX_SCHEMA_V2,
        "image": "rdata.bin",
        "nbytes": len(payload),
        "segment_nbytes": len(payload),
        "chip_count": 1,
        "sha256": hashlib.sha256(payload).hexdigest(),
        "entries": [
            {
                "buffer": "b0",
                "key": "w0",
                "offset": 0,
                "nbytes": 1024,
                "sha256": hashlib.sha256(payload[:1024]).hexdigest(),
            },
            {
                "buffer": "b1",
                "key": "w1",
                "offset": 1024,
                "nbytes": 256,
                "sha256": hashlib.sha256(payload[1024:]).hexdigest(),
            },
        ],
    }
    (assets / "rdata.index.json").write_text(json.dumps(index), encoding="utf-8")

    # Valid source passes verification before split.
    assert _verify_source_rdata_for_split("s256", prog, trust_verified=False)["nbytes"] == len(payload)

    # Same-size corruption in the private tail MUST be caught before splitting.
    corrupted = bytearray(payload)
    corrupted[-1] ^= 0xFF
    img.write_bytes(bytes(corrupted))
    with pytest.raises(ArtifactError):
        _verify_source_rdata_for_split("s256", prog, trust_verified=False)

    # Source-composed rdata layout must be explicitly rejected for split C++ bundles.
    sc_prog = tmp_path / "sc_prog"
    sc_assets = sc_prog / "assets"
    sc_assets.mkdir(parents=True)
    (sc_assets / "rdata.index.json").write_text(
        json.dumps({
            "schema": SOURCE_LAYOUT_SCHEMA,
            "digest_kind": SOURCE_LAYOUT_DIGEST,
            "image": "rdata.bin",
            "nbytes": 0,
            "entries": [],
        }),
        encoding="utf-8",
    )
    with pytest.raises(ArtifactError, match="source-composed rdata layout"):
        _verify_source_rdata_for_split("s256", sc_prog, trust_verified=False)

    # Multi-chip source must be explicitly rejected for split C++ bundles.
    mc_prog = tmp_path / "mc_prog"
    mc_assets = mc_prog / "assets"
    mc_assets.mkdir(parents=True)
    (mc_assets / "rdata.bin").write_bytes(payload)
    (mc_assets / "rdata.index.json").write_text(
        json.dumps({**index, "chip_count": 2}), encoding="utf-8",
    )
    with pytest.raises(ArtifactError, match="multi-chip rdata"):
        _verify_source_rdata_for_split("s256", mc_prog, trust_verified=False)


def test_cpp_serve_verify_hardening_and_host_staging_path_sanitization(tmp_path):
    from flagmega.artifacts.serve_package import (
        SERVE_ARTIFACT_SCHEMA,
        _sanitize_host_staging_tables,
        verify_serve_artifact,
    )

    # Host staging source paths must be stripped before export into serve_ir metadata.
    sanitized = _sanitize_host_staging_tables({
        "dimensions": {"vocab_size": 100},
        "sources": [{"path": "/private/build/host/engram.onnx"}],
        "tables": [{"host_dtype": "float32"}],
    })
    assert "/private/build/host" not in json.dumps(sanitized)
    assert sanitized["sources"] == [{"index": 0}]

    # Single-program C++ serve verification: .so hash checked even with verify_payloads=False,
    # missing library_sha256 rejected, tampered host_staging descriptor rejected via _validate_descriptor.
    root = tmp_path / "single-cpp"
    (root / "assets").mkdir(parents=True)
    so_bytes = b"\x7fELFsingle"
    rdata_bytes = b"\x05" * 128
    (root / "assets" / "libflagmega_generated.so").write_bytes(so_bytes)
    (root / "assets" / "rdata.bin").write_bytes(rdata_bytes)
    so_sha = hashlib.sha256(so_bytes).hexdigest()
    rdata_sha = hashlib.sha256(rdata_bytes).hexdigest()

    base_manifest = {
        "schema": SERVE_ARTIFACT_SCHEMA,
        "status": "executable",
        "target": "amd-gfx1151",
        "codegen_backend": "cpp",
        "artifact_semantic_hash": "a" * 64,
        "semantic_hash": "b" * 64,
        "launch_contract_sha256": "c" * 64,
        "shared_readonly": {"dense_image": "assets/rdata.bin", "nbytes": len(rdata_bytes), "sha256": rdata_sha},
        "files": {
            "assets/libflagmega_generated.so": {"nbytes": len(so_bytes), "sha256": so_sha},
            "assets/rdata.bin": {"nbytes": len(rdata_bytes), "sha256": rdata_sha},
        },
        "codegen": {
            "kind": "cpp",
            "symbol": "entry",
            "library": "assets/libflagmega_generated.so",
            "library_sha256": so_sha,
            "runtime_binding": {},
        },
        "serve_ir": {
            "entry": "main",
            "semantic_hash": "b" * 64,
            "dialect": "tir",
            "stage": "bufferized_tir",
            "metadata": {},
            "function_map": {"main": {"parameters": [], "outputs": []}},
            "node_map": {},
        },
        "serve_plan": {
            "alignment": 256,
            "default_workspace": "workspace",
            "function_map": {"main": {"parameters": [], "outputs": []}},
            "memory_space_map": {},
            "zeroed_views": {},
            "external_buffers": {},
        },
    }
    (root / "artifact.json").write_text(json.dumps(base_manifest), encoding="utf-8")
    verify_serve_artifact(root, verify_payloads=True)

    # Missing library_sha256 must fail.
    bad_lib = json.loads(json.dumps(base_manifest))
    del bad_lib["codegen"]["library_sha256"]
    (root / "artifact.json").write_text(json.dumps(bad_lib), encoding="utf-8")
    with pytest.raises(ArtifactError, match="SHA-256"):
        verify_serve_artifact(root, verify_payloads=True)

    # Tampered host_staging with empty sources must fail _validate_descriptor.
    bad_hs = json.loads(json.dumps(base_manifest))
    bad_hs["host_staging"] = {"schema": "bad", "sources": [], "tables": []}
    (root / "artifact.json").write_text(json.dumps(bad_hs), encoding="utf-8")
    with pytest.raises(ArtifactError):
        verify_serve_artifact(root, verify_payloads=True)

    # Same-size tampered .so MUST be caught even when verify_payloads=False (trust_verified=False).
    (root / "artifact.json").write_text(json.dumps(base_manifest), encoding="utf-8")
    (root / "assets" / "libflagmega_generated.so").write_bytes(b"\x7fELFtamper")
    with pytest.raises(ArtifactError, match="SHA-256 digest mismatch"):
        verify_serve_artifact(root, verify_payloads=False, trust_verified=False)

    # Non-.so-named C++ libraries declared in codegen.library MUST also be hashed when verify_payloads=False.
    (root / "assets" / "libflagmega_generated.so.1").write_bytes(so_bytes)
    alt_manifest = json.loads(json.dumps(base_manifest))
    alt_manifest["codegen"]["library"] = "assets/libflagmega_generated.so.1"
    alt_manifest["files"] = {
        "assets/libflagmega_generated.so.1": {"nbytes": len(so_bytes), "sha256": so_sha},
        "assets/rdata.bin": {"nbytes": len(rdata_bytes), "sha256": rdata_sha},
    }
    (root / "artifact.json").write_text(json.dumps(alt_manifest), encoding="utf-8")
    verify_serve_artifact(root, verify_payloads=False, trust_verified=False)
    (root / "assets" / "libflagmega_generated.so.1").write_bytes(b"\x7fELFtamper")
    with pytest.raises(ArtifactError, match="SHA-256 digest mismatch"):
        verify_serve_artifact(root, verify_payloads=False, trust_verified=False)

    # cpp_programs schema, plan_sha256, entries, and entry_id/signature must match CppProgramLibrary.
    from flagmega.abi.native.program_abi import PROGRAM_SCHEMA, identity as program_identity

    (root / "assets" / "libflagmega_generated.so").write_bytes(so_bytes)
    bad_progs = json.loads(json.dumps(base_manifest))
    bad_progs["codegen"]["cpp_programs"] = {"schema": "bad-schema", "entries": []}
    (root / "artifact.json").write_text(json.dumps(bad_progs), encoding="utf-8")
    with pytest.raises(ArtifactError, match="schema"):
        verify_serve_artifact(root, verify_payloads=True)
    bad_progs["codegen"]["cpp_programs"] = {
        "schema": PROGRAM_SCHEMA,
        "entries": [{"entry_id": 0, "signature": []}],
        "plan_sha256": "0" * 64,
    }
    (root / "artifact.json").write_text(json.dumps(bad_progs), encoding="utf-8")
    with pytest.raises(ArtifactError, match="plan_sha256"):
        verify_serve_artifact(root, verify_payloads=True)
    empty_plan = {"schema": PROGRAM_SCHEMA, "entries": []}
    empty_plan["plan_sha256"] = program_identity(empty_plan)
    bad_progs["codegen"]["cpp_programs"] = empty_plan
    (root / "artifact.json").write_text(json.dumps(bad_progs), encoding="utf-8")
    with pytest.raises(ArtifactError, match="entries"):
        verify_serve_artifact(root, verify_payloads=True)
    no_sig_plan = {"schema": PROGRAM_SCHEMA, "entries": [{"entry_id": 0}]}
    no_sig_plan["plan_sha256"] = program_identity(no_sig_plan)
    bad_progs["codegen"]["cpp_programs"] = no_sig_plan
    (root / "artifact.json").write_text(json.dumps(bad_progs), encoding="utf-8")
    with pytest.raises(ArtifactError, match="signature"):
        verify_serve_artifact(root, verify_payloads=True)
    string_sig = {"schema": PROGRAM_SCHEMA, "entries": [{"entry_id": 0, "signature": "xy"}]}
    string_sig["plan_sha256"] = program_identity(string_sig)
    bad_progs["codegen"]["cpp_programs"] = string_sig
    (root / "artifact.json").write_text(json.dumps(bad_progs), encoding="utf-8")
    with pytest.raises(ArtifactError, match="signature"):
        verify_serve_artifact(root, verify_payloads=True)
    valid_plan = {"schema": PROGRAM_SCHEMA, "entries": [{"entry_id": 0, "signature": []}]}
    valid_plan["plan_sha256"] = program_identity(valid_plan)
    bad_progs["codegen"]["cpp_programs"] = valid_plan
    (root / "artifact.json").write_text(json.dumps(bad_progs), encoding="utf-8")
    verify_serve_artifact(root, verify_payloads=True)


def test_cpp_bundle_runtime_uses_weakrefs_and_propagates_capture_graph():
    from dataclasses import dataclass
    import gc
    from types import SimpleNamespace
    from flagmega.errors import RuntimeContractError
    from flagmega.runtime.programs.cpp_bundle_runtime import HostStagedCppBundleRuntime

    @dataclass
    class _FakeState:
        history: tuple = ()
        next_history: tuple = ()
        context: list = None
        length: int = 0
        kv_mapped_tokens: int = 0

        def __post_init__(self):
            if self.context is None:
                self.context = []

    calls = []

    class _FakeDecode:
        _capacity = 256
        _config = {"vocab_size": 32}
        device = "cpu"
        resource_report = None

        def create_state(self):
            return _FakeState()

        def run_into(self, logits, next_token, input_ids, state, *, stream=None, capture_graph=True, token_value=None):
            calls.append((capture_graph, token_value))

    rt = HostStagedCppBundleRuntime(
        Path("/tmp/fake"), {}, SimpleNamespace(), [(1, _FakeDecode())], leading_nbytes=4096,
    )
    rt._decode_input = SimpleNamespace(fill_=lambda tok: None)
    st = rt.create_state()
    assert id(st) in rt._decode_history_base
    rt.prefill_into(None, None, [7, 8], st, capture_graph=False)
    assert calls == [(False, 7), (False, 8)]
    calls.clear()
    st.length = 255
    with pytest.raises(RuntimeContractError, match="cache capacity"):
        rt.prefill_into(None, None, [7, 8], st)
    assert not calls
    assert st.length == 255
    st.length = 0
    for bad_token in (True, 1.5, -1, 32):
        with pytest.raises(RuntimeContractError, match="valid token IDs"):
            rt.prefill_into(None, None, [7, bad_token], st)
        assert not calls
    del st
    gc.collect()
    assert len(rt._decode_history_base) == 0


def test_publish_mirrors_root_config_json_on_main_branch(tmp_path, monkeypatch):
    import sys
    import types

    art = _create_minimal_serve_artifact(tmp_path / "serve-art")
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    config_payload = '{"architectures": ["Qwen4MoeForConditionalGeneration"], "model_type": "qwen4_moe"}\n'
    (ckpt / "config.json").write_text(config_payload, encoding="utf-8")
    (ckpt / "tokenizer.json").write_text('{"version": "1.0"}\n', encoding="utf-8")
    (ckpt / "tokenizer_config.json").write_text('{"eos_token": "</s>"}\n', encoding="utf-8")

    staged_main_files: dict[str, bytes] = {}

    class _FakeHfApi:
        def __init__(self, *, endpoint=None, token=None):
            self.endpoint = endpoint
            self.token = token

        def create_repo(self, **kwargs):
            return None

        def repo_info(self, **kwargs):
            return types.SimpleNamespace(private=False)

        def create_branch(self, **kwargs):
            return None

        def list_repo_files(self, **kwargs):
            return []

        def upload_large_folder(self, **kwargs):
            return None

        def upload_folder(self, *, folder_path, revision, **kwargs):
            if revision == "main":
                root = Path(folder_path)
                for path in root.rglob("*"):
                    if path.is_file():
                        staged_main_files[path.relative_to(root).as_posix()] = path.read_bytes()

    fake_hf = types.ModuleType("huggingface_hub")
    fake_hf.HfApi = _FakeHfApi
    fake_hf.CommitOperationDelete = lambda **kwargs: kwargs
    fake_hf.hf_hub_download = lambda **kwargs: (_ for _ in ()).throw(FileNotFoundError("no prior index"))
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)

    res = publish_artifact_to_hub(
        art,
        repo_id="FlagRelease/TestModel",
        hardware="nvidia-rtx5060ti",
        quantization="nvfp4",
        checkpoint=ckpt,
        private=False,
        dry_run=False,
    )
    assert res.dry_run is False
    assert "tokenizer/config.json" in staged_main_files
    assert "config.json" in staged_main_files
    assert staged_main_files["config.json"] == staged_main_files["tokenizer/config.json"]


def test_serve_package_preserves_dflash2_metadata_and_rdata_weights():
    from flagmega.artifacts.serve_package import _SERVE_IR_METADATA_KEYS, ServeBufferPlanProxy
    from flagmega.runtime.programs.multi_bucket_runtime import HostStagedMultiBucketRuntime

    for key in (
        "prefill_tap_window",
        "prefill_taps_only",
        "verify_external_head",
        "dflash_head_key",
        "int8_head_weight_layout",
        "sm120_lazy_gdn_commit",
    ):
        assert key in _SERVE_IR_METADATA_KEYS

    plan = ServeBufferPlanProxy(
        {
            "alignment": 256,
            "default_workspace": "workspace",
            "function_map": {},
            "memory_space_map": {},
            "zeroed_views": {},
            "external_buffers": {},
            "rdata_weights": [
                {
                    "weight_key": "lm_head.weight.codes",
                    "storage": "rdata",
                    "alias": None,
                    "shape": [248320, 2048],
                    "strides": [2048, 1],
                    "dtype": "uint8",
                    "offset": 1024,
                    "nbytes": 248320 * 2048,
                }
            ],
        },
        expert_bank_data=None,
    )
    matches = [b for b in plan.buffers if b.weight_key == "lm_head.weight.codes" and b.storage == "rdata"]
    assert len(matches) == 1
    assert matches[0].shape == (248320, 2048)
    assert matches[0].offset == 1024
    assert matches[0].mem_span.nbytes == 248320 * 2048

    stub = HostStagedMultiBucketRuntime.__new__(HostStagedMultiBucketRuntime)
    stub._descriptors = {
        "prefill": {"serve_ir": {"metadata": {"prefill_tap_window": 2048, "prefill_taps_only": False}}}
    }
    stub._runtimes = {}
    assert stub._bucket_metadata("prefill")["prefill_tap_window"] == 2048
    assert stub._prefill_tap_rows(12360, "prefill") == 2048
