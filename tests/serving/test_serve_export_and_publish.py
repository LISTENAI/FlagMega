# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for minimal serve-only binary artifact verification and Hub publishing."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from flagmega.artifacts.serve_package import SERVE_ARTIFACT_SCHEMA, verify_serve_artifact
from flagmega.errors import ArtifactError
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
