# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import json
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from flagmega import ir
from flagmega.artifacts import verify_artifact, write_artifact, write_multi_bucket_artifact
from flagmega.compiler import Compiler
from flagmega.errors import ArtifactError
from flagmega.io.checkpoint_storage import SafetensorsStorage
from flagmega.options import CompileOptions
from tests.runtime.test_dynamic_shape_triton_e2e import HIDDEN, VOCAB, cli


class MultiBucketModel(ir.Module):
    def forward(self):
        tokens = ir.DimVar("tokens", 1, 64)
        ids = self.input("input_ids", ir.tensor_type("int64", (tokens,)), id="input_ids")
        embedding = self.weight("embedding", ir.tensor_type("bfloat16", (VOCAB, HIDDEN)), source="checkpoint", key="embedding")
        scale = self.weight("scale", ir.tensor_type("bfloat16", (HIDDEN,)), source="checkpoint", key="scale")
        weight = self.weight("weight", ir.tensor_type("bfloat16", (HIDDEN, HIDDEN)), source="checkpoint", key="weight")
        residual = ir.F.nn.embedding(ids, embedding, padding_idx=None, name="lookup")
        norm = ir.F.nn.rms_norm(residual, scale, epsilon=1e-5, name="norm")
        product = ir.F.math.matmul(norm, weight, transpose_b=True, name="product")
        activation = ir.F.math.silu(product, name="activation")
        result = ir.F.math.add(activation, residual, name="result")
        self.function("main", (ids,), (result,))


def imported_model():
    module = MultiBucketModel(dialect="high_level", stage="imported", entry="main").build()
    declaration = {
        "schema": "flagmega.shape-bucket/v2", "enable": True,
        "variables": {"tokens": {"min": 1, "max": 64}},
        "buckets": [
            {"id": "decode", "ranges": {"tokens": [1, 1]}, "execution_mode": "cuda_graph"},
            {"id": "small", "ranges": {"tokens": [2, 16]}},
            {"id": "medium", "ranges": {"tokens": [17, 64]}},
        ],
    }
    return replace(module, metadata={**module.metadata, "shape_bucket": declaration})


@pytest.fixture(scope="module")
def compiled_buckets():
    return Compiler(CompileOptions(target="nvidia-sm120", codegen_backend="triton")).compile_buckets(imported_model())


@pytest.fixture(scope="module")
def multi_bucket_artifact(compiled_buckets, tmp_path_factory):
    import torch
    from safetensors.torch import save_file

    work = tmp_path_factory.mktemp("multi_bucket")
    source = ir.emit_module(compiled_buckets.source_module, work / "imported.py")
    cli("verify", source, "--expect-stage", "imported", "--expect-dialect", "high_level")
    rng = torch.Generator().manual_seed(8130)
    weights = {
        "embedding": torch.randn(VOCAB, HIDDEN, generator=rng).to(torch.bfloat16),
        "scale": torch.rand(HIDDEN, generator=rng).add(0.5).to(torch.bfloat16),
        "weight": (torch.randn(HIDDEN, HIDDEN, generator=rng) / HIDDEN**0.5).to(torch.bfloat16),
    }
    storage = work / "weights.safetensors"
    save_file(weights, storage)
    artifact = write_multi_bucket_artifact(
        compiled_buckets, work / "artifact", target="nvidia-sm120", checkpoint=SafetensorsStorage(storage),
    )
    cli("artifact", "verify", artifact)
    return artifact, compiled_buckets.source_module, weights


def test_compile_bucket_fanout(compiled_buckets):
    assert tuple(bucket.spec.id for bucket in compiled_buckets.buckets) == ("decode", "small", "medium")
    assert compiled_buckets.anchor_bucket_id == "medium"
    for bucket, expected in zip(compiled_buckets.buckets, (1, (2, 16), (17, 64)), strict=True):
        tokens = bucket.module.node_map["input_ids"].type.shape[0]
        if isinstance(expected, int):
            assert isinstance(tokens, ir.DimConst) and tokens.fixed_value == expected
        else:
            assert isinstance(tokens, ir.DimVar) and (tokens.minimum, tokens.maximum) == expected


def test_multi_bucket_layout(multi_bucket_artifact):
    artifact, _, _ = multi_bucket_artifact
    manifest, _ = verify_artifact(artifact)
    assert manifest["schema"] == "flagmega.artifact/v3"
    assert list(artifact.rglob("rdata.bin")) == [artifact / "assets/rdata.bin"]
    assert list(artifact.rglob("rdata.index.json")) == [artifact / "assets/rdata.index.json"]
    assert {p.name for p in (artifact / "buckets").iterdir()} == {"decode", "small", "medium"}
    assert manifest["max_workspace_nbytes"] == max(bucket["workspace_nbytes"] for bucket in manifest["buckets"])
    for bucket in manifest["buckets"]:
        package = artifact / "buckets" / bucket["id"]
        assert all((package / path).is_file() for path in (
            "ir/final.py", "ir/final.script", "package_abi.json", "program_abi.json",
        ))
        assert (artifact / bucket["codegen"]["source"]).parent == artifact / "programs"
    sources = list((artifact / "programs").glob("*.py"))
    assert len(sources) == len({source.read_bytes() for source in sources})


def test_v2_artifact_still_verifies_and_loads(multi_bucket_artifact, compiled_buckets, tmp_path):
    from flagmega.runtime import load

    artifact, _, _ = multi_bucket_artifact
    checkpoint = SafetensorsStorage(artifact.parent / "weights.safetensors")
    older = write_artifact(compiled_buckets.anchor.module, tmp_path / "v2", target="nvidia-sm120",
                           checkpoint=checkpoint, emit_executable=True)
    cli("artifact", "verify", older)
    manifest, _ = verify_artifact(older)
    assert manifest["schema"] == "flagmega.artifact/v2"
    with load(older) as runtime:
        assert runtime.runtime_binding["runtime_dim_symbols"] == ["tokens"]


@pytest.mark.parametrize(("tamper", "message"), [
    ("source", "hash does not match"),
    ("abi", "hash does not match"),
    ("ranges", "descriptor disagrees"),
    ("launch", "descriptor disagrees"),
    ("rdata", "Pinned readonly layout"),
])
def test_verification_rejects_tampered_bucket(
    multi_bucket_artifact, compiled_buckets, tmp_path, tamper, message,
):
    artifact = Path(shutil.copytree(multi_bucket_artifact[0], tmp_path / "tampered"))
    manifest_path = artifact / "artifact.json"
    manifest = json.loads(manifest_path.read_text())
    bucket = manifest["buckets"][1]
    if tamper in {"source", "abi"}:
        kind = "codegen.source" if tamper == "source" else "abi.package"
        section = next(section for section in bucket["sections"] if section["name"] == kind)
        path = artifact / section["path"]
        contents = path.read_bytes()
        path.write_bytes(bytes([contents[0] ^ 1]) + contents[1:])
    elif tamper == "ranges":
        bucket["ranges"]["tokens"] = [2, 15]
    elif tamper == "launch":
        bucket["launch_contract_sha256"] = "0" * 64
    else:
        # Re-emit the modified IR and its codegen to keep all individual
        # sections self-consistent. The cross-bucket comparison must fail.
        from flagmega.artifacts.module import _write_bucket_package
        from flagmega.artifacts.readonly_layout import relocate_readonly
        from flagmega.codegen.triton.backend import TritonCodegenBackend

        compiled = compiled_buckets.buckets[1]
        pinned = compiled_buckets.pinned_readonly_plan
        offsets = {owner.buffer.id: owner.buffer.offset for owner in pinned.owners}
        first, second = [owner.buffer.id for owner in pinned.owners if owner.buffer.nbytes == 256]
        offsets[first], offsets[second] = offsets[second], offsets[first]
        relocated = relocate_readonly(compiled.module, offsets, nbytes=pinned.segment_nbytes)
        changed = replace(compiled, result=replace(compiled.result, module=relocated))
        manifest["buckets"][1] = _write_bucket_package(artifact, changed, TritonCodegenBackend(), "nvidia-sm120", {})
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ArtifactError, match=message):
        verify_artifact(artifact)
    process = subprocess.run([sys.executable, "-m", "flagmega", "artifact", "verify", str(artifact), "--json"],
                             capture_output=True, text=True)
    assert process.returncode == 50, (process.stdout, process.stderr)
    assert message in process.stdout + process.stderr


def test_bucket_subset_keeps_declaration_order_and_early_boundary():
    source = imported_model()
    result = Compiler(CompileOptions(target="nvidia-sm120")).compile_buckets(
        source, buckets=(2, "decode"), stop_after="packed",
    )
    assert [bucket.spec.id for bucket in result.buckets] == ["decode", "medium"]
    assert all(bucket.module.stage == "packed" for bucket in result.buckets)
    assert result.locked_constant_chip_sbps is None
    assert result.pinned_readonly_plan is None


@pytest.mark.parametrize("declare_disabled", [False, True])
def test_unbucketed_dynamic_artifact(declare_disabled, tmp_path):
    metadata = {}
    if declare_disabled:
        metadata["shape_bucket"] = {
            "schema": "flagmega.shape-bucket/v2", "enable": False,
            "buckets": [{"id": "point", "ranges": {"tokens": [1, 1]}}],
        }
    builder = ir.IRBuilder(dialect="high_level", stage="imported", metadata=metadata)
    tensor = ir.tensor_type("bfloat16", (ir.DimVar("tokens", 1, 64), HIDDEN))
    x = builder.var("x", tensor, id="x")
    y = builder.call("math.silu", (x,), tensor, id="y")
    builder.function("main", (x,), (y,))
    result = Compiler(CompileOptions(target="nvidia-sm120", codegen_backend="triton")).compile_buckets(
        builder.build(entry="main"),
    )
    artifact = write_multi_bucket_artifact(result, tmp_path / "unbucketed", target="nvidia-sm120")
    manifest, _ = verify_artifact(artifact)
    assert manifest["shape_bucket"]["enable"] is False
    bucket, = manifest["buckets"]
    assert bucket["runtime_dim_symbols"] == ["tokens"]
    assert bucket["ranges"] == {"tokens": [1, 64]}
    assert bucket["execution_mode"] == "eager_dynamic"
    assert manifest["shared_readonly"]["segment_nbytes"] == 0


@pytest.mark.parametrize(("tamper", "message"), [
    ("no_specialization_guard", "must disable runtime dimension specialization"),
    ("static_grid", "Generated runtime grid differs from the verified task expression"),
])
def test_verification_rejects_rehashed_dynamic_source(multi_bucket_artifact, tmp_path, tamper, message):
    import hashlib
    import re

    artifact = Path(shutil.copytree(multi_bucket_artifact[0], tmp_path / "tampered"))
    manifest_path = artifact / "artifact.json"
    manifest = json.loads(manifest_path.read_text())
    bucket = manifest["buckets"][1]
    codegen = bucket["codegen"]
    old = codegen["source"]
    payload = (artifact / old).read_text()
    if tamper == "no_specialization_guard":
        amended = payload.replace("do_not_specialize=['dim_tokens']", "do_not_specialize=[]")
    else:
        amended = re.sub(r"(def _flagmega_grid_\w+\(dim_tokens: int\):\n)    return .*",
                         r"\1    return (64, 1, 1)", payload)
    assert amended != payload
    data = amended.encode()
    digest = hashlib.sha256(data).hexdigest()
    new_path = f"programs/{digest}.py"
    (artifact / new_path).write_bytes(data)
    codegen.update(source=new_path, source_sha256=digest)
    for record in codegen.get("program_sources", ()):
        if record["source"] == old:
            record.update(source=new_path, source_sha256=digest)
    for section in bucket["sections"]:
        if section["path"] == old:
            section.update(path=new_path, sha256=digest, nbytes=len(data))
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ArtifactError, match=message):
        verify_artifact(artifact)


def test_refresh_codegen_retains_v3_readonly_and_bucket_ir(multi_bucket_artifact, tmp_path, monkeypatch):
    from jinja2 import ChoiceLoader, DictLoader

    from flagmega.artifacts import module as artifact_module
    from flagmega.codegen.triton.templates import TritonTemplateRegistry

    source, _, _ = multi_bucket_artifact
    artifact = shutil.copytree(source, tmp_path / "refresh")
    before, _ = verify_artifact(artifact)
    original = TritonTemplateRegistry.__init__

    def templates(self, *args, **kwargs):
        original(self, *args, **kwargs)
        loader = self.environment.loader
        module = loader.get_source(self.environment, "module.py.jinja")[0]
        self.environment.loader = ChoiceLoader([DictLoader({"module.py.jinja": "# refreshed\n" + module}), loader])

    monkeypatch.setattr(TritonTemplateRegistry, "__init__", templates)
    monkeypatch.setattr(artifact_module, "pack_rdata", lambda *a, **k: pytest.fail("repacked shared readonly"))
    monkeypatch.setattr(artifact_module, "emit_module", lambda *a, **k: pytest.fail("rewrote unchanged bucket IR"))
    assert artifact_module.refresh_artifact_codegen(artifact) == artifact
    after, _ = verify_artifact(artifact)
    assert after["shared_readonly"] == before["shared_readonly"]
    assert after["sections"] == before["sections"]
    for old, new in zip(before["buckets"], after["buckets"], strict=True):
        assert new["semantic_hash"] == old["semantic_hash"]
        assert new["workspace_pools"] == old["workspace_pools"]
        assert new["codegen"]["source_sha256"] != old["codegen"]["source_sha256"]
        assert (artifact / old["codegen"]["source"]).is_file()
