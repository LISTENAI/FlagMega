# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import json
from copy import deepcopy

import pytest

from flagmega.abi.package.launch_attestation import DIGEST_FIELD
from flagmega.artifacts import load_artifact, write_artifact
from flagmega.cli import main
from flagmega.errors import ArtifactError
from tests.architecture.test_runtime_compiler_isolation import _compile_elementwise


@pytest.fixture
def artifact(tmp_path):
    return write_artifact(_compile_elementwise(), tmp_path / "artifact", target="nvidia-sm90", emit_executable=True)


def test_grid_must_match_final_ir(artifact):
    path = artifact / "artifact.json"
    manifest = json.loads(path.read_text())
    codegen = manifest["codegen"]
    codegen["grid"] = [999, 1, 1]
    path.write_text(json.dumps(manifest))
    with pytest.raises(ArtifactError, match="grid"):
        load_artifact(artifact)
    assert main(["artifact", "verify", str(artifact), "--json"]) == 50


@pytest.mark.parametrize("field", ["codegen_backend", "package_abi", "abi.package", "abi.programs", DIGEST_FIELD])
def test_builtin_artifact_requires_complete_abi(artifact, field):
    path = artifact / "artifact.json"
    manifest = json.loads(path.read_text())
    if field == DIGEST_FIELD:
        manifest["codegen"].pop(field)
    elif field.startswith("abi."):
        manifest["sections"] = [section for section in manifest["sections"] if section["name"] != field]
    else:
        manifest.pop(field)
    path.write_text(json.dumps(manifest))

    with pytest.raises(ArtifactError, match="codegen_backend|package_abi|abi.package|abi.programs"):
        load_artifact(artifact)
    assert main(["artifact", "verify", str(artifact), "--json"]) == 50


def test_verify_cli_invokes_registered_backend(artifact, monkeypatch):
    from flagmega.hosting.compiler_host import default_compiler_host

    backend = default_compiler_host().codegen_backends.get("triton")
    calls = []
    for name in ("verify_manifest_codegen", "verify_artifact_module"):
        def verify(*args, original=getattr(backend, name), name=name):
            calls.append(name)
            return original(*args)

        monkeypatch.setattr(backend, name, verify)
    assert main(["artifact", "verify", str(artifact), "--json"]) == 0
    assert calls == ["verify_manifest_codegen", "verify_artifact_module"]


def strip_program_attestation(manifest):
    manifest.pop("package_abi")
    manifest["codegen"].pop(DIGEST_FIELD)
    manifest["sections"] = [s for s in manifest["sections"] if s["name"] not in {"abi.package", "abi.programs"}]


@pytest.mark.parametrize("kind", ["shared", "mesh", "structured", "mesh-dag", "launch-options"])
def test_program_variants_require_attestation_and_check_typed_launches(tmp_path, kind):
    from flagmega.compiler import Compiler
    from flagmega.runtime import load
    from flagmega.runtime.programs.kernel_programs import verified_option_programs
    from tests.codegen.triton.test_kernel_programs import compile_programs
    from tests.codegen.triton.test_shared_program_entries import compile_repeated_stages
    from tests.compiler.test_execution_mesh_dag import compile_mesh_fork
    from tests.compiler.test_execution_mesh_programs import compile_graph
    from tests.passes.auto_distributed.test_loop_yield_reshard import mixed_loop

    builders = {
        "shared": compile_repeated_stages,
        "mesh": compile_graph,
        "structured": lambda: Compiler().compile(mixed_loop(1)).module,
        "mesh-dag": compile_mesh_fork,
        "launch-options": lambda: compile_programs(packed=True, dependencies=((), ()), launch_pdl=True),
    }
    module = builders[kind]()
    artifact = write_artifact(module, tmp_path / "artifact", target="nvidia-sm90", emit_executable=True)
    path = artifact / "artifact.json"
    manifest = json.loads(path.read_text())
    incomplete = deepcopy(manifest)
    strip_program_attestation(incomplete)
    path.write_text(json.dumps(incomplete))
    with pytest.raises(ArtifactError, match="package_abi"):
        load_artifact(artifact)
    assert main(["artifact", "verify", str(artifact), "--json"]) == 50
    path.write_text(json.dumps(manifest))
    load_artifact(artifact)
    assert main(["artifact", "verify", str(artifact), "--json"]) == 0

    runtime = load(artifact)
    assert runtime._kernel_launch_specs()
    if kind == "launch-options":
        for field, bad_value in [("launch_pdl", False), ("grid", [999, 1, 1]), ("depends_on", ["other"])]:
            altered = deepcopy(runtime.codegen)
            altered["kernels"][0][field] = bad_value
            with pytest.raises(ArtifactError):
                verified_option_programs(altered, runtime.kernels, module)
    manifest["codegen"]["kernels"][0]["num_warps"] = 3
    path.write_text(json.dumps(manifest))
    with pytest.raises(ArtifactError):
        load_artifact(artifact)
    assert main(["artifact", "verify", str(artifact), "--json"]) == 50
