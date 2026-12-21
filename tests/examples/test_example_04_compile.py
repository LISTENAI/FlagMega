# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import ast
import importlib
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

from flagmega.optimize.artifacts import verify_published


EXAMPLE = (
    Path(__file__).resolve().parents[2]
    / "examples"
    / "04-qwen4-35b-a3b"
    / "nvidia-h800-iq4"
)


@pytest.fixture
def published_bundle():
    bundle = EXAMPLE / "artifacts"
    if not any(bundle.rglob("*.py")):
        pytest.skip("requires the local H800 artifact publication")
    return bundle


def test_h800_publication_matches_the_canonical_artifact(published_bundle):
    assert verify_published(
        published_bundle,
        expected_best_sha256="f5f9afa467952f1f93d15e47618aee9f5d1465130a71ed0273a8c6e675a037c7",
        allow_superseded=False,
    ) == []


def test_h800_published_kernel_helper_imports_resolve(published_bundle):
    path = published_bundle / "generated/generated_kernels.py"
    imports = [
        node for node in ast.walk(ast.parse(path.read_bytes(), filename=str(path)))
        if isinstance(node, ast.ImportFrom) and node.level == 0
        and node.module and node.module.startswith("flagmega.")
    ]
    assert imports
    for node in imports:
        assert node.module.startswith("flagmega.runtime.backends.triton.kernels.")
        module = importlib.import_module(node.module)
        for symbol in node.names:
            assert getattr(module, symbol.name) is not None, (node.module, symbol.name)


def test_perf_case_uses_the_local_job_directory(tmp_path):
    script = runpy.run_path(str(EXAMPLE / "tools/perf_case.py"))
    default_cases_path = script["default_cases_path"]
    assert script["DEFAULT_CASES"] == default_cases_path()

    pinned_cases = Path("optimize/jobs/j1796672432-c722/cases.json")
    local_cases = tmp_path / ".local" / pinned_cases
    legacy_cases = tmp_path / pinned_cases
    assert default_cases_path(tmp_path) == local_cases

    legacy_cases.parent.mkdir(parents=True)
    legacy_cases.touch()
    assert default_cases_path(tmp_path) == local_cases

    local_cases.parent.mkdir(parents=True)
    local_cases.touch()
    assert default_cases_path(tmp_path) == local_cases


def test_propose_tir_starts_from_explicit_ir_and_propagates_review_required(monkeypatch, tmp_path):
    script = EXAMPLE / "compile.py"
    checkpoint = tmp_path / "model.gguf"
    output = tmp_path / "artifact"
    ir = tmp_path / "trusted_boundary.py"
    ir.touch()
    monkeypatch.setattr(sys, "argv", [
        str(script), "--checkpoint", str(checkpoint), "--output", str(output), "--ir", str(ir),
    ])
    commands = []

    def run(command, **kwargs):
        commands.append(command[3:])
        return subprocess.CompletedProcess(command, returncode=30)

    monkeypatch.setattr(subprocess, "run", run)

    assert runpy.run_path(str(script))["main"]() == 30
    assert len(commands) == 1
    [command] = commands
    assert command[0] == "compile"
    assert command[command.index("--input") + 1] == str(ir)
    assert command[command.index("--stop-after") + 1] == "propose-tir"
    assert "--model" not in command
    assert "--checkpoint" not in command
    assert "--placement" not in command


def test_tuned_h800_compile_explains_how_to_supply_missing_ir(monkeypatch, tmp_path, capsys):
    script = EXAMPLE / "compile.py"
    ir = tmp_path / "missing.py"
    monkeypatch.setattr(sys, "argv", [
        str(script), "--checkpoint", "model.gguf", "--output", "out", "--ir", str(ir),
    ])
    with pytest.raises(SystemExit) as error:
        runpy.run_path(str(script))["main"]()
    assert error.value.code == 2
    assert f"missing decision input {ir}" in capsys.readouterr().err


def test_h800_baseline_compile_uses_decode_bucket(monkeypatch, tmp_path):
    script = EXAMPLE / "compile.py"
    output = tmp_path / "artifact"
    monkeypatch.setattr(sys, "argv", [
        str(script), "--checkpoint", "model.gguf", "--output", str(output), "--decisions", "none",
    ])
    commands = []

    def run(command, **kwargs):
        commands.append(command[3:])
        return subprocess.CompletedProcess(command, returncode=0)

    monkeypatch.setattr(subprocess, "run", run)

    assert runpy.run_path(str(script))["main"]() == 0
    compile_command, verify_command = commands
    assert compile_command[0] == "compile"
    assert "--mode" not in compile_command
    assert compile_command[compile_command.index("--bucket") + 1] == "decode"
    assert verify_command == ["artifact", "verify", str(output)]
