# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks for Example 04 Qwen4-35B-A3B NVFP4 on RTX 5060 Ti (SM120)."""

from __future__ import annotations

import ast
import importlib
import json
import re
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

from flagmega.optimize.artifacts import verify_published
from flagmega.optimize.figures import render_source

REPO = Path(__file__).resolve().parents[2]
EXAMPLE = REPO / "examples" / "04-qwen4-35b-a3b" / "nvidia-rtx5060ti-nvfp4"
ARTIFACTS = EXAMPLE / "artifacts"
FIGURES = EXAMPLE / "figures"
MEASURED_ARTIFACT_SHA256 = "f78223acd8b8308c5d8608c013c729823f087a50a304ac13b725cc47cf7efd15"
MEASURED_KERNELS_SHA256 = "6bdf217cf94185880b650fb3fea7e321feee25aef4d49f60d4c316ef6edf6ee0"


@pytest.fixture(scope="module")
def published_bundle() -> Path:
    if not any(ARTIFACTS.rglob("*.py")):
        pytest.skip("requires the local RTX 5060 Ti NVFP4 artifact publication")
    return ARTIFACTS


@pytest.fixture(scope="module")
def figure_sources() -> Path:
    sources = FIGURES / "sources"
    if not any(sources.glob("*.json")):
        pytest.skip("requires the local RTX 5060 Ti NVFP4 figure publication")
    return sources


def test_example_scripts_contain_no_machine_specific_paths() -> None:
    forbidden = re.compile(r"/mnt/home-nas|/home/sunnycase")
    scripts = [
        path for path in EXAMPLE.rglob("*.py")
        if ".local" not in path.parts and "artifacts" not in path.parts
    ]
    assert scripts
    for script in scripts:
        text = script.read_text(encoding="utf-8")
        assert "SPDX-License-Identifier: Apache-2.0" in "\n".join(text.splitlines()[:5]), script
        assert not forbidden.search(text), f"Hardcoded machine path in {script}"


def test_published_manifest_and_bufferized_tir_are_consistent() -> None:
    manifest = json.loads((ARTIFACTS / "published.json").read_text(encoding="utf-8"))
    entry = manifest["entries"]["."]
    assert entry["target"] == "nvidia-sm120"
    assert entry["files"]["generated/generated_kernels.py"] == MEASURED_KERNELS_SHA256
    assert MEASURED_ARTIFACT_SHA256 in {
        entry.get("artifact_sha256"),
        entry.get("supersedes_artifact_sha256"),
    }

    tir_script = (ARTIFACTS / "ir" / "bufferized_tir" / "final.script").read_text(encoding="utf-8")
    assert re.fullmatch(
        r"// FlagMega bufferized_tir stage=bufferized_tir semantic_hash=[0-9a-f]{64}",
        tir_script.splitlines()[0],
    )
    assert "// selections" in tir_script


def test_publication_matches_the_measured_artifact(published_bundle: Path) -> None:
    assert verify_published(
        published_bundle,
        expected_best_sha256=MEASURED_ARTIFACT_SHA256,
        allow_superseded=True,
    ) == []


def test_published_kernel_helper_imports_resolve(published_bundle: Path) -> None:
    path = published_bundle / "generated" / "generated_kernels.py"
    imports = [
        node for node in ast.walk(ast.parse(path.read_bytes(), filename=str(path)))
        if isinstance(node, ast.ImportFrom) and node.level == 0
        and node.module and node.module.startswith("flagmega.")
    ]
    assert imports
    for node in imports:
        module = importlib.import_module(node.module)
        for symbol in node.names:
            assert getattr(module, symbol.name) is not None, (node.module, symbol.name)


@pytest.mark.parametrize("name", ("comparison", "history", "operator-latency"))
def test_committed_figures_exist_and_rerender_when_sources_present(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert (FIGURES / "graph-trace.svg").is_file()
    svg = FIGURES / f"{name}.svg"
    assert svg.is_file()
    source = FIGURES / "sources" / f"{name}.json"
    if not source.is_file():
        return
    monkeypatch.chdir(tmp_path)
    rendered = render_source(source, tmp_path / f"{name}.svg")
    assert rendered.read_bytes() == svg.read_bytes()


def test_compile_defaults_to_generalized_hybrid_q6k_q8_profile(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    script = EXAMPLE / "compile.py"
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    profile = tmp_path / "experts.prof"
    profile.write_text("0 0 1.0\n", encoding="utf-8")
    output = tmp_path / "artifact"
    (output / "ir").mkdir(parents=True)
    (output / "ir" / "final.py").write_text("# stub\n", encoding="utf-8")
    (output / "artifact.json").write_text(json.dumps({"final_ir": "ir/final.py"}), encoding="utf-8")

    recorded: list[tuple[list[str], dict[str, str]]] = []

    def fake_run(command, **kwargs):
        recorded.append((list(command), dict(kwargs.get("env") or {})))
        return subprocess.CompletedProcess(command, returncode=0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(sys, "argv", [
        str(script),
        "--checkpoint", str(checkpoint),
        "--expert-profile", str(profile),
        "--output", str(output),
    ])
    assert runpy.run_path(str(script))["main"]() == 0
    assert len(recorded) == 3
    compile_cmd, compile_env = recorded[0]
    assert "compile" in compile_cmd
    assert "--target" in compile_cmd and compile_cmd[compile_cmd.index("--target") + 1] == "nvidia-sm120"
    assert "--placement" in compile_cmd and compile_cmd[compile_cmd.index("--placement") + 1] == "x=1/b"
    assert compile_env["FLAGMEGA_QWEN4_HYBRID_Q6K_Q8"] == "1"
    assert compile_env["FLAGMEGA_QWEN4_SM120_DECODE_TUNING"] == "1"
    assert compile_env["FLAGMEGA_QWEN4_DYNAMIC_EXPERT_SLOTS"] == "24"
    assert compile_env["FLAGMEGA_QWEN4_WEIGHT_BUDGET_MIB"] == "15560"
    assert "FLAGMEGA_HOST_Q8_CACHE_DIR" in compile_env
