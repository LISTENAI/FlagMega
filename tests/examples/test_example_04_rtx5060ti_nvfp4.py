# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU-only CI checks for Example 04 Qwen4-35B-A3B NVFP4 on RTX 5060 Ti (SM120)."""

from __future__ import annotations

import ast
import importlib
import json
import os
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
MEASURED_ARTIFACT_SHA256 = "68f44e75ede8a375bcaf12122de3460b9200d33cce1090a4b349c49c3277fcdc"
MEASURED_KERNELS_SHA256 = "783e3456f8962c4819e2615524446e7b645cf71c7b01e2b5a82ac2ac3c59bca6"
COMMITTED_FIGURES = (
    "comparison-prefill",
    "comparison-decode",
    "comparison-longctx-prefill",
    "comparison-longctx-decode",
    "history",
    "operator-latency",
    "graph-trace",
    "kernel-prefill-gdn-chunked-wy",
    "kernel-prefill-hc8-residual-mma",
    "kernel-prefill-nvfp4-moe-and-dual-bucket",
    "kernel-prefill-q6k-mma",
    "kernel-prefill-qsa-flash-attn",
    "kernel-swimlane-prefill-gdn-chunked-wy",
    "kernel-swimlane-prefill-hc8-residual-mma",
    "kernel-swimlane-prefill-nvfp4-moe-and-dual-bucket",
    "kernel-swimlane-prefill-q6k-mma",
    "kernel-swimlane-prefill-qsa-flash-attn",
)


@pytest.fixture(scope="module")
def published_bundle() -> Path:
    if not any(ARTIFACTS.rglob("*.py")):
        pytest.skip("requires the local RTX 5060 Ti NVFP4 artifact publication")
    return ARTIFACTS


def test_example_files_contain_no_machine_specific_paths() -> None:
    forbidden = re.compile(r"/mnt/home-nas|/home/sunnycase")
    scripts = []
    for directory, subdirs, filenames in os.walk(EXAMPLE):
        subdirs[:] = [name for name in subdirs if name not in {".local", "artifacts"}]
        scripts.extend(Path(directory) / name for name in filenames if name.endswith(".py"))
    assert scripts
    for script in scripts:
        text = script.read_text(encoding="utf-8")
        assert "SPDX-License-Identifier: Apache-2.0" in "\n".join(text.splitlines()[:5]), script
        assert not forbidden.search(text), f"Hardcoded machine path in {script}"
    for doc in (EXAMPLE / "README.md", EXAMPLE / "model.json"):
        assert not forbidden.search(doc.read_text(encoding="utf-8")), f"Hardcoded machine path in {doc}"
    assert not (EXAMPLE / "prefill").exists(), "prefill/ subtree was promoted to the example root"


def test_model_catalog_and_published_manifest_are_consistent() -> None:
    catalog = json.loads((EXAMPLE / "model.json").read_text(encoding="utf-8"))
    assert catalog["schema"] == "flagmega.example-catalog/v1"
    assert catalog["hardware"]["target"] == "nvidia-sm120"
    assert (EXAMPLE / catalog["published_artifact"]).is_file()
    for fig in catalog["figures"]:
        assert (EXAMPLE / fig).is_file(), fig

    manifest = json.loads((ARTIFACTS / "published.json").read_text(encoding="utf-8"))
    entry = manifest["entries"]["."]
    assert entry["target"] == "nvidia-sm120"
    assert entry["files"]["generated/generated_kernels.py"] == MEASURED_KERNELS_SHA256
    assert MEASURED_ARTIFACT_SHA256 in {
        entry.get("artifact_sha256"),
        entry.get("supersedes_artifact_sha256"),
    }

    for rel in (
        "ir/bufferized_tir/final.script",
        "ir/buckets/small_t/bufferized_tir/final.script",
        "ir/buckets/prefill_short/bufferized_tir/final.script",
        "ir/buckets/prefill/bufferized_tir/final.script",
    ):
        assert rel in entry["files"], rel
        tir_script = (ARTIFACTS / rel).read_text(encoding="utf-8")
        assert re.fullmatch(
            r"// FlagMega bufferized_tir stage=bufferized_tir semantic_hash=[0-9a-f]{64}",
            tir_script.splitlines()[0],
        ), rel
        assert "// selections" in tir_script, rel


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


@pytest.mark.parametrize("name", COMMITTED_FIGURES)
def test_committed_figures_exist_and_rerender_when_sources_present(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    svg = FIGURES / f"{name}.svg"
    assert svg.is_file()
    if name == "comparison-prefill":
        svg_text = svg.read_text(encoding="utf-8")
        for token in ("FlagMega", "Basalt", "P=32", "P=128", "P=1024", "P=2048"):
            assert token in svg_text, f"Missing {token!r} in {svg}"
    if name == "comparison-decode":
        svg_text = svg.read_text(encoding="utf-8")
        for token in ("FlagMega", "Basalt", "conv", "prose", "struct"):
            assert token in svg_text, f"Missing {token!r} in {svg}"
    source = FIGURES / "sources" / f"{name}.json"
    if not source.is_file():
        return
    monkeypatch.chdir(tmp_path)
    rendered = render_source(source, tmp_path / f"{name}.svg")
    assert rendered.read_bytes() == svg.read_bytes()


def test_prefill_benchmark_unit_suite_passes() -> None:
    bench_dir = EXAMPLE / "benchmark"
    completed = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(bench_dir / "test_benchmarks.py")],
        cwd=bench_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + "\n" + completed.stderr


@pytest.mark.parametrize(("prefill", "budget_override", "budget"), [
    (False, None, "15560"), (True, None, "15100"), (True, "15000", "15000"),
])
def test_compile_defaults_to_generalized_hybrid_q6k_q8_profile(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, prefill, budget_override, budget,
) -> None:
    script = EXAMPLE / "compile.py"
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    profile = tmp_path / "experts.prof"
    profile.write_text("0 0 1.0\n", encoding="utf-8")
    output = tmp_path / "artifact"
    output.mkdir()
    paths = ["buckets/decode/ir/final.py", "buckets/prefill/ir/final.py"] if prefill else ["ir/final.py"]
    manifest = (
        {"schema": "flagmega.artifact/v3", "buckets": [{"ir_path": path} for path in paths]}
        if prefill else {"schema": "flagmega.artifact/v2", "final_ir": paths[0]}
    )
    (output / "artifact.json").write_text(json.dumps(manifest), encoding="utf-8")

    recorded: list[tuple[list[str], dict[str, str]]] = []

    def fake_run(command, **kwargs):
        recorded.append((list(command), dict(kwargs.get("env") or {})))
        return subprocess.CompletedProcess(command, returncode=0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.delenv("FLAGMEGA_QWEN4_ENABLE_PREFILL", raising=False)
    monkeypatch.setattr(sys, "argv", [
        str(script),
        "--checkpoint", str(checkpoint),
        "--expert-profile", str(profile),
        "--output", str(output),
        *(["--enable-prefill"] if prefill else []),
        *(["--weight-budget-mib", budget_override] if budget_override else []),
    ])
    assert runpy.run_path(str(script))["main"]() == 0
    assert len(recorded) == 2 + len(paths)
    assert [command[4] for command, _ in recorded[1:-1]] == [str(output / path) for path in paths]
    assert recorded[-1][0][3:5] == ["artifact", "verify"]
    compile_cmd, compile_env = recorded[0]
    assert "compile" in compile_cmd
    assert "--target" in compile_cmd and compile_cmd[compile_cmd.index("--target") + 1] == "nvidia-sm120"
    assert "--placement" in compile_cmd and compile_cmd[compile_cmd.index("--placement") + 1] == "x=1/b"
    assert compile_env["FLAGMEGA_QWEN4_HYBRID_Q6K_Q8"] == "1"
    assert compile_env["FLAGMEGA_QWEN4_SM120_DECODE_TUNING"] == "1"
    assert compile_env["FLAGMEGA_QWEN4_DYNAMIC_EXPERT_SLOTS"] == "24"
    assert compile_env["FLAGMEGA_QWEN4_WEIGHT_BUDGET_MIB"] == budget
    assert compile_env.get("FLAGMEGA_QWEN4_ENABLE_PREFILL") == ("1" if prefill else None)
    assert "FLAGMEGA_HOST_Q8_CACHE_DIR" in compile_env


def test_dflash2_compile_preserves_requested_prefill_capacity(monkeypatch, tmp_path):
    script = EXAMPLE / "compile.py"
    output = tmp_path / "artifact"
    output.mkdir()
    manifest = {"schema": "flagmega.artifact/v2", "final_ir": "ir/final.py"}
    (output / "artifact.json").write_text(json.dumps(manifest), encoding="utf-8")

    environments = []

    def fake_run(command, **kwargs):
        environments.append(kwargs["env"])
        return subprocess.CompletedProcess(command, returncode=0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setenv("FLAGMEGA_QWEN4_PREFILL_MAX_TOKENS", "8192")
    monkeypatch.setattr(sys, "argv", [
        str(script), "--checkpoint", str(tmp_path), "--output", str(output), "--enable-dflash2-verify",
    ])
    assert runpy.run_path(str(script))["main"]() == 0
    assert environments[0]["FLAGMEGA_QWEN4_PREFILL_MAX_TOKENS"] == "8192"
