# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks for example 01 compiler artifacts and benchmark harness."""

from __future__ import annotations

import ast
import json
import re
import runpy
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

import flagmega as fm
from flagmega.ir.serde.printer import text_source
from flagmega.optimize.artifacts import verify_published

REPO = Path(__file__).resolve().parents[2]
EXAMPLE = REPO / "examples" / "01-llama3.2-1b" / "nvidia-h800-bf16"
ARTIFACTS = EXAMPLE / "artifacts"
BUFFERIZED_TIR = ARTIFACTS / "ir" / "bufferized_tir" / "final.script"
PUBLISHED_BEST_SHA256 = "a3f89cb758a3694acbce947134a38b2385d5927efbd45ae1f227a5f69e23c77a"

EXPECTED_SELECTIONS = {
    "tir.token_embedding": "tir.embedding.decode_sm90_pdl",
    "tir.main_rotary_embedding": "semantic.nn.rotary_embedding",
    "tir.decode_layer_qkv_projection": "tir.rms_qkv_proj.sm90_pdl",
    "tir.decode_layer_paged_attention_unpacked.gqa": "tir.rope_kv_cache_gqa_decode.sm90_pdl",
    "tir.logits_argmax": "tir.sm90_pdl_gemv.rms_lm_head_argmax",
    "tir.decode_layer_after_attention": "tir.sm90_pdl_gemv.residual_short",
    "tir.decode_layer_mlp_gate_up": "tir.sm90_pdl_gemv.rms_dense_matmul_glu",
    "tir.decode_layer_output": "tir.sm90_pdl_gemv.residual_long",
}


def _selection_records(source: str) -> list[tuple[str, str, str, str]]:
    marker = "// selections"
    assert source.count(marker) == 1
    section = source.split(marker, 1)[1]
    records: list[tuple[str, str, str, str]] = []
    for line in section.splitlines():
        if not line.startswith("T.Select("):
            continue
        call = ast.parse(line, mode="eval").body
        assert isinstance(call, ast.Call)
        point_id, candidate_id = (ast.literal_eval(arg) for arg in call.args)
        keywords = {keyword.arg: ast.literal_eval(keyword.value) for keyword in call.keywords}
        records.append((point_id, candidate_id, keywords["origin"], keywords["policy"]))
    return records


def _top_level_assignments(tree: ast.Module) -> dict[str, ast.expr]:
    assignments: dict[str, ast.expr] = {}
    for statement in tree.body:
        if not isinstance(statement, ast.Assign):
            continue
        for target in statement.targets:
            if isinstance(target, ast.Name):
                assignments[target.id] = statement.value
    return assignments


@pytest.fixture(scope="module")
def published_bundle() -> Path:
    if not any(ARTIFACTS.rglob("*.py")):
        pytest.skip("requires the local H800 BF16 artifact publication")
    return ARTIFACTS


def test_example_01_directory_layout_keeps_root_clean() -> None:
    entries = {entry.name for entry in EXAMPLE.iterdir() if entry.name not in {".local", "__pycache__"}}
    assert entries == {".gitignore", "README.md", "compile.py", "model.json", "artifacts", "benchmark", "figures"}
    for name in ("benchmark.py", "benchmark_sota.py", "measure_e2e.py", "numerics.py",
                 "prompts.json", "reference_ppl.json", "sota_per_op_bench.py"):
        assert (EXAMPLE / "benchmark" / name).is_file(), name
    kernel_scripts = sorted((EXAMPLE / "benchmark" / "kernels").glob("bench_*.py"))
    assert len(kernel_scripts) == 8
    for script in kernel_scripts:
        ast.parse(script.read_bytes(), filename=str(script))


def test_published_manifest_and_bufferized_tir_selections() -> None:
    manifest = json.loads((ARTIFACTS / "published.json").read_text(encoding="utf-8"))
    assert manifest["schema"] == "flagmega.optimize.published-artifacts/v1"
    entry = manifest["entries"]["."]
    assert entry["target"] == "nvidia-sm90"
    assert entry["artifact_sha256"] == PUBLISHED_BEST_SHA256
    assert not entry["artifact_path"].startswith("/tmp/")

    source = BUFFERIZED_TIR.read_text(encoding="utf-8")
    assert re.fullmatch(
        r"// FlagMega bufferized_tir stage=bufferized_tir semantic_hash=[0-9a-f]{64}",
        source.splitlines()[0],
    )
    assert "distributed.boxing" not in source
    records = _selection_records(source)
    counts = Counter(point_id.split(".", 1)[0] for point_id, *_ in records)
    assert counts == {"tir": 8, "microkernel": 1}
    by_point = {point_id: candidate_id for point_id, candidate_id, *_ in records}
    for point_id, expected_candidate in EXPECTED_SELECTIONS.items():
        assert by_point[point_id] == expected_candidate


def test_local_publication_and_text_ir_checkpoints(published_bundle: Path) -> None:
    assert verify_published(published_bundle, expected_best_sha256=PUBLISHED_BEST_SHA256) == []
    for stage in ("distribution_candidates", "distributed"):
        checkpoint = published_bundle / "ir" / stage / "final.py"
        companion = checkpoint.with_suffix(".il")
        module = fm.load_module(checkpoint, expected_stage=stage, expected_dialect="high_level")
        assert text_source(module) == companion.read_text(encoding="utf-8")


def test_generated_sm90_pdl_program_table_is_self_consistent(published_bundle: Path) -> None:
    path = published_bundle / "generated" / "generated_kernels.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    assignments = _top_level_assignments(tree)
    programs: list[dict[str, Any]] = ast.literal_eval(assignments["FLAGMEGA_KERNEL_PROGRAMS"])
    execution: dict[str, Any] = ast.literal_eval(assignments["FLAGMEGA_PROGRAM_EXECUTION"])

    assert len(programs) >= 82
    assert execution["entry"] == "main"
    assert {fn["function"] for fn in execution["functions"]} == {"main", "decode_layer"}
    for program in programs:
        assert program["program_kind"] == "ordinary"
        assert program["requires_grid_wide_sync"] is False
        assert program["launch_pdl"] is True
        assert program["entry_symbol"] in assignments


def test_compile_driver_runs_compile_then_artifact_verify(monkeypatch, tmp_path: Path) -> None:
    script = EXAMPLE / "compile.py"
    checkpoint = tmp_path / "Llama-3.2-1B-Instruct"
    checkpoint.mkdir()
    output = tmp_path / "artifact"
    cache_dir = tmp_path / "rdata-cache"
    commands: list[list[str]] = []

    def fake_run(command, **kwargs):
        commands.append(command[3:])
        payload = {"ok": True, "command": command[3]}
        return subprocess.CompletedProcess(command, returncode=0, stdout=json.dumps(payload), stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(sys, "argv", [
        str(script), "--checkpoint", str(checkpoint), "--output", str(output),
        "--rdata-cache-dir", str(cache_dir),
    ])

    assert runpy.run_path(str(script))["main"]() == 0
    assert len(commands) == 2
    assert commands[0][:3] == ["compile", "--model", str(checkpoint.resolve())]
    assert "--target" in commands[0] and commands[0][commands[0].index("--target") + 1] == "nvidia-sm90"
    assert "--codegen-backend" in commands[0] and commands[0][commands[0].index("--codegen-backend") + 1] == "triton"
    assert commands[1] == ["artifact", "verify", str(output), "--json"]
