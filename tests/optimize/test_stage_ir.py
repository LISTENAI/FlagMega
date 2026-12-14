# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from pathlib import Path

import pytest

from flagmega import cli, ir


@pytest.fixture
def imported(tmp_path):
    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    tensor = ir.tensor_type("bfloat16", [1, 128])
    value = builder.var("x", tensor, id="x")
    output = builder.call("math.silu", [value], tensor, id="y")
    builder.function("main", [value], [output])
    return ir.emit_module(builder.build(entry="main"), tmp_path / "imported.py")


def run_cli(capsys, *argv):
    code = cli.main([*map(str, argv), "--json"])
    out = capsys.readouterr()
    assert code == 0, out.out + out.err
    return json.loads(out.out)


@pytest.mark.parametrize("layout", ["optimize", ".local/optimize"])
def test_stage_evidence_is_kept_with_the_job(tmp_path, imported, capsys, monkeypatch, layout):
    job = tmp_path / layout / "jobs" / "j-test"
    job.mkdir(parents=True)
    monkeypatch.setenv("FLAGMEGA_JOB_DIR", str(job))
    artifact = tmp_path / "artifact"
    build = ["compile", "--input", imported, "--output", artifact, "--emit-executable"]

    default = run_cli(capsys, *build)
    manifest = job / "ir" / "manifest.json"
    assert default["stage_evidence"] == str(manifest)
    assert [entry["stage"] for entry in json.loads(manifest.read_text())["stages"]] == [
        "distribution_candidates", "distributed", "bufferized_tir",
    ]

    requested = run_cli(capsys, *build, "--dump-stages", "auto-distributed,bufferized_tir")
    selected_manifest = Path(requested["stage_evidence"])
    assert selected_manifest != manifest
    assert selected_manifest.parent.parent == job
    evidence = json.loads(selected_manifest.read_text())
    assert evidence["artifact_sha256"] == hashlib.sha256((artifact / "artifact.json").read_bytes()).hexdigest()
    assert [entry["stage"] for entry in evidence["stages"]] == ["distributed", "bufferized_tir"]
    assert {path.name for path in selected_manifest.parent.iterdir()} == {
        "distributed", "bufferized_tir", "manifest.json",
    }
    for entry in evidence["stages"]:
        checkpoint = selected_manifest.parent / entry["checkpoint"]
        companion = selected_manifest.parent / entry["companion"]
        result = run_cli(capsys, "verify", checkpoint, "--expect-stage", entry["stage"],
                         "--expect-dialect", entry["dialect"])
        assert result["module"]["semantic_hash"] == entry["semantic_hash"]
        assert companion.with_suffix(".py") == checkpoint
        assert set(checkpoint.parent.iterdir()) == {checkpoint, companion}
    assert (selected_manifest.parent / "bufferized_tir" / "final.script").is_file()

    before = set(job.iterdir())
    off = run_cli(capsys, *build, "--dump-stages", "none")
    assert "stage_evidence" not in off
    assert set(job.iterdir()) == before
    monkeypatch.delenv("FLAGMEGA_JOB_DIR")
    ordinary = run_cli(capsys, *build)
    assert "stage_evidence" not in ordinary
    assert {file.name for file in (artifact / "ir").iterdir()} == {"final.py", "final.script"}
    assert run_cli(capsys, "artifact", "verify", artifact)["module"] == default["module"]


def test_full_stage_evidence_starts_at_the_resume_input(tmp_path, imported, capsys, monkeypatch):
    job = tmp_path / "optimize" / "jobs" / "j-test"
    job.mkdir(parents=True)
    monkeypatch.setenv("FLAGMEGA_JOB_DIR", str(job))
    stopped = tmp_path / "stopped"
    run_cli(capsys, "compile", "--input", imported, "--stop-after", "auto-distributed", "--output", stopped)
    resumed = run_cli(capsys, "resume", "--input", stopped / "ir" / "final.py", "--output", tmp_path / "resumed",
                      "--dump-stages", "all")
    stages = json.loads(Path(resumed["stage_evidence"]).read_text())["stages"]
    assert stages[0]["stage"] == "distributed"
    assert stages[-1]["stage"] == "bufferized_tir"
    assert len(stages) == 1 + sum(len(report["passes"]) for report in resumed["reports"])
