# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
from pathlib import Path

import pytest

from flagmega.optimize import gates
from flagmega.optimize.errors import TaskError


@pytest.mark.parametrize("suffix", [".py", ".py.jinja"])
def test_hygiene_reports_new_source_even_in_legacy_mode(tmp_path, suffix):
    from flagmega.optimize.generalization_gate import scan_source_hygiene

    source = tmp_path / ("src/flagmega/targets/fresh" + suffix)
    source.parent.mkdir(parents=True)
    source.write_text('project_r047 = "qwen3 decode_linear_gguf_1"\nquotient = value // 36\n')
    importer = tmp_path / "src/flagmega/importer/compat.py"
    importer.parent.mkdir()
    importer.write_text(source.read_text())
    result = scan_source_hygiene(tmp_path)
    assert not result["ok"]
    assert {finding["rule"] for finding in result["violations"]} == {
        "gen/no-experiment-round-id", "gen/no-model-or-node-id-leak", "gen/no-hardcoded-sm-divisor",
    }
    assert {finding["path"] for finding in result["violations"]} == {source.relative_to(tmp_path).as_posix()}


def test_frozen_wire_literals_allow_only_the_exact_schema(tmp_path):
    from flagmega.abi.formats.iq4_xs_q8_1.launch_recipes import PERSISTENT_ROW_SCHEMA
    from flagmega.optimize.generalization_gate import scan_source_hygiene

    source = tmp_path / "src/flagmega/abi/formats/iq4_xs_q8_1/launch_recipes.py"
    source.parent.mkdir(parents=True)
    source.write_text(f"SCHEMA = {PERSISTENT_ROW_SCHEMA!r}\n")
    assert scan_source_hygiene(tmp_path)["ok"]
    assert not scan_source_hygiene(tmp_path, strict=True)["ok"]

    source.write_text(source.read_text() + '"r099"\n"r006-unrelated"\nvalue = rows // 36\n')
    assert {finding["match"] for finding in scan_source_hygiene(tmp_path)["violations"]} == {
        "r099", "r006", "// 36",
    }


def test_hygiene_strict_and_compilation_matrix():
    from flagmega.optimize.generalization_gate import evaluate_generalization_gate, scan_source_hygiene

    repo_root = Path(__file__).resolve().parents[2]
    evidence = evaluate_generalization_gate(repo_root)
    assert evidence["ok"], evidence
    cases = evidence["heterogeneous_compile"]["cases"]
    assert len(cases) == 10 and all(case["ok"] for case in cases)
    assert {tuple(case["shape"]) for case in cases} == {(1, 256, 512), (1, 384, 768)}
    assert not scan_source_hygiene(repo_root, strict=True)["ok"]


@pytest.mark.parametrize("phase", ["s1", "s2"])
def test_recorded_failure_is_unwaivable(phase, harness):

    assert "generalization" in gates.UNWAIVABLE_CHECKS
    assert "generalization" in gates.INTEGRITY_CHECKS
    state = harness().state
    state["generalization"] = {"ok": False, "summary": "heterogeneous compile failed"}
    verdict = gates.evaluate(state, phase)
    check = next(check for check in verdict["checks"] if check["id"] == "generalization")
    assert not check["ok"]
    assert "heterogeneous compile failed" in check["detail"]


def test_artifact_recording_rejects_source_gate_failure(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from flagmega.optimize import cli, generalization_gate

    monkeypatch.setattr(cli, "_verify_artifact", lambda *_: {"ok": True, "exit_code": 0, "status": "executable", "codegen": True})
    monkeypatch.setattr(generalization_gate, "evaluate_generalization_gate",
                        lambda *_, **__: {"ok": False, "summary": "source rule failed"})
    (tmp_path / "artifact.json").write_text("{}")
    monkeypatch.setattr(cli, "_current_state", lambda *_: {})
    monkeypatch.setattr(cli.state_mod, "transition", lambda *_: None)
    monkeypatch.setattr(cli.state_mod, "apply_event", lambda *_: pytest.fail("failed artifact was recorded"))
    with pytest.raises(TaskError, match="source rule failed"):
        cli._record_artifact(tmp_path, SimpleNamespace(path=str(tmp_path), verify_timeout=10))
