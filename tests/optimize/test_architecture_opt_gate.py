# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import json
from types import SimpleNamespace

import pytest

from flagmega import lint
from flagmega.cli import main
from flagmega.optimize import cli, gates, generalization_gate
from flagmega.optimize.errors import TaskError


@pytest.mark.parametrize("phase", ["s1", "s2"])
@pytest.mark.parametrize(("evidence", "expected"), [(None, False), ({"ok": 1}, False), ({"ok": True}, True)])
def test_architecture_evidence(phase, evidence, expected, harness):
    state = harness().state
    state["architecture"] = evidence
    result = gates.evaluate(state, phase)
    assert next(check for check in result["checks"] if check["id"] == "architecture")["ok"] is expected


@pytest.mark.parametrize("phase", ["s1", "s2"])
@pytest.mark.parametrize("name", ["architecture", "generalization"])
def test_missing_qualification_evidence_fails_closed(phase, name, harness):
    report = gates.evaluate(harness().state, phase)
    check = next(check for check in report["checks"] if check["id"] == name)
    assert check["ok"] is False
    assert f"artifact has no {name} evidence" in check["detail"]


def test_architecture_cannot_be_waived(harness, capsys):
    h = harness()
    h.baseline()
    h.begin()
    h.apply({"type": "block", "question": "Resolve the gate?"})

    assert "architecture" in gates.INTEGRITY_CHECKS
    assert "architecture" in gates.UNWAIVABLE_CHECKS
    code = main(["opt", "waive", "--gate", "s1", "--check", "architecture", "--reason", "test",
                 "--work-dir", str(h.work), "--json"])
    assert code != 0
    assert "architecture cannot be waived" in capsys.readouterr().out


@pytest.mark.parametrize("ok", [False, True])
def test_artifact_architecture_evidence(tmp_path, monkeypatch, ok):
    report = {"schema": lint.LINT_SCHEMA, "ok": ok, "summary": "architecture receipt", "findings": []}
    monkeypatch.setattr(lint, "evaluate_lint_gate", lambda *_: report)
    monkeypatch.setattr(generalization_gate, "evaluate_generalization_gate",
                        lambda: {"schema": "test", "ok": True, "summary": "passing source hygiene"})
    monkeypatch.setattr(cli, "_verify_artifact",
                        lambda *_: {"ok": True, "exit_code": 0, "status": "executable", "codegen": True})
    monkeypatch.setattr(cli, "_current_state", lambda *_: {})
    monkeypatch.setattr(cli.state_mod, "transition", lambda *_: None)
    (tmp_path / "artifact.json").write_text(json.dumps({}))
    events = []
    state = {"loop": {"id": "g001"}, "stage": "INTEGRATE", "artifacts": {"loops": {}}}

    def apply(_root, event):
        events.append(event)
        cli.state_mod._record_artifact(state, event, "2026-01-01T00:00:00Z")
        return state

    monkeypatch.setattr(cli.state_mod, "apply_event", apply)
    monkeypatch.setattr(cli.brief_mod, "next_action", lambda *_: "measure")
    args = SimpleNamespace(path=str(tmp_path), verify_timeout=1)
    if ok:
        data, _ = cli._record_artifact(tmp_path, args)
        assert data["architecture"] == state["artifacts"]["loops"]["g001"]["architecture"]
        assert data["architecture"]["ok"] is True
    else:
        with pytest.raises(TaskError, match="Architecture gate failed"):
            cli._record_artifact(tmp_path, args)
        assert events == []
