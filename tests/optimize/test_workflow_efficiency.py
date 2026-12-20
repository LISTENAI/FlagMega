# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU coverage for compact optimization handoffs and evaluation commands."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from flagmega.cli import main
from flagmega.optimize import jobs, state
from flagmega.optimize.errors import TaskError
from flagmega.optimize.workflow import build_context_pack, run_eval, summarize_job, validate_document
from flagmega.query import query_artifact


def _write(path, document):
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def _opt(work, *args):
    return main(["opt", *args, "--work-dir", str(work), "--json"])


@pytest.mark.parametrize("kind", ["plan", "result", "profile", "task", "kernel-trace"])
def test_schema_command(kind, capsys):
    assert main(["opt", "schema", kind, "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema"] == "flagmega.optimize.cli/v1"
    assert payload["document"]["kind"] == kind
    assert payload["document"]["template"] and payload["document"]["constraints"]
    assert main(["opt", "schema", kind]) == 0
    assert 5 <= len(capsys.readouterr().out.splitlines()) <= 25


def test_validate_standalone_documents(tmp_path, capsys):
    plan = _write(tmp_path / "plan.json", {"kernels": [{"id": "matmul", "covers": ["gemv"]}]})
    assert validate_document("plan", plan)["checked_state"] is False
    _write(plan, {"kernels": [{"id": "matmul"}, {"id": "matmul"}]})
    assert _opt(tmp_path, "validate", "--kind", "plan", "--file", str(plan)) == 10
    assert "unique ids" in json.loads(capsys.readouterr().out)["error"]["message"]
    result = _write(tmp_path / "result.json", {"status": "succeeded", "summary": "x" * 17000, "metrics": {"ms": 2}})
    assert _opt(tmp_path, "validate", "--kind", "result", "--file", str(result)) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["valid"] is True and len(payload["warnings"]) == 1
    _write(result, {"status": "succeeded", "summary": "ready", "files_changed": "path"})
    assert _opt(tmp_path, "validate", "--kind", "result", "--file", str(result)) == 10
    assert "files_changed" in json.loads(capsys.readouterr().out)["error"]["message"]


def test_plan_validation_dry_runs_active_state(harness, capsys):
    h = harness()
    h.baseline()
    h.sota_e2e()
    h.begin()
    h.start()
    h.profile(hotspots=["attn"])
    h.advance("GRAPH_PLAN")
    h.analysis([{
        "rule": "kernel/concat", "severity": "warning", "evidence": {"launches": 1},
        "location": {"entry_symbol": "attn"},
    }])
    before = state.load_state(h.work)
    fingerprint, = before["analysis"]["findings"]
    plan = h.work / "plan.json"
    kernel = {"id": "impl", "no_sota": True, "no_sota_reason": "searched test stack"}
    args = ("validate", "--kind", "plan", "--file", str(plan))
    _write(plan, {"kernels": [kernel]})
    assert _opt(h.work, *args) == 1
    assert "disposition" in json.loads(capsys.readouterr().out)["error"]["message"]
    document = {"kernels": [kernel], "findings": {fingerprint: {"disposition": "accept", "rationale": "needed"}}}
    _write(plan, document)
    assert _opt(h.work, *args) == 1
    assert "cover profiled hotspot" in json.loads(capsys.readouterr().out)["error"]["message"]
    kernel["covers"] = ["attn"]
    _write(plan, document)
    assert _opt(h.work, *args) == 0
    assert json.loads(capsys.readouterr().out)["checked_state"] is True
    assert state.load_state(h.work) == before


def _codex_receipts(work):
    directory = jobs.job_dir(work, "previous")
    directory.mkdir(parents=True)
    _write(directory / "command.json", {"action": "codex", "label": "build", "model": "model-before",
                                        "effort": "xhigh", "worktree": str(work), "argv": ["RAW PROMPT"]})
    _write(directory / "done.json", {"schema": jobs.DONE_SCHEMA, "job_id": "previous", "status": "failed",
                                     "exit_code": 4, "started_at": "2026-01-01T00:00:00Z",
                                     "finished_at": "2026-01-01T00:00:05Z"})
    _write(directory / "result.json", {"status": "failed", "summary": "x" * 2000, "prompt": "RAW PROMPT",
                                       "metrics": {"input_tokens": 12, "stdout": "RAW PROMPT"},
                                       "files_changed": ["examples/file.py"] * 1000})
    (directory / "log.txt").write_text(
        '{"type":"thread.started","thread_id":"thread-123"}\n'
        '{"type":"turn.completed","usage":{"input_tokens":12,"cached_input_tokens":3,"output_tokens":9}}\n'
        '{"type":"turn.completed","usage":{"input_tokens":8,"output_tokens":4,"reasoning_output_tokens":2}}\n'
        '{"type":"item.completed","item":{"text":"RAW PROMPT"}}\n'
        + "\n".join(f"line {n}" for n in range(18))
    )
    return directory


def test_job_summary_and_wait_with_brief(harness, capsys):
    h = harness()
    _codex_receipts(h.work)
    state.apply_event(h.work, {"type": "record_job", "job_id": "previous", "action": "codex"})
    assert _opt(h.work, "job", "summary", "previous") == 0
    output = capsys.readouterr().out
    assert "RAW PROMPT" not in output
    summary = json.loads(output)
    assert summary["codex_thread_id"] == "thread-123" and summary["elapsed_s"] == 5
    assert summary["token_usage"] == {"input_tokens": 20, "cached_input_tokens": 3,
                                      "output_tokens": 13, "reasoning_output_tokens": 2}
    assert len(summary["result_summary"]["summary"]) == 400
    assert summary["error_tail"] == [f"line {n}" for n in range(3, 18)]
    assert len(json.dumps(summary["result_summary"])) < 8192

    assert _opt(h.work, "wait", "--job", "previous", "--with-brief") == 0
    waited = json.loads(capsys.readouterr().out)
    assert waited["jobs"][0]["status"] == "failed"
    assert waited["job_summaries"][0] == summarize_job(h.work, "previous")
    assert waited["brief"]["task"] == "demo" and "next" in waited["brief"]
    assert main(["opt", "wait", "--job", "previous", "--with-brief", "--work-dir", str(h.work)]) == 0
    assert "Codex thread thread-123" in capsys.readouterr().out


def test_dispatch_resume_defaults_and_overrides(harness, capsys, monkeypatch):
    h = harness()
    previous = _codex_receipts(h.work)
    monkeypatch.setattr(jobs, "launch", lambda work, job: 4242)
    assert _opt(h.work, "dispatch", "--resume-job", "previous", "--prompt", "continue", "--job-id", "resumed") == 0
    reply = json.loads(capsys.readouterr().out)
    assert reply["job"] == "resumed"
    record = json.loads((jobs.job_dir(h.work, "resumed") / "command.json").read_text())
    argv = record["argv"]
    assert argv[1:6] == ["exec", "resume", "thread-123", "-m", "model-before"]
    assert "model_reasoning_effort=xhigh" in argv
    assert argv[-4:] == ["--json", "-o", str(jobs.job_dir(h.work, "resumed") / "last.md"), "-"]
    assert Path(record["prompt"]).read_text() == "continue"
    assert record["worktree"] == str(h.work)
    _write(previous / "done.json", {"codex_thread_id": "thread-from-done"})
    checkout = h.work / "checkout"
    checkout.mkdir()
    second = jobs.prepare(h.work, action="codex", prompt="resume", resume_job="previous",
                          model="override", effort="high", worktree=checkout)
    new = json.loads((jobs.job_dir(h.work, second) / "command.json").read_text())
    assert "thread-from-done" in new["argv"]
    assert (new["worktree"], new["model"], new["effort"]) == (str(checkout), "override", "high")
    _write(previous / "done.json", {})
    (previous / "log.txt").write_text("")
    with pytest.raises(TaskError, match="thread_id"):
        jobs.prepare(h.work, action="codex", prompt="continue", resume_job="previous")
    with pytest.raises(TaskError, match="requires a Codex"):
        jobs.prepare(h.work, action="command", argv=["true"], resume_job="previous")


@pytest.mark.parametrize("timeout", [None, 1.0])
def test_codex_completion_and_timeout_pin_thread(harness, timeout):
    h = harness()
    fake = h.work / "fake-codex"
    fake.write_text(
        f"#!{sys.executable}\n"
        "import os, pathlib, sys, time\n"
        "print('{\"type\":\"thread.started\",\"thread_id\":\"thread-xyz\"}', flush=True)\n"
        "pathlib.Path(os.environ['FLAGMEGA_JOB_DIR'], 'result.json').write_text('{\"status\":\"succeeded\"}')\n"
        f"time.sleep({5 if timeout else 0})\n"
    )
    fake.chmod(0o755)
    job_id = jobs.prepare(h.work, action="codex", prompt="test", codex=str(fake), timeout=timeout)
    done = jobs.exec_job(h.work, job_id)
    assert done["status"] == ("failed" if timeout else "succeeded")
    assert jobs.read_done(h.work, job_id)["codex_thread_id"] == "thread-xyz"


@pytest.mark.parametrize(("role", "kind"), [("graph-expert", "plan"), ("kernel-expert", "result"), ("executor", "result")])
def test_context_pack_roles(harness, tmp_path, role, kind, capsys, request):
    h = harness()
    h.baseline()
    h.sota_e2e()
    h.begin()
    h.start()
    h.profile(hotspots=["nn.rms_norm"])
    h.advance("GRAPH_PLAN")
    h.analysis([{
        "rule": "kernel/concat", "severity": "warning", "evidence": {"launches": 1},
        "location": {"entry_symbol": "attn"},
    }])
    cache = tmp_path / "cache"
    cache.mkdir()
    options = {}
    if role == "graph-expert":
        artifact = request.getfixturevalue("built_artifact")
        kernel = next(row["entry_symbol"] for row in query_artifact(artifact)["kernels"] if row["semantic_ops"])
        (cache / f"{kernel}.json").write_text('{"num_warps":4,"num_regs":100,"target":"sm_90"}')
        options = {"kernel": kernel, "cache_dir": cache, "artifact": artifact}
    packed = build_context_pack(h.work, role=role, **options)
    assert packed["snapshot"]["stage"] == "GRAPH_PLAN"
    assert packed["snapshot"]["baseline"] is not None and packed["snapshot"]["gap_to_goal"] is not None
    assert packed["hotspots"][0]["name"] == "nn.rms_norm" and packed["hotspots"][0]["device_ms"] == 10
    if options:
        assert packed["cubin"][0]["registers"] == 100
        assert packed["source_map"]["definitions"]
    assert packed["findings"][0]["rule"] == "kernel/concat"
    assert packed["output_schema"]["kind"] == kind
    output = tmp_path / "context.md"
    assert main(["opt", "context-pack", "--role", role, "--work-dir", str(h.work), "--output", str(output)]) == 0
    assert f"# Optimization context for {role}" in output.read_text()
    capsys.readouterr()
    assert _opt(h.work, "context-pack", "--role", role) == 0
    assert json.loads(capsys.readouterr().out)["context_pack"]["output_schema"]["kind"] == kind


def test_find_repo_root_falls_back_to_cwd_for_external_work_dir(tmp_path, monkeypatch):
    from flagmega.lint import sources

    repo = tmp_path / "checkout"
    # Isolate these fake checkouts even when pytest scratch space is inside the repo.
    monkeypatch.setattr(sources, "SOURCE_DIRECTORY", Path("src/flagmega-fixture"))
    (repo / sources.SOURCE_DIRECTORY).mkdir(parents=True)
    external = tmp_path / "external_run"
    external.mkdir()
    fake_installed = tmp_path / "venv" / "lib" / "python" / "site-packages" / "flagmega" / "lint" / "sources.py"
    fake_installed.parent.mkdir(parents=True)
    monkeypatch.chdir(repo)
    monkeypatch.setattr(sources, "__file__", str(fake_installed))
    assert sources.find_repo_root(external) == repo


def test_eval_fail_fast_continue_and_bounded_logs(tmp_path):
    calls = []

    def runner(argv, **kwargs):
        calls.append((argv, kwargs["shell"]))
        if isinstance(argv, list):
            return subprocess.CompletedProcess(argv, 50, '{"ok":false}', "bad artifact")
        if argv == "numerics":
            return subprocess.CompletedProcess(argv, 1, '{"matched":false}', "\n".join(str(n) for n in range(40)))
        return subprocess.CompletedProcess(argv, 0, '{"runs":[1,2]}', "")

    logs = tmp_path / "logs"
    options = {"gates": "bench,numerics,verify", "numerics_cmd": "numerics", "bench_cmd": "bench",
               "runner": runner, "log_dir": logs}
    stopped = run_eval(tmp_path, **options)
    assert stopped["exit_code"] == 50 and stopped["skipped"] == ["numerics", "bench"]
    assert len(calls) == 1 and calls[0][0][-4:] == ["artifact", "verify", str(tmp_path), "--json"]
    complete = run_eval(tmp_path, continue_on_error=True, **options)
    assert complete["exit_code"] == 50 and not complete["ok"]
    assert [row["gate"] for row in complete["gates"]] == ["verify", "numerics", "bench"]
    assert complete["gates"][2]["json"] == {"runs": [1, 2]}
    assert len(complete["gates"][1]["tail"]) == 20
    assert len((logs / "numerics.stderr.log").read_text().splitlines()) == 40
    assert calls[-2:] == [("numerics", True), ("bench", True)]


def test_eval_cli_verifies_real_artifact_and_propagates_failure(built_artifact, capsys):
    assert main(["opt", "eval", "--artifact", str(built_artifact), "--gates", "verify", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["gates"][0]["ok"] is True
    assert main(["opt", "eval", "--artifact", str(built_artifact / "absent"),
                 "--gates", "verify", "--json"]) == 50
    assert json.loads(capsys.readouterr().out)["ok"] is False


def test_eval_static_gates_and_raw_logs(built_artifact, monkeypatch, tmp_path):
    from flagmega.optimize.workflow import eval_gate

    calls = []

    def lint(root):
        calls.append("lint")
        return {"ok": True, "summary": "lint receipt", "findings": []}

    def generalization(root):
        calls.append("generalization")
        return {"ok": True, "summary": "generalization receipt"}

    def runner(argv, **kwargs):
        calls.append("bench")
        return subprocess.CompletedProcess(argv, 0, b'{"runs":[1,2]}\r\n', b"raw \xff\r\n")

    monkeypatch.setattr(eval_gate, "evaluate_lint_gate", lint)
    monkeypatch.setattr(eval_gate.generalization_gate, "evaluate_generalization_gate", generalization)
    kernel = query_artifact(built_artifact)["kernels"][0]["entry_symbol"]
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / f"{kernel}.json").write_text('{"num_warps":4,"num_regs":100,"target":"sm_90"}')
    result = run_eval(built_artifact, gates="bench,cubin,generalization,lint", cache_dir=cache,
                      bench_cmd="bench", log_dir=tmp_path, runner=runner)
    assert result["exit_code"] == 0 and calls == ["lint", "generalization", "bench"]
    assert result["gates"][2]["target"] == "nvidia-sm90"
    assert result["gates"][3]["json"] == {"runs": [1, 2]}
    assert (tmp_path / "bench.stderr.log").read_bytes() == b"raw \xff\r\n"
