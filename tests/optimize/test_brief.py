# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""The short brief every agent turn starts from."""

from __future__ import annotations

import json
import os
import subprocess
import sys

from flagmega import cli
from flagmega.optimize import brief as brief_mod
from flagmega.optimize import jobs
from flagmega.optimize import state as state_mod
from flagmega.optimize import task as task_mod

from .conftest import FAKE_DIGEST


def to_s1(harness):
    h = harness()
    h.baseline()
    h.begin()
    h.sota_e2e()
    h.loop(value=38.0)
    return h


def test_inactive_without_a_contract(tmp_path) -> None:
    report = brief_mod.build(tmp_path)
    assert report["schema"] == brief_mod.BRIEF_SCHEMA
    assert report["active"] is False
    assert report["draft"] is False
    assert "opt init" in report["next"]

    text = brief_mod.render(report)
    assert text.splitlines()[0] == "[flagmega opt] no active optimization task"
    assert len(text.splitlines()) <= 10


def test_a_draft_contract_asks_to_apply(tmp_path) -> None:
    task_mod.write_draft(tmp_path)
    report = brief_mod.build(tmp_path)
    assert report["active"] is False
    assert report["draft"] is True
    assert "--apply" in report["next"]
    assert "task draft" in brief_mod.render(report)


def test_baseline_next_actions(harness) -> None:
    h = harness()
    report = brief_mod.build(h.work)
    assert report["phase"] == "BASELINE"
    assert "opt measure --kind baseline" in report["next"]

    h.baseline()
    report = brief_mod.build(h.work)
    assert "opt start" in report["next"]


def to_kernel_loops(harness, kernels=("attn", "rope"), **overrides):
    h = harness(**overrides)
    h.baseline()
    h.begin()
    h.sota_e2e()
    h.to_kernel_loops([h.plan_kernel(kernel) for kernel in kernels])
    return h


def test_s1_asks_for_the_sota_reference_before_the_first_loop(harness) -> None:
    h = harness()
    h.baseline()
    h.begin()
    assert "opt measure --kind sota_e2e" in brief_mod.build(h.work)["next"]
    h.sota_e2e()
    assert "opt loop start" in brief_mod.build(h.work)["next"]


def test_kernel_loop_brief_names_the_small_loop_commands(harness) -> None:
    h = to_kernel_loops(harness)
    h.kernel_result("attn", 0.95)

    report = brief_mod.build(h.work)
    assert report["kernels"] == {"total": 2, "qualified": 1, "measured": 0, "open": 1, "no_sota": 0}
    assert "small loop for rope" in report["next"]
    assert "`flagmega opt loop attempt --kernel rope`" in report["next"]
    assert "`flagmega opt wait --any`" in report["next"]
    assert "`flagmega opt measure --kind kernel_result --kernel rope --job <job id>`" in report["next"]
    assert "dispatch --kernel" not in report["next"]

    text = brief_mod.render(report)
    assert "kernels 1/2 qualified, 1 open, 0 no-SOTA" in text
    assert len(text.splitlines()) <= brief_mod.MAX_LINES

    h.kernel_result("rope", 0.9)
    assert "opt kernel trace --kernel attn" in brief_mod.build(h.work)["next"]

    for kernel in ("attn", "rope"):
        h.kernel_trace(kernel)
    assert "loop advance --to INTEGRATE" in brief_mod.build(h.work)["next"]


def test_kernel_brief_recommends_worktrees_when_two_slots_are_free(harness) -> None:
    h = to_kernel_loops(harness, budgets={"max_parallel_jobs": 2})
    report = brief_mod.build(h.work)
    assert "dispatch up to 2 independent kernel jobs with --worktree" in report["next"]
    assert len(brief_mod.render(report).splitlines()) <= brief_mod.MAX_LINES

    h.apply({"type": "record_job", "job_id": "occupied", "action": "command"})
    assert "--worktree" not in brief_mod.build(h.work)["next"]


def test_an_exhausted_kernel_routes_to_replan_or_the_user(harness) -> None:
    h = to_kernel_loops(harness, kernels=("attn",), budgets={"max_attempts_per_kernel": 1})
    h.kernel_result("attn", 1.2)
    report = brief_mod.build(h.work)
    assert "attn used all 1 attempts" in report["next"]
    assert "opt loop replan" in report["next"]
    assert "opt block" in report["next"]


def test_integrate_and_measure_name_the_verifying_commands(harness) -> None:
    h = to_kernel_loops(harness, kernels=("attn",))
    h.kernel_result("attn", 0.9)
    h.integrate()
    report = brief_mod.build(h.work)
    assert "flagmega compile" in report["next"]
    assert "`flagmega opt loop artifact --path <dir>`" in report["next"]

    h.artifact(verified=False)
    assert "opt loop artifact" in brief_mod.build(h.work)["next"]
    h.artifact()
    assert "loop advance --to VERIFY_MEASURE" in brief_mod.build(h.work)["next"]

    h.advance("VERIFY_MEASURE")
    assert "opt measure --kind candidate" in brief_mod.build(h.work)["next"]
    h.candidate(38.0)
    assert "loop advance --to DECIDE" in brief_mod.build(h.work)["next"]
    h.advance("DECIDE")
    assert "opt decide" in brief_mod.build(h.work)["next"]
    assert FAKE_DIGEST  # the harness recorded a digest-bound artifact


def test_kernel_loops_asks_for_the_swimlane_before_integrate(harness) -> None:
    h = to_kernel_loops(harness, kernels=("attn",))
    h.kernel_result("attn", 0.9)

    report = brief_mod.build(h.work)
    assert "opt kernel trace --kernel attn" in report["next"]
    assert "dispatched job" in report["next"]

    h.kernel_trace("attn")
    report = brief_mod.build(h.work)
    assert "loop advance --to INTEGRATE" in report["next"]


def test_busy_job_slots_say_to_wait(harness) -> None:
    h = to_kernel_loops(harness, budgets={"max_parallel_jobs": 1})
    h.apply({"type": "record_job", "job_id": "j1", "action": "codex", "label": "attn"})
    report = brief_mod.build(h.work)
    assert report["next"] == "every job slot is busy; block until one ends: `flagmega opt wait --any`"


def test_brief_shows_best_sota_ratio_and_target(harness) -> None:
    h = to_s1(harness)
    report = brief_mod.build(h.work)
    assert report["best"] == 38.0
    assert report["sota_e2e"] == 40.0
    assert report["ratio"] == 0.95
    assert report["target_met"] is True

    text = brief_mod.render(report)
    assert "best 38 tokens/s" in text
    assert "95.0% of SOTA 40 tokens/s" in text
    assert "target 30 tokens/s: reached" in text
    assert "opt decide" in report["next"]


def test_blocked_brief_contains_the_question(harness) -> None:
    h = harness()
    h.baseline()
    h.begin()
    h.block("extend stage 1?", ["yes", "no"])

    report = brief_mod.build(h.work)
    assert report["phase"] == "BLOCKED_USER"
    assert report["question"] == {"id": "q001", "text": "extend stage 1?", "options": ["yes", "no"]}
    assert report["next"].startswith("ask the user: extend stage 1?")
    assert "opt unblock --answer" in report["next"]
    assert "question q001: extend stage 1?" in brief_mod.render(report)


def test_running_jobs_are_listed(harness) -> None:
    h = harness()
    h.apply({"type": "record_job", "job_id": "j1", "action": "codex.exec", "label": "attn"})
    report = brief_mod.build(h.work)
    assert report["jobs"] == [{"id": "j1", "label": "attn"}]
    assert "jobs: j1 (attn)" in brief_mod.render(report)


def test_finished_brief_asks_for_the_report(harness) -> None:
    h = harness()
    h.finish("user asked to stop")
    report = brief_mod.build(h.work)
    assert report["stop_reason"] == "user asked to stop"
    assert report["verdict"] == "stopped"
    assert "opt report --file report.md" in report["next"]
    assert "stopped: user asked to stop (verdict stopped)" in brief_mod.render(report)

    h.report()
    assert brief_mod.build(h.work)["next"] == "done; no further action"


def test_brief_does_not_mutate_state(harness) -> None:
    h = to_s1(harness)
    events_before = state_mod.events_path(h.work).read_text(encoding="utf-8")
    brief_mod.build(h.work)
    assert brief_mod.build(h.work)["task"] == "demo"

    state = state_mod.load_state(h.work)
    assert state["revision"] == len(state_mod.read_events(h.work)) - 1
    assert state_mod.events_path(h.work).read_text(encoding="utf-8") == events_before


def test_brief_shows_the_other_leader_until_takeover_or_exit(harness, capsys, monkeypatch) -> None:
    h = harness()
    before = state_mod.read_events(h.work)

    def opt(command, *argv):
        assert cli.main(["opt", command, "--work-dir", str(h.work), *argv]) == 0
        return capsys.readouterr().out

    with subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"]) as other:
        try:
            monkeypatch.setenv("FLAGMEGA_ORCHESTRATOR_PID", str(os.getpid()))
            assert "leader:" not in opt("brief")
            assert jobs.leader_info(h.work)["self"]
            assert json.loads(opt("status", "--json"))["leader"]["pid"] == os.getpid()

            monkeypatch.setenv("FLAGMEGA_ORCHESTRATOR_PID", str(other.pid))
            line = f"leader: session pid {os.getpid()}"
            output = opt("brief")
            assert output.index(line) < output.index("next:")
            assert jobs.claim_leader(h.work)["claimed"] is False
            assert "leader:" not in opt("brief", "--takeover")
            assert jobs.leader_info(h.work)["self"]

            monkeypatch.setenv("FLAGMEGA_ORCHESTRATOR_PID", str(os.getpid()))
            opt("wait", "--takeover")
            assert jobs.leader_info(h.work)["pid"] == os.getpid()
            monkeypatch.setenv("FLAGMEGA_ORCHESTRATOR_PID", str(other.pid))
            opt("brief", "--takeover")
        finally:
            other.terminate()
            other.wait(timeout=5)
    monkeypatch.setenv("FLAGMEGA_ORCHESTRATOR_PID", str(os.getpid()))
    assert "leader:" not in opt("brief")
    assert jobs.leader_info(h.work)["self"]
    assert state_mod.read_events(h.work) == before
