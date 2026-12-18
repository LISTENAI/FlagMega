# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""The Claude Code hooks that keep an orchestrator on the ``flagmega opt`` workflow.

The hooks run on every prompt and tool call, so the module must stay
stdlib-only and fail open; these tests run it the way Claude Code does — as a
script by path, with the hook payload on stdin — as well as in-process.
"""

from __future__ import annotations

import ast
import hashlib
import io
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from flagmega.optimize import hook, jobs
from flagmega.optimize import state as state_mod
from flagmega.optimize import task as task_mod

REPO = Path(__file__).resolve().parents[2]
HOOK = REPO / "src" / "flagmega" / "optimize" / "hook.py"
SETTINGS = REPO / ".claude" / "settings.json"
CUDA_SOURCE = "src/flagmega/codegen/triton/assets/cuda/nvidia/sm120/iq4_xs_q8_1_four_rows.cu"
PROJECT_ENV = "CLAUDE_PROJECT_DIR"
POINTER_FILE = ".claude/flagmega-opt.json"


def _bash(command: str, cwd: Path | None = None) -> dict:
    payload = {"tool_name": "Bash", "tool_input": {"command": command}}
    if cwd is not None:
        payload["cwd"] = str(cwd)
    return payload


def _edit(path: str | Path, tool: str = "Edit", cwd: Path | None = None) -> dict:
    key = "notebook_path" if tool == "NotebookEdit" else "file_path"
    payload = {"tool_name": tool, "tool_input": {key: str(path)}}
    if cwd is not None:
        payload["cwd"] = str(cwd)
    return payload


def _running(h, job_id: str = "j-slow") -> None:
    h.apply({"type": "record_job", "job_id": job_id, "action": "command", "pid": os.getpid()})


def _pointer(work: Path) -> dict[str, str]:
    return {"schema": "flagmega.optimize-pointer/v1", "work_dir": str(work)}


def _script(mode: str, payload: dict, cwd: Path, env: dict | None = None) -> subprocess.CompletedProcess:
    environment = {key: value for key, value in os.environ.items() if key not in (hook.WORK_ENV, hook.PYTHON_ENV)}
    environment.update(env or {})
    return subprocess.run(
        [sys.executable, "-I", str(HOOK), mode],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        cwd=cwd,
        env=environment,
        timeout=60,
        check=False,
    )


# ---------------------------------------------------------------------------
# the module contract


def test_the_hook_module_imports_only_the_standard_library() -> None:
    tree = ast.parse(HOOK.read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported - {"__future__"} <= set(sys.stdlib_module_names)


def test_the_script_runs_without_importing_flagmega(tmp_path) -> None:
    """``-I`` drops ``PYTHONPATH``; the script must still run, fast and silent."""

    started = time.monotonic()
    completed = _script("guard", _bash("ls"), tmp_path)
    assert completed.returncode == 0
    assert completed.stdout == completed.stderr == ""
    probe = subprocess.run(
        [sys.executable, "-I", "-c",
         f"import runpy, sys; sys.argv = ['hook', 'guard']; sys.stdin = open({os.devnull!r});"
         f"runpy.run_path({str(HOOK)!r}, run_name='not_main'); print('flagmega' in sys.modules)"],
        capture_output=True, text=True, timeout=60, check=False,
    )
    assert probe.stdout.strip() == "False", probe.stderr
    assert time.monotonic() - started < 30


# ---------------------------------------------------------------------------
# discovery


def test_discovery_walks_up_from_the_cwd(harness) -> None:
    h = harness()
    nested = h.work / "a" / "b"
    nested.mkdir(parents=True)
    assert hook.find_work_dir(nested) == h.work.resolve()
    assert task_mod.discover_work_dir(nested) == h.work.resolve()


def test_the_environment_names_the_work_dir(harness, tmp_path, monkeypatch) -> None:
    h = harness()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.setenv(hook.WORK_ENV, str(h.work))
    assert hook.find_work_dir(elsewhere) == h.work.resolve()
    assert task_mod.discover_work_dir(elsewhere) == h.work.resolve()

    monkeypatch.setenv(hook.WORK_ENV, str(elsewhere))
    assert hook.find_work_dir(h.work) is None


@pytest.mark.parametrize("cwd", [".", "src/flagmega/codegen/triton"])
@pytest.mark.parametrize("task_file", ["task.yaml", "state/run.json"])
def test_the_project_pointer_arms_the_source_guard(harness, tmp_path, cwd, task_file) -> None:
    (tmp_path / ".git").mkdir()
    h = harness()
    if task_file == "state/run.json":
        task_mod.task_path(h.work).unlink()
    directory = tmp_path / cwd
    directory.mkdir(parents=True, exist_ok=True)
    completed = _script(
        "guard", _edit(tmp_path / CUDA_SOURCE, cwd=directory), directory,
        env={PROJECT_ENV: str(tmp_path)},
    )
    assert completed.returncode == hook.BLOCK
    assert hook.SOURCE_REASON in completed.stderr


def test_the_project_pointer_avoids_an_ancestor_scan(harness, tmp_path, monkeypatch) -> None:
    (tmp_path / ".git").mkdir()
    h = harness()
    monkeypatch.setenv(PROJECT_ENV, str(tmp_path))
    stat_paths = []
    opened_paths = []
    original_stat = Path.stat
    original_open = Path.open

    def tracked_stat(path, *args, **kwargs):
        stat_paths.append(path)
        return original_stat(path, *args, **kwargs)

    def tracked_open(path, *args, **kwargs):
        opened_paths.append(path)
        return original_open(path, *args, **kwargs)

    def unexpected_resolve(*args, **kwargs):
        pytest.fail("pointer discovery must not resolve each ancestor")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "stat", tracked_stat)
        patch.setattr(Path, "open", tracked_open)
        patch.setattr(Path, "resolve", unexpected_resolve)
        assert hook.find_work_dir(tmp_path / "src" / "deep" / "nested") == h.work
    assert opened_paths == [tmp_path / POINTER_FILE]
    assert stat_paths == [task_mod.task_path(h.work)]


@pytest.mark.parametrize("invalid", [
    b"{", b"[]", b'{"schema": "unknown"}',
    b'{"schema": "flagmega.optimize-pointer/v1", "work_dir": 7}',
    b'{"schema": "flagmega.optimize-pointer/v1", "work_dir": "relative"}',
    b"\xff", "oversized",
], ids=["torn", "array", "schema", "type", "relative", "encoding", "oversized"])
def test_an_invalid_project_pointer_falls_back(harness, tmp_path, monkeypatch, invalid) -> None:
    (tmp_path / ".git").mkdir()
    h = harness()
    monkeypatch.setenv(PROJECT_ENV, str(tmp_path))
    assert hook.find_work_dir(tmp_path) == h.work

    if invalid == "oversized":
        invalid = json.dumps(_pointer(h.work)).encode() + b" " * (64 * 1024)
    (tmp_path / POINTER_FILE).write_bytes(invalid)
    assert hook.find_work_dir(h.work / "nested") == h.work
    assert hook.guard(_edit(tmp_path / CUDA_SOURCE, cwd=tmp_path)) is None


def test_the_work_dir_environment_wins_over_the_project_pointer(harness, tmp_path, monkeypatch) -> None:
    (tmp_path / ".git").mkdir()
    active = harness()
    reported = harness()
    reported.finish("the user stopped the run")
    reported.report()
    monkeypatch.setenv(PROJECT_ENV, str(tmp_path))
    payload = _edit(tmp_path / CUDA_SOURCE, cwd=active.work)

    monkeypatch.setenv(hook.WORK_ENV, str(active.work))
    assert hook.guard(payload) == hook.SOURCE_REASON
    monkeypatch.delenv(hook.WORK_ENV)
    assert hook.guard(payload) is None


def test_a_pointer_to_a_missing_work_dir_is_ignored(harness, tmp_path, monkeypatch) -> None:
    (tmp_path / ".git").mkdir()
    h = harness()
    monkeypatch.setenv(PROJECT_ENV, str(tmp_path))
    payload = _edit(tmp_path / CUDA_SOURCE, cwd=tmp_path)
    assert hook.guard(payload) == hook.SOURCE_REASON

    relocated = h.work.rename(tmp_path / "relocated")
    assert hook.guard(payload) is None
    assert hook.guard(_edit(tmp_path / CUDA_SOURCE, cwd=relocated)) == hook.SOURCE_REASON


def test_writing_the_project_pointer_keeps_run_evidence(harness, tmp_path, monkeypatch) -> None:
    import flagmega.cli as cli

    h = harness()
    assert not (tmp_path / POINTER_FILE).exists()
    (tmp_path / ".git").write_text("gitdir: elsewhere\n", encoding="utf-8")
    state_mod._save_state(h.work, h.state)
    assert not (tmp_path / POINTER_FILE).exists()
    (tmp_path / ".git").unlink()
    (tmp_path / ".git").mkdir()
    _running(h)
    snapshot = state_mod.state_path(h.work)
    events = state_mod.events_path(h.work)
    before_sha = hashlib.sha256(snapshot.read_bytes()).hexdigest()
    before_events = events.read_bytes()

    (h.work / ".git").mkdir()
    monkeypatch.chdir(tmp_path)
    state_mod._save_state(h.work.relative_to(tmp_path), h.state)

    assert json.loads((h.work / POINTER_FILE).read_text(encoding="utf-8")) == _pointer(h.work)
    assert json.loads((tmp_path / POINTER_FILE).read_text(encoding="utf-8")) == _pointer(h.work)
    assert json.loads(snapshot.read_bytes())["revision"] == h.state["revision"]
    assert hashlib.sha256(snapshot.read_bytes()).hexdigest() == before_sha
    assert events.read_bytes() == before_events

    (h.work / POINTER_FILE).unlink()
    assert cli.main(["opt", "init", "--work-dir", str(h.work), "--apply"]) == 0
    assert json.loads((h.work / POINTER_FILE).read_text(encoding="utf-8")) == _pointer(h.work)
    assert hashlib.sha256(snapshot.read_bytes()).hexdigest() == before_sha
    assert events.read_bytes() == before_events


def test_init_publishes_the_project_pointer_only_after_freezing(manifest, tmp_path, monkeypatch) -> None:
    import flagmega.cli as cli

    (tmp_path / ".git").mkdir()
    work = tmp_path / "runs" / "demo"
    pointer = tmp_path / POINTER_FILE
    args = ["opt", "init", "--work-dir", str(work)]
    assert cli.main([*args, "--answers", json.dumps(manifest())]) == 0
    assert not pointer.exists()
    assert cli.main([*args, "--apply"]) == 0
    assert json.loads(pointer.read_text(encoding="utf-8")) == _pointer(work)
    assert not state_mod.state_path(work).exists()

    monkeypatch.delenv(PROJECT_ENV, raising=False)
    monkeypatch.setattr(hook, "__file__", str(tmp_path / HOOK.relative_to(REPO)))
    assert hook.guard(_edit(tmp_path / CUDA_SOURCE, cwd=tmp_path / "src")) == hook.SOURCE_REASON


def test_init_writes_the_draft_in_the_configured_work_dir(tmp_path, monkeypatch, capsys) -> None:
    import flagmega.cli as cli

    work = tmp_path / "configured"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(hook.WORK_ENV, str(work))
    assert cli.main(["opt", "init"]) == 0
    capsys.readouterr()
    assert task_mod.task_path(work).is_file()
    assert not task_mod.task_path(tmp_path).exists()


def test_a_draft_or_a_reported_run_is_inactive(tmp_path, harness) -> None:
    draft = tmp_path / "draft"
    task_mod.write_draft(draft)
    assert hook.find_work_dir(draft) == draft.resolve()
    assert hook.is_active(draft, None) is False
    assert hook.guard(_bash("codex exec hi"), work=draft) is None

    h = harness()
    assert hook.is_active(h.work, None) is True
    h.finish("the user stopped the run")
    h.report()
    assert hook.is_active(h.work, state_mod.load_state(h.work)) is False
    assert hook.guard(_bash("codex exec hi"), work=h.work) is None


# ---------------------------------------------------------------------------
# guard: direct codex launches


@pytest.mark.parametrize(
    "command",
    [
        'codex exec "implement the kernel"',
        "cd /tmp && codex exec -m gpt-6.2-sol - < prompt.md",
        "nohup codex exec hi > log 2>&1 &",
        "timeout 3600 /usr/local/bin/codex exec hi",
        'bash -lc "codex exec hi"',
        "FOO=1 codex exec hi | tee out.log",
        "x=$(codex exec hi)",
        "cat prompt.md | codex e -",
    ],
)
def test_direct_codex_launches_are_refused(harness, command) -> None:
    h = harness()
    reason = hook.guard(_bash(command), work=h.work)
    assert reason is not None and "opt dispatch" in reason


@pytest.mark.parametrize(
    "command",
    [
        'grep -rn "codex exec" docs/',
        "flagmega opt dispatch --kind command -- codex exec hi",
        "codex --version",
        "echo 'codex exec is how a job runs'",
    ],
)
def test_mentions_of_codex_are_not_launches(harness, command) -> None:
    h = harness()
    assert hook.guard(_bash(command), work=h.work) is None


# ---------------------------------------------------------------------------
# guard: the state belongs to `flagmega opt`


@pytest.mark.parametrize(
    "command",
    [
        "echo '{}' > .local/optimize/state/run.json",
        "cat patch >> .local/optimize/state/events.jsonl",
        "sed -i 's/S1/S2/' .local/optimize/state/run.json",
        "rm -f .local/optimize/state/run.json",
        "rm -rf .local/optimize",
        "mv /tmp/x .local/optimize/task.frozen.yaml",
        "cp /tmp/forged.json .local/optimize/jobs/j1/done.json",
        "jq '.phase=\"S2\"' run.json | tee .local/optimize/state/run.json",
        "python3 -c \"open('.local/optimize/state/run.json','w').write('{}')\"",
        "python3 - <<'EOF'\nimport json\njson.dump({}, open('.local/optimize/jobs/j1/done.json', 'w'))\nEOF",
        'bash -c "echo x > .local/optimize/state/run.json"',
    ],
)
def test_shell_writes_to_the_run_state_are_refused(harness, command) -> None:
    h = harness()
    reason = hook.guard(_bash(command), work=h.work)
    assert reason is not None and "flagmega opt" in reason


@pytest.mark.parametrize(
    "command",
    [
        "cat .local/optimize/state/run.json",
        "jq .phase .local/optimize/state/run.json",
        "cp .local/optimize/state/run.json /tmp/run.json",
        "python3 -c \"import json; print(json.load(open('.local/optimize/state/run.json'))['phase'])\"",
        "ls .local/optimize/jobs/",
        "flagmega opt status --json > /tmp/status.json",
        "sed -n 1,20p .local/optimize/task.frozen.yaml",
        "vim .local/optimize/task.yaml",
    ],
)
def test_reading_the_run_state_is_allowed(harness, command) -> None:
    h = harness()
    assert hook.guard(_bash(command), work=h.work) is None


@pytest.mark.parametrize("tool", ["Write", "Edit", "MultiEdit", "NotebookEdit"])
def test_file_tools_cannot_edit_the_run_state(harness, tool) -> None:
    h = harness()
    optimize = h.work / ".local" / "optimize"
    for target in (
        optimize / "state" / "run.json",
        optimize / "state" / "events.jsonl",
        optimize / "jobs" / "j1" / "done.json",
        optimize / "task.frozen.yaml",
        optimize / "task.frozen.sha256",
    ):
        assert hook.guard(_edit(target, tool), work=h.work) is not None, target
    assert hook.guard(_edit(".local/optimize/state/run.json", tool, cwd=h.work), work=h.work) is not None
    assert hook.guard(_edit(h.work / ".local" / "optimize" / "state" / ".." / "state" / "run.json", tool), work=h.work)
    assert hook.guard(_edit(optimize / "task.yaml", tool), work=h.work) is None
    assert hook.guard(_edit(h.work / "plans" / "g001.json", tool), work=h.work) is None


# ---------------------------------------------------------------------------
# guard: source changes belong to dispatched executors


@pytest.mark.parametrize(
    ("tool", "target"),
    [
        ("Edit", CUDA_SOURCE),
        ("Edit", "src/flagmega/codegen/triton/kernels/quantized/iq4_q8_projection/four_rows_native_v1.py.jinja"),
        ("Write", ".local/bench/four_rows/bench_v3.cu"),
        ("Write", ".local/bench/kernel.jinja"),
        ("Write", ".local/bench/kernel.ptx"),
        ("Write", ".local/bench/kernel.cuh"),
        ("MultiEdit", "src/flagmega/codegen/compiler.py"),
        ("NotebookEdit", "src/flagmega/codegen/probe.ipynb"),
    ],
)
def test_file_tools_cannot_write_source_during_an_active_run(harness, tmp_path, tool, target) -> None:
    h = harness()
    # The checkout and the optimization work directory can be separate.
    reason = hook.guard(_edit(target, tool, cwd=tmp_path), work=h.work)
    assert reason is not None
    assert "flagmega opt dispatch --kind codex --prompt-file" in reason
    assert "flagmega opt measure" in reason


@pytest.mark.parametrize(
    "target",
    [
        ".local/opt-run-mtp2/prompts/executor-x.md",
        ".local/bench/stdout.log",
        "docs/reference/cli.md",
        ".local/optimize/plans/g001.json",
        "src/flagmega/../flagmega_extra/compiler.py",
    ],
)
def test_file_tools_can_write_prompts_docs_plans_and_logs(harness, target) -> None:
    h = harness()
    assert hook.guard(_edit(target, "Write", cwd=h.work), work=h.work) is None


@pytest.mark.parametrize("target", ["", "invalid\0.cu"])
def test_empty_or_unresolvable_targets_are_not_source(harness, target) -> None:
    h = harness()
    assert hook.writes_source(target, h.work, str(h.work)) is False


def test_source_edits_are_allowed_after_the_run_is_reported(harness) -> None:
    h = harness()
    h.finish("the user stopped the run")
    h.report()
    assert hook.guard(_edit(CUDA_SOURCE, cwd=h.work), work=h.work) is None


def test_source_edits_are_allowed_without_a_run(tmp_path) -> None:
    assert hook.guard(_edit(CUDA_SOURCE, cwd=tmp_path)) is None


def test_the_source_guard_does_not_apply_to_bash(harness) -> None:
    h = harness()
    assert hook.guard(_bash(f"touch {CUDA_SOURCE}", cwd=h.work), work=h.work) is None


# ---------------------------------------------------------------------------
# guard: never poll while jobs run


@pytest.mark.parametrize(
    "command",
    [
        "sleep 60",
        "sleep 30 && flagmega opt status",
        "flagmega opt status; sleep 5",
        "watch -n 10 flagmega opt status",
        "tail -f .local/optimize/jobs/j-slow/stdout.log",
        "tail -n 50 -F .local/optimize/jobs/j-slow/stdout.log",
        "tail --follow=name log",
        "while true; do flagmega opt status; sleep 30; done",
        "until test -f done.json; do sleep 1; done",
        "flagmega opt wait --any --timeout 30",
        "python -m flagmega opt wait --timeout=5",
        'bash -c "sleep 120"',
        "timeout 600 tail -f log",
    ],
)
def test_polling_is_refused_while_jobs_run(harness, command) -> None:
    h = harness()
    _running(h)
    reason = hook.guard(_bash(command), work=h.work)
    assert reason is not None
    assert "j-slow" in reason and "opt wait --any" in reason


@pytest.mark.parametrize(
    "command",
    [
        "flagmega opt wait --any",
        "flagmega opt wait --any --timeout 3600",
        "flagmega opt status --json",
        "tail -n 100 .local/optimize/jobs/j-slow/stdout.log",
        "echo 'sleep 5 is polling'",
        "grep -rn sleep src/",
    ],
)
def test_waiting_and_reading_are_allowed_while_jobs_run(harness, command) -> None:
    h = harness()
    _running(h)
    assert hook.guard(_bash(command), work=h.work) is None


def test_sleep_is_allowed_when_nothing_runs(harness) -> None:
    h = harness()
    assert hook.guard(_bash("sleep 1"), work=h.work) is None
    assert hook.guard(_bash("tail -f log"), work=h.work) is None


# ---------------------------------------------------------------------------
# stop: a turn may end only if something will wake the orchestrator


def test_stop_is_refused_while_jobs_run_with_no_waiter(harness) -> None:
    h = harness()
    _running(h)
    reason = hook.stop({}, work=h.work)
    assert reason is not None
    assert "nothing is waiting" in reason and "opt wait --any" in reason
    assert hook.stop({"stop_hook_active": True}, work=h.work) is None


def test_a_stop_payload_without_its_fields_fails_open(harness) -> None:
    h = harness()
    _running(h)
    completed = _script("stop", {}, h.work)
    assert completed.returncode == 0


def test_stop_is_allowed_while_a_real_wait_blocks(harness) -> None:
    h = harness()
    slow = jobs.prepare(h.work, action="command", argv=[sys.executable, "-c", "pass"], job_id="j-slow")
    result: dict = {}
    waiter = threading.Thread(
        target=lambda: result.update(jobs.wait(h.work, [slow], timeout=30, interval=0.05))
    )
    waiter.start()
    try:
        deadline = time.monotonic() + 10
        while not hook.live_waiters(h.work) and time.monotonic() < deadline:
            time.sleep(0.02)
        assert hook.live_waiters(h.work) == [os.getpid()]
        assert hook.stop({}, work=h.work) is None
    finally:
        jobs.launch(h.work, slow)
        waiter.join(timeout=60)
    assert result["timed_out"] is False
    assert hook.live_waiters(h.work) == []
    assert list(jobs.waiters_dir(h.work).iterdir()) == []


def test_a_stale_waiter_marker_does_not_count(harness) -> None:
    h = harness()
    _running(h)
    directory = jobs.waiters_dir(h.work)
    directory.mkdir(parents=True)
    (directory / "1.dead.json").write_text(json.dumps({"pid": 2**31 - 1, "start": 1}), encoding="utf-8")
    reused = hook.process_start(os.getpid())
    (directory / "2.reused.json").write_text(
        json.dumps({"pid": os.getpid(), "start": (reused or 0) + 1}), encoding="utf-8"
    )
    (directory / "3.garbage.json").write_text("not json", encoding="utf-8")
    assert hook.live_waiters(h.work) == []
    assert hook.stop({}, work=h.work) is not None


def test_stop_is_allowed_when_blocked_on_the_user_or_idle(harness) -> None:
    h = harness()
    assert hook.stop({}, work=h.work) is None
    h.baseline()
    h.begin()
    _running(h)
    assert hook.stop({}, work=h.work) is not None
    h.block("accept the e2e gap?", ["yes", "no"])
    assert hook.stop({}, work=h.work) is None


# ---------------------------------------------------------------------------
# context


def test_context_falls_back_to_the_snapshot_when_the_cli_is_unavailable(harness, monkeypatch) -> None:
    h = harness()
    _running(h)
    monkeypatch.setenv(hook.PYTHON_ENV, str(h.work / "no-such-python"))
    text = hook.context({}, work=h.work)
    assert text is not None
    lines = text.splitlines()
    assert lines[0] == hook.CONTRACT
    assert lines[1] == f"work dir: {h.work}"
    assert "BASELINE" in text and "jobs: j-slow" in text
    assert lines[-1].startswith("next: ")


def test_context_injects_the_full_brief(harness) -> None:
    h = harness()
    text = hook.context({}, work=h.work)
    assert text is not None
    assert "[flagmega opt] demo — BASELINE" in text
    assert "opt measure --kind baseline" in text.splitlines()[-1]


def test_worker_hooks_scope_permissions_to_the_owning_run(harness, tmp_path, monkeypatch) -> None:
    h = harness()
    _running(h)
    directory = hook.optimize_dir(h.work) / "jobs/j-slow"
    monkeypatch.setenv("FLAGMEGA_JOB_ID", " j-slow ")
    monkeypatch.setenv("FLAGMEGA_WORK_DIR", str(h.work))
    monkeypatch.setenv("FLAGMEGA_JOB_DIR", str(directory))
    source = h.work / "src/flagmega/compile.py"

    assert hook.stop({}, h.work) is None
    notice = hook.context({}, h.work)
    assert notice.startswith("[flagmega opt worker] job j-slow")
    assert "opt wait --any" not in notice
    for path in (source, directory / "result.json"):
        assert hook.guard(_edit(path), h.work) is None
    for path in ("state/run.json", "task.frozen.yaml", "jobs/another/result.json"):
        assert hook.guard(_edit(hook.optimize_dir(h.work) / path), h.work)
    for command in (
        'echo "{}" > "$FLAGMEGA_JOB_DIR/result.json"',
        f"tee {directory}/runs.json",
        f"""python3 -c "open('{directory}/runs.json', 'w').write('[]')" """,
        "flagmega opt profile capture --help",
        "python3 -m flagmega opt kernel trace --help",
        "flagmega opt devices",
    ):
        assert hook.guard(_bash(command, h.work), h.work) is None, command
    for command in (
        "flagmega opt wait --any",
        "python3 -m flagmega opt profile --file capture",
        "bash -c 'flagmega opt kernel record --file trace'",
        "codex exec",
        f"echo x > {directory}/runs.json >> .local/optimize/state/run.json",
        'echo x > "$FLAGMEGA_JOB_DIR/../another/result.json"',
        "echo x > .local/optimize/task.frozen.yaml",
        "cp here .local/optimize/jobs/another/result.json",
    ):
        assert hook.guard(_bash(command, h.work), h.work), command
    monkeypatch.setenv("FLAGMEGA_WORK_DIR", str(tmp_path / "another-run"))
    assert hook.active_worker_job(h.work, hook.read_state(h.work)) == "j-slow"
    monkeypatch.setenv("FLAGMEGA_JOB_ID", "another-job")
    assert hook.active_worker_job(h.work, hook.read_state(h.work)) is None
    assert hook.guard(_edit(source), h.work) == hook.SOURCE_REASON
    assert "opt wait --any" in hook.stop({}, h.work)


def test_context_is_silent_without_an_active_task(tmp_path) -> None:
    assert hook.context({"cwd": str(tmp_path)}) is None


# ---------------------------------------------------------------------------
# the script entry point, as Claude Code runs it


def test_the_script_blocks_with_exit_two_and_a_reason(harness) -> None:
    h = harness()
    completed = _script("guard", _bash("codex exec hi", cwd=h.work), h.work)
    assert completed.returncode == hook.BLOCK
    assert completed.stderr.startswith("flagmega opt: launch codex through")

    _running(h)
    completed = _script("stop", {"cwd": str(h.work)}, h.work)
    assert completed.returncode == hook.BLOCK
    assert "nothing is waiting" in completed.stderr


def test_the_script_reads_the_work_dir_from_the_environment(harness, tmp_path) -> None:
    h = harness()
    elsewhere = tmp_path / "cwd"
    elsewhere.mkdir()
    completed = _script("guard", _bash("codex exec hi"), elsewhere, env={hook.WORK_ENV: str(h.work)})
    assert completed.returncode == hook.BLOCK
    assert _script("guard", _bash("codex exec hi"), elsewhere).returncode == 0


@pytest.mark.parametrize("stdin", ["", "not json", "[1, 2]", '{"tool_name": "Bash", "tool_input": "x"}'])
def test_the_script_fails_open_on_a_bad_payload(harness, stdin) -> None:
    h = harness()
    for mode in ("guard", "stop", "context", "unknown"):
        completed = subprocess.run(
            [sys.executable, "-I", str(HOOK), mode],
            input=stdin, capture_output=True, text=True, cwd=h.work, timeout=60, check=False,
        )
        assert completed.returncode == 0, (mode, completed.stderr)
        assert completed.stderr == ""


@pytest.mark.parametrize("mode", ["guard", "stop", "context"])
def test_an_exception_inside_a_hook_fails_open(monkeypatch, mode) -> None:
    def broken(*args, **kwargs):
        raise RuntimeError("bug in the hook")

    monkeypatch.setattr(hook, mode, broken)
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(_bash("codex exec hi"))))
    assert hook.main([mode]) == hook.ALLOW


def test_the_script_fails_open_on_an_unreadable_state(harness) -> None:
    h = harness()
    state_mod.state_path(h.work).write_text("{ torn", encoding="utf-8")
    # A direct codex launch is refused by a healthy active guard; the unreadable
    # snapshot must make the guard do nothing instead.
    completed = _script("guard", _bash("codex exec hi", cwd=h.work), h.work)
    assert completed.returncode == 0


def test_a_valid_but_empty_snapshot_is_not_an_active_run(harness) -> None:
    h = harness()
    state_mod.state_path(h.work).write_text("{}", encoding="utf-8")
    completed = _script("guard", _bash("codex exec hi", cwd=h.work), h.work)
    assert completed.returncode == 0


# ---------------------------------------------------------------------------
# the committed settings


def _hook_commands(event: str) -> list[dict]:
    settings = json.loads(SETTINGS.read_text(encoding="utf-8"))
    return [entry for group in settings["hooks"][event] for entry in group["hooks"]]


def test_the_committed_settings_wire_every_hook() -> None:
    settings = json.loads(SETTINGS.read_text(encoding="utf-8"))
    groups = settings["hooks"]
    assert set(groups) == {"SessionStart", "UserPromptSubmit", "PreToolUse", "Stop"}
    assert set(groups["SessionStart"][0]["matcher"].split("|")) == {"startup", "resume", "clear", "compact"}
    assert set(groups["PreToolUse"][0]["matcher"].split("|")) == {"Bash", "Write", "Edit", "MultiEdit", "NotebookEdit"}
    modes = {
        "SessionStart": "context",
        "UserPromptSubmit": "context",
        "PreToolUse": "guard",
        "Stop": "stop",
    }
    for event, mode in modes.items():
        [entry] = _hook_commands(event)
        assert entry["type"] == "command"
        assert entry["command"].endswith(f'exec python3 "$f" {mode}'), entry["command"]
        assert '"$CLAUDE_PROJECT_DIR/src/flagmega/optimize/hook.py"' in entry["command"]


@pytest.mark.parametrize("event", ["SessionStart", "PreToolUse", "Stop"])
def test_the_settings_commands_fail_open_outside_a_checkout(tmp_path, event) -> None:
    """A missing hook script must exit 0, never 2 (which would block every tool call)."""

    [entry] = _hook_commands(event)
    environment = dict(os.environ, CLAUDE_PROJECT_DIR=str(tmp_path))
    completed = subprocess.run(
        ["sh", "-c", entry["command"]], input="{}", capture_output=True, text=True,
        cwd=tmp_path, env=environment, timeout=60, check=False,
    )
    assert completed.returncode == 0, completed.stderr


def test_the_settings_commands_block_through_the_real_script(harness, tmp_path) -> None:
    h = harness()
    project = tmp_path / "project"
    project.mkdir()
    (project / "src").symlink_to(REPO / "src", target_is_directory=True)
    [entry] = _hook_commands("PreToolUse")
    environment = {key: value for key, value in os.environ.items() if key != hook.WORK_ENV}
    environment["CLAUDE_PROJECT_DIR"] = str(project)
    completed = subprocess.run(
        ["sh", "-c", entry["command"]], input=json.dumps(_bash("codex exec hi", cwd=h.work)),
        capture_output=True, text=True, cwd=h.work, env=environment, timeout=60, check=False,
    )
    assert completed.returncode == hook.BLOCK, completed.stderr
