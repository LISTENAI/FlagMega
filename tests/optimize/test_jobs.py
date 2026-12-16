# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Detached jobs: preparation, execution, result ingestion, and GPU leases."""

from __future__ import annotations

import errno
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from flagmega.optimize import jobs
from flagmega.optimize import resources
from flagmega.optimize import state as state_mod
from flagmega.optimize.errors import StateError

GPU0 = {"index": 0, "name": "NVIDIA GeForce RTX 5090"}


def test_codex_defaults_to_high_effort(harness) -> None:
    h = harness()
    job_id = jobs.prepare(h.work, action="codex", prompt="implement the plan")
    document = json.loads((jobs.job_dir(h.work, job_id) / "command.json").read_text())
    assert jobs.DEFAULT_EFFORT == document["effort"] == "high"
    assert "model_reasoning_effort=high" in document["argv"]


@pytest.mark.parametrize("layout", ["src", "."])
def test_worktree_package_takes_precedence_in_the_child(tmp_path, harness, layout) -> None:
    h = harness()
    checkout = tmp_path / "checkout"
    package = checkout / layout / "flagmega"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("MARKER = 'executor checkout'\n")
    cwd = checkout / "examples" / "nested"
    cwd.mkdir(parents=True)
    job_id = jobs.prepare(
        h.work, action="command", worktree=cwd,
        argv=[sys.executable, "-c", "import flagmega; print(flagmega.MARKER)"],
    )

    done = jobs.exec_job(h.work, job_id)
    assert done["status"] == "succeeded", done
    assert "executor checkout" in (jobs.job_dir(h.work, job_id) / "log.txt").read_text()
    paths = jobs.worker_environment(cwd)["PYTHONPATH"].split(os.pathsep)
    assert paths[0] == str(package.parent)
    assert paths[1] == jobs.worker_environment()["PYTHONPATH"].split(os.pathsep)[0]


@pytest.mark.parametrize("exit_code", [0, 3])
@pytest.mark.parametrize("cross_device", [False, True])
def test_worker_seeds_and_harvests_triton_files(
    harness, monkeypatch, exit_code, cross_device,
) -> None:
    h = harness()
    for variable in (
        "FLAGMEGA_OPT_CACHE_DIR", "FLAGMEGA_OPT_RDATA_CACHE_DIR",
        "FLAGMEGA_OPT_TRITON_SEED_DIR", "TRITON_CACHE_DIR",
    ):
        monkeypatch.delenv(variable, raising=False)
    cache_root = h.work / ".local" / "cache"
    seed = cache_root / "triton-seed"
    warmed = seed / "digest" / "existing.cubin"
    warmed.parent.mkdir(parents=True)
    warmed.write_bytes(b"warmed")
    occupied = seed / "digest" / "keep.cubin"
    occupied.write_bytes(b"shared")
    script = (
        "import os, sys; from pathlib import Path; "
        "cache = Path(os.environ['FLAGMEGA_OPT_CACHE_DIR']); "
        "assert Path(os.environ['FLAGMEGA_OPT_RDATA_CACHE_DIR']) == cache / 'rdata-cache'; "
        "assert Path(os.environ['FLAGMEGA_OPT_TRITON_SEED_DIR']) == cache / 'triton-seed'; "
        "triton = Path(os.environ['TRITON_CACHE_DIR']); "
        "assert triton == Path(os.environ['FLAGMEGA_JOB_DIR']) / 'triton-cache'; "
        "assert (triton / 'digest/existing.cubin').read_bytes() == b'warmed'; "
        "assert (triton / 'digest/keep.cubin').read_bytes() == b'job'; "
        "(triton / 'digest/new.cubin').write_bytes(b'compiled'); "
        "sys.exit(int(sys.argv[1]))"
    )
    job_id = jobs.prepare(
        h.work, action="command", argv=[sys.executable, "-c", script, str(exit_code)],
    )
    job_cache = jobs.job_dir(h.work, job_id) / "triton-cache" / "digest"
    job_cache.mkdir(parents=True)
    (job_cache / "keep.cubin").write_bytes(b"job")
    if cross_device:
        real_link = os.link

        def link(source, target, *args, **kwargs):
            if (seed in source.parents) != (seed in target.parents):
                raise OSError(errno.EXDEV, "cross-device link")
            return real_link(source, target, *args, **kwargs)

        monkeypatch.setattr(os, "link", link)

    done = jobs.exec_job(h.work, job_id)
    assert done["exit_code"] == exit_code, done
    assert (cache_root / "rdata-cache").is_dir()
    assert (cache_root / "integrity").is_dir()
    assert (job_cache / "existing.cubin").samefile(warmed) is not cross_device
    assert occupied.read_bytes() == b"shared"
    harvested = seed / "digest" / "new.cubin"
    if exit_code == 0:
        assert harvested.read_bytes() == b"compiled"
        assert (job_cache / "new.cubin").samefile(harvested) is not cross_device
    else:
        assert not harvested.exists()


@pytest.mark.parametrize("exit_code", [3, None], ids=["failure", "timeout"])
def test_worker_harvests_only_completed_groups_after_an_unsuccessful_run(
    harness, monkeypatch, exit_code,
) -> None:
    h = harness()
    seed = h.work / "seed"
    monkeypatch.setenv("FLAGMEGA_OPT_TRITON_SEED_DIR", str(seed))
    monkeypatch.delenv("TRITON_CACHE_DIR", raising=False)
    script = """
import os
import sys
import time
from pathlib import Path

cache = Path(os.environ['TRITON_CACHE_DIR'])
for filename in (
    'compiled/kernel.cubin', 'compiled/kernel.ttgir', 'compiled/__grp__kernel.json',
    'launcher/launcher.so', 'partial/kernel.cubin',
    'compiled/tmp.pid_42/kernel.cubin', 'compiled/.lock',
    'tmp.pid_42/__grp__kernel.json', '.staging/launcher.so',
):
    entry = cache / filename
    entry.parent.mkdir(parents=True, exist_ok=True)
    entry.write_text(filename)
if sys.argv[1] == 'None':
    time.sleep(30)
else:
    sys.exit(int(sys.argv[1]))
"""
    job_id = jobs.prepare(
        h.work, action="command", argv=[sys.executable, "-c", script, str(exit_code)],
        timeout=2,
    )

    done = jobs.exec_job(h.work, job_id)

    assert done["status"] == "failed", done
    assert done["exit_code"] == exit_code, done
    assert (seed / "compiled" / "kernel.ttgir").read_text() == "compiled/kernel.ttgir"
    assert (seed / "compiled" / "kernel.cubin").is_file()
    assert (seed / "compiled" / "__grp__kernel.json").is_file()
    assert (seed / "launcher" / "launcher.so").is_file()
    assert not (seed / "partial").exists()
    assert not (seed / "compiled" / "tmp.pid_42").exists()
    assert not (seed / "compiled" / ".lock").exists()
    assert not (seed / "tmp.pid_42").exists()
    assert not (seed / ".staging").exists()


@pytest.mark.parametrize("sandbox", [None, "", "read-only"])
def test_prepare_builds_the_codex_command(harness, monkeypatch, sandbox) -> None:
    monkeypatch.delenv("FLAGMEGA_CODEX_BIN", raising=False)
    if sandbox is None:
        monkeypatch.delenv("FLAGMEGA_CODEX_SANDBOX", raising=False)
    else:
        monkeypatch.setenv("FLAGMEGA_CODEX_SANDBOX", sandbox)
    h = harness()
    job_id = jobs.prepare(
        h.work,
        action="codex",
        label="graph plan",
        prompt="plan the graph",
        worktree=h.work,
        model="gpt-6.2-sol",
        effort="xhigh",
    )
    document = json.loads(
        (jobs.job_dir(h.work, job_id) / "command.json").read_text(encoding="utf-8")
    )
    assert document["argv"][:3] == ["codex", "exec", "-C"]
    assert "-m" in document["argv"]
    assert "gpt-6.2-sol" in document["argv"]
    assert "model_reasoning_effort=xhigh" in document["argv"]
    assert document["sandbox"] == (sandbox or "danger-full-access")
    assert document["argv"][document["argv"].index("-s") + 1] == document["sandbox"]
    add_dir = document["argv"].index("--add-dir")
    assert document["argv"][add_dir + 1] == str(jobs.job_dir(h.work, job_id))
    assert document["gpus"] == []
    assert (
        jobs.job_dir(h.work, job_id) / "prompt.md"
    ).read_text(encoding="utf-8") == "plan the graph"

    state = state_mod.load_state(h.work)
    assert state["jobs"][job_id]["status"] == "running"
    assert state["jobs"][job_id]["label"] == "graph plan"


def test_prepare_refuses_a_codex_job_without_a_prompt(harness) -> None:
    h = harness()
    with pytest.raises(Exception, match="needs a prompt"):
        jobs.prepare(h.work, action="codex")


def test_exec_job_records_success(harness) -> None:
    h = harness()
    job_id = jobs.prepare(
        h.work,
        action="command",
        label="echo",
        argv=[sys.executable, "-c", "print('hello')"],
    )
    done = jobs.exec_job(h.work, job_id)

    assert done["status"] == "succeeded"
    assert done["exit_code"] == 0
    assert jobs.read_done(h.work, job_id)["status"] == "succeeded"
    assert "hello" in (jobs.job_dir(h.work, job_id) / "log.txt").read_text(encoding="utf-8")

    state = state_mod.load_state(h.work)
    assert state["jobs"][job_id]["status"] == "succeeded"
    assert state["jobs"][job_id]["exit_code"] == 0


def test_exec_job_records_a_failure(harness) -> None:
    h = harness()
    job_id = jobs.prepare(
        h.work,
        action="command",
        argv=[sys.executable, "-c", "raise SystemExit(3)"],
    )
    done = jobs.exec_job(h.work, job_id)

    assert done["status"] == "failed"
    assert done["exit_code"] == 3
    assert state_mod.load_state(h.work)["jobs"][job_id]["status"] == "failed"


def test_result_json_is_accepted_and_exposed(harness) -> None:
    h = harness()
    script = (
        "import json, os, pathlib; "
        "pathlib.Path(os.environ['FLAGMEGA_JOB_DIR'], 'result.json')"
        ".write_text(json.dumps({'ok': True}))"
    )
    job_id = jobs.prepare(
        h.work, action="command", argv=[sys.executable, "-c", script]
    )
    done = jobs.exec_job(h.work, job_id)

    assert done["status"] == "succeeded"
    assert done["result_ok"] is True
    assert done["result"] == str(jobs.job_dir(h.work, job_id) / "result.json")


def test_invalid_result_json_fails_the_job(harness) -> None:
    h = harness()
    script = (
        "import os, pathlib; "
        "pathlib.Path(os.environ['FLAGMEGA_JOB_DIR'], 'result.json').write_text('[1, 2]')"
    )
    job_id = jobs.prepare(
        h.work, action="command", argv=[sys.executable, "-c", script]
    )
    done = jobs.exec_job(h.work, job_id)

    assert done["status"] == "failed"
    assert "result.json" in done["error"]


def test_a_result_reporting_failure_fails_the_job_despite_exit_zero(harness) -> None:
    h = harness()
    script = (
        "import json, os, pathlib; "
        "pathlib.Path(os.environ['FLAGMEGA_JOB_DIR'], 'result.json')"
        ".write_text(json.dumps({'status': 'failed', 'summary': 'the numerical gate failed'}))"
    )
    job_id = jobs.prepare(h.work, action="command", argv=[sys.executable, "-c", script])
    done = jobs.exec_job(h.work, job_id)

    assert done["status"] == "failed"
    assert "reported 'failed'" in done["error"]
    assert state_mod.load_state(h.work)["jobs"][job_id]["status"] == "failed"


def test_a_job_holds_its_lease_while_it_runs(harness) -> None:
    h = harness()
    script = (
        "import os, sys; "
        "from flagmega.optimize import resources; "
        "ok = (os.environ.get('CUDA_VISIBLE_DEVICES') == '0' "
        "and resources.holder(0) is not None and resources.holder(0).get('job') == os.environ['FLAGMEGA_JOB_ID']); "
        "sys.exit(0 if ok else 4)"
    )
    job_id = jobs.prepare(
        h.work, action="command", argv=[sys.executable, "-c", script], gpus=[GPU0]
    )
    done = jobs.exec_job(h.work, job_id)

    assert done["status"] == "succeeded", done
    assert done["gpus"] == [{"index": 0, "name": "NVIDIA GeForce RTX 5090"}]
    assert resources.available([0]) == [{"index": 0, "name": ""}]


def test_a_busy_card_fails_the_job_after_its_lease_budget(harness) -> None:
    h = harness()
    holder = resources.try_lease(GPU0)
    assert holder is not None
    try:
        job_id = jobs.prepare(
            h.work, action="command", argv=[sys.executable, "-c", "pass"], gpus=[GPU0], timeout=0.2
        )
        done = jobs.exec_job(h.work, job_id)
    finally:
        holder.release()
    assert done["status"] == "failed"
    assert "busy" in done["error"]


def test_wait_times_out_on_a_job_that_never_ran(harness) -> None:
    h = harness()
    job_id = jobs.prepare(
        h.work, action="command", argv=[sys.executable, "-c", "pass"]
    )
    report = jobs.wait(h.work, [job_id], timeout=0.05)
    assert report["timed_out"] is True
    assert report["running"] == [job_id]
    assert report["jobs"] == []


def test_wait_any_returns_at_the_first_result(harness) -> None:
    h = harness()
    slow = jobs.prepare(
        h.work,
        action="command",
        argv=[sys.executable, "-c", "import time; time.sleep(30)"],
    )
    quick = jobs.prepare(h.work, action="command", argv=[sys.executable, "-c", "pass"])
    jobs.launch(h.work, quick)

    report = jobs.wait(h.work, [slow, quick], any_=True, timeout=60)
    assert report["timed_out"] is False
    assert [job["id"] for job in report["jobs"]] == [quick]
    assert report["running"] == [slow]


def test_reconcile_ingests_a_finished_job_and_is_idempotent(harness) -> None:
    h = harness()
    job_id = jobs.prepare(
        h.work, action="command", argv=[sys.executable, "-c", "pass"]
    )
    done = {
        "schema": jobs.DONE_SCHEMA,
        "job_id": job_id,
        "status": "succeeded",
        "exit_code": 0,
        "finished_at": "2026-01-01T00:00:00Z",
    }
    (jobs.job_dir(h.work, job_id) / "done.json").write_text(
        json.dumps(done), encoding="utf-8"
    )

    assert jobs.reconcile(h.work) == [job_id]
    assert state_mod.load_state(h.work)["jobs"][job_id]["status"] == "succeeded"
    assert jobs.reconcile(h.work) == []


def test_reconcile_fails_a_worker_that_died(harness) -> None:
    h = harness()
    h.apply(
        {
            "type": "record_job",
            "job_id": "jdead",
            "action": "command",
            "pid": 2**31 - 1,
        }
    )

    assert jobs.reconcile(h.work) == ["jdead"]
    record = state_mod.load_state(h.work)["jobs"]["jdead"]
    assert record["status"] == "failed"
    assert "without recording a result" in record["error"]
    assert jobs.reconcile(h.work) == []


def test_reconcile_keeps_a_receipt_published_after_the_liveness_check(harness, monkeypatch) -> None:
    """A worker that writes done.json just before exiting is not overwritten."""

    h = harness()
    job_id = jobs.prepare(h.work, action="command", argv=[sys.executable, "-c", "pass"])

    def gone(work, ident, record):
        jobs._write_json(
            jobs.done_path(h.work, ident),
            {
                "schema": jobs.DONE_SCHEMA,
                "job_id": ident,
                "status": "succeeded",
                "exit_code": 0,
                "finished_at": h.at(1),
            },
        )
        return "worker exited without recording a result"

    monkeypatch.setattr(jobs, "_worker_gone", gone)
    assert jobs.reconcile(h.work) == [job_id]
    assert jobs.read_done(h.work, job_id)["status"] == "succeeded"
    assert state_mod.load_state(h.work)["jobs"][job_id]["status"] == "succeeded"


def test_a_receipt_for_another_job_is_ignored(harness) -> None:
    h = harness()
    h.apply({"type": "record_job", "job_id": "j1", "action": "command", "pid": 2**31 - 1})
    jobs._write_json(
        jobs.done_path(h.work, "j1"),
        {
            "schema": jobs.DONE_SCHEMA,
            "job_id": "j2",
            "status": "succeeded",
            "exit_code": 0,
            "finished_at": h.at(1),
        },
    )
    assert jobs.read_done(h.work, "j1") is None
    assert jobs.reconcile(h.work) == ["j1"]
    assert state_mod.load_state(h.work)["jobs"]["j1"]["status"] == "failed"


def test_a_receipt_without_a_terminal_status_is_ignored(harness) -> None:
    h = harness()
    h.apply({"type": "record_job", "job_id": "j1", "action": "command", "pid": 2**31 - 1})
    jobs._write_json(
        jobs.done_path(h.work, "j1"),
        {
            "schema": jobs.DONE_SCHEMA,
            "job_id": "j1",
            "status": "running",
            "exit_code": None,
            "finished_at": h.at(1),
        },
    )
    assert jobs.read_done(h.work, "j1") is None


def test_an_unreadable_receipt_is_ignored(harness) -> None:
    h = harness()
    h.apply({"type": "record_job", "job_id": "j1", "action": "command", "pid": 2**31 - 1})
    path = jobs.done_path(h.work, "j1")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\xff\xfe")
    assert jobs.read_done(h.work, "j1") is None


def test_wait_returns_when_a_worker_died(harness) -> None:
    """``wait`` reconciles, so a dead worker ends the wait instead of hanging it."""

    h = harness()
    h.apply({"type": "record_job", "job_id": "jdead", "action": "command", "pid": 2**31 - 1})
    report = jobs.wait(h.work, ["jdead", "jdead"], timeout=5)
    assert report["timed_out"] is False
    assert [job["id"] for job in report["jobs"]] == ["jdead"]


def test_wait_any_reports_a_job_that_already_finished(harness) -> None:
    """A fast job may finish between ``dispatch`` and ``wait``; report its receipt."""

    h = harness()
    job_id = jobs.prepare(h.work, action="command", argv=[sys.executable, "-c", "pass"])
    jobs.exec_job(h.work, job_id)

    report = jobs.wait(h.work, any_=True)
    assert report["timed_out"] is False
    assert [job["id"] for job in report["jobs"]] == [job_id]
    assert report["jobs"][0]["status"] == "succeeded"
    assert jobs.wait(h.work)["jobs"] == []


def test_wait_rejects_an_unknown_job(harness) -> None:
    h = harness()
    with pytest.raises(Exception, match="does not exist"):
        jobs.wait(h.work, ["missing"], timeout=0.1)


def test_spawn_runs_detached_and_wait_returns(harness) -> None:
    h = harness()
    job_id = jobs.spawn(
        h.work, action="command", argv=[sys.executable, "-c", "print('detached')"]
    )
    report = jobs.wait(h.work, [job_id], timeout=60)
    records = {job["id"]: job for job in report["jobs"]}

    assert report["timed_out"] is False
    assert records[job_id]["status"] == "succeeded"
    assert state_mod.load_state(h.work)["jobs"][job_id]["status"] == "succeeded"


def test_dispatch_records_and_launches_a_command(harness) -> None:
    h = harness()
    record = jobs.dispatch(
        h.work,
        {
            "kind": "command",
            "id": "j-test-1",
            "argv": [sys.executable, "-c", "print('ok')"],
        },
    )

    assert record["id"] == "j-test-1"
    assert record["pid"] > 0
    report = jobs.wait(h.work, ["j-test-1"], timeout=60)
    assert report["jobs"][0]["status"] == "succeeded"


def test_dispatch_refuses_a_job_beyond_max_parallel_jobs(harness) -> None:
    h = harness(budgets={"max_parallel_jobs": 1})
    jobs.prepare(h.work, action="command", argv=[sys.executable, "-c", "pass"], job_id="j-first")
    with pytest.raises(Exception, match="max_parallel_jobs is 1"):
        jobs.dispatch(h.work, {"kind": "command", "id": "j-second", "argv": [sys.executable, "-c", "pass"]})
    assert not jobs.job_dir(h.work, "j-second").exists()


def test_dispatch_checks_the_requested_card_against_the_task_device(harness, monkeypatch) -> None:
    h = harness()
    monkeypatch.setattr(
        resources,
        "detect_devices",
        lambda *args, **kwargs: [
            {"index": 0, "name": "NVIDIA H800", "memory_mib": 81559.0, "uuid": "GPU-h800"},
            {"index": 1, "name": "NVIDIA GeForce RTX 5090", "memory_mib": 32607.0, "uuid": "GPU-5090"},
        ],
    )
    argv = [sys.executable, "-c", "pass"]
    with pytest.raises(Exception, match="not the task device"):
        jobs.dispatch(h.work, {"kind": "command", "argv": argv, "gpu": "0"})
    with pytest.raises(Exception, match="not present"):
        jobs.dispatch(h.work, {"kind": "command", "argv": argv, "gpu": "7"})
    with pytest.raises(Exception, match="needs 2 GPU"):
        jobs.dispatch(h.work, {"kind": "command", "argv": argv, "gpu": "auto", "gpus": 2})
    with pytest.raises(Exception, match="--gpus needs --gpu auto"):
        jobs.dispatch(h.work, {"kind": "command", "argv": argv, "gpus": 1})
    assert state_mod.load_state(h.work)["jobs"] == {}


def test_job_ids_are_validated_before_anything_is_written(harness) -> None:
    h = harness()
    with pytest.raises(Exception, match="must match"):
        jobs.prepare(h.work, action="command", argv=["true"], job_id="../escape")
    assert state_mod.load_state(h.work)["jobs"] == {}


def test_cancel_checks_worker_identity_and_retains_its_receipt(harness, monkeypatch) -> None:
    h = harness()
    job_id = jobs.prepare(h.work, action="command", argv=[sys.executable, "-c", "raise AssertionError"])
    h.apply({"type": "job_launched", "job_id": job_id, "pid": 32, "start_ticks": 123})
    jobs.child_pid_path(h.work, job_id).write_text("33\n")
    checked = []
    monkeypatch.setattr(jobs, "alive", lambda pid, ticks=None: checked.append((pid, ticks)) or False)
    monkeypatch.setattr(jobs, "_kill_group", lambda *args, **kwargs: pytest.fail("signalled a stale PID"))
    assert jobs.cancel(h.work, job_id, reason="stop")["status"] == "cancelled"
    assert checked == [(32, 123)]
    assert jobs.exec_job(h.work, job_id)["error"] == "stop"
    assert jobs.read_done(h.work, job_id)["status"] == "cancelled"
    with pytest.raises(StateError, match="already ended as cancelled"):
        jobs.cancel(h.work, job_id)


@pytest.mark.parametrize("change", ["start-job", "finish-job", "finish-run", "revision"])
def test_wait_follows_state_across_the_gap_between_jobs(harness, monkeypatch, change) -> None:
    h = harness()
    h.apply({"type": "record_job", "job_id": "previous", "action": "command"})
    h.apply({"type": "job_finished", "job_id": "previous", "status": "succeeded"})
    base = h.state["revision"]
    observing = threading.Event()
    changed = threading.Event()
    real_reconcile = jobs.reconcile

    def reconcile(work, ids=None):
        assert not observing.is_set() or changed.is_set()
        observing.set()
        assert changed.wait(5)
        ended = real_reconcile(work, ids)
        if ids == ["new"] and change == "start-job":
            state_mod.apply_event(work, {"type": "job_finished", "job_id": "new", "status": "succeeded"})
        return ended

    monkeypatch.setattr(jobs, "reconcile", reconcile)
    with ThreadPoolExecutor() as executor:
        options = {"since_revision": base} if change == "revision" else {"follow_state": True}
        future = executor.submit(jobs.wait, h.work, any_=True, timeout=5, interval=0.01, **options)
        try:
            assert observing.wait(5)
            assert not future.done()
            if change == "finish-run":
                h.finish("stopped")
            else:
                state_mod.apply_event(h.work, {"type": "record_job", "job_id": "new", "action": "command"})
                if change == "finish-job":
                    h.apply({"type": "job_finished", "job_id": "new", "status": "failed", "error": "test"})
        finally:
            changed.set()
        report = future.result(timeout=5)

    state = state_mod.load_state(h.work)
    assert report["revision"] == state["revision"]
    assert report["phase"] == state["phase"]
    assert report["state_changed"] is True
    assert report["timed_out"] is False
    assert report["running"] == (["new"] if change == "revision" else [])
    assert [job["id"] for job in report["jobs"]] == (["new"] if change.endswith("job") else [])
    assert not list(jobs.waiters_dir(h.work).glob("*.json"))


def test_follow_state_timeout_and_terminal_phase(harness) -> None:
    h = harness()
    report = jobs.wait(h.work, any_=True, follow_state=True, timeout=0.01)
    assert report == {
        "timed_out": True, "running": [], "jobs": [], "revision": h.state["revision"],
        "phase": "BASELINE", "stage": None, "state_changed": False,
    }
    h.finish("stopped")
    report = jobs.wait(h.work, follow_state=True, timeout=0)
    assert report["phase"] == "DONE"
    assert report["state_changed"] is False
    assert report["timed_out"] is False


def test_ascend_worker_uses_logic_ids_and_keeps_cann_environment(harness, monkeypatch):
    h = harness()
    monkeypatch.setenv("ASCEND_HOME_PATH", "/cann")
    monkeypatch.setenv("LD_LIBRARY_PATH", "/cann/lib64")
    monkeypatch.setenv("PATH", "/cann/bin", prepend=os.pathsep)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-unrelated")
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0")
    script = """
import os
assert os.environ["ASCEND_RT_VISIBLE_DEVICES"] == "4,5"
assert "CUDA_VISIBLE_DEVICES" not in os.environ
assert os.environ["ASCEND_HOME_PATH"] == "/cann"
assert os.environ["LD_LIBRARY_PATH"] == "/cann/lib64"
assert os.environ["PATH"].split(os.pathsep)[0] == "/cann/bin"
"""
    job_id = jobs.prepare(
        h.work, action="command", argv=[sys.executable, "-c", script],
        gpus=[
            {"index": index, "name": "Ascend910_9382", "vendor": "ascend", "uuid": f"ascend-{index}"}
            for index in (4, 5)
        ],
    )
    done = jobs.exec_job(h.work, job_id)
    assert done["status"] == "succeeded", done


def test_ascend_dispatch_uses_the_task_vendor(harness, monkeypatch):
    h = harness(device={"vendor": "ascend", "model": "Ascend910_9382"})
    calls = []

    def detect(*, vendor):
        calls.append(vendor)
        return [{"index": 0, "name": "Ascend910_9382", "uuid": "ascend-die", "vendor": "ascend"}]

    monkeypatch.setattr(resources, "detect_devices", detect)
    monkeypatch.setattr(jobs, "launch", lambda *args: 1)
    record = jobs.dispatch(h.work, {"kind": "command", "argv": ["true"], "gpu": "auto"})
    assert jobs.exec_job(h.work, record["id"])["status"] == "succeeded"
    assert calls == ["ascend", "ascend"]
