# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""The on-disk layout created and discovered by ``flagmega opt``."""

import json
import subprocess
from pathlib import Path

import pytest
import yaml

import flagmega.cli as cli
from flagmega.optimize import hook
from flagmega.optimize import jobs
from flagmega.optimize import state as state_mod
from flagmega.optimize import task as task_mod


@pytest.mark.parametrize("legacy", [False, True], ids=["local", "legacy"])
def test_init_ignores_only_generated_publication_files(tmp_path, legacy) -> None:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    if legacy:
        (tmp_path / "optimize" / "state").mkdir(parents=True)
    assert cli.main(["opt", "init", "--work-dir", str(tmp_path)]) == 0

    ignored = (
        "artifacts/generated_kernels.py",
        "artifacts/mtp/ir/final.py",
        "figures/comparison.json",
        "figures/data/profile.json",
    )
    if legacy:
        ignored += ("optimize/figures/sources/history.json",)
    tracked = (
        "artifacts/published.json",
        "artifacts/ir/final.il",
        "benchmark/kernels/bench_op.py",
        "figures/comparison.svg",
        "tir_decisions.py",
    )
    check = subprocess.run(
        ["git", "-C", str(tmp_path), "check-ignore", *ignored, *tracked],
        capture_output=True, text=True,
    )
    assert check.returncode == 0, check.stderr
    assert check.stdout.splitlines() == list(ignored)


def test_init_creates_the_local_layout(tmp_path, manifest, capsys) -> None:
    work = tmp_path / "work"
    run = work / ".local" / "optimize"
    init = ["opt", "init", "--work-dir", str(work)]

    assert cli.main([*init, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["draft"] == str(run / "task.yaml")
    assert (run / "task.yaml").is_file()
    assert not (run / "task.frozen.yaml").exists()
    for name in ("state", "jobs", "figures"):
        assert (run / name).is_dir()
    assert list((work / "artifacts").iterdir()) == [work / "artifacts" / ".gitkeep"]
    assert (work / "benchmark" / "kernels").is_dir()
    assert (work / "figures").is_dir()
    assert (work / ".gitignore").read_text().splitlines() == [
        "/.local", "/artifacts/**/*.py", "/figures/**/*.json",
    ]
    assert not (work / "optimize").exists()

    assert cli.main([*init, "--answers", json.dumps(manifest()), "--apply"]) == 0
    assert (run / "task.frozen.yaml").is_file()
    assert (run / "task.frozen.sha256").is_file()


def test_init_creates_ignored_trial_directories(tmp_path) -> None:
    assert cli.main(["opt", "init", "--work-dir", str(tmp_path)]) == 0
    local = tmp_path / ".local"
    for name in ("plans", "briefs", "cache", "artifacts"):
        assert (local / "optimize" / name).is_dir()
    for name in ("rdata-cache", "triton-seed"):
        assert (local / "cache" / name).is_dir()


def test_migrate_layout_rewrites_snapshot_and_repairable_events(
    harness, capsys, monkeypatch,
) -> None:
    work = harness().work
    legacy = work / "optimize"
    local = work / ".local" / "optimize"
    for name in ("plans", "briefs", "artifacts"):
        (work / name).mkdir()
        (work / name / "keep.txt").write_text(name)
    (work / ".gitignore").write_text("/keep")
    job_id = jobs.prepare(
        work, action="command", argv=["unused"], worktree=work / "plans",
    )
    snapshot = (legacy / "state" / "run.json").read_bytes()
    job = jobs.job_dir(work, job_id)
    result_path = job / "result.json"
    result_path.write_text("{}")
    state_mod.apply_event(work, {
        "type": "job_finished", "job_id": job_id, "status": "succeeded",
        "exit_code": 0, "result": str(result_path),
    })
    brief_job = jobs.prepare(
        work, action="command", argv=["unused"], worktree=work / "briefs",
    )
    state_mod.apply_event(work, {
        "type": "job_finished", "job_id": brief_job, "status": "succeeded",
        "exit_code": 0,
    })
    (legacy / "state" / "run.json").write_bytes(snapshot)
    monkeypatch.chdir(work.parent)
    command = ["opt", "migrate-layout", "--work-dir", work.name, "--json"]

    assert cli.main(command) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["already_local"] is False
    assert not legacy.exists()
    assert not (work / "plans").exists()
    assert not (work / "briefs").exists()
    for name in ("plans", "briefs"):
        assert (local / name / "keep.txt").read_text() == name
    assert (work / "artifacts" / "keep.txt").read_text() == "artifacts"
    assert (work / ".gitignore").read_text().splitlines() == [
        "/keep", "/.local", "/artifacts/**/*.py", "/figures/**/*.json",
    ]
    assert state_mod.ensure_state(work) == state_mod.load_state(work)
    record = state_mod.load_state(work)["jobs"][job_id]
    assert record["job_file"] == str(local / "jobs" / job_id)
    assert record["log"] == str(local / "jobs" / job_id / "log.txt")
    assert record["result"] == str(local / "jobs" / job_id / "result.json")
    assert record["worktree"] == str(local / "plans")
    assert state_mod.load_state(work)["jobs"][brief_job]["worktree"] == str(local / "briefs")
    assert Path(record["result"]).is_file()
    events = state_mod.read_events(work)
    assert events[-4]["event"]["job_file"] == record["job_file"]
    assert events[-3]["event"]["result"] == record["result"]
    job_events = [item["event"] for item in events if item["event"]["type"] == "record_job"]
    assert job_events[-2]["worktree"] == str(local / "plans")
    assert job_events[-1]["worktree"] == str(local / "briefs")
    assert record["status"] == "succeeded"
    assert cli.main(command) == 0
    assert json.loads(capsys.readouterr().out)["already_local"] is True


def test_migrate_layout_refuses_a_running_job(harness, capsys) -> None:
    work = harness().work
    jobs.prepare(work, action="command", argv=["unused"])
    assert cli.main(["opt", "migrate-layout", "--work-dir", str(work), "--json"]) == 1
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["code"] == "optimize_state_error"
    assert "cannot migrate layout while jobs are running" in error["message"]
    assert (work / "optimize" / "state" / "run.json").is_file()
    assert not (work / ".local").exists()


@pytest.mark.parametrize("original", [b"# existing\r\n/keep\r\n", b"/keep"])
def test_init_appends_the_gitignore_entries_once(tmp_path, original) -> None:
    ignore = tmp_path / ".gitignore"
    ignore.write_bytes(original)
    init = ["opt", "init", "--work-dir", str(tmp_path)]

    assert cli.main(init) == 0
    newline = b"" if original.endswith(b"\n") else b"\n"
    expected = original + newline + b"/.local\n/artifacts/**/*.py\n/figures/**/*.json\n"
    assert ignore.read_bytes() == expected
    assert cli.main([*init, "--force"]) == 0
    assert ignore.read_bytes() == expected


def test_init_keeps_a_legacy_run_and_prints_its_hint_once(tmp_path, manifest, capsys) -> None:
    legacy = tmp_path / "optimize"
    legacy.mkdir()
    draft = legacy / "task.yaml"
    original = yaml.safe_dump(manifest()).encode()
    draft.write_bytes(original)
    init = ["opt", "init", "--work-dir", str(tmp_path)]

    assert task_mod.optimize_dir(tmp_path) == legacy
    assert cli.main([*init, "--apply"]) == 0
    assert sum(".local/" in line for line in capsys.readouterr().out.splitlines()) == 1
    assert (legacy / "task.frozen.yaml").is_file()
    state_mod.ensure_state(tmp_path)
    snapshot = (legacy / "state" / "run.json").read_bytes()
    frozen = (legacy / "task.frozen.yaml").read_bytes()

    for command in ("init", "status", "brief", "status", "brief"):
        assert cli.main(["opt", command, "--work-dir", str(tmp_path)]) == 0
        assert ".local/" not in capsys.readouterr().out
    assert draft.read_bytes() == original
    assert (legacy / "task.frozen.yaml").read_bytes() == frozen
    assert (legacy / "state" / "run.json").read_bytes() == snapshot
    assert not (tmp_path / ".local").exists()


def test_init_preserves_legacy_layout_when_only_its_state_exists(tmp_path, capsys) -> None:
    legacy = tmp_path / "optimize"
    (legacy / "state").mkdir(parents=True)
    assert cli.main(["opt", "init", "--work-dir", str(tmp_path)]) == 0
    assert ".local/" in capsys.readouterr().out
    assert task_mod.optimize_dir(tmp_path) == legacy
    assert (legacy / "task.yaml").is_file()
    assert not (tmp_path / ".local").exists()


@pytest.mark.parametrize("layout", [Path("optimize"), Path(".local/optimize")])
def test_discovery_from_a_nested_cwd(tmp_path, monkeypatch, capsys, layout) -> None:
    run = tmp_path / layout
    run.mkdir(parents=True)
    (run / "task.yaml").touch()
    nested = tmp_path / "a" / "b"
    nested.mkdir(parents=True)
    monkeypatch.chdir(nested)

    assert hook.find_work_dir() == tmp_path
    assert task_mod.discover_work_dir() == tmp_path
    assert cli.main(["opt", "brief"]) == 0
    assert f"task draft at {layout}/task.yaml" in capsys.readouterr().out


@pytest.mark.parametrize("target", ["state/run.json", "jobs/j001/done.json"])
def test_hook_refuses_writes_under_the_local_run(tmp_path, target) -> None:
    run = tmp_path / ".local" / "optimize"
    run.mkdir(parents=True)
    (run / "task.yaml").touch()
    (run / "task.frozen.yaml").touch()
    path = run / target

    for tool, tool_input in (
        ("Write", {"file_path": str(path)}),
        ("Bash", {"command": f"echo x > {path.relative_to(tmp_path)}"}),
    ):
        payload = {"cwd": str(tmp_path), "tool_name": tool, "tool_input": tool_input}
        assert hook.guard(payload) == hook.STATE_REASON


@pytest.mark.parametrize("legacy", [False, True], ids=["local", "legacy"])
def test_figures_publish_defaults_to_the_layouts_figure_directory(tmp_path, manifest, capsys, legacy) -> None:
    if legacy:
        (tmp_path / "optimize" / "state").mkdir(parents=True)
    assert cli.main([
        "opt", "init", "--work-dir", str(tmp_path), "--answers", json.dumps(manifest()), "--apply",
    ]) == 0
    capsys.readouterr()
    state_mod.ensure_state(tmp_path)
    publish = ["opt", "figures", "publish", "--work-dir", str(tmp_path), "--json"]
    live = tmp_path / ("optimize" if legacy else ".local/optimize") / "figures"
    expected = live if legacy else tmp_path / "figures"

    assert cli.main(publish) == 0
    result = json.loads(capsys.readouterr().out)
    assert Path(result["output"]) == expected
    assert Path(result["snapshot"]).parent == expected / "snapshots"
    assert Path(result["snapshot"]).is_file()
    assert (live / "dashboard.md").is_file()

    override = tmp_path / "published"
    assert cli.main([*publish, "--output", str(override)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert Path(result["output"]) == override
    assert Path(result["snapshot"]).is_file()
