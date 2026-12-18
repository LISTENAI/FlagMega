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
from flagmega.optimize import state as state_mod
from flagmega.optimize import task as task_mod


def test_init_ignores_only_generated_publication_files(tmp_path) -> None:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    assert cli.main(["opt", "init", "--work-dir", str(tmp_path)]) == 0

    ignored = (
        "artifacts/generated_kernels.py",
        "artifacts/mtp/ir/final.py",
        "figures/comparison.json",
        "figures/data/profile.json",
    )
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


def test_retired_migrate_layout_command_is_rejected(tmp_path, capsys):
    with pytest.raises(SystemExit) as error:
        cli.main(["opt", "migrate-layout", "--work-dir", str(tmp_path)])
    assert error.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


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


@pytest.mark.parametrize("has_draft", [False, True])
def test_init_ignores_the_retired_run_directory(tmp_path, manifest, monkeypatch, has_draft):
    legacy = tmp_path / "optimize"
    (legacy / "state").mkdir(parents=True)
    state = legacy / "state" / "run.json"
    state.write_text("{}")
    if has_draft:
        (legacy / "task.yaml").write_text(yaml.safe_dump(manifest()))
    monkeypatch.chdir(tmp_path)
    assert not hook._has_task(tmp_path)
    assert task_mod.optimize_dir(tmp_path) == tmp_path / ".local" / "optimize"
    assert cli.main(["opt", "init", "--work-dir", str(tmp_path)]) == 0
    assert (task_mod.optimize_dir(tmp_path) / "task.yaml").is_file()
    assert state.read_text() == "{}"


def test_discovery_from_a_nested_cwd(tmp_path, monkeypatch, capsys) -> None:
    layout = Path(".local/optimize")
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


def test_figures_publish_defaults_to_the_work_directory(tmp_path, manifest, capsys) -> None:
    assert cli.main([
        "opt", "init", "--work-dir", str(tmp_path), "--answers", json.dumps(manifest()), "--apply",
    ]) == 0
    capsys.readouterr()
    state_mod.ensure_state(tmp_path)
    publish = ["opt", "figures", "publish", "--work-dir", str(tmp_path), "--json"]
    live = tmp_path / ".local" / "optimize" / "figures"
    expected = tmp_path / "figures"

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
