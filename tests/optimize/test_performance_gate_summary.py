# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
import runpy
from types import SimpleNamespace

import pytest


SCRIPT = Path(__file__).resolve().parents[2] / "ci" / "run-performance-gates.py"


@pytest.mark.parametrize("first_status", [0, 1, 2])
def test_runs_all_selected_gates_and_writes_one_table(tmp_path, monkeypatch, capsys, first_status):
    run_gates = runpy.run_path(str(SCRIPT))["run_gates"]
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    monkeypatch.setenv("DIST_DEV", "0")
    calls = []

    def run(command, *, cwd, env):
        calls.append(command)
        assert cwd == SCRIPT.parents[1]
        assert "GITHUB_STEP_SUMMARY" not in env
        assert env["DIST_DEV"] == ("1" if len(calls) == 1 else "0")
        status = first_status if len(calls) == 1 else 0
        if status != 2:
            path = Path(command[command.index("--result-json") + 1])
            path.write_text(json.dumps({
                "gpu": "NVIDIA H100 80GB HBM3",
                "target": "nvidia-sm90",
                "baseline_median_ms_per_token": 1.0,
                "candidate_median_ms_per_token": 1.2 if status else 1.0,
                "max_slowdown": 0.1,
            }))
        return SimpleNamespace(returncode=status)

    monkeypatch.setattr(run_gates.__globals__["subprocess"], "run", run)
    args = SimpleNamespace(model=["qwen3", "qwen4", "qwen4-ascend"], candidate_revision="tree", candidate_flagmega="mega")
    assert run_gates(args) == bool(first_status)
    assert len(calls) == 3
    assert calls[0][1] == "examples/02-qwen3-1.7b/benchmark/performance_gate.py"
    assert (SCRIPT.parents[1] / calls[0][1]).is_file()
    assert calls[1][1:3] == ["-m", "tests.integration.qwen4.performance_gate"]
    assert calls[2][1:5] == ["-m", "tests.integration.qwen4.performance_gate", "--target", "ascend-910"]
    table = summary.read_text()
    assert table in capsys.readouterr().out
    assert table.count("| Model |") == 1
    assert ("| Qwen4-35B-A3B IQ4_XS | NVIDIA H100 80GB HBM3 (`nvidia-sm90`) | "
            "1.000000 | 1.000000 | +0.00% | 10% | Pass |") in table
    qwen3 = next(line for line in table.splitlines() if line.startswith("| Qwen3"))
    assert qwen3.endswith(("Pass |", "Fail |", "Error |")[first_status])
