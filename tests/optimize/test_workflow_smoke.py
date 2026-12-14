# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""One full stage-1 loop driven only through ``flagmega opt``.

Each step checks that ``opt brief`` names the command the next step runs, so
the brief an agent reads and the state machine it drives cannot drift apart.
The artifact is a real one built by ``flagmega compile`` and verified by
``opt loop artifact`` through ``flagmega artifact verify``.
"""

from __future__ import annotations

import json
import hashlib
from pathlib import Path

import pytest

import flagmega.cli as cli
from flagmega.optimize import state as state_mod
from flagmega.optimize import task

from .conftest import record_bench_job, record_profile_job

KERNEL_BOUNDARY = "attn decode kernel, batch 1, bf16, kernel time only"


def _run(capsys, work: Path, *argv: str) -> str:
    code = cli.main(["opt", *argv, "--work-dir", str(work)])
    out = capsys.readouterr()
    assert code == 0, f"{argv}: exit {code}\n{out.out}\n{out.err}"
    return out.out


def _next(capsys, work: Path) -> str:
    line = _run(capsys, work, "brief").splitlines()[-1]
    assert line.startswith("next: ")
    return line


def _sota_per_op(kernel: str, value: float, job: str) -> dict:
    return {
        "id": f"sota-{kernel}",
        "kind": "sota_per_op",
        "kernel": kernel,
        "metric": "latency_ms",
        "unit": "ms",
        "direction": "lower",
        "boundary": KERNEL_BOUNDARY,
        "hardware": "RTX 5090",
        "software": "vllm@v0.11.0",
        "status": "verified",
        "runs": [value, value],
        "job": job,
    }


def test_a_stage1_loop_through_the_cli(tmp_path, manifest, capsys, built_artifact, monkeypatch) -> None:
    work = tmp_path
    answers = work / "answers.json"
    answers.write_text(json.dumps(manifest()), encoding="utf-8")
    assert cli.main(["opt", "init", "--work-dir", str(work), "--answers", f"@{answers}", "--apply"]) == 0
    capsys.readouterr()

    brief = _run(capsys, work, "brief")
    assert brief.splitlines()[0].startswith("[flagmega opt] demo — BASELINE")
    assert "no verified best yet; target 30 tokens/s" in brief
    assert "opt measure --kind baseline" in brief.splitlines()[-1]

    job = task.optimize_dir(work) / "jobs" / "build"
    job.mkdir()
    monkeypatch.setenv("FLAGMEGA_JOB_DIR", str(job))
    artifact = work / "artifacts" / "candidate"
    code = cli.main(["resume", "--input", str(built_artifact / "ir" / "final.py"),
                     "--output", str(artifact), "--emit-executable", "--json"])
    out = capsys.readouterr()
    assert code == 0, out.out + out.err
    stage_manifest = json.loads(out.out)["stage_evidence"]
    digest = hashlib.sha256((artifact / "artifact.json").read_bytes()).hexdigest()
    _run(capsys, work, "measure", "--kind", "baseline", "--run", "20", "--run", "20.1",
         "--artifact-sha256", digest, "--job", record_bench_job(work, [20.0, 20.1]))
    assert "opt start" in _next(capsys, work)
    _run(capsys, work, "start")
    assert "opt measure --kind sota_e2e" in _next(capsys, work)
    _run(capsys, work, "measure", "--kind", "sota_e2e", "--run", "40", "--run", "40.2",
         "--software", "vllm@v0.11.0", "--job", record_bench_job(work, [40.0, 40.2]))
    assert "opt loop start" in _next(capsys, work)

    _run(capsys, work, "loop", "start")
    assert "opt profile capture" in _next(capsys, work)
    profile_job, profile_path = record_profile_job(
        work, artifact=artifact, digest=digest, device="RTX 5090"
    )
    _run(capsys, work, "profile", "--file", str(profile_path), "--job", profile_job)
    assert "loop advance --to GRAPH_PLAN" in _next(capsys, work)
    _run(capsys, work, "loop", "advance", "--to", "GRAPH_PLAN")
    assert "opt analyze" in _next(capsys, work)
    assert stage_manifest in _run(capsys, work, "analyze")
    assert "opt plan" in _next(capsys, work)

    plan = work / "plan.json"
    sota_job = record_bench_job(work, [1.0, 1.0])
    findings = {
        fingerprint: {"disposition": "accept", "rationale": "the example artifact is one launch by design"}
        for fingerprint, item in (state_mod.load_state(work)["analysis"]["findings"]).items()
        if item["status"] in ("open", "stale")
    }
    plan.write_text(
        json.dumps(
            {
                "kernels": [{"id": "attn", "spec": "v1", "sota": _sota_per_op("attn", 1.0, sota_job)}],
                "findings": findings,
            }
        ),
        encoding="utf-8",
    )
    out = _run(capsys, work, "plan", "--file", str(plan))
    assert "plan recorded with 1 kernel(s): attn" in out
    assert "loop advance --to KERNEL_LOOPS" in _next(capsys, work)
    _run(capsys, work, "loop", "advance", "--to", "KERNEL_LOOPS")
    assert "opt loop attempt --kernel attn" in _next(capsys, work)

    _run(capsys, work, "loop", "attempt", "--kernel", "attn")
    _run(
        capsys, work, "measure", "--kind", "kernel_result", "--kernel", "attn",
        "--run", "0.98", "--run", "0.99",
        "--boundary", KERNEL_BOUNDARY, "--numerics", "pass",
        "--job", record_bench_job(work, [0.98, 0.99], numerics="pass"),
    )
    assert "opt kernel trace --kernel attn" in _next(capsys, work)
    # The smoke run has no profiler, so the only honest way past the swimlane
    # gate is the user's answer, recorded through the same CLI.
    _run(capsys, work, "block", "--question", "no profiler can run the kernel swimlane here; waive it?")
    _run(capsys, work, "unblock", "--answer", "waive the kernel swimlane", "--waive-trace", "attn")
    assert "loop advance --to INTEGRATE" in _next(capsys, work)
    _run(capsys, work, "loop", "advance", "--to", "INTEGRATE")
    assert "opt loop artifact --path" in _next(capsys, work)

    assert stage_manifest in _run(capsys, work, "loop", "artifact", "--path", str(artifact))
    assert "loop advance --to VERIFY_MEASURE" in _next(capsys, work)
    _run(capsys, work, "loop", "advance", "--to", "VERIFY_MEASURE")
    assert "opt measure --kind candidate" in _next(capsys, work)

    _run(capsys, work, "measure", "--kind", "candidate",
         "--run", "38.5", "--run", "38.4", "--numerics", "pass",
         "--job", record_bench_job(work, [38.5, 38.4], numerics="pass"))
    assert "loop advance --to DECIDE" in _next(capsys, work)
    _run(capsys, work, "loop", "advance", "--to", "DECIDE")
    assert "opt decide" in _next(capsys, work)

    out = _run(capsys, work, "decide")
    assert "outcome: s1_pass" in out
    assert "opt loop close --outcome s1_pass" in out
    _run(capsys, work, "loop", "close", "--outcome", "s1_pass",
         "--rationale", "38.45 tok/s is 95.9% of vLLM's 40.1 tok/s; attn at 101.5% of SOTA")

    state = state_mod.load_state(work)
    assert state["phase"] == "S2"
    assert state["stage"] is None
    assert state["measurements"]["best"]["value"] == pytest.approx(38.45)
    assert state["measurements"]["best"]["artifact_sha256"] == state["artifacts"]["loops"]["g001"]["artifact_sha256"]
    brief = _run(capsys, work, "brief")
    assert "S2" in brief.splitlines()[0]
    assert "95.9% of SOTA 40.1 tokens/s" in brief
    assert "opt loop start" in brief.splitlines()[-1]
