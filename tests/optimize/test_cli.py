# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""The ``flagmega opt`` command surface end to end.

These tests drive the real top-level parser so the ``opt`` registration, the
state machine, and the text/JSON envelopes are exercised together.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

import flagmega.cli as cli
from flagmega.optimize import gates
from flagmega.optimize import jobs as jobs_mod
from flagmega.optimize import profile as profile_mod
from flagmega.optimize import resources
from flagmega.optimize import state as state_mod
from flagmega.optimize import task as task_mod
from flagmega.optimize.errors import StateError

from .conftest import (
    KERNEL_BOUNDARY,
    at,
    make_kernel_trace,
    record_bench_job,
    record_profile_job,
)

# A baseline names the artifact it measured: PROFILE cannot pick one otherwise.
BASELINE = [
    "--run", "20", "--run", "20.1", "--hardware", "RTX 5090",
    "--artifact-sha256", hashlib.sha256(b"artifact.json").hexdigest(),
]


def _bench(work: Path, runs: list[float], *, numerics: str | None = None) -> list[str]:
    """Record a succeeded job and return the ``--job`` flag that cites it."""

    return ["--job", record_bench_job(work, runs, numerics=numerics)]


def _answers(manifest) -> str:
    return json.dumps(manifest())


def _apply(work: Path, manifest, *, via_file: bool = False) -> int:
    if via_file:
        path = work / "answers.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_answers(manifest), encoding="utf-8")
        argument = f"@{path}"
    else:
        argument = _answers(manifest)
    return cli.main(["opt", "init", "--work-dir", str(work), "--answers", argument, "--apply"])


def _opt(capsys, work: Path, *argv: str, expect: int = 0) -> str:
    code = cli.main(["opt", *argv, "--work-dir", str(work)])
    out = capsys.readouterr()
    assert code == expect, f"{argv}: exit {code}\n{out.out}\n{out.err}"
    return out.out + out.err


def _open_dispositions(work: Path, rationale: str) -> dict[str, dict[str, str]]:
    """Accept every open finding of the recorded analysis, with one rationale."""

    state = state_mod.load_state(work) or {}
    findings = (state.get("analysis") or {}).get("findings") or {}
    return {
        fingerprint: {"disposition": "accept", "rationale": rationale}
        for fingerprint, item in findings.items()
        if item.get("status") in ("open", "stale")
    }


def _to_graph_plan(capsys, work: Path, manifest, artifact: Path, *, ttgir: Path | None = None) -> str:
    """Record baseline and SOTA, start stage 1, and stop the first loop at GRAPH_PLAN."""

    assert _apply(work, manifest) == 0
    capsys.readouterr()
    digest = hashlib.sha256((artifact / "artifact.json").read_bytes()).hexdigest()
    _opt(
        capsys, work, "measure", "--kind", "baseline", *BASELINE,
        "--artifact-sha256", digest, *_bench(work, [20.0, 20.1]),
    )
    _opt(
        capsys, work, "measure", "--kind", "sota_e2e", "--run", "40", "--run", "40.2",
        *_bench(work, [40.0, 40.2]),
    )
    _opt(capsys, work, "start")
    _opt(capsys, work, "loop", "start")
    profile_job, profile_path = record_profile_job(
        work, artifact=artifact, digest=digest, ttgir=ttgir
    )
    _opt(capsys, work, "profile", "--file", str(profile_path), "--job", profile_job)
    _opt(capsys, work, "loop", "advance", "--to", "GRAPH_PLAN")
    return digest


def _pin_ttgir_evidence(work: Path, artifact: Path) -> Path:
    """Pin one TTGIR dump per program, each holding one ``ttg.convert_layout``."""

    from flagmega.analyze.ttgir import collect_ttgir_evidence, write_ttgir_evidence

    manifest = json.loads((artifact / "artifact.json").read_text(encoding="utf-8"))
    arch = {"nvidia-sm90": 90, "nvidia-sm120": 120}[manifest["target"]]
    marker = (
        "  %0 = ttg.convert_layout %arg0 : tensor<8x128xf32, #blocked> -> "
        "tensor<8x128xf32, #nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4]}>>"
    )
    dumps = work / "dumps"
    for kernel in manifest["codegen"]["kernels"]:
        symbol = kernel["symbol"]
        directory = dumps / "KEY" / symbol
        directory.mkdir(parents=True, exist_ok=True)
        (directory / f"{symbol}.ttgir").write_text(
            "#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32]}>\n"
            "#nvidia_mma = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4]}>\n"
            f'module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, '
            f'ttg.target = "cuda:{arch}", "ttg.threads-per-warp" = 32 : i32}} {{\n'
            f"  tt.func public @{symbol}() {{\n{marker}\n    tt.return\n  }}\n}}\n",
            encoding="utf-8",
        )
    evidence = work / "evidence"
    write_ttgir_evidence(collect_ttgir_evidence(artifact, dumps), evidence)
    return evidence


def _to_integrate(capsys, work: Path, manifest, artifact: Path) -> None:
    _to_graph_plan(capsys, work, manifest, artifact)
    _opt(capsys, work, "analyze")
    plan = work / "plan.json"
    plan.write_text(
        json.dumps(
            {
                "kernels": [
                    {
                        "id": "attn",
                        "spec": "v1",
                        "sota": {
                            "id": "sota-attn",
                            "kind": "sota_per_op",
                            "kernel": "attn",
                            "metric": "latency_ms",
                            "unit": "ms",
                            "direction": "lower",
                            "boundary": KERNEL_BOUNDARY,
                            "hardware": "RTX 5090",
                            "status": "verified",
                            "runs": [1.0, 1.0],
                            "job": record_bench_job(work, [1.0, 1.0]),
                        },
                    }
                ],
                "findings": _open_dispositions(
                    work, "the example artifact is one launch by design"
                ),
            }
        ),
        encoding="utf-8",
    )
    _opt(capsys, work, "plan", "--file", str(plan))
    _opt(capsys, work, "loop", "advance", "--to", "KERNEL_LOOPS")
    _opt(capsys, work, "loop", "attempt", "--kernel", "attn")
    _opt(
        capsys, work, "measure", "--kind", "kernel_result", "--kernel", "attn",
        "--run", "0.98", "--run", "0.99", "--boundary", KERNEL_BOUNDARY, "--numerics", "pass",
        *_bench(work, [0.98, 0.99], numerics="pass"),
    )
    _opt(capsys, work, "block", "--question", "no profiler can run the kernel swimlane here; waive it?")
    _opt(capsys, work, "unblock", "--answer", "waive the kernel swimlane", "--waive-trace", "attn")
    _opt(capsys, work, "loop", "advance", "--to", "INTEGRATE")


def test_profile_capture_refuses_outside_a_dispatched_job(
    tmp_path, capsys, built_artifact, monkeypatch
) -> None:
    monkeypatch.delenv("FLAGMEGA_JOB_ID", raising=False)
    monkeypatch.delenv("FLAGMEGA_JOB_DIR", raising=False)
    out = _opt(
        capsys, tmp_path, "profile", "capture",
        "--artifact", str(built_artifact), "--input", "input.pt", expect=1,
    )
    assert "dispatch" in out


@pytest.mark.parametrize(("hardware", "expected"), [
    ({"vendor": "nvidia", "model": "NVIDIA GeForce RTX 5090"}, "cuda:0"),
    ({"vendor": "ascend", "model": "Ascend910_9382"}, "npu:0"),
])
def test_profile_capture_defaults_to_the_task_device_and_requests_trace_evidence(
    tmp_path, capsys, monkeypatch, harness, hardware, expected,
) -> None:
    calls: list[dict] = []

    def fake_capture(**kwargs):
        calls.append(kwargs)
        return {"summary": "summary", "control": {"overhead_pct": 1.0}, "hotspots": ["attn"]}

    monkeypatch.setattr(profile_mod, "capture", fake_capture)
    job = tmp_path / "job"
    job.mkdir()
    monkeypatch.setenv("FLAGMEGA_JOB_DIR", str(job))
    work = harness(device=hardware).work
    base = [
        "opt", "profile", "capture", "--artifact", str(job / "artifact"),
        "--input", "input.pt", "--work-dir", str(work),
    ]

    assert cli.main(base) == 0
    capsys.readouterr()
    assert cli.main([*base, "--device", "cpu", "--no-graph", "--no-ttgir"]) == 0
    capsys.readouterr()

    assert [(call["dump_ttgir"], call["graph"]) for call in calls] == [(True, True), (False, False)]
    assert [call["device"] for call in calls] == [expected, "cpu"]


@pytest.mark.parametrize(("vendor", "expected"), [("nvidia", "cuda:0"), ("ascend", "npu:0")])
def test_kernel_trace_capture_records_nothing_while_its_job_runs(
    harness, capsys, monkeypatch, vendor, expected,
) -> None:
    """The trace is captured inside the job; recording waits for the receipt.

    A job cannot record evidence about itself: at capture time it is still
    running, so the recorder (which demands a succeeded job) must not run
    there.  The capture writes the trace and prints the record command the
    orchestrator runs after ``opt wait``.
    """

    from flagmega.optimize import kernel_trace as kernel_trace_mod

    h = harness()
    h.baseline()
    h.begin()
    h.to_kernel_loops([h.plan_kernel("k", covers=["attn"])])
    job_id = "job-live"
    job_dir = h.work / ".local" / "optimize" / "jobs" / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("FLAGMEGA_JOB_ID", job_id)
    monkeypatch.setenv("FLAGMEGA_JOB_DIR", str(job_dir))
    monkeypatch.setattr(jobs_mod, "task_device", lambda work: {"vendor": vendor})

    def fake_capture(**kwargs):
        assert kwargs["device"] == expected
        _, document, pin = make_kernel_trace(
            job_dir,
            job_id=job_id,
            kernel=kwargs["kernel"],
            programs=kwargs["programs"],
            artifact_path=str(h.work / "artifact"),
            job_dir=job_dir,
            now=at(0),
        )
        return document, pin

    monkeypatch.setattr(kernel_trace_mod, "capture", fake_capture)

    out = _opt(
        capsys, h.work, "kernel", "trace", "--kernel", "k",
        "--artifact", str(h.work / "artifact"), "--input", "input.pt",
    )

    assert "opt kernel record" in out
    assert state_mod.load_state(h.work)["kernels"]["k"].get("trace") is None
    trace_path = job_dir / kernel_trace_mod.KERNEL_TRACE_FILENAME
    out = _opt(
        capsys, h.work, "kernel", "record", "--file", str(trace_path), "--job", job_id,
        expect=1,
    )
    assert "never recorded" in out


@pytest.mark.parametrize(
    ("program", "accepted"),
    [
        ("flagmega_main", True),
        ("flagmega_main_program_2_gemv_0", True),
        ("other_program", False),
        ("flagmega_mainless", False),
    ],
)
def test_kernel_record_pins_the_trace_of_a_succeeded_job(harness, capsys, program, accepted) -> None:
    h = harness()
    h.baseline()
    h.begin()
    h.to_kernel_loops([h.plan_kernel("k", covers=["flagmega_main"])])
    job_id = h.job([1.0, 1.0])
    directory = h.work / ".local" / "optimize" / "jobs" / job_id
    path, _, _ = make_kernel_trace(
        directory,
        job_id=job_id,
        kernel="k",
        programs=[program],
        artifact_path=str(h.work / "artifact"),
        job_dir=directory,
        now=at(0),
    )

    out = _opt(
        capsys, h.work, "kernel", "record", "--file", str(path), "--job", job_id,
        expect=0 if accepted else 1,
    )
    kernel = state_mod.load_state(h.work)["kernels"]["k"]
    if not accepted:
        assert "the kernel trace does not time program(s) the plan assigns to 'k': flagmega_main" in out
        assert kernel.get("trace") is None
        return

    assert "kernel trace recorded" in out
    record = kernel["trace"]
    assert record["programs"] == [program]
    assert record["job"]["id"] == job_id
    assert Path(record["path"]) == path


# ---------------------------------------------------------------------------
# registration and the contract


def test_opt_is_a_flagmega_subcommand() -> None:
    args = cli._parser().parse_args(["opt", "brief"])
    assert args.command == "opt"
    assert args.opt_command == "brief"


def test_scale_replays_the_limit_and_allows_more_running_jobs(harness, capsys) -> None:
    h = harness()
    h.baseline()
    h.begin()

    def prepare(index: int) -> str:
        return jobs_mod.prepare(h.work, action="command", argv=["true"], job_id=f"scale-{index}")

    prepare(1)
    prepare(2)
    with pytest.raises(StateError, match="max_parallel_jobs is 2"):
        prepare(3)

    snapshot = state_mod.state_path(h.work)
    previous_snapshot = snapshot.read_bytes()
    previous = state_mod.load_state(h.work)
    frozen = task_mod.frozen_path(h.work)
    frozen_bytes = frozen.read_bytes()
    reason = "Six GPUs are available"
    payload = json.loads(
        _opt(capsys, h.work, "scale", "--max-parallel-jobs", "6", "--reason", reason, "--json")
    )
    assert payload["max_parallel_jobs"] == 6
    assert payload["reason"] == reason

    scaled = state_mod.load_state(h.work)
    event = state_mod.read_events(h.work)[-1]
    assert event["event"] == {"type": "set_parallel_jobs", "max_parallel_jobs": 6, "reason": reason}
    snapshot.write_bytes(previous_snapshot)
    assert state_mod.load_state(h.work) == scaled
    assert scaled["policy"] == {**previous["policy"], "max_parallel_jobs": 6}
    assert scaled["budget"] == {
        **previous["budget"],
        "scaling": [{"at": event["at"], "max_parallel_jobs": 6, "reason": reason}],
    }
    assert frozen.read_bytes() == frozen_bytes

    for index in range(3, 7):
        prepare(index)
    state = state_mod.load_state(h.work)
    assert sum(job["status"] == "running" for job in state["jobs"].values()) == 6
    with pytest.raises(StateError, match="max_parallel_jobs is 6"):
        prepare(7)


@pytest.mark.parametrize(
    ("limit", "reason", "error"),
    [
        ("0", "reason", "max_parallel_jobs"),
        ("-1", "reason", "max_parallel_jobs"),
        ("6", "", "reason must be a non-empty string"),
        ("6", "  ", "reason must be a non-empty string"),
    ],
)
def test_scale_rejects_invalid_arguments(harness, capsys, limit, reason, error) -> None:
    h = harness()
    out = _opt(capsys, h.work, "scale", "--max-parallel-jobs", limit, "--reason", reason, expect=1)
    assert error in out
    assert state_mod.load_state(h.work) == h.state
    assert [item["event"]["type"] for item in state_mod.read_events(h.work)] == ["task_frozen"]


def test_scale_event_rejects_bool(harness) -> None:
    h = harness()
    with pytest.raises(StateError, match="max_parallel_jobs"):
        h.apply({"type": "set_parallel_jobs", "max_parallel_jobs": True, "reason": "reason"})


def test_init_freezes_the_answered_contract(tmp_path, manifest, capsys) -> None:
    assert _apply(tmp_path, manifest, via_file=True) == 0
    out = capsys.readouterr()
    assert "frozen:" in out.out
    assert task_mod.frozen_path(tmp_path).is_file()
    assert task_mod.load_frozen(tmp_path)["task"] == "demo"

    assert cli.main(["opt", "status", "--work-dir", str(tmp_path)]) == 0
    assert "no run state yet" in capsys.readouterr().out


def test_init_lists_the_questions_to_ask(tmp_path, capsys) -> None:
    assert cli.main(["opt", "init", "--work-dir", str(tmp_path), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert "metric.boundary" in payload["unresolved"]
    assert "device.model" in payload["unresolved"]


def test_init_refuses_to_freeze_unanswered_placeholders(tmp_path, capsys) -> None:
    code = cli.main(["opt", "init", "--work-dir", str(tmp_path), "--apply"])
    assert code == 10
    err = capsys.readouterr().err
    assert "optimize_task_error" in err
    assert not task_mod.frozen_path(tmp_path).exists()


def test_init_apply_refuses_to_change_a_live_contract(tmp_path, manifest, capsys) -> None:
    assert _apply(tmp_path, manifest) == 0
    _opt(capsys, tmp_path, "measure", "--kind", "baseline", *BASELINE, *_bench(tmp_path, [20.0, 20.1]))
    frozen = task_mod.frozen_path(tmp_path).read_text(encoding="utf-8")

    code = cli.main(
        ["opt", "init", "--work-dir", str(tmp_path), "--answers", '{"goal": {"target": 99}}', "--apply"]
    )
    assert code == 10
    assert "would change it" in capsys.readouterr().err
    assert task_mod.frozen_path(tmp_path).read_text(encoding="utf-8") == frozen
    state = state_mod.load_state(tmp_path)
    assert state["revision"] == len(state_mod.read_events(tmp_path)) - 1


# ---------------------------------------------------------------------------
# measurements


def test_baseline_measurement_defaults_come_from_the_contract(tmp_path, manifest, capsys) -> None:
    assert _apply(tmp_path, manifest) == 0
    capsys.readouterr()

    code = cli.main(
        ["opt", "measure", "--work-dir", str(tmp_path), "--kind", "baseline", *BASELINE,
         *_bench(tmp_path, [20.0, 20.1]), "--json"]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    measurement = payload["measurement"]
    assert payload["schema"] == "flagmega.optimize.cli/v1"
    assert measurement["metric"] == "tokens_per_s"
    assert measurement["unit"] == "tokens/s"
    assert measurement["boundary"] == manifest()["metric"]["boundary"]
    assert measurement["status"] == "verified"
    assert measurement["value"] == pytest.approx(20.05)
    assert measurement["statistic"] == "median"

    state = state_mod.load_state(tmp_path)
    assert state["measurements"]["baseline"]["runs"] == [20.0, 20.1]


def test_a_state_changing_command_ends_with_the_next_action(tmp_path, manifest, capsys) -> None:
    """The orchestrator sees the next step after every change, without asking for a brief."""

    from flagmega.optimize import brief as brief_mod

    assert _apply(tmp_path, manifest) == 0
    capsys.readouterr()
    out = _opt(capsys, tmp_path, "measure", "--kind", "baseline", *BASELINE, *_bench(tmp_path, [20.0, 20.1]))
    assert out.splitlines()[-1] == "next: " + brief_mod.next_action(state_mod.load_state(tmp_path))
    assert "opt start" in out.splitlines()[-1]

    _opt(capsys, tmp_path, "start")
    payload = json.loads(
        _opt(
            capsys, tmp_path, "measure", "--kind", "sota_e2e", "--run", "40", "--run", "40.2",
            *_bench(tmp_path, [40.0, 40.2]), "--json",
        )
    )
    assert "opt loop start" in payload["next"]

    out = _opt(capsys, tmp_path, "loop", "start")
    assert sum(line.startswith("next: ") for line in out.splitlines()) == 1


def test_measure_requires_the_runs_and_checks_a_stated_value(tmp_path, manifest, capsys) -> None:
    assert _apply(tmp_path, manifest) == 0
    capsys.readouterr()

    out = _opt(capsys, tmp_path, "measure", "--kind", "baseline", "--value", "20", expect=10)
    assert "--run" in out
    out = _opt(capsys, tmp_path, "measure", "--kind", "baseline", "--value", "20", *BASELINE, expect=1)
    assert "not the median of its runs" in out
    assert state_mod.load_state(tmp_path) is None or state_mod.load_state(tmp_path)["measurements"]["baseline"] is None


def test_measure_cites_a_job_relative_runs_document(tmp_path, manifest, capsys) -> None:
    assert _apply(tmp_path, manifest) == 0
    capsys.readouterr()
    job = record_bench_job(tmp_path, [10.0, 10.1])
    relative = "arm/runs.json"
    timing = jobs_mod.job_dir(tmp_path, job) / relative
    timing.parent.mkdir()
    timing.write_text(json.dumps({"runs": [20.0, 20.1]}), encoding="utf-8")

    output = _opt(
        capsys, tmp_path, "measure", "--kind", "baseline", *BASELINE,
        "--job", job, "--runs-document", relative, "--json",
    )

    assert json.loads(output)["measurement"]["runs_document"] == relative


def test_verify_measurement_needs_no_job_unless_one_is_named(tmp_path, manifest, capsys) -> None:
    work = tmp_path / "work"
    assert _apply(work, manifest) == 0
    _opt(capsys, work, "measure", "--kind", "baseline", *BASELINE, *_bench(work, [20.0, 20.1]))
    baseline = state_mod.load_state(work)["measurements"]["baseline"]["id"]

    out = _opt(capsys, work, "verify-measurement", "--id", baseline, "--status", "verified", "--note", "checked")
    assert f"{baseline}: verified" in out
    out = _opt(
        capsys, work, "verify-measurement", "--id", baseline, "--status", "verified",
        "--verified-by", "j-never-dispatched", expect=1,
    )
    assert "never recorded" in out


def test_kernel_measurements_need_numerics_and_a_boundary(tmp_path, manifest, capsys) -> None:
    assert _apply(tmp_path, manifest) == 0
    capsys.readouterr()

    assert cli.main(
        ["opt", "measure", "--work-dir", str(tmp_path), "--kind", "kernel_result",
         "--run", "0.9", "--run", "0.91", "--kernel", "attn"]
    ) == 10
    assert "numerics" in capsys.readouterr().err

    assert cli.main(
        ["opt", "measure", "--work-dir", str(tmp_path), "--kind", "kernel_result",
         "--run", "0.9", "--run", "0.91", "--kernel", "attn", "--numerics", "pass"]
    ) == 10
    assert "--boundary" in capsys.readouterr().err

    assert cli.main(
        ["opt", "measure", "--work-dir", str(tmp_path), "--kind", "kernel_result",
         "--run", "900", "--run", "910", "--kernel", "attn", "--numerics", "pass",
         "--boundary", KERNEL_BOUNDARY, "--metric", "tflops"]
    ) == 10
    assert "--direction" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# lifecycle


def test_start_passes_the_baseline_gate_and_enters_stage1(tmp_path, manifest, capsys) -> None:
    assert _apply(tmp_path, manifest) == 0
    _opt(capsys, tmp_path, "measure", "--kind", "baseline", *BASELINE, *_bench(tmp_path, [20.0, 20.1]))

    out = _opt(capsys, tmp_path, "start")
    assert "s0 pass" in out
    assert state_mod.load_state(tmp_path)["phase"] == "S1"
    assert "opt measure --kind sota_e2e" in _opt(capsys, tmp_path, "brief")


def test_start_refuses_a_baseline_that_names_no_artifact(tmp_path, manifest, capsys) -> None:
    """Stage 1 starts with a profile, so the baseline must name its artifact.

    Without the digest the run has no artifact for PROFILE to capture, and no
    later command can supply one: refusing here keeps that fixable baseline in
    BASELINE, where recording it again with ``--artifact-sha256`` is allowed.
    """

    assert _apply(tmp_path, manifest) == 0
    capsys.readouterr()
    _opt(
        capsys, tmp_path, "measure", "--kind", "baseline",
        "--run", "20", "--run", "20.1", "--hardware", "RTX 5090",
        *_bench(tmp_path, [20.0, 20.1]),
    )

    out = _opt(capsys, tmp_path, "start", expect=1)
    assert "baseline_artifact" in out
    assert "--artifact-sha256" in out
    assert state_mod.load_state(tmp_path)["phase"] == "BASELINE"


def test_status_lists_measurements_with_their_runs(tmp_path, manifest, capsys, built_artifact) -> None:
    work = tmp_path / "work"
    _to_integrate(capsys, work, manifest, built_artifact)
    payload = json.loads(_opt(capsys, work, "status", "--json"))
    rows = {row["kind"]: row for row in payload["measurements"]}
    assert rows["baseline"]["runs"] == [20.0, 20.1]
    assert rows["baseline"]["value"] == pytest.approx(20.05)
    assert rows["baseline"]["job"]
    assert rows["sota_e2e"]["runs"] == [40.0, 40.2]
    assert rows["sota_per_op"]["kernel"] == "attn"
    assert rows["kernel_result"]["kernel"] == "attn"
    assert rows["kernel_result"]["numerics"] == "pass"
    assert rows["kernel_result"]["direction"] == "lower"
    assert rows["kernel_result"]["boundary"] == KERNEL_BOUNDARY
    assert rows["baseline"]["metric"] == "tokens_per_s"
    assert rows["baseline"]["hardware"]


def test_an_illegal_action_exits_one_and_names_the_state(tmp_path, manifest, capsys) -> None:
    assert _apply(tmp_path, manifest) == 0
    capsys.readouterr()

    assert cli.main(["opt", "loop", "start", "--work-dir", str(tmp_path)]) == 1
    assert "cannot start a loop in phase 'BASELINE'" in capsys.readouterr().err


def test_read_only_commands_do_not_create_run_state(tmp_path, manifest, capsys) -> None:
    assert _apply(tmp_path, manifest) == 0
    capsys.readouterr()
    _opt(capsys, tmp_path, "gate", "--stage", "s0", expect=1)
    _opt(capsys, tmp_path, "brief")
    _opt(capsys, tmp_path, "check", "--action", "start-stage1", expect=1)
    assert state_mod.load_state(tmp_path) is None


def test_check_dry_runs_without_touching_the_state(tmp_path, manifest, capsys) -> None:
    assert _apply(tmp_path, manifest) == 0
    _opt(capsys, tmp_path, "measure", "--kind", "baseline", *BASELINE, *_bench(tmp_path, [20.0, 20.1]))

    before = state_mod.load_state(tmp_path)["revision"]
    assert "accepted: start-stage1" in _opt(capsys, tmp_path, "check", "--action", "start-stage1")

    state = state_mod.load_state(tmp_path)
    assert state["phase"] == "BASELINE"
    assert state["revision"] == before


def test_check_reports_a_refused_gate(tmp_path, manifest, capsys) -> None:
    assert _apply(tmp_path, manifest) == 0
    capsys.readouterr()

    code = cli.main(
        ["opt", "check", "--work-dir", str(tmp_path), "--action", "gate",
         "--payload", '{"stage": "s0"}']
    )
    assert code == 1
    assert "refused" in capsys.readouterr().out


def test_gate_record_stores_a_diagnostic_not_a_receipt(tmp_path, manifest, capsys) -> None:
    assert _apply(tmp_path, manifest) == 0
    _opt(capsys, tmp_path, "measure", "--kind", "baseline", *BASELINE, *_bench(tmp_path, [20.0, 20.1]))
    out = _opt(capsys, tmp_path, "gate", "--stage", "s0", "--record")
    assert "gate s0: pass" in out
    state = state_mod.load_state(tmp_path)
    assert state["diagnostics"]["s0"]["pass"] is True
    assert "s0" not in state["gates"]
    assert state["phase"] == "BASELINE"


# ---------------------------------------------------------------------------
# artifacts are verified by the CLI, not by the caller


def test_loop_artifact_runs_flagmega_artifact_verify(tmp_path, manifest, capsys, built_artifact) -> None:
    work = tmp_path / "work"
    _to_integrate(capsys, work, manifest, built_artifact)

    code = cli.main(["opt", "loop", "artifact", "--work-dir", str(work), "--path", str(built_artifact), "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert code == 0, payload
    digest = hashlib.sha256((built_artifact / "artifact.json").read_bytes()).hexdigest()
    assert payload["artifact_sha256"] == digest
    assert payload["verify"]["exit_code"] == 0
    assert payload["verify"]["command"].startswith("flagmega artifact verify")

    record = state_mod.load_state(work)["artifacts"]["loops"]["g001"]
    assert record["verified"] is True
    assert record["artifact_sha256"] == digest
    assert json.loads(record["verify_report"])["ok"] is True
    assert "loop advance --to VERIFY_MEASURE" in _opt(capsys, work, "brief")


def test_a_tampered_artifact_is_recorded_as_unverified(tmp_path, manifest, capsys, built_artifact) -> None:
    work = tmp_path / "work"
    _to_integrate(capsys, work, manifest, built_artifact)
    tampered = tmp_path / "tampered"
    shutil.copytree(built_artifact, tampered)
    with (tampered / "ir" / "final.script").open("a", encoding="utf-8") as handle:
        handle.write("\n# tampered\n")

    out = _opt(capsys, work, "loop", "artifact", "--path", str(tampered), expect=50)
    assert "optimize_artifact_error" in out
    assert "recorded as unverified" in out
    record = state_mod.load_state(work)["artifacts"]["loops"]["g001"]
    assert record["verified"] is False
    assert record["verify_exit_code"] == 50
    _opt(capsys, work, "loop", "advance", "--to", "VERIFY_MEASURE", expect=1)


def test_a_compiler_only_artifact_is_not_accepted(
    tmp_path, manifest, capsys, built_artifact, monkeypatch
) -> None:
    from flagmega.optimize import cli as opt_cli

    work = tmp_path / "work"
    _to_integrate(capsys, work, manifest, built_artifact)
    real = opt_cli._verify_artifact
    monkeypatch.setattr(
        opt_cli,
        "_verify_artifact",
        lambda path, timeout: {**real(path, timeout), "status": "compiler_ir"},
    )

    out = _opt(capsys, work, "loop", "artifact", "--path", str(built_artifact), expect=50)
    assert "not executable" in out
    record = state_mod.load_state(work)["artifacts"]["loops"]["g001"]
    assert record["verified"] is False
    _opt(capsys, work, "loop", "advance", "--to", "VERIFY_MEASURE", expect=1)


def test_an_executable_artifact_without_codegen_is_not_accepted(
    tmp_path, manifest, capsys, built_artifact, monkeypatch
) -> None:
    from flagmega.optimize import cli as opt_cli

    work = tmp_path / "work"
    _to_integrate(capsys, work, manifest, built_artifact)
    real = opt_cli._verify_artifact
    monkeypatch.setattr(
        opt_cli,
        "_verify_artifact",
        lambda path, timeout: {**real(path, timeout), "status": "executable", "codegen": False},
    )

    out = _opt(capsys, work, "loop", "artifact", "--path", str(built_artifact), expect=50)
    assert "codegen" in out
    assert state_mod.load_state(work)["artifacts"]["loops"]["g001"]["verified"] is False


def test_multi_bucket_v3_verify_artifact_requires_codegen_per_bucket(tmp_path, monkeypatch) -> None:
    import types

    from flagmega.optimize import cli as opt_cli

    def fake_run(payload):
        return lambda *args, **kwargs: types.SimpleNamespace(
            returncode=0, stdout=json.dumps(payload), stderr=""
        )

    monkeypatch.setattr(
        opt_cli.subprocess,
        "run",
        fake_run({
            "ok": True,
            "input_semantic_hash": "abc",
            "artifact": {
                "schema": "flagmega.artifact/v3",
                "status": "executable",
                "buckets": [{"id": "decode", "codegen": {"kernels": []}}, {"id": "prefill", "codegen": {"kernels": []}}],
            },
        }),
    )
    receipt = opt_cli._verify_artifact(tmp_path, 30.0)
    assert receipt["ok"] is True and receipt["codegen"] is True

    monkeypatch.setattr(
        opt_cli.subprocess,
        "run",
        fake_run({
            "ok": True,
            "input_semantic_hash": "abc",
            "artifact": {
                "schema": "flagmega.artifact/v3",
                "status": "executable",
                "buckets": [{"id": "decode", "codegen": {"kernels": []}}, {"id": "prefill"}],
            },
        }),
    )
    receipt = opt_cli._verify_artifact(tmp_path, 30.0)
    assert receipt["ok"] is True and receipt["codegen"] is False


def test_a_directory_without_artifact_json_is_refused(tmp_path, manifest, capsys, built_artifact) -> None:
    work = tmp_path / "work"
    _to_integrate(capsys, work, manifest, built_artifact)
    empty = tmp_path / "empty"
    empty.mkdir()
    out = _opt(capsys, work, "loop", "artifact", "--path", str(empty), expect=10)
    assert "has no artifact.json" in out
    assert state_mod.load_state(work)["artifacts"]["loops"] == {}


def test_an_artifact_outside_integrate_is_refused_before_verifying(tmp_path, manifest, capsys, built_artifact) -> None:
    assert _apply(tmp_path, manifest) == 0
    out = _opt(capsys, tmp_path, "loop", "artifact", "--path", str(built_artifact), expect=1)
    assert "no active loop" in out


# ---------------------------------------------------------------------------
# analysis


def test_analyze_records_the_artifact_and_hands_over_to_the_plan(
    tmp_path, manifest, capsys, built_artifact
) -> None:
    digest = _to_graph_plan(capsys, tmp_path, manifest, built_artifact)

    out = _opt(capsys, tmp_path, "analyze")

    assert f"analysis recorded for artifact {digest[:12]}" in out
    directory = tmp_path / ".local" / "optimize" / "analysis" / "g001"
    document = json.loads((directory / "artifact.json").read_text(encoding="utf-8"))
    assert document["subject"]["kind"] == "artifact"
    assert document["subject"]["manifest_sha256"] == digest
    assert (directory / "artifact.md").is_file()
    state = state_mod.load_state(tmp_path)
    assert state["analysis"]["records"]["artifact"]["artifact_sha256"] == digest
    assert "opt plan" in out.splitlines()[-1]


def test_analyze_pins_ttgir_evidence_and_records_convert_layout(
    tmp_path, manifest, capsys, built_artifact
) -> None:
    evidence = _pin_ttgir_evidence(tmp_path, built_artifact)
    digest = _to_graph_plan(capsys, tmp_path, manifest, built_artifact, ttgir=evidence)

    out = _opt(capsys, tmp_path, "analyze")

    assert "ttgir 2 finding(s)" in out
    assert "open: warning ttgir/convert-layout at program_first" in out
    document = json.loads(
        (tmp_path / ".local" / "optimize" / "analysis" / "g001" / "ttgir.json").read_text(encoding="utf-8")
    )
    assert [item["rule"] for item in document["findings"]] == ["ttgir/convert-layout"] * 2
    assert state_mod.load_state(tmp_path)["analysis"]["records"]["ttgir"]["artifact_sha256"] == digest
    assert "opt plan" in out.splitlines()[-1]

    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"kernels": []}), encoding="utf-8")
    out = _opt(capsys, tmp_path, "plan", "--file", str(plan), expect=1)
    assert "open finding" in out


def test_analyze_refuses_an_artifact_other_than_the_loop_ships(
    tmp_path, manifest, capsys, built_artifact
) -> None:
    _to_graph_plan(capsys, tmp_path, manifest, built_artifact)
    other = tmp_path / "other"
    shutil.copytree(built_artifact, other)
    with (other / "artifact.json").open("a", encoding="utf-8") as handle:
        handle.write("\n")

    out = _opt(capsys, tmp_path, "analyze", "--artifact", str(other), expect=10)

    assert "but this loop ships" in out
    assert state_mod.load_state(tmp_path)["analysis"]["records"] == {}


def test_analyze_needs_a_verified_loop_artifact_outside_graph_plan(
    tmp_path, manifest, capsys, built_artifact
) -> None:
    assert _apply(tmp_path, manifest) == 0
    capsys.readouterr()
    digest = hashlib.sha256((built_artifact / "artifact.json").read_bytes()).hexdigest()
    _opt(
        capsys, tmp_path, "measure", "--kind", "baseline", *BASELINE,
        "--artifact-sha256", digest, *_bench(tmp_path, [20.0, 20.1]),
    )
    _opt(capsys, tmp_path, "start")
    _opt(capsys, tmp_path, "loop", "start")

    out = _opt(capsys, tmp_path, "analyze", expect=10)

    assert "opt loop artifact --path" in out
    assert state_mod.load_state(tmp_path)["analysis"]["records"] == {}


def test_unblock_waives_a_named_open_finding(tmp_path, manifest, capsys, built_artifact) -> None:
    evidence = _pin_ttgir_evidence(tmp_path, built_artifact)
    _to_graph_plan(capsys, tmp_path, manifest, built_artifact, ttgir=evidence)
    _opt(capsys, tmp_path, "analyze")
    fingerprint = next(
        fingerprint
        for fingerprint, item in state_mod.load_state(tmp_path)["analysis"]["findings"].items()
        if item["status"] == "open"
    )

    _opt(
        capsys, tmp_path, "block", "--question", "waive the layout conversion?",
        "--option", "waive", "--option", "fix",
    )
    out = _opt(
        capsys, tmp_path, "unblock", "--answer", "waive",
        "--waive-finding", f"{fingerprint}=the conversion is outside the measured boundary",
    )

    assert "resumed in S1" in out
    stored = state_mod.load_state(tmp_path)["analysis"]["findings"][fingerprint]
    assert stored["status"] == "waived"
    assert stored["rationale"] == "the conversion is outside the measured boundary"


# ---------------------------------------------------------------------------
# questions, waivers, and stopping


def test_waive_needs_an_open_question_and_named_checks(tmp_path, manifest, capsys) -> None:
    assert _apply(tmp_path, manifest) == 0
    _opt(capsys, tmp_path, "measure", "--kind", "baseline", *BASELINE, *_bench(tmp_path, [20.0, 20.1]))
    _opt(capsys, tmp_path, "start")
    out = _opt(capsys, tmp_path, "waive", "--gate", "s1", "--check", "e2e_ratio", "--reason", "why", expect=1)
    assert "ask first with `opt block`" in out

    _opt(capsys, tmp_path, "block", "--question", "accept the e2e gap?", "--option", "yes")
    out = _opt(capsys, tmp_path, "waive", "--gate", "s1", "--reason", "why", expect=1)
    assert "at least one failing check" in out
    out = _opt(capsys, tmp_path, "waive", "--gate", "s1", "--check", "artifact", "--reason", "why", expect=1)
    assert "cannot be waived" in out
    out = _opt(capsys, tmp_path, "waive", "--gate", "s1", "--check", "e2e_ratio", "--reason", "accept the gap")
    assert "waived s1: e2e_ratio" in out

    out = _opt(capsys, tmp_path, "unblock", "--answer", "yes", "--waive-reason", "x", expect=10)
    assert "--waive-check" in out
    _opt(capsys, tmp_path, "unblock", "--answer", "yes")
    status = json.loads(_opt(capsys, tmp_path, "status", "--json"))
    assert status["waivers"] == {"s1": ["e2e_ratio"]}


def test_finish_rejects_a_verdict_as_the_reason(tmp_path, manifest, capsys) -> None:
    assert _apply(tmp_path, manifest) == 0
    out = _opt(capsys, tmp_path, "finish", "--reason", "target_met", expect=1)
    assert "is a gate verdict" in out
    out = _opt(capsys, tmp_path, "finish", "--reason", "the user needs the card back")
    assert "run stopped by the user" in out
    status = json.loads(_opt(capsys, tmp_path, "status", "--json"))
    assert status["stop_kind"] == "manual"
    assert status["verdict"] == "stopped"


def test_hook_mode_is_silent_without_a_task(tmp_path, capsys) -> None:
    assert cli.main(["opt", "brief", "--hook", "--work-dir", str(tmp_path)]) == 0
    assert capsys.readouterr().out == ""


def test_report_records_the_file_hash(tmp_path, manifest, capsys) -> None:
    assert _apply(tmp_path, manifest) == 0
    _opt(capsys, tmp_path, "finish", "--reason", "user stopped the run")

    report = tmp_path / "report.md"
    report.write_text("# result\n", encoding="utf-8")
    out = _opt(capsys, tmp_path, "report", "--file", str(report))
    assert "sha256:" in out
    assert "verdict: stopped" in out

    recorded = state_mod.load_state(tmp_path)["report"]
    assert recorded["path"] == str(report.resolve())
    assert recorded["sha256"] == hashlib.sha256(b"# result\n").hexdigest()


def test_report_refreshes_the_figures_from_the_state(tmp_path, manifest, capsys) -> None:
    assert _apply(tmp_path, manifest) == 0
    _opt(capsys, tmp_path, "finish", "--reason", "user stopped the run")

    report = tmp_path / "report.md"
    report.write_text("# result\n", encoding="utf-8")
    out = _opt(capsys, tmp_path, "report", "--file", str(report))
    assert "figures:" in out

    state = state_mod.load_state(tmp_path)
    figures = tmp_path / ".local" / "optimize" / "figures"
    assert (figures / "dashboard.md").is_file()
    snapshots = list((figures / "snapshots").glob("state-*.json"))
    assert len(snapshots) == 1
    pinned = json.loads(snapshots[0].read_text(encoding="utf-8"))
    assert pinned["revision"] == state["revision"]


def test_json_errors_keep_the_envelope(tmp_path, manifest, capsys) -> None:
    assert _apply(tmp_path, manifest) == 0
    capsys.readouterr()

    code = cli.main(["opt", "loop", "start", "--work-dir", str(tmp_path), "--json"])
    assert code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert payload["error"]["code"] == "optimize_state_error"


# ---------------------------------------------------------------------------
# jobs


def test_dispatch_arguments_do_not_clobber_the_top_level_command(tmp_path, manifest, capsys) -> None:
    """``opt dispatch`` argv elements once landed in ``args.command`` and broke routing."""

    assert _apply(tmp_path, manifest) == 0
    capsys.readouterr()
    args = cli._parser().parse_args(
        ["opt", "dispatch", "--kind", "command", "--", sys.executable, "-c", "pass", "--json"]
    )
    assert args.command == "opt"
    assert args.argv == [sys.executable, "-c", "pass", "--json"]
    assert args.json_output is False

    code = cli.main(
        ["opt", "dispatch", "--work-dir", str(tmp_path), "--kind", "command", "--job-id", "j-cli",
         "--", sys.executable, "-c", "print('from the job')"]
    )
    out = capsys.readouterr().out
    assert code == 0, out
    assert "dispatched j-cli" in out
    out = _opt(capsys, tmp_path, "wait", "--job", "j-cli", "--timeout", "60")
    assert "job j-cli: succeeded" in out
    assert state_mod.load_state(tmp_path)["jobs"]["j-cli"]["status"] == "succeeded"


def test_a_codex_job_does_not_take_an_argv(tmp_path, manifest, capsys) -> None:
    assert _apply(tmp_path, manifest) == 0
    capsys.readouterr()
    code = cli.main(["opt", "dispatch", "--work-dir", str(tmp_path), "--prompt", "plan", "--", "ls"])
    assert code == 10
    assert "not an argv" in capsys.readouterr().err
    assert state_mod.load_state(tmp_path) is None


def test_devices_marks_the_task_device(tmp_path, manifest, capsys, monkeypatch) -> None:
    from flagmega.optimize import resources

    assert _apply(tmp_path, manifest) == 0
    capsys.readouterr()
    monkeypatch.setattr(
        resources,
        "detect_devices",
        lambda *args, **kwargs: [
            {"index": 0, "name": "NVIDIA GeForce RTX 5090", "memory_mib": 32607.0, "uuid": "GPU-a"},
            {"index": 1, "name": "NVIDIA H800", "memory_mib": 81559.0, "uuid": "GPU-b"},
        ],
    )
    payload = json.loads(_opt(capsys, tmp_path, "devices", "--json"))
    assert [(item["index"], item["free"], item["matches_task"]) for item in payload["devices"]] == [
        (0, True, True),
        (1, True, False),
    ]


def test_plan_output_lists_each_kernel_row(tmp_path, manifest, capsys, built_artifact) -> None:
    work = tmp_path / "work"
    _to_integrate(capsys, work, manifest, built_artifact)
    rows = gates.kernel_rows(state_mod.load_state(work))
    assert rows[0]["status"] == "qualified"
    assert yaml.safe_load(task_mod.frozen_path(work).read_text(encoding="utf-8"))["task"] == "demo"


@pytest.fixture
def worktree_repo(tmp_path, manifest, capsys):
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(cwd, *args):
        return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()

    git(repo, "init", "-q")
    relative = Path("examples") / "example run"
    work = repo / relative
    assert _apply(work, lambda: manifest(budgets={"max_parallel_jobs": 3})) == 0
    state_mod.ensure_state(work)
    capsys.readouterr()
    tracked = repo / "src" / "nested" / "kernels.py"
    tracked.parent.mkdir(parents=True)
    tracked.write_text("committed")
    (work / "prompts.json").write_text("{}")
    (work / "figures" / "published").write_text("published")
    git(repo, "add", "src", str(relative))
    git(repo, "-c", "user.name=Test", "-c", "user.email=test@example.test", "commit", "-qm", "initial")
    return repo, work, tracked, git


def test_worktree_prepare_shares_leaves_and_syncs_dirty_files(worktree_repo, capsys) -> None:
    repo, work, tracked, git = worktree_repo
    relative = work.relative_to(repo)
    tracked.write_text("working tree")
    git(repo, "add", str(tracked.relative_to(repo)))
    tracked.write_text("newer than the index")
    untracked = repo / "tests" / "new test.py"
    untracked.parent.mkdir()
    untracked.write_text("new")
    (repo / "unrelated").write_text("outside src and tests")

    command = ("worktree", "prepare", "--sync-dirty", "--json")
    payload = json.loads(_opt(capsys, work, *command))
    roots = [Path(item["worktree"]) for item in payload["slots"]]
    assert roots == [work / ".local" / "worktrees" / f"slot-{i}" for i in range(3)]
    for root, entry in zip(roots, payload["slots"]):
        slot_work = root / relative
        assert Path(entry["work_dir"]) == slot_work
        assert slot_work.is_dir() and not slot_work.is_symlink()
        assert git(slot_work, "rev-parse", "--show-toplevel") == str(root)
        assert git(root, "rev-parse", "HEAD") == git(repo, "rev-parse", "HEAD")
        for name in (".local", "artifacts", "figures", "prompts.json"):
            assert (slot_work / name).is_symlink()
            assert (slot_work / name).resolve() == work / name
        assert (root / tracked.relative_to(repo)).read_text() == "newer than the index"
        assert (root / untracked.relative_to(repo)).read_text() == "new"
        assert not (root / "unrelated").exists()

    tracked.write_text("refreshed")
    assert json.loads(_opt(capsys, work, *command, "--slots", "1"))["slots"][0] == payload["slots"][0]
    assert (roots[0] / tracked.relative_to(repo)).read_text() == "refreshed"


@pytest.mark.parametrize("directory", ["src", "tests"])
def test_worktree_prepare_syncs_tracked_deletion(worktree_repo, capsys, directory) -> None:
    repo, work, tracked, git = worktree_repo
    if directory == "tests":
        tracked = repo / "tests" / "nested" / "test_kernel.py"
        tracked.parent.mkdir(parents=True)
        tracked.write_text("committed test")
        git(repo, "add", str(tracked.relative_to(repo)))
        git(repo, "-c", "user.name=Test", "-c", "user.email=test@example.test", "commit", "-qm", "add test")
    tracked.unlink()

    payload = json.loads(_opt(capsys, work, "worktree", "prepare", "--sync-dirty", "--json"))
    for item in payload["slots"]:
        slot = Path(item["worktree"])
        assert not (slot / tracked.relative_to(repo)).exists()
        assert not (slot / tracked.parent.relative_to(repo)).exists()


def test_worktree_prepare_removes_previous_dirty_state(worktree_repo, capsys) -> None:
    repo, work, tracked, _ = worktree_repo
    tracked.write_text("modified")
    untracked = repo / "tests" / "new test.py"
    untracked.parent.mkdir()
    untracked.write_text("new")
    command = ("worktree", "prepare", "--sync-dirty", "--json")
    payload = json.loads(_opt(capsys, work, *command))
    for item in payload["slots"]:
        slot = Path(item["worktree"])
        assert (slot / tracked.relative_to(repo)).read_text() == "modified"
        assert (slot / untracked.relative_to(repo)).read_text() == "new"

    tracked.write_text("committed")
    untracked.unlink()

    assert json.loads(_opt(capsys, work, *command)) == payload
    for item in payload["slots"]:
        slot = Path(item["worktree"])
        assert (slot / tracked.relative_to(repo)).read_text() == "committed"
        assert not (slot / untracked.relative_to(repo)).exists()


def test_worktree_prepare_recovers_deleted_slot(worktree_repo, capsys) -> None:
    repo, work, tracked, _ = worktree_repo
    command = ("worktree", "prepare", "--slots", "1", "--json")
    payload = json.loads(_opt(capsys, work, *command))
    slot = Path(payload["slots"][0]["worktree"])
    shutil.rmtree(slot)

    assert json.loads(_opt(capsys, work, *command)) == payload
    assert (slot / tracked.relative_to(repo)).read_text() == "committed"


@pytest.mark.parametrize("replacement", ["directory", "file", "symlink"])
def test_worktree_prepare_syncs_path_type_replacements(worktree_repo, capsys, replacement) -> None:
    repo, work, tracked, _ = worktree_repo
    command = ("worktree", "prepare", "--slots", "1", "--sync-dirty", "--json")
    slot = Path(json.loads(_opt(capsys, work, *command))["slots"][0]["worktree"])
    tracked.unlink()
    if replacement == "directory":
        tracked.mkdir()
        path = tracked / "new.py"
        path.write_text("replacement")
    else:
        path = tracked.parent
        path.rmdir()
        if replacement == "symlink":
            destination = repo / "outside"
            destination.mkdir()
            (destination / tracked.name).write_text("outside src")
            path.symlink_to(destination, target_is_directory=True)
        else:
            path.write_text("replacement")

    _opt(capsys, work, *command)
    target = slot / path.relative_to(repo)
    if replacement == "symlink":
        assert target.readlink() == path.readlink()
        assert (path / tracked.name).read_text() == "outside src"
    else:
        assert target.read_text() == "replacement"


def test_the_cli_reference_lists_every_opt_subcommand(capsys) -> None:
    """docs/reference/cli.md and the parser's choices must name the same set."""

    reference = Path(__file__).resolve().parents[2] / "docs" / "reference" / "cli.md"
    text = reference.read_text(encoding="utf-8")
    section = text.split("## flagmega opt", 1)[1].split("## Examples", 1)[0]
    documented: set[str] = set()
    for line in section.splitlines():
        if not line.startswith("| `"):
            continue
        cells = re.split(r"(?<!\\)\|", line)
        for span in re.findall(r"`([^`]+)`", cells[1]):
            name = re.split(r"[\s\[]", span, 1)[0]
            if re.fullmatch(r"[a-z][a-z-]*", name):
                documented.add(name)

    parser = cli._parser()
    with pytest.raises(SystemExit) as exit_:
        parser.parse_args(["opt", "--help"])
    assert exit_.value.code == 0
    usage = capsys.readouterr().out.split("positional arguments:", 1)[0]
    choices = set(re.search(r"\{([^{}]+)\}", usage).group(1).split(","))
    assert documented == choices


@pytest.mark.parametrize("argv", [
    ("wait", "--any"), ("dispatch",), ("loop", "start"),
    ("plan", "--file", "plan.json"), ("measure", "--kind", "baseline"),
    ("brief",), ("init",),
    ("profile", "--file", "profile.json"), ("kernel", "record", "--file", "trace", "--job", "job"),
    ("figures", "render", "--source", "figure.json"),
])
def test_worker_cli_rejects_orchestrator_commands(harness, capsys, monkeypatch, argv) -> None:
    h = harness()
    monkeypatch.setenv("FLAGMEGA_JOB_ID", "job-self")
    monkeypatch.setenv("FLAGMEGA_WORK_DIR", str(h.work))
    out = _opt(capsys, h.work, *argv, expect=60)
    assert f"cannot run `flagmega opt {argv[0]}` inside dispatched worker job 'job-self'" in out


def test_worker_cli_allows_capture_and_device_commands(harness, capsys, monkeypatch) -> None:
    from flagmega.optimize import kernel_trace

    h = harness()
    h.baseline()
    h.begin()
    h.to_kernel_loops([h.plan_kernel("k", covers=["attn"])])
    job_dir = jobs_mod.job_dir(h.work, "job-self")
    job_dir.mkdir(parents=True)
    monkeypatch.setenv("FLAGMEGA_JOB_ID", "job-self")
    monkeypatch.setenv("FLAGMEGA_WORK_DIR", str(h.work))
    monkeypatch.setenv("FLAGMEGA_JOB_DIR", str(job_dir))
    monkeypatch.setattr(resources, "detect_devices", lambda **kwargs: [])
    monkeypatch.setattr(profile_mod, "capture", lambda **kw: {
        "summary": "captured", "control": {"overhead_pct": 1.0}, "hotspots": ["attn"],
    })
    monkeypatch.setattr(kernel_trace, "capture", lambda **kw: ({}, {
        "path": str(job_dir / "trace.json"), "window_ns": [0, 1000],
        "launches": 1, "job": {"id": "job-self"},
    }))
    assert "no GPU detected" in _opt(capsys, h.work, "devices")
    _opt(capsys, h.work, "profile", "capture", "--artifact", "artifact", "--input", "input.pt")
    _opt(capsys, h.work, "kernel", "trace", "--kernel", "k", "--artifact", "artifact", "--input", "input.pt")
    monkeypatch.setenv("FLAGMEGA_WORK_DIR", str(h.work / "other-run"))
    assert "no running job" in _opt(capsys, h.work, "wait")


@pytest.mark.parametrize("id_option", [(), ("--job-id",)])
def test_job_cancel_cli_terminates_a_workload_and_releases_its_lease(
    harness, capsys, id_option, lease_dir, monkeypatch
) -> None:
    h = harness()
    gpu = {"index": 0, "name": "NVIDIA GeForce RTX 5090"}
    assert resources.lease_path(gpu).parent == lease_dir
    # Let the subprocess use its own caches when pytest runs inside a dispatched job.
    monkeypatch.delenv("FLAGMEGA_OPT_TRITON_SEED_DIR", raising=False)
    monkeypatch.delenv("TRITON_CACHE_DIR", raising=False)
    script = "import threading; threading.Event().wait()"
    job_id = jobs_mod.spawn(h.work, action="command", argv=[sys.executable, "-c", script], gpus=[gpu])
    worker = state_mod.load_state(h.work)["jobs"][job_id]
    try:
        # Starting a fresh Python worker can take longer on a saturated CI runner.
        deadline = time.monotonic() + 60
        child_path = jobs_mod.child_pid_path(h.work, job_id)
        child = jobs_mod._read_int(child_path)
        while child is None and jobs_mod.alive(worker["pid"], worker["start_ticks"]):
            if time.monotonic() >= deadline:
                break
            time.sleep(0.02)
            child = jobs_mod._read_int(child_path)
        log = jobs_mod.job_dir(h.work, job_id) / "log.txt"
        assert child is not None and jobs_mod.alive(child), log.read_text(errors="replace")
        assert resources.holder(gpu)["job"] == job_id
        out = _opt(capsys, h.work, "job", "cancel", *id_option, job_id, "--reason", "stuck", "--json")
        assert json.loads(out)["status"] == "cancelled"
        assert not jobs_mod.alive(worker["pid"], worker["start_ticks"])
        assert not jobs_mod.alive(child)
        assert resources.is_free(gpu)
        assert jobs_mod.read_done(h.work, job_id)["error"] == "stuck"
        assert state_mod.load_state(h.work)["jobs"][job_id]["status"] == "cancelled"
        assert "already ended as cancelled" in _opt(capsys, h.work, "job", "cancel", job_id, expect=1)
    finally:
        if jobs_mod.alive(worker["pid"], worker["start_ticks"]):
            jobs_mod.cancel(h.work, job_id, grace=0.1)


def test_job_cancel_cli_requires_an_unambiguous_id(harness, capsys) -> None:
    h = harness()
    assert "pass the job id" in _opt(capsys, h.work, "job", "cancel", expect=10)
    assert "disagree" in _opt(capsys, h.work, "job", "cancel", "one", "--job-id", "two", expect=10)


def test_job_cancel_cli_records_a_receipt_for_a_job_without_a_worker(harness, capsys) -> None:
    h = harness()
    _opt(capsys, h.work, "job", "record", "--job-id", "manual", "--action", "command")
    output = _opt(capsys, h.work, "job", "cancel", "manual")
    assert "job manual: cancelled — cancelled by orchestrator" in output
    assert jobs_mod.read_done(h.work, "manual")["exit_code"] is None
    assert state_mod.load_state(h.work)["jobs"]["manual"]["status"] == "cancelled"
    assert "does not exist" in _opt(capsys, h.work, "job", "cancel", "missing", expect=60)


def test_wait_cli_formats_revision_changes_and_timeouts(harness, capsys) -> None:
    h = harness()
    revision = h.state["revision"]
    h.baseline()
    out = _opt(capsys, h.work, "wait", "--since-revision", str(revision))
    assert f"state advanced to revision {h.state['revision']} (BASELINE)" in out
    out = _opt(capsys, h.work, "wait", "--any", "--follow-state", "--timeout", "0", expect=60)
    assert "timed out" in out


@pytest.mark.parametrize("method", ["id", "inline", "measure"])
def test_s2_cli_reuses_s1_sota_evidence(harness, capsys, method) -> None:
    h = harness()
    h.baseline()
    h.begin()
    h.sota_e2e()
    h.loop(kernel="k", value=38.0)
    old = h.state["kernels"]["k"]["sota"]
    h.close("s1_pass")
    h.start()
    h.profile(hotspots=["k"])
    h.advance("GRAPH_PLAN")
    h.analysis()
    snapshot = state_mod.state_path(h.work)
    before = snapshot.read_bytes()

    entry = {"id": "k", "spec": "v1"}
    if method == "id":
        entry["sota"] = old["id"]
    elif method == "inline":
        entry["sota"] = {**h.plan_kernel("k")["sota"], "job": old["job"]}
    plan = h.work / "plan.json"
    plan.write_text(json.dumps({"kernels": [entry]}))
    _opt(capsys, h.work, "plan", "--file", str(plan))
    if method == "measure":
        _opt(
            capsys, h.work, "measure", "--id", "previous-board-benchmark", "--kind", "sota_per_op",
            "--kernel", "k", "--metric", "latency_ms", "--unit", "ms", "--direction", "lower",
            "--boundary", KERNEL_BOUNDARY, "--run", str(old["runs"][0]), "--run", str(old["runs"][1]),
            "--job", old["job"],
        )
    measurement_id = "previous-board-benchmark" if method == "measure" else old["id"]
    _opt(capsys, h.work, "verify-measurement", "--id", measurement_id, "--status", "verified")
    recorded = state_mod.load_state(h.work)
    assert recorded["kernels"]["k"]["sota"]["loop"] == "g001"
    assert recorded["kernels"]["k"]["sota"]["job"] == old["job"]
    snapshot.write_bytes(before)
    assert state_mod.load_state(h.work) == recorded
    _opt(capsys, h.work, "figures", "collect")
