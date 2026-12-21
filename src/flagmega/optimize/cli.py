# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""The ``flagmega opt`` command surface.

Every command is a thin wrapper around one state transition: the state machine
in :mod:`flagmega.optimize.state` decides whether the action is legal, and this
module only marshals arguments and formats the answer.  Text is the default
output because an agent reads it; ``--json`` is for scripts.

Nothing here trusts a caller's claim that can be checked instead: a recorded
artifact is verified by running ``flagmega artifact verify`` and is bound to
the sha256 of its ``artifact.json``, and a measurement's value is derived from
its timing runs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import shlex
import subprocess
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from flagmega import lint
from flagmega.optimize import artifacts as artifacts_mod
from flagmega.optimize import brief as brief_mod
from flagmega.optimize import clock, gates, generalization_gate, hook, jobs, resources, stage_ir, workflow
from flagmega.optimize import evidence as evidence_mod
from flagmega.optimize import figures as figures_mod
from flagmega.optimize import kernel_trace as kernel_trace_mod
from flagmega.optimize import profile as profile_mod
from flagmega.optimize import state as state_mod
from flagmega.optimize import task as task_mod
from flagmega.optimize.errors import (
    ArtifactCheckError,
    EvidenceMissing,
    FigureError,
    JobError,
    OptimizeError,
    StateError,
    TaskError,
    exit_code,
)

OPT_CLI_SCHEMA = "flagmega.optimize.cli/v1"

#: Kinds whose metric lives on the operator, not on the end-to-end workload.
KERNEL_KINDS = gates.KERNEL_KINDS

#: Seconds ``opt loop artifact`` lets ``flagmega artifact verify`` run.
VERIFY_TIMEOUT_SECONDS = 3600.0

CHECK_ACTIONS = (
    "measure",
    "profile",
    "kernel-trace",
    "plan",
    "replan",
    "start",
    "start-stage1",
    "attempt",
    "advance",
    "artifact",
    "close",
    "block",
    "unblock",
    "waive",
    "verify-measurement",
    "job-record",
    "job-finish",
    "finish",
    "report",
    "decide",
    "gate",
)

_CHECK_EVENTS = {
    "measure": "record_measurement",
    "profile": "record_profile",
    "plan": "record_plan",
    "replan": "replan",
    "start": "start_loop",
    "start-stage1": "start_stage1",
    "attempt": "start_attempt",
    "advance": "advance_stage",
    "artifact": "record_artifact",
    "close": "close_loop",
    "block": "block",
    "unblock": "unblock",
    "waive": "waive_gate",
    "verify-measurement": "verify_measurement",
    "job-record": "record_job",
    "job-finish": "job_finished",
    "finish": "finish",
    "report": "record_report",
    "kernel-trace": "record_kernel_trace",
}


def _json_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--json", action="store_true", dest="json_output")


def add_parser(parser: argparse.ArgumentParser) -> None:
    """Register the ``opt`` subcommands on ``parser``."""

    subparsers = parser.add_subparsers(dest="opt_command", required=True)
    workflow.add_parsers(subparsers, _json_option)

    init = subparsers.add_parser("init", help="Set up a work directory and draft or freeze its task contract")
    init.add_argument("--work-dir", help="The work directory (default: $FLAGMEGA_OPT_WORK_DIR, else the cwd)")
    init.add_argument("--answers", help="JSON object merged into the draft (`@file` reads a file)")
    init.add_argument("--apply", action="store_true", help="Freeze the answered contract")
    init.add_argument("--force", action="store_true", help="Rewrite an existing draft")
    _json_option(init)

    worktree = subparsers.add_parser("worktree", help="Manage isolated executor checkouts")
    worktree_subparsers = worktree.add_subparsers(dest="worktree_command", required=True)
    worktree_prepare = worktree_subparsers.add_parser("prepare", help="Prepare detached executor checkouts")
    worktree_prepare.add_argument("--work-dir")
    worktree_prepare.add_argument("--slots", type=int, help="Number of checkouts (default: max_parallel_jobs)")
    worktree_prepare.add_argument("--sync-dirty", action="store_true", help="Copy dirty src/ and tests/ files")
    _json_option(worktree_prepare)

    start = subparsers.add_parser("start", help="Pass the baseline gate and enter stage 1")
    start.add_argument("--work-dir")
    _json_option(start)

    brief = subparsers.add_parser("brief", help="Print the short workflow brief")
    brief.add_argument("--work-dir")
    brief.add_argument("--hook", action="store_true", help="Print nothing when no task is active")
    brief.add_argument("--takeover", action="store_true",
                       help="Claim the orchestrator leader lease from another live session")
    _json_option(brief)

    status = subparsers.add_parser("status", help="Print the run state summary")
    status.add_argument("--work-dir")
    _json_option(status)

    scale = subparsers.add_parser("scale", help="Set the limit on concurrent jobs for the run")
    scale.add_argument("--work-dir")
    scale.add_argument("--max-parallel-jobs", type=int, required=True)
    scale.add_argument("--reason", required=True)
    _json_option(scale)

    dispatch = subparsers.add_parser(
        "dispatch",
        help="Start a background job and record it",
        description=(
            "Codex jobs read --prompt/--prompt-file; command jobs take their argv after `--`, "
            "e.g. `flagmega opt dispatch --kind command -- python bench.py --steps 128`."
        ),
    )
    dispatch.add_argument("--work-dir")
    dispatch.add_argument("--kind", choices=jobs.ACTIONS, default="codex")
    dispatch.add_argument("--job-id")
    dispatch.add_argument("--label", default="")
    dispatch.add_argument("--prompt", help="Prompt text (`-` reads stdin)")
    dispatch.add_argument("--prompt-file")
    dispatch.add_argument("--resume-job", help="Continue a previous Codex job's recorded session")
    dispatch.add_argument("argv", nargs="*", help="The command for --kind command, after `--`")
    dispatch.add_argument("--worktree", help="Directory the job runs in (default: the work dir)")
    dispatch.add_argument("--gpu", help="GPU index, or 'auto' to lease free cards matching the task device")
    dispatch.add_argument("--gpus", type=int, default=0, help="How many cards `--gpu auto` leases (default 1)")
    dispatch.add_argument("--timeout", type=float, dest="timeout_s")
    dispatch.add_argument("--model", help=f"Codex model (default {jobs.DEFAULT_MODEL})")
    dispatch.add_argument("--effort", help=f"Codex reasoning effort (default {jobs.DEFAULT_EFFORT})")
    _json_option(dispatch)

    wait = subparsers.add_parser("wait", help="Block until background jobs finish")
    wait.add_argument("--work-dir")
    wait.add_argument("--job", dest="jobs", action="append")
    wait.add_argument("--any", action="store_true", help="Return when the first job finishes")
    wait.add_argument("--timeout", type=float)
    wait.add_argument("--with-brief", action="store_true", help="Include completed job summaries and the run brief")
    wait.add_argument("--follow-state", action="store_true", help="Wait through gaps between background jobs")
    wait.add_argument("--since-revision", type=int, help="Observe a state revision after this one")
    wait.add_argument("--takeover", action="store_true",
                      help="Claim the orchestrator leader lease from another live session")
    _json_option(wait)

    devices = subparsers.add_parser("devices", help="List GPUs and their leases")
    devices.add_argument("--work-dir")
    _json_option(devices)

    measure = subparsers.add_parser("measure", help="Record one measurement from its timing runs")
    measure.add_argument("--work-dir")
    measure.add_argument("--kind", required=True, choices=state_mod.MEASUREMENT_KINDS)
    measure.add_argument("--run", dest="runs", action="append", type=float,
                         help="One timing run; repeat for every run (at least two to verify)")
    measure.add_argument("--value", type=float,
                         help="Optional cross-check: must equal the --statistic of the runs")
    measure.add_argument("--statistic", choices=gates.STATISTICS, default="median")
    measure.add_argument("--metric")
    measure.add_argument("--unit")
    measure.add_argument("--boundary")
    measure.add_argument("--hardware")
    measure.add_argument("--software")
    measure.add_argument("--precision")
    measure.add_argument("--workload")
    measure.add_argument("--status", default="verified", choices=state_mod.MEASUREMENT_STATUSES)
    measure.add_argument("--numerics", choices=("pass", "fail"))
    measure.add_argument("--direction", choices=("higher", "lower"))
    measure.add_argument("--artifact-sha256")
    measure.add_argument("--job", help="The job that produced the measurement")
    measure.add_argument("--runs-document", help="Timing JSON path relative to the job directory (default: runs.json)")
    measure.add_argument("--id")
    measure.add_argument("--kernel")
    measure.add_argument("--note")
    _json_option(measure)

    profile = subparsers.add_parser(
        "profile",
        help="Capture or record profiling evidence",
        description=(
            "`opt profile capture` runs the artifact on a leased GPU and writes a "
            "flagmega.profile/v1 document inside the job directory. `opt profile "
            "--file ... --job ...` validates one and records it for this loop."
        ),
    )
    profile.add_argument("--work-dir")
    profile.add_argument("--file", help="Recorded flagmega.profile/v1 JSON")
    profile.add_argument("--job", help="The job that produced the profile")
    profile_subparsers = profile.add_subparsers(dest="profile_command")
    profile_capture = profile_subparsers.add_parser(
        "capture", help="Capture the default operator profile for one artifact"
    )
    profile_capture.add_argument("--work-dir", default=argparse.SUPPRESS)
    profile_capture.add_argument("--artifact", required=True, help="Executable artifact directory")
    profile_capture.add_argument("--input", action="append", required=True, dest="inputs",
                                 help="Tensor file bound to one prepare() slot; repeat once per slot, "
                                      "or pass one dict/tuple .pt bundle; per-step inputs repeat the set")
    profile_capture.add_argument("--output",
                                 help="Profile directory inside the job directory (default: $FLAGMEGA_JOB_DIR/profile)")
    profile_capture.add_argument("--device", help="PyTorch device (default: npu:0 for Ascend tasks, cuda:0 otherwise)")
    profile_capture.add_argument("--steps", type=int, default=profile_mod.DEFAULT_STEPS)
    profile_capture.add_argument("--warmup", type=int, default=profile_mod.DEFAULT_WARMUP)
    profile_capture.add_argument("--top", type=int, default=profile_mod.DEFAULT_TOP)
    profile_capture.add_argument("--threshold", type=float, default=profile_mod.DEFAULT_THRESHOLD_PCT)
    profile_capture.add_argument("--trace", action="store_true", help="Also export a chrome trace")
    profile_capture.add_argument(
        "--no-ttgir", action="store_true",
        help="Skip TTGIR evidence collection for every compiled program (not recommended)")
    profile_capture.add_argument(
        "--no-graph", action="store_true",
        help="Skip the whole-model device graph trace (not recommended: the graph plan needs it)")
    profile_capture.add_argument("--json", action="store_true", dest="json_output",
                                 default=argparse.SUPPRESS)
    _json_option(profile)

    kernel = subparsers.add_parser(
        "kernel",
        help="Capture or record per-kernel evidence",
        description=(
            "A kernel swimlane is the device timeline of one planned kernel's programs "
            "inside one untimed decode step. `opt kernel trace` writes it inside the "
            "dispatched job that runs it; `opt kernel record` pins that file once the job "
            "succeeded, because a running job cannot record evidence about itself."
        ),
    )
    kernel.add_argument("--work-dir")
    kernel_subparsers = kernel.add_subparsers(dest="kernel_command")
    kernel_trace_parser = kernel_subparsers.add_parser(
        "trace", help="Time one artifact's kernel inside a dispatched job and write its swimlane"
    )
    kernel_trace_parser.add_argument("--work-dir", default=argparse.SUPPRESS)
    kernel_trace_parser.add_argument("--kernel", required=True, help="The planned kernel id")
    kernel_trace_parser.add_argument("--artifact", required=True, help="Executable artifact directory")
    kernel_trace_parser.add_argument("--input", action="append", required=True, dest="inputs",
                                     help="Tensor file bound to one prepare() slot; repeat once per slot, "
                                          "or pass one dict/tuple .pt bundle; per-step inputs repeat the set")
    kernel_trace_parser.add_argument("--program", action="append", dest="programs",
                                     help="A program this kernel covers; repeat it (default: the plan's covers)")
    kernel_trace_parser.add_argument(
        "--output", help="Trace directory inside the job directory (default: $FLAGMEGA_JOB_DIR/kernel-trace)"
    )
    kernel_trace_parser.add_argument(
        "--device", help="PyTorch device (default: npu:0 for Ascend tasks, cuda:0 otherwise)"
    )
    kernel_trace_parser.add_argument("--warmup", type=int, default=kernel_trace_mod.DEFAULT_WARMUP)
    kernel_trace_parser.add_argument("--json", action="store_true", dest="json_output",
                                     default=argparse.SUPPRESS)
    kernel_record_parser = kernel_subparsers.add_parser(
        "record", help="Pin a trace file written by `opt kernel trace` inside a succeeded job"
    )
    kernel_record_parser.add_argument("--work-dir", default=argparse.SUPPRESS)
    kernel_record_parser.add_argument(
        "--file", required=True, help="The kernel-trace JSON written inside the job"
    )
    kernel_record_parser.add_argument(
        "--job", required=True, help="The job that wrote the file; it must have succeeded"
    )
    kernel_record_parser.add_argument("--json", action="store_true", dest="json_output",
                                      default=argparse.SUPPRESS)
    _json_option(kernel)

    analyze = subparsers.add_parser(
        "analyze",
        help="Analyze the loop's artifact with the rule packs frozen at stage 1",
        description=(
            "Runs the frozen ruleset over the artifact the loop would ship, writes "
            "optimize/analysis/<loop>/<subject>.{json,md}, and records the findings. "
            "Every open finding then needs a disposition (`fix` or `accept`) in the plan."
        ),
    )
    analyze.add_argument("--work-dir")
    analyze.add_argument(
        "--artifact", help="Artifact directory (default: the profiled artifact, then the loop artifact)"
    )
    analyze.add_argument(
        "--ttgir-evidence", help="Pinned TTGIR evidence directory (default: the profile's)"
    )
    _json_option(analyze)

    plan = subparsers.add_parser(
        "plan",
        help="Record the graph plan",
        description=(
            'Plan JSON: {"kernels": [{"id", "spec", "note", "covers": [hotspot], '
            '"sota": <sota_per_op measurement> | "no_sota": true, "no_sota_reason": "..."}], '
            '"unplanned": {hotspot: reason}, '
            '"findings": {<fingerprint>: {"disposition": "fix" | "accept", '
            '"rationale": "required for accept"}}}'
        ),
    )
    plan.add_argument("--work-dir")
    plan.add_argument("--file", required=True, help="Plan JSON (`-` reads stdin)")
    _json_option(plan)

    loop = subparsers.add_parser("loop", help="Big-loop lifecycle")
    loop_subparsers = loop.add_subparsers(dest="loop_command", required=True)

    loop_start = loop_subparsers.add_parser("start")
    loop_start.add_argument("--work-dir")
    _json_option(loop_start)

    loop_attempt = loop_subparsers.add_parser("attempt", help="Open the next small-loop attempt for a kernel")
    loop_attempt.add_argument("--work-dir")
    loop_attempt.add_argument("--kernel", required=True)
    _json_option(loop_attempt)

    loop_replan = loop_subparsers.add_parser("replan", help="Return from KERNEL_LOOPS to GRAPH_PLAN")
    loop_replan.add_argument("--work-dir")
    loop_replan.add_argument("--reason", required=True)
    _json_option(loop_replan)

    loop_advance = loop_subparsers.add_parser("advance")
    loop_advance.add_argument("--work-dir")
    loop_advance.add_argument("--to", required=True, choices=state_mod.STAGES)
    _json_option(loop_advance)

    loop_artifact = loop_subparsers.add_parser(
        "artifact", help="Run `flagmega artifact verify` and record the result for this loop"
    )
    loop_artifact.add_argument("--work-dir")
    loop_artifact.add_argument("--path", required=True, help="Artifact directory (holds artifact.json)")
    loop_artifact.add_argument("--verify-timeout", type=float, default=VERIFY_TIMEOUT_SECONDS)
    _json_option(loop_artifact)

    loop_close = loop_subparsers.add_parser("close")
    loop_close.add_argument("--work-dir")
    loop_close.add_argument("--outcome", required=True)
    loop_close.add_argument("--rationale", required=True)
    _json_option(loop_close)

    gate = subparsers.add_parser("gate", help="Evaluate a stage gate")
    gate.add_argument("--work-dir")
    gate.add_argument("--stage", required=True, choices=gates.GATE_STAGES)
    gate.add_argument("--record", action="store_true",
                      help="Store the evaluation as a diagnostic in the run state")
    _json_option(gate)

    decide = subparsers.add_parser("decide", help="Evaluate the loop decision")
    decide.add_argument("--work-dir")
    _json_option(decide)

    block = subparsers.add_parser("block", help="Ask the user and stop the clock")
    block.add_argument("--work-dir")
    block.add_argument("--question", required=True)
    block.add_argument("--option", dest="options", action="append", default=[])
    block.add_argument("--detail", default="")
    _json_option(block)

    unblock = subparsers.add_parser("unblock", help="Record the user's answer and resume")
    unblock.add_argument("--work-dir")
    unblock.add_argument("--answer", required=True)
    unblock.add_argument("--restart-loop", dest="restart_loop", action="store_true", default=None)
    unblock.add_argument("--keep-loop", dest="restart_loop", action="store_false")
    unblock.add_argument("--stage1-extra-hours", type=float)
    unblock.add_argument("--stage2-extra-hours", type=float)
    unblock.add_argument("--waive-check", dest="waive_checks", action="append",
                         help="A failing check the user's answer waives; repeat it")
    unblock.add_argument("--waive-gate", choices=gates.WAIVABLE_GATES)
    unblock.add_argument("--waive-reason")
    unblock.add_argument(
        "--waive-trace",
        dest="waive_traces",
        action="append",
        help="An accepted kernel whose swimlane the answer waives; repeat it",
    )
    unblock.add_argument(
        "--waive-finding",
        action="append",
        default=[],
        metavar="FINGERPRINT=REASON",
        help="Waive one open analysis finding while recording the answer; repeat it",
    )
    _json_option(unblock)

    waive = subparsers.add_parser("waive", help="Waive named failing checks while the user is asked")
    waive.add_argument("--work-dir")
    waive.add_argument("--gate", choices=gates.WAIVABLE_GATES)
    waive.add_argument("--check", dest="checks", action="append", default=[])
    waive.add_argument("--reason", required=True)
    _json_option(waive)

    verify = subparsers.add_parser("verify-measurement", help="Promote or dispute a measurement")
    verify.add_argument("--work-dir")
    verify.add_argument("--id", required=True)
    verify.add_argument("--status", required=True, choices=("verified", "disputed"))
    verify.add_argument("--note", default="")
    verify.add_argument("--verified-by", default=None, help="The verifier job's id, when a job produced the verdict")
    _json_option(verify)

    job = subparsers.add_parser("job", help="Background job bookkeeping")
    job_subparsers = job.add_subparsers(dest="job_command", required=True)

    job_summary = job_subparsers.add_parser("summary", help="Read a bounded summary of a job")
    job_summary.add_argument("job_id")
    job_summary.add_argument("--work-dir")
    _json_option(job_summary)

    job_record = job_subparsers.add_parser("record")
    job_record.add_argument("--work-dir")
    job_record.add_argument("--job-id", required=True)
    job_record.add_argument("--action", required=True)
    job_record.add_argument("--label", default="")
    job_record.add_argument("--pid", type=int)
    job_record.add_argument("--job-file", default="")
    job_record.add_argument("--log", default="")
    job_record.add_argument("--worktree", default="")
    _json_option(job_record)

    job_finish = job_subparsers.add_parser("finish")
    job_finish.add_argument("--work-dir")
    job_finish.add_argument("--job-id", required=True)
    job_finish.add_argument("--status", required=True, choices=("succeeded", "failed", "cancelled"))
    job_finish.add_argument("--exit-code", type=int)
    job_finish.add_argument("--error", default="")
    job_finish.add_argument("--result", default="")
    _json_option(job_finish)

    job_cancel = job_subparsers.add_parser(
        "cancel", help="Terminate a running job, release its GPU leases, and mark it cancelled"
    )
    job_cancel.add_argument("--work-dir")
    job_cancel.add_argument("--job-id")
    job_cancel.add_argument("job_id_pos", nargs="?")
    job_cancel.add_argument("--reason", default="cancelled by orchestrator")
    _json_option(job_cancel)

    finish = subparsers.add_parser("finish", help="Stop the run at the user's request")
    finish.add_argument("--work-dir")
    finish.add_argument("--reason", required=True, help="Why the user stopped the run")
    _json_option(finish)

    report = subparsers.add_parser("report", help="Record the final report")
    report.add_argument("--work-dir")
    report.add_argument("--file", required=True)
    _json_option(report)

    figures = subparsers.add_parser(
        "figures", help="Derive the run's figures and dashboard, render one source, or publish a bundle"
    )
    figures_subparsers = figures.add_subparsers(dest="figures_command", required=True)
    collect = figures_subparsers.add_parser(
        "collect", help="Freeze the state and rebuild every figure and the dashboard"
    )
    collect.add_argument("--work-dir")
    _json_option(collect)
    render = figures_subparsers.add_parser("render", help="Validate one figure source and draw its SVG")
    render.add_argument("--work-dir", help="The work directory (default: the nearest run containing the source)")
    render.add_argument("--source", required=True, help="A figure source JSON")
    render.add_argument("--output", help="The SVG to write (default: <source name>.svg beside sources/)")
    _json_option(render)
    publish = figures_subparsers.add_parser(
        "publish", help="Collect the run's figures and publish a self-contained bundle"
    )
    publish.add_argument("--work-dir")
    publish.add_argument(
        "--output", help="Bundle directory (defaults to figures/ in the work directory)"
    )
    publish.add_argument(
        "--clean", dest="clean", action="store_true", default=True,
        help="Remove stale snapshots, sources, data, and SVGs from earlier runs in the output bundle (default)",
    )
    publish.add_argument(
        "--no-clean", dest="clean", action="store_false",
        help="Keep pre-existing files in the output bundle directory",
    )
    _json_option(publish)

    artifact = subparsers.add_parser(
        "artifact", help="Export lightweight reviewable compiler checkpoints without binary weights"
    )
    artifact_subparsers = artifact.add_subparsers(dest="artifact_command", required=True)
    artifact_publish = artifact_subparsers.add_parser(
        "publish",
        help="Publish reviewable IR/TIR checkpoints and generated kernel source into artifacts/",
    )
    artifact_publish.add_argument("--work-dir")
    artifact_publish.add_argument(
        "--artifact",
        help="Executable artifact directory (defaults to the run's verified best artifact)",
    )
    artifact_publish.add_argument(
        "--output",
        help="Target directory (defaults to <work-dir>/artifacts)",
    )
    artifact_publish.add_argument(
        "--subdir",
        help="Optional subdirectory inside --output (for multi-artifact suites such as mtp/verify_t6)",
    )
    artifact_publish.add_argument(
        "--supersedes-artifact-sha256",
        help="Prior digest for this publication entry, supported only when the kernel source bytes match",
    )
    artifact_publish.add_argument(
        "--stage-checkpoint",
        dest="stage_checkpoints",
        action="append",
        default=[],
        metavar="STAGE=PATH",
        help="Explicit Python IR checkpoint to verify and publish under ir/<stage>/final.py; repeatable",
    )
    artifact_publish.add_argument(
        "--clean", dest="clean", action="store_true", default=True,
        help="Remove stale files, .gitkeep, and __pycache__ in the published scope (default)",
    )
    artifact_publish.add_argument(
        "--no-clean", dest="clean", action="store_false",
        help="Keep pre-existing files in the published scope",
    )
    _json_option(artifact_publish)

    check = subparsers.add_parser("check", help="Dry-run an action without recording it")
    check.add_argument("--work-dir")
    check.add_argument("--action", required=True, choices=CHECK_ACTIONS)
    check.add_argument("--payload", help="JSON event payload (`@file` reads a file)")
    _json_option(check)


# ---------------------------------------------------------------------------
# plumbing


def _root(args: argparse.Namespace) -> Path:
    """The work directory: explicit, or the nearest active one above the cwd."""

    requested = getattr(args, "work_dir", None)
    if requested:
        return Path(requested)
    found = task_mod.discover_work_dir(Path.cwd())
    if found is None:
        raise TaskError(
            "no optimize task found from the current directory; run `flagmega opt init` first"
        )
    return found


def _json_arg(value: str | None, name: str) -> dict[str, Any] | None:
    if value is None:
        return None
    text = value
    if value == "-":
        text = sys.stdin.read()
    elif value.startswith("@"):
        path = Path(value[1:])
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as error:
            raise TaskError(f"{name}: cannot read {path}: {error}") from error
    elif Path(value).is_file():
        try:
            text = Path(value).read_text(encoding="utf-8")
        except OSError as error:
            raise TaskError(f"{name}: cannot read {value}: {error}") from error
    try:
        document = json.loads(text)
    except json.JSONDecodeError as error:
        raise TaskError(f"{name} is not valid JSON: {error}") from error
    if not isinstance(document, dict):
        raise TaskError(f"{name} must be a JSON object")
    return document


def _auto_id(kind: str) -> str:
    return f"{kind}-{secrets.token_hex(3)}"


def _current_state(root: Path) -> dict[str, Any]:
    """The run state, or a fresh one from the frozen contract; never written to disk."""

    state = state_mod.load_state(root)
    if state is None:
        state = state_mod.new_state(task_mod.load_frozen(root), clock.utcnow())
    return state


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _measurement(args: argparse.Namespace, frozen: dict[str, Any]) -> dict[str, Any]:
    kind = args.kind
    kernel_kind = kind in KERNEL_KINDS
    if not args.runs:
        raise TaskError(
            "record every timing run with --run (repeat it); the value is derived from the runs"
        )
    if kind in ("candidate", "kernel_result") and args.numerics is None:
        raise TaskError(f"{kind} measurements must state --numerics pass or fail")
    if kernel_kind and not args.boundary:
        raise TaskError(
            "a per-operator measurement needs --boundary describing the kernel call "
            "(shape, dtype, and what is timed)"
        )

    metric = frozen["metric"]
    name = args.metric or ("latency_ms" if kernel_kind else metric["name"])
    measurement: dict[str, Any] = {
        "id": args.id or _auto_id(kind),
        "kind": kind,
        "metric": name,
        "unit": args.unit or ("ms" if kernel_kind else metric["unit"]),
        "boundary": args.boundary or metric["boundary"],
        "hardware": args.hardware or frozen["device"]["model"],
        "status": args.status,
        "statistic": args.statistic,
        "runs": list(args.runs),
    }
    if args.value is not None:
        measurement["value"] = args.value
    if kernel_kind:
        if args.direction is None and name != "latency_ms":
            raise TaskError(f"state --direction for the per-operator metric {name!r}")
        measurement["direction"] = args.direction or "lower"
    elif args.direction:
        measurement["direction"] = args.direction
    optional = {
        "numerics": args.numerics,
        "kernel": args.kernel,
        "note": args.note,
        "software": args.software,
        "precision": args.precision,
        "workload": args.workload,
        "artifact_sha256": args.artifact_sha256,
        "job": args.job,
        "runs_document": args.runs_document,
    }
    measurement.update({key: value for key, value in optional.items() if value is not None})
    return measurement


def _verify_artifact(path: Path, timeout: float) -> dict[str, Any]:
    """Run ``flagmega artifact verify --json`` and return a compact receipt."""

    command = [sys.executable, "-m", "flagmega", "artifact", "verify", str(path), "--json"]
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            env=jobs.worker_environment(),
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        raise ArtifactCheckError(f"`flagmega artifact verify {path}` did not finish in {timeout:g}s") from error
    report: dict[str, Any] = {}
    for line in reversed(completed.stdout.strip().splitlines()):
        try:
            candidate = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(candidate, dict):
            report = candidate
            break
    error = report.get("error") if isinstance(report.get("error"), dict) else None
    message = ""
    if error is not None:
        message = f"{error.get('code')}: {error.get('message')}"
    elif completed.returncode != 0:
        message = (completed.stderr.strip().splitlines() or ["no output"])[-1]
    elif report.get("ok") is not True:
        message = "exit 0 without an ok JSON report"
    artifact = report.get("artifact") if isinstance(report.get("artifact"), dict) else {}
    buckets = artifact.get("buckets")
    has_codegen = isinstance(artifact.get("codegen"), Mapping) or (
        isinstance(buckets, list)
        and bool(buckets)
        and all(isinstance(bucket, Mapping) and isinstance(bucket.get("codegen"), Mapping) for bucket in buckets)
    )
    return {
        "command": " ".join(["flagmega", "artifact", "verify", str(path), "--json"]),
        "exit_code": completed.returncode,
        "ok": completed.returncode == 0 and report.get("ok") is True,
        "status": artifact.get("status"),
        "codegen": has_codegen,
        "semantic_hash": report.get("input_semantic_hash"),
        "error": message,
    }


def _emit(args: argparse.Namespace, data: dict[str, Any], lines: list[str]) -> None:
    payload: dict[str, Any] = {"schema": OPT_CLI_SCHEMA, "ok": True}
    payload.update(data)
    if getattr(args, "json_output", False):
        print(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False))
    else:
        for line in lines:
            print(line)


# ---------------------------------------------------------------------------
# commands


def _init_root(args: argparse.Namespace) -> Path:
    return Path(args.work_dir or os.environ.get(hook.WORK_ENV, "").strip() or ".")


def _cmd_init(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    root = _init_root(args)
    answers = _json_arg(args.answers, "--answers")
    run = task_mod.optimize_dir(root)
    task_mod.prepare_local_layout(root, run)
    path = run / task_mod.TASK_FILE

    written = False
    if args.force or not path.is_file():
        task_mod.write_draft(root, answers=answers, force=args.force)
        written = True
    elif answers is not None:
        task_mod.apply_answers(root, answers)

    data: dict[str, Any] = {"draft": str(path), "written": written, "frozen": None}
    lines = [f"draft: {path}"]
    if args.apply:
        task = state_mod.freeze_contract(root)
        digest = task_mod.task_sha256(task)
        data["frozen"] = digest
        lines.append(f"frozen: {task_mod.frozen_path(root)}")
        lines.append(f"sha256: {digest}")
        lines.append(
            "next: `flagmega opt measure --kind baseline --run <v> --run <v> "
            "--artifact-sha256 <sha256 of artifact.json>`"
        )
    else:
        unresolved = task_mod.unresolved_paths(task_mod.read_draft(root))
        data["unresolved"] = unresolved
        if unresolved:
            lines.append("ask the user for: " + ", ".join(unresolved))
        lines.append("next: fill every ASK value, then `flagmega opt init --apply`")
    return data, lines


def _layout_root(args: argparse.Namespace) -> Path:
    return Path(args.work_dir or os.environ.get(hook.WORK_ENV, "").strip()
                or task_mod.discover_work_dir() or Path.cwd())


def _cmd_worktree(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    root = _layout_root(args)
    slots = args.slots
    if slots is None:
        state = state_mod.load_state(root)
        if state is None and task_mod.frozen_path(root).is_file():
            state = {"policy": task_mod.load_frozen(root)["budgets"]}
        slots = gates.policy_of(state or {})["max_parallel_jobs"]
    prepared = jobs.prepare_worktrees(root, slots, sync_dirty=args.sync_dirty)
    return {"slots": prepared}, [f"--worktree {shlex.quote(slot['work_dir'])}" for slot in prepared]


def _cmd_start(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    root = _root(args)
    state = state_mod.apply_event(root, {"type": "start_stage1"})
    gate = state["gates"]["s0"]
    return (
        {"phase": state["phase"], "gate": gate},
        [gate["summary"], "stage 1 started; next: " + brief_mod.next_action(state)],
    )


def _cmd_brief(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    root = Path(args.work_dir) if args.work_dir else task_mod.discover_work_dir(Path.cwd()) or Path.cwd()
    report = brief_mod.build(root)
    if args.hook and not report.get("active"):
        return {}, []
    if report.get("active") and hook.is_active(root, state_mod.load_state(root)):
        leader = jobs.claim_leader(root, force=args.takeover)
        if leader["live"] and not leader["self"]:
            report["leader"] = leader
    return report, brief_mod.render(report).splitlines()


def _measurement_row(item: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "id": item.get("id"),
        "kind": item.get("kind"),
        "kernel": item.get("kernel"),
        "value": item.get("value"),
        "unit": item.get("unit"),
        "metric": item.get("metric"),
        "direction": item.get("direction"),
        "boundary": item.get("boundary"),
        "hardware": item.get("hardware"),
        "precision": item.get("precision"),
        "workload": item.get("workload"),
        "software": item.get("software"),
        "numerics": item.get("numerics"),
        "status": item.get("status"),
        "statistic": item.get("statistic"),
        "runs": list(item.get("runs") or []),
        "job": item.get("job"),
        "loop": item.get("loop"),
        "attempt": item.get("attempt"),
        "artifact_sha256": item.get("artifact_sha256"),
        "note": item.get("note"),
    }


def _cmd_status(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    root = _root(args)
    state = state_mod.load_state(root)
    if state is None:
        task = task_mod.load_frozen(root)
        return (
            {"active": False, "task": task.get("task"),
             **({"leader": jobs.leader_info(root)} if args.json_output else {})},
            ["no run state yet; next: dispatch the baseline benchmark, then "
             "`flagmega opt measure --kind baseline --run <v> --run <v> "
             "--artifact-sha256 <sha256 of artifact.json> --job <job id>`"],
        )

    gate_states = {
        stage: bool(gate.get("pass")) for stage, gate in sorted((state.get("gates") or {}).items())
    }
    waived = {
        stage: [str(grant.get("check")) for grant in gates.waiver_grants(state, stage)]
        for stage in gates.WAIVABLE_GATES
        if gates.waiver_grants(state, stage)
    }
    measurements: list[dict[str, Any]] = []
    for kind in ("baseline", "sota_e2e"):
        item = (state.get("measurements") or {}).get(kind)
        if isinstance(item, Mapping):
            measurements.append(_measurement_row(item))
    for item in (state.get("measurements") or {}).get("candidates") or []:
        if isinstance(item, Mapping):
            measurements.append(_measurement_row(item))
    kernel_records = dict(state.get("kernel_archive") or {})
    kernel_records.update(state.get("kernels") or {})
    for record in kernel_records.values():
        sota = record.get("sota")
        if isinstance(sota, Mapping):
            measurements.append(_measurement_row(sota))
        for item in record.get("results") or []:
            if isinstance(item, Mapping):
                measurements.append(_measurement_row(item))
    data = {
        "active": True,
        "revision": state.get("revision"),
        "task": state.get("task"),
        "phase": state.get("phase"),
        "stage": state.get("stage"),
        "loop": (state.get("loop") or {}).get("id"),
        "budget": state.get("budget"),
        "gates": gate_states,
        "waivers": waived,
        "history": len(state.get("history") or []),
        "measurements": measurements,
        "stop_reason": state.get("stop_reason"),
        "stop_kind": state.get("stop_kind"),
        "verdict": gates.verdict(state),
        "report": state.get("report"),
    }
    if args.json_output:
        data["leader"] = jobs.leader_info(root)
    lines = [f"task {state.get('task')} revision {state.get('revision')}"]
    where = str(state.get("phase"))
    if state.get("stage"):
        where += f" / {state['stage']}"
    lines.append(f"phase {where}")
    loop = state.get("loop")
    if isinstance(loop, dict):
        lines.append(f"loop {loop.get('id')} ({loop.get('phase')}) started {loop.get('started_at')}")
    budget = state.get("budget") or {}
    lines.append(
        f"budget: {budget.get('big_loops', 0)} big loops, "
        f"{budget.get('no_gain_rounds', 0)} no-gain rounds, "
        f"{float(budget.get('paused_hours', 0.0) or 0.0):.1f}h paused"
    )
    if gate_states:
        lines.append("gates: " + ", ".join(f"{name}={'pass' if ok else 'fail'}" for name, ok in gate_states.items()))
    for stage, checks in waived.items():
        lines.append(f"waived {stage}: {', '.join(checks)}")
    if data["history"]:
        lines.append(f"history: {data['history']} closed loop(s)")
    if data["stop_reason"]:
        lines.append(f"stop: {data['stop_reason']} (verdict {data['verdict']})")
    return data, lines


def _cmd_scale(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    state = state_mod.apply_event(
        _root(args),
        {"type": "set_parallel_jobs", "max_parallel_jobs": args.max_parallel_jobs, "reason": args.reason},
    )
    entry = state["budget"]["scaling"][-1]
    limit, reason = entry["max_parallel_jobs"], entry["reason"]
    return {"max_parallel_jobs": limit, "reason": reason}, [f"Set the concurrent job limit to {limit}. {reason}"]


def _cmd_dispatch(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    root = _root(args)
    prompt = args.prompt
    if prompt == "-":
        prompt = sys.stdin.read()
    if args.prompt_file:
        path = Path(args.prompt_file)
        if not path.is_file():
            raise TaskError(f"prompt file {path} does not exist")
        prompt = path.read_text(encoding="utf-8")

    spec: dict[str, Any] = {
        "kind": args.kind,
        "id": args.job_id or jobs.new_job_id(),
        "label": args.label,
        "cwd": args.worktree,
        "gpu": args.gpu,
        "gpus": args.gpus,
        "timeout_s": args.timeout_s,
        "model": args.model,
        "effort": args.effort,
        "resume_job": args.resume_job,
    }
    if args.kind == "codex":
        if args.argv:
            raise TaskError("a codex job takes --prompt or --prompt-file, not an argv after `--`")
        spec["prompt"] = prompt
    else:
        spec["argv"] = list(args.argv or [])

    if hook.is_active(root, state_mod.load_state(root)):
        jobs.claim_leader(root, force=getattr(args, "takeover", False))
    record = jobs.dispatch(root, spec)
    return (
        {"job": record["id"], "pid": record["pid"], "log": record["log"]},
        [
            f"dispatched {record['id']} ({record['action']}) pid {record['pid']}",
            "next: `flagmega opt wait --any` (blocks until a job ends; do not poll)",
        ],
    )


def _cmd_wait(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    root = _root(args)
    if args.takeover and hook.is_active(root, state_mod.load_state(root)):
        jobs.claim_leader(root, force=True)
    report = jobs.wait(
        root, ids=args.jobs, any_=args.any, timeout=args.timeout,
        follow_state=args.follow_state, since_revision=args.since_revision,
    )
    if report["timed_out"]:
        if "revision" in report and not report["running"]:
            raise JobError(f"timed out waiting for state after revision {report['revision']}")
        raise JobError("timed out; still running: " + ", ".join(report["running"]))

    if args.with_brief and report["jobs"]:
        return workflow.with_wait_brief(root, report)

    lines = []
    for job in report["jobs"]:
        line = f"job {job['id']}: {job['status']}"
        if job.get("exit_code") is not None:
            line += f" (exit {job['exit_code']})"
        if job.get("error"):
            line += f" — {job['error']}"
        lines.append(line)
        if job.get("result"):
            lines.append(f"  result: {job['result']}")
    if not lines and report.get("state_changed"):
        where = str(report.get("phase"))
        if report.get("stage"):
            where += f" / {report['stage']}"
        lines.append(f"state advanced to revision {report['revision']} ({where})")
    return report, lines or ["no running job to wait for"]


def _cmd_devices(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    root = Path(args.work_dir) if args.work_dir else task_mod.discover_work_dir(Path.cwd())
    hardware = jobs.task_device(root) if root is not None else {}
    model = str(hardware.get("model") or "")
    detected = (
        resources.detect_devices(vendor=hardware["vendor"]) if hardware.get("vendor")
        else resources.detect_devices()
    )
    devices = [
        {
            **device,
            "free": resources.is_free(device),
            "matches_task": bool(model) and resources.matches_model(device, model),
        }
        for device in detected
    ]
    lines = [
        f"gpu {device['index']}: {device['name']}, {device['memory_mib']:.0f} MiB, "
        f"{'free' if device['free'] else 'leased'}"
        + (" (task device)" if device["matches_task"] else "")
        for device in devices
    ] or ["no GPU detected"]
    return {"devices": devices, "task_device": model or None}, lines


def _cmd_measure(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    root = _root(args)
    frozen = task_mod.load_frozen(root)
    measurement = _measurement(args, frozen)
    state = state_mod.apply_event(root, {"type": "record_measurement", "measurement": measurement})
    recorded = _find_measurement(state, measurement["id"]) or measurement
    return (
        {"measurement": recorded},
        [
            f"recorded {recorded['kind']} {recorded['id']}: "
            f"{recorded['value']:g} {recorded['unit']} ({recorded['statistic']} of "
            f"{len(recorded['runs'])} run(s), {recorded['status']})"
        ],
    )


def _find_measurement(state: dict[str, Any], measurement_id: str) -> dict[str, Any] | None:
    measurements = state.get("measurements") or {}
    pool: list[Any] = [measurements.get("baseline"), measurements.get("sota_e2e")]
    pool.extend(measurements.get("candidates") or [])
    for record in (state.get("kernels") or {}).values():
        pool.append(record.get("sota"))
        pool.extend(record.get("results") or [])
    for item in pool:
        if isinstance(item, dict) and item.get("id") == measurement_id:
            return item
    return None


def _cmd_profile(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    if getattr(args, "profile_command", None) == "capture":
        return _capture_profile(args)

    root = _root(args)
    if not args.file:
        raise TaskError(
            "profile --file is required: capture one with `flagmega opt profile capture` "
            "or pass a flagmega.profile/v1 document"
        )
    if not args.job:
        raise TaskError(
            "profile --job is required: cite the job that produced the file so the "
            "recorder can check its receipt"
        )
    path = Path(args.file).expanduser().resolve()
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise TaskError(f"{path}: cannot read the profile: {error}") from error
    except json.JSONDecodeError as error:
        raise TaskError(f"{path}: the profile is not valid JSON: {error}") from error
    state = state_mod.apply_event(
        root,
        {"type": "record_profile", "profile": document, "path": str(path), "job": args.job},
    )
    recorded = state["profile"]
    data = {
        "profile": recorded,
        "path": recorded["path"],
        "job": recorded["job"],
        "hotspots": recorded["hotspots"],
    }
    lines = [
        f"profile recorded from job {recorded['job']}: {recorded['summary']}",
        f"hotspots: {', '.join(recorded['hotspots'])}",
        f"artifact {recorded['artifact_sha256'][:12]}, {recorded['steps']} steps, "
        f"{recorded['overhead_pct']:.1f}% overhead",
    ]
    return data, lines


def _capture_profile(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    document = profile_mod.capture(
        artifact=args.artifact,
        inputs=args.inputs,
        output=args.output,
        device=profile_mod.capture_device(args.device, getattr(args, "work_dir", None)),
        steps=args.steps,
        warmup=args.warmup,
        top=args.top,
        threshold=args.threshold,
        trace=args.trace,
        dump_ttgir=not args.no_ttgir,
        graph=not args.no_graph,
    )
    job_directory = Path(os.environ["FLAGMEGA_JOB_DIR"]).resolve()
    output = Path(args.output).resolve() if args.output else job_directory / "profile"
    path = output / profile_mod.PROFILE_FILENAME
    lines = [
        f"profile written: {path}",
        document["summary"],
        f"control: {document['control']['overhead_pct']:.1f}% profiling overhead; "
        f"hotspots: {', '.join(document['hotspots'])}",
    ]
    if document["control"]["overhead_pct"] > profile_mod.MAX_OVERHEAD_PCT:
        lines.append(
            f"warning: profiling overhead exceeds {profile_mod.MAX_OVERHEAD_PCT:.0f}%; "
            "the recorder will refuse this document"
        )
    if document.get("trace"):
        lines.append(f"trace: {output / document['trace']}")
    if document.get("ttgir"):
        lines.append(
            f"ttgir: {output / 'ttgir'} "
            f"({len(document['ttgir']['entries'])} program specializations pinned)")
    if document.get("graph"):
        graph = document["graph"]
        lines.append(
            f"graph: {graph['path']} "
            f"({graph['launches']} launches over {graph['window_ns'][1] / 1e6:.3f} ms)")
    return {"profile": document, "path": str(path)}, lines


def _cmd_kernel(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    command = getattr(args, "kernel_command", None)
    if command == "record":
        return _record_kernel(args)
    if command != "trace":
        raise TaskError(
            "kernel needs a subcommand: `opt kernel trace --kernel K --artifact D --input F` "
            "inside a dispatched job, then `opt kernel record --file F --job J` once it succeeded"
        )

    root = _root(args)
    state = _current_state(root)
    kernel = args.kernel
    if state.get("stage") != "KERNEL_LOOPS":
        raise StateError("kernel traces are recorded at the KERNEL_LOOPS stage")
    record = (state.get("kernels") or {}).get(kernel)
    if not isinstance(record, Mapping):
        raise TaskError(f"kernel {kernel!r} is not part of the current plan")
    programs = list(args.programs or record.get("covers") or [])
    if not programs:
        raise TaskError(
            f"kernel {kernel!r} covers no hotspot; name the programs to time with --program"
        )
    loop = state.get("loop")
    loop_id = loop.get("id") if isinstance(loop, Mapping) else None

    document, pin = kernel_trace_mod.capture(
        kernel=kernel,
        programs=programs,
        artifact=args.artifact,
        inputs=args.inputs,
        output=args.output,
        device=profile_mod.capture_device(args.device, root),
        warmup=args.warmup,
        invocation=f"loop-{loop_id}-step-1" if loop_id else None,
    )
    window_ms = pin["window_ns"][1] / 1e6
    lines = [
        f"kernel trace written: {pin['path']}",
        f"{kernel}: {len(programs)} program(s), {pin['launches']} launch(es) over {window_ms:.3f} ms",
        f"record it after this job succeeds: `flagmega opt kernel record --file {pin['path']} "
        f"--job {pin['job']['id']}`",
    ]
    return {"kernel": kernel, "trace": document, "pin": pin, "loop": loop_id}, lines


def _record_kernel(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    """Pin a trace file written inside a job that has since succeeded.

    Recording is a separate step because the capture runs inside the job and a
    running job cannot satisfy the receipt check; the orchestrator records the
    file after ``opt wait`` reports success, exactly as ``opt profile --file``
    records a profile capture.
    """

    root = _root(args)
    state = _current_state(root)
    if state.get("stage") != "KERNEL_LOOPS":
        raise StateError("kernel traces are recorded at the KERNEL_LOOPS stage")
    job_id = str(args.job)
    jobs = state.get("jobs") or {}
    if job_id not in jobs:
        raise StateError(f"the kernel trace cites job {job_id!r}, which was never recorded")
    directory = str((jobs[job_id] or {}).get("job_file") or "").strip()
    if not directory:
        raise StateError(
            f"job {job_id!r} recorded no job directory; its kernel trace cannot be checked"
        )
    path = Path(args.file).expanduser()
    pin = kernel_trace_mod.pin_document(path, job={"id": job_id, "dir": directory})
    state = state_mod.apply_event(
        root, {"type": "record_kernel_trace", "kernel": pin["kernel"], "trace": pin}
    )
    recorded = ((state.get("kernels") or {}).get(pin["kernel"]) or {}).get("trace") or pin
    lines = [
        f"kernel trace recorded for {pin['kernel']}: {pin['path']}",
        f"{len(pin['programs'])} program(s), {pin['launches']} launch(es) over "
        f"{pin['window_ns'][1] / 1e6:.3f} ms from job {job_id}",
    ]
    return {"kernel": pin["kernel"], "pin": recorded}, lines


def _analysis_selection(ruleset: Mapping[str, Any]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The pack and rule names a frozen ruleset lists, so a re-run reproduces it."""

    packs: list[str] = []
    rules: list[str] = []
    for pack in ruleset.get("packs") or ():
        if not isinstance(pack, Mapping):
            continue
        name = pack.get("name")
        if isinstance(name, str) and name:
            packs.append(name)
        for rule in pack.get("rules") or ():
            if isinstance(rule, Mapping) and isinstance(rule.get("name"), str):
                rules.append(rule["name"])
    return tuple(packs), tuple(rules)


def _require_frozen_ruleset(subject: str, document: Any, frozen: Mapping[str, Any]) -> None:
    """Refuse an analysis whose ruleset is not the one frozen at stage 1."""

    from flagmega.analyze.model import canonical_json

    if canonical_json(document.ruleset) != canonical_json(frozen):
        raise TaskError(
            f"the installed {subject} rule packs differ from the ruleset frozen at start_stage1; "
            "run analyze from the revision the run started with"
        )


def _analysis_expected_digest(state: Mapping[str, Any]) -> str | None:
    """Use the active loop's verified build once it reaches integration."""

    return state_mod.analysis_artifact_digest(state)


def _cmd_analyze(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    """Analyze the artifact this loop would ship and record the findings."""

    from flagmega.analyze import (
        collect_artifact_facts,
        collect_ttgir_facts,
        render_report,
        render_ttgir_report,
        require_matching_artifact,
        run_analysis,
        run_ttgir_analysis,
    )

    root = _root(args)
    state = _current_state(root)
    rulesets = state_mod.analysis_rulesets(state)
    if not any(rulesets.get(subject) for subject in ("artifact", "ttgir")):
        raise TaskError("this run froze no analysis ruleset; check task.analysis and start again")

    stage = state.get("stage")
    profile = state.get("profile") if isinstance(state.get("profile"), Mapping) else None
    if args.artifact:
        artifact = Path(args.artifact).expanduser().resolve()
    elif stage == "GRAPH_PLAN" and profile is not None:
        artifact = Path(str(profile["artifact_path"])).resolve()
    else:
        record = gates.artifact_latest(state)
        if not gates.artifact_verified(record):
            raise TaskError(
                "analyze needs a verified loop artifact at this stage: "
                "`flagmega opt loop artifact --path <dir>` first"
            )
        artifact = Path(str(record["path"])).resolve()

    digest = _analysis_expected_digest(state)
    if digest is None:
        raise TaskError(
            "no artifact is known yet: record the baseline with --artifact-sha256 first"
        )
    manifest = artifact / "artifact.json"
    if not manifest.is_file():
        raise TaskError(f"{artifact} has no artifact.json; analyze an executable artifact directory")
    actual = _sha256_file(manifest)
    if actual != digest:
        raise TaskError(
            f"the artifact at {artifact} is {actual[:12]}, but this loop ships {digest[:12]}; "
            "analyze the artifact the loop would ship"
        )

    evidence: Path | None = None
    if args.ttgir_evidence:
        evidence = Path(args.ttgir_evidence).expanduser().resolve()
    elif profile is not None and profile.get("ttgir_evidence"):
        evidence = Path(str(profile["ttgir_evidence"])).resolve()

    artifact_facts = collect_artifact_facts(artifact)
    documents: dict[str, Any] = {}
    reports: dict[str, str] = {}
    artifact_ruleset = rulesets.get("artifact")
    if artifact_ruleset is not None:
        packs, rules = _analysis_selection(artifact_ruleset)
        document = run_analysis(artifact_facts, packs=packs, rules=rules)
        _require_frozen_ruleset("artifact", document, artifact_ruleset)
        documents["artifact"] = document
        reports["artifact"] = render_report(document)

    from flagmega.analyze.ttgir import supports_ttgir

    ttgir_ruleset = rulesets.get("ttgir")
    if ttgir_ruleset is not None and evidence is not None and supports_ttgir(artifact_facts.target):
        packs, rules = _analysis_selection(ttgir_ruleset)
        ttgir_facts = collect_ttgir_facts(evidence)
        require_matching_artifact(ttgir_facts, artifact_facts)
        document = run_ttgir_analysis(ttgir_facts, packs=packs, rules=rules)
        _require_frozen_ruleset("ttgir", document, ttgir_ruleset)
        documents["ttgir"] = document
        reports["ttgir"] = render_ttgir_report(document)

    if not documents:
        raise TaskError(
            "there is nothing to analyze: every subject is disabled, or the profile pinned "
            "no TTGIR evidence (do not capture with --no-ttgir)"
        )

    loop_id = str((state.get("loop") or {}).get("id") or "loop")
    output = task_mod.optimize_dir(root) / "analysis" / loop_id
    written: dict[str, Any] = {}
    for subject, document in documents.items():
        data = document.to_data()
        document_path = output / f"{subject}.json"
        report_path = output / f"{subject}.md"
        task_mod.atomic_write_text(
            document_path,
            json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        )
        task_mod.atomic_write_text(report_path, reports[subject] + "\n")
        state = state_mod.apply_event(
            root,
            {
                "type": "record_analysis",
                "subject": subject,
                "ruleset": rulesets[subject],
                "document_sha256": document.sha256,
                "artifact_sha256": digest,
                "findings": [finding.to_data() for finding in document.findings],
            },
        )
        written[subject] = {
            "document": data,
            "summary": data["summary"],
            "document_path": str(document_path),
            "report": str(report_path),
        }

    open_findings = [
        {
            "fingerprint": item.get("fingerprint"),
            "rule": item.get("rule"),
            "severity": item.get("severity"),
            "location": item.get("location"),
            "status": item.get("status"),
        }
        for item in ((state.get("analysis") or {}).get("findings") or {}).values()
        if item.get("status") in ("open", "stale")
    ]
    lines = [
        f"analysis recorded for artifact {digest[:12]}: "
        + ", ".join(
            f"{subject} {item['summary']['total']} finding(s)" for subject, item in written.items()
        )
    ]
    for subject, item in written.items():
        summary = item["summary"]
        lines.append(
            f"  {subject}: {summary['by_severity']['warning']} warning, "
            f"{summary['by_severity']['error']} error; report {item['report']}"
        )
    for item in open_findings:
        symbol = (item.get("location") or {}).get("entry_symbol", "?")
        lines.append(
            f"  open: {item['severity']} {item['rule']} at {symbol} "
            f"[{str(item['fingerprint'])[:12]}]"
        )
    stage_manifest = stage_ir.find_manifest(jobs.jobs_root(root), digest)
    if stage_manifest is not None:
        lines.append(f"stage IR evidence: {stage_manifest}")
    return (
        {
            "artifact": {"path": str(artifact), "sha256": digest},
            "analysis_dir": str(output),
            "subjects": written,
            "findings": open_findings,
            **({"stage_evidence": str(stage_manifest)} if stage_manifest is not None else {}),
        },
        lines,
    )


def _cmd_plan(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    root = _root(args)
    plan = _json_arg(args.file, "--file")
    if plan is None:
        raise TaskError("--file is required")
    state = state_mod.apply_event(root, {"type": "record_plan", "plan": plan})
    kernels = state["plan"]["kernels"]
    lines = [f"plan recorded with {len(kernels)} kernel(s): {', '.join(kernels)}"]
    for row in gates.kernel_rows(state):
        lines.append(f"  {row['id']}: {row['status']} — {row['detail']}")
    return {"kernels": kernels, "rows": gates.kernel_rows(state)}, lines


def _cmd_loop(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    root = _root(args)
    command = args.loop_command

    if command == "start":
        state = state_mod.apply_event(root, {"type": "start_loop"})
        loop = state["loop"]
        return (
            {"loop": loop["id"], "phase": state["phase"], "stage": state["stage"]},
            [f"loop {loop['id']} started in {state['phase']}; stage {state['stage']}"],
        )

    if command == "attempt":
        state = state_mod.apply_event(root, {"type": "start_attempt", "kernel": args.kernel})
        record = state["kernels"][args.kernel]
        limit = gates.policy_of(state)["max_attempts_per_kernel"]
        return (
            {"kernel": args.kernel, "attempts": record["attempts"], "limit": limit},
            [f"kernel {args.kernel}: attempt {record['attempts']} of {limit}"],
        )

    if command == "replan":
        state = state_mod.apply_event(root, {"type": "replan", "reason": args.reason})
        return {"stage": state["stage"]}, [f"stage {state['stage']}; record a new plan with `flagmega opt plan`"]

    if command == "advance":
        state = state_mod.apply_event(root, {"type": "advance_stage", "to": args.to})
        return {"stage": state["stage"]}, [f"stage {state['stage']}"]

    if command == "artifact":
        return _record_artifact(root, args)

    if command == "close":
        state = state_mod.apply_event(
            root,
            {"type": "close_loop", "outcome": args.outcome, "rationale": args.rationale},
        )
        line = f"loop closed: {args.outcome}; phase {state['phase']}"
        if state.get("stop_reason"):
            line += f"; stop reason {state['stop_reason']}"
        return (
            {
                "phase": state["phase"],
                "outcome": args.outcome,
                "stop_reason": state.get("stop_reason"),
                "stop_kind": state.get("stop_kind"),
            },
            [line, "next: " + brief_mod.next_action(state)],
        )

    raise TaskError(f"unknown loop command {command!r}")


def _record_artifact(root: Path, args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    path = Path(args.path).expanduser().resolve()
    manifest = path / "artifact.json"
    if not manifest.is_file():
        raise TaskError(
            f"{path} has no artifact.json; build it with "
            f"`flagmega compile ... --emit-executable --output {path}` first"
        )
    before = _sha256_file(manifest)
    event: dict[str, Any] = {
        "type": "record_artifact",
        "path": str(path),
        "artifact_sha256": before,
        "verify_exit_code": 0,
        "verified": True,
    }
    # Refuse an illegal record before spending time on verification.
    state_mod.transition(_current_state(root), event)

    receipt = _verify_artifact(path, args.verify_timeout)
    if _sha256_file(manifest) != before:
        raise ArtifactCheckError(f"{manifest} changed while it was verified; record the artifact again")
    event["verify_exit_code"] = int(receipt["exit_code"])
    executable = receipt.get("status") == "executable" and receipt.get("codegen") is True
    event["verified"] = bool(receipt["ok"]) and receipt["exit_code"] == 0 and executable
    if not event["verified"] and event["verify_exit_code"] == 0:
        event["verify_exit_code"] = 50
    event["verify_report"] = json.dumps(receipt, sort_keys=True)
    if event["verified"]:
        evidence = generalization_gate.evaluate_generalization_gate()
        if not evidence["ok"]:
            details = []
            if (evidence.get("hygiene") or {}).get("violations"):
                first = evidence["hygiene"]["violations"][0]
                details.append(f"{first['path']}:{first['line']} {first['rule']} ({first['match']})")
            details.extend(
                f"{case['target']} {case['shape']}: {case['error']}"
                for case in (evidence.get("heterogeneous_compile") or {}).get("cases", ()) if not case["ok"]
            )
            summary = "; ".join((evidence["summary"], *details))
            raise TaskError(f"Generalization gate failed: {summary}")
        event["generalization"] = {
            key: evidence[key] for key in ("schema", "ok", "summary")
        }
        if _sha256_file(manifest) != before:
            raise ArtifactCheckError(f"{manifest} changed during the generalization gate; record the artifact again")
        architecture = lint.evaluate_lint_gate(lint.find_repo_root())
        if architecture["ok"] is not True:
            details = [
                f"{item['path']}:{item['line']} {item['rule']} ({item['message']})"
                for item in architecture["findings"][:5]
            ]
            summary = "; ".join((architecture["summary"], *details))
            raise TaskError(f"Architecture gate failed: {summary}")
        event["architecture"] = {key: architecture[key] for key in ("schema", "ok", "summary")}
        if _sha256_file(manifest) != before:
            raise ArtifactCheckError(f"{manifest} changed during the architecture gate; record the artifact again")
    state = state_mod.apply_event(root, event)
    loop_id = state["loop"]["id"]
    data = {
        "artifact": str(path),
        "artifact_sha256": before,
        "verified": event["verified"],
        "verify": receipt,
        "loop": loop_id,
    }
    if not event["verified"]:
        if receipt["ok"] and not executable:
            if receipt.get("status") != "executable":
                detail = (
                    f"it verifies as {receipt.get('status') or 'unknown'}, not executable; "
                    "rebuild with `--emit-executable`"
                )
            else:
                detail = (
                    "it verifies as executable without a codegen descriptor; "
                    "rebuild with `--emit-executable`"
                )
        else:
            detail = receipt["error"] or "no report"
        raise ArtifactCheckError(
            f"`flagmega artifact verify {path}` failed (exit {receipt['exit_code']}): "
            f"{detail}; recorded as unverified for loop {loop_id}"
        )
    data["generalization"] = event["generalization"]
    data["architecture"] = event["architecture"]
    lines = [f"artifact {path} verified (sha256 {before[:12]}) for loop {loop_id}"]
    stage_manifest = stage_ir.find_manifest(jobs.jobs_root(root), before)
    if stage_manifest is not None:
        data["stage_evidence"] = str(stage_manifest)
        lines.append(f"stage IR evidence: {stage_manifest}")
    return data, [*lines, "next: " + brief_mod.next_action(state)]


def _cmd_gate(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    root = _root(args)
    if args.record:
        state = state_mod.apply_event(root, {"type": "record_gate", "stage": args.stage})
        result = state["diagnostics"][args.stage]
    else:
        result = gates.evaluate(_current_state(root), args.stage)

    lines = [result["summary"]]
    for check in result.get("checks") or []:
        if not check.get("ok"):
            tag = "info" if check.get("informational") else "FAIL"
            lines.append(f"  {tag} {check.get('id')}: {check.get('detail')}")
    lines.append(f"gate {args.stage}: {'pass' if result['pass'] else 'fail'}")
    return result, lines


def _decision(state: Mapping[str, Any]) -> dict[str, Any]:
    """The loop's decision, gated on its evidence when the loop reached DECIDE."""

    if state.get("stage") == "DECIDE":
        evidence_mod.require("decide the loop", evidence_mod.for_decide(state))
    return gates.decide(state)


def _cmd_decide(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    root = _root(args)
    decision = _decision(_current_state(root))
    # The decision is the moment every number a figure needs is on record, so
    # the tool renders and records them here instead of asking an agent to
    # remember: a loop cannot close without a current figure bundle.
    figures = figures_mod.collect(root)
    lines = [f"outcome: {decision['outcome']}", str(decision.get("rationale") or "")]
    gate = decision.get("gate")
    if isinstance(gate, dict) and gate.get("stage"):
        lines.append(f"gate {gate['stage']}: {'pass' if gate.get('pass') else 'fail'}")
    lines.append(f"figures: {len(figures['figures'])} rendered, dashboard {figures['dashboard']}")
    lines.append(
        f"next: `flagmega opt loop close --outcome {decision['outcome']} --rationale \"<why, with the numbers>\"`"
    )
    return decision, [line for line in lines if line]


def _cmd_block(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    root = _root(args)
    state = state_mod.apply_event(
        root,
        {
            "type": "block",
            "question": args.question,
            "options": args.options,
            "detail": args.detail,
        },
    )
    question = state["questions"][-1]
    return (
        {"question": question["id"], "phase": state["phase"]},
        [
            f"blocked: question {question['id']} recorded; the clock is paused",
            args.question,
            "next: ask the user, then `flagmega opt unblock --answer \"...\"`",
        ],
    )


def _cmd_unblock(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    root = _root(args)
    event: dict[str, Any] = {"type": "unblock", "answer": args.answer}
    if args.restart_loop is not None:
        event["restart_loop"] = args.restart_loop
    if args.stage1_extra_hours is not None:
        event["stage1_extra_hours"] = args.stage1_extra_hours
    if args.stage2_extra_hours is not None:
        event["stage2_extra_hours"] = args.stage2_extra_hours
    if args.waive_checks:
        waiver: dict[str, Any] = {"checks": args.waive_checks, "reason": args.waive_reason or args.answer}
        if args.waive_gate:
            waiver["gate"] = args.waive_gate
        event["waive"] = waiver
    elif args.waive_gate or args.waive_reason:
        raise TaskError("--waive-gate and --waive-reason need at least one --waive-check")
    if args.waive_traces:
        event["waive_traces"] = {
            "kernels": list(args.waive_traces),
            "reason": args.waive_reason or args.answer,
        }
    if args.waive_finding:
        waivers: dict[str, str] = {}
        for item in args.waive_finding:
            fingerprint, separator, reason = str(item).partition("=")
            fingerprint = fingerprint.strip()
            reason = reason.strip()
            if not separator or not fingerprint or not reason:
                raise TaskError(
                    '--waive-finding wants FINGERPRINT=REASON, for example '
                    '--waive-finding 3f2a...="the rule does not apply to this artifact"'
                )
            waivers[fingerprint] = reason
        event["waive_findings"] = waivers
    state = state_mod.apply_event(root, event)
    return (
        {"phase": state["phase"], "stage": state["stage"]},
        [
            f"resumed in {state['phase']}" + (f" / {state['stage']}" if state.get("stage") else ""),
            "next: " + brief_mod.next_action(state),
        ],
    )


def _cmd_waive(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    root = _root(args)
    event: dict[str, Any] = {"type": "waive_gate", "checks": args.checks, "reason": args.reason}
    if args.gate:
        event["gate"] = args.gate
    state = state_mod.apply_event(root, event)
    stage = args.gate or str((state.get("blocked_from") or {}).get("phase") or "").lower()
    granted = [str(grant.get("check")) for grant in gates.waiver_grants(state, stage)]
    return (
        {"gate": stage, "checks": granted},
        [f"waived {stage}: {', '.join(granted)}", f"reason: {args.reason}"],
    )


def _cmd_verify(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    root = _root(args)
    state_mod.apply_event(
        root,
        {
            "type": "verify_measurement",
            "id": args.id,
            "status": args.status,
            "note": args.note,
            "verified_by": args.verified_by,
        },
    )
    return (
        {"id": args.id, "status": args.status},
        [f"{args.id}: {args.status}" + (f" — {args.note}" if args.note else "")],
    )


def _cmd_job(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    root = _root(args)
    if args.job_command == "summary":
        summary = workflow.summarize_job(root, args.job_id)
        return summary, workflow.render_job_summary(summary)
    if args.job_command == "record":
        event: dict[str, Any] = {
            "type": "record_job",
            "job_id": args.job_id,
            "action": args.action,
            "label": args.label,
            "job_file": args.job_file,
            "log": args.log,
            "worktree": args.worktree,
        }
        if args.pid is not None:
            event["pid"] = args.pid
        state_mod.apply_event(root, event)
        return {"job": args.job_id}, [f"job {args.job_id} recorded ({args.action})"]

    if args.job_command == "finish":
        event = {
            "type": "job_finished",
            "job_id": args.job_id,
            "status": args.status,
            "error": args.error,
            "result": args.result,
        }
        if args.exit_code is not None:
            event["exit_code"] = args.exit_code
        state_mod.apply_event(root, event)
        return {"job": args.job_id, "status": args.status}, [f"job {args.job_id}: {args.status}"]

    if args.job_command == "cancel":
        target_id = args.job_id or args.job_id_pos
        if not target_id:
            raise TaskError("pass the job id (`flagmega opt job cancel <job-id>` or `--job-id <job-id>`)")
        if args.job_id and args.job_id_pos and args.job_id != args.job_id_pos:
            raise TaskError("the positional job id and --job-id disagree")
        report = jobs.cancel(root, target_id, reason=args.reason)
        return (
            {"job": target_id, "status": report["status"], "error": report["error"]},
            [f"job {target_id}: cancelled — {report['error']}"],
        )

    raise TaskError(f"unknown job command {args.job_command!r}")


def _cmd_finish(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    root = _root(args)
    state = state_mod.apply_event(root, {"type": "finish", "reason": args.reason})
    return {"phase": state["phase"], "stop_reason": state["stop_reason"], "stop_kind": state["stop_kind"]}, [
        f"run stopped by the user: {args.reason}",
        "next: `flagmega opt report --file <path>`",
    ]


def _cmd_report(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    root = _root(args)
    path = Path(args.file)
    if not path.is_file():
        raise TaskError(f"report {path} does not exist")
    resolved_path = path.expanduser().resolve()
    resolved = str(resolved_path)
    text = resolved_path.read_text(encoding="utf-8")
    referenced = sorted(set(figures_mod._REPORT_FIGURE_LINK.findall(text)))
    if referenced:
        preview = figures_mod.collect(root)
        available = {item["name"] for item in preview["figures"]}
        missing_refs = [name for name in referenced if name not in available]
        if missing_refs:
            raise FigureError(
                f"report embeds figures/{', figures/'.join(missing_refs)}.svg, "
                f"which the current run state does not derive (available: {', '.join(sorted(available)) or 'none'})"
            )
    digest = _sha256_file(resolved_path)
    state = state_mod.apply_event(
        root,
        {"type": "record_report", "path": resolved, "sha256": digest},
    )
    figures = figures_mod.collect(root)
    bundle_dir = resolved_path.parent / figures_mod.FIGURES_DIR
    published: dict[str, Any] | None = None
    if (bundle_dir.is_dir() or referenced) and bundle_dir.resolve() != figures_mod.figures_dir(root).resolve():
        published = figures_mod.publish(root, bundle_dir, clean=True)
    problems = figures_mod.verify_report_figures(resolved_path)
    if problems:
        raise FigureError("; ".join(problems))
    verdict = state["report"]["verdict"]
    lines = [
        f"report {resolved}",
        f"sha256: {digest}",
        f"verdict: {verdict}",
        f"figures: {figures['dashboard']} (state revision {figures['revision']})",
    ]
    figures_payload: dict[str, Any] = {
        "dashboard": figures["dashboard"],
        "revision": figures["revision"],
    }
    if published is not None:
        figures_payload["published"] = published["output"]
        figures_payload["snapshot"] = published["snapshot"]
        lines.append(f"published figures: {published['output']} (pinned {Path(published['snapshot']).name})")
    return (
        {
            "path": resolved,
            "sha256": digest,
            "verdict": verdict,
            "figures": figures_payload,
        },
        lines,
    )


def _cmd_figures(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    if args.figures_command == "collect":
        root = _root(args)
        report = figures_mod.collect(root)
        lines = [
            f"figures under {figures_mod.figures_dir(root)} (state revision {report['revision']})"
        ]
        lines += [f"  {item['name']}: {item['svg']}" for item in report["figures"]]
        if not report["figures"]:
            lines.append("  no figure yet: record a verified baseline first")
        lines.append(f"dashboard: {report['dashboard']}")
        return report, lines
    if args.figures_command == "render":
        target = figures_mod.render_source(args.source, args.output)
        return {"source": args.source, "svg": str(target)}, [f"rendered {target}"]
    if args.figures_command == "publish":
        root = _root(args)
        report = figures_mod.publish(root, args.output, clean=args.clean)
        lines = [f"published {len(report['figures'])} figure(s) to {report['output']}"]
        lines += [f"  {name}" for name in report["figures"]]
        lines.append(f"pinned state: {report['snapshot']}")
        if report.get("removed"):
            lines.append(f"removed {len(report['removed'])} stale file(s)")
        return report, lines
    raise TaskError(f"unknown figures command {args.figures_command!r}")


def _cmd_artifact(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    if args.artifact_command == "publish":
        root = _root(args)
        report = artifacts_mod.publish(
            root,
            artifact=args.artifact,
            output=args.output,
            subdir=args.subdir,
            stage_checkpoints=args.stage_checkpoints,
            clean=args.clean,
            supersedes_artifact_sha256=args.supersedes_artifact_sha256,
        )
        lines = [
            f"published {len(report['files'])} reviewable file(s) to {report['output']} "
            f"(entry {report['entry']}, artifact {report['artifact_sha256'][:12]})"
        ]
        lines += [f"  {rel}" for rel in report["files"]]
        return report, lines
    raise TaskError(f"unknown artifact command {args.artifact_command!r}")


def _evidence_refusal(action: str, error: EvidenceMissing) -> tuple[dict[str, Any], list[str]]:
    """A dry run that the evidence gate refuses, with the whole requirement list."""

    lines = [f"refused: {error.boundary} needs evidence the run has not recorded"]
    for item in error.requirements:
        line = f"  {item.subject}: {item.detail}"
        if item.gap:
            line += f" ({item.gap})"
        lines.append(line)
        lines.append(f"    remedy: {item.remedy}")
    return (
        {
            "action": action,
            "accepted": False,
            "boundary": error.boundary,
            "missing": [item.subject for item in error.requirements],
            "requirements": [item.to_data() for item in error.requirements],
        },
        lines,
    )


def _cmd_check(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    root = _root(args)
    state = _current_state(root)
    payload = _json_arg(args.payload, "--payload") or {}
    action = args.action

    if action == "decide":
        try:
            decision = _decision(state)
        except EvidenceMissing as error:
            return _evidence_refusal(action, error)
        return (
            {
                "action": "decide",
                "accepted": True,
                "outcome": decision["outcome"],
                "rationale": decision["rationale"],
            },
            [f"accepted: decide -> {decision['outcome']}", str(decision["rationale"])],
        )

    if action == "gate":
        stage = payload.get("stage")
        if not isinstance(stage, str):
            raise TaskError('check --action gate needs {"stage": "s0"} in --payload')
        result = gates.evaluate(state, stage)
        accepted = bool(result["pass"])
        return (
            {"action": "gate", "accepted": accepted, "gate": result},
            [f"{'accepted' if accepted else 'refused'}: {result['summary']}"],
        )

    kind = _CHECK_EVENTS.get(action)
    if kind is None:
        raise TaskError(f"unknown action {action!r}")
    try:
        state_mod.transition(state, {**payload, "type": kind})
    except EvidenceMissing as error:
        return _evidence_refusal(action, error)
    return {"action": action, "accepted": True, "missing": [], "requirements": []}, [
        f"accepted: {action}"
    ]


_HANDLERS: dict[str, Callable[[argparse.Namespace], tuple[dict[str, Any], list[str]]]] = {
    "init": _cmd_init,
    "worktree": _cmd_worktree,
    "start": _cmd_start,
    "brief": _cmd_brief,
    "status": _cmd_status,
    "scale": _cmd_scale,
    "dispatch": _cmd_dispatch,
    "wait": _cmd_wait,
    "devices": _cmd_devices,
    "measure": _cmd_measure,
    "profile": _cmd_profile,
    "kernel": _cmd_kernel,
    "analyze": _cmd_analyze,
    "plan": _cmd_plan,
    "loop": _cmd_loop,
    "gate": _cmd_gate,
    "decide": _cmd_decide,
    "block": _cmd_block,
    "unblock": _cmd_unblock,
    "waive": _cmd_waive,
    "verify-measurement": _cmd_verify,
    "job": _cmd_job,
    "finish": _cmd_finish,
    "report": _cmd_report,
    "check": _cmd_check,
    "figures": _cmd_figures,
    "artifact": _cmd_artifact,
    "schema": workflow.run_schema,
    "validate": workflow.run_validate,
    "context-pack": workflow.run_context,
    "eval": workflow.run_evaluation,
}

#: Commands that change the run and so end with the brief's next action,
#: unless they already print a command-specific one.
_NEXT_AFTER = frozenset(
    {
        "measure",
        "profile",
        "kernel",
        "analyze",
        "plan",
        "loop",
        "waive",
        "verify-measurement",
        "job",
        "wait",
        "artifact",
    }
)


def _has_next(lines: list[str]) -> bool:
    return any(line.startswith("next: ") or "; next: " in line for line in lines)


def run(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    handler = _HANDLERS.get(args.opt_command)
    if handler is None:
        raise TaskError(f"unknown command {args.opt_command!r}")
    subcommand = getattr(args, f"{args.opt_command}_command", None)
    if os.environ.get("FLAGMEGA_JOB_ID", "").strip() and not hook.worker_command_allowed(
        args.opt_command, subcommand
    ):
        if args.opt_command == "init":
            work = _init_root(args)
        elif (args.opt_command, subcommand) == ("figures", "render") and not args.work_dir:
            # A standalone bundle has no work directory. Ignore the shell's run and project pointer.
            source = Path(args.source).expanduser().resolve()
            work = next((parent for parent in source.parents if hook._has_task(parent)), None)
        else:
            try:
                work = _root(args)
            except TaskError:
                work = Path.cwd() if args.opt_command == "brief" else None
        if work is not None:
            worker_job = hook.active_worker_job(work) or hook.active_worker_job(work, state_mod.load_state(work))
            if worker_job:
                raise JobError(hook.worker_command_error(args.opt_command, worker_job))
    data, lines = handler(args)
    if args.opt_command in _NEXT_AFTER and subcommand != "summary" and not _has_next(lines):
        state = state_mod.load_state(_root(args))
        if state is not None:
            action = brief_mod.next_action(state)
            lines = [*lines, "next: " + action]
            data = {**data, "next": action}
    return data, lines


def main(args: argparse.Namespace) -> int:
    try:
        data, lines = run(args)
    except OptimizeError as error:
        if getattr(args, "json_output", False):
            print(
                json.dumps(
                    {"schema": OPT_CLI_SCHEMA, "ok": False, "error": error.to_data()},
                    indent=2,
                    sort_keys=True,
                )
            )
        else:
            print(f"flagmega opt: {error.code}: {error}", file=sys.stderr)
        return exit_code(error)

    _emit(args, data, lines)
    if args.opt_command == "eval":
        return data["exit_code"]
    if data.get("pass") is False or data.get("accepted") is False:
        return 1
    return 0
