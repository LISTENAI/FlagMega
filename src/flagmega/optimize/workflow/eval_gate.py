# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Run post-build checks in a reproducible order and report compact receipts."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any

from flagmega.analyze import collect_cubin_facts, run_cubin_analysis
from flagmega.errors import FlagMegaError
from flagmega.lint import evaluate_lint_gate, find_repo_root
from flagmega.optimize import generalization_gate, jobs
from flagmega.optimize.errors import TaskError
from flagmega.optimize.workflow.summary import clip

EVAL_GATES = ("verify", "lint", "generalization", "cubin", "numerics", "bench")
DEFAULT_GATES = EVAL_GATES[:3]
_JSON_LIMIT = 8 * 1024


def _tail(stdout: str, stderr: str) -> list[str]:
    return list(deque((clip(line) for chunk in (stdout, stderr) for line in chunk.splitlines() if line.strip()),
                      maxlen=20))


def _parse_stdout(stdout: str) -> Any:
    try:
        return json.loads(stdout)
    except (ValueError, RecursionError):
        return None


def _bounded_json(value: Any) -> Any:
    if value is None:
        return None
    if len(json.dumps(value, ensure_ascii=True)) <= _JSON_LIMIT:
        return value
    return {"truncated": True}


def _run_command(command: str | list[str], *, cwd: Path, runner: Callable, log_dir: Path | None, gate: str) -> dict:
    shell = isinstance(command, str)
    completed = runner(
        command, shell=shell, cwd=cwd, env=jobs.worker_environment(cwd), capture_output=True,
        check=False,
    )
    raw_stdout = _as_bytes(completed.stdout)
    raw_stderr = _as_bytes(completed.stderr)
    if log_dir is not None:
        (log_dir / f"{gate}.stdout.log").write_bytes(raw_stdout)
        (log_dir / f"{gate}.stderr.log").write_bytes(raw_stderr)
    stdout = raw_stdout.decode("utf-8", errors="replace")
    stderr = raw_stderr.decode("utf-8", errors="replace")
    parsed = _parse_stdout(stdout)
    structured_failure = isinstance(parsed, dict) and any(parsed.get(key) is False for key in ("ok", "pass"))
    ok = completed.returncode == 0 and not structured_failure
    if gate == "verify":
        # Verify emits a potentially large manifest. Keep its verdict and compact identity.
        ok = completed.returncode == 0 and isinstance(parsed, dict) and parsed.get("ok") is True
        output = _bounded_json({key: parsed[key] for key in ("ok", "error", "input_semantic_hash")
                                if isinstance(parsed, dict) and key in parsed})
        tail = [] if ok else _tail(stdout, stderr)
    else:
        output, tail = _bounded_json(parsed), _tail(stdout, stderr)
    return {"ok": ok, "exit_code": completed.returncode, "json": output, "tail": tail}


def _as_bytes(output: str | bytes | None) -> bytes:
    return output.encode("utf-8") if isinstance(output, str) else output or b""


def _shell_gate(command: str | None, gate: str, run: Callable) -> dict:
    if not command or not command.strip():
        return {"ok": False, "summary": f"{gate} requires --{gate}-cmd"}
    return run(command, gate=gate)


def _lint(root: Path) -> dict:
    receipt = evaluate_lint_gate(root)
    return {"ok": receipt["ok"], "summary": receipt["summary"], "findings": receipt["findings"][:8]}


def _generalization(root: Path) -> dict:
    receipt = generalization_gate.evaluate_generalization_gate(root)
    return {"ok": receipt["ok"], "summary": receipt["summary"]}


def _cubin(artifact: Path, cache_dir: Path | None) -> dict:
    if cache_dir is None:
        return {"ok": False, "summary": "cubin requires --cache-dir"}
    facts = collect_cubin_facts(cache_dir, artifact=artifact, verify_rdata_payload=False)
    document = run_cubin_analysis(facts)
    return {
        "ok": bool(facts.programs) and document.summary["by_severity"]["error"] == 0,
        "summary": f"{len(facts.programs)} matching program(s), {document.summary['total']} finding(s)",
        "target": facts.target, "findings": document.summary["by_rule"],
    }


def _run_gate(name: str, action: Callable[[], Mapping[str, Any]]) -> dict:
    start = time.monotonic()
    try:
        receipt = action()
    except (FlagMegaError, OSError, ValueError, subprocess.SubprocessError) as error:
        receipt = {"ok": False, "summary": clip(str(error))}
    return {"gate": name, "elapsed_s": time.monotonic() - start, **receipt}


def run_eval(
    artifact: str | Path, *, gates: Sequence[str] | str = DEFAULT_GATES, work_dir: str | Path | None = None,
    cache_dir: str | Path | None = None, numerics_cmd: str | None = None, bench_cmd: str | None = None,
    log_dir: str | Path | None = None, continue_on_error: bool = False, runner: Callable | None = None,
) -> dict[str, Any]:
    """Evaluate selected gates on an artifact and return their exit status and receipts."""

    selected = {gate.strip() for gate in (gates.split(",") if isinstance(gates, str) else gates)}
    if not selected or selected - set(EVAL_GATES):
        raise TaskError(f"--gates must select from {', '.join(EVAL_GATES)}")
    directory = Path(artifact).resolve()
    root = find_repo_root(Path(work_dir) if work_dir else None)
    cwd = Path(work_dir).resolve() if work_dir else Path.cwd()
    logs = Path(log_dir).resolve() if log_dir else None
    if logs is not None:
        try:
            logs.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            raise TaskError(f"cannot create evaluation log directory {logs}: {error}") from error
    command = partial(_run_command, cwd=cwd, runner=runner or subprocess.run, log_dir=logs)
    verify = [sys.executable, "-m", "flagmega", "artifact", "verify", str(directory), "--json"]
    actions = {
        "verify": partial(command, verify, gate="verify"), "lint": partial(_lint, root),
        "generalization": partial(_generalization, root),
        "cubin": partial(_cubin, directory, Path(cache_dir) if cache_dir else None),
        "numerics": partial(_shell_gate, numerics_cmd, "numerics", command),
        "bench": partial(_shell_gate, bench_cmd, "bench", command),
    }
    results = []
    pending = [name for name in EVAL_GATES if name in selected]
    code = 0
    for name in pending:
        receipt = _run_gate(name, actions[name])
        results.append(receipt)
        if not receipt.get("ok"):
            code = 50 if name == "verify" else code or 1
            if not continue_on_error:
                break
    return {
        "ok": code == 0, "exit_code": code, "artifact": str(directory), "gates": results,
        "skipped": pending[len(results):], "log_dir": str(logs) if logs is not None else None,
    }


def render_eval(report: Mapping[str, Any]) -> list[str]:
    lines = [f"Artifact evaluation for {report['artifact']}"]
    for gate in report["gates"]:
        status = "passed" if gate["ok"] else "failed"
        lines.append(f"- {gate['gate']} {status} ({gate['elapsed_s']:.3f}s)")
        if gate.get("summary"):
            lines.append("  " + " ".join(gate["summary"].split()))
        if gate.get("tail") and not gate["ok"]:
            lines.extend("  " + line for line in gate["tail"][-3:])
    if report["skipped"]:
        lines.append("Skipped " + ", ".join(report["skipped"]))
    return lines
