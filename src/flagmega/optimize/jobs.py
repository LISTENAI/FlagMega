# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Detached job execution for the optimization workflow.

The orchestrator never blocks inside a model turn.  A dispatch starts a
detached worker (``python -m flagmega.optimize.jobs exec-job``) that leases its
cards, runs the real command in its own process group, writes ``done.json``,
and records the ``job_finished`` event.  ``wait`` is the one blocking call a
model may make; it also notices workers that died without a result.
By default, a dispatched Codex job is unsandboxed and runs with the worker's access.
"""

from __future__ import annotations

import argparse
import contextlib
import errno

try:
    import fcntl
except ImportError:
    fcntl = None
import json
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any

import flagmega
from flagmega.optimize import clock, hook, resources
from flagmega.optimize import state as state_mod
from flagmega.optimize import task as task_mod
from flagmega.optimize.errors import JobError, OptimizeError, ResourceError, StateError, TaskError

JOB_SCHEMA = "flagmega.optimize.job/v1"
DONE_SCHEMA = "flagmega.optimize.job.done/v1"
JOBS_DIR = "jobs"
ACTIONS = ("codex", "command")
DEFAULT_MODEL = "gpt-6.2-sol"
DEFAULT_EFFORT = "high"
DEFAULT_SANDBOX = "danger-full-access"
LEASE_WAIT_SECONDS = 900.0
KILL_GRACE_SECONDS = 5.0
UNLAUNCHED_GRACE_SECONDS = 60.0

_JOB_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_CODEX_THREAD_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")
_TERMINAL = ("succeeded", "failed", "cancelled")


# ---------------------------------------------------------------------------
# layout

def jobs_root(work_dir: str | Path) -> Path:
    return task_mod.optimize_dir(work_dir) / JOBS_DIR


def local_cache_dir(work_dir: str | Path) -> Path:
    return Path(work_dir).resolve() / hook.LOCAL_DIR_NAME / "cache"


def job_dir(work_dir: str | Path, job_id: str) -> Path:
    return jobs_root(work_dir) / job_id


def valid_job_id(job_id: str) -> bool:
    return bool(_JOB_ID.fullmatch(job_id))


def done_path(work_dir: str | Path, job_id: str) -> Path:
    return job_dir(work_dir, job_id) / "done.json"


def pid_path(work_dir: str | Path, job_id: str) -> Path:
    return job_dir(work_dir, job_id) / "pid"


def child_pid_path(work_dir: str | Path, job_id: str) -> Path:
    return job_dir(work_dir, job_id) / "child.pid"


def new_job_id() -> str:
    return f"j{int(time.time())}-{secrets.token_hex(2)}"


def codex_binary() -> str:
    return os.environ.get("FLAGMEGA_CODEX_BIN") or "codex"


def _write_json(path: Path, document: Mapping[str, Any]) -> None:
    task_mod.atomic_write_text(
        path, json.dumps(dict(document), indent=2, sort_keys=True) + "\n"
    )


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return document if isinstance(document, dict) else None


def log_records(path: Path) -> Iterator[tuple[str, dict[str, Any] | None]]:
    """Read JSONL events and plain lines without retaining an unbounded line."""

    try:
        stream = path.open(encoding="utf-8", errors="replace")
    except OSError:
        return
    with stream:
        limit = 256 * 1024
        while line := stream.readline(limit):
            if len(line) == limit and not line.endswith("\n"):
                while rest := stream.readline(limit):
                    if rest.endswith("\n"):
                        break
                yield line[:399] + "…", None
                continue
            line = line.strip()
            if line:
                try:
                    value = json.loads(line) if line.startswith("{") else None
                except (ValueError, RecursionError):
                    value = None
                yield line, value if isinstance(value, dict) else None


def _thread_from_event(event: Mapping[str, Any]) -> str | None:
    value = event.get("thread_id")
    return value if (
        event.get("type") == "thread.started" and isinstance(value, str) and _CODEX_THREAD_ID.fullmatch(value)
    ) else None


def codex_thread_id(directory: Path, done: Mapping[str, Any]) -> str | None:
    value = done.get("codex_thread_id")
    if isinstance(value, str) and _CODEX_THREAD_ID.fullmatch(value):
        return value
    return next((thread for _, event in log_records(directory / "log.txt")
                 if event and (thread := _thread_from_event(event))), None)


def _pin_codex_thread(directory: Path, done: dict[str, Any]) -> None:
    if done.get("action") == "codex" and (thread := codex_thread_id(directory, done)):
        done["codex_thread_id"] = thread


def _resume_codex(work: Path, action: str, job_id: str) -> tuple[str, dict[str, Any]]:
    if action != "codex":
        raise TaskError("--resume-job requires a Codex job")
    if not valid_job_id(job_id):
        raise TaskError(f"invalid previous job id {job_id!r}")
    directory = job_dir(work, job_id)
    command = _read_json(directory / "command.json")
    if not command or command.get("action") != "codex":
        raise TaskError(f"previous job {job_id!r} is not a recorded Codex job")
    thread = codex_thread_id(directory, _read_json(directory / "done.json") or {})
    if not thread:
        raise TaskError(f"previous Codex job {job_id!r} has no recorded thread_id")
    return thread, command


def _codex_argv(codex, root, directory, model, effort, sandbox, thread):
    config = ["-m", model, "-c", f"model_reasoning_effort={effort}"]
    output = ["--json", "-o", str(directory / "last.md")]
    if thread:
        # Resume reads the working directory from the worker, and takes sandbox
        # settings as config overrides rather than exec's fresh-session flags.
        config += ["-c", f"sandbox_mode={json.dumps(sandbox)}"]
        if sandbox == "workspace-write":
            config += ["-c", f"sandbox_workspace_write.writable_roots={json.dumps([str(directory)])}"]
        return [codex, "exec", "resume", thread, *config, *output, "-"]
    return [codex, "exec", "-C", str(root), *config, "-s", sandbox, "--add-dir", str(directory), *output]


def _read_int(path: Path) -> int | None:
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


@contextlib.contextmanager
def _file_lock(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        if fcntl is not None:
            fcntl.flock(handle, fcntl.LOCK_EX)
        yield


# ---------------------------------------------------------------------------
# process liveness

def _proc_stat(pid: int) -> tuple[str, int] | None:
    """``(state, start_ticks)`` from ``/proc/<pid>/stat``, or ``None`` when absent."""

    try:
        text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    except OSError:
        return None
    fields = text[text.rfind(")") + 2 :].split()
    try:
        return fields[0], int(fields[19])
    except (IndexError, ValueError):
        return None


def start_ticks(pid: int) -> int | None:
    stat = _proc_stat(pid)
    return stat[1] if stat else None


def _reap(pid: int) -> None:
    with contextlib.suppress(ChildProcessError, OSError):
        os.waitpid(pid, os.WNOHANG)


def alive(pid: int, ticks: int | None = None) -> bool:
    """True while ``pid`` runs; zombies and recycled pids count as dead."""

    if pid <= 0:
        return False
    stat = _proc_stat(pid)
    if stat is not None:
        state, started = stat
        if state in ("Z", "X"):
            _reap(pid)
            return False
        return ticks is None or started == ticks
    if Path("/proc/self/stat").exists():
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _kill_group(pgid: int, grace: float = KILL_GRACE_SECONDS) -> None:
    """Terminate a process group, escalating to SIGKILL after ``grace`` seconds."""

    try:
        os.killpg(pgid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        return
    deadline = time.monotonic() + grace
    while time.monotonic() < deadline:
        try:
            os.killpg(pgid, 0)
        except (ProcessLookupError, PermissionError):
            return
        time.sleep(0.05)
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pgid, signal.SIGKILL)


def session_pid() -> int:
    """The invoking terminal session, shared by its separate CLI invocations."""

    try:
        override = int(os.environ.get("FLAGMEGA_ORCHESTRATOR_PID", ""))
    except ValueError:
        override = 0
    parent = os.getppid()
    return override if override > 0 else parent if parent > 1 else os.getpid()


def leader_info(work_dir: str | Path) -> dict[str, Any]:
    lease = _read_json(jobs_root(work_dir) / ".leader.json") or {}
    pid, ticks = lease.get("pid"), lease.get("start")
    if type(pid) is int and (ticks is None or type(ticks) is int) and alive(pid, ticks):
        return {"pid": pid, "live": True, "self": pid == session_pid(), "updated_at": lease.get("updated_at")}
    return {"pid": None, "live": False, "self": False}


def claim_leader(work_dir: str | Path, *, force: bool = False) -> dict[str, Any]:
    path = jobs_root(work_dir) / ".leader.json"
    with _file_lock(path.with_suffix(".lock")):
        current = leader_info(work_dir)
        if current["live"] and not current["self"] and not force:
            return {**current, "claimed": False}
        pid = session_pid()
        _write_json(path, {"pid": pid, "start": start_ticks(pid), "updated_at": clock.utcnow()})
        return {**leader_info(work_dir), "claimed": True}


# ---------------------------------------------------------------------------
# prepare / launch

def prepare(
    work_dir: str | Path,
    *,
    action: str,
    label: str = "",
    prompt: str = "",
    prompt_file: str | Path | None = None,
    argv: Sequence[str] = (),
    worktree: str | Path | None = None,
    model: str | None = None,
    effort: str | None = None,
    sandbox: str | None = None,
    gpus: Sequence[Any] = (),
    gpu_count: int = 0,
    gpu_model: str = "",
    timeout: float | None = None,
    codex: str | None = None,
    job_id: str | None = None,
    resume_job: str | None = None,
) -> str:
    """Validate, create the job directory, record the job, and return its id."""

    if action not in ACTIONS:
        raise TaskError(f"unknown job action {action!r}; use one of {', '.join(ACTIONS)}")
    work = Path(work_dir).resolve()
    thread, previous = _resume_codex(work, action, resume_job) if resume_job is not None else (None, {})
    worktree = worktree or previous.get("worktree")
    model = model or previous.get("model") or DEFAULT_MODEL
    effort = effort or previous.get("effort") or DEFAULT_EFFORT
    root = Path(worktree).expanduser().resolve() if worktree else work
    if not root.is_dir():
        raise TaskError(f"worktree {root} is not a directory")
    identifier = job_id or new_job_id()
    if not valid_job_id(identifier):
        raise TaskError(f"job id {identifier!r} must match {_JOB_ID.pattern}")
    if gpus and gpu_count:
        raise TaskError("pass explicit GPUs or a GPU count, not both")
    if gpu_count < 0:
        raise TaskError("the GPU count must be >= 0")

    text = str(prompt or "")
    if prompt_file is not None:
        source = Path(prompt_file)
        if not source.is_file():
            raise TaskError(f"prompt file {source} does not exist")
        text = source.read_text(encoding="utf-8")
    if action == "codex" and not text.strip():
        raise TaskError("a codex job needs a prompt (--prompt or --prompt-file)")
    if action == "command" and not argv:
        raise TaskError("a command job needs its argv after `--`")

    # Reserve the job slot under the state lock before touching the disk, so a
    # refused job leaves nothing behind and concurrent dispatches cannot exceed
    # ``max_parallel_jobs``.
    with state_mod._locked(work):
        directory = job_dir(work, identifier)
        if directory.exists():
            raise TaskError(f"job {identifier!r} already exists at {directory}")
        state_mod._apply_event_locked(
            work,
            {
                "type": "record_job",
                "job_id": identifier,
                "action": action,
                "label": label,
                "job_file": str(directory),
                "log": str(directory / "log.txt"),
                "worktree": str(root),
            },
            clock.utcnow(),
        )
    directory.mkdir(parents=True, exist_ok=True)
    text_path = directory / "prompt.md"
    text_path.write_text(text, encoding="utf-8")

    if sandbox is None:
        sandbox = DEFAULT_SANDBOX
        if action == "codex":
            sandbox = os.environ.get("FLAGMEGA_CODEX_SANDBOX") or sandbox
    command: list[str] = [str(part) for part in argv]
    if action == "codex":
        command = _codex_argv(codex or codex_binary(), root, directory, model, effort, sandbox, thread)

    document = {
        "schema": JOB_SCHEMA,
        "job_id": identifier,
        "action": action,
        "label": label,
        "argv": command,
        "prompt": str(text_path),
        "worktree": str(root),
        "model": model,
        "effort": effort,
        "sandbox": sandbox,
        "gpus": [resources.as_device(gpu) for gpu in gpus],
        "gpu_count": int(gpu_count),
        "gpu_model": gpu_model,
        "timeout": timeout,
        "created_at": clock.utcnow(),
    }
    if resume_job is not None:
        document["resume_job"] = resume_job
    _write_json(directory / "command.json", document)
    return identifier


def worker_environment(worktree: str | Path | None = None) -> dict[str, str]:
    """Prefer the job checkout's FlagMega package and retain the caller's import paths."""

    environment = os.environ.copy()
    package_root = str(Path(flagmega.__file__).resolve().parents[1])
    entries = []
    if worktree:
        directory = Path(worktree).expanduser().resolve()
        for candidate in (directory, *directory.parents):
            for root in (candidate / "src", candidate):
                if (root / "flagmega" / "__init__.py").is_file():
                    entries.append(str(root))
                    break
            if entries:
                break
    if package_root not in entries:
        entries.append(package_root)
    for item in environment.get("PYTHONPATH", "").split(os.pathsep):
        if item:
            absolute = os.path.abspath(item)
            if absolute not in entries:
                entries.append(absolute)
    environment["PYTHONPATH"] = os.pathsep.join(entries)
    return environment


def _git(directory: Path, *args: str) -> bytes:
    result = subprocess.run(
        ["git", "--literal-pathspecs", *args], cwd=directory, capture_output=True, check=False,
    )
    if result.returncode:
        detail = result.stderr.decode(errors="replace").strip()
        raise TaskError(f"git {' '.join(args)} in {directory}: {detail}")
    return result.stdout


def _git_path(directory: Path, option: str) -> Path:
    return directory / os.fsdecode(_git(directory, "rev-parse", option).rstrip(b"\n"))


def _dirty_files(repo: Path) -> tuple[list[Path], list[Path]]:
    changed = _git(
        repo, "diff", "--name-only", "--no-renames", "-z", "HEAD", "--", "src", "tests"
    )
    untracked = _git(
        repo, "ls-files", "--others", "--exclude-standard", "-z", "--", "src", "tests"
    )
    changed_paths = {repo / os.fsdecode(path) for path in changed.split(b"\0") if path}
    untracked_paths = {repo / os.fsdecode(path) for path in untracked.split(b"\0") if path}
    present = sorted(
        path for path in changed_paths | untracked_paths
        if path.parent.resolve() == path.parent and (path.is_symlink() or path.is_file())
    )
    deleted = sorted(
        path for path in changed_paths if not path.exists() and not path.is_symlink()
    )
    return present, deleted


def _share_worktree_leaf(slot: Path, work: Path, relative: Path, name: str) -> None:
    link = slot / relative / name
    target = work / name
    if link.is_symlink() and link.readlink() == target:
        if name == "prompts.json" and not target.exists():
            link.unlink()
        return
    if name == "prompts.json" and not target.exists():
        return
    if link.exists() or link.is_symlink():
        # A fresh checkout can have tracked examples here. Keep any local edits.
        if _git(slot, "status", "--porcelain", "--untracked-files=all", "--ignored", "--",
                str(relative / name)):
            raise TaskError(f"cannot share {target}: {link} has local changes")
        if link.is_dir() and not link.is_symlink():
            shutil.rmtree(link)
        else:
            link.unlink()
    link.symlink_to(target, target_is_directory=name != "prompts.json")


def prepare_worktrees(
    work_dir: str | Path, slots: int, *, sync_dirty: bool = False,
) -> list[dict[str, str]]:
    """Prepare detached checkouts and return the working directory for each slot."""

    if slots < 1:
        raise TaskError("--slots must be at least 1")
    work = Path(work_dir).resolve()
    prepared = []
    try:
        repo = _git_path(work, "--show-toplevel")
        relative = work.relative_to(repo)
        common_dir = _git_path(repo, "--git-common-dir").resolve()
        dirty, deleted = _dirty_files(repo) if sync_dirty else ([], [])
        task_mod.ignore_local_dir(work)
        root = work / hook.LOCAL_DIR_NAME / "worktrees"
        root.mkdir(parents=True, exist_ok=True)
        for name in ("artifacts", "figures"):
            (work / name).mkdir(exist_ok=True)
        _prepare_worker_checkout(slots, root, repo, common_dir, relative, sync_dirty, work, deleted, dirty, prepared)
    except (OSError, ValueError) as error:
        raise TaskError(f"{work}: cannot prepare worktrees: {error}") from error
    return prepared


def _prepare_worker_checkout(slots, root, repo, common_dir, relative, sync_dirty, work, deleted, dirty, prepared):
    for index in range(slots):
        slot = root / f"slot-{index}"
        if not slot.exists() and not slot.is_symlink():
            _git(repo, "worktree", "prune")
            _git(repo, "worktree", "add", "--detach", str(slot), "HEAD")
        elif (slot.is_symlink() or not (slot / ".git").is_file()
              or _git_path(slot, "--git-common-dir").resolve() != common_dir):
            raise TaskError(f"{slot} is not a worktree of {repo}")
        slot_work = slot / relative
        if slot_work.resolve() != slot_work:
            raise TaskError(f"{slot_work} must be a real directory")
        slot_work.mkdir(parents=True, exist_ok=True)
        if sync_dirty:
            tracked_roots = _git(
                slot, "ls-tree", "--name-only", "HEAD", "--", "src", "tests"
            )
            if tracked_roots:
                paths = [os.fsdecode(path) for path in tracked_roots.splitlines()]
                _git(slot, "checkout", "-f", "-q", "HEAD", "--", *paths)
            _git(slot, "clean", "-fdq", "--", "src", "tests")
        for name in (hook.LOCAL_DIR_NAME, "artifacts", "figures", "prompts.json"):
            _share_worktree_leaf(slot, work, relative, name)
        for source in deleted:
            relative_source = source.relative_to(repo)
            target = slot / relative_source
            if target.is_dir() and not target.is_symlink():
                shutil.rmtree(target)
            else:
                target.unlink(missing_ok=True)
            parent = target.parent
            tree_root = slot / relative_source.parts[0]
            while parent != tree_root and parent != slot:
                try:
                    parent.rmdir()
                except OSError:
                    break
                parent = parent.parent
        for source in dirty:
            target = slot / source.relative_to(repo)
            if target.is_dir() and not target.is_symlink():
                shutil.rmtree(target)
            parent = target.parent
            while parent != slot and (parent.exists() or parent.is_symlink()):
                if parent.is_symlink() or not parent.is_dir():
                    parent.unlink()
                parent = parent.parent
            target.parent.mkdir(parents=True, exist_ok=True)
            if source.is_symlink() or target.is_symlink():
                target.unlink(missing_ok=True)
            if source.is_symlink():
                target.symlink_to(source.readlink())
            else:
                shutil.copy2(source, target)
        prepared.append({"worktree": str(slot), "work_dir": str(slot_work)})


def launch(work_dir: str | Path, job_id: str) -> int:
    """Start the detached worker for a prepared job and return its pid.

    A launch failure is recorded as a failed job, so a job is never left
    ``running`` without a process behind it.
    """

    work = Path(work_dir).resolve()
    directory = job_dir(work, job_id)
    if _read_json(directory / "command.json") is None:
        raise JobError(f"job {job_id!r} has no command.json")
    with _file_lock(directory / ".lifecycle.lock"):
        if (done := read_done(work, job_id)) is not None and done["status"] == "cancelled":
            raise StateError(f"job {job_id!r} already ended as cancelled")
        return _launch_worker(work, job_id, directory)


def _launch_worker(work: Path, job_id: str, directory: Path) -> int:
    try:
        with (directory / "log.txt").open("ab") as log:
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "flagmega.optimize.jobs",
                    "exec-job",
                    "--work-dir",
                    str(work),
                    "--job-id",
                    job_id,
                ],
                cwd=str(work),
                env=worker_environment(),
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                close_fds=True,
            )
    except OSError as error:
        _ingest(
            work,
            job_id,
            {"status": "failed", "error": f"cannot launch the worker: {error}"},
        )
        raise JobError(f"cannot launch job {job_id!r}: {error}") from error
    pid_path(work, job_id).write_text(f"{process.pid}\n", encoding="utf-8")
    # The worker may already have finished and recorded the job.
    with suppress(OptimizeError):
        state_mod.apply_event(
            work,
            {
                "type": "job_launched",
                "job_id": job_id,
                "pid": process.pid,
                "start_ticks": start_ticks(process.pid),
            },
        )
    return process.pid


def spawn(work_dir: str | Path, **kwargs: Any) -> str:
    """Prepare and launch a job; return its id."""

    job_id = prepare(work_dir, **kwargs)
    launch(work_dir, job_id)
    return job_id


def task_device(work_dir: str | Path) -> Mapping[str, Any]:
    """Return the device from the frozen task or its state snapshot."""
    state = state_mod.load_state(work_dir)
    device = ((state or {}).get("policy") or {}).get("device") or {}
    if not device:
        try:
            device = task_mod.load_frozen(work_dir).get("device") or {}
        except TaskError:
            device = {}
    return device


def dispatch(work_dir: str | Path, spec: Mapping[str, Any], *, resume_job: str | None = None) -> dict[str, Any]:
    """Prepare and launch a job from a mapping; return its recorded job."""

    action = str(spec.get("kind") or spec.get("action") or "codex")
    if action not in ACTIONS:
        raise TaskError(f"unknown job kind {action!r}; use one of {', '.join(ACTIONS)}")

    task_hardware = task_device(work_dir)
    model = str(task_hardware.get("model") or "")
    vendor = task_hardware.get("vendor")
    selection = spec.get("gpu")
    count = int(spec.get("gpus") or 0)
    explicit: list[dict[str, Any]] = []
    gpu_count = 0
    if selection == "auto":
        gpu_count = max(count, 1)
        # Fail fast when the host can never satisfy the request; the worker
        # still waits for the cards to become free.
        detected = resources.detect_devices(vendor=vendor)
        matching = [device for device in detected if resources.matches_model(device, model)]
        if not matching:
            raise ResourceError(f"no detected GPU matches the task device {model!r}")
        if gpu_count > len(matching):
            raise ResourceError(
                f"the job needs {gpu_count} GPU(s) but only {len(matching)} match {model!r}"
            )
    elif selection not in (None, ""):
        try:
            index = int(str(selection))
        except ValueError as error:
            raise TaskError(f"--gpu must be an index or 'auto', not {selection!r}") from error
        devices = {device["index"]: device for device in resources.detect_devices(vendor=vendor)}
        if index not in devices:
            raise ResourceError(f"GPU {index} is not present")
        if not resources.matches_model(devices[index], model):
            raise ResourceError(
                f"GPU {index} is a {devices[index]['name']!r}, not the task device {model!r}"
            )
        explicit = [resources.as_device(devices[index])]
    elif count:
        raise TaskError("--gpus needs --gpu auto")

    options: dict[str, Any] = {
        "action": action,
        "label": str(spec.get("label") or ""),
        "prompt": str(spec.get("prompt") or ""),
        "argv": [str(part) for part in (spec.get("argv") or [])],
        "worktree": spec.get("cwd") or spec.get("worktree"),
        "gpus": explicit,
        "gpu_count": gpu_count,
        "gpu_model": model,
        "timeout": spec.get("timeout_s"),
        "job_id": spec.get("id"),
        "resume_job": resume_job if resume_job is not None else spec.get("resume_job"),
    }
    if spec.get("model"):
        options["model"] = str(spec["model"])
    if spec.get("effort"):
        options["effort"] = str(spec["effort"])

    job_id = prepare(work_dir, **options)
    pid = launch(work_dir, job_id)
    state = state_mod.load_state(work_dir)
    record = dict((state or {}).get("jobs", {}).get(job_id) or {})
    record.setdefault("id", job_id)
    record["pid"] = pid
    record.setdefault("log", str(job_dir(work_dir, job_id) / "log.txt"))
    return record


# ---------------------------------------------------------------------------
# worker

def _wait_leases(document: Mapping[str, Any], job_id: str, *, vendor: str | None = None) -> list[resources.Lease]:
    """Lease the requested cards, waiting up to the job's lease budget."""

    timeout = document.get("timeout")
    budget = float(timeout) if timeout is not None else LEASE_WAIT_SECONDS
    deadline = time.monotonic() + max(budget, 0.0)
    explicit = [resources.as_device(item) for item in document.get("gpus") or []]
    count = int(document.get("gpu_count") or 0)
    model = str(document.get("gpu_model") or "")

    pool = [] if explicit else sorted(
        (device for device in resources.detect_devices(vendor=vendor)
         if resources.matches_model(device, model)),
        key=lambda device: device["index"],
    )
    while True:
        leases: list[resources.Lease] = []
        if explicit:
            for device in sorted(explicit, key=resources.lease_key):
                lease = resources.try_lease(device, job=job_id)
                if lease is None:
                    break
                leases.append(lease)
            if len(leases) == len(explicit):
                return leases
        else:
            for device in pool:
                if len(leases) == count:
                    break
                lease = resources.try_lease(device, job=job_id)
                if lease is not None:
                    leases.append(lease)
            if len(leases) == count:
                return leases
        for lease in leases:
            lease.release()
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            if explicit:
                busy = ", ".join(str(device["index"]) for device in explicit)
                raise ResourceError(f"GPU {busy} is busy")
            raise ResourceError(f"{count} free GPU(s) matching {model!r} are not available")
        time.sleep(min(0.2, remaining))


def _visible_devices(leases: Sequence[resources.Lease]) -> str:
    return ",".join(
        str(lease.device.get("uuid") or lease.index) for lease in leases
    )


_CACHE_COPY_PREFIX = ".flagmega-copy-"


def _link_cache_file(source: Path, target: Path) -> None:
    """Publish an immutable cache entry without replacing a concurrent writer's file."""

    if target.exists():
        return
    try:
        os.link(source, target)
    except FileExistsError:
        return
    except OSError as error:
        if error.errno != errno.EXDEV:
            raise
        # Copy onto the destination filesystem before publishing with a hardlink.
        with tempfile.TemporaryDirectory(prefix=_CACHE_COPY_PREFIX, dir=target.parent) as staging:
            copy = Path(staging) / target.name
            shutil.copy2(source, copy)
            with contextlib.suppress(FileExistsError):
                os.link(copy, target)


def _merge_triton_cache(source: Path, target: Path, *, completed_only: bool = False) -> None:
    if source == target:
        return
    target.mkdir(parents=True, exist_ok=True)
    for directory, subdirs, files in os.walk(source):
        parent = Path(directory)
        subdirs[:] = [
            name for name in subdirs
            if not name.startswith((".", "tmp")) and parent / name != target
        ]
        entries = [
            parent / name for name in files
            if not name.startswith((".", "tmp"))
            and not (parent / name).is_symlink() and (parent / name).is_file()
        ]
        if completed_only and not any(
            entry.match("__grp__*.json") or entry.suffix == ".so" for entry in entries
        ):
            continue
        destination = target / parent.relative_to(source)
        destination.mkdir(parents=True, exist_ok=True)
        # A concurrent reader can use a group as soon as it sees its marker.
        for entry in sorted(entries, key=lambda path: path.match("__grp__*.json")):
            _link_cache_file(entry, destination / entry.name)


def exec_job(work_dir: str | Path, job_id: str) -> dict[str, Any]:
    """Run one prepared job to completion and record the outcome."""

    work = Path(work_dir).resolve()
    directory = job_dir(work, job_id)
    lifecycle_lock = directory / ".lifecycle.lock"
    if (existing := read_done(work, job_id)) is not None and existing["status"] == "cancelled":
        _ingest(work, job_id, existing)
        return existing
    document = _read_json(directory / "command.json")
    if document is None:
        raise JobError(f"job {job_id!r} has no command.json")
    action = str(document.get("action") or "command")
    needs_gpu = bool(document.get("gpus")) or int(document.get("gpu_count") or 0) > 0

    started = clock.utcnow()
    status = "failed"
    exit_code: int | None = None
    error = ""
    leases: list[resources.Lease] = []
    devices: list[dict[str, Any]] = []
    stdout = (directory / "log.txt").open("ab")
    stdin: Any = subprocess.DEVNULL
    try:
        waited = 0.0
        if needs_gpu:
            started_wait = time.monotonic()
            vendor = task_device(work).get("vendor")
            leases = _wait_leases(document, job_id, vendor=vendor)
            waited = time.monotonic() - started_wait
            devices = [dict(lease.device) for lease in leases]
        environment, cwd, cache_paths = _prepare_job_environment(work, leases, document, job_id, directory)
        prompt = Path(str(document.get("prompt") or ""))
        if action == "codex" and prompt.is_file():
            stdin = prompt.open("rb")
        timeout = document.get("timeout")
        if timeout is not None:
            timeout = max(0.0, float(timeout) - waited)

        if cache_paths:
            _merge_triton_cache(*cache_paths)
        # The workload runs in its own process group and inherits the lease
        # descriptors, so the cards stay held while any of it is alive.
        with _file_lock(lifecycle_lock):
            existing = read_done(work, job_id)
            if existing is not None and existing["status"] == "cancelled":
                _ingest(work, job_id, existing)
                return existing
            child = subprocess.Popen(
                [str(part) for part in document["argv"]],
                cwd=cwd,
                env=environment,
                stdin=stdin,
                stdout=stdout,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                pass_fds=tuple(lease.fileno() for lease in leases),
            )
            pid_file = child_pid_path(work, job_id)
            pid_file.with_suffix(".start").write_text(f"{start_ticks(child.pid)}\n", encoding="utf-8")
            pid_file.write_text(f"{child.pid}\n", encoding="utf-8")
        try:
            exit_code = child.wait(timeout=timeout)
            status = "succeeded" if exit_code == 0 else "failed"
            if exit_code != 0:
                error = f"exit code {exit_code}"
        except subprocess.TimeoutExpired:
            _kill_group(child.pid)
            child.wait()
            exit_code = None
            status = "failed"
            error = f"timed out after {document.get('timeout')}s"
        finally:
            # Whatever the workload left in its group must not outlive the lease.
            _kill_group(child.pid, grace=1.0)
        if cache_paths:
            seed_path, triton_path = cache_paths
            try:
                _merge_triton_cache(triton_path, seed_path, completed_only=exit_code != 0)
            except OSError as exception:
                stdout.write(f"cannot harvest the Triton cache: {exception}\n".encode())
    except ResourceError as exception:
        status = "failed"
        error = str(exception)
    except OSError as exception:
        status = "failed"
        error = f"cannot start the job: {exception}"
    finally:
        if stdin is not subprocess.DEVNULL:
            stdin.close()
        stdout.close()
        for lease in leases:
            lease.release()

    result_path = directory / "result.json"
    status, error, result_ok = _read_completed_job_result(result_path, action, status, error)

    last_message = ""
    last_path = directory / "last.md"
    if last_path.is_file():
        last_message = last_path.read_text(encoding="utf-8", errors="replace")[-4000:]

    done = {
        "schema": DONE_SCHEMA,
        "job_id": job_id,
        "action": action,
        "status": status,
        "exit_code": exit_code,
        "error": error,
        "result": str(result_path) if result_ok else "",
        "result_ok": result_ok,
        "last_message": last_message,
        "gpus": devices,
        "started_at": started,
        "finished_at": clock.utcnow(),
    }
    return _commit_job_done_record(lifecycle_lock, work, job_id, done)


def _commit_job_done_record(lifecycle_lock, work, job_id, done):
    with _file_lock(lifecycle_lock):
        existing = read_done(work, job_id)
        if existing is not None and existing["status"] == "cancelled":
            _ingest(work, job_id, existing)
            return existing
        _pin_codex_thread(job_dir(work, job_id), done)
        _write_json(done_path(work, job_id), done)
        if not _ingest(work, job_id, done):
            record = ((state_mod.load_state(work) or {}).get("jobs") or {}).get(job_id) or {}
            if record.get("status") == "running":
                done["state_error"] = "could not record job_finished"
                _write_json(done_path(work, job_id), done)
    return done


def _prepare_job_environment(work, leases, document, job_id, directory):
    environment = worker_environment(document.get("worktree"))
    environment["FLAGMEGA_JOB_ID"] = job_id
    environment["FLAGMEGA_JOB_DIR"] = str(directory)
    environment["FLAGMEGA_WORK_DIR"] = str(work)
    task_mod.ignore_local_dir(work)
    cache = local_cache_dir(work)
    for name in ("rdata-cache", "triton-seed", "integrity"):
        (cache / name).mkdir(parents=True, exist_ok=True)
    environment.setdefault("FLAGMEGA_OPT_CACHE_DIR", str(cache))
    environment.setdefault("FLAGMEGA_OPT_RDATA_CACHE_DIR", str(cache / "rdata-cache"))
    environment.setdefault("FLAGMEGA_OPT_TRITON_SEED_DIR", str(cache / "triton-seed"))
    environment.setdefault("TRITON_CACHE_DIR", str(directory / "triton-cache"))
    cwd = Path(document["worktree"])
    seed = environment["FLAGMEGA_OPT_TRITON_SEED_DIR"]
    triton = environment["TRITON_CACHE_DIR"]
    cache_paths = ((cwd / seed).resolve(), (cwd / triton).resolve()) if seed and triton else None
    if leases and any(lease.device.get("vendor") == "ascend" for lease in leases):
        if any(lease.device.get("vendor") != "ascend" for lease in leases):
            raise ResourceError("A job cannot combine Ascend and CUDA device leases.")
        environment.pop("CUDA_VISIBLE_DEVICES", None)
        environment["ASCEND_RT_VISIBLE_DEVICES"] = ",".join(str(lease.index) for lease in leases)
    elif leases:
        environment["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        environment["CUDA_VISIBLE_DEVICES"] = _visible_devices(leases)
    return environment, cwd, cache_paths


def _read_completed_job_result(result_path, action, status, error):
    result_ok = None
    if result_path.is_file():
        try:
            result = json.loads(result_path.read_text(encoding="utf-8"))
            if not isinstance(result, dict):
                raise ValueError("result.json must be a JSON object")
            reported = result.get("status")
            if action == "codex" and reported != "succeeded":
                raise ValueError(f"a codex result.json must report \"status\": \"succeeded\", not {reported!r}")
            if reported in ("failed", "cancelled") and status == "succeeded":
                status = "failed"
                error = f"the job reported {reported!r} in result.json"
            result_ok = True
        except (OSError, json.JSONDecodeError, ValueError) as exception:
            result_ok = False
            if status == "succeeded":
                status = "failed"
                error = f"invalid result.json: {exception}"
    elif action == "codex" and status == "succeeded":
        status = "failed"
        error = "the codex job did not write result.json"
    return status, error, result_ok


# ---------------------------------------------------------------------------
# waiting and recovery

def read_done(work_dir: str | Path, job_id: str) -> dict[str, Any] | None:
    document = _read_json(done_path(work_dir, job_id))
    if document is None or document.get("schema") != DONE_SCHEMA:
        return None
    if document.get("job_id") != job_id or document.get("status") not in _TERMINAL:
        return None
    return document


def _ingest(work_dir: str | Path, job_id: str, done: Mapping[str, Any]) -> bool:
    event: dict[str, Any] = {
        "type": "job_finished",
        "job_id": job_id,
        "status": str(done.get("status") or "failed"),
        "exit_code": done.get("exit_code"),
        "error": str(done.get("error") or ""),
        "result": str(done.get("result") or ""),
        "finished_at": str(done.get("finished_at") or clock.utcnow()),
    }
    if done.get("gpus"):
        event["gpus"] = [dict(item) for item in done["gpus"]]
    try:
        state_mod.apply_event(work_dir, event)
    except OptimizeError:
        return False
    return True


def _job_record(work: Path, job_id: str) -> Mapping[str, Any]:
    record = ((state_mod.load_state(work) or {}).get("jobs") or {}).get(job_id)
    if record is None:
        raise JobError(f"job {job_id!r} does not exist")
    if record.get("status") in _TERMINAL:
        raise StateError(f"job {job_id!r} already ended as {record['status']}")
    return record


def _workload_alive(pid: int, worker_pid: int, pid_file: Path) -> bool:
    ticks = _read_int(pid_file.with_suffix(".start"))
    if ticks is not None:
        return alive(pid, ticks)
    # Older workers only publish the pid. Confirm that it is still their child.
    try:
        status = Path(f"/proc/{pid}/status").read_text(encoding="utf-8")
    except OSError:
        return False
    return bool(re.search(rf"^PPid:\s+{worker_pid}$", status, re.MULTILINE)) and alive(pid)


def cancel(
    work_dir: str | Path,
    job_id: str,
    *,
    reason: str = "cancelled by orchestrator",
    grace: float = KILL_GRACE_SECONDS,
) -> dict[str, Any]:
    """Cancel a job and release the processes holding its GPU leases."""

    work = Path(work_dir).resolve()
    _job_record(work, job_id)
    with _file_lock(job_dir(work, job_id) / ".lifecycle.lock"):
        record = _job_record(work, job_id)
        done = read_done(work, job_id)
        if done is not None and done["status"] != "cancelled":
            _ingest(work, job_id, done)
            raise StateError(f"job {job_id!r} already ended as {done['status']}")

        pid = record.get("pid")
        worker_pid = pid if isinstance(pid, int) else _read_int(pid_path(work, job_id))
        ticks = record.get("start_ticks")
        ticks = ticks if isinstance(ticks, int) else None
        worker_alive = worker_pid is not None and alive(worker_pid, ticks)
        child_file = child_pid_path(work, job_id)
        child_pid = _read_int(child_file)
        if done is None:
            done = {
                "schema": DONE_SCHEMA,
                "job_id": job_id,
                "action": str(record.get("action") or "command"),
                "status": "cancelled",
                "exit_code": None,
                "error": str(reason or "cancelled by orchestrator"),
                "result": "",
                "result_ok": None,
                "gpus": record.get("gpus") or [],
                "started_at": str(record.get("started_at") or clock.utcnow()),
                "finished_at": clock.utcnow(),
            }
            _pin_codex_thread(job_dir(work, job_id), done)
            _write_json(done_path(work, job_id), done)

    if worker_alive and worker_pid is not None:
        if child_pid is not None and _workload_alive(child_pid, worker_pid, child_file):
            _kill_group(child_pid, grace=grace)
        deadline = time.monotonic() + min(grace, 2.0)
        while alive(worker_pid, ticks) and time.monotonic() < deadline:
            time.sleep(0.05)
        if alive(worker_pid, ticks):
            _kill_group(worker_pid, grace=1.0)
            deadline = time.monotonic() + 1.0
            while alive(worker_pid, ticks) and time.monotonic() < deadline:
                time.sleep(0.05)

    _ingest(work, job_id, done)
    final = (state_mod.load_state(work) or {}).get("jobs") or {}
    return _report(job_id, final[job_id])


def _worker_gone(work_dir: Path, job_id: str, record: Mapping[str, Any]) -> str | None:
    """Why a ``running`` job has no live worker, or ``None`` while it may still run."""

    pid = record.get("pid")
    ticks = record.get("start_ticks")
    if not isinstance(pid, int):
        pid = _read_int(pid_path(work_dir, job_id))
        ticks = None
    if pid is None:
        age = clock.hours_between(str(record.get("started_at") or ""), clock.utcnow()) * 3600.0
        if age > UNLAUNCHED_GRACE_SECONDS:
            return "the worker was never launched"
        return None
    if alive(pid, ticks if isinstance(ticks, int) else None):
        return None
    return "worker exited without recording a result"


def reconcile(work_dir: str | Path, ids: Sequence[str] | None = None) -> list[str]:
    """Bring ``running`` jobs in line with their workers; return the ids that ended.

    A ``done.json`` is ingested; a job whose worker died is failed and its
    orphaned workload group is killed so the lease is released.
    """

    work = Path(work_dir).resolve()
    state = state_mod.load_state(work)
    if state is None:
        return []
    wanted = set(ids) if ids is not None else None
    ended: list[str] = []
    for job_id, record in sorted((state.get("jobs") or {}).items()):
        if record.get("status") != "running":
            continue
        if wanted is not None and job_id not in wanted:
            continue
        done = read_done(work, job_id)
        if done is None:
            reason = _worker_gone(work, job_id, record)
            if reason is None:
                continue
            with _file_lock(job_dir(work, job_id) / ".lifecycle.lock"):
                # A worker or cancellation may have published in the meantime.
                done = read_done(work, job_id)
                if done is None:
                    child = _read_int(child_pid_path(work, job_id))
                    if child is not None:
                        _kill_group(child, grace=1.0)
                    done = {
                        "schema": DONE_SCHEMA,
                        "job_id": job_id,
                        "action": str(record.get("action") or "command"),
                        "status": "failed",
                        "exit_code": None,
                        "error": reason,
                        "finished_at": clock.utcnow(),
                    }
                    _pin_codex_thread(job_dir(work, job_id), done)
                    _write_json(done_path(work, job_id), done)
        if _ingest(work, job_id, done):
            ended.append(job_id)
    return ended


def _report(job_id: str, record: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "id": job_id,
        "status": str(record.get("status") or "failed"),
        "exit_code": record.get("exit_code"),
        "error": str(record.get("error") or ""),
        "result": str(record.get("result") or ""),
    }


def waiters_dir(work_dir: str | Path) -> Path:
    """Where a blocked ``wait`` leaves a marker, so the Stop hook knows someone is waiting."""

    return jobs_root(work_dir) / hook.WAITERS_DIR


@contextlib.contextmanager
def _waiting(work: Path, ids: Sequence[str]) -> Iterator[None]:
    marker = waiters_dir(work) / f"{os.getpid()}.{secrets.token_hex(4)}.json"
    marker.parent.mkdir(parents=True, exist_ok=True)
    document = {"pid": os.getpid(), "start": hook.process_start(os.getpid()), "jobs": list(ids)}
    marker.write_text(json.dumps(document) + "\n", encoding="utf-8")
    try:
        yield
    finally:
        marker.unlink(missing_ok=True)


def wait(
    work_dir: str | Path,
    ids: Sequence[str] | None = None,
    *,
    any_: bool = False,
    timeout: float | None = None,
    interval: float = 0.2,
    follow_state: bool = False,
    since_revision: int | None = None,
) -> dict[str, Any]:
    """Block until the requested jobs end (or the first one, with ``any_``).

    Returns ``{"timed_out": bool, "running": [id], "jobs": [record]}``.  A
    failed job is reported in ``jobs``. State observation includes the current
    revision, phase, stage, and whether the revision changed during the wait.
    """

    work = Path(work_dir).resolve()
    state = state_mod.load_state(work) or {}
    known = state.get("jobs") or {}
    observe = follow_state or since_revision is not None
    base_rev = int(since_revision if since_revision is not None else state.get("revision", 0)) if observe else 0
    followed_job = False

    def report(
        current: Mapping[str, Any], running: list[str], ended: list[str], *,
        timed_out: bool = False, state_changed: bool | None = None,
    ) -> dict[str, Any]:
        records = current.get("jobs") or {}
        result = {
            "timed_out": timed_out,
            "running": running,
            "jobs": [_report(job_id, records[job_id]) for job_id in ended],
        }
        if observe:
            revision = int(current.get("revision", 0))
            result.update(
                revision=revision, phase=current.get("phase"), stage=current.get("stage"),
                state_changed=(followed_job or revision > base_rev) if state_changed is None else state_changed,
            )
        return result

    if ids is None:
        requested = hook.running_jobs(state)
        if not requested and any_ and not observe:
            # A job may finish between `dispatch` and `wait`; report that
            # receipt instead of saying there was nothing to wait for.
            ended = [job_id for job_id, record in known.items() if record.get("status") in _TERMINAL]
            requested = (
                [max(ended, key=lambda job_id: str(known[job_id].get("finished_at") or ""))]
                if ended
                else []
            )
    else:
        requested = list(dict.fromkeys(ids))
    for job_id in requested:
        if job_id not in known:
            raise JobError(f"job {job_id!r} does not exist")

    idle = ids is None and not requested and observe
    if not requested and (
        not idle or state.get("phase") in ("DONE", "BLOCKED_USER") or int(state.get("revision", 0)) > base_rev
    ):
        return report(state, [], [])

    deadline = None if timeout is None else time.monotonic() + max(timeout, 0.0)
    with _waiting(work, requested):
        while True:
            reconcile(work, None if idle else requested)
            current = state_mod.load_state(work) or {}
            records = current.get("jobs") or {}
            if idle:
                revision = int(current.get("revision", 0))
                running = hook.running_jobs(current)
                if since_revision is not None and revision > base_rev:
                    return report(current, running, [])
                if follow_state and running:
                    requested = running
                    idle = False
                    followed_job = True
                elif revision > base_rev or current.get("phase") in ("DONE", "BLOCKED_USER"):
                    ended = [
                        job_id for job_id, record in sorted(records.items())
                        if record.get("status") in _TERMINAL
                        and (known.get(job_id) or {}).get("status") not in _TERMINAL
                    ]
                    return report(current, [], ended, state_changed=True)
                ended = []
            else:
                ended = [job_id for job_id in requested if records.get(job_id, {}).get("status") in _TERMINAL]
                running = [job_id for job_id in requested if job_id not in ended]
                if ended and (any_ or not running):
                    return report(current, running, ended)
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                return report(current, running, ended, timed_out=True, state_changed=False if idle else None)
            time.sleep(min(interval, remaining) if remaining is not None else interval)


# ---------------------------------------------------------------------------
# worker entry point

def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="flagmega.optimize.jobs")
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("exec-job")
    run.add_argument("--work-dir", required=True)
    run.add_argument("--job-id", required=True)
    args = parser.parse_args(argv)
    if args.command == "exec-job":
        exec_job(args.work_dir, args.job_id)
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
