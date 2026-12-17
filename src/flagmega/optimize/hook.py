#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Claude Code hooks for the ``flagmega opt`` workflow.

The hooks keep a long-running orchestrator on the workflow: they re-inject the
brief at session start, after compaction, and on every prompt; they refuse
polling while jobs run, direct ``codex exec`` launches that bypass the job
table, hand edits of the run state, and direct file-tool edits of compiler or
kernel source; and they refuse to end a turn while jobs run with nothing
waiting on them.

This file is stdlib-only and is executed by path (``python3 hook.py guard``),
so a hook never pays for importing the compiler.  Every hook fails open: no
active task, an unreadable state, or an unexpected payload prints nothing and
exits 0.  Only a deliberate refusal exits 2, which Claude Code reports back to
the model with the reason on stderr.

    python3 hook.py context   # SessionStart / UserPromptSubmit
    python3 hook.py guard     # PreToolUse (Bash, Write, Edit, MultiEdit, NotebookEdit)
    python3 hook.py stop      # Stop
"""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

WORK_ENV = "FLAGMEGA_OPT_WORK_DIR"
PROJECT_ENV = "CLAUDE_PROJECT_DIR"
PYTHON_ENV = "FLAGMEGA_PYTHON"
LOCAL_DIR_NAME = ".local"
WORK_DIR_NAME = "optimize"
WAITERS_DIR = ".waiters"
POINTER_FILE = ".claude/flagmega-opt.json"
POINTER_SCHEMA = "flagmega.optimize-pointer/v1"
POINTER_MAX_BYTES = 64 * 1024
#: The snapshot schema the hook understands; hook.py stays stdlib-only and
#: cannot import the state machine.
STATE_SCHEMA = "flagmega.optimize.run/v2"
ALLOW = 0
BLOCK = 2

STATE_REASON = (
    "the run state, the job table, and the frozen contract change only through `flagmega opt` "
    "commands; read them with `flagmega opt status --json`"
)
SOURCE_REASON = (
    "An optimization run is active and the orchestrator cannot edit compiler or kernel source. "
    "Run `flagmega opt dispatch --kind codex --prompt-file <the filled executor prompt>` "
    "and record the result with `flagmega opt measure`."
)
CONTRACT = (
    "[flagmega opt] contract: act only through `flagmega opt` (it refuses illegal steps); "
    "never poll — start `flagmega opt wait --any` in the background and end the turn; "
    "ask the user with `flagmega opt block`; quote numbers only from `flagmega opt status`/`gate`."
)

MIN_WAIT_TIMEOUT_SECONDS = 60.0

#: Match both run layouts by their shared ``optimize/`` component.
_PROTECTED = re.compile(r"(^|/)optimize/((state|jobs)(/|$)|task\.frozen\.(yaml|sha256)$)")
_OPTIMIZE_ROOT = re.compile(r"(^|/)optimize/?$")
_PROTECTED_TEXT = re.compile(r"optimize/(state|jobs)\b|optimize/task\.frozen\.")
_JOB_DIR_VAR = re.compile(r"\$(?:\{FLAGMEGA_JOB_DIR\}|FLAGMEGA_JOB_DIR\b)")
_COMMAND_PATH = re.compile(r"""[^\s'"<>()=,;|&]+""")
_WRITE_CALL = re.compile(
    r"\.write\(|write_(text|bytes)|json\.dump|yaml\.(safe_)?dump|os\.(replace|rename|remove|unlink)"
    r"|shutil\.|\.unlink\(|\.rename\(|truncate|open\([^)]*[\'\"][wax+]"
)
_PUNCTUATION = "();<>|&\n"
_ASSIGNMENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_NUMBER = re.compile(r"^\d+(\.\d+)?[smhd]?$")
_WRAPPERS = {
    "sudo", "env", "command", "exec", "nohup", "nice", "time", "timeout", "stdbuf", "setsid",
    "if", "then", "do", "else", "elif", "!", "{", "xargs",
}
_SHELLS = {"bash", "sh", "zsh", "dash"}
_INTERPRETERS = re.compile(r"^(python[\d.]*|perl|ruby|node)$")
_DESTRUCTIVE = {"rm", "rmdir", "mv", "truncate", "tee", "dd", "shred", "unlink", "chmod", "chown"}
_COPIERS = {"cp", "install", "ln", "rsync"}

# ---------------------------------------------------------------------------
# discovery


def optimize_dir(work: Path) -> Path:
    """Resolve the run directory, preserving legacy runs even without a draft."""

    legacy = work / WORK_DIR_NAME
    if (legacy / "task.yaml").is_file() or (legacy / "state").exists():
        return legacy
    return work / LOCAL_DIR_NAME / WORK_DIR_NAME


def _has_task(directory: Path) -> bool:
    legacy = directory / WORK_DIR_NAME
    if (legacy / "task.yaml").is_file():
        return True
    legacy_state = legacy / "state"
    if legacy_state.exists():
        return (legacy_state / "run.json").is_file()
    local = directory / LOCAL_DIR_NAME / WORK_DIR_NAME
    return (local / "task.yaml").is_file() or (local / "state" / "run.json").is_file()


def _read_project_pointer(project: Path) -> Path | None:
    try:
        with (project / POINTER_FILE).open("rb") as handle:
            content = handle.read(POINTER_MAX_BYTES + 1)
        if len(content) > POINTER_MAX_BYTES:
            return None
        data = json.loads(content)
        if not isinstance(data, dict) or data.get("schema") != POINTER_SCHEMA:
            return None
        work_dir = data.get("work_dir")
        if isinstance(work_dir, str):
            work = Path(work_dir)
            if work.is_absolute() and _has_task(work):
                return work
    except (OSError, ValueError, RecursionError):
        pass
    return None


def find_work_dir(start: os.PathLike[str] | str | None = None) -> Path | None:
    """Find the configured run, the project pointer, or a task above ``start``."""

    configured = os.environ.get(WORK_ENV, "").strip()
    if configured:
        root = Path(configured).expanduser().resolve()
        return root if _has_task(root) else None
    project = os.environ.get(PROJECT_ENV, "").strip()
    if not project:
        # Direct invocations from the source checkout do not get Claude's environment.
        checkout = Path(__file__).absolute().parents[3]
        if Path(os.path.abspath(start or ".")).is_relative_to(checkout):
            project = str(checkout)
    if project and Path(os.path.abspath(start or ".")).is_relative_to(Path(project).absolute()):
        work = _read_project_pointer(Path(project))
        if work is not None:
            return work
    current = Path(start or Path.cwd()).resolve()
    for directory in (current, *current.parents):
        if _has_task(directory):
            return directory
    return None


def read_state(work: Path) -> dict[str, Any] | None:
    """The run snapshot, or ``None`` before the first command writes one.

    An unreadable, corrupt, or unfamiliar snapshot raises; ``main`` fails open
    on any exception, so a broken state never blocks the session.
    """

    path = optimize_dir(work) / "state" / "run.json"
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(data, dict)
        or data.get("schema") != STATE_SCHEMA
        or not isinstance(data.get("phase"), str)
    ):
        raise ValueError(f"{path}: not a {STATE_SCHEMA} snapshot")
    return data


def active_worker_job(work: Path, state: Mapping[str, Any] | None = None) -> str | None:
    """Identify a dispatched executor only in the run that owns it."""

    job_id = os.environ.get("FLAGMEGA_JOB_ID", "").strip()
    if not job_id:
        return None
    worker_work = os.environ.get("FLAGMEGA_WORK_DIR", "").strip()
    if worker_work and Path(worker_work).expanduser().resolve() == work.resolve():
        return job_id
    if (((state or {}).get("jobs") or {}).get(job_id) or {}).get("status") == "running":
        return job_id
    return None


def worker_command_allowed(command: str, subcommand: str | None = None) -> bool:
    return command == "devices" or (command, subcommand) in {("profile", "capture"), ("kernel", "trace")}


def worker_command_error(command: str, job_id: str) -> str:
    return (
        f"cannot run `flagmega opt {command}` inside dispatched worker job {job_id!r}; "
        "execute the job directly and write $FLAGMEGA_JOB_DIR/result.json"
    )


def is_active(work: Path | None, state: Mapping[str, Any] | None) -> bool:
    """A frozen task without a report is active; a draft or a reported run is not."""

    if work is None:
        return False
    if state is None:
        return (optimize_dir(work) / "task.frozen.yaml").is_file()
    return not (state.get("phase") == "DONE" and state.get("report"))


def running_jobs(state: Mapping[str, Any] | None) -> list[str]:
    jobs = (state or {}).get("jobs") or {}
    if not isinstance(jobs, Mapping):
        return []
    return sorted(str(job_id) for job_id, record in jobs.items() if isinstance(record, Mapping)
                  and record.get("status") == "running")


def waiters_dir(work: Path) -> Path:
    return optimize_dir(work) / "jobs" / WAITERS_DIR


def process_start(pid: int) -> int | None:
    """The start time of ``pid`` in clock ticks, or ``None`` when it is gone (Linux)."""

    try:
        text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    except OSError:
        return None
    fields = text[text.rfind(")") + 2 :].split()
    try:
        return None if fields[0] in ("Z", "X") else int(fields[19])
    except (IndexError, ValueError):
        return None


def _pid_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def live_waiters(work: Path) -> list[int]:
    """Pids of ``flagmega opt wait`` calls still blocked on this run's jobs.

    A marker counts only while its pid runs with the start time it recorded,
    so a crashed wait whose pid was reused never vouches for a new process.
    """

    directory = waiters_dir(work)
    if not directory.is_dir():
        return []
    alive = []
    for entry in directory.glob("*.json"):
        try:
            marker = json.loads(entry.read_text(encoding="utf-8"))
            pid = int(marker["pid"])
        except (OSError, ValueError, TypeError, KeyError):
            continue
        if Path("/proc/self/stat").is_file():
            started = process_start(pid)
            live = started is not None and marker.get("start") == started
        else:  # no procfs: a live pid is the best evidence available
            live = _pid_exists(pid)
        if live:
            alive.append(pid)
    return sorted(alive)


# ---------------------------------------------------------------------------
# guard


def _lex(command: str) -> list[str]:
    lexer = shlex.shlex(command, posix=True, punctuation_chars=_PUNCTUATION)
    lexer.whitespace = " \t\r"
    lexer.whitespace_split = True
    try:
        return list(lexer)
    except ValueError:  # unbalanced quotes: fall back to words
        return command.split()


def _program(tokens: list[str]) -> tuple[str, list[str]]:
    """The program a segment runs, past assignments and wrappers, with its arguments."""

    index = 0
    while index < len(tokens):
        token = tokens[index]
        if _ASSIGNMENT.match(token):
            index += 1
            continue
        name = Path(token).name
        if name in _WRAPPERS:
            index += 1
            while index < len(tokens) and (
                tokens[index].startswith("-") or _NUMBER.match(tokens[index]) or _ASSIGNMENT.match(tokens[index])
            ):
                index += 1
            continue
        return name, tokens[index + 1 :]
    return "", []


def commands(command: str, depth: int = 0) -> tuple[list[tuple[str, list[str]]], list[str]]:
    """``([(program, args)], [redirect targets])`` for every command in a shell line.

    Quoted text stays one argument, so ``grep "codex exec" docs`` runs ``grep``,
    not ``codex``; ``bash -c``/``eval`` bodies are expanded.
    """

    segments: list[list[str]] = []
    targets: list[str] = []
    current: list[str] = []
    pending: str | None = None
    for token in _lex(command):
        if token and all(char in _PUNCTUATION for char in token):
            if ">" in token:
                pending = "fd" if token.endswith("&") else "target"
                continue
            if "<" in token:
                pending = "source"
                continue
            if current:
                segments.append(current)
            current = []
            pending = None
            continue
        if pending is not None:
            if pending == "target":
                targets.append(token)
            pending = None
            continue
        token = token.strip("`")
        if token.startswith("$(") or token == "$":
            token = token[2:] if token.startswith("$(") else ""
        if token:
            current.append(token)
    if current:
        segments.append(current)

    found: list[tuple[str, list[str]]] = []
    for segment in segments:
        program, args = _program(segment)
        if not program:
            continue
        found.append((program, args))
        body = None
        if program in _SHELLS:
            for position, arg in enumerate(args[:-1]):
                if arg.startswith("-") and not arg.startswith("--") and "c" in arg:
                    body = args[position + 1]
                    break
        elif program == "eval":
            body = " ".join(args)
        if body and depth < 3:
            inner, inner_targets = commands(body, depth + 1)
            found.extend(inner)
            targets.extend(inner_targets)
    return found, targets


def _follows(args: list[str]) -> bool:
    return any(
        arg == "--follow" or arg.startswith("--follow=") or (arg.startswith("-") and not arg.startswith("--")
                                                           and ("f" in arg or "F" in arg))
        for arg in args
    )


def _short_wait(args: list[str]) -> bool:
    if "opt" not in args or "wait" not in args:
        return False
    for position, arg in enumerate(args):
        value = None
        if arg == "--timeout" and position + 1 < len(args):
            value = args[position + 1]
        elif arg.startswith("--timeout="):
            value = arg.split("=", 1)[1]
        if value is not None:
            try:
                return float(value) < MIN_WAIT_TIMEOUT_SECONDS
            except ValueError:
                return False
    return False


def polls(command: str) -> bool:
    """True when a shell line sleeps, follows, loops, or waits in short slices."""

    for program, args in commands(command)[0]:
        if program in {"sleep", "watch", "while", "until"}:
            return True
        if program == "tail" and _follows(args):
            return True
        if program in {"flagmega", "python", "python3"} and _short_wait(args):
            return True
    return False


def launches_codex(command: str) -> bool:
    """True when a shell line runs ``codex exec`` itself rather than through ``opt dispatch``."""

    for program, args in commands(command)[0]:
        if program == "codex" and ("exec" in args or args[:1] == ["e"]):
            return True
    return False


def _orchestrator_command(command: str) -> str | None:
    for program, args in commands(command)[0]:
        if program != "flagmega":
            if not re.fullmatch(r"python[\d.]*", program) or args[:2] != ["-m", "flagmega"]:
                continue
            args = args[2:]
        if args[:1] == ["opt"] and len(args) > 1 and not args[1].startswith("-"):
            name = args[1]
            position = 2
            while position < len(args) and args[position].startswith("--"):
                position += 2 if args[position] in {"--work-dir", "--file", "--job"} else 1
            subcommand = args[position] if position < len(args) else None
            if not worker_command_allowed(name, subcommand):
                return name
    return None


def touches_state(command: str, *, protected: Callable[[str], bool] | None = None) -> bool:
    """True when a shell line writes the run state, the job table, or the frozen contract."""

    found, targets = commands(command)
    protected_path = protected or _PROTECTED.search
    if any(protected_path(target) for target in targets):
        return True
    for program, args in found:
        operands = [arg for arg in args if protected_path(arg)]
        if program == "sed" and operands and any(arg.startswith("-i") or arg == "--in-place" for arg in args):
            return True
        if program == "perl" and operands and any(arg.startswith("-") and "i" in arg for arg in args):
            return True
        if program in _DESTRUCTIVE and operands:
            return True
        if program in {"rm", "rmdir", "mv", "shred"} and any(_OPTIMIZE_ROOT.search(arg) for arg in args):
            return True
        if program in _COPIERS and args and protected_path(args[-1]):
            return True
        if _INTERPRETERS.match(program) and _WRITE_CALL.search(command):
            if protected is None and _PROTECTED_TEXT.search(command):
                return True
            if protected is not None and any(protected_path(path) for path in _COMMAND_PATH.findall(command)):
                return True
    return False


def _resolve_target(path_text: str, cwd: str | None) -> Path:
    path = Path(path_text).expanduser()
    if not path.is_absolute():
        path = Path(cwd or Path.cwd()) / path
    return path.resolve()


def _inside_state(path_text: str, work: Path, cwd: str | None = None) -> bool:
    if not path_text:
        return False
    path = _resolve_target(path_text, cwd)
    for run_root in (work, work / LOCAL_DIR_NAME):
        optimize = (run_root / WORK_DIR_NAME).resolve()
        if path in {optimize / "task.frozen.yaml", optimize / "task.frozen.sha256"}:
            return True
        if path.is_relative_to(optimize / "state") or path.is_relative_to(optimize / "jobs"):
            return True
    return False


def writes_source(path_text: str, work: Path, cwd: str | None = None) -> bool:
    """True when the target is compiler or kernel source, not run evidence.

    The source checkout can be outside the run directory ``work``.
    """
    if not path_text:
        return False
    try:
        path = _resolve_target(path_text, cwd)
    except (OSError, RuntimeError, ValueError):
        return False
    return path.suffix in {".cu", ".jinja", ".ptx", ".cuh"} or any(
        parent.name == "flagmega" and parent.parent.name == "src" for parent in path.parents
    )


def _worker_path(path: str, work: Path, job_id: str) -> str:
    directory = str(optimize_dir(work) / "jobs" / job_id)
    return _JOB_DIR_VAR.sub(lambda _: os.environ.get("FLAGMEGA_JOB_DIR") or directory, path)


def _inside_worker_job(path: str, work: Path, cwd: str | None, job_id: str) -> bool:
    jobs = (optimize_dir(work) / "jobs").resolve()
    directory = (jobs / job_id).resolve()
    return directory.parent == jobs and directory.name == job_id and _resolve_target(path, cwd).is_relative_to(directory)


def guard(payload: Mapping[str, Any], work: Path | None = None) -> str | None:
    """The reason to refuse this tool call, or ``None`` to let it run."""

    work = work if work is not None else find_work_dir(payload.get("cwd") or None)
    state = read_state(work) if work is not None else None
    if work is None:
        return None
    worker_job = active_worker_job(work, state)
    if not worker_job and not is_active(work, state):
        return None
    tool = str(payload.get("tool_name") or "")
    tool_input = payload.get("tool_input") or {}
    if not isinstance(tool_input, Mapping):
        return None
    cwd = payload.get("cwd") or None

    if tool == "Bash":
        command = str(tool_input.get("command") or "")
        if launches_codex(command):
            if worker_job:
                return f"dispatched worker job {worker_job!r} cannot launch another codex executor"
            return (
                "launch codex through `flagmega opt dispatch --prompt-file <prompt.md> --label <what>` "
                "so the job is recorded, leased to a GPU, and awaitable with `flagmega opt wait`"
            )
        if worker_job:
            if name := _orchestrator_command(command):
                return worker_command_error(name, worker_job)

            def protected(target: str) -> bool:
                path = _worker_path(target, work, worker_job)
                if target != path and not _inside_worker_job(path, work, cwd, worker_job):
                    return True
                return bool(_PROTECTED.search(path) or _inside_state(path, work, cwd)) and not (
                    _inside_worker_job(path, work, cwd, worker_job)
                )

            return STATE_REASON if touches_state(command, protected=protected) else None
        if touches_state(command):
            return STATE_REASON
        jobs = running_jobs(state)
        if jobs and polls(command):
            return (
                f"{len(jobs)} job(s) are running ({', '.join(jobs)}); do not poll. Start "
                "`flagmega opt wait --any` as a background command and end the turn — "
                "you are woken when a job finishes"
            )
        return None

    if tool in {"Write", "Edit", "MultiEdit", "NotebookEdit"}:
        target = str(tool_input.get("file_path") or tool_input.get("notebook_path") or "")
        if worker_job:
            path = _worker_path(target, work, worker_job)
            if _inside_worker_job(path, work, cwd, worker_job):
                return None
            if path != target:
                return STATE_REASON
        if _inside_state(target, work, cwd):
            return STATE_REASON
        if not worker_job and writes_source(target, work, cwd):
            return SOURCE_REASON
    return None


# ---------------------------------------------------------------------------
# stop


def stop(payload: Mapping[str, Any], work: Path | None = None) -> str | None:
    """The reason to refuse ending the turn, or ``None``."""

    if payload.get("stop_hook_active"):
        return None
    work = work if work is not None else find_work_dir(payload.get("cwd") or None)
    state = read_state(work) if work is not None else None
    if work is None or active_worker_job(work, state) or not is_active(work, state) or state is None:
        return None
    if state.get("phase") in ("BLOCKED_USER", "DONE"):
        return None
    jobs = running_jobs(state)
    if not jobs or live_waiters(work):
        return None
    return (
        f"{len(jobs)} job(s) are still running ({', '.join(jobs)}) and nothing is waiting on them. "
        "Start `flagmega opt wait --any` as a background command before ending the turn, "
        "so a finished job wakes you"
    )


# ---------------------------------------------------------------------------
# context


def _python() -> str:
    return os.environ.get(PYTHON_ENV, "").strip() or sys.executable


def _brief_environment() -> dict[str, str]:
    """The hook's environment with this checkout's ``src`` first on ``PYTHONPATH``."""

    environment = dict(os.environ)
    source = Path(__file__).resolve().parents[2]
    if (source / "flagmega" / "__init__.py").is_file():
        paths = [str(source), *filter(None, environment.get("PYTHONPATH", "").split(os.pathsep))]
        environment["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(paths))
    return environment


def _full_brief(work: Path) -> str | None:
    try:
        completed = subprocess.run(
            [_python(), "-m", "flagmega", "opt", "brief", "--hook", "--work-dir", str(work)],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
            env=_brief_environment(),
        )
    except (OSError, subprocess.SubprocessError):
        return None
    text = completed.stdout.strip()
    return text if completed.returncode == 0 and text else None


def _short_brief(work: Path, state: Mapping[str, Any] | None) -> str:
    if state is None:
        return f"[flagmega opt] task at {work} — BASELINE\nnext: run `flagmega opt brief`"
    where = str(state.get("phase") or "?")
    if state.get("stage"):
        where += f" / {state['stage']}"
    loop = state.get("loop")
    if isinstance(loop, Mapping) and loop.get("id"):
        where += f" (loop {loop['id']})"
    lines = [f"[flagmega opt] {state.get('task')} — {where}"]
    jobs = running_jobs(state)
    if jobs:
        lines.append("jobs: " + ", ".join(jobs))
    lines.append("next: run `flagmega opt brief` for the next action")
    return "\n".join(lines)


def context(payload: Mapping[str, Any], work: Path | None = None) -> str | None:
    work = work if work is not None else find_work_dir(payload.get("cwd") or None)
    state = read_state(work) if work is not None else None
    if work is not None and (worker_job := active_worker_job(work, state)):
        return (
            f"[flagmega opt worker] job {worker_job} in {work}: execute your assigned task directly and "
            "write $FLAGMEGA_JOB_DIR/result.json; do not call orchestrator `flagmega opt` commands."
        )
    if work is None or not is_active(work, state):
        return None
    brief = _full_brief(work) or _short_brief(work, state)
    return f"{CONTRACT}\nwork dir: {work}\n{brief}"


# ---------------------------------------------------------------------------
# entry point


def _payload(stream: Iterable[str]) -> dict[str, Any]:
    try:
        data = json.loads("".join(stream) or "{}")
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    command = args[0] if args else ""
    try:
        payload = _payload(sys.stdin) if not sys.stdin.isatty() else {}
        if command == "context":
            text = context(payload)
            if text:
                print(text)
            return ALLOW
        if command in ("guard", "stop"):
            # A malformed payload arrives as `{}`; it must not block a turn
            # based on whatever the cwd happens to hold.
            if command == "stop" and not payload:
                return ALLOW
            reason = guard(payload) if command == "guard" else stop(payload)
            if reason:
                print(f"flagmega opt: {reason}", file=sys.stderr)
                return BLOCK
            return ALLOW
    except Exception:  # noqa: BLE001 - a hook must never break the session
        return ALLOW
    return ALLOW


if __name__ == "__main__":
    raise SystemExit(main())
