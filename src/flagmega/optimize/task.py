# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""The frozen optimization contract.

The contract is written as ``<work>/.local/optimize/task.yaml`` for new runs and
frozen to ``task.frozen.yaml`` plus a canonical SHA-256. Every gate reads the
frozen copy, so editing the working draft cannot silently move a gate.

``init`` writes a draft with a small number of ``ASK`` placeholders; the
orchestrator asks the user those questions and records the answers, and
``--apply`` freezes the result.  A contract that still contains ``ASK`` or
``USER_SUPPLIED`` is refused rather than guessed.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Mapping, NoReturn

import yaml

from flagmega.optimize import hook
from flagmega.optimize.errors import StateError, TaskError

TASK_SCHEMA = "flagmega.optimize.task/v1"
ASK = "ASK"
USER_SUPPLIED = "USER_SUPPLIED"

TASK_FILE = "task.yaml"
FROZEN_FILE = "task.frozen.yaml"
FROZEN_SHA_FILE = "task.frozen.sha256"
EXAMPLE_FILE = Path(__file__).with_name("assets") / "task.example.yaml"

DEVICE_VENDORS = ("nvidia", "amd", "iluvatar", "ascend")
METRIC_DIRECTIONS = ("higher", "lower")
WORKLOAD_MODES = ("decode", "prefill")
VERIFIER_MODES = ("async", "sync", "none")


# ---------------------------------------------------------------------------
# validation helpers

def _fail(path: str, message: str) -> NoReturn:
    raise TaskError(f"{path}: {message}")


def _mapping(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        _fail(path, "must be a mapping")
    return value


def _exact_keys(value: Mapping[str, Any], allowed: set[str], path: str) -> None:
    unknown = sorted(set(value) - allowed)
    if unknown:
        _fail(path, f"unknown key(s): {', '.join(unknown)}")


def _nonempty(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        _fail(path, "must be a non-empty string")
    return value


def _placeholder(value: Any) -> bool:
    """A draft may keep ``ASK``/``USER_SUPPLIED`` until ``freeze``."""

    return isinstance(value, str) and value.strip() in {ASK, USER_SUPPLIED}


def _flag(value: Any, path: str) -> bool:
    if _placeholder(value):
        return False
    if type(value) is not bool:
        _fail(path, "must be true or false")
    return value


def _number(value: Any, path: str, *, minimum: float | None = None, positive: bool = False) -> float:
    if _placeholder(value):
        return 0.0
    if type(value) not in (int, float) or not math.isfinite(value):
        _fail(path, "must be a finite number")
    if positive and value <= 0:
        _fail(path, "must be positive")
    if minimum is not None and value < minimum:
        _fail(path, f"must be >= {minimum}")
    return float(value)


def _integer(value: Any, path: str, *, minimum: int = 0) -> int:
    if _placeholder(value):
        return 0
    if type(value) is not int or value < minimum:
        _fail(path, f"must be an integer >= {minimum}")
    return value


def _enum(value: Any, allowed: tuple[str, ...], path: str) -> str:
    if _placeholder(value):
        return str(value)
    if value not in allowed:
        _fail(path, f"must be one of {', '.join(allowed)}")
    return str(value)


# ---------------------------------------------------------------------------
# contract validation

def _validate_model(data: Mapping[str, Any]) -> None:
    model = _mapping(data.get("model"), "model")
    _exact_keys(model, {"checkpoint", "precision", "notes"}, "model")
    _nonempty(model.get("checkpoint"), "model.checkpoint")
    _nonempty(model.get("precision"), "model.precision")


def _validate_device(data: Mapping[str, Any]) -> None:
    device = _mapping(data.get("device"), "device")
    _exact_keys(device, {"vendor", "model", "count"}, "device")
    _enum(device.get("vendor"), DEVICE_VENDORS, "device.vendor")
    _nonempty(device.get("model"), "device.model")
    count = device.get("count")
    if count != "auto":
        _integer(count, "device.count", minimum=1)


def _validate_workload(data: Mapping[str, Any]) -> None:
    workload = _mapping(data.get("workload"), "workload")
    _exact_keys(workload, {"mode", "batch", "prompt_len", "gen_len"}, "workload")
    _enum(workload.get("mode"), WORKLOAD_MODES, "workload.mode")
    _integer(workload.get("batch"), "workload.batch", minimum=1)
    _integer(workload.get("prompt_len"), "workload.prompt_len")
    _integer(workload.get("gen_len"), "workload.gen_len", minimum=1)


def _validate_metric(data: Mapping[str, Any]) -> None:
    metric = _mapping(data.get("metric"), "metric")
    _exact_keys(metric, {"name", "direction", "unit", "boundary"}, "metric")
    _nonempty(metric.get("name"), "metric.name")
    _nonempty(metric.get("unit"), "metric.unit")
    _enum(metric.get("direction"), METRIC_DIRECTIONS, "metric.direction")
    _nonempty(metric.get("boundary"), "metric.boundary")


def _validate_goal(data: Mapping[str, Any]) -> None:
    goal = _mapping(data.get("goal"), "goal")
    _exact_keys(goal, {"target", "sota"}, "goal")
    target = goal.get("target")
    if target is not None:
        _number(target, "goal.target", minimum=0.0)
    sota = _mapping(goal.get("sota"), "goal.sota")
    _exact_keys(sota, {"e2e_stack", "per_op_oracle", "ratio"}, "goal.sota")
    _nonempty(sota.get("e2e_stack"), "goal.sota.e2e_stack")
    _flag(sota.get("per_op_oracle"), "goal.sota.per_op_oracle")
    ratio = _number(sota.get("ratio"), "goal.sota.ratio", positive=True)
    if ratio > 1.0:
        _fail("goal.sota.ratio", "must be <= 1.0")


def _validate_sota(data: Mapping[str, Any]) -> None:
    sota = _mapping(data.get("sota"), "sota")
    _exact_keys(sota, {"allow_network", "candidates"}, "sota")
    _flag(sota.get("allow_network"), "sota.allow_network")
    candidates = sota.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        _fail("sota.candidates", "must be a non-empty list")
    seen: set[str] = set()
    for index, candidate in enumerate(candidates):
        path = f"sota.candidates[{index}]"
        item = _mapping(candidate, path)
        _exact_keys(item, {"name", "repo", "commit", "notes"}, path)
        name = _nonempty(item.get("name"), f"{path}.name")
        if name in seen:
            _fail(f"{path}.name", f"duplicate candidate {name!r}")
        seen.add(name)
        _nonempty(item.get("repo"), f"{path}.repo")
        if "commit" in item:
            _nonempty(item["commit"], f"{path}.commit")


def _validate_budgets(data: Mapping[str, Any]) -> None:
    budgets = _mapping(data.get("budgets"), "budgets")
    _exact_keys(
        budgets,
        {
            "stage1_hours",
            "stage2_hours",
            "max_big_loops",
            "max_attempts_per_kernel",
            "no_gain_rounds",
            "max_parallel_jobs",
            "noise_pct",
        },
        "budgets",
    )
    _number(budgets.get("stage1_hours"), "budgets.stage1_hours", positive=True)
    _number(budgets.get("stage2_hours"), "budgets.stage2_hours", positive=True)
    _integer(budgets.get("max_big_loops"), "budgets.max_big_loops", minimum=1)
    _integer(budgets.get("max_attempts_per_kernel"), "budgets.max_attempts_per_kernel", minimum=1)
    _integer(budgets.get("no_gain_rounds"), "budgets.no_gain_rounds", minimum=1)
    if "max_parallel_jobs" in budgets:
        _integer(budgets["max_parallel_jobs"], "budgets.max_parallel_jobs", minimum=1)
    if "noise_pct" in budgets:
        _number(budgets["noise_pct"], "budgets.noise_pct", minimum=0.0)


def _validate_acceptance(data: Mapping[str, Any]) -> None:
    acceptance = _mapping(data.get("acceptance"), "acceptance")
    _exact_keys(acceptance, {"numerics", "verifier"}, "acceptance")
    _nonempty(acceptance.get("numerics"), "acceptance.numerics")
    _enum(acceptance.get("verifier"), VERIFIER_MODES, "acceptance.verifier")


def _validate_stop(data: Mapping[str, Any]) -> None:
    stop = _mapping(data.get("stop"), "stop")
    _exact_keys(stop, {"target_metric", "no_gain_rounds", "max_hours"}, "stop")
    if stop.get("target_metric") is not None:
        _number(stop["target_metric"], "stop.target_metric", minimum=0.0)
    _integer(stop.get("no_gain_rounds"), "stop.no_gain_rounds", minimum=1)
    _number(stop.get("max_hours"), "stop.max_hours", positive=True)


def _validate_analysis(data: Mapping[str, Any]) -> None:
    """``analysis`` narrows the rule packs the run freezes at stage 1.

    Every name is resolved against the registered packs, so a typo fails at
    freeze instead of surfacing as an empty analysis later.
    """

    if "analysis" not in data:
        return
    from flagmega.analyze.engine import registered_packs

    analysis = _mapping(data.get("analysis"), "analysis")
    _exact_keys(analysis, {"packs", "rules"}, "analysis")
    packs = analysis.get("packs", [])
    rules = analysis.get("rules", [])
    if not isinstance(packs, list):
        _fail("analysis.packs", "must be a list of pack names")
    if not isinstance(rules, list):
        _fail("analysis.rules", "must be a list of rule names")
    registered = registered_packs()
    known_packs = {pack.name for pack in registered}
    known_rules = {rule.name for pack in registered for rule in pack.rules}
    for index, name in enumerate(packs):
        _nonempty(name, f"analysis.packs[{index}]")
        if name not in known_packs:
            _fail(
                f"analysis.packs[{index}]",
                f"unknown pack {name!r}; registered packs: {', '.join(sorted(known_packs))}",
            )
    for index, name in enumerate(rules):
        _nonempty(name, f"analysis.rules[{index}]")
        if name not in known_rules:
            _fail(
                f"analysis.rules[{index}]",
                f"unknown rule {name!r}; registered rules: {', '.join(sorted(known_rules))}",
            )


def validate_task(data: Any) -> dict[str, Any]:
    """Validate a task contract and return it unchanged."""

    document = _mapping(data, "task")
    _exact_keys(
        document,
        {
            "schema",
            "task",
            "work_dir",
            "model",
            "device",
            "workload",
            "metric",
            "goal",
            "sota",
            "budgets",
            "acceptance",
            "stop",
            "notes",
            "analysis",
        },
        "task",
    )
    if document.get("schema") != TASK_SCHEMA:
        _fail("schema", f"must be {TASK_SCHEMA!r}")
    _nonempty(document.get("task"), "task")
    if "work_dir" in document:
        _nonempty(document["work_dir"], "work_dir")
    if "notes" in document:
        _nonempty(document["notes"], "notes")
    _validate_model(document)
    _validate_device(document)
    _validate_workload(document)
    _validate_metric(document)
    _validate_goal(document)
    _validate_sota(document)
    _validate_budgets(document)
    _validate_acceptance(document)
    _validate_stop(document)
    _validate_targets(document)
    _validate_analysis(document)
    return dict(document)


def _validate_targets(data: Mapping[str, Any]) -> None:
    """``goal.target`` and ``stop.target_metric`` name the same number when both are set."""

    goal = (data.get("goal") or {}).get("target")
    stop = (data.get("stop") or {}).get("target_metric")
    if _placeholder(goal) or _placeholder(stop) or goal is None or stop is None:
        return
    if float(goal) != float(stop):
        _fail(
            "stop.target_metric",
            f"must equal goal.target ({goal}); one target drives both the brief and the stop rule",
        )


def unresolved_paths(value: Any, prefix: str = "") -> list[str]:
    """Return every path whose value still asks the user a question."""

    found: list[str] = []
    if isinstance(value, Mapping):
        for key, item in value.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            found.extend(unresolved_paths(item, path))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            found.extend(unresolved_paths(item, f"{prefix}[{index}]"))
    elif isinstance(value, str) and value.strip() in {ASK, USER_SUPPLIED}:
        found.append(prefix)
    return found


# ---------------------------------------------------------------------------
# canonical identity

def canonical_json(task: Mapping[str, Any]) -> str:
    """The exact bytes the frozen SHA-256 binds (stable across YAML layout)."""

    return json.dumps(task, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def task_sha256(task: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json(task).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# filesystem

def optimize_dir(work_dir: os.PathLike[str] | str) -> Path:
    return hook.optimize_dir(Path(work_dir))


_PUBLICATION_IGNORE = (b"/artifacts/**/*.py", b"/figures/**/*.json")
_LOCAL_IGNORE = ("/" + hook.LOCAL_DIR_NAME).encode()


def _append_gitignore(work: Path, entries: tuple[bytes, ...]) -> None:
    with (work / ".gitignore").open("a+b") as ignore:
        fcntl.flock(ignore, fcntl.LOCK_EX)
        ignore.seek(0)
        content = ignore.read()
        existing = set(content.splitlines())
        missing = [entry for entry in entries if entry not in existing]
        if missing:
            newline = b"\n" if content and not content.endswith(b"\n") else b""
            ignore.write(newline + b"\n".join(missing) + b"\n")


def ignore_local_dir(work: Path) -> None:
    _append_gitignore(work, (_LOCAL_IGNORE,))


def ignore_legacy_publications(work: Path) -> None:
    try:
        _append_gitignore(work, (*_PUBLICATION_IGNORE, b"/optimize/figures/**/*.json"))
    except OSError as error:
        raise TaskError(f"{work}: cannot update the optimization work directory's .gitignore: {error}") from error


def prepare_local_layout(work: Path, run: Path) -> None:
    """Create the ignored run directories and the roots for curated output."""

    try:
        work.mkdir(parents=True, exist_ok=True)
        _append_gitignore(work, (_LOCAL_IGNORE, *_PUBLICATION_IGNORE))
        cache = work / hook.LOCAL_DIR_NAME / "cache"
        directories = (
            *(run / name for name in ("state", "jobs", "figures", "plans", "briefs", "cache", "artifacts")),
            cache / "rdata-cache", cache / "triton-seed",
            work / "figures", work / "artifacts", work / "benchmark" / "kernels",
        )
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
        with (work / "artifacts" / ".gitkeep").open("ab"):
            pass
    except OSError as error:
        raise TaskError(f"{work}: cannot prepare the optimization work directory: {error}") from error


def _relocate_paths(value: Any, prefixes: Mapping[str, str]) -> Any:
    if isinstance(value, str):
        for old, new in prefixes.items():
            if value == old or value.startswith(old + "/"):
                return new + value[len(old):]
    elif isinstance(value, list):
        return [_relocate_paths(item, prefixes) for item in value]
    elif isinstance(value, dict):
        return {
            _relocate_paths(key, prefixes): _relocate_paths(item, prefixes)
            for key, item in value.items()
        }
    return value


def _move_into_run(source: Path, target: Path, undo: ExitStack) -> None:
    if not source.exists() and not source.is_symlink():
        return
    if target.exists() or target.is_symlink():
        if any(path.is_symlink() or not path.is_dir() for path in (source, target)):
            raise StateError(f"cannot migrate {source}: {target} already exists")
        for child in list(source.iterdir()):
            _move_into_run(child, target / child.name, undo)
        source.rmdir()
        undo.callback(source.mkdir)
    else:
        source.rename(target)
        undo.callback(target.rename, source)


def migrate_layout(work: Path) -> dict[str, Any]:
    """Move a stopped legacy run into .local, preserving its state and event paths."""

    from flagmega.optimize import clock
    from flagmega.optimize import state as state_mod

    requested = work
    work = work.resolve()
    legacy = work / hook.WORK_DIR_NAME
    run = work / hook.LOCAL_DIR_NAME / hook.WORK_DIR_NAME
    result = {"run_dir": str(run), "already_local": True}
    if not legacy.exists():
        if run.is_dir():
            return result
        raise StateError(f"{work}: no optimization layout to migrate")

    try:
        if not legacy.is_dir() or legacy.is_symlink():
            raise StateError(f"{legacy}: expected a legacy run directory")
        if optimize_dir(work) != legacy and not run.exists():
            # Recognize legacy scratch directories even before a draft was written.
            (legacy / "state").mkdir(exist_ok=True)
        with state_mod._locked(work), ExitStack() as undo:
            if not legacy.exists() and run.is_dir():
                return result
            current = state_mod.load_state(work)
            if hook.running_jobs(current):
                raise StateError("cannot migrate layout while jobs are running")
            if run.exists() or run.is_symlink():
                raise StateError(f"cannot migrate {legacy}: {run} already exists")

            names = (hook.WORK_DIR_NAME, "plans", "briefs")
            prefixes = {
                f"{base}/{name}": str(destination)
                for base in (requested, work)
                for name, destination in zip(names, (run, run / "plans", run / "briefs"))
            }
            run.parent.mkdir(parents=True, exist_ok=True)
            legacy.rename(run)
            undo.callback(run.rename, legacy)
            for name in ("plans", "briefs"):
                _move_into_run(work / name, run / name, undo)

            snapshot = state_mod.state_path(work)
            events = state_mod.events_path(work)
            for path in (snapshot, events):
                if not path.is_file():
                    continue
                original = path.read_text(encoding="utf-8")
                if path == snapshot:
                    data = _relocate_paths(json.loads(original), prefixes)
                    relocated = json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
                else:
                    records = _relocate_paths(state_mod.read_events(work), prefixes)
                    relocated = "".join(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n"
                                        for record in records)
                undo.callback(atomic_write_text, path, original)
                if original != relocated:
                    atomic_write_text(path, relocated)

            migrated = state_mod.load_state(work)
            if current is not None:
                if migrated is None or migrated["revision"] != current["revision"]:
                    raise StateError("the migrated run state has a different revision")
                state_mod._ensure_state_locked(work, clock.utcnow())
            prepare_local_layout(work, run)
            undo.pop_all()
    except (OSError, ValueError) as error:
        raise StateError(f"{work}: cannot migrate the optimization layout: {error}") from error
    return {**result, "already_local": False}


def task_path(work_dir: os.PathLike[str] | str) -> Path:
    return optimize_dir(work_dir) / TASK_FILE


def frozen_path(work_dir: os.PathLike[str] | str) -> Path:
    return optimize_dir(work_dir) / FROZEN_FILE


def frozen_sha_path(work_dir: os.PathLike[str] | str) -> Path:
    return optimize_dir(work_dir) / FROZEN_SHA_FILE


def _read_yaml(path: Path) -> Any:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        raise TaskError(f"{path}: cannot read task contract: {error}") from error
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError as error:
        raise TaskError(f"{path}: invalid YAML: {error}") from error


def load_task(path: os.PathLike[str] | str) -> dict[str, Any]:
    """Load and validate a working task contract."""

    document_path = Path(path)
    return validate_task(_read_yaml(document_path))


def atomic_write_text(path: Path, text: str) -> None:
    """Replace ``path`` with ``text`` without ever exposing a partial file."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def _dump_yaml(task: Mapping[str, Any]) -> str:
    return yaml.safe_dump(dict(task), sort_keys=True, allow_unicode=True, default_flow_style=False, width=100)


def freeze_task(work_dir: os.PathLike[str] | str) -> dict[str, Any]:
    """Validate the working contract and freeze it for every gate."""

    task = load_task(task_path(work_dir))
    unresolved = unresolved_paths(task)
    if unresolved:
        raise TaskError(
            "task contract still has open questions: " + ", ".join(unresolved)
        )
    digest = task_sha256(task)
    atomic_write_text(frozen_path(work_dir), _dump_yaml(task))
    atomic_write_text(frozen_sha_path(work_dir), digest + "\n")
    return task


def load_frozen(work_dir: os.PathLike[str] | str) -> dict[str, Any]:
    """Load the frozen contract and verify it was not edited by hand."""

    path = frozen_path(work_dir)
    if not path.is_file():
        raise TaskError(f"{path}: task contract is not frozen; run `flagmega opt init --apply`")
    task = validate_task(_read_yaml(path))
    unresolved = unresolved_paths(task)
    if unresolved:
        raise TaskError("frozen task has open questions: " + ", ".join(unresolved))
    sha_file = frozen_sha_path(work_dir)
    if not sha_file.is_file():
        raise TaskError(f"{sha_file}: frozen contract is missing its sha256")
    expected = sha_file.read_text(encoding="utf-8").split()
    actual = task_sha256(task)
    if not expected or expected[0] != actual:
        raise TaskError(
            f"{path}: frozen sha256 does not match its content; "
            "re-freeze with `flagmega opt init --apply`"
        )
    return task


def draft_changed(work_dir: os.PathLike[str] | str) -> bool:
    """True when the working draft differs from the frozen contract."""

    working = task_path(work_dir)
    frozen = frozen_path(work_dir)
    if not working.is_file() or not frozen.is_file():
        return False
    try:
        return task_sha256(load_task(working)) != task_sha256(load_frozen(work_dir))
    except TaskError:
        return True


# ---------------------------------------------------------------------------
# init: draft, answers, freeze

def _deep_merge(base: dict[str, Any], answers: Mapping[str, Any]) -> dict[str, Any]:
    merged = json.loads(json.dumps(base))  # plain deep copy of YAML data
    for key, value in answers.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = _deep_merge(dict(merged[key]), value)
        else:
            merged[key] = value
    return merged


def _default_draft(work_dir: Path) -> dict[str, Any]:
    template = _read_yaml(EXAMPLE_FILE)
    draft = dict(template)
    draft["task"] = work_dir.name or "optimize-task"
    draft["work_dir"] = "."
    return draft


def write_draft(
    work_dir: os.PathLike[str] | str,
    *,
    answers: Mapping[str, Any] | None = None,
    force: bool = False,
) -> Path:
    """Write the run's ``task.yaml`` with the smallest useful set of questions."""

    root = Path(work_dir)
    path = task_path(root)
    if path.exists() and not force:
        raise TaskError(f"{path}: task contract already exists; pass --force to rewrite it")
    draft = _default_draft(root)
    if answers:
        draft = _deep_merge(draft, answers)
    _resolve_target(draft, answers or {})
    validate_task(draft)
    header = (
        "# FlagMega optimization task contract.\n"
        "# Fill every ASK/USER_SUPPLIED value, then run `flagmega opt init --apply`.\n"
        "# Gates read the frozen contract in `task.frozen.yaml`.\n"
    )
    atomic_write_text(path, header + _dump_yaml(draft))
    return path


def read_draft(work_dir: os.PathLike[str] | str) -> dict[str, Any]:
    return validate_task(_read_yaml(task_path(work_dir)))


def apply_answers(
    work_dir: os.PathLike[str] | str,
    answers: Mapping[str, Any],
) -> Path:
    """Merge answers into the existing draft and rewrite it."""

    path = task_path(work_dir)
    current = read_draft(work_dir) if path.exists() else _default_draft(Path(work_dir))
    merged = _deep_merge(current, answers)
    _resolve_target(merged, answers)
    validate_task(merged)
    atomic_write_text(path, _dump_yaml(merged))
    return path


def _resolve_target(draft: dict[str, Any], answers: Mapping[str, Any]) -> None:
    """A single target answers both the goal and the stop condition.

    An answered ``goal.target`` also moves ``stop.target_metric`` unless the
    same answers set the stop target themselves (validation then insists the
    two agree).
    """

    goal = draft.get("goal")
    stop = draft.get("stop")
    if not isinstance(goal, dict) or not isinstance(stop, dict):
        return
    target = goal.get("target")
    if type(target) not in (int, float):
        return
    answered_goal = isinstance(answers.get("goal"), Mapping) and "target" in answers["goal"]
    answered_stop = isinstance(answers.get("stop"), Mapping) and "target_metric" in answers["stop"]
    if stop.get("target_metric") in (None, ASK) or (answered_goal and not answered_stop):
        stop["target_metric"] = target


def discover_work_dir(start: os.PathLike[str] | str | None = None) -> Path | None:
    """``$FLAGMEGA_OPT_WORK_DIR``, else the nearest directory above ``start`` with a task.

    The hooks use the same function, so the CLI and the hooks always agree on
    which run they are looking at.
    """

    return hook.find_work_dir(start)
