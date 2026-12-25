# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Derive the run's figures and dashboard from the recorded state.

The collector never types a number: every value in a figure source comes from
a measurement in the run state, carries that measurement's id, and the source
pins a frozen snapshot of the state it was derived from.  The maintained
renderer then validates and draws each source, so a figure an agent hands the
user is always reproducible with ``flagmega opt figures render``.

    collect(work_dir) -> {"snapshot": ..., "figures": [...], "dashboard": ...}
    publish(work_dir, output) -> the same figures copied as a self-contained bundle

Outputs live in ``figures/`` under the run directory:

    snapshots/state-<sha12>.json   the frozen state the sources pin
    sources/<name>.json            figure sources (bound to packaged templates)
    <name>.svg                     rendered figures
    dashboard.md                   the human dashboard, rebuilt on every collect
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from itertools import pairwise
from pathlib import Path
from typing import Any

from flagmega.optimize import gates
from flagmega.optimize import kernel_trace as kernel_trace_mod
from flagmega.optimize import profile as profile_mod
from flagmega.optimize import state as state_mod
from flagmega.optimize import task as task_mod
from flagmega.optimize.errors import FigureError, StateError
from flagmega.optimize.render import swimlane as swimlane_renderer
from flagmega.optimize.render import workspace as renderer

FIGURES_DIR = "figures"

#: Every rate figure is plotted in this unit: the state machine decides on the
#: task metric, but a reader compares runs and frameworks in tokens/s.
THROUGHPUT_METRIC = "Decode throughput"
PREFILL_THROUGHPUT_METRIC = "Prefill throughput"
THROUGHPUT_UNIT = "tokens/s"
SCENARIO_BREAKDOWN_SCHEMA = "flagmega.optimize.scenario-breakdown/v1"
PHASES = ("prefill", "decode")


def figures_dir(work_dir: str | Path) -> Path:
    return task_mod.optimize_dir(work_dir) / FIGURES_DIR


# ---------------------------------------------------------------------------
# rendering one source


def _protected_output(target: Path) -> bool:
    """A rendered figure must never land in the run state or the job table.

    Check the requested path as well as its resolved location, so a symlink
    named ``optimize/state`` (or pointing into one) cannot hide the target.
    """

    for candidate in (target.absolute(), target.resolve()):
        parts = candidate.parts
        pairs = set(pairwise(parts))
        if ("optimize", "state") in pairs or ("optimize", "jobs") in pairs:
            return True
        if (
            candidate.name in ("task.yaml", "task.frozen.yaml", "task.frozen.sha256")
            and candidate.parent.name == "optimize"
        ):
            return True
    return False


def _measurement_index(snapshot: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    """Every measurement id the frozen state holds, by id."""

    index: dict[str, Mapping[str, Any]] = {}
    measurements = snapshot.get("measurements") or {}
    for kind in ("baseline", "sota_e2e"):
        item = measurements.get(kind)
        if isinstance(item, Mapping):
            index[str(item.get("id"))] = item
    for item in measurements.get("candidates") or []:
        if isinstance(item, Mapping):
            index[str(item.get("id"))] = item
    records = dict(snapshot.get("kernel_archive") or {})
    records.update(snapshot.get("kernels") or {})
    for record in records.values():
        sota = record.get("sota")
        if isinstance(sota, Mapping):
            index[str(sota.get("id"))] = sota
        for item in record.get("results") or []:
            if isinstance(item, Mapping):
                index[str(item.get("id"))] = item
    return index


def _positive_runs(runs: Any, count: int) -> bool:
    return (
        isinstance(runs, list)
        and len(runs) == count
        and all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in runs)
    )


def _same_runs(runs: Any, recorded: list[Any]) -> bool:
    return _positive_runs(runs, len(recorded)) and _positive_runs(recorded, len(recorded)) and all(
        gates.same_value(left, right) for left, right in zip(runs, recorded, strict=True)
    )


def _validate_scenario_runs(entry, scenarios, count, label, source, *, phased):
    per_scenario = entry.get("scenarios") if isinstance(entry, Mapping) else None
    required = set(scenarios)
    if (
        not isinstance(per_scenario, Mapping) or not per_scenario
        or not (set(per_scenario) <= required if phased else set(per_scenario) == required)
    ):
        raise FigureError(f"{source}: scenario breakdown for {label!r} must cover valid scenarios in {scenarios!r}")
    matrix = []
    for scenario in scenarios:
        if scenario not in per_scenario:
            continue
        cell = per_scenario[scenario]
        runs = cell.get("runs_ms") if isinstance(cell, Mapping) else None
        if not _positive_runs(runs, count):
            raise FigureError(f"{source}: scenario {scenario!r} for {label!r} needs {count} positive runs_ms")
        matrix.append([float(x) for x in runs])
    return matrix


def _validate_primary_scenario(entry, recorded, phase, measurement_id, source):
    primary = entry.get("primary_scenario")
    per_scenario = entry["scenarios"]
    if not isinstance(primary, str) or not primary.strip():
        raise FigureError(f"{source}: primary_scenario_ms breakdown for {measurement_id!r} needs a primary_scenario")
    if not _same_runs(entry.get("primary_runs_ms"), recorded):
        raise FigureError(f"{source}: primary_runs_ms disagrees with measurement {measurement_id!r} runs_ms")
    if primary in per_scenario:
        if not _same_runs(per_scenario[primary]["runs_ms"], recorded):
            raise FigureError(f"{source}: primary scenario {primary!r} disagrees with measurement {measurement_id!r}")
        return
    primary_phase = entry.get("primary_phase", _scenario_phase(primary, {}))
    if phase not in PHASES or primary_phase not in PHASES or primary_phase == phase:
        raise FigureError(
            f"{source}: primary scenario {primary!r} is missing from the breakdown for {measurement_id!r}"
        )


def _validate_extra_frameworks(breakdown, index, source):
    extras = breakdown.get("extra_frameworks", {})
    if not isinstance(extras, Mapping):
        raise FigureError(f"{source}: extra_frameworks must be a mapping")
    entries = breakdown["measurements"]
    labels = {entry.get("framework") for entry in entries.values()}
    for label, entry in extras.items():
        if not isinstance(label, str) or not label.strip() or label in labels or not isinstance(entry, Mapping):
            raise FigureError(f"{source}: invalid extra framework {label!r}")
        measurement_id = entry.get("source_measurement_id")
        measurement = index.get(measurement_id)
        if measurement_id not in entries or not measurement or measurement.get("kind") != "sota_e2e":
            raise FigureError(f"{source}: extra framework {label!r} must cite the pinned SOTA measurement")
        _validate_scenario_runs(
            entry, breakdown["scenarios"], len(measurement["runs_ms"]), label, source, phased=True
        )


def _validate_scenario_breakdown(
    breakdown: Mapping[str, Any],
    index: Mapping[str, Mapping[str, Any]],
    source: Path,
) -> None:
    scenarios = breakdown.get("scenarios")
    phase = breakdown.get("phase")
    minimum = 1 if phase in PHASES else 2
    if not isinstance(scenarios, list) or len(scenarios) < minimum or not all(
        isinstance(s, str) and s.strip() for s in scenarios
    ):
        raise FigureError(f"{source}: scenario breakdown needs at least {minimum} named scenario(s)")
    entries = breakdown.get("measurements")
    if not isinstance(entries, Mapping) or not entries:
        raise FigureError(f"{source}: scenario breakdown needs at least one measurement entry")
    for measurement_id, entry in entries.items():
        measurement = index.get(str(measurement_id))
        if measurement is None or measurement.get("status") != "verified" or measurement.get("numerics") == "fail":
            raise FigureError(f"{source}: scenario breakdown cites ineligible measurement {measurement_id!r}")
        recorded = measurement.get("runs_ms")
        if not isinstance(recorded, list) or not recorded:
            raise FigureError(f"{source}: scenario breakdown measurement {measurement_id!r} lacks runs_ms")
        matrix = _validate_scenario_runs(
            entry, scenarios, len(recorded), measurement_id, source, phased=phase in PHASES
        )
        aggregation = entry.get("aggregation", "round_mean_ms")
        if aggregation == "primary_scenario_ms":
            _validate_primary_scenario(entry, recorded, phase, measurement_id, source)
        elif aggregation == "primary_prompt_ttft_ms":
            _validate_prompt_ttft(entry, recorded, measurement_id, source)
        else:
            for round_idx, expected_mean in enumerate(recorded):
                actual_mean = sum(col[round_idx] for col in matrix) / len(matrix)
                if type(expected_mean) not in (int, float) or not gates.same_value(actual_mean, float(expected_mean)):
                    raise FigureError(
                        f"{source}: scenario breakdown round {round_idx + 1} mean ({actual_mean!r}) "
                        f"disagrees with measurement {measurement_id!r} runs_ms ({expected_mean!r})"
                    )
    if "extra_frameworks" in breakdown:
        _validate_extra_frameworks(breakdown, index, source)


def _validate_prompt_ttft(entry, recorded, measurement_id, source):
    primary = entry.get("primary_scenario")
    prompt_tokens = entry.get("prompt_tokens")
    per_scenario = entry["scenarios"]
    if (
        not isinstance(primary, str) or primary not in per_scenario
        or type(prompt_tokens) is not int or prompt_tokens <= 0
    ):
        raise FigureError(
            f"{source}: primary_prompt_ttft_ms breakdown for {measurement_id!r} needs valid primary_scenario "
            "and positive integer prompt_tokens"
        )
    for idx, (per_token, ttft) in enumerate(zip(per_scenario[primary]["runs_ms"], recorded, strict=True), start=1):
        actual = float(per_token) * prompt_tokens
        if type(ttft) not in (int, float) or not gates.same_value(actual, float(ttft)):
            raise FigureError(
                f"{source}: scenario breakdown round {idx} primary TTFT ({actual!r}) "
                f"disagrees with measurement {measurement_id!r} runs_ms ({ttft!r})"
            )


def _check_derivation(
    source: Path,
    row: Mapping[str, Any],
    measurement: Mapping[str, Any],
    derivation: Any,
    measurement_id: str,
    *,
    breakdowns: Sequence[Mapping[str, Any]] = (),
) -> None:
    """A derived row must recompute from the pinned measurement's own times."""

    if not isinstance(derivation, Mapping) or derivation.get("kind") != "throughput":
        raise FigureError(
            f"{source}: the derivation for measurement {measurement_id!r} must convert "
            f"to throughput, not {derivation!r}"
        )
    tokens = derivation.get("tokens_per_step")
    if type(tokens) not in (int, float) or not math.isfinite(tokens) or tokens <= 0:
        raise FigureError(
            f"{source}: measurement {measurement_id!r} needs a positive tokens_per_step, got {tokens!r}"
        )
    statistic = str(derivation.get("statistic") or "median")
    if statistic not in gates.STATISTICS:
        raise FigureError(f"{source}: measurement {measurement_id!r} uses the unknown statistic {statistic!r}")
    if statistic != str(measurement.get("statistic") or "median"):
        raise FigureError(
            f"{source}: measurement {measurement_id!r} was summarized by {measurement.get('statistic')!r}, "
            f"not {statistic!r}"
        )
    recorded = measurement.get("runs_ms")
    if not isinstance(recorded, list) or not recorded:
        raise FigureError(
            f"{source}: measurement {measurement_id!r} has no per-run times; throughput cannot be reproduced"
        )
    copied = derivation.get("runs_ms")
    if not isinstance(copied, list) or len(copied) != len(recorded):
        raise FigureError(
            f"{source}: the derivation for measurement {measurement_id!r} must copy its per-run times"
        )
    for index, (left, right) in enumerate(zip(copied, recorded, strict=True), start=1):
        if (
            type(left) not in (int, float)
            or type(right) not in (int, float)
            or not gates.same_value(left, right)
        ):
            raise FigureError(
                f"{source}: derivation runs_ms[{index}] disagrees with measurement {measurement_id!r}"
            )
    metric = measurement.get("metric")
    unit = measurement.get("unit")
    value = measurement.get("value")
    source_value = derivation.get("source_value")
    if (
        str(derivation.get("source_metric")) != str(metric)
        or str(derivation.get("source_unit")) != str(unit)
        or type(source_value) not in (int, float)
        or type(value) not in (int, float)
        or not gates.same_value(source_value, value)
    ):
        raise FigureError(
            f"{source}: the derivation for measurement {measurement_id!r} "
            f"({derivation.get('source_metric')!r} {source_value!r} {derivation.get('source_unit')!r}) "
            f"disagrees with the pinned measurement ({metric!r} {value!r} {unit!r})"
        )
    active_timings = recorded
    if "scenario" in derivation or "scenario_runs_ms" in derivation:
        active_timings = _scenario_derivation_runs(source, row, derivation, measurement_id, breakdowns)
    rates = [float(tokens) * 1000.0 / float(timing) for timing in active_timings]
    derived = gates.summarize(rates, statistic)
    plotted = row.get("value")
    if type(plotted) not in (int, float) or not gates.same_value(plotted, derived):
        raise FigureError(
            f"{source}: row value {plotted!r} differs from the derived throughput for "
            f"measurement {measurement_id!r} ({derived!r})"
        )


def _scenario_derivation_runs(source, row, derivation, measurement_id, breakdowns):
    if len(breakdowns) != 1:
        raise FigureError(f"{source}: scenario throughput needs exactly one pinned scenario breakdown")
    breakdown = breakdowns[0]
    scenario = derivation.get("scenario")
    if not isinstance(scenario, str) or scenario != row.get("scenario"):
        raise FigureError(
            f"{source}: derivation scenario {scenario!r} disagrees with row scenario {row.get('scenario')!r}"
        )
    entry = breakdown["measurements"].get(measurement_id, {})
    if breakdown.get("phase") in PHASES:
        label = row["label"]
        if derivation.get("framework") != label or derivation.get("tokens_per_step") != 1:
            raise FigureError(f"{source}: phased throughput must match the row's framework and use per-token timings")
        extra = breakdown.get("extra_frameworks", {}).get(label)
        if extra is not None and extra["source_measurement_id"] == measurement_id:
            entry = extra
        elif label != entry.get("framework"):
            raise FigureError(f"{source}: framework {label!r} does not match the pinned scenario breakdown")
    expected = entry.get("scenarios", {}).get(scenario, {}).get("runs_ms")
    if not isinstance(expected, list) or not _same_runs(derivation.get("scenario_runs_ms"), expected):
        raise FigureError(f"{source}: scenario_runs_ms for {scenario!r} disagrees with pinned breakdown")
    return expected


def _check_pinned_rows(data: Mapping[str, Any], source: Path) -> None:
    """Recompute figure values from their pinned measurements or operator profile."""

    indexes, profiles, breakdowns = _load_figure_evidence(data, source)
    if "phase" in data or any(breakdown.get("phase") in PHASES for breakdown in breakdowns):
        if (
            data["synthetic"] or len(indexes) != 1 or len(breakdowns) != 1 or data.get("phase") not in PHASES
            or data["phase"] != breakdowns[0].get("phase") or data.get("scenarios") != breakdowns[0].get("scenarios")
        ):
            raise FigureError(f"{source}: phased comparison needs one matching breakdown and one state snapshot")
        for row in data["rows"]:
            if row.get("value") is not None and (
                not isinstance(row.get("derivation"), Mapping) or "scenario" not in row["derivation"]
                or len(row["measurement_ids"]) != 1 or "low" in row or "high" in row
            ):
                raise FigureError(f"{source}: phased comparison bars need a scenario derivation and one measurement id")

    if profiles and data.get("chart_role") == "graph_operator_latency":
        if len(profiles) != 1 or len(indexes) != 1:
            raise FigureError(f"{source}: operator latency needs one profile and one state snapshot")
        _check_profile_rows(data, source, profiles[0], indexes[0])
        return

    _verify_pinned_baseline_rows(indexes, breakdowns, source, data)


def _load_figure_evidence(data, source):
    indexes, profiles, breakdowns = [], [], []
    for pin in data.get("provenance") or []:
        if not isinstance(pin, Mapping):
            continue
        path = (source.parent / str(pin.get("path") or "")).resolve()
        if not path.is_file():
            continue
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(document, Mapping):
            continue
        if document.get("schema") == state_mod.STATE_SCHEMA:
            indexes.append(_measurement_index(document))
        if document.get("schema") == profile_mod.PROFILE_SCHEMA:
            profiles.append(document)
        if document.get("schema") == SCENARIO_BREAKDOWN_SCHEMA:
            breakdowns.append(document)
    return indexes, profiles, breakdowns


def _verify_pinned_baseline_rows(indexes, breakdowns, source, data):
    for index in indexes:
        for breakdown in breakdowns:
            _validate_scenario_breakdown(breakdown, index, source)
        for row in data.get("rows") or []:
            if not isinstance(row, Mapping):
                continue
            for measurement_id in row.get("measurement_ids") or []:
                measurement = index.get(str(measurement_id))
                if measurement is None:
                    raise FigureError(
                        f"{source}: row names measurement {measurement_id!r}, "
                        "which the pinned state does not hold"
                    )
                if measurement.get("status") != "verified" or measurement.get("numerics") == "fail":
                    raise FigureError(f"{source}: measurement {measurement_id!r} is not eligible for a figure")
                if row.get("derivation") is not None:
                    _check_derivation(
                        source, row, measurement, row["derivation"], str(measurement_id), breakdowns=breakdowns
                    )
                    continue
                value = row.get("value")
                if value is not None:
                    recorded = measurement.get("value")
                    if not isinstance(recorded, (int, float)) or not gates.same_value(value, recorded):
                        raise FigureError(
                            f"{source}: row value {value!r} differs from measurement "
                            f"{measurement_id!r} ({recorded!r})"
                        )


def _check_profile_rows(
    data: Mapping[str, Any], source: Path, raw_profile: Mapping[str, Any],
    index: Mapping[str, Mapping[str, Any]],
) -> None:
    try:
        profile = profile_mod.normalize_profile(raw_profile)
    except StateError as error:
        raise FigureError(f"{source}: {error}") from error

    ids = data.get("measurement_ids")
    if not isinstance(ids, list) or len(ids) != 1 or not isinstance(ids[0], str):
        raise FigureError(f"{source}: operator latency needs one measurement ID")
    measurement = index.get(ids[0], {})
    if (measurement.get("status") != "verified" or measurement.get("numerics") == "fail"
            or measurement.get("artifact_sha256") != profile["artifact"]["sha256"]):
        raise FigureError(f"{source}: the pinned measurement must verify the profiled artifact")
    if data["unit"] != "ms":
        raise FigureError(f"{source}: per-step operator device time must use ms")

    expected = {op["name"]: op["device_ms"] / profile["steps"] for op in profile["operators"]}
    rows = {row.get("operator", row["label"]): row for row in data["rows"]}
    if len(data["rows"]) != len(expected) or rows.keys() != expected.keys():
        raise FigureError(f"{source}: plot each operator in the pinned profile exactly once")
    for operator, row in rows.items():
        value = row["value"]
        if row.get("measurement_ids") != ids or value is None or not gates.same_value(value, expected[operator]):
            raise FigureError(f"{source}: row for {operator!r} differs from the pinned operator profile")


def _check_swimlane_pins(data: Mapping[str, Any], source: Path) -> None:
    """A swimlane may only draw the panels of the kernel trace it pins.

    The pinned file is the recorded evidence; the source is a derived view of
    it.  So exactly one pinned document must be a kernel trace, and the drawn
    panels and window must equal the pinned document's, byte for byte.
    """

    evidence: list[Mapping[str, Any]] = []
    for pin in data.get("provenance") or []:
        if not isinstance(pin, Mapping):
            continue
        path = (source.parent / str(pin.get("path") or "")).resolve()
        if not path.is_file():
            raise FigureError(f"{source}: the pinned evidence file {pin.get('path')} is missing")
        payload = path.read_bytes()
        if _sha256(payload) != pin.get("sha256"):
            raise FigureError(f"{source}: the pinned evidence file {pin.get('path')} changed")
        try:
            document = json.loads(payload)
        except (ValueError, UnicodeDecodeError) as error:
            raise FigureError(f"{source}: {pin.get('path')} is not JSON: {error}") from error
        if isinstance(document, Mapping) and document.get("schema") == kernel_trace_mod.KERNEL_TRACE_SCHEMA:
            evidence.append(document)
    if len(evidence) != 1:
        raise FigureError(
            f"{source}: a swimlane source pins exactly one kernel trace; found {len(evidence)}"
        )
    document = evidence[0]
    if data.get("panels") != document.get("panels") or data.get("window_ns") != document.get("window_ns"):
        raise FigureError(
            f"{source}: the swimlane differs from the pinned kernel trace; collect the figure again"
        )


def _validated_svg(source: Path) -> str:
    """Validate one collected source with the renderer its data requires."""

    try:
        data = json.loads(source.read_text(encoding="utf-8"))
        if "panels" in data and "template_binding" not in data:
            swimlane_renderer.validate(data)
            _check_swimlane_pins(data, source)
            return swimlane_renderer.render(data)
        renderer.validate(data, source)
        _check_pinned_rows(data, source)
        return renderer.render(data)
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise FigureError(f"{source}: {error}") from error


def validate_source(source: str | Path) -> None:
    """Check a collected source the way ``render_source`` will read it."""

    _validated_svg(Path(source))


def render_source(source: str | Path, output: str | Path | None = None) -> Path:
    """Validate ``source`` with the maintained renderer and write its SVG."""

    source = Path(source)
    target = Path(output) if output is not None else source.parent.parent / f"{source.stem}.svg"
    if source.resolve() == target.resolve():
        raise FigureError("the output would overwrite the figure source")
    if _protected_output(target):
        raise FigureError("the output would write the run state; figures belong under optimize/figures")
    svg = _validated_svg(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=target.parent, prefix=f".{target.name}.",
            suffix=".tmp", delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(svg)
        os.replace(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return target


def template(template_id: str) -> dict[str, Any]:
    """The packaged template ``template_id`` with the binding a source records."""

    try:
        path = renderer.template_path(template_id)
    except ValueError as error:
        raise FigureError(str(error)) from error
    document = json.loads(path.read_text(encoding="utf-8"))
    document["template_binding"] = renderer.template_binding(template_id)
    return document


# ---------------------------------------------------------------------------
# deriving sources from the state


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _provenance(source: Path) -> list[Mapping[str, Any]]:
    """The pins a written source records; an unreadable source pins nothing more."""

    try:
        document = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    pins = document.get("provenance") if isinstance(document, Mapping) else None
    return [pin for pin in pins or [] if isinstance(pin, Mapping)]


def _snapshot(directory: Path, state: Mapping[str, Any]) -> Path:
    payload = (json.dumps(state, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    path = directory / "snapshots" / f"state-{_sha256(payload)[:12]}.json"
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    return path


def _base(state: Mapping[str, Any], template_id: str, snapshot: Path, sources: Path, **values: Any) -> dict[str, Any]:
    """A source bound to ``template_id``: its kind and role come from the template, never from the caller."""

    policy = gates.policy_of(state)
    definition = json.loads(renderer.template_path(template_id).read_text(encoding="utf-8"))
    workload = policy.get("workload") or {}
    device = policy.get("device") or {}
    cohort = (
        f"{state.get('task')}: {device.get('model', '?')}, {workload.get('mode', '?')} batch "
        f"{workload.get('batch', '?')}; {policy['boundary']}"
    )
    document: dict[str, Any] = {
        "schema_version": 1,
        "synthetic": False,
        "cohort": cohort,
        "provenance": [
            {
                "path": Path("..", snapshot.relative_to(sources.parent)).as_posix(),
                "sha256": _sha256(snapshot.read_bytes()),
            }
        ],
        **values,
        "kind": definition["kind"],
        "template_binding": renderer.template_binding(template_id),
    }
    for key in ("chart_role", "group_by"):
        if key in definition:
            document[key] = definition[key]
        else:
            document.pop(key, None)
    return document


def _measured(item: Mapping[str, Any] | None) -> bool:
    """Verified and consistent with its runs; an unverified number never reaches a figure."""

    return gates.valid_reference(item)


def _better(direction: str, value: float, than: float) -> bool:
    return value > than if direction == "higher" else value < than


def _tokens_per_step(policy: Mapping[str, Any]) -> float:
    """Tokens one timed step emits, from the workload the task froze.

    Decode emits one token per sequence per step, so the batch is what one
    timed step produces; a task without a declared batch is one stream.
    """

    workload = policy.get("workload") or {}
    tokens = workload.get("batch", 1)
    if type(tokens) not in (int, float) or not math.isfinite(tokens) or tokens <= 0:
        raise FigureError(f"a throughput figure needs a positive workload.batch; the task declares {tokens!r}")
    return float(tokens)


def _throughput_point(
    measurement: Mapping[str, Any], tokens_per_step: float
) -> tuple[float, dict[str, Any]] | str:
    """One measurement as a tokens/s point, or the reason it cannot be plotted."""

    timings = measurement.get("runs_ms")
    if not isinstance(timings, list) or not timings:
        return "the measurement recorded no per-run times; re-verify it from a timing job"
    statistic = str(measurement.get("statistic") or "median")
    if statistic not in gates.STATISTICS:
        return f"the measurement uses the unknown statistic {statistic!r}"
    rates: list[float] = []
    for index, timing in enumerate(timings, start=1):
        if type(timing) not in (int, float) or not math.isfinite(timing) or timing <= 0:
            return f"run {index} records the invalid time {timing!r}"
        rates.append(tokens_per_step * 1000.0 / float(timing))
    value = gates.summarize(rates, statistic)
    return value, {
        "kind": "throughput",
        "statistic": statistic,
        "tokens_per_step": tokens_per_step,
        "runs_ms": [float(timing) for timing in timings],
        "source_metric": str(measurement.get("metric") or ""),
        "source_unit": str(measurement.get("unit") or ""),
        "source_value": float(measurement["value"]),
    }


def _clean_note(text: Any) -> str:
    value = " ".join(str(text or "").split()).strip()
    return value.rstrip(".")


def _baseline_improvement(baseline: Mapping[str, Any]) -> str:
    note = _clean_note(baseline.get("note"))
    return note or "Starting baseline"


def _loop_kernel_highlights(state: Mapping[str, Any], loop_id: str) -> list[str]:
    highlights: list[str] = []
    for kernel_id, record in sorted(kernel_records(state).items()):
        results = [
            item
            for item in (record.get("results") or [])
            if isinstance(item, Mapping)
            and item.get("loop") == loop_id
            and _measured(item)
            and item.get("numerics") != "fail"
        ]
        if not results:
            continue
        direction = str(results[0].get("direction") or "lower")
        best = results[0]
        for item in results[1:]:
            if _better(direction, float(item["value"]), float(best["value"])):
                best = item
        note = _clean_note(best.get("note"))
        if note.lower().startswith("attempt ") and ":" in note:
            note = note.split(":", 1)[1].strip()
        if note:
            highlights.append(f"{kernel_id} ({note})")
    return highlights


def _loop_improvement(
    state: Mapping[str, Any],
    loop_id: str,
    entry: Mapping[str, Any],
    best_candidate: Mapping[str, Any] | None,
) -> str:
    parts: list[str] = []
    cand_note = _clean_note((best_candidate or {}).get("note"))
    if cand_note:
        parts.append(cand_note)
    kernel_highlights = _loop_kernel_highlights(state, loop_id)
    if kernel_highlights:
        parts.append("kernels: " + "; ".join(kernel_highlights))
    if parts:
        return " | ".join(parts)
    return _clean_note(entry.get("rationale") or entry.get("outcome")) or f"Loop {loop_id}"


def _history(state: Mapping[str, Any], snapshot: Path, sources: Path) -> dict[str, Any] | None:
    """One point per closed big loop, plotted in tokens/s with a Main optimization table.

    A point is "achieved" only when it beats the previous achieved point by more
    than the task's noise band, which is the same rule that moves ``best``; the
    achievement status stays on the task metric, while the plotted value is the
    recorded statistic of the raw times, so a bandwidth or latency target still
    yields a throughput curve.
    """

    policy = gates.policy_of(state)
    direction = policy["direction"]
    direct = policy.get("workload", {}).get("mode") in ("inference", "prefill")
    metric = policy["metric"] if direct else THROUGHPUT_METRIC
    unit = policy["unit"] if direct else THROUGHPUT_UNIT
    description = ("Each point is its measurement's recorded statistic" if direct else
                   "Each point is its measurement's statistic of tokens per step over the recorded times")
    tokens = None if direct else _tokens_per_step(policy)

    def plot_point(measurement):
        return (float(measurement["value"]), None) if direct else _throughput_point(measurement, tokens)
    baseline = state["measurements"].get("baseline")
    if not _measured(baseline):
        return None
    candidates = [item for item in state["measurements"].get("candidates") or [] if _measured(item)]
    series = "best verified"
    rows: list[dict[str, Any]] = []
    labels = {"0": "baseline"}
    milestones: list[dict[str, Any]] = []

    baseline_summary = _baseline_improvement(baseline)
    baseline_point = plot_point(baseline)
    if isinstance(baseline_point, str):
        rows.append(
            {
                "label": series,
                "x": 0,
                "value": None,
                "reason": baseline_point,
                "point_id": "baseline",
                "main_improvement": baseline_summary,
            }
        )
        chain: list[tuple[int, float, str]] = []
    else:
        plotted, derivation = baseline_point
        rows.append(
            {
                "label": series,
                "x": 0,
                "value": plotted,
                "status": "measured",
                "measurement_ids": [baseline["id"]],
                "point_id": "baseline",
                "main_improvement": baseline_summary,
                "derivation": derivation,
            }
        )
        chain = [(0, plotted, "baseline")]

    previous_value = float(baseline["value"])
    for index, entry in enumerate(state.get("history") or [], start=1):
        loop = str(entry.get("loop"))
        labels[str(index)] = loop
        measured = [item for item in candidates if item.get("loop") == loop]
        if not measured:
            rows.append({
                "label": series,
                "x": index,
                "value": None,
                "point_id": loop,
                "main_improvement": _loop_improvement(state, loop, entry, None),
                "reason": f"{loop} closed as {entry.get('outcome')} without a verified candidate",
            })
            continue
        best = measured[0]
        for item in measured[1:]:
            if _better(direction, float(item["value"]), float(best["value"])):
                best = item
        value = float(best["value"])
        achieved = gates.gain_ok(direction, previous_value, value, policy["noise_pct"])
        improvement = _loop_improvement(state, loop, entry, best)
        point = plot_point(best)
        if isinstance(point, str):
            rows.append({"label": series, "x": index, "value": None, "reason": point,
                         "point_id": loop, "main_improvement": improvement})
        else:
            plotted, derivation = point
            row: dict[str, Any] = {
                "label": series,
                "x": index,
                "value": plotted,
                "measurement_ids": [best["id"]],
                "point_id": loop,
                "main_improvement": improvement,
                "derivation": derivation,
            }
            if achieved and chain:
                baseline_x, baseline_value, baseline_id = chain[-1]
                row["status"] = "achieved"
                milestones.append(
                    {
                        "milestone_id": f"m{len(milestones):03d}",
                        "revision_id": f"r{index:03d}",
                        "series": series,
                        "point_x": index,
                        "baseline_point_x": baseline_x,
                        "baseline_id": baseline_id,
                        "baseline_value": baseline_value,
                        "value": plotted,
                        "main_improvement": improvement,
                        "status": "achieved",
                    }
                )
                chain.append((index, plotted, loop))
            else:
                row["status"] = "no_gain" if not achieved else "measured"
            rows.append(row)
        if achieved:
            previous_value = value

    document = _base(
        state,
        "history",
        snapshot,
        sources,
        title="End-to-end result per big loop",
        metric=metric,
        unit=unit,
        x_axis="milestone",
        direction=direction if direct else "higher",
        uncertainty_method=(
            f"{description}; "
            f"a gain within {policy['noise_pct']:g}% of the task metric is no-gain"
        ),
        rows=rows,
        x_labels=labels,
        milestones=milestones,
    )
    selected = {point["point_id"]: point for point in renderer.performance_points(document)}
    revision_table: list[dict[str, Any]] = []
    for row in rows:
        pid = str(row.get("point_id") or labels.get(str(row["x"]), row["x"]))
        summary = str(row.get("main_improvement") or "Optimization summary pending")
        if pid in selected:
            point = selected[pid]
            revision_table.append(
                {
                    "point_id": pid,
                    "value": point["value"],
                    "measurement_ids": point.get("measurement_ids"),
                    "main_improvement": point["main_improvement"],
                }
            )
        else:
            status_text = str(
                row.get("reason")
                or f"unchanged ({row['value']:.6f} {unit}; {row.get('status', 'no_gain')})"
            )
            revision_table.append(
                {
                    "point_id": pid,
                    "value": None,
                    "model_status": status_text,
                    "main_improvement": summary,
                }
            )
    document["revision_table"] = revision_table
    return document


def _bars(
    state: Mapping[str, Any],
    snapshot: Path,
    sources: Path,
    *,
    title: str,
    metric: str,
    unit: str,
    scenario: str,
    entries: Sequence[tuple[str, Mapping[str, Any] | None, str]],
    aggregation: str,
    tokens_per_step: float | None = None,
) -> dict[str, Any] | None:
    rows = []
    for label, item, missing in entries:
        if _measured(item):
            if tokens_per_step is None:
                rows.append({"scenario": scenario, "label": label, "value": float(item["value"]),
                             "status": "measured", "measurement_ids": [item["id"]]})
                continue
            point = _throughput_point(item, tokens_per_step)
            if isinstance(point, str):
                rows.append({"scenario": scenario, "label": label, "value": None, "reason": point})
            else:
                value, derivation = point
                rows.append({"scenario": scenario, "label": label, "value": value, "status": "measured",
                             "measurement_ids": [item["id"]], "derivation": derivation})
        else:
            rows.append({"scenario": scenario, "label": label, "value": None, "reason": missing})
    if not any(row["value"] is not None for row in rows):
        return None
    return _base(
        state,
        "backends",
        snapshot,
        sources,
        title=title,
        metric=metric,
        unit=unit,
        x_axis="scenario",
        uncertainty_method=aggregation,
        scenarios=[scenario],
        frameworks=[label for label, _, _ in entries],
        rows=rows,
    )


def _natural_scenario_key(raw: Any) -> tuple[int, int | str]:
    text = str(raw).strip()
    if text.isdigit() or (text.startswith("-") and text[1:].isdigit()):
        return (0, int(text))
    return (1, text)


def _extract_scenario_timings_from_doc(doc: Mapping[str, Any]) -> list[tuple[str, list[float]]] | None:
    per_k = doc.get("per_k")
    if isinstance(per_k, Mapping) and len(per_k) >= 2:
        return _scenario_timings_from_per_k(per_k)

    records = doc.get("measurements")
    if isinstance(records, list) and len(records) >= 4:
        bucketed: dict[str, list[tuple[int, float]]] = {}
        order_keys: dict[str, tuple[int, int | str]] = {}
        for idx, item in enumerate(records):
            if not isinstance(item, Mapping):
                return None
            ms = item.get("ms_per_token")
            if type(ms) not in (int, float) or not math.isfinite(ms) or ms <= 0:
                return None
            if "mtp" in item and type(item["mtp"]) is int:
                label = f"mtp={item['mtp']}"
                order_keys[label] = (0, int(item["mtp"]))
            elif isinstance(item.get("scenario"), str) and item["scenario"].strip():
                label = item["scenario"].strip()
                order_keys.setdefault(label, (1, idx))
            else:
                return None
            run_order = (
                int(item["run"]) if type(item.get("run")) is int else (
                    int(item["run_idx"]) if type(item.get("run_idx")) is int else idx
                )
            )
            bucketed.setdefault(label, []).append((run_order, float(ms)))
        if len(bucketed) >= 2 and all(len(v) >= 2 for v in bucketed.values()):
            return [
                (label, [ms for _, ms in sorted(bucketed[label], key=lambda pair: pair[0])])
                for label in sorted(bucketed.keys(), key=lambda name: order_keys[name])
            ]

    scenarios_map = doc.get("scenarios")
    if isinstance(scenarios_map, Mapping) and len(scenarios_map) >= 2:
        groups = []
        for raw_name, payload in scenarios_map.items():
            name = str(raw_name).strip()
            if not name:
                return None
            raw_runs = payload.get("runs_ms") if isinstance(payload, Mapping) else payload
            if not isinstance(raw_runs, list) or len(raw_runs) < 2:
                return None
            if not all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in raw_runs):
                return None
            groups.append((name, [float(x) for x in raw_runs]))
        return groups
    return None


def _scenario_timings_from_per_k(per_k):
    groups: list[tuple[str, list[float]]] = []
    for raw_key in sorted(per_k.keys(), key=_natural_scenario_key):
        records = per_k.get(raw_key)
        if not isinstance(records, list) or len(records) < 2:
            return None
        ordered = sorted(
            (r for r in records if isinstance(r, Mapping)),
            key=lambda r: int(r["run_idx"]) if isinstance(r.get("run_idx"), int) else (
                int(r["run"]) if isinstance(r.get("run"), int) else 0
            ),
        )
        if len(ordered) != len(records):
            return None
        timings: list[float] = []
        for item in ordered:
            ms = item.get("ms_per_token")
            if type(ms) not in (int, float) or not math.isfinite(ms) or ms <= 0:
                return None
            timings.append(float(ms))
        key_text = str(raw_key).strip()
        label = f"mtp={int(key_text)}" if key_text.isdigit() else key_text
        groups.append((label, timings))
    return groups


def _extract_prompt_scenario_timings(
    doc: Mapping[str, Any], recorded: Sequence[Any],
) -> tuple[list[tuple[str, list[float]]], dict[str, Any]] | None:
    prompts_map = doc.get("prompts")
    if not isinstance(prompts_map, Mapping) or len(prompts_map) < 2:
        return None
    parsed: list[tuple[int, list[float]]] = []
    for raw_len, payload in prompts_map.items():
        text = str(raw_len).strip()
        if not text.isdigit():
            return None
        plen = int(text)
        if plen <= 0 or not isinstance(payload, Mapping):
            return None
        runs = payload.get("runs")
        if not isinstance(runs, list) or len(runs) != len(recorded):
            return None
        per_tok_ms: list[float] = []
        for item in runs:
            ttft = item.get("ttft_ms") if isinstance(item, Mapping) else None
            if type(ttft) not in (int, float) or not math.isfinite(ttft) or ttft <= 0:
                return None
            per_tok_ms.append(float(ttft) / plen)
        parsed.append((plen, per_tok_ms))
    parsed.sort(key=lambda pair: pair[0])
    primary: tuple[str, int] | None = None
    for plen, per_tok_ms in parsed:
        if all(
            type(expected) in (int, float) and gates.same_value(per_tok_ms[idx] * plen, float(expected))
            for idx, expected in enumerate(recorded)
        ):
            primary = (f"P={plen}", plen)
            break
    if primary is None:
        return None
    groups = [(f"P={plen}", per_tok_ms) for plen, per_tok_ms in parsed]
    meta = {
        "aggregation": "primary_prompt_ttft_ms",
        "primary_scenario": primary[0],
        "prompt_tokens": primary[1],
    }
    return groups, meta


def _scenario_phase(name: str, cell: Mapping[str, Any]) -> str | None:
    if "+" in name:
        return None
    phase = cell.get("phase")
    if phase in PHASES:
        return phase
    name = name.lower()
    if name.startswith("prefill") or re.fullmatch(r"(?:pp|p=)\d+", name):
        return "prefill"
    if name.startswith("decode") or re.fullmatch(r"(?:tg\d+(?:@.*)?|mtp=\d+)", name):
        return "decode"
    return None


def _embedded_number_key(name: str) -> tuple:
    parts = re.split(r"(\d+)", name.casefold())
    return tuple(int(part) if idx % 2 else part for idx, part in enumerate(parts)), name


def _phase_scenario_timings(doc, count):
    """Return per-token timings partitioned by phase."""

    scenarios = doc.get("scenarios")
    if not isinstance(scenarios, Mapping):
        return None
    timings = {phase: {} for phase in PHASES}
    for name, cell in scenarios.items():
        if not name.strip() or not isinstance(cell, Mapping) or (phase := _scenario_phase(name, cell)) is None:
            continue
        runs = cell.get("runs_ms", cell.get("runs"))
        if not _positive_runs(runs, count):
            return None
        runs_ms = [float(run) for run in runs] if "runs_ms" in cell else [1000.0 / run for run in runs]
        if not _positive_runs(runs_ms, count):
            return None
        timings[phase][name] = runs_ms
    return timings


def _primary_scenario_timings(doc, recorded):
    timings = _phase_scenario_timings(doc, len(recorded))
    if timings is None or not all(timings.values()):
        return None
    phases = {name: phase for phase, entries in timings.items() for name in entries}
    groups = sorted(
        ((name, runs) for entries in timings.values() for name, runs in entries.items()),
        key=lambda item: _embedded_number_key(item[0]),
    )
    primary = next((name for name, runs in groups if _same_runs(runs, recorded)), None)
    if primary is None:
        return None
    return groups, {
        "aggregation": "primary_scenario_ms",
        "primary_scenario": primary,
        "primary_runs_ms": dict(groups)[primary],
        "primary_phase": phases[primary],
        "phases": phases,
        "all_stacks": doc.get("all_stacks"),
        "selected_stack": doc.get("selected_stack"),
        "software": doc.get("software"),
    }


def _job_timing_documents(state, measurement, *, prefer_runs):
    job_id = str(measurement.get("job") or "").strip()
    if not job_id:
        return
    job = ((state.get("jobs") or {}).get(job_id)) or {}
    job_dir_text = str(job.get("job_file") or "").strip()
    if not job_dir_text:
        return
    job_dir = Path(job_dir_text)
    if not job_dir.is_dir():
        return
    skip = {"job.json", "done.json", "command.json", "result.json"}
    for candidate in sorted(job_dir.glob("*.json"), key=lambda path: (prefer_runs and path.name != "runs.json", path)):
        if candidate.name in skip:
            continue
        try:
            if candidate.stat().st_size > 2 * 1024 * 1024:
                continue
            doc = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(doc, Mapping):
            yield doc


def _job_scenario_timings(
    state: Mapping[str, Any], measurement: Mapping[str, Any] | None, *, phased: bool = False
) -> tuple[list[tuple[str, list[float]]], dict[str, Any]] | None:
    if not isinstance(measurement, Mapping) or not _measured(measurement) or measurement.get("numerics") == "fail":
        return None
    recorded = measurement.get("runs_ms")
    if not isinstance(recorded, list) or not recorded:
        return None
    for doc in _job_timing_documents(state, measurement, prefer_runs=phased):
        if phased:
            primary = _primary_scenario_timings(doc, recorded)
            if primary is not None:
                return primary
            continue
        prompt_groups = _extract_prompt_scenario_timings(doc, recorded)
        if prompt_groups is not None:
            return prompt_groups
        groups = _extract_scenario_timings_from_doc(doc)
        if groups is None:
            continue
        if any(len(runs) != len(recorded) for _, runs in groups):
            continue
        consistent = True
        for round_idx, expected_mean in enumerate(recorded):
            actual_mean = sum(runs[round_idx] for _, runs in groups) / len(groups)
            if type(expected_mean) not in (int, float) or not gates.same_value(actual_mean, float(expected_mean)):
                consistent = False
                break
        if consistent:
            return groups, {"aggregation": "round_mean_ms"}
    return None


def _comparison(state: Mapping[str, Any], snapshot: Path, sources: Path) -> dict[str, Any] | None:
    policy = gates.policy_of(state)
    measurements = state["measurements"]
    best = measurements.get("best")
    sota = measurements.get("sota_e2e")
    sota_label = str(sota["software"]) if isinstance(sota, Mapping) and sota.get("software") else "SOTA"
    unavailable = _probed_unavailable_backends(state, sota if isinstance(sota, Mapping) else None)
    entries: list[tuple[str, Mapping[str, Any] | None, str]] = [
        ("FlagMega", best, "no verified best yet"),
        (sota_label, sota, "no verified SOTA measurement recorded"),
        *unavailable,
    ]
    mode = policy.get("workload", {}).get("mode")
    if mode == "inference":
        return _bars(
            state, snapshot, sources, title="Backend comparison", metric=policy["metric"], unit=policy["unit"],
            scenario=str(state.get("task")), entries=entries, aggregation="Recorded statistic of each measurement",
        )
    prefill_mode = mode == "prefill"
    tokens_per_step = 1.0 if prefill_mode else _tokens_per_step(policy)
    chart_metric = policy["metric"] if prefill_mode else THROUGHPUT_METRIC
    chart_unit = policy["unit"] if prefill_mode else THROUGHPUT_UNIT
    aggregation = (
        f"Each bar is the recorded statistic of one verified measurement converted to {chart_unit}; "
        "no interval is drawn"
    )
    best_res = _job_scenario_timings(state, best if isinstance(best, Mapping) else None)
    sota_res = _job_scenario_timings(state, sota if isinstance(sota, Mapping) else None)
    best_scenarios, best_meta = best_res if best_res is not None else (None, {})
    sota_scenarios, sota_meta = sota_res if sota_res is not None else (None, {})
    if best_scenarios is not None or sota_scenarios is not None:
        scenarios: list[str] = []
        for group in (best_scenarios or [], sota_scenarios or []):
            for name, _ in group:
                if name not in scenarios:
                    scenarios.append(name)
        breakdown_measurements: dict[str, Any] = {}
        for item, group, meta in ((best, best_scenarios, best_meta), (sota, sota_scenarios, sota_meta)):
            if isinstance(item, Mapping) and group is not None and [name for name, _ in group] == scenarios:
                breakdown_measurements[str(item["id"])] = {
                    **meta,
                    "scenarios": {name: {"runs_ms": runs} for name, runs in group},
                }
        if breakdown_measurements:
            rows: list[dict[str, Any]] = []
            for scenario in scenarios:
                for label, item, missing in entries:
                    if not isinstance(item, Mapping) or not _measured(item):
                        rows.append({"scenario": scenario, "label": label, "value": None, "reason": missing})
                        continue
                    item_id = str(item["id"])
                    entry = breakdown_measurements.get(item_id)
                    if entry is None or scenario not in entry["scenarios"]:
                        rows.append(
                            {
                                "scenario": scenario,
                                "label": label,
                                "value": None,
                                "reason": f"no verified {scenario} timing breakdown recorded",
                            }
                        )
                        continue
                    statistic = str(item.get("statistic") or "median")
                    scenario_runs = entry["scenarios"][scenario]["runs_ms"]
                    rates = [tokens_per_step * 1000.0 / float(ms) for ms in scenario_runs]
                    value = gates.summarize(rates, statistic)
                    rows.append(
                        {
                            "scenario": scenario,
                            "label": label,
                            "value": value,
                            "status": "measured",
                            "measurement_ids": [item_id],
                            "derivation": {
                                "kind": "throughput",
                                "scenario": scenario,
                                "scenario_runs_ms": [float(ms) for ms in scenario_runs],
                                "statistic": statistic,
                                "tokens_per_step": tokens_per_step,
                                "runs_ms": [float(ms) for ms in item["runs_ms"]],
                                "source_metric": str(item.get("metric") or ""),
                                "source_unit": str(item.get("unit") or ""),
                                "source_value": float(item["value"]),
                            },
                        }
                    )
            if any(row["value"] is not None for row in rows):
                breakdown_doc = {
                    "schema": SCENARIO_BREAKDOWN_SCHEMA,
                    "scenarios": scenarios,
                    "measurements": breakdown_measurements,
                }
                breakdown_bytes = (
                    json.dumps(breakdown_doc, indent=2, sort_keys=True, allow_nan=False) + "\n"
                ).encode("utf-8")
                data_dir = sources.parent / "data"
                data_dir.mkdir(parents=True, exist_ok=True)
                copy = data_dir / "comparison-scenarios.json"
                if not copy.is_file() or copy.read_bytes() != breakdown_bytes:
                    copy.write_bytes(breakdown_bytes)
                x_axis = (
                    "MTP depth" if all(name.startswith("mtp=") for name in scenarios)
                    else "prompt length" if all(name.startswith("P=") for name in scenarios)
                    else "scenario"
                )
                document = _base(
                    state,
                    "backends",
                    snapshot,
                    sources,
                    title="Backend comparison",
                    metric=chart_metric,
                    unit=chart_unit,
                    x_axis=x_axis,
                    uncertainty_method=aggregation,
                    scenarios=scenarios,
                    frameworks=[label for label, _, _ in entries],
                    rows=rows,
                )
                document["provenance"].append(
                    {"path": Path("..", "data", copy.name).as_posix(), "sha256": _sha256(breakdown_bytes)}
                )
                return document
    return _bars(
        state,
        snapshot,
        sources,
        title="Backend comparison",
        metric=chart_metric,
        unit=chart_unit,
        scenario=str(state.get("task")),
        entries=entries,
        aggregation="Recorded statistic of each measurement" if prefill_mode else aggregation,
        tokens_per_step=None if prefill_mode else tokens_per_step,
    )


def _external_scenario_stacks(sota, meta, taken_labels):
    """Read measured alternatives from the selected SOTA job's timing document."""

    all_stacks = meta.get("all_stacks")
    if not isinstance(all_stacks, Mapping):
        return {}
    selected_software = (sota.get("software"), meta.get("software"))
    selected_key = meta.get("selected_stack")
    seen = {label.casefold() for label in taken_labels}
    extras = {}
    for key, stack in sorted(all_stacks.items()):
        if key == selected_key or not isinstance(stack, Mapping):
            continue
        software = stack.get("software")
        if not selected_key and isinstance(software, str) and software in selected_software:
            continue
        label = str(stack.get("label") or software or key).strip()
        if not label or label.casefold() in seen:
            continue
        timings = _phase_scenario_timings(stack, len(sota["runs_ms"]))
        if timings is None or not all(timings.values()):
            continue
        extras[label] = timings
        seen.add(label.casefold())
    return extras


def _phased_scenario_row(label, scenario, measurement, entry, missing):
    row = {"scenario": scenario, "label": label, "value": None}
    if entry is None or scenario not in entry["scenarios"]:
        return {**row, "reason": missing}
    scenario_runs = entry["scenarios"][scenario]["runs_ms"]
    statistic = str(measurement.get("statistic") or "median")
    return {
        **row,
        "value": gates.summarize([1000.0 / ms for ms in scenario_runs], statistic),
        "status": "measured",
        "measurement_ids": [str(measurement["id"])],
        "derivation": {
            "kind": "throughput",
            "framework": label,
            "scenario": scenario,
            "scenario_runs_ms": scenario_runs,
            "statistic": statistic,
            "tokens_per_step": 1.0,
            "runs_ms": measurement["runs_ms"],
            "source_metric": measurement.get("metric"),
            "source_unit": measurement.get("unit"),
            "source_value": measurement["value"],
        },
    }


def _phased_comparison(state, snapshot, sources, phase, entries, extras, unavailable):
    measurements = {}
    for label, measurement, timing in entries:
        if timing is None:
            continue
        groups, meta = timing
        measurements[str(measurement["id"])] = {
            key: meta[key] for key in ("aggregation", "primary_scenario", "primary_runs_ms", "primary_phase")
        } | {
            "framework": label,
            "scenarios": {name: {"runs_ms": runs} for name, runs in groups if meta["phases"][name] == phase},
        }
    sota = state["measurements"].get("sota_e2e")
    extra_frameworks = {
        label: {
            "source_measurement_id": str(sota["id"]),
            "scenarios": {name: {"runs_ms": runs} for name, runs in timings[phase].items()},
        }
        for label, timings in extras.items()
    }
    scenarios = sorted({
        name for entry in (*measurements.values(), *extra_frameworks.values()) for name in entry["scenarios"]
    }, key=_embedded_number_key)
    frameworks = [
        (label, measurement, measurements.get(str(measurement["id"])) if timing is not None else None,
         "no verified timing recorded for this scenario")
        for label, measurement, timing in entries
    ] + [
        (label, sota, entry, "no verified timing recorded for this scenario")
        for label, entry in extra_frameworks.items()
    ] + [(label, None, None, reason) for label, _, reason in unavailable]
    breakdown = {
        "schema": SCENARIO_BREAKDOWN_SCHEMA,
        "phase": phase,
        "scenarios": scenarios,
        "measurements": measurements,
        "extra_frameworks": extra_frameworks,
    }
    payload = (json.dumps(breakdown, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    path = sources.parent / "data" / f"comparison-{phase}-scenarios.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file() or path.read_bytes() != payload:
        path.write_bytes(payload)
    device = gates.policy_of(state).get("device") or {}
    document = _base(
        state, "backends", snapshot, sources, phase=phase,
        title=f"{phase.title()} backend comparison",
        cohort=f"{state.get('task')}: {device.get('model', '?')}",
        metric=PREFILL_THROUGHPUT_METRIC if phase == "prefill" else THROUGHPUT_METRIC,
        unit=THROUGHPUT_UNIT,
        x_axis="scenario",
        uncertainty_method="Each bar summarizes the per-run throughput for one scenario",
        scenarios=scenarios,
        frameworks=[label for label, *_ in frameworks],
        rows=[
            _phased_scenario_row(label, scenario, measurement, entry, missing)
            for scenario in scenarios
            for label, measurement, entry, missing in frameworks
        ],
    )
    document["provenance"].append({"path": f"../data/{path.name}", "sha256": _sha256(payload)})
    return document


def _comparisons(state: Mapping[str, Any], snapshot: Path, sources: Path) -> dict[str, dict[str, Any]]:
    best, sota = (state["measurements"].get(key) for key in ("best", "sota_e2e"))
    best_timing = _job_scenario_timings(state, best, phased=True)
    sota_timing = _job_scenario_timings(state, sota, phased=True)
    if best_timing is None and sota_timing is None:
        legacy = _comparison(state, snapshot, sources)
        return {"comparison": legacy} if legacy is not None else {}

    sota_label = str((sota or {}).get("software") or "SOTA")
    if sota_label.casefold() == "flagmega":
        sota_label = "SOTA"
    entries = [("FlagMega", best, best_timing), (sota_label, sota, sota_timing)]
    labels = {label for label, _, _ in entries}
    extras = _external_scenario_stacks(sota, sota_timing[1], labels) if sota_timing is not None else {}
    labels.update(extras)
    unavailable = [row for row in _probed_unavailable_backends(state, sota) if row[0] not in labels]
    return {
        f"comparison-{phase}": _phased_comparison(state, snapshot, sources, phase, entries, extras, unavailable)
        for phase in PHASES
    }


def kernel_records(state: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    """Every planned kernel with its latest record; a new plan moves old ones to the archive.

    The gate reads only the current plan; a figure or a dashboard that reports
    progress across loops reads the archive too.
    """

    merged: dict[str, Mapping[str, Any]] = {
        str(key): value for key, value in (state.get("kernel_archive") or {}).items()
        if isinstance(value, Mapping)
    }
    merged.update(
        {str(key): value for key, value in (state.get("kernels") or {}).items() if isinstance(value, Mapping)}
    )
    return merged


def _kernels(state: Mapping[str, Any], snapshot: Path, sources: Path) -> dict[str, dict[str, Any]]:
    """One figure per kernel unit: its SOTA against its verified best, at one boundary."""

    documents = {}
    for kernel_id, record in sorted(kernel_records(state).items()):
        sota, best = record.get("sota"), record.get("best")
        reference = next((item for item in (sota, best) if _measured(item)), None)
        if reference is None:
            continue
        missing_sota = (
            f"no SOTA: {record.get('no_sota_reason')}" if record.get("no_sota") else "no verified SOTA measurement"
        )
        document = _bars(
            state,
            snapshot,
            sources,
            title=f"Kernel {kernel_id}: SOTA and best",
            metric=str(reference.get("metric") or "kernel metric"),
            unit=str(reference.get("unit") or ""),
            scenario=str(reference.get("boundary") or kernel_id),
            entries=[("SOTA", sota, missing_sota), ("FlagMega best", best, "no verified result yet")],
            aggregation="Each bar is the recorded statistic of one verified measurement; no interval is drawn",
        )
        if document is not None:
            documents[f"kernel-{kernel_id}"] = document
    return documents


def _kernel_swimlanes(
    state: Mapping[str, Any], sources: Path
) -> dict[str, dict[str, Any]]:
    """One swimlane per kernel whose record pins a trace, drawn from its bytes.

    The source is the normalized evidence document plus a provenance pin to an
    exact copy below ``figures/data/``; ``render_source`` refuses panels that
    differ from the pinned document, so the drawing cannot drift from what the
    tool recorded.
    """

    documents: dict[str, dict[str, Any]] = {}
    for kernel_id, record in sorted(kernel_records(state).items()):
        pin = record.get("trace")
        if not isinstance(pin, Mapping):
            continue
        job = pin.get("job")
        directory = job.get("dir") if isinstance(job, Mapping) else None
        try:
            document = kernel_trace_mod.verify_kernel_trace(
                pin, job_directory=str(directory or ""), kernel=kernel_id
            )
        except StateError as error:
            raise FigureError(f"kernel {kernel_id}: {error}") from error
        path = Path(str(pin["path"]))
        data = path.read_bytes()
        directory_path = sources.parent / "data"
        directory_path.mkdir(parents=True, exist_ok=True)
        name = f"kernel-trace-{kernel_id}.json"
        copy = directory_path / name
        if not copy.is_file() or copy.read_bytes() != data:
            copy.write_bytes(data)
        source = dict(document)
        source["provenance"] = [
            {"path": Path("..", "data", name).as_posix(), "sha256": _sha256(data)}
        ]
        documents[f"kernel-swimlane-{kernel_id}"] = source
    return documents


def _graph_trace(state: Mapping[str, Any], snapshot: Path, sources: Path) -> dict[str, Any] | None:
    """The device timeline the loop's capture recorded, one lane per program.

    The trace is a pinned artifact of the run, not a pasted number: the source
    copies the hashed file below ``figures/data/`` and pins both bytes, so the
    rendered tick marks are reproducible from the bundle alone.
    """

    from flagmega.runtime.profiling.graph_trace import normalize_trace

    profile = state.get("profile")
    if not isinstance(profile, Mapping):
        return None
    evidence = profile.get("graph_evidence")
    if not evidence:
        return None
    path = Path(str(evidence))
    if not path.is_file():
        raise FigureError(
            f"{path}: the pinned graph trace is missing; run `flagmega opt profile capture` again"
        )
    try:
        data = path.read_bytes()
        trace = normalize_trace(json.loads(data.decode("utf-8")), error_cls=StateError)
    except (OSError, ValueError) as error:
        raise FigureError(f"{path}: {error}") from error
    except StateError as error:
        raise FigureError(f"{path}: {error}") from error

    data_directory = sources.parent / "data"
    data_directory.mkdir(parents=True, exist_ok=True)
    copy = data_directory / path.name
    if not copy.is_file() or copy.read_bytes() != data:
        copy.write_bytes(data)

    rows = []
    interval_index = 0
    for name, launches in _group_launches(trace["launches"]).items():
        intervals = []
        for launch in launches:
            interval_index += 1
            intervals.append(
                {
                    "id": f"i{interval_index:04d}",
                    "start_ns": launch["start_ns"],
                    "end_ns": launch["end_ns"],
                    "kind": "tensor",
                    "evidence": "observed_activity",
                }
            )
        count = len(intervals)
        rows.append(
            {
                "label": f"{name} ({count} launch{'es' if count != 1 else ''})",
                "status": "captured",
                "intervals": intervals,
            }
        )
    inference = gates.policy_of(state)["workload"].get("mode") == "inference"
    step_label = "inference step" if inference else "decode step"
    metric = "Device timeline" if inference else THROUGHPUT_METRIC
    document = _base(
        state,
        "graph",
        snapshot,
        sources,
        title=f"Device timeline of one {step_label}",
        metric=metric,
        unit="ns",
        x_axis="revision",
        invocation=f"loop-{profile.get('loop')}-step-{trace['step']}",
        timebase={
            "source": trace["clock"]["source"],
            "resolution_ns": trace["clock"]["resolution_ns"],
            "alignment": "validated_common",
        },
        scope="whole_model",
        window_ns=list(trace["window_ns"]),
        rows=rows,
    )
    document["provenance"].append(
        {"path": Path("..", "data", copy.name).as_posix(), "sha256": _sha256(data)}
    )
    return document


def _group_launches(launches: Sequence[Mapping[str, Any]]) -> dict[str, list[Mapping[str, Any]]]:
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for launch in launches:
        grouped.setdefault(str(launch["name"]), []).append(launch)
    return grouped


def _probed_unavailable_backends(
    state: Mapping[str, Any], sota: Mapping[str, Any] | None
) -> list[tuple[str, None, str]]:
    if not isinstance(sota, Mapping):
        return []
    job_id = str(sota.get("job") or "").strip()
    if not job_id:
        return []
    job = ((state.get("jobs") or {}).get(job_id)) or {}
    job_dir_text = str(job.get("job_file") or "").strip()
    if not job_dir_text:
        return []
    job_dir = Path(job_dir_text)
    if not job_dir.is_dir():
        return []
    skip = {"job.json", "done.json", "command.json", "runs.json", "result.json"}
    extra: list[tuple[str, None, str]] = []
    seen_labels: set[str] = set()
    for candidate in sorted(job_dir.glob("*.json")):
        if candidate.name in skip:
            continue
        try:
            if candidate.stat().st_size > 2 * 1024 * 1024:
                continue
            doc = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(doc, Mapping):
            continue
        revisions = doc.get("revisions") if isinstance(doc.get("revisions"), Mapping) else {}
        for backend_name, rev in sorted(revisions.items()):
            probe = doc.get(backend_name)
            if not isinstance(probe, Mapping):
                continue
            if probe.get("status") not in {"unsupported", "unavailable"} and not probe.get("exit_code"):
                continue
            short_rev = str(rev)[:8] if isinstance(rev, str) and rev else ""
            label = f"{backend_name}@{short_rev}" if short_rev and "@" not in str(backend_name) else str(backend_name)
            if label in seen_labels:
                continue
            seen_labels.add(label)
            arch = probe.get("gguf_architecture")
            exit_code = probe.get("exit_code")
            reason_detail = _clean_note(probe.get("reason") or f"{backend_name} E2E unsupported")
            prefix = f"{label} E2E unsupported"
            if arch:
                prefix += f" on {arch}"
            if exit_code is not None:
                prefix += f" (exit {exit_code})"
            extra.append((label, None, f"{prefix}: {reason_detail}"))
    return extra


def _matching_verified_measurement(state: Mapping[str, Any], digest: str) -> Mapping[str, Any] | None:
    measurements = state.get("measurements") or {}
    pool: list[Any] = [
        measurements.get("best"),
        *reversed(measurements.get("candidates") or []),
        measurements.get("baseline"),
    ]
    for item in pool:
        if (
            isinstance(item, Mapping)
            and _measured(item)
            and item.get("numerics") != "fail"
            and item.get("artifact_sha256") == digest
        ):
            return item
    return None


def _operator_latency(state: Mapping[str, Any], snapshot: Path, sources: Path) -> dict[str, Any] | None:
    profile = state.get("profile")
    if not isinstance(profile, Mapping) or not profile.get("path"):
        return None
    path = Path(str(profile["path"]))
    if not path.is_file():
        return None
    try:
        data = path.read_bytes()
        normalized = profile_mod.normalize_profile(json.loads(data.decode("utf-8")))
    except (OSError, ValueError, StateError):
        return None
    if not normalized.get("operators"):
        return None
    matched = _matching_verified_measurement(state, str(normalized["artifact"]["sha256"]))
    if matched is None:
        return None

    data_directory = sources.parent / "data"
    data_directory.mkdir(parents=True, exist_ok=True)
    copy = data_directory / "operator-profile.json"
    if not copy.is_file() or copy.read_bytes() != data:
        copy.write_bytes(data)

    measurement_id = str(matched["id"])
    steps = int(normalized["steps"])
    rows = [
        {
            "label": str(op["name"]),
            "operator": str(op["name"]),
            "value": float(op["device_ms"]) / steps,
            "status": "measured",
            "measurement_ids": [measurement_id],
        }
        for op in normalized["operators"]
    ]
    document = _base(
        state,
        "operators",
        snapshot,
        sources,
        title="Per-operator device time",
        metric="Mean device time per decode step",
        unit="ms",
        sort_by="value_desc",
        aggregation=f"Summed device time per operator across {steps} profiled step(s), divided by the number of steps.",
        measurement_ids=[measurement_id],
        rows=rows,
    )
    document["provenance"].append(
        {"path": Path("..", "data", copy.name).as_posix(), "sha256": _sha256(data)}
    )
    return document


def derive(state: Mapping[str, Any], snapshot: Path, sources: Path) -> dict[str, dict[str, Any]]:
    """``{name: source}`` for every figure the state supports."""

    derived: dict[str, dict[str, Any]] = {}
    history = _history(state, snapshot, sources)
    if history is not None:
        derived["history"] = history
    derived.update(_comparisons(state, snapshot, sources))
    for name, builder in (
        ("operator-latency", _operator_latency),
        ("graph-trace", _graph_trace),
    ):
        document = builder(state, snapshot, sources)
        if document is not None:
            derived[name] = document
    derived.update(_kernels(state, snapshot, sources))
    derived.update(_kernel_swimlanes(state, sources))
    return derived


# ---------------------------------------------------------------------------
# dashboard


def _cell(value: Any) -> str:
    return str(value if value is not None else "—").replace("|", "\\|").replace("\n", " ")


def dashboard(state: Mapping[str, Any], figures: Sequence[str]) -> str:
    """The Markdown dashboard: derived, never edited, rebuilt on every collect."""

    from flagmega.optimize import brief as brief_mod

    policy = gates.policy_of(state)
    unit = policy["unit"]
    measurements = state["measurements"]
    lines = [
        f"# {state.get('task')} — optimization dashboard",
        "",
        "Generated by `flagmega opt figures collect` from the run state; do not edit by hand.",
        "",
        f"- phase: **{state.get('phase')}**" + (f" / {state['stage']}" if state.get("stage") else ""),
        f"- revision: {state.get('revision')} (updated {state.get('updated_at')})",
        f"- metric: {policy['metric']} ({unit}, {policy['direction']} is better) at {policy['boundary']}",
        f"- next: {brief_mod.next_action(state)}",
        "",
        "## End to end",
        "",
        "| Measurement | Value | Runs | Status | Id |",
        "| --- | --- | --- | --- | --- |",
    ]
    for label, item in (("baseline", measurements.get("baseline")), ("best", measurements.get("best")),
                        ("SOTA", measurements.get("sota_e2e"))):
        if isinstance(item, Mapping):
            lines.append(
                f"| {label} | {_cell(item.get('value'))} {unit} | {_cell(item.get('runs'))} | "
                f"{_cell(item.get('status'))} | {_cell(item.get('id'))} |"
            )
        else:
            lines.append(f"| {label} | — | — | not recorded | — |")
    rows = [
        gates.kernel_row(state, kernel_id, record) for kernel_id, record in sorted(kernel_records(state).items())
    ]
    if rows:
        lines += ["", "## Kernels", "", "| Kernel | Status | Detail |", "| --- | --- | --- |"]
        lines += [f"| {_cell(row['id'])} | {_cell(row['status'])} | {_cell(row['detail'])} |" for row in rows]
    history = state.get("history") or []
    if history:
        lines += ["", "## Big loops", "", "| Loop | Phase | Outcome | Best after | Rationale |",
                  "| --- | --- | --- | --- | --- |"]
        lines += [
            f"| {_cell(entry.get('loop'))} | {_cell(entry.get('phase'))} | {_cell(entry.get('outcome'))} | "
            f"{_cell(entry.get('best_after'))} | {_cell(entry.get('rationale'))} |"
            for entry in history
        ]
    jobs = state.get("jobs") or {}
    if jobs:
        lines += ["", "## Jobs", "", "| Job | Kind | Label | Status |", "| --- | --- | --- | --- |"]
        lines += [
            f"| {_cell(job_id)} | {_cell(record.get('action'))} | {_cell(record.get('label'))} | "
            f"{_cell(record.get('status'))} |"
            for job_id, record in sorted(jobs.items())
        ]
    if figures:
        lines += ["", "## Figures", ""] + [f"- [{name}]({name}.svg)" for name in figures]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# collect


def collect(work_dir: str | Path) -> dict[str, Any]:
    """Freeze the state, derive and render every figure, and rebuild the dashboard."""

    state = state_mod.load_state(work_dir)
    if state is None:
        raise StateError("no run state yet; record the baseline first")
    # Hash what the figures boundary will read back, before derived timing
    # evidence is attached to the in-memory copy.
    digest = state_mod.figures_digest(state)
    state_mod.attach_timing_evidence(state)
    directory = figures_dir(work_dir)
    sources = directory / "sources"
    sources.mkdir(parents=True, exist_ok=True)
    snapshot = _snapshot(directory, state)
    rendered = []
    keep_sources: set[Path] = set()
    keep_svgs: set[Path] = set()
    keep_data: set[Path] = set()
    data_root = (directory / "data").resolve()
    for name, document in derive(state, snapshot, sources).items():
        source = sources / f"{name}.json"
        source.write_text(json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        svg_path = render_source(source, directory / f"{name}.svg")
        keep_sources.add(source.resolve())
        keep_svgs.add(svg_path.resolve())
        for pin in _provenance(source):
            pinned = (source.parent / str(pin.get("path") or "")).resolve()
            if pinned.is_relative_to(data_root):
                keep_data.add(pinned)
        rendered.append({"name": name, "source": str(source), "svg": str(svg_path)})
    _prune_bundle(
        directory,
        keep_snapshots={snapshot.resolve()},
        keep_sources=keep_sources,
        keep_svgs=keep_svgs,
        keep_data=keep_data,
    )
    board = directory / "dashboard.md"
    board.write_text(dashboard(state, [item["name"] for item in rendered]), encoding="utf-8")
    # The manifest is how the figures boundary knows the bundle still describes
    # the run: it is written last, so a half-written bundle never passes.
    manifest = {
        "schema": "flagmega.optimize-figures/v1",
        "digest": digest,
        "revision": state.get("revision"),
        "snapshot": str(snapshot),
        "dashboard": str(board),
        "figures": [item["name"] for item in rendered],
    }
    (directory / "HEAD.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return {
        "snapshot": str(snapshot),
        "revision": state.get("revision"),
        "figures": rendered,
        "dashboard": str(board),
    }


def _prune_bundle(
    directory: Path,
    *,
    keep_snapshots: set[Path],
    keep_sources: set[Path],
    keep_svgs: set[Path],
    keep_data: set[Path],
) -> list[str]:
    removed: list[str] = []
    for candidate in (
        sorted((directory / "snapshots").glob("state-*.json")) if (directory / "snapshots").is_dir() else ()
    ):
        if candidate.resolve() not in keep_snapshots:
            candidate.unlink(missing_ok=True)
            removed.append(str(candidate))
    for candidate in sorted((directory / "sources").glob("*.json")) if (directory / "sources").is_dir() else ():
        if candidate.resolve() not in keep_sources:
            candidate.unlink(missing_ok=True)
            removed.append(str(candidate))
    for candidate in sorted(directory.glob("*.svg")) if directory.is_dir() else ():
        if candidate.resolve() not in keep_svgs:
            candidate.unlink(missing_ok=True)
            removed.append(str(candidate))
    for candidate in sorted((directory / "data").glob("*.json")) if (directory / "data").is_dir() else ():
        if candidate.resolve() not in keep_data:
            candidate.unlink(missing_ok=True)
            removed.append(str(candidate))
    return removed


def publish(work_dir: str | Path, output: str | Path | None = None, *, clean: bool = True) -> dict[str, Any]:
    """Collect the run's figures, then copy one self-contained bundle to ``output``.

    The bundle keeps the ``sources/<name>.json`` and ``../snapshots/state-*.json``
    layout, because every source pins the frozen state it was derived from; the
    renderer reproduces each SVG from the bundle alone, wherever it lives.  The
    same state copies the same bytes. The run's Git ignore rules keep the
    JSON provenance local while allowing the rendered SVGs into the report.
    When ``clean`` is true (the default), stale snapshots, sources, SVGs, and data
    files from earlier runs in ``output`` are removed.
    """

    root = Path(work_dir)
    target = root / FIGURES_DIR if output is None else Path(output)
    for probe in (target / "sources" / "figure.json", target / "snapshots" / "state.json"):
        if _protected_output(probe):
            raise FigureError("the output would write the run state; figures belong under optimize/figures")
    if target.exists() and not target.is_dir():
        raise FigureError(f"{target}: the output must be a directory")
    report = collect(root)
    snapshot = Path(report["snapshot"])
    data_root = (figures_dir(root) / "data").resolve()
    snap_dst = target / "snapshots" / snapshot.name
    pairs = [(snapshot, snap_dst)]
    keep_sources: set[Path] = set()
    keep_svgs: set[Path] = set()
    keep_data: set[Path] = set()
    for item in report["figures"]:
        source, svg = Path(item["source"]), Path(item["svg"])
        src_dst = target / "sources" / source.name
        svg_dst = target / svg.name
        pairs.append((source, src_dst))
        pairs.append((svg, svg_dst))
        keep_sources.add(src_dst.resolve())
        keep_svgs.add(svg_dst.resolve())
        for pin in _provenance(source):
            pinned = (source.parent / str(pin.get("path") or "")).resolve()
            try:
                relative = pinned.relative_to(data_root)
            except ValueError:
                continue
            data_dst = target / "data" / relative
            pairs.append((pinned, data_dst))
            keep_data.add(data_dst.resolve())
    files = []
    for source_path, destination in pairs:
        if destination.resolve() == source_path.resolve():
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(source_path.read_bytes())
        files.append(str(destination))
    removed: list[str] = []
    if clean and target.resolve() != figures_dir(root).resolve():
        removed = _prune_bundle(
            target,
            keep_snapshots={snap_dst.resolve()},
            keep_sources=keep_sources,
            keep_svgs=keep_svgs,
            keep_data=keep_data,
        )
    return {
        "output": str(target),
        "snapshot": str(snap_dst),
        "figures": [item["name"] for item in report["figures"]],
        "files": files,
        **({"removed": removed} if removed else {}),
    }


_REPORT_FIGURE_LINK = re.compile(r"\((?:\./)?figures/([A-Za-z0-9._-]+)\.svg\)")


def verify_report_figures(report_path: str | Path, bundle_dir: str | Path | None = None) -> list[str]:
    """Check a published ``figures/`` bundle and every ``figures/<name>.svg`` a report embeds."""

    report = Path(report_path).expanduser().resolve()
    if not report.is_file():
        return [f"{report}: report file is missing"]
    try:
        text = report.read_text(encoding="utf-8")
    except OSError as error:
        return [f"{report}: cannot read report ({error})"]

    referenced = sorted(set(_REPORT_FIGURE_LINK.findall(text)))
    bundle = Path(bundle_dir).expanduser().resolve() if bundle_dir is not None else (report.parent / FIGURES_DIR)
    problems: list[str] = []

    if not bundle.is_dir():
        if referenced:
            problems.append(
                f"{bundle}: report embeds {', '.join(referenced)}, but the published figures bundle is missing; "
                "run `flagmega opt figures publish`"
            )
        return problems

    snapshots = sorted((bundle / "snapshots").glob("state-*.json")) if (bundle / "snapshots").is_dir() else []
    if len(snapshots) > 1:
        problems.append(
            f"{bundle / 'snapshots'}: holds {len(snapshots)} mixed state snapshots "
            f"({', '.join(p.name for p in snapshots)}); run `flagmega opt figures publish --clean`"
        )

    sources = sorted((bundle / "sources").glob("*.json")) if (bundle / "sources").is_dir() else []
    svgs = {path.stem: path for path in sorted(bundle.glob("*.svg"))}
    source_stems = {path.stem for path in sources}
    for orphan_svg in sorted(set(svgs) - source_stems):
        problems.append(f"{bundle / f'{orphan_svg}.svg'}: orphan SVG without sources/{orphan_svg}.json")

    for src in sources:
        svg = bundle / f"{src.stem}.svg"
        if not svg.is_file():
            problems.append(f"{svg}: missing rendered SVG for {src.name}")
            continue
        try:
            expected_svg = _validated_svg(src).encode("utf-8")
        except FigureError as error:
            problems.append(str(error))
            continue
        if svg.read_bytes() != expected_svg:
            problems.append(f"{svg}: on-disk SVG differs from {src.name}; re-run `flagmega opt figures publish`")

    for name in referenced:
        if not (bundle / f"{name}.svg").is_file() or not (bundle / "sources" / f"{name}.json").is_file():
            problems.append(
                f"report embeds figures/{name}.svg, which is missing from {bundle}; "
                "update the report links or run `flagmega opt figures publish`"
            )
    return problems
