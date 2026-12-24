# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""``flagmega opt figures``: figures and the dashboard are derived, never typed.

Every value a collected figure draws must be a verified measurement in the
frozen state snapshot the figure pins, under that measurement's id; an
unverified or numerically failed result never reaches a figure.
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

import flagmega.cli as cli
from flagmega.optimize import figures
from flagmega.optimize import gates
from flagmega.optimize.errors import FigureError
from flagmega.optimize import state as state_mod
from flagmega.optimize.render import workspace as renderer


def _collected(h) -> dict:
    report = figures.collect(h.work)
    return {item["name"]: json.loads(Path(item["source"]).read_text(encoding="utf-8")) for item in report["figures"]}


def _snapshot(source: dict, sources_dir: Path) -> dict:
    [pin] = [item for item in source["provenance"] if "snapshots/" in str(item.get("path", ""))]
    path = (sources_dir / pin["path"]).resolve()
    assert renderer.sha(path) == pin["sha256"]
    return json.loads(path.read_text(encoding="utf-8"))


def _measurements(state: dict) -> dict[str, dict]:
    pool = [state["measurements"].get("baseline"), state["measurements"].get("sota_e2e")]
    pool += state["measurements"].get("candidates") or []
    records = {**(state.get("kernel_archive") or {}), **(state.get("kernels") or {})}
    for record in records.values():
        pool += [record.get("sota"), *(record.get("results") or [])]
    return {item["id"]: item for item in pool if isinstance(item, dict)}


def _tree(root: Path) -> dict[str, bytes]:
    """Every file under ``root`` by its relative path, for byte-for-byte comparisons."""

    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _two_loops(harness):
    """Two closed loops: g001 gains, g002 lands inside the noise band; the target stays out of reach."""

    h = harness(goal={"target": 60.0}, stop={"target_metric": 60.0})
    h.baseline()
    h.sota_e2e()
    h.begin()
    h.loop(value=38.0)
    h.close("s1_pass")
    h.loop(kernel="k_mlp", value=38.3, hours=1)
    h.close("continue", hours=1)
    return h


@pytest.fixture
def worker_work(harness, monkeypatch):
    worker = harness()
    worker.apply({"type": "record_job", "job_id": "job-self", "action": "command"})
    monkeypatch.chdir(worker.work)
    monkeypatch.setenv("FLAGMEGA_JOB_ID", "job-self")
    monkeypatch.setenv("FLAGMEGA_WORK_DIR", str(worker.work))
    monkeypatch.setenv("FLAGMEGA_OPT_WORK_DIR", str(worker.work))
    return worker.work


def test_a_kernel_moved_to_the_archive_keeps_its_figure(harness) -> None:
    """A new plan moves earlier kernels to the archive; their reports must not vanish."""

    h = _two_loops(harness)
    state = state_mod.load_state(h.work)
    assert "k_attn" in state["kernel_archive"] and "k_attn" not in state["kernels"]
    collected = _collected(h)
    assert "kernel-k_attn" in collected
    assert collected["kernel-k_attn"]["rows"][1]["measurement_ids"] == ["k_attn-result-1"]


def test_collect_derives_every_value_from_the_pinned_snapshot(harness) -> None:
    h = _two_loops(harness)
    sources_dir = figures.figures_dir(h.work) / "sources"
    collected = _collected(h)
    assert set(collected) == {
        "history",
        "comparison",
        "operator-latency",
        "kernel-k_attn",
        "kernel-k_mlp",
        "graph-trace",
        "kernel-swimlane-k_attn",
        "kernel-swimlane-k_mlp",
    }

    for name, source in collected.items():
        figures.validate_source(sources_dir / f"{name}.json")
        assert (figures.figures_dir(h.work) / f"{name}.svg").is_file()
        if name in {"graph-trace", "operator-latency"} or name.startswith("kernel-swimlane-"):
            # The graph trace draws the launches pinned with the profile,
            # operator-latency draws per-operator device_ms/step validated by
            # _check_profile_rows, and a swimlane draws one kernel's pinned
            # program lifetimes.
            continue
        snapshot = _snapshot(source, sources_dir)
        assert snapshot["revision"] == state_mod.load_state(h.work)["revision"]
        recorded = _measurements(snapshot)
        for row in source["rows"]:
            if row.get("value") is None:
                assert row["reason"], name
                continue
            [measurement_id] = row["measurement_ids"]
            measurement = recorded[measurement_id]
            assert measurement["status"] == "verified"
            derivation = row.get("derivation")
            if derivation is None:
                assert row["value"] == pytest.approx(measurement["value"]), (name, row)
            else:
                assert derivation["source_value"] == pytest.approx(measurement["value"])
                rates = [
                    derivation["tokens_per_step"] * 1000.0 / ms for ms in measurement["runs_ms"]
                ]
                assert row["value"] == pytest.approx(
                    gates.summarize(rates, derivation["statistic"])
                ), (name, row)


def test_history_marks_a_gain_inside_the_noise_as_no_gain(harness) -> None:
    h = _two_loops(harness)
    history = _collected(h)["history"]
    assert [(row["point_id"], row["value"], row["status"]) for row in history["rows"]] == [
        ("baseline", 20.0, "measured"),
        ("g001", 38.0, "achieved"),
        ("g002", 38.3, "no_gain"),
    ]
    [milestone] = history["milestones"]
    assert (milestone["baseline_value"], milestone["value"]) == (20.0, 38.0)
    assert history["template_binding"]["template_id"] == "history"
    assert [row["point_id"] for row in history["revision_table"]] == ["baseline", "g001", "g002"]
    svg = (figures.figures_dir(h.work) / "history.svg").read_text(encoding="utf-8")
    assert "Main optimization" in svg


def test_history_svg_renders_per_loop_optimization_highlights(harness) -> None:
    h = harness(goal={"target": 60.0}, stop={"target_metric": 60.0})
    h.baseline(note="Default 32-CTA SIMT megakernel baseline")
    h.sota_e2e()
    h.begin()
    h.start()
    h.profile(hotspots=["k_glu"])
    h.advance("GRAPH_PLAN")
    h.analysis()
    h.plan([h.plan_kernel("k_glu")])
    h.advance("KERNEL_LOOPS")
    h.kernel_result("k_glu", 0.7, note="Zero-SMEM warp-per-row DP4A SwiGLU")
    h.kernel_trace("k_glu")
    h.advance("INTEGRATE")
    h.artifact()
    h.advance("VERIFY_MEASURE")
    h.candidate(42.0, note="S1 ordinary multi-CTA + transactional GDN commit")
    h.advance("DECIDE")
    h.close("s1_pass")

    figures.collect(h.work)
    svg = (figures.figures_dir(h.work) / "history.svg").read_text(encoding="utf-8")
    assert "Main optimization" in svg
    assert "Default 32-CTA SIMT megakernel baseline" in svg
    assert "S1 ordinary multi-CTA + transactional GDN commit" in svg
    assert "Zero-SMEM warp-per-row DP4A SwiGLU" in svg


def test_comparison_plots_only_final_flagmega_against_sota(harness) -> None:
    h = _two_loops(harness)
    collected = _collected(h)
    assert "backend-comparison" not in collected
    comparison = collected["comparison"]
    assert comparison["frameworks"] == ["FlagMega", "SOTA"]
    labels = [row["label"] for row in comparison["rows"]]
    assert labels == ["FlagMega", "SOTA"]
    assert all("baseline" not in label.lower() and "g00" not in label.lower() for label in labels)


def test_comparison_expands_per_mtp_scenarios_and_verifies_round_mean_provenance(harness, capsys) -> None:
    h = harness(goal={"target": 90.0}, stop={"target_metric": 90.0})
    h.baseline(value=10.0, runs_ms=[100.0, 100.0, 100.0])
    # SOTA across mtp=1,2: round means = (25 + 15)/2 = 20 ms
    h.sota_e2e(value=80.0, runs_ms=[20.0, 20.0, 20.0], software="llama.cpp@aa631e0")
    sota_job = state_mod.load_state(h.work)["measurements"]["sota_e2e"]["job"]
    sota_dir = Path(state_mod.load_state(h.work)["jobs"][sota_job]["job_file"])
    (sota_dir / "sota_e2e_mtp.json").write_text(
        json.dumps(
            {
                "revisions": {"strata": "379f0950"},
                "strata": {"status": "unsupported", "exit_code": 2, "reason": "dense qwen35 unsupported"},
                "per_k": {
                    "1": [
                        {"run_idx": 0, "ms_per_token": 25.0},
                        {"run_idx": 1, "ms_per_token": 25.0},
                        {"run_idx": 2, "ms_per_token": 25.0},
                    ],
                    "2": [
                        {"run_idx": 0, "ms_per_token": 15.0},
                        {"run_idx": 1, "ms_per_token": 15.0},
                        {"run_idx": 2, "ms_per_token": 15.0},
                    ],
                },
            }
        ),
        encoding="utf-8",
    )
    h.begin()
    # Best across mtp=1,2: round means = (20 + 10)/2 = 15 ms
    h.loop(value=91.0, runs_ms=[15.0, 15.0, 15.0])
    best_job = state_mod.load_state(h.work)["measurements"]["best"]["job"]
    best_dir = Path(state_mod.load_state(h.work)["jobs"][best_job]["job_file"])
    (best_dir / "detail.json").write_text(
        json.dumps(
            {
                "measurements": [
                    {"mtp": 1, "run": 0, "ms_per_token": 20.0},
                    {"mtp": 1, "run": 1, "ms_per_token": 20.0},
                    {"mtp": 1, "run": 2, "ms_per_token": 20.0},
                    {"mtp": 2, "run": 0, "ms_per_token": 10.0},
                    {"mtp": 2, "run": 1, "ms_per_token": 10.0},
                    {"mtp": 2, "run": 2, "ms_per_token": 10.0},
                ]
            }
        ),
        encoding="utf-8",
    )
    h.close("s2_done" if state_mod.load_state(h.work)["phase"] == "S2" else "s1_pass")

    comparison = _collected(h)["comparison"]
    assert comparison["scenarios"] == ["mtp=1", "mtp=2"]
    assert comparison["frameworks"] == ["FlagMega", "llama.cpp@aa631e0", "strata@379f0950"]
    by_cell = {(r["scenario"], r["label"]): r for r in comparison["rows"]}
    assert by_cell[("mtp=1", "FlagMega")]["value"] == pytest.approx(50.0)
    assert by_cell[("mtp=2", "FlagMega")]["value"] == pytest.approx(100.0)
    assert by_cell[("mtp=1", "llama.cpp@aa631e0")]["value"] == pytest.approx(40.0)
    assert by_cell[("mtp=2", "llama.cpp@aa631e0")]["value"] == pytest.approx(1000.0 / 15.0)
    assert by_cell[("mtp=1", "strata@379f0950")]["value"] is None

    # Tampering with a scenario value in comparison.json must be rejected by render.
    source = figures.figures_dir(h.work) / "sources" / "comparison.json"
    tampered = json.loads(source.read_text(encoding="utf-8"))
    tampered["rows"][0]["value"] = 55.0
    source.write_text(json.dumps(tampered), encoding="utf-8")
    assert cli.main(["opt", "figures", "render", "--source", str(source)]) == 40
    assert "derived throughput" in capsys.readouterr().err


def _record_dual_phase_timings(state):
    scenarios = (("prefill", ("pp64", "pp128", "pp256", "pp512")),
                 ("decode", ("tg128@d64", "tg128@d128", "tg128@d256", "tg128@d512")))
    extras = {
        "a": "External backend A with a long build description, source revision, toolchain version and benchmark configuration",
        "b": "External backend B with a long build description, source revision, toolchain version and benchmark configuration",
    }
    for kind in ("best", "sota_e2e"):
        item = state["measurements"][kind]
        runs = item["runs_ms"]
        grid = {}
        for phase, names in scenarios:
            for idx, name in enumerate(reversed(names)):
                times = [ms * (idx + 1) * (0.1 if phase == "prefill" else 1) for ms in runs]
                grid[name] = {"runs_ms": times, "runs": [999.0] * len(runs)}
        primary = "tg128@d512"
        grid[primary] = {"runs": [1000.0 / ms for ms in runs]}
        grid["pp512+tg128"] = {"runs_ms": runs}
        directory = Path(state["jobs"][item["job"]]["job_file"])
        path = directory / ("runs.json" if kind == "sota_e2e" else "timing.json")
        doc = json.loads(path.read_text()) if path.exists() else {}
        doc["scenarios"] = grid
        if kind == "sota_e2e":
            doc["all_stacks"] = {
                "selected": {"label": "Selected alias", "software": "SOTA", "scenarios": grid},
                "duplicate": {"label": "SOTA", "scenarios": grid},
                **{
                    key: {
                        "label": label,
                        "software": f"stack-{key}@abcdef0",
                        "scenarios": {
                            name: {"runs": [1000.0 / (ms * (idx + 2)) for ms in cell["runs_ms"]]}
                            if "runs_ms" in cell else {"runs": [rate / (idx + 2) for rate in cell["runs"]]}
                            for name, cell in grid.items()
                        },
                    }
                    for idx, (key, label) in enumerate(extras.items())
                },
            }
            doc["selected_stack"] = "selected"
        path.write_text(json.dumps(doc), encoding="utf-8")
    return dict(scenarios), list(extras.values())


def test_dual_phase_comparisons_verify_every_framework(harness, capsys, tmp_path) -> None:
    h = _two_loops(harness)
    state = state_mod.load_state(h.work)
    scenarios, extras = _record_dual_phase_timings(state)
    collected = _collected(h)
    assert "comparison" not in collected
    directory = figures.figures_dir(h.work)
    for phase, names in scenarios.items():
        name = f"comparison-{phase}"
        doc = collected[name]
        assert (doc["title"], doc["metric"], doc["unit"], doc["x_axis"]) == (
            f"{phase.title()} backend comparison", f"{phase.title()} throughput", "tokens/s", "scenario"
        )
        assert doc["scenarios"] == list(names)
        assert doc["frameworks"] == ["FlagMega", "SOTA", *extras]
        assert len(doc["rows"]) == 16
        breakdown = json.loads((directory / "data" / f"{name}-scenarios.json").read_text())
        assert breakdown["phase"] == phase
        assert set(breakdown["extra_frameworks"]) == set(extras)
        for kind in ("best", "sota_e2e"):
            item = state["measurements"][kind]
            entry = breakdown["measurements"][item["id"]]
            assert entry["aggregation"] == "primary_scenario_ms"
            assert entry["primary_scenario"] == "tg128@d512"
            assert entry["primary_runs_ms"] == pytest.approx(item["runs_ms"])
        source = directory / "sources" / f"{name}.json"
        svg = ET.parse(directory / f"{name}.svg")
        assert len(svg.findall(".//{*}rect/{*}title")) == 16
        text_nodes = svg.findall(".//{*}text")
        assert len({text.get("y") for text in text_nodes if text.text in doc["frameworks"]}) > 1
        value_labels = [
            text for text in text_nodes if text.get("text-anchor") == "middle"
            and text.text in {f"{row['value']:.4g}" for row in doc["rows"]}
        ]
        assert len(value_labels) == 16
        right_edge = 0
        for text in sorted(value_labels, key=lambda node: float(node.get("x"))):
            center = float(text.get("x"))
            half_width = .65 * int(text.get("font-size")) * len(text.text) / 2
            assert center - half_width > right_edge
            right_edge = center + half_width
        for index, row in enumerate(doc["rows"]):
            item = state["measurements"]["best" if row["label"] == "FlagMega" else "sota_e2e"]
            slowdown = (["FlagMega", "SOTA", *extras].index(row["label"]) or 1)
            scale = len(names) - names.index(row["scenario"])
            if phase == "prefill":
                scale *= 0.1
            expected = gates.summarize([1000.0 / (ms * scale * slowdown) for ms in item["runs_ms"]])
            assert row["value"] == pytest.approx(expected)
            tampered = json.loads(json.dumps(doc))
            tampered["rows"][index]["value"] += 1
            source.write_text(json.dumps(tampered), encoding="utf-8")
            output = tmp_path / "tampered.svg"
            assert cli.main(["opt", "figures", "render", "--source", str(source), "--output", str(output)]) == 40
            assert "derived throughput" in capsys.readouterr().err
            assert not output.exists()
        tampered = json.loads(json.dumps(doc))
        primary, extra = tampered["rows"][1:3]
        extra["value"] = primary["value"]
        extra["derivation"]["scenario_runs_ms"] = primary["derivation"]["scenario_runs_ms"]
        source.write_text(json.dumps(tampered), encoding="utf-8")
        assert cli.main(["opt", "figures", "render", "--source", str(source)]) == 40
        assert "disagrees with pinned breakdown" in capsys.readouterr().err


def test_publish_clean_replaces_legacy_comparison(harness, tmp_path, capsys) -> None:
    h = _two_loops(harness)
    state = state_mod.load_state(h.work)
    output = tmp_path / "bundle"
    command = ["opt", "figures", "publish", "--work-dir", str(h.work), "--output", str(output), "--clean", "--json"]
    assert cli.main(command) == 0
    assert (output / "comparison.svg").is_file()
    capsys.readouterr()
    _record_dual_phase_timings(state)
    assert cli.main(command) == 0
    report = json.loads(capsys.readouterr().out)
    assert str(output / "comparison.svg") in report["removed"]
    assert not (output / "comparison.svg").exists()
    assert not (output / "sources" / "comparison.json").exists()
    for phase in ("prefill", "decode"):
        name = f"comparison-{phase}"
        source = output / "sources" / f"{name}.json"
        redrawn = tmp_path / f"{name}.svg"
        assert cli.main(["opt", "figures", "render", "--source", str(source), "--output", str(redrawn)]) == 0
        assert redrawn.read_bytes() == (output / redrawn.name).read_bytes()


def test_phased_breakdown_checks_single_scenario_and_primary_provenance(harness, tmp_path) -> None:
    h = _two_loops(harness)
    state = state_mod.load_state(h.work)
    best = state["measurements"]["best"]
    directory = Path(state["jobs"][best["job"]]["job_file"])
    timing = directory / "scenarios.json"
    timings = {
        "short prompt": {"phase": "prefill", "runs_ms": [1.0] * len(best["runs_ms"])},
        "generation": {"phase": "decode", "runs_ms": best["runs_ms"]},
        "prefill+decode": {"phase": "decode", "runs_ms": best["runs_ms"]},
    }
    timing.write_text(json.dumps({"scenarios": timings}), encoding="utf-8")
    collected = _collected(h)
    assert collected["comparison-prefill"]["scenarios"] == ["short prompt"]
    assert collected["comparison-decode"]["scenarios"] == ["generation"]
    directory = figures.figures_dir(h.work)
    for phase, field in (("prefill", "primary_runs_ms"), ("decode", "scenarios")):
        breakdown_path = directory / "data" / f"comparison-{phase}-scenarios.json"
        breakdown = json.loads(breakdown_path.read_text())
        entry = breakdown["measurements"][best["id"]]
        runs = entry[field] if field == "primary_runs_ms" else entry[field]["generation"]["runs_ms"]
        runs[0] *= 2
        with pytest.raises(FigureError, match="disagrees with measurement"):
            figures._validate_scenario_breakdown(breakdown, {best["id"]: best}, tmp_path / "source.json")

    timings["generation"]["runs_ms"] = [run * 2 for run in best["runs_ms"]]
    timing.write_text(json.dumps({"scenarios": timings}), encoding="utf-8")
    collected = _collected(h)
    assert "comparison" in collected
    assert "comparison-prefill" not in collected
    assert "comparison-decode" not in collected


def test_an_unverified_or_failed_result_never_reaches_a_figure(harness) -> None:
    h = harness()
    h.baseline()
    h.sota_e2e()
    h.begin()
    h.to_kernel_loops([h.plan_kernel("k_attn")])
    h.kernel_result("k_attn", 0.5, numerics="fail")
    h.kernel_result("k_attn", 0.4, status="provisional")
    collected = _collected(h)
    kernel = collected["kernel-k_attn"]
    values = {row["label"]: row.get("value") for row in kernel["rows"]}
    assert values == {"SOTA": 1.0, "FlagMega best": None}
    for source in collected.values():
        for row in source["rows"]:
            assert row.get("value") not in (0.5, 0.4)


def test_without_a_baseline_only_the_dashboard_is_written(harness) -> None:
    h = harness()
    h.apply({"type": "record_job", "job_id": "j1", "action": "command", "pid": 2**31 - 1})
    report = figures.collect(h.work)
    assert report["figures"] == []
    board = Path(report["dashboard"]).read_text(encoding="utf-8")
    assert "| baseline | — | — | not recorded | — |" in board
    assert "| j1 | command |" in board


def test_the_dashboard_quotes_the_state(harness) -> None:
    h = _two_loops(harness)
    report = figures.collect(h.work)
    board = Path(report["dashboard"]).read_text(encoding="utf-8")
    state = state_mod.load_state(h.work)
    assert f"- revision: {state['revision']}" in board
    assert "| best | 38.0 tokens/s |" in board
    assert "| g002 | S2 | continue | 38.0 |" in board
    assert "- [history](history.svg)" in board
    assert board.splitlines()[2].startswith("Generated by `flagmega opt figures collect`")


def test_collect_is_reproducible(harness) -> None:
    h = _two_loops(harness)
    first = figures.collect(h.work)
    svgs = {item["name"]: Path(item["svg"]).read_bytes() for item in first["figures"]}
    second = figures.collect(h.work)
    assert first["snapshot"] == second["snapshot"]
    assert {item["name"]: Path(item["svg"]).read_bytes() for item in second["figures"]} == svgs


def test_the_cli_collects_and_renders(harness, capsys, worker_work) -> None:
    h = _two_loops(harness)
    assert cli.main(["opt", "figures", "collect", "--work-dir", str(h.work), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert {item["name"] for item in payload["figures"]} >= {"history", "comparison"}

    source = figures.figures_dir(h.work) / "sources" / "comparison.json"
    output = h.work / "redraw.svg"
    assert cli.main(["opt", "figures", "render", "--source", str(source), "--output", str(output)]) == 0
    assert output.read_bytes() == (figures.figures_dir(h.work) / "comparison.svg").read_bytes()
    capsys.readouterr()


def test_render_refuses_a_hand_edited_value(harness, capsys) -> None:
    h = _two_loops(harness)
    figures.collect(h.work)
    source = figures.figures_dir(h.work) / "sources" / "comparison.json"
    data = json.loads(source.read_text(encoding="utf-8"))
    data["provenance"][0]["sha256"] = "0" * 64
    source.write_text(json.dumps(data), encoding="utf-8")
    code = cli.main(["opt", "figures", "render", "--source", str(source)])
    assert code == 40
    assert "provenance file changed" in capsys.readouterr().err


def test_template_returns_a_bound_packaged_template() -> None:
    document = figures.template("backends")
    assert document["template_binding"] == renderer.template_binding("backends")
    with pytest.raises(FigureError, match="unknown figure template"):
        figures.template("made-up")


def test_render_refuses_to_overwrite_its_source(harness, capsys) -> None:
    h = _two_loops(harness)
    figures.collect(h.work)
    source = figures.figures_dir(h.work) / "sources" / "comparison.json"
    assert cli.main(["opt", "figures", "render", "--source", str(source), "--output", str(source)]) == 40
    assert "overwrite the figure source" in capsys.readouterr().err


def test_render_refuses_to_write_the_run_state(harness, capsys, worker_work) -> None:
    h = _two_loops(harness)
    figures.collect(h.work)
    source = figures.figures_dir(h.work) / "sources" / "comparison.json"
    frozen = (h.work / ".local" / "optimize" / "task.frozen.yaml").read_text(encoding="utf-8")
    for target in (
        h.work / ".local" / "optimize" / "state" / "run.json",
        h.work / ".local" / "optimize" / "jobs" / "j-1" / "result.json",
        h.work / ".local" / "optimize" / "task.frozen.yaml",
    ):
        code = cli.main(["opt", "figures", "render", "--source", str(source), "--output", str(target)])
        assert code == 40, target
        assert "would write the run state" in capsys.readouterr().err
    assert state_mod.load_state(h.work) is not None
    assert (h.work / ".local" / "optimize" / "task.frozen.yaml").read_text(encoding="utf-8") == frozen


def test_render_refuses_a_symlinked_run_state(harness, capsys, tmp_path) -> None:
    h = _two_loops(harness)
    figures.collect(h.work)
    source = figures.figures_dir(h.work) / "sources" / "comparison.json"
    outside = tmp_path / "outside"
    outside.symlink_to(h.work / ".local" / "optimize" / "state", target_is_directory=True)

    code = cli.main(
        ["opt", "figures", "render", "--source", str(source), "--output", str(outside / "run.json")]
    )
    assert code == 40
    assert "would write the run state" in capsys.readouterr().err


def test_render_refuses_a_row_that_differs_from_the_pinned_state(harness, capsys) -> None:
    h = _two_loops(harness)
    figures.collect(h.work)
    source = figures.figures_dir(h.work) / "sources" / "kernel-k_attn.json"
    data = json.loads(source.read_text(encoding="utf-8"))
    row = next(row for row in data["rows"] if row.get("value") is not None)
    row["value"] = float(row["value"]) + 1.0
    source.write_text(json.dumps(data), encoding="utf-8")

    code = cli.main(["opt", "figures", "render", "--source", str(source)])
    assert code == 40
    assert "differs from measurement" in capsys.readouterr().err


def test_the_comparison_plots_throughput_from_the_recorded_times(harness) -> None:
    """The comparison chart is tokens/s whatever the task metric is."""

    h = harness(
        workload={"batch": 2},
        metric={
            "name": "bandwidth_utilization",
            "unit": "%",
            "direction": "higher",
            "boundary": "end-to-end decode step, RTX 5090",
        },
    )
    h.baseline(value=10.0, runs_ms=[80.0, 100.0, 120.0])
    h.sota_e2e(value=4.0, runs_ms=[400.0, 500.0, 600.0])
    h.begin()
    h.loop(value=15.0, runs_ms=[80.0, 100.0, 120.0])
    comparison = _collected(h)["comparison"]

    assert (comparison["metric"], comparison["unit"]) == ("Decode throughput", "tokens/s")
    rows = {row["label"]: row for row in comparison["rows"]}
    assert "baseline" not in rows
    assert rows["FlagMega"]["value"] == pytest.approx(20.0)  # median(2*1000 / [80, 100, 120])
    assert rows["SOTA"]["value"] == pytest.approx(4.0)  # median(2*1000 / [400, 500, 600])
    assert rows["FlagMega"]["derivation"] == {
        "kind": "throughput",
        "statistic": "median",
        "tokens_per_step": 2.0,
        "runs_ms": [80.0, 100.0, 120.0],
        "source_metric": "bandwidth_utilization",
        "source_unit": "%",
        "source_value": 15.0,
    }


def test_the_history_plots_throughput_while_gains_follow_the_task_metric(harness) -> None:
    h = harness(
        workload={"batch": 2},
        metric={
            "name": "bandwidth_utilization",
            "unit": "%",
            "direction": "higher",
            "boundary": "end-to-end decode step, RTX 5090",
        },
        goal={"target": 60.0},
        stop={"target_metric": 60.0},
    )
    h.baseline(value=10.0, runs_ms=[1000.0, 2000.0, 3000.0])
    h.sota_e2e(value=21.0)
    h.begin()
    h.loop(value=20.0)
    h.close("s1_pass")
    history = _collected(h)["history"]

    assert (history["metric"], history["unit"]) == ("Decode throughput", "tokens/s")
    rows = {row["point_id"]: row for row in history["rows"]}
    assert rows["baseline"]["value"] == pytest.approx(1.0)  # median(2*1000 / [1000, 2000, 3000])
    assert rows["g001"]["value"] == pytest.approx(40.0)  # 2 tokens / 50 ms
    assert rows["g001"]["status"] == "achieved"  # 10 % -> 20 % on the task metric
    [milestone] = history["milestones"]
    assert (milestone["baseline_value"], milestone["value"]) == (1.0, 40.0)


def test_a_measurement_without_raw_times_is_a_reason_not_a_number(harness) -> None:
    h = harness(
        metric={
            "name": "bandwidth_utilization",
            "unit": "%",
            "direction": "higher",
            "boundary": "end-to-end decode step, RTX 5090",
        },
    )
    h.baseline(value=10.0, runs_ms=[80.0, 100.0, 120.0])
    h.sota_e2e(value=4.0, timed=False)
    h.begin()
    h.loop(value=15.0, runs_ms=[80.0, 100.0, 120.0])
    rows = {row["label"]: row for row in _collected(h)["comparison"]["rows"]}

    assert rows["FlagMega"]["value"] == pytest.approx(10.0)  # 1 token / 100 ms
    assert rows["SOTA"]["value"] is None
    assert "per-run times" in rows["SOTA"]["reason"]


def test_render_refuses_a_derived_value_that_disagrees_with_the_times(harness, capsys) -> None:
    h = _two_loops(harness)
    figures.collect(h.work)
    source = figures.figures_dir(h.work) / "sources" / "comparison.json"
    original = source.read_text(encoding="utf-8")

    data = json.loads(original)
    row = next(row for row in data["rows"] if row.get("derivation"))
    row["value"] = float(row["value"]) + 1.0
    source.write_text(json.dumps(data), encoding="utf-8")
    assert cli.main(["opt", "figures", "render", "--source", str(source)]) == 40
    assert "derived throughput" in capsys.readouterr().err

    data = json.loads(original)
    row = next(row for row in data["rows"] if row.get("derivation"))
    row["derivation"]["runs_ms"][0] = float(row["derivation"]["runs_ms"][0]) + 1.0
    source.write_text(json.dumps(data), encoding="utf-8")
    assert cli.main(["opt", "figures", "render", "--source", str(source)]) == 40
    assert "runs_ms" in capsys.readouterr().err


def test_publish_writes_a_movable_self_contained_bundle(harness, tmp_path, worker_work) -> None:
    h = _two_loops(harness)
    first, second = tmp_path / "one", tmp_path / "two"
    figures.publish(h.work, first)
    figures.publish(h.work, second)
    assert _tree(first) == _tree(second)

    moved = tmp_path / "moved"
    first.rename(moved)
    sources = sorted((moved / "sources").glob("*.json"))
    assert {source.stem for source in sources} >= {"history", "comparison"}
    assert list((moved / "snapshots").glob("state-*.json"))
    for source in sources:
        output = tmp_path / "redraw" / f"{source.stem}.svg"
        assert cli.main(["opt", "figures", "render", "--source", str(source), "--output", str(output)]) == 0
        assert output.read_bytes() == (moved / f"{source.stem}.svg").read_bytes()


def test_publish_refuses_to_write_the_run_state(harness) -> None:
    h = _two_loops(harness)
    for output in (h.work / ".local" / "optimize" / "state", h.work / ".local" / "optimize" / "jobs" / "figures"):
        with pytest.raises(FigureError, match="run state"):
            figures.publish(h.work, output)


def test_publishing_onto_the_runs_own_figures_changes_nothing(harness) -> None:
    h = _two_loops(harness)
    report = figures.collect(h.work)
    directory = figures.figures_dir(h.work)
    before = _tree(directory)
    figures.publish(h.work, directory)
    assert _tree(directory) == before
    assert report["figures"]


def test_the_cli_publishes_figures(harness, tmp_path, capsys) -> None:
    h = _two_loops(harness)
    output = tmp_path / "bundle"
    command = ["opt", "figures", "publish", "--work-dir", str(h.work), "--output", str(output), "--json"]
    assert cli.main(command) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["output"] == str(output)
    assert Path(payload["snapshot"]).is_file()
    assert (output / "history.svg").read_bytes() == (figures.figures_dir(h.work) / "history.svg").read_bytes()


def test_prefill_multi_scenario_prompts_breakdown_extracts_and_validates(tmp_path) -> None:
    doc = {
        "prompts": {
            "1024": {"runs": [{"ttft_ms": 200.0}, {"ttft_ms": 204.8}]},
            "32": {"runs": [{"ttft_ms": 100.0}, {"ttft_ms": 102.4}]},
            "2048": {"runs": [{"ttft_ms": 400.0}, {"ttft_ms": 409.6}]},
        }
    }
    extracted = figures._extract_prompt_scenario_timings(doc, [200.0, 204.8])
    assert extracted is not None
    groups, meta = extracted
    assert [name for name, _ in groups] == ["P=32", "P=1024", "P=2048"]
    assert groups[1][1] == pytest.approx([200.0 / 1024, 204.8 / 1024])
    assert meta == {
        "aggregation": "primary_prompt_ttft_ms",
        "primary_scenario": "P=1024",
        "prompt_tokens": 1024,
    }
    breakdown = {
        "schema": figures.SCENARIO_BREAKDOWN_SCHEMA,
        "scenarios": ["P=32", "P=1024", "P=2048"],
        "measurements": {
            "cand-1": {
                **meta,
                "scenarios": {name: {"runs_ms": runs} for name, runs in groups},
            }
        },
    }
    index = {
        "cand-1": {"status": "verified", "numerics": "pass", "runs_ms": [200.0, 204.8]},
    }
    figures._validate_scenario_breakdown(breakdown, index, tmp_path / "comparison.json")

    tampered = json.loads(json.dumps(breakdown))
    tampered["measurements"]["cand-1"]["scenarios"]["P=1024"]["runs_ms"][0] = 0.1
    with pytest.raises(FigureError, match="primary TTFT"):
        figures._validate_scenario_breakdown(tampered, index, tmp_path / "comparison.json")
