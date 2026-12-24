# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""The maintained figure renderers: validation, drawing, and template binding.

Ported from the retired ``skills/flagmega-developer/scripts`` tests so the
renderers the collector uses are checked by CI; the assertions are unchanged
except where noted.
"""

from __future__ import annotations

import copy
import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from flagmega.optimize.render import swimlane
from flagmega.optimize.render import workspace as figures

TEMPLATES = figures.TEMPLATES_DIR
SWIMLANE_EXAMPLE = TEMPLATES.parent / "kernel-swimlane" / "example.json"
SVG = "{http://www.w3.org/2000/svg}"
NS = {"s": "http://www.w3.org/2000/svg"}


def example(name: str) -> dict:
    return json.loads((TEMPLATES / f"{name}.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# workspace figures


@pytest.mark.parametrize("name", figures.TEMPLATE_IDS)
def test_every_template_renders_valid_svg_labelled_synthetic(tmp_path, name) -> None:
    data = example(name)
    figures.validate(data, tmp_path / "input.json")
    svg = figures.render(data)
    ET.fromstring(svg)
    assert "SYNTHETIC EXAMPLE" in svg
    if name == "graph":
        assert "unavailable" in svg
        assert "inflight_envelope" in svg


def test_an_unavailable_grouped_bar_is_a_dashed_placeholder_with_its_reason(tmp_path) -> None:
    """The legacy test looked for the old label ``Unavailable: not measured``.

    The grouped-bar renderer that example 03 uses draws an unavailable cell as
    a dashed placeholder labelled ``unavailable`` whose tooltip carries the
    row's reason; this pins that behaviour instead of the retired label.
    """

    data = example("backends")
    figures.validate(data, tmp_path / "input.json")
    tree = ET.fromstring(figures.render(data))
    placeholders = [
        rect for rect in tree.iter(f"{SVG}rect")
        if rect.attrib.get("stroke-dasharray") and rect.find(f"{SVG}title") is not None
    ]
    assert len(placeholders) == 1
    assert placeholders[0].find(f"{SVG}title").text == (
        "MTP verify (T = 4) / llama.cpp: unavailable — not measured in this illustration"
    )
    assert "unavailable" in [node.text for node in tree.iter(f"{SVG}text")]


def test_a_series_gap_is_a_gap_not_a_zero_or_a_bridged_line() -> None:
    data = example("history")
    data.pop("milestones", None)
    data["rows"] = [
        {"label": "x", "x": 0, "value": 100, "status": "qualified"},
        {"label": "x", "x": 1, "value": None, "reason": "not_run"},
        {"label": "x", "x": 2, "value": 110, "status": "qualified"},
    ]
    tree = ET.fromstring(figures.render(data))
    assert len(tree.findall(".//s:circle", NS)) == 2
    assert not [line for line in tree.findall(".//s:line", NS) if line.attrib.get("stroke-width") == "1.5"]


def _milestone_data(lower: bool = False) -> dict:
    data = example("history")
    data["direction"] = "lower" if lower else "higher"
    if lower:
        data["metric"], data["unit"] = "Latency", "ms"
        data["rows"][2].update(value=75, low=73, high=77)
    data["milestones"] = [{
        "milestone_id": "m000", "revision_id": "r002", "series": "FlagMega", "point_x": 2, "baseline_point_x": 0,
        "baseline_id": "baseline", "baseline_value": 100, "value": 75 if lower else 115,
        "main_improvement": "Fuse producer and consumer to remove an intermediate buffer", "status": "achieved",
    }]
    return data


@pytest.mark.parametrize(("lower", "expected"), [(False, 0.15), (True, 0.25)])
def test_the_compact_point_table_keeps_the_directional_gain(tmp_path, lower, expected) -> None:
    data = _milestone_data(lower)
    figures.validate(data, tmp_path / "input.json")
    svg = figures.render(data)
    ET.fromstring(svg)
    assert "Milestone improvements" not in svg
    assert "Fuse producer and consumer" not in svg
    assert figures.milestone_gain(data, data["milestones"][0]) == pytest.approx(expected)
    assert svg.count('class="performance-point-table-row"') == 3


def test_the_point_table_lists_exactly_the_changed_curve_points() -> None:
    data = example("history")
    data["milestones"] = []
    data["rows"] = [
        {"label": "baseline", "x": 0, "value": 495.141973, "status": "measured", "point_id": "baseline",
         "main_improvement": "Starting baseline"},
        {"label": "baseline", "x": 1, "value": 495.141973, "status": "qualified"},
        {"label": "baseline", "x": 2, "value": None, "reason": "failed"},
        {"label": "baseline", "x": 3, "value": 494.0, "status": "no_gain", "point_id": "r003",
         "main_improvement": "Preserved rounding and fused an earlier cast"},
        {"label": "baseline", "x": 4, "value": 494.0, "status": "rejected"},
    ]
    data["attempts_table"] = [{"id": "failed-build", "source_id": "CPU", "status": "failed"}]
    svg = figures.render(data)
    assert svg.count('class="performance-point-marker"') == 2
    assert svg.count('class="performance-point-table-row"') == 2
    assert "failed-build" not in svg
    assert "495.141973" in svg and "494.000000" in svg and "Main optimization" in svg
    rows = [g for g in ET.fromstring(svg).findall(".//s:g", NS) if g.attrib.get("class") == "performance-point-table-row"]
    assert [[t.text for t in g.findall("s:text", NS)] for g in rows] == [
        ["baseline", "495.141973", "Starting baseline"],
        ["r003", "494.000000", "Preserved rounding and fused an earlier cast"],
    ]


def test_a_pending_panel_has_no_table_rows() -> None:
    data = example("history")
    data["milestones"] = []
    data["rows"] = [{"label": "baseline", "x": 0, "value": 495.141973, "status": "measured"}]
    svg = figures.render(data)
    assert svg.count('class="performance-point-marker"') == 1
    assert svg.count('class="performance-point-table-row"') == 1
    data.update(pending_only=True, pending_reason="missing real measurement", synthetic=False)
    data["rows"][0].update(value=None, reason="measurement pending")
    assert "performance-point-table-row" not in figures.render(data)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d["milestones"][0].update(value=150),
        lambda d: d["milestones"][0].update(baseline_value=200),
        lambda d: (d["rows"][2].update(value=99, low=98, high=100), d["milestones"][0].update(value=99)),
    ],
    ids=["value-mismatch", "baseline-mismatch", "false-win"],
)
def test_the_milestone_table_rejects_a_mismatch_or_a_false_win(tmp_path, mutate) -> None:
    data = _milestone_data()
    mutate(data)
    with pytest.raises(ValueError):
        figures.validate(data, tmp_path / "input.json")


@pytest.mark.parametrize("status", ["open", "pending", "no_gain"])
def test_an_achieved_point_cannot_be_downgraded_in_the_table(tmp_path, status) -> None:
    data = _milestone_data()
    data["milestones"][0].update(status=status, revision_id=None)
    with pytest.raises(ValueError):
        figures.validate(data, tmp_path / "input.json")


@pytest.mark.parametrize("absent", [False, True])
def test_an_achieved_point_needs_its_milestone_entry(tmp_path, absent) -> None:
    data = _milestone_data()
    if absent:
        data.pop("milestones")
    else:
        data["milestones"] = []
    with pytest.raises(ValueError):
        figures.validate(data, tmp_path / "input.json")


def test_the_graph_timeline_keeps_the_model_window_and_bars_sort_by_time(tmp_path) -> None:
    data = example("graph")
    data["window_ns"] = [0, 20000]
    figures.validate(data, tmp_path / "input.json")
    svg = figures.render(data)
    assert "Full model window: 20000 ns" in svg
    first = next(rect for rect in ET.fromstring(svg).findall(".//s:rect", NS)
                 if rect.attrib.get("fill") == figures.COLORS["tensor"])
    assert float(first.attrib["width"]) == pytest.approx((figures.WIDTH - figures.LEFT - figures.RIGHT) * 4000 / 20000)
    bars = example("operators")
    figures.validate(bars, tmp_path / "input.json")
    svg = figures.render(bars)
    assert svg.index("attention") < svg.index("gate/up") < svg.index("unattributed")


def test_tick_labels_keep_precision_with_large_integer_origins(tmp_path) -> None:
    data = example("graph")
    origin = 1 << 60
    data["window_ns"] = [origin, origin + 12000]
    for row in data["rows"]:
        for interval in row["intervals"]:
            interval["start_ns"] += origin
            interval["end_ns"] += origin
    figures.validate(data, tmp_path / "input.json")
    texts = [node.text for node in ET.fromstring(figures.render(data)).findall(f".//{SVG}text")]
    for tick in ("0", "3000", "6000", "9000", "12000"):
        assert tick in texts


def test_a_measured_figure_rejects_changed_provenance_and_nonfinite_values(tmp_path) -> None:
    data = example("operators")
    raw = tmp_path / "raw.json"
    raw.write_text("[1,2,3]")
    data["synthetic"] = False
    data["provenance"] = [{"path": "raw.json", "sha256": figures.sha(raw)}]
    for row in data["rows"]:
        if row["value"] is not None:
            row["measurement_ids"] = ["fixture-only-q001"]
    figures.validate(data, tmp_path / "input.json")
    raw.write_text("[4,5,6]")
    with pytest.raises(ValueError):
        figures.validate(data, tmp_path / "input.json")
    data["synthetic"] = True
    data["rows"][0]["value"] = float("nan")
    with pytest.raises(ValueError):
        figures.validate(data, tmp_path / "input.json")


def test_a_measured_value_needs_a_measurement_id(tmp_path) -> None:
    data = example("operators")
    raw = tmp_path / "raw.json"
    raw.write_text("[1]")
    data.update(synthetic=False, provenance=[{"path": "raw.json", "sha256": figures.sha(raw)}])
    with pytest.raises(ValueError, match="measurement IDs"):
        figures.validate(data, tmp_path / "input.json")


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d["rows"][0]["intervals"][0].update(evidence="observed_activity"),
        lambda d: d["timebase"].update(alignment="wg_only"),
    ],
    ids=["synthetic-claims-observation", "unaligned-clock"],
)
def test_the_timeline_rejects_fake_observations_and_a_wrong_clock(tmp_path, mutate) -> None:
    data = example("graph")
    mutate(data)
    with pytest.raises(ValueError):
        figures.validate(data, tmp_path / "input.json")


# ---------------------------------------------------------------------------
# template binding


def test_a_binding_names_a_packaged_template_and_the_renderer(tmp_path) -> None:
    data = example("operators")
    data["template_binding"] = figures.template_binding("operators")
    figures.validate(data, tmp_path / "input.json")
    assert data["template_binding"]["renderer_sha256"] == figures.renderer_sha256()


@pytest.mark.parametrize(
    ("binding", "message"),
    [
        ({"path": "skills/flagmega-developer/assets/workspace-figures/operators.json", "template_id": "operators"},
         "packaged template"),
        ({"source": "package", "template_id": "nope"}, "unknown figure template"),
        ({"source": "package", "template_id": "operators", "sha256": "0" * 64}, "template source changed"),
        ({"source": "package", "template_id": "graph"}, "kind/role differs"),
    ],
    ids=["legacy-path", "unknown-template", "changed-template", "wrong-template"],
)
def test_a_bad_binding_is_rejected(tmp_path, binding, message) -> None:
    data = example("operators")
    if binding.get("source") == "package" and binding["template_id"] in figures.TEMPLATE_IDS:
        binding = {**figures.template_binding(binding["template_id"]), **binding}
    data["template_binding"] = binding
    with pytest.raises(ValueError, match=message):
        figures.validate(data, tmp_path / "input.json")


def test_the_legacy_binding_example_03_used_is_rejected(tmp_path) -> None:
    """A source that still names the retired skill copy must be re-pinned, not silently accepted."""

    data = example("operators")
    data["template_binding"] = {
        "path": "skills/flagmega-developer/assets/workspace-figures/operators.json",
        "template_id": "operators",
        "sha256": figures.sha(figures.template_path("operators")),
        "renderer_sha256": "454ff30751bb298c8087567b5f5a426cdbe3ec6dceb5597a8ac4bbb37e2c7028",
    }
    with pytest.raises(ValueError, match="packaged template"):
        figures.validate(data, tmp_path / "input.json")


def test_a_changed_renderer_invalidates_the_binding(tmp_path, monkeypatch) -> None:
    data = example("operators")
    data["template_binding"] = figures.template_binding("operators")
    monkeypatch.setattr(figures, "renderer_sha256", lambda: "f" * 64)
    with pytest.raises(ValueError, match="renderer source changed"):
        figures.validate(data, tmp_path / "input.json")


def test_the_renderer_digest_covers_the_swimlane_module(monkeypatch) -> None:
    before = figures.renderer_sha256()
    original = figures.sha
    swimlane_path = Path(swimlane.__file__).resolve()
    monkeypatch.setattr(figures, "sha", lambda path: "0" * 64 if Path(path).resolve() == swimlane_path else original(path))
    assert figures.renderer_sha256() != before


# ---------------------------------------------------------------------------
# swimlane


def _swimlane_fixture() -> dict:
    return {
        "schema_version": 1, "title": "Timing <&> test", "synthetic": False, "window_ns": [0, 10],
        "panels": [{
            "label": "Baseline", "invocation": "launch-1", "scope": "CTA 0",
            "timebase": {"source": "%globaltimer", "resolution_ns": 1, "alignment": "validated_common"},
            "lanes": [
                {"id": "wg", "label": "WG0", "kind": "wg", "scope": "warps 0–3", "status": "captured", "intervals": [
                    {"id": "a", "start_ns": 1, "end_ns": 5, "kind": "simt", "label": "a", "evidence": "observed_activity"},
                    {"id": "b", "start_ns": 3, "end_ns": 7, "kind": "simt", "label": "b", "evidence": "observed_activity"},
                    {"id": "wait", "start_ns": 7, "end_ns": 9, "kind": "wait", "label": "wait",
                     "evidence": "observed_activity"},
                    {"id": "point", "start_ns": 0, "end_ns": 0, "kind": "sync", "label": "point",
                     "evidence": "observed_activity"},
                ]},
                {"id": "hw", "label": "TMA lifetime", "kind": "hardware", "scope": "SM 0; envelope only",
                 "status": "captured", "intervals": [
                     {"id": "flight", "start_ns": 1, "end_ns": 8, "kind": "transfer", "label": "flight",
                      "evidence": "inflight_envelope"}]},
                {"id": "missing", "label": "Tensor Core", "kind": "hardware", "scope": "SM 0",
                 "status": "unavailable", "intervals": []},
            ],
            "dependencies": [{"from": "flight", "to": "wait"}],
            "bubbles": [{"interval": "wait", "classification": "unknown", "critical_path": None,
                         "reason": "Unresolved causal attribution", "evidence": "fixture"}],
        }],
    }


def test_union_lengths_do_not_count_overlap_or_envelopes_as_work() -> None:
    result = swimlane.summarize(_swimlane_fixture())["panels"][0]
    wg, hw, missing = result["lanes"]
    assert wg["direct_work_union_ns"] == 6
    assert wg["wait_union_ns_by_evidence"] == {"observed_activity": 2}
    assert wg["uncovered_ns"] == 2
    assert hw["interval_union_ns_by_evidence"] == {"inflight_envelope": 7}
    assert hw["direct_work_union_ns"] is None
    assert missing["uncovered_ns"] is None and missing["direct_work_union_ns"] is None
    assert result["bubbles"][0]["duration_ns"] == 2


def test_points_and_subpixel_spans_keep_real_geometry() -> None:
    data = _swimlane_fixture()
    data["window_ns"] = [0, 10000]
    root = ET.fromstring(swimlane.render(data))
    events = {e.attrib["data-id"]: e for e in root.iter() if "data-id" in e.attrib}
    assert events["point"].tag == SVG + "line"
    assert events["point"].attrib["x1"] == events["point"].attrib["x2"]
    assert float(events["a"].attrib["width"]) == pytest.approx(4 * 1210 / 10000)
    assert events["a"].attrib["y"] != events["b"].attrib["y"]
    assert events["a"].attrib["data-start-ns"] == "1"
    assert root.find(SVG + "title").text == data["title"]


def test_comparisons_share_a_scale_and_keep_distinct_invocations() -> None:
    data = _swimlane_fixture()
    candidate = copy.deepcopy(data["panels"][0])
    candidate["invocation"] = "launch-2"
    data["panels"].append(candidate)
    same_time = [e for e in ET.fromstring(swimlane.render(data)).iter() if e.attrib.get("data-id") == "a"]
    assert same_time[0].attrib["x"] == same_time[1].attrib["x"]
    assert {e.attrib["data-invocation"] for e in same_time} == {"launch-1", "launch-2"}


def test_cropping_does_not_relocate_a_dependency() -> None:
    data = _swimlane_fixture()
    data["window_ns"] = [0, 8]
    root = ET.fromstring(swimlane.render(data))
    assert not [e for e in root.iter() if e.attrib.get("class") == "dependency"]
    assert swimlane.summarize(data)["panels"][0]["bubbles"][0]["duration_ns"] == 1


def test_missing_hardware_and_an_unvalidated_axis_are_rejected() -> None:
    data = _swimlane_fixture()
    data["panels"][0]["timebase"]["alignment"] = "wg_only"
    with pytest.raises(ValueError, match="validated_common"):
        swimlane.validate(data)
    data = _swimlane_fixture()
    data["panels"][0]["lanes"][1]["status"] = "unavailable"
    with pytest.raises(ValueError, match="cannot have intervals"):
        swimlane.validate(data)


def test_the_synthetic_example_is_deterministic_and_cannot_claim_measurement() -> None:
    data = json.loads(SWIMLANE_EXAMPLE.read_text(encoding="utf-8"))
    first = swimlane.render(data)
    assert first == swimlane.render(data)
    ET.fromstring(first)
    data["panels"][0]["lanes"][0]["intervals"][0]["evidence"] = "observed_activity"
    with pytest.raises(ValueError, match="synthetic intervals"):
        swimlane.validate(data)


def test_an_invalid_swimlane_input_leaves_no_svg(tmp_path) -> None:
    source, output = tmp_path / "input.json", tmp_path / "out.svg"
    data = _swimlane_fixture()
    data["panels"][0]["lanes"][0]["intervals"][0]["end_ns"] = -1
    source.write_text(json.dumps(data))
    result = subprocess.run(
        [sys.executable, "-m", "flagmega.optimize.render.swimlane", str(source), "--output", str(output)],
        text=True, capture_output=True, check=False,
    )
    assert result.returncode != 0
    assert "interval times" in result.stderr
    assert not output.exists()


def test_grouped_bar_axis_label_clears_legend_without_overlap(tmp_path) -> None:
    data = example("backends")
    figures.validate(data, tmp_path / "input.json")
    tree = ET.fromstring(figures.render(data))
    legend_bottom = max(
        float(rect.attrib["y"]) + float(rect.attrib["height"])
        for rect in tree.iter(f"{SVG}rect")
        if rect.attrib.get("width") == "12.00" and rect.attrib.get("height") == "12.00"
    )
    axis_label = next(
        node
        for node in tree.iter(f"{SVG}text")
        if node.text == f"{data['metric']} ({data['unit']})"
    )
    axis_y = float(axis_label.attrib["y"])
    axis_size = float(axis_label.attrib.get("font-size", "13"))
    assert axis_y - axis_size >= legend_bottom + 6.0
