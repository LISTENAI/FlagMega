# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Example 03's figures re-render byte for byte from their pinned sources.

With a local figure publication, each committed SVG must match what the maintained renderer draws from its
source JSON, and the source must still bind a packaged template and pin data
files that are present and unchanged. Run from a directory other than the
repository root, so a cwd-relative template lookup cannot pass by accident.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from flagmega.optimize.errors import FigureError
from flagmega.optimize.figures import render_source

FIGURES = (
    Path(__file__).resolve().parents[2]
    / "examples"
    / "03-qwen3.8-27b-iq4"
    / "nvidia-rtx5060ti"
    / "figures"
)
NAMES = (
    "graph-trace",
    "operator-latency",
    "history",
    "comparison",
)


@pytest.fixture(scope="module")
def figure_sources():
    sources = FIGURES / "sources"
    if not any(sources.glob("*.json")):
        pytest.skip("requires the local RTX 5060 Ti figure publication")
    return sources


def test_only_one_end_to_end_comparison_svg_is_published() -> None:
    assert (FIGURES / "comparison.svg").is_file()
    assert not (FIGURES / "backend-comparison.svg").exists()


def test_comparison_provenance_matches_the_measured_workloads(figure_sources) -> None:
    assert not (figure_sources / "backend-comparison.json").exists()
    assert (FIGURES / "data" / "comparison-scenarios.json").is_file()
    data = json.loads((figure_sources / "comparison.json").read_text(encoding="utf-8"))
    assert data["scenarios"] == ["mtp=1", "mtp=2", "mtp=3", "mtp=4", "mtp=5"]
    assert data["frameworks"] == ["FlagMega", "llama.cpp@aa631e0", "strata@379f0950"]
    labels = [row["label"] for row in data["rows"]]
    assert all("baseline" not in label.lower() and "g00" not in label.lower() for label in labels)
    by_cell = {(row["scenario"], row["label"]): row for row in data["rows"]}
    for scenario in data["scenarios"]:
        fm_val = by_cell[(scenario, "FlagMega")]["value"]
        llama_val = by_cell[(scenario, "llama.cpp@aa631e0")]["value"]
        assert fm_val > llama_val > 0
        assert by_cell[(scenario, "strata@379f0950")]["value"] is None


@pytest.mark.parametrize("name", NAMES)
def test_each_figure_rerenders_byte_for_byte(name, tmp_path, monkeypatch, figure_sources) -> None:
    monkeypatch.chdir(tmp_path)
    source = figure_sources / f"{name}.json"
    data = json.loads(source.read_text(encoding="utf-8"))
    assert data["synthetic"] is False
    assert data["template_binding"]["source"] == "package"
    rendered = render_source(source, tmp_path / f"{name}.svg")
    assert rendered.read_bytes() == (FIGURES / f"{name}.svg").read_bytes()


def test_operator_latency_rejects_values_that_disagree_with_the_profile(tmp_path, figure_sources) -> None:
    source = figure_sources / "operator-latency.json"
    data = json.loads(source.read_text(encoding="utf-8"))
    for pin in data["provenance"]:
        pin["path"] = str((source.parent / pin["path"]).resolve())
    data["rows"][0]["value"] += 1
    changed = tmp_path / source.name
    changed.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(FigureError, match="differs from the pinned operator profile"):
        render_source(changed)
