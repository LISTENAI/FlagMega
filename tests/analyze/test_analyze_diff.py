# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU coverage for analysis document comparisons and CLI output."""

import json

import pytest

from flagmega.analyze import ANALYSIS_DIFF_SCHEMA, ANALYSIS_SCHEMA, diff_analysis_documents, render_diff_report
from flagmega.cli import main
from flagmega.errors import FlagMegaError


def _document(kind, metric, value, fingerprints=()):
    container, key = ("kernels", "entry_symbol") if kind == "artifact" else ("programs", "symbol")
    return {
        "schema": ANALYSIS_SCHEMA, "subject": {"kind": kind},
        "facts": {container: [{key: "kernel_a", metric: value}, {key: "stable", metric: 12}]},
        "findings": [{"fingerprint": fp, "rule": "test/rule", "location": {"entry_symbol": "kernel_a"}}
                     for fp in fingerprints],
    }


@pytest.mark.parametrize(("kind", "metric"), [("cubin", "registers"), ("artifact", "maxnreg"),
                                             ("ttgir", "convert_layout_count")])
def test_diff_tracks_metrics_and_fingerprints(kind, metric):
    first = _document(kind, metric, 40, ["unchanged", "gone"])
    second = _document(kind, metric, 32, ["new", "unchanged"])
    delta = diff_analysis_documents(first, second)
    assert delta["schema"] == ANALYSIS_DIFF_SCHEMA
    assert delta["findings"]["unchanged_count"] == 1
    assert [row["fingerprint"] for row in delta["findings"]["added"]] == ["new"]
    assert [row["fingerprint"] for row in delta["findings"]["removed"]] == ["gone"]
    assert delta["program_deltas"] == [
        {"symbol": "kernel_a", "specialization": 1, "status": "changed",
         "metrics": {metric: {"lhs": 40, "rhs": 32, "delta": -8}}},
    ]
    assert "stable" not in render_diff_report(delta)
    with pytest.raises(FlagMegaError, match="subject kinds"):
        diff_analysis_documents(first, _document("ttgir" if kind != "ttgir" else "artifact", metric, 42))
    with pytest.raises(FlagMegaError, match="schema"):
        diff_analysis_documents(first, {})


def test_diff_cli(tmp_path, capsys):
    first, second, output = (tmp_path / name for name in ("first.json", "second.json", "report.md"))
    first.write_text(json.dumps(_document("ttgir", "num_warps", 8)))
    second.write_text(json.dumps(_document("ttgir", "num_warps", 4)))
    args = ["analyze", "diff", "--lhs", str(first), "--rhs", str(second)]
    assert main([*args, "--json"]) == 0
    envelope = json.loads(capsys.readouterr().out)
    assert envelope["command"] == "analyze.diff"
    assert envelope["diff"]["program_deltas"][0]["metrics"]["num_warps"]["delta"] == -4
    assert main([*args, "--format", "markdown", "--output", str(output)]) == 0
    assert "# Analysis diff (ttgir)" in capsys.readouterr().out
    assert "`num_warps`" in output.read_text()
