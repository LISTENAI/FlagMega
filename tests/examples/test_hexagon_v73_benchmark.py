# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for the Hexagon v73 QCS9075 benchmark.py token-replay logic."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import statistics
import sys
import types
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

_EXAMPLE_DIR = (
    Path(__file__).resolve().parents[2]
    / "examples"
    / "07-qwen3.5-4b"
    / "qualcomm-qcs9075-q4_k_m"
)
_BENCHMARK_PATH = _EXAMPLE_DIR / "benchmark.py"
_BENCHMARK_DIR = _EXAMPLE_DIR / "benchmark"
_SUMMARY_PATH = _BENCHMARK_DIR / "qwen3.5-qcs9075-replay.json"
_SVG_PATH = _EXAMPLE_DIR / "figures" / "qwen3.5-qcs9075-decode.svg"


class _StubBackend:
    def __init__(self, sampled_sequence: list[int]) -> None:
        self.load_ms = 12.0
        self.prefill_sets: list[int] = []
        self.logits = None
        self._sampled = sampled_sequence
        self._step = 0
        self.recorded_runs: list[list[int]] = []
        self._current: list[int] = []

    def append(self, token: int) -> None:
        self._current.append(token)

    def prefill(self, tokens: list[int]) -> None:
        self._current.extend(tokens)

    def sample(self) -> int:
        out = self._sampled[self._step % len(self._sampled)]
        self._step += 1
        return out

    def reset(self) -> None:
        if self._current:
            self.recorded_runs.append(list(self._current))
        self._current = []
        self._step = 0

    def close(self) -> None:
        if self._current:
            self.recorded_runs.append(list(self._current))
            self._current = []


def _run_benchmark(monkeypatch, tmp_path: Path, llama_payload: dict, sampled_sequence: list[int], steps: int = 6):
    llama_json = tmp_path / "lp.json"
    out_json = tmp_path / "out.json"
    llama_json.write_text(json.dumps(llama_payload), encoding="utf-8")

    backend = _StubBackend(sampled_sequence)
    fake_pipeline = types.ModuleType("pipeline")
    fake_pipeline.open_build = lambda build, prefill=False: backend
    monkeypatch.setitem(sys.modules, "pipeline", fake_pipeline)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark.py",
            "stub-build",
            "--steps",
            str(steps),
            "--repeats",
            "2",
            "--prefill",
            "",
            "--llama-json",
            str(llama_json),
            "--out",
            str(out_json),
        ],
    )

    spec = importlib.util.spec_from_file_location("qcs9075_benchmark_under_test", _BENCHMARK_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.main()
    return json.loads(out_json.read_text(encoding="utf-8")), backend


@pytest.mark.parametrize(
    ("prompt_token_count", "expected_first_diff"),
    [
        (0, 4),
        (3, 4),
    ],
)
def test_v73_benchmark_replays_full_recorded_inputs_for_prompted_and_unprompted_runs(
    monkeypatch, tmp_path, prompt_token_count, expected_first_diff
):
    recorded_inputs = [101, 102, 103, 201, 202, 203]
    llama_outputs = [102, 103, 201, 202, 203, 204]
    # Model diverges at step 4 (999 != 203); replay must still feed recorded_inputs[5] == 203, NOT 999.
    flagmega_outputs = [102, 103, 201, 202, 999, 204]

    result, backend = _run_benchmark(
        monkeypatch,
        tmp_path,
        {
            "prompt_token_count": prompt_token_count,
            "input_tokens": recorded_inputs,
            "tokens": llama_outputs,
        },
        flagmega_outputs,
        steps=6,
    )

    assert result["inputs_identical"] is True
    assert result["decode_input_tokens"] == recorded_inputs
    assert result["decode_tokens"] == flagmega_outputs
    assert result["first_diff_vs_llama"] == expected_first_diff
    assert len(result["decode_latency_ms"]) == 6 * 2
    assert all(isinstance(v, (int, float)) and v >= 0 for v in result["decode_latency_ms"])
    # Warmup run ([recorded_inputs[0]]) followed by 1 trajectory run + 3 repeats (all replaying recorded_inputs).
    assert backend.recorded_runs[0] == [recorded_inputs[0]]
    assert all(run == recorded_inputs for run in backend.recorded_runs[1:])


def test_v73_benchmark_rejects_short_llama_json_inputs(monkeypatch, tmp_path):
    with pytest.raises(SystemExit, match="fewer than --steps"):
        _run_benchmark(
            monkeypatch,
            tmp_path,
            {"prompt_token_count": 2, "input_tokens": [1, 2, 3], "tokens": [2, 3, 4]},
            [2, 3, 4, 5, 6, 7],
            steps=6,
        )


def test_v73_benchmark_without_llama_json_and_with_prefill(monkeypatch, tmp_path):
    out_json = tmp_path / "standalone.json"
    backend = _StubBackend([11, 12, 13, 14])
    fake_pipeline = types.ModuleType("pipeline")
    fake_pipeline.open_build = lambda build, prefill=False: backend
    monkeypatch.setitem(sys.modules, "pipeline", fake_pipeline)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark.py",
            "stub-build",
            "--steps",
            "4",
            "--repeats",
            "2",
            "--prefill",
            "8,16",
            "--out",
            str(out_json),
        ],
    )

    spec = importlib.util.spec_from_file_location("qcs9075_benchmark_standalone", _BENCHMARK_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.main()

    result = json.loads(out_json.read_text(encoding="utf-8"))
    assert "inputs_identical" not in result
    assert result["decode_input_tokens"] == [1, 11, 12, 13]
    assert result["decode_tokens"] == [11, 12, 13, 14]
    assert len(result["decode_latency_ms"]) == 4 * 2
    assert set(result["prefill_tok_s"]) == {"8", "16"}
    assert all(len(runs) == 3 for runs in result["prefill_runs_tok_s"].values())


@pytest.mark.parametrize(
    ("fmt", "lp_name", "fm_name"),
    [
        ("w4a16", "lp-w4a16.json", "w4a16.json"),
        ("w8a16", "lp-w8a16.json", "w8a16.json"),
    ],
)
def test_checked_in_v73_evidence_matches_summary_and_raw_inputs(
    fmt: str, lp_name: str, fm_name: str
) -> None:
    summary = json.loads(_SUMMARY_PATH.read_text(encoding="utf-8"))
    lp_path = _BENCHMARK_DIR / lp_name
    fm_path = _BENCHMARK_DIR / fm_name
    lp = json.loads(lp_path.read_text(encoding="utf-8"))
    fm = json.loads(fm_path.read_text(encoding="utf-8"))

    summary_sha = hashlib.sha256(_SUMMARY_PATH.read_bytes()).hexdigest()
    lp_sha = hashlib.sha256(lp_path.read_bytes()).hexdigest()
    fm_sha = hashlib.sha256(fm_path.read_bytes()).hexdigest()

    res = summary["results"][fmt]
    s_lp = res["llama_cpp"]
    s_fm = res["flagmega"]

    assert lp_sha == summary["raw_output_files"][lp_name]["sha256"] == s_lp["sha256"]
    assert fm_sha == summary["raw_output_files"][fm_name]["sha256"] == s_fm["sha256"]

    svg_root = ET.fromstring(_SVG_PATH.read_text(encoding="utf-8"))
    meta_elem = svg_root.find("{http://www.w3.org/2000/svg}metadata")
    assert meta_elem is not None and meta_elem.text
    svg_provenance = {entry["path"]: entry["sha256"] for entry in json.loads(meta_elem.text)["provenance"]}
    assert svg_provenance["../../benchmark/qwen3.5-qcs9075-replay.json"] == summary_sha
    assert svg_provenance[f"../../benchmark/{lp_name}"] == lp_sha
    assert svg_provenance[f"../../benchmark/{fm_name}"] == fm_sha

    steps = res["steps"]
    repeats = res["timed_repeats"]
    expected_samples = steps * repeats
    assert lp["steps"] == steps == 64
    assert lp["repeats"] == repeats == 3
    lp_lat = lp["latency_ms"]
    fm_lat = fm["decode_latency_ms"]
    assert len(lp_lat) == expected_samples == s_lp["decode_latency_ms_count"]
    assert len(fm_lat) == expected_samples == s_fm["decode_latency_ms_count"]
    assert len(lp["input_tokens"]) == len(lp["tokens"]) == steps
    assert len(fm["decode_input_tokens"]) == len(fm["decode_tokens"]) == steps

    lp_run_medians = [round(statistics.median(lp_lat[i * steps : (i + 1) * steps]), 2) for i in range(repeats)]
    fm_run_medians = [round(statistics.median(fm_lat[i * steps : (i + 1) * steps]), 2) for i in range(repeats)]
    assert round(statistics.median(lp_lat), 2) == s_lp["decode_median_ms"]
    assert round(statistics.mean(lp_lat), 2) == s_lp["decode_mean_ms"]
    assert lp_run_medians == s_lp["decode_run_median_ms"]
    assert round(1000.0 / s_lp["decode_median_ms"], 2) == s_lp["decode_tok_s"]

    assert round(statistics.median(fm_lat), 2) == fm["decode_median_ms"] == s_fm["decode_median_ms"]
    assert round(statistics.mean(fm_lat), 2) == fm["decode_mean_ms"] == s_fm["decode_mean_ms"]
    assert fm_run_medians == fm["decode_run_median_ms"] == s_fm["decode_run_median_ms"]
    assert round(1000.0 / s_fm["decode_median_ms"], 2) == s_fm["decode_tok_s"]
    assert round(s_lp["decode_median_ms"] / s_fm["decode_median_ms"], 2) == res["speedup_vs_llama_cpp"]

    for length, runs in fm["prefill_runs_tok_s"].items():
        assert runs == s_fm["prefill_runs_tok_s"][length]
        assert round(statistics.median(runs), 1) == fm["prefill_tok_s"][length] == s_fm["prefill_medians_tok_s"][length]

    assert fm["decode_input_tokens"] == lp["input_tokens"]
    assert fm["inputs_identical"] is True and s_fm["inputs_identical"] is True
    compare_start = max(0, int(lp.get("prompt_token_count") or 0) - 1)
    diffs = [i for i in range(compare_start, steps) if fm["decode_tokens"][i] != lp["tokens"][i]]
    assert fm["first_diff_vs_llama"] == (diffs[0] if diffs else None) == s_fm["first_diff_vs_llama"]
    assert sum(a == b for a, b in zip(fm["decode_tokens"], lp["tokens"], strict=True)) == s_fm["matching_output_tokens"]
