# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import pytest

from tests.integration.qwen3.helpers import config, tensor_specs

BENCHMARK = Path(__file__).resolve().parents[3] / "examples/02-qwen3-1.7b/benchmark"
with pytest.MonkeyPatch.context() as imports:
    imports.syspath_prepend(str(BENCHMARK))
    gate = runpy.run_path(str(BENCHMARK / "performance_gate.py"))
producer = runpy.run_path(str(BENCHMARK / "build_performance_artifact.py"))
compare_latency = gate["compare_latency"]


def test_generates_reproducible_bf16_checkpoint(tmp_path):
    import torch
    from flagmega.importer import DirectoryCheckpoint

    first = tmp_path / "first"
    second = tmp_path / "second"
    model_config = config()
    for path in (first, second):
        producer["generate_checkpoint"](path, model_config)

    base = DirectoryCheckpoint(first)
    repeat = DirectoryCheckpoint(second)
    assert json.loads((first / "config.json").read_text()) == model_config
    assert set(base.keys) == set(tensor_specs())
    for key, shape in tensor_specs().items():
        tensor = base.load_tensor(key)
        assert tensor.shape == shape
        assert tensor.dtype == torch.bfloat16
        assert torch.isfinite(tensor).all()
        assert torch.equal(tensor, repeat.load_tensor(key))

    weights = base.load_tensor("model.embed_tokens.weight")
    assert weights.min() < 0 < weights.max()
    assert weights.unique(dim=0).shape[0] == model_config["vocab_size"]


def test_gate_measures_only_the_candidate(tmp_path, monkeypatch, capsys):
    run_gate = gate["run_gate"]
    namespace = run_gate.__globals__
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.setitem(namespace, "target_for_device", lambda torch: "nvidia-sm90")
    torch = SimpleNamespace(cuda=SimpleNamespace(get_device_name=lambda index: "NVIDIA H100 80GB HBM3"),
                            version=SimpleNamespace(hip=None, cuda="test"), __version__="test")
    monkeypatch.setitem(sys.modules, "torch", torch)
    artifact = tmp_path / "artifact"
    calls = []

    def build_artifact(output, target):
        assert output == artifact
        assert target == "nvidia-sm90"
        calls.append("build and verify")
        return {"target": target, "semantic_hash": "candidate"}

    def run_sample(path, mode):
        assert path == artifact
        calls.append(mode)
        return 228 if mode == "check" else 1.0

    monkeypatch.setitem(namespace, "build_artifact", build_artifact)
    monkeypatch.setitem(namespace, "run_sample", run_sample)
    result = tmp_path / "result.json"
    args = SimpleNamespace(baseline=BENCHMARK / "performance_baseline.json", candidate_revision="tree-head",
                           candidate_flagmega="mega-head", result_json=result)
    run_gate(args, tmp_path)
    assert calls == ["build and verify", "check", *(["measure"] * 5)]
    assert "tree-head" in capsys.readouterr().out
    report = json.loads(result.read_text())
    assert report["target"] == "nvidia-sm90"
    assert report["candidate_median_ms_per_token"] == 1.0


def test_rejects_unmeasured_hardware():
    path = BENCHMARK / "performance_baseline.json"
    with pytest.raises(ValueError, match="No performance baseline"):
        gate["load_baseline"](path, "amd-gfx1201", "")
    with pytest.raises(ValueError, match="No performance baseline"):
        gate["load_baseline"](path, "nvidia-sm90", "NVIDIA H800")


def test_compares_medians_against_baseline():
    baseline = [1.0, 1.2, 1.1, 1.2, 1.1]
    assert compare_latency(baseline, [1.2, 1.0, 1.1, 1.2, 1.1]) == (0, False)
    assert compare_latency(baseline, [1.25, 1.15, 1.2, 1.1, 1.15])[1] is False
    assert compare_latency(baseline, [1.35, 1.25, 1.3, 1.2, 1.25])[1] is True


def test_ignores_one_transient_latency_spike_per_revision():
    slowdown, regressed = compare_latency([1.0, 1.0, 1.0, 1.0, 5.0], [1.0, 1.0, 1.0, 1.0, 5.0])
    assert slowdown == pytest.approx(0)
    assert not regressed


def test_slowdown_at_the_limit_passes():
    slowdown, regressed = compare_latency([1.0] * 5, [1.1] * 5)
    assert slowdown == pytest.approx(0.1)
    assert not regressed


@pytest.mark.parametrize("invalid", [[1.0] * 4, [1.0] * 4 + [float("nan")], [float("inf")] + [1.0] * 4,
                                     [1.0] * 4 + [0.0], [-1.0] + [1.0] * 4])
def test_rejects_missing_or_invalid_measurements(invalid):
    with pytest.raises(ValueError):
        compare_latency([1.0] * 5, invalid)
