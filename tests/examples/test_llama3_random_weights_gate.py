# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
import runpy
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file


GATE = (Path(__file__).resolve().parents[2] / "examples" / "01-llama3.2-1b" /
        "nvidia-h800-bf16" / "benchmark" / "random_weights_gate.py")


def test_checkpoint_uses_full_llama_geometry_and_seeded_bf16_weights(tmp_path):
    gate = runpy.run_path(str(GATE))
    config = gate["MODEL_CONFIG"]
    assert (config["num_hidden_layers"], config["hidden_size"], config["intermediate_size"]) == (16, 2048, 8192)
    assert (config["num_attention_heads"], config["num_key_value_heads"], config["vocab_size"]) == (32, 8, 128256)
    assert config["tie_word_embeddings"]

    small = {**config, "num_hidden_layers": 2, "hidden_size": 16, "intermediate_size": 32,
             "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 4, "vocab_size": 64}
    paths = [tmp_path / name for name in ("first", "second")]
    for path in paths:
        gate["write_checkpoint"](path, small)

    def read_weights(path):
        return {name: tensor for shard in path.glob("*.safetensors") for name, tensor in load_file(shard).items()}

    first, second = map(read_weights, paths)
    assert first.keys() == second.keys()
    assert len(first) == 2 + small["num_hidden_layers"] * 9
    assert all(weight.dtype == torch.bfloat16 and torch.equal(weight, second[name]) for name, weight in first.items())
    assert first["model.layers.1.self_attn.k_proj.weight"].shape == (8, 16)
    assert not torch.equal(first["model.layers.0.self_attn.q_proj.weight"], first["model.layers.1.self_attn.q_proj.weight"])


@pytest.mark.parametrize(("gpu", "clocks", "power", "baseline_power", "reference"), [
    ("NVIDIA H800", [1980, 2619], 700.0, None, 1.0),
    ("NVIDIA H800", [1980, 2619], 700.0, 700.0, 1.0),
    ("NVIDIA H800", [1980, 2619], 600.0, 700.0, None),
    ("NVIDIA H800", [1900, 2619], 700.0, 700.0, None),
    ("NVIDIA H100 80GB HBM3", [1980, 2619], 700.0, 700.0, None),
])
def test_llama_latency_reports_samples_and_compares_only_matching_baselines(
    tmp_path, monkeypatch, gpu, clocks, power, baseline_power, reference,
):
    gate = runpy.run_path(str(GATE))
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps({"workload": gate["WORKLOAD"], "baselines": [{
        "gpu": "NVIDIA H800", "sm_count": 132, "application_clocks_mhz": [1980, 2619],
        "power_limit_w": baseline_power,
        "samples_ms_per_token": [1.0] * 5,
    }]}))
    result = tmp_path / "result.json"
    args = SimpleNamespace(baseline=baseline, candidate_revision="tree", candidate_flagmega="mega", result_json=result)
    samples = [1.21, 1.20, 1.22, 1.19, 1.18]
    run_gate = gate["run_gate"]
    monkeypatch.setitem(run_gate.__globals__, "measure", lambda work: ("candidate", samples))
    hardware = {"gpu": gpu, "sm_count": 132, "application_clocks_mhz": clocks, "power_limit_w": power}
    if reference is not None:
        with pytest.raises(SystemExit, match="performance regressed"):
            run_gate(args, tmp_path, hardware)
    else:
        run_gate(args, tmp_path, hardware)

    report = json.loads(result.read_text())
    assert report["samples_ms_per_token"] == samples
    assert report["candidate_median_ms_per_token"] == 1.20
    assert report["candidate_tokens_per_second"] == pytest.approx(1000 / 1.20)
    assert report["baseline_median_ms_per_token"] == reference
    assert report["baseline_tokens_per_second"] == (1000 / reference if reference else None)
