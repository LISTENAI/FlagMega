# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
from types import SimpleNamespace

import gguf
import numpy as np
import pytest

from tests.qwen4 import performance_gate as gate
from tests.qwen4.gguf_fixture import STEM, build_split_checkpoint


def test_random_weights_are_seeded_and_preserve_the_packed_abi(tmp_path):
    checkpoints = []
    for index, seed in enumerate((gate.WEIGHT_SEED, gate.WEIGHT_SEED, gate.WEIGHT_SEED + 1)):
        directory = tmp_path / str(index)
        directory.mkdir()
        shards, sidecar, _ = build_split_checkpoint(directory, random_seed=seed)
        checkpoints.append([path.read_bytes() for path in (*shards, sidecar)])

    assert checkpoints[0] == checkpoints[1]
    assert all(a != b for a, b in zip(checkpoints[0], checkpoints[2], strict=True))
    reader = gguf.GGUFReader(tmp_path / "0" / f"{STEM}-00002-of-00003.gguf")
    tensors = {tensor.name: tensor for tensor in reader.tensors}
    packed = tensors["blk.0.ffn_gate_exps.weight"]
    assert packed.tensor_type == gguf.GGMLQuantizationType.IQ4_XS
    assert np.isfinite(gguf.dequantize(packed.data, packed.tensor_type)).all()
    assert np.unique(packed.data).size > 200


@pytest.mark.parametrize("invalid", [[1.0] * 4, [1.0] * 4 + [float("nan")], [1.0] * 4 + [0.0]])
def test_median_requires_five_positive_finite_samples(invalid):
    with pytest.raises(ValueError, match="finite positive"):
        gate.median_latency(invalid)


def test_rejects_h20_even_with_the_same_compute_capability():
    torch = SimpleNamespace(
        version=SimpleNamespace(hip=None),
        cuda=SimpleNamespace(
            device_count=lambda: 1,
            get_device_capability=lambda _: (9, 0),
            get_device_properties=lambda _: SimpleNamespace(name="NVIDIA H20-3e"),
        ),
    )
    with pytest.raises(ValueError, match="requires an H100 or H800"):
        gate.device_info(torch)


@pytest.mark.parametrize(("gpu", "clocks", "error"), [
    ("NVIDIA H100 80GB HBM3", [1980, 2619], "No Qwen4 performance baseline for NVIDIA H100"),
    ("NVIDIA H800", [1800, 2619], "GPU application clocks differ"),
])
def test_gate_rejects_unmatched_hardware(tmp_path, monkeypatch, gpu, clocks, error):
    baseline = Path(gate.__file__).with_name("performance_baseline_h800.json")
    monkeypatch.setattr(gate, "device_info", lambda _: {"gpu": gpu, "application_clocks_mhz": clocks})
    args = SimpleNamespace(baseline=baseline)
    with pytest.raises(ValueError, match=error):
        gate.run_gate(args, tmp_path)


@pytest.mark.parametrize(("numerics_pass", "latency", "error"), [
    (False, 1.0, RuntimeError), (True, 1.1, None), (True, 1.11, SystemExit),
])
def test_gate_checks_numerics_before_timing(tmp_path, monkeypatch, numerics_pass, latency, error):
    baseline = tmp_path / "baseline.json"
    baseline_data = {
        "workload": gate.WORKLOAD, "samples_ms_per_token": [1.0] * gate.SAMPLES,
        "application_clocks_mhz": [1980, 2619], "source": "test",
        "flagtree_revision": "tree", "flagtree_build": "test",
        "flagmega_revision": "mega", "artifact_semantic_hash": "reference",
        "driver": "test", "pytorch": "test", "cuda": "test", "gpu": "NVIDIA H800",
    }
    baseline.write_text(json.dumps(baseline_data))
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    monkeypatch.setattr(gate, "device_info", lambda _: baseline_data)
    commands = []

    def build_artifact(work):
        assert work == tmp_path
        commands.append("build and verify")
        return {"semantic_hash": "candidate"}

    def run_sample(artifact, mode):
        assert artifact == tmp_path / "artifact"
        commands.append(mode)
        if mode == "check":
            if not numerics_pass:
                raise RuntimeError("numerical check failed")
            return gate.CONTEXT + gate.STEPS
        return latency

    monkeypatch.setattr(gate, "build_artifact", build_artifact)
    monkeypatch.setattr(gate, "run_sample", run_sample)
    result = tmp_path / "result.json"
    args = SimpleNamespace(baseline=baseline, candidate_revision="tree-head", candidate_flagmega="mega-head",
                           result_json=result)
    if error:
        with pytest.raises(error):
            gate.run_gate(args, tmp_path)
    else:
        gate.run_gate(args, tmp_path)
    assert commands == ["build and verify", "check", *(["measure"] * gate.SAMPLES if numerics_pass else [])]
    if numerics_pass:
        assert "tree-head" in summary.read_text()
        report = json.loads(result.read_text())
        assert report["target"] == "nvidia-sm90"
        assert report["candidate_median_ms_per_token"] == latency
    else:
        assert not summary.exists()
        assert not result.exists()
