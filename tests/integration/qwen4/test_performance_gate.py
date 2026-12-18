# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import json
from math import prod
from pathlib import Path
from types import SimpleNamespace

import gguf
import numpy as np
import pytest

from tests.integration.qwen4 import performance_gate as gate
from tests.integration.qwen4.full_checkpoint import LAYERS, METADATA, PLE_ROWS, model_tensors, write_checkpoint_file


@pytest.mark.parametrize("quant", ["IQ4_XS", "Q4_0"])
def test_full_model_has_seeded_packed_weights_and_all_decoder_layers(tmp_path, quant):
    tensors = dict((name, (shape, encoding)) for name, shape, encoding in model_tensors(quant))
    ratios = METADATA["attention.compress_ratios"]
    assert METADATA["block_count"] == LAYERS == 40
    assert len(ratios) == 40 and ratios.count(4) == 10
    for layer, ratio in enumerate(ratios):
        prefix = f"blk.{layer}."
        assert tensors[prefix + "ffn_gate_exps.weight"] == ((256, 512, 2048), quant)
        assert prefix + ("attn_q.weight" if ratio else "attn_qkv_gate.weight") in tensors
    layers = METADATA["ple.layers"]
    assert len(layers) == 1 and f"blk.{layers[0]}.ple_key.weight" in tensors
    assert tensors["token_embd.weight"][0] == (248320, 2048)
    assert sum(prod(shape) for shape, _ in tensors.values()) + PLE_ROWS * 128 > 35_000_000_000
    assert PLE_ROWS == 160_003_584

    expected_down = "Q5_K" if quant == "IQ4_XS" else "Q4_0"
    assert tensors["blk.4.ffn_down_exps.weight"][1] == expected_down
    assert tensors["blk.5.ffn_down_exps.weight"][1] == quant

    checkpoints = []
    recipe = [("routed.weight", (2, 2, 2048), quant), ("scales.weight", (3,), "F32")]
    for index, seed in enumerate((gate.WEIGHT_SEED, gate.WEIGHT_SEED, gate.WEIGHT_SEED + 1)):
        path = tmp_path / f"{index}.gguf"
        write_checkpoint_file(path, recipe, np.random.default_rng(seed), metadata=METADATA)
        checkpoints.append(path.read_bytes())

    assert checkpoints[0] == checkpoints[1] != checkpoints[2]
    reader = gguf.GGUFReader(tmp_path / "0.gguf")
    assert reader.fields["qwen4exp.attention.compress_ratios"].contents() == list(ratios)
    packed = reader.tensors[0]
    assert packed.tensor_type == gguf.GGMLQuantizationType[quant]
    assert packed.shape.tolist() == [2048, 2, 2]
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
        gate.device_info(torch, "nvidia-sm90")


@pytest.mark.parametrize(("target", "gpu", "hardware", "error"), [
    ("nvidia-sm90", "NVIDIA H100 80GB HBM3", {"application_clocks_mhz": [1980, 2619]}, "No Qwen4 performance baseline"),
    ("nvidia-sm90", "NVIDIA H800", {"application_clocks_mhz": [1800, 2619]}, "Qwen4 baseline requires"),
    ("ascend-910", "Ascend910_9382", {"cann": "other"}, "Qwen4 baseline requires"),
])
def test_gate_rejects_unmatched_hardware(tmp_path, monkeypatch, target, gpu, hardware, error):
    baseline = tmp_path / "baseline.json"
    baseline_data = {"workload": gate.workload(target), **(
        {"gpu": "Ascend910_9382", "cube_cores": 24, "vector_cores": 48, "driver": "test",
         "cann": "test", "torch_npu": "test", "pytorch": "test"} if target == "ascend-910"
        else {"gpu": "NVIDIA H800", "application_clocks_mhz": [1980, 2619]}
    )}
    baseline.write_text(json.dumps(baseline_data))
    monkeypatch.setattr(gate, "device_info", lambda _, target: {**baseline_data, "gpu": gpu, **hardware})
    args = SimpleNamespace(baseline=baseline, target=target)
    with pytest.raises(ValueError, match=error):
        gate.run_gate(args, tmp_path)


@pytest.mark.parametrize(("numerics_pass", "latency", "error"), [
    (False, 1.0, RuntimeError), (True, 1.1, None), (True, 1.11, SystemExit),
])
@pytest.mark.parametrize("target", ["nvidia-sm90", "ascend-910"])
def test_gate_checks_numerics_before_timing(tmp_path, monkeypatch, numerics_pass, latency, error, target):
    baseline = tmp_path / "baseline.json"
    baseline_data = {
        "workload": gate.workload(target), "samples_ms_per_token": [1.0] * gate.SAMPLES,
        "application_clocks_mhz": [1980, 2619], "source": "test",
        "flagtree_revision": "tree", "flagtree_build": "test",
        "flagmega_revision": "mega", "artifact_semantic_hash": "reference",
        "driver": "test", "pytorch": "test",
        **({"gpu": "Ascend910_9382", "cube_cores": 24, "vector_cores": 48, "torch_npu": "test", "cann": "test"}
           if target == "ascend-910" else {"gpu": "NVIDIA H800", "cuda": "test"}),
    }
    baseline.write_text(json.dumps(baseline_data))
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    monkeypatch.setattr(gate, "device_info", lambda _, target: {key: value for key, value in baseline_data.items() if key in (
        "gpu", "driver", "pytorch", "cuda", "application_clocks_mhz", "cube_cores", "vector_cores", "torch_npu", "cann"
    )})
    commands = []

    def build_artifact(work, actual_target):
        assert actual_target == target
        assert work == tmp_path
        commands.append("build and verify")
        return {"semantic_hash": "candidate"}

    def run_sample(artifact, mode, actual_target):
        assert actual_target == target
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
                           result_json=result, target=target)
    if error:
        with pytest.raises(error):
            gate.run_gate(args, tmp_path)
    else:
        gate.run_gate(args, tmp_path)
    assert commands == ["build and verify", "check", *(["measure"] * gate.SAMPLES if numerics_pass else [])]
    if numerics_pass:
        assert "tree-head" in summary.read_text()
        report = json.loads(result.read_text())
        assert report["target"] == target
        assert report["candidate_median_ms_per_token"] == latency
    else:
        assert not summary.exists()
        assert not result.exists()
