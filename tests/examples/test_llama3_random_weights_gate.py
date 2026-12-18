# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
import runpy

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
