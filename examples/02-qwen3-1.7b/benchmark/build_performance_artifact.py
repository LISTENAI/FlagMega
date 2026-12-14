# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Build the Qwen3-1.7B benchmark artifact with local random BF16 weights."""

import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

MODEL_CONFIG = {
    "architectures": ["Qwen3ForCausalLM"],
    "model_type": "qwen3",
    "vocab_size": 151936,
    "num_hidden_layers": 28,
    "hidden_size": 2048,
    "intermediate_size": 6144,
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "hidden_act": "silu",
    "attention_bias": False,
    "mlp_bias": False,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000,
    "max_position_embeddings": 40960,
    "tie_word_embeddings": True,
}
WEIGHT_SEED = 2026
PROFILE = "vllm-493bd8323-inductor-level3"
TARGETS = ("nvidia-sm90", "amd-gfx1100", "amd-gfx1201")


def generate_checkpoint(root, config):
    import torch
    from safetensors.torch import save_file

    root.mkdir()
    generator = torch.Generator(device="cpu").manual_seed(WEIGHT_SEED)
    weight_map = {}
    hidden = config["hidden_size"]
    intermediate = config["intermediate_size"]
    head_dim = config["head_dim"]
    query_size = config["num_attention_heads"] * head_dim
    kv_size = config["num_key_value_heads"] * head_dim

    def save_shard(filename, shapes):
        weights = {}
        for name, shape in shapes.items():
            mean = 1.0 if name.endswith("norm.weight") else 0.0
            weight = torch.empty(shape, dtype=torch.bfloat16, device="cpu")
            weights[name] = weight.normal_(mean, 0.02, generator=generator)
        save_file(weights, root / filename)
        weight_map.update(dict.fromkeys(weights, filename))

    save_shard("embeddings.safetensors", {
        "model.embed_tokens.weight": (config["vocab_size"], hidden),
        "model.norm.weight": (hidden,),
    })
    layer_shapes = {
        "input_layernorm.weight": (hidden,),
        "self_attn.q_proj.weight": (query_size, hidden),
        "self_attn.k_proj.weight": (kv_size, hidden),
        "self_attn.v_proj.weight": (kv_size, hidden),
        "self_attn.q_norm.weight": (head_dim,),
        "self_attn.k_norm.weight": (head_dim,),
        "self_attn.o_proj.weight": (hidden, query_size),
        "post_attention_layernorm.weight": (hidden,),
        "mlp.gate_proj.weight": (intermediate, hidden),
        "mlp.up_proj.weight": (intermediate, hidden),
        "mlp.down_proj.weight": (hidden, intermediate),
    }
    # Keep only one shard of weights in memory while writing the checkpoint.
    for layer in range(config["num_hidden_layers"]):
        prefix = f"model.layers.{layer}."
        save_shard(f"layer-{layer:02d}.safetensors", {prefix + name: shape for name, shape in layer_shapes.items()})

    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}), encoding="utf-8")


def run_cli(*args, capture=False):
    command = [sys.executable, "-m", "flagmega", *map(str, args)]
    print(shlex.join(command), flush=True)
    result = subprocess.run(command, stdout=subprocess.PIPE if capture else None, text=True, check=False)
    if result.returncode:
        if result.stdout:
            print(result.stdout, file=sys.stderr, end="")
        raise SystemExit(result.returncode)
    return result.stdout


def build_artifact(artifact, target):
    with tempfile.TemporaryDirectory(prefix="flagmega-weights-", dir=artifact.parent) as temporary:
        checkpoint = Path(temporary) / "checkpoint"
        print(f"Generating Qwen3-1.7B BF16 weights with seed {WEIGHT_SEED}.", flush=True)
        generate_checkpoint(checkpoint, MODEL_CONFIG)
        run_cli("compile", "--model", checkpoint, "--full-model", "--mode", "decode-1",
                "--numerical-profile", PROFILE, "--target", target, "--emit-executable",
                "--no-rdata-cache", "--output", artifact)
    run_cli("verify", artifact / "ir" / "final.py", "--expect-stage", "bufferized_tir",
            "--expect-dialect", "bufferized_tir")
    manifest = json.loads(run_cli("artifact", "verify", artifact, "--json", capture=True))["artifact"]
    if (manifest["target"], manifest["status"]) != (target, "executable"):
        raise RuntimeError(f"Expected an executable artifact for {target}.")
    print(f"Verified {target} artifact at {artifact} ({manifest['semantic_hash']}).", flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=TARGETS, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Destination for the executable artifact")
    args = parser.parse_args()
    artifact = args.output.resolve()
    artifact.parent.mkdir(parents=True, exist_ok=True)
    build_artifact(artifact, args.target)


if __name__ == "__main__":
    main()
