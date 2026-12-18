# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify full-model Llama 3.2 1B BF16 decode on SM90 with seeded weights."""

import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

TARGET = "nvidia-sm90"
WEIGHT_SEED = 2026
PROMPT_TOKENS = 128
GREEDY_TOKENS = 100
MODEL_CONFIG = {
    "architectures": ["LlamaForCausalLM"],
    "model_type": "llama",
    "vocab_size": 128256,
    "num_hidden_layers": 16,
    "hidden_size": 2048,
    "intermediate_size": 8192,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "head_dim": 64,
    "hidden_act": "silu",
    "attention_bias": False,
    "mlp_bias": False,
    "rms_norm_eps": 1e-5,
    "rope_theta": 500000.0,
    "rope_scaling": {"factor": 32.0, "high_freq_factor": 4.0, "low_freq_factor": 1.0,
                     "original_max_position_embeddings": 8192, "rope_type": "llama3"},
    "max_position_embeddings": 131072,
    "tie_word_embeddings": True,
}


def write_checkpoint(root, config):
    import torch
    from safetensors.torch import save_file

    root.mkdir()
    generator = torch.Generator(device="cpu").manual_seed(WEIGHT_SEED)
    weight_map = {}
    hidden = config["hidden_size"]
    intermediate = config["intermediate_size"]
    query = config["num_attention_heads"] * config["head_dim"]
    kv = config["num_key_value_heads"] * config["head_dim"]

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
        "self_attn.q_proj.weight": (query, hidden),
        "self_attn.k_proj.weight": (kv, hidden),
        "self_attn.v_proj.weight": (kv, hidden),
        "self_attn.o_proj.weight": (hidden, query),
        "post_attention_layernorm.weight": (hidden,),
        "mlp.gate_proj.weight": (intermediate, hidden),
        "mlp.up_proj.weight": (intermediate, hidden),
        "mlp.down_proj.weight": (hidden, intermediate),
    }
    for layer in range(config["num_hidden_layers"]):
        prefix = f"model.layers.{layer}."
        save_shard(f"layer-{layer:02d}.safetensors", {prefix + name: shape for name, shape in layer_shapes.items()})
    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}), encoding="utf-8")


def run_cli(*args, capture=False):
    command = [sys.executable, "-m", "flagmega", *map(str, args)]
    print(shlex.join(command), flush=True)
    result = subprocess.run(command, stdout=subprocess.PIPE if capture else None, text=True)
    if result.returncode:
        if result.stdout:
            print(result.stdout, file=sys.stderr, end="")
        raise SystemExit(result.returncode)
    return result.stdout


def check_decode(artifact):
    import torch
    from flagmega.runtime import load

    with torch.inference_mode(), load(artifact, device="cuda:0") as runtime:
        state = runtime.create_state()
        input_ids = torch.empty(1, dtype=torch.int32, device="cuda:0")
        logits, next_token = runtime.create_outputs()
        runtime.prepare(input_ids.zero_(), state, logits=logits, next_token=next_token)
        for step in range(PROMPT_TOKENS + GREEDY_TOKENS):
            if step < PROMPT_TOKENS:
                input_ids.fill_(128000 if step == 0 else 1009 * step % MODEL_CONFIG["vocab_size"])
            else:
                input_ids.copy_(next_token.reshape_as(input_ids))
            runtime.run_into(logits, next_token, input_ids, state)
            if not torch.isfinite(logits).all().item():
                raise RuntimeError(f"Non-finite logits at decode step {step + 1}.")
            if not torch.equal(next_token.reshape_as(input_ids), logits.argmax(dim=-1)):
                raise RuntimeError(f"Greedy token disagrees with logits at decode step {step + 1}.")
            if state.seq_lens.item() != step + 1:
                raise RuntimeError(f"KV cache sequence length differs from decode step {step + 1}.")


def main():
    import torch

    if torch.version.hip or torch.cuda.device_count() != 1 or torch.cuda.get_device_capability(0) != (9, 0):
        raise RuntimeError("Expose exactly one NVIDIA SM90 GPU to the Llama 3.2 1B gate.")
    print(f"Llama 3.2 1B, 16 layers, BF16 seed {WEIGHT_SEED}, {torch.cuda.get_device_name(0)} ({TARGET}), "
          f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}", flush=True)
    with tempfile.TemporaryDirectory(prefix="flagmega-llama-gate-") as directory:
        work = Path(directory)
        artifact = work / "artifact"
        with tempfile.TemporaryDirectory(dir=work) as weights:
            checkpoint = Path(weights) / "checkpoint"
            write_checkpoint(checkpoint, MODEL_CONFIG)
            run_cli("compile", "--model", checkpoint, "--full-model", "--mode", "decode-1",
                    "--target", TARGET, "--codegen-backend", "triton", "--emit-executable",
                    "--no-rdata-cache", "--dump-stages", "none", "--output", artifact)
        run_cli("verify", artifact / "ir" / "final.py", "--expect-stage", "bufferized_tir",
                "--expect-dialect", "bufferized_tir")
        report = json.loads(run_cli("artifact", "verify", artifact, "--json", capture=True))
        manifest = report["artifact"]
        if (manifest["target"], manifest["status"]) != (TARGET, "executable"):
            raise RuntimeError(f"Expected a verified executable artifact for {TARGET}.")
        if not any(kernel.get("launch_pdl") is True for kernel in manifest["codegen"]["kernels"]):
            raise RuntimeError("The Llama 3.2 1B gate requires an artifact using Hopper PDL.")
        print(f"Verified executable PDL artifact {manifest['semantic_hash']} at {artifact}.", flush=True)
        check_decode(artifact)
    print(f"Verified finite logits, greedy tokens and KV cache lengths for {PROMPT_TOKENS} prompt "
          f"and {GREEDY_TOKENS} greedy decode steps.", flush=True)


if __name__ == "__main__":
    main()
