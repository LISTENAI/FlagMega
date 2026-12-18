# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify and measure full-model Llama 3.2 1B BF16 decode on SM90 with seeded weights."""

import argparse
import json
import math
import os
from pathlib import Path
import shlex
from statistics import median
import subprocess
import sys
import tempfile
import time

TARGET = "nvidia-sm90"
WEIGHT_SEED = 2026
PROMPT_TOKENS = 128
GREEDY_TOKENS = 100
SAMPLES = 5
MAX_SLOWDOWN = 0.10
BASELINE = Path(__file__).with_name("random_weights_baseline.json")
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
PROMPT = (128000, *(1009 * step % MODEL_CONFIG["vocab_size"] for step in range(1, PROMPT_TOKENS)))
WORKLOAD = {
    "model": "Llama 3.2 1B BF16",
    "target": TARGET,
    "weight_seed": WEIGHT_SEED,
    "prompt": "128000, then 1009 * step % 128256",
    "prompt_tokens": PROMPT_TOKENS,
    "timed_tokens": GREEDY_TOKENS,
    "metric": "synchronized greedy decode ms/token",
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


def decode(runtime, *, check):
    import torch

    state = runtime.create_state()
    input_ids = torch.zeros(1, dtype=torch.int32, device="cuda:0")
    logits, next_token = runtime.create_outputs()
    runtime.prepare(input_ids, state, logits=logits, next_token=next_token)
    for step in range(PROMPT_TOKENS + GREEDY_TOKENS):
        if step < PROMPT_TOKENS:
            input_ids.fill_(PROMPT[step])
        else:
            if step == PROMPT_TOKENS and not check:
                torch.cuda.synchronize()
                start = time.perf_counter()
            input_ids.copy_(next_token.reshape_as(input_ids))
        runtime.run_into(logits, next_token, input_ids, state)
        if check:
            if not torch.isfinite(logits).all().item():
                raise RuntimeError(f"Non-finite logits at decode step {step + 1}.")
            if not torch.equal(next_token.reshape_as(input_ids), logits.argmax(dim=-1)):
                raise RuntimeError(f"Greedy token disagrees with logits at decode step {step + 1}.")
            if state.seq_lens.item() != step + 1:
                raise RuntimeError(f"KV cache sequence length differs from decode step {step + 1}.")
    if not check:
        torch.cuda.synchronize()
        return (time.perf_counter() - start) * 1000 / GREEDY_TOKENS


def measure(work):
    import torch
    from flagmega.runtime import load

    artifact = work / "artifact"
    with tempfile.TemporaryDirectory(dir=work) as weights:
        checkpoint = Path(weights) / "checkpoint"
        write_checkpoint(checkpoint, MODEL_CONFIG)
        run_cli("compile", "--model", checkpoint, "--full-model", "--mode", "decode-1",
                "--target", TARGET, "--codegen-backend", "triton", "--emit-executable",
                "--no-rdata-cache", "--dump-stages", "none", "--output", artifact)
    run_cli("verify", artifact / "ir" / "final.py", "--expect-stage", "bufferized_tir",
            "--expect-dialect", "bufferized_tir")
    manifest = json.loads(run_cli("artifact", "verify", artifact, "--json", capture=True))["artifact"]
    if (manifest["target"], manifest["status"]) != (TARGET, "executable"):
        raise RuntimeError(f"Expected a verified executable artifact for {TARGET}.")
    if not any(kernel.get("launch_pdl") is True for kernel in manifest["codegen"]["kernels"]):
        raise RuntimeError("The Llama 3.2 1B gate requires an artifact using Hopper PDL.")
    print(f"Verified executable PDL artifact {manifest['semantic_hash']} at {artifact}.", flush=True)
    with torch.inference_mode(), load(artifact, device="cuda:0") as runtime:
        decode(runtime, check=True)
        print(f"Verified finite logits, greedy tokens and KV cache lengths for {PROMPT_TOKENS} prompt "
              f"and {GREEDY_TOKENS} greedy decode steps.", flush=True)
        samples = [decode(runtime, check=False) for _ in range(SAMPLES)]
    return manifest["semantic_hash"], samples


def device_info(torch):
    if torch.version.hip or torch.cuda.device_count() != 1 or torch.cuda.get_device_capability(0) != (9, 0):
        raise RuntimeError("Expose exactly one NVIDIA SM90 GPU to the Llama 3.2 1B gate.")
    props = torch.cuda.get_device_properties(0)
    driver, sm, memory, power_limit = subprocess.check_output([
        "nvidia-smi", "-i", f"GPU-{props.uuid}",
        "--query-gpu=driver_version,clocks.applications.graphics,clocks.applications.memory,power.limit",
        "--format=csv,noheader,nounits",
    ], text=True).strip().split(", ")
    return {
        "gpu": props.name, "sm_count": props.multi_processor_count,
        "application_clocks_mhz": [int(clock) if clock.isdecimal() else None for clock in (sm, memory)],
        "power_limit_w": float(power_limit) if power_limit.replace(".", "", 1).isdecimal() else None,
        "driver": driver, "pytorch": torch.__version__, "cuda": torch.version.cuda,
    }


def median_latency(samples):
    if len(samples) != SAMPLES or any(
        type(value) not in (int, float) or not math.isfinite(value) or value <= 0 for value in samples
    ):
        raise ValueError(f"Expected {SAMPLES} finite positive latency samples per revision.")
    return median(samples)


def find_baseline(path, hardware):
    data = json.loads(path.read_text())
    if data["workload"] != WORKLOAD:
        raise ValueError(f"Llama workload differs from the baseline in {path}.")
    fields = ("gpu", "sm_count", "application_clocks_mhz")
    return next((entry for entry in data["baselines"]
                 if all(entry[key] == hardware[key] for key in fields)
                 and (entry.get("power_limit_w") is None or entry["power_limit_w"] == hardware.get("power_limit_w"))),
                None)


def run_gate(args, work, hardware):
    baseline = find_baseline(args.baseline, hardware) if args.baseline else None
    reference = median_latency(baseline["samples_ms_per_token"]) if baseline else None
    artifact_hash, samples = measure(work)
    candidate = median_latency(samples)
    source = "Local measurement"
    if os.environ.get("GITHUB_ACTIONS") == "true":
        source = f"{os.environ['GITHUB_SERVER_URL']}/{os.environ['GITHUB_REPOSITORY']}/actions/runs/{os.environ['GITHUB_RUN_ID']}"
    report = {
        **hardware, "target": TARGET, "workload": WORKLOAD, "artifact_semantic_hash": artifact_hash,
        "flagtree_revision": args.candidate_revision, "flagmega_revision": args.candidate_flagmega,
        "source": source,
        "samples_ms_per_token": samples, "candidate_median_ms_per_token": candidate,
        "candidate_tokens_per_second": 1000 / candidate,
        "baseline_median_ms_per_token": reference, "max_slowdown": MAX_SLOWDOWN if baseline else None,
        "baseline_tokens_per_second": 1000 / reference if reference is not None else None,
    }
    if baseline:
        print(f"Matched baseline {json.dumps(baseline)}", flush=True)
    else:
        print("No recorded Llama baseline matches this GPU, application clocks, and recorded power cap. "
              "Reporting measured latency.",
              flush=True)
    print(json.dumps(report, indent=2), flush=True)
    if args.result_json:
        args.result_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if reference is not None and candidate > reference * (1 + MAX_SLOWDOWN):
        raise SystemExit("Llama decode performance regressed.")


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-revision", required=True)
    parser.add_argument("--candidate-flagmega", required=True)
    parser.add_argument("--result-json", type=Path)
    baseline = parser.add_mutually_exclusive_group()
    baseline.add_argument("--baseline", type=Path, default=BASELINE)
    baseline.add_argument("--record-baseline", action="store_const", const=None, dest="baseline",
                          help="Report samples for baseline collection without comparing them")
    args = parser.parse_args()
    hardware = device_info(torch)
    print(f"Llama 3.2 1B, 16 layers, BF16 seed {WEIGHT_SEED}, {hardware['gpu']} ({TARGET}), "
          f"PyTorch {hardware['pytorch']}, CUDA {hardware['cuda']}", flush=True)
    with tempfile.TemporaryDirectory(prefix="flagmega-llama-gate-") as directory:
        run_gate(args, Path(directory), hardware)


if __name__ == "__main__":
    main()
