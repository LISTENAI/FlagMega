#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Build and verify the four static SM120 Triton-TLE text-to-image artifacts."""

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
from math import isfinite
from pathlib import Path

HERE = Path(__file__).resolve().parent
TARGET = "nvidia-sm120"
WORKLOAD = HERE.parent / "benchmark/prompts.json"
REFERENCE_DIR = HERE.parent / ".local/sota-reference"
VISUAL_TOKENS = 4096
CHECKPOINT_FILES = {
    "text": "text_encoders/qwen3vl_8b_nvfp4.safetensors",
    "dit": "diffusion_models/qwen_image_2.1_nvfp4.safetensors",
    "vae": "vae/qwen_image_2.1_vae_bf16.safetensors",
}
PHASES = {
    "text_encoder_prefill": ("text", "main"),
    "dit_cond_prefill": ("dit", "encode_condition"),
    "dit_denoise_step": ("dit", "denoise_step"),
    "vae_decode": ("vae", "main"),
}


def flagmega(*arguments):
    command = [sys.executable, "-m", "flagmega", *map(str, arguments), "--json"]
    print(f"$ {shlex.join(command)}", flush=True)
    run = subprocess.run(command, capture_output=True, text=True)
    print(run.stdout, end="", flush=True)
    print(run.stderr, end="", file=sys.stderr, flush=True)
    if run.returncode:
        raise SystemExit(run.returncode)
    return json.loads(run.stdout)


def triton_cache(cache):
    cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TRITON_CACHE_DIR", str(cache / "triton-seed"))


def manifest_digest(artifact):
    return hashlib.sha256((artifact / "artifact.json").read_bytes()).hexdigest()


def read_workload(path, suite=None):
    workload = json.loads(path.read_text())
    ids = workload["token_ids"]
    start = workload["conditioning_start"]
    starts = [i for i, token in enumerate(ids) if token == 151644]
    if (any(type(token) is not int or not 0 <= token < 151936 for token in ids)
            or 151655 in ids or len(starts) < 2 or start != starts[1]):
        raise ValueError("Expected text-only Qwen3-VL chat tokens and a slice starting at the user turn.")
    sigmas = workload["sigmas"]
    if (workload["steps"] != 40 or len(sigmas) != workload["steps"] + 1
            or sigmas[0] != 1.0 or sigmas[-1] != 0.0 or not all(map(isfinite, sigmas))
            or any(current <= following for current, following in zip(sigmas, sigmas[1:]))):
        raise ValueError("Expected a decreasing 40-step Euler schedule from sigma 1 to 0.")
    noise = workload["noise"]
    if ((workload["height"], workload["width"], workload["cfg"]) != (1024, 1024, 1.0)
            or noise["shape"] != [1, 64, 1, 64, 64] or noise["device"] != "cpu"
            or noise["dtype"] != "float32" or noise["seed"] != workload["seed"]):
        raise ValueError("Expected 1024×1024 CFG=1 with the fixture's FP32 CPU noise recipe.")
    if suite is not None and (len(ids), len(ids) - start) != (suite["text_tokens"], suite["prefix_tokens"]):
        raise ValueError("Workload text and prefix extents differ from the compiled suite.")
    return workload


def initial_noise(workload):
    import torch

    noise = workload["noise"]
    generator = torch.Generator(device="cpu").manual_seed(noise["seed"])
    return torch.randn(noise["shape"], dtype=torch.float32, device="cpu", generator=generator)


def latent_tokens(latents):
    return latents.flatten(2).transpose(1, 2)[0].contiguous()


def rotary_dit(prefix, height, width, axes):
    import torch

    axis = torch.arange(prefix, dtype=torch.float32)
    cond = axis[:, None].expand(-1, 3)
    h = torch.arange(height, dtype=torch.float32) - (height - height // 2)
    w = torch.arange(width, dtype=torch.float32) - (width - width // 2)
    y, x = torch.meshgrid(h, w, indexing="ij")
    img = torch.stack((torch.full_like(y, prefix), y, x), -1).flatten(0, 1)

    def table(positions):
        axes_freq = []
        for axis, dim in enumerate(axes):
            inv = 1.0 / torch.pow(10_000, torch.arange(0, dim, 2, dtype=torch.float32) / dim)
            phase = torch.outer(positions[:, axis], inv)
            axes_freq.append(torch.polar(torch.ones_like(phase), phase))
        freq = torch.cat(axes_freq, -1)
        return torch.stack((freq.real, freq.imag), 1)

    return table(cond), table(img)


def emit_profile_input(path, artifact, workload, reference_path=None):
    import torch

    from flagmega.runtime import load

    with load(artifact) as runtime:
        metadata = runtime.manifest["metadata"]
        prefix_tokens = len(workload["token_ids"]) - workload["conditioning_start"]
        _, image_rotary = rotary_dit(prefix_tokens, metadata["latent_height"],
                                     metadata["latent_width"], metadata["axes_dims_rope"])
        inputs = {
            "noisy_latent_tokens": latent_tokens(initial_noise(workload)).bfloat16(),
            "sigma": torch.tensor(workload["sigmas"][:1], dtype=torch.float32),
            "rotary_cos_sin": image_rotary,
        }
        if reference_path is not None:
            reference = torch.load(reference_path, map_location="cpu", weights_only=True)
            for name in ("cond_k", "cond_v"):
                value = reference[name]
                if not value.isfinite().all() or not value.flatten(1).ne(0).any(1).all():
                    raise ValueError(f"Expected finite, non-zero profile input for every layer of {name!r}.")
                inputs[name] = value.transpose(0, 1).contiguous() if metadata.get("model_entries") else value
        bundle = {}
        for slot in runtime.prepare_arguments:
            name = slot["buffer"]
            spec = runtime.buffer_plan.buffer_map[name]
            dtype = getattr(torch, spec.dtype.value)
            if name in inputs:
                value = inputs[name]
            elif name in ("cond_k", "cond_v") or slot.get("role") == "result":
                # The LightX2V bundle provides conditioning but no projected K/V.
                value = torch.zeros(spec.shape, dtype=dtype)
            else:
                raise ValueError(f"Unexpected denoise prepare slot {name!r}.")
            if value.shape != tuple(spec.shape) or value.dtype != dtype or not value.is_contiguous():
                raise ValueError(f"Profile input disagrees with the denoise ABI for {name!r}.")
            bundle[name] = value
    pending = path.with_suffix(".tmp")
    torch.save(bundle, pending)
    pending.replace(path)


def verify_suite(root):
    suite = json.loads((root / "suite.json").read_text())
    for name in PHASES:
        manifest = flagmega("artifact", "verify", root / name)["artifact"]
        if (manifest["target"] != TARGET or manifest["codegen_backend"] != "triton"
                or manifest["status"] != "executable" or (manifest["metadata"].get("component") != name and manifest["entry"] != PHASES[name][1])
                or manifest_digest(root / name) != suite["artifacts"][name]):
            raise ValueError(f"{name} disagrees with the verified suite manifest.")
    triton_cache(Path(suite["cache"]))
    return suite


def build(args):
    root = args.output.resolve()
    checkpoint_dir = args.checkpoint_root.resolve()
    cache = args.cache.resolve()
    checkpoints = {name: checkpoint_dir / relative for name, relative in CHECKPOINT_FILES.items()}
    if any(not file.is_file() for file in checkpoints.values()):
        raise FileNotFoundError("Expected all three safetensors files under " + str(checkpoint_dir))
    workload = read_workload(args.workload)
    text_tokens = len(workload["token_ids"])
    prefix_tokens = text_tokens - workload["conditioning_start"]
    if args.text_tokens not in (None, text_tokens) or args.prefix_tokens not in (None, prefix_tokens):
        raise ValueError("Explicit token counts must match the workload fixture.")
    triton_cache(cache)
    ir_dir = root / "imported"
    ir_dir.mkdir(parents=True, exist_ok=True)
    hashes = {}
    rdata_bytes = {}
    for phase, (component, entry) in PHASES.items():
        count = text_tokens if component == "text" else prefix_tokens if component == "dit" else 1
        checkpoint = checkpoints[component]
        imported = ir_dir / f"{phase}.py"
        artifact = root / phase
        bucket = () if component == "vae" else ("--buckets", str(count))
        flagmega("import", "--model", checkpoint, "--full-model", "--entry", entry, *bucket, "--output", imported)
        flagmega("verify", imported, "--expect-stage", "imported", "--expect-dialect", "high_level")
        flagmega("compile", "--input", imported, "--checkpoint", checkpoint, "--target", TARGET,
                 "--codegen-backend", "triton", "--emit-executable", "--rdata-cache-dir", cache / "rdata",
                 "--output", artifact)
        flagmega("verify", artifact / "ir/final.py", "--expect-stage", "bufferized_tir",
                 "--expect-dialect", "bufferized_tir")
        manifest = flagmega("artifact", "verify", artifact)["artifact"]
        if (manifest["target"] != TARGET or manifest["codegen_backend"] != "triton"
                or manifest["status"] != "executable" or manifest["entry"] != entry):
            raise ValueError(f"{phase} disagrees with the expected executable target and component.")
        hashes[phase] = manifest_digest(artifact)
        rdata_bytes[phase] = manifest["rdata"]["nbytes"]
    profile_input = cache / "profile_input_denoise_step.pt"
    emit_profile_input(profile_input, root / "dit_denoise_step", workload, args.profile_reference)
    config = {"artifacts": hashes, "cache": str(cache), "checkpoints": {n: str(p) for n, p in checkpoints.items()},
              "text_tokens": text_tokens, "prefix_tokens": prefix_tokens, "rdata_bytes": rdata_bytes,
              "profile_input": str(profile_input)}
    pending = root / "suite.json.tmp"
    pending.write_text(json.dumps(config, indent=2) + "\n")
    pending.replace(root / "suite.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workload", type=Path, default=WORKLOAD, help="JSON workload fixture.")
    parser.add_argument("--text-tokens", type=int, help="Assert the full chat-template token count.")
    parser.add_argument("--prefix-tokens", type=int, help="Assert the token count from the user turn onward.")
    parser.add_argument("--cache", type=Path, default=HERE.parent / ".local/cache")
    parser.add_argument("--profile-reference", type=Path, help="Tensor bundle with real condition K/V for denoise profiling.")
    build(parser.parse_args())


if __name__ == "__main__":
    main()
