#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Measure the compiled SM90 RMSNorm, gate/up and SiLU-mul kernel on real weights."""

import argparse
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import statistics
import subprocess
import sys

from safetensors import safe_open
import torch
from torch.nn import functional as F

from flagmega import ir, runtime


CHECKPOINT = Path(os.getenv("FLAGMEGA_LLAMA_CHECKPOINT", "/root/models/Llama-3.2-1B-Instruct"))
LAYERS = 16
K = 2048
N = 8192
EPSILON = 1e-5
PLACEMENT = ir.Placement((8, 16), "yx", "bb")
BOUNDARY = (
    "16-layer Llama-3.2-1B batch-1 BF16 fused post-attn RMSNorm + gate/up GEMV "
    "(2048->2x8192) + SiLU-mul, cold-L2 (128MB flush untimed), mean of 20 CUDA-event "
    "kernel-only launches per run on 1x NVIDIA H800"
)


def emit_input(path):
    broadcast = ir.SBP.broadcast()
    weight_split = ir.SBP.split_contiguous((0, 1), granularity=N // (8 * math.prod(PLACEMENT.hierarchy)))

    def distributed(shape, policies):
        return ir.DistributedType(ir.tensor_type("bfloat16", shape), policies, PLACEMENT)

    class Bench(ir.Module):
        def __init__(self):
            super().__init__(
                dialect="high_level", stage="constant_parameters_lifted", entry="main",
                metadata={"mode": "decode-1", "auto_distribution": {"placement": PLACEMENT.to_data()}},
            )

        def forward(self):
            raw = self.input("after_attn", distributed((1, K), (broadcast,) * 2))
            affine = distributed((K,), (broadcast,))
            scale = self.input("scale", affine)
            bias = ir.F.builtin.splat_const(affine, 0.0, name="zero_bias")
            weight = distributed((K // 16, N // 8, 2, 64), (broadcast, weight_split, broadcast, broadcast))
            gate = self.input("gate", weight)
            up = self.input("up", weight)
            owners = math.prod(PLACEMENT.hierarchy)
            result = ir.F.ftt.rms_packed_dense_matmul_glu(
                raw, scale, bias, gate, up, epsilon=EPSILON,
                norm_tree_group_size=K // owners, norm_partial_group_size=min(32, owners),
                round_before_scale=True, name="silu_out",
            )
            self.function("main", (raw, scale, gate, up), (result,))

    ir.emit_module(Bench().build(), path)


def compile_kernel(out_dir, geometry):
    def cli(*args):
        command = [sys.executable, "-m", "flagmega", *map(str, args), "--json"]
        output = subprocess.run(command, capture_output=True, text=True)
        with (out_dir / "standalone-compile.log").open("a") as log:
            log.write(shlex.join(command) + "\n" + output.stdout + output.stderr)
        if output.returncode:
            if output.returncode == 30:
                print(output.stdout + output.stderr, file=sys.stderr)
                raise SystemExit(30)
            raise RuntimeError(f"{shlex.join(command)}\n{output.stdout}{output.stderr}")
        return json.loads(output.stdout)

    target = ("--target", "nvidia-sm90", "--codegen-backend", "triton", "--placement", "yx=8x16/bb")
    source = out_dir / "standalone-input.py"
    artifact = out_dir / "standalone-artifact"
    emit_input(source)
    cli("verify", source, "--expect-stage", "constant_parameters_lifted", "--expect-dialect", "high_level")
    if geometry:
        proposal = out_dir / "standalone-proposal"
        cli("compile", "--input", source, *target, "--stop-after", "propose-tir", "--output", proposal)
        selected = proposal / "ir/final.py"
        cli("verify", selected, "--expect-stage", "selected_tir_variants", "--expect-dialect", "high_level")
        point, = [
            point for point in cli("candidates", selected)["selection_points"] if point["owner"] == "silu_out"
        ]
        block_k, capacity = geometry.split("x")
        candidate = f"tir.dense_matmul_glu.explicit_rms_tma_bk{block_k}_c{capacity}"
        decision = out_dir / "standalone-selection.json"
        lowered = out_dir / "standalone-lowered.py"
        cli("select", selected, "--point", point["id"], "--candidate", candidate,
            "--rationale", "Measure this pipeline geometry against the other verified candidates.", "--output", decision)
        cli("stage", "lower-tir", "--input", selected, "--decisions", decision, *target, "--output", lowered)
        cli("verify", lowered, "--expect-stage", "selected_tir", "--expect-dialect", "semantic_tir")
        source = lowered
    cli("compile", "--input", source, "--checkpoint", CHECKPOINT, *target, "--emit-executable", "--output", artifact)
    verification = cli("artifact", "verify", artifact)
    return artifact, verification["module"]["semantic_hash"]


def pack(weight):
    return weight.reshape(N // 8, 8, K // 16, 16).permute(2, 0, 1, 3).reshape(K // 16, N // 8, 2, 64).contiguous()


def load_residuals(path):
    if not path.is_file():
        return capture_reference_residuals()
    payload = torch.load(path, map_location="cuda:0", weights_only=True)
    rows = payload["after_attn"]
    if rows.shape != (LAYERS, K) or rows.dtype != torch.bfloat16 or not rows.isfinite().all():
        raise RuntimeError(f"Expected finite BF16 residual rows of shape {(LAYERS, K)} in {path}")
    return rows, {
        "residuals": str(path),
        "residuals_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "context_token_ids": payload["context_token_ids"],
        "hazy_commit": payload["hazy_commit"],
    }



def capture_reference_residuals():
    from transformers import AutoModelForCausalLM

    bench = Path(__file__).resolve().parents[1]
    prompt = json.loads((bench / "prompts.json").read_text())["prompt_ids"]
    generated = json.loads((bench / "reference_ppl.json").read_text())["hf_greedy_tokens"]
    context = (prompt + generated)[:160]
    model = AutoModelForCausalLM.from_pretrained(
        CHECKPOINT, local_files_only=True, dtype=torch.bfloat16,
    ).to("cuda:0").eval()

    rows = []

    def save_row(_module, args):
        rows.append(args[0][0, -1].clone())

    with ExitStack() as hooks:
        for layer in model.model.layers:
            hook = layer.post_attention_layernorm.register_forward_pre_hook(save_row)
            hooks.callback(hook.remove)
        model.model(input_ids=torch.tensor([context], device="cuda:0"), use_cache=False)
    return torch.stack(rows), {"context_token_ids": context, "residual_source": "Hugging Face BF16"}

def prepare_layers(artifact, stack, residuals):
    with safe_open(CHECKPOINT / "model.safetensors", framework="pt", device=0) as checkpoint:
        launches, references = [], []
        for layer in range(LAYERS):
            prefix = f"model.layers.{layer}."
            scale, gate, up = (
                checkpoint.get_tensor(prefix + name)
                for name in ("post_attention_layernorm.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight")
            )
            if any(weight.dtype != torch.bfloat16 for weight in (scale, gate, up)):
                raise RuntimeError(f"Layer {layer} does not have BF16 weights")
            raw = residuals[layer:layer + 1].contiguous()
            normalized = raw.float() * torch.rsqrt(raw.float().square().mean(dim=-1, keepdim=True) + EPSILON)
            normalized = normalized * scale.float()
            reference = (F.silu(F.linear(normalized, gate.float())) * F.linear(normalized, up.float())).bfloat16()
            inputs = (raw, scale, pack(gate), pack(up))
            module = runtime.load(artifact, device="cuda:0")
            stack.callback(module.close)
            out = module.create_outputs()
            module.prepare(*inputs, output=out)
            launches.append((module, out, inputs))
            references.append(reference)
    return launches, references


def check_parity(launches, references):
    report = []
    for layer, ((_, out, _), reference) in enumerate(zip(launches, references, strict=True)):
        actual, expected = out.flatten().float(), reference.flatten().float()
        delta = actual - expected
        metrics = {
            "layer": layer,
            "finite": bool(torch.isfinite(actual).all() & torch.isfinite(expected).all()),
            "cosine": F.cosine_similarity(actual, expected, dim=0).item(),
            "relative_l2": (delta.norm() / expected.norm()).item(),
            "peak_normalized_max_abs": (delta.abs().max() / expected.abs().max()).item(),
        }
        report.append(metrics)
    return report


def measure(launch, stream, runs):
    flush = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device="cuda:0")
    graph = torch.cuda.CUDAGraph()
    stream.synchronize()
    with torch.cuda.graph(graph, stream=stream):
        launch()
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))

    def sample():
        flush.add_(1)
        start.record(stream)
        graph.replay()
        end.record(stream)
        end.synchronize()
        elapsed = start.elapsed_time(end)
        if not math.isfinite(elapsed) or elapsed <= 0:
            raise RuntimeError(f"Invalid CUDA event time {elapsed}")
        return elapsed

    warmups = [sample() for _ in range(5)]
    samples = []
    for run in range(runs):
        samples.append([sample() for _ in range(20)])
        print(f"Run {run + 1}: {statistics.mean(samples[-1])!r} ms", flush=True)
    return warmups, samples


def environment():
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "NVIDIA H800":
        raise RuntimeError("Expected a single leased NVIDIA H800")
    uuid = f"GPU-{torch.cuda.get_device_properties(0).uuid}"
    driver, graphics, memory, power = subprocess.check_output(
        ["nvidia-smi", "-i", uuid, "--query-gpu=driver_version,clocks.applications.graphics,clocks.applications.memory,power.limit",
         "--format=csv,noheader,nounits"], text=True,
    ).strip().split(", ")
    import triton

    try:
        flagtree = subprocess.check_output(
            ["git", "-C", str(Path(triton.__file__).resolve().parent), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL, text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        flagtree = str(getattr(triton, "__version__", "unknown"))
    return {
        "gpu": "NVIDIA H800", "gpu_uuid": uuid, "driver": driver, "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "application_graphics_clock_mhz": graphics, "application_memory_clock_mhz": memory,
        "power_limit_w": power,
        "flagtree": flagtree,
    }


def write_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--after-attn", type=Path, help="Saved BF16 rows from the matched reference workload")
    parser.add_argument("--geometry", choices=("512x3", "512x4", "1024x2", "1024x3"))
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    env = environment()
    artifact, semantic_hash = compile_kernel(out_dir, args.geometry)
    stream = torch.cuda.Stream(device="cuda:0")
    with torch.inference_mode(), torch.cuda.stream(stream), ExitStack() as stack:
        residual_path = args.after_attn or Path(os.getenv("FLAGMEGA_JOB_DIR", out_dir)) / "after_attn.pt"
        if args.after_attn is not None and not residual_path.is_file():
            raise FileNotFoundError(residual_path)
        residuals, workload = load_residuals(residual_path)
        launches, references = prepare_layers(artifact, stack, residuals)

        def launch():
            for module, out, inputs in launches:
                module.run_into(out, *inputs)

        launch()
        parity = check_parity(launches, references)
        write_json(out_dir / "parity.json", parity)
        if not all(
            row["finite"] and row["cosine"] > 0.9999 and row["relative_l2"] <= 0.015
            and row["peak_normalized_max_abs"] <= 0.025 for row in parity
        ):
            raise RuntimeError(f"Standalone numerical parity failed. See {out_dir / 'parity.json'}")
        warmups, samples = measure(launch, stream, args.runs)
    runs = [statistics.mean(sample) for sample in samples]
    write_json(out_dir / "runs.json", {
        "command": sys.orig_argv,
        "runs": runs,
        "runs_ms": runs,
        "unit": "ms",
        "boundary": BOUNDARY,
        "environment": env,
        "target": "nvidia-sm90",
        "artifact_semantic_hash": semantic_hash,
        "geometry": args.geometry,
        "workload": workload,
        "warmups_ms": warmups,
        "step_samples_ms": samples,
    })


if __name__ == "__main__":
    main()
