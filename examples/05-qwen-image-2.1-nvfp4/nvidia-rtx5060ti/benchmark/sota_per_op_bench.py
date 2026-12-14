#!/usr/bin/env python3
"""Replay the pinned EMBER LightX2V operators on a leased RTX 5060 Ti."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
from functools import partial
import json
import math
import os
from pathlib import Path
import shlex
import statistics
import subprocess
import sys
import time
from unittest.mock import patch

sys.dont_write_bytecode = True
from benchmark_sota import HERE, LIGHTX2V_COMMIT, MODEL, SOTA, STAGES, WORK, git_head, write_json

SOFTWARE = f"lightx2v@{LIGHTX2V_COMMIT[:12]}"
QKV_OUT = "dit_nvfp4_qkv_out"
QKV = "dit_nvfp4_qkv"
OUT = "dit_nvfp4_attn_out"
GATE_UP = "dit_nvfp4_mlp_gate_up"
GATE_UP_GEMM = "dit_nvfp4_mlp_gate_up_gemm_only"
DOWN = "dit_nvfp4_mlp_down"
SDPA = "dit_sdpa_attn"
SDPA_ONLY = "dit_sdpa_attn_only"
NORM = "dit_norm_mod_rope"
VAE = "vae_decode_full"
TEXT = "text_encoder_full"
PRIMARY = (QKV_OUT, GATE_UP, DOWN, SDPA, NORM, VAE, TEXT)
BOUNDARIES = {
    QKV_OUT: "One denoise step, 32 layers × (three Q/K/V and one output projection)",
    QKV: "One denoise step, 32 layers × three Q/K/V projections",
    OUT: "One denoise step, 32 layers × one attention output projection",
    GATE_UP: "One denoise step, 32 layers × fused gate_up projection and SwiGLU",
    GATE_UP_GEMM: "One denoise step, 32 gate_up projections through the BF16 GEMM output",
    DOWN: "One denoise step, 32 MLP down projections",
    SDPA: "One denoise step, 32 pairs of prefix+image K/V concatenations and cuDNN SDPA",
    SDPA_ONLY: "One denoise step, 32 cuDNN SDPA calls with pre-concatenated K/V",
    NORM: "One denoise step, 32 layers × (norm1 and scale, QK RMSNorm and 3-axis RoPE, fused residual/norm/scale, fused residual add)",
    VAE: "One resident BF16 VAE decode from final Euler latents to [1, 4, 1024, 1024] RGBA",
    TEXT: "One resident 36-layer Qwen3-VL NVFP4 prefill, including tokenization, through the 90-token conditioning slice",
}
SPAN_COUNTS = {QKV: 32, OUT: 32, GATE_UP: 32, GATE_UP_GEMM: 32, DOWN: 32,
               SDPA: 32, SDPA_ONLY: 32, NORM: 128, VAE: 1, TEXT: 1}
RECONCILIATION_RTOL = 0.05


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--op", choices=("all", *BOUNDARIES), required=True)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, default=MODEL)
    parser.add_argument("--reference-dir", type=Path, default=WORK / ".local/sota-reference")
    parser.add_argument("--lightx2v-dir", type=Path, default=SOTA / "LightX2V")
    args = parser.parse_args()
    if args.runs < 2:
        parser.error("--runs must be at least 2")
    return args


def configure_runtime(args):
    cache_root = Path(os.environ.get("FLAGMEGA_JOB_DIR", args.out_dir))
    for key, value in {
        "CUDA_HOME": "/usr/local/cuda-12.8",
        "FLASHINFER_CUDA_ARCH_LIST": "12.0a",
        "FLASHINFER_WORKSPACE_BASE": str(cache_root),
        "TRITON_CACHE_DIR": str(cache_root / "triton-cache"),
        "MAX_JOBS": "4",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "TOKENIZERS_PARALLELISM": "false",
    }.items():
        os.environ.setdefault(key, value)
    sys.path.insert(0, str(args.lightx2v_dir.resolve()))
    if git_head(args.lightx2v_dir) != LIGHTX2V_COMMIT:
        raise ValueError(f"Expected LightX2V at {LIGHTX2V_COMMIT}")


class CudaSpans:
    """Record only operator work on the current stream, with eviction outside events."""

    def __init__(self, torch, selected, evict=None):
        self.end_index = defaultdict(int)
        self.evict = evict
        self.events = {
            name: [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                   for _ in range(SPAN_COUNTS[name])]
            for name in selected
        }
        # Initialize CUDA events before measuring Python dispatch gaps between them.
        for pairs in self.events.values():
            for start, end in pairs:
                start.record()
                end.record()
        torch.cuda.synchronize()

    def start(self, name, *, flush=True):
        pairs = self.events.get(name)
        if pairs is None:
            return None
        if flush and self.evict is not None:
            self.evict.zero_()
        pair = pairs[self.end_index[name]]
        self.end_index[name] += 1
        pair[0].record()
        return pair[1]

    def call(self, name, fn, *args, **kwargs):
        end = self.start(name)
        output = fn(*args, **kwargs)
        if end is not None:
            end.record()
        return output

    def totals(self):
        totals = {}
        for name, pairs in self.events.items():
            if self.end_index[name] != len(pairs):
                raise ValueError(f"{name} recorded {self.end_index[name]} of {len(pairs)} expected spans")
            pairs[-1][1].synchronize()
            totals[name] = math.fsum(start.elapsed_time(end) for start, end in pairs)
        if QKV in totals and OUT in totals:
            totals[QKV_OUT] = totals[QKV] + totals[OUT]
        return totals


def run(args, summary, reports):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    import triton

    from lightx2v.common.ops.silu_mul import fused_silu_mul
    from lightx2v.models.networks.qwen_image_21.infer import transformer_infer as native
    from lightx2v.models.networks.qwen_image_21.infer.pre_infer import build_token_layout
    from lightx2v.models.schedulers.qwen_image_21.scheduler import QwenImage21Scheduler
    from lightx2v.utils.registry_factory import ATTN_WEIGHT_REGISTER
    from sota_lightx2v import DIT_FILE, ResidentDiT, ResidentTextEncoder, ResidentVAE

    class CudnnSDPA:
        def __init__(self):
            self.base = ATTN_WEIGHT_REGISTER["torch_sdpa"]()

        def apply(self, q, k, v):
            with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                return self.base.apply(q, k, v)

    class FixedEuler(QwenImage21Scheduler):
        def prepare(self, noise, sigmas):
            self.latents = noise.flatten(2).transpose(1, 2).contiguous().cuda()
            self.sigmas = sigmas.cuda()
            self.timesteps = self.sigmas[:-1] * self.num_train_timesteps
            self.step_index = 0

        def step_post(self):
            sigma = self.sigmas[self.step_index]
            denoised = self.latents - self.noise_pred.float() * sigma
            derivative = (self.latents - denoised) / sigma
            self.latents = self.latents + derivative * (self.sigmas[self.step_index + 1] - sigma)

    def check(name, actual, expected, *, exact=True):
        if isinstance(expected, tuple):
            for i, (value, ref) in enumerate(zip(actual, expected, strict=True)):
                check(f"{name}[{i}]", value, ref, exact=exact)
            return
        if actual.shape != expected.shape or actual.dtype != expected.dtype:
            raise ValueError(f"{name}: got {actual.shape} {actual.dtype}, expected {expected.shape} {expected.dtype}")
        if not bool(torch.isfinite(actual).all()):
            raise ValueError(f"{name} produced a nonfinite output")
        if exact:
            if not torch.equal(actual, expected):
                raise ValueError(f"{name} differs from the native or saved LightX2V output")
        else:
            error = float((actual.float() - expected.float()).norm() / expected.float().norm())
            if not error <= 5e-3:
                raise ValueError(f"{name} relative RMSE {error} exceeds 0.005")
            summary["reference_relative_rmse"][name] = error

    def block_replay(index, block, x, modulation, rotary, positions, cached_k, cached_v,
                     *, timer=None, expected=None):
        scale1, gate1, scale2, gate2 = modulation
        ops = infer.block_ops

        def span(name, fn, *values):
            return fn(*values) if timer is None else timer.call(name, fn, *values)

        def compare(name, value):
            if expected is not None:
                check(f"layer {index} {name}", value, expected[name])

        def project_qkv(h):
            return block.q.apply(h), block.k.apply(h), block.v.apply(h)

        def normalize_rotate(q, k):
            q, k = native.apply_qk_rms_norm(q, k, block.norm_q, block.norm_k,
                                            use_triton=infer.use_fused_qk_rms_norm)
            compare("qk_norm", (q, k))
            return infer.rope.apply(q, k, rotary, positions=positions)

        def concat_attention(q, k, v):
            return block.attention.apply(q, torch.cat((cached_k, k)), torch.cat((cached_v, v)))

        h = span(NORM, lambda: block.norm1.apply(x) * scale1)
        compare("norm1_scaled", h)
        q, k, v = span(QKV, project_qkv, h)
        for name, value in (("q", q), ("k", k), ("v", v)):
            compare(name, value)
        q, k, v = (value.reshape(4096, 32, 128) for value in (q, k, v))
        q, k = span(NORM, normalize_rotate, q, k)
        compare("rope", (q, k))
        attention = span(SDPA, concat_attention, q, k, v)
        compare("attention", attention)
        if expected is not None or (timer is not None and SDPA_ONLY in timer.events):
            keys, values = torch.cat((cached_k, k)), torch.cat((cached_v, v))
            compare("attention_only", span(SDPA_ONLY, block.attention.apply, q, keys, values))
        update = span(OUT, block.out.apply, attention)
        compare("out", update)
        x, h = span(NORM, ops.fused_residual_norm_scale, x, update, gate1, scale2, block.norm2.eps)
        compare("residual_norm_scale", (x, h))
        gate_end = timer.start(GATE_UP) if timer is not None else None
        gemm_end = timer.start(GATE_UP_GEMM, flush=gate_end is None) if timer is not None else None
        gate_up = block.gate_up.apply(h)
        if gemm_end is not None:
            gemm_end.record()
        compare("gate_up", gate_up)
        hidden = fused_silu_mul(*gate_up.chunk(2, dim=-1))
        if gate_end is not None:
            gate_end.record()
        compare("swiglu", hidden)
        update = span(DOWN, block.down.apply, hidden)
        compare("down", update)
        output = span(NORM, ops.fused_residual_add, x, update, gate2)
        compare("residual_add", output)
        return output

    def validate_block(index, block, *values):
        """Capture named outputs from the unchanged E2E block on these exact inputs."""
        captured = {}

        def trace(stack, obj, attr, name, *, input_name=None, clone=False):
            call = getattr(obj, attr)

            def record(*inputs, **kwargs):
                if input_name:
                    captured[input_name] = inputs[0]
                result = call(*inputs, **kwargs)
                if clone:
                    result_snapshot = tuple(x.clone() for x in result) if isinstance(result, tuple) else result.clone()
                else:
                    result_snapshot = result
                captured[name] = result_snapshot
                return result

            stack.enter_context(patch.object(obj, attr, record))

        with ExitStack() as stack:
            # Fused RMSNorm mutates Q/K, then FlashInfer mutates them again for RoPE.
            for name in ("q", "k", "v", "out", "gate_up", "down", "attention"):
                trace(stack, getattr(block, name), "apply", name,
                      input_name={"q": "norm1_scaled", "down": "swiglu"}.get(name), clone=name in ("q", "k"))
            trace(stack, native, "apply_qk_rms_norm", "qk_norm", clone=True)
            trace(stack, infer.rope, "apply", "rope")
            trace(stack, infer.block_ops, "fused_residual_norm_scale", "residual_norm_scale")
            trace(stack, infer.block_ops, "fused_residual_add", "residual_add")
            original = infer.infer_block(block, *values)
        captured["attention_only"] = captured["attention"]
        replay = block_replay(index, block, *values, expected=captured)
        check(f"layer {index} output", replay, original)
        return original

    def decode():
        image = vae.decode(final_latent, size)
        if image.shape != (1, 4, *size) or image.dtype != torch.bfloat16:
            raise ValueError(f"Expected native BF16 NCHW RGBA, got {image.shape} {image.dtype}")
        return image

    def rgba(image):
        return (image[0].float().permute(1, 2, 0) * 0.5 + 0.5).clamp_(0, 1).contiguous()

    def seeded_noise():
        return torch.randn(shape, dtype=torch.float32, device="cpu",
                           generator=torch.Generator(device="cpu").manual_seed(fixture["noise"]["seed"]))

    def prepare_request(embeds, noise, sigmas):
        scheduler.prepare(noise, sigmas)
        layout = build_token_layout(torch.zeros(len(embeds), dtype=torch.bool), [(1, *shape[-2:])],
                                    config["axes_dims_rope"], infer.rope)
        layout.repeats = layout.repeats.cuda()
        if (layout.prefix_len, layout.target_len) != (90, 4096):
            raise ValueError("Expected 90 condition and 4096 image tokens")
        inputs = {"cond": {"prompt_embeds": embeds, "layout": layout}}
        dit.prefill_condition_kv(inputs)
        return inputs

    def step(inputs, index):
        scheduler.step_pre(index)
        dit.infer(inputs)
        scheduler.step_post()

    def e2e(*, timed):
        events = [torch.cuda.Event(enable_timing=True) for _ in range(len(STAGES) + 1)] if timed else None

        def mark(index):
            if events is not None:
                events[index].record()

        start = time.perf_counter_ns() if timed else None
        mark(0)
        ids, embeds = text.infer()
        mark(1)
        inputs = prepare_request(embeds, seeded_noise(), torch.tensor(fixture["sigmas"], dtype=torch.float32, device="cuda"))
        mark(2)
        for index in range(fixture["steps"]):
            step(inputs, index)
        mark(3)
        dit.clear_condition_kv()
        latent = scheduler.latents
        pixels = rgba(vae.decode(latent, size))
        mark(4)
        torch.cuda.synchronize()
        elapsed = (time.perf_counter_ns() - start) / 1e6 if start is not None else None
        scheduler.clear()
        outputs = ids, embeds, latent.transpose(1, 2).reshape(shape), pixels
        if events is None:
            return outputs, None
        return outputs, {
            "wall_ms": elapsed,
            "stages_ms": {name: events[i].elapsed_time(events[i + 1]) for i, name in enumerate(STAGES)},
        }

    def check_e2e(outputs, label):
        ids, embeds, latent, pixels = outputs
        check("token_ids", ids.unsqueeze(0), reference["token_ids"])
        check("conditioning", embeds, reference["conditioning"])
        check(f"{label}_step_40_latent", latent, reference["step_40_latent"], exact=False)
        check(f"{label}_decoded_rgba", pixels, reference["decoded_rgba"], exact=False)

    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError("Expected one leased SM120 CUDA GPU")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    device = torch.cuda.get_device_properties(0)
    gpu, driver = subprocess.check_output([
        "nvidia-smi", "-i", os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
        "--query-gpu=name,driver_version", "--format=csv,noheader,nounits",
    ], text=True).strip().split(", ")
    baseline = json.loads((args.reference_dir / "sota_baseline.json").read_text())
    flagtree = Path(triton.__file__).resolve().parents[1]
    environment = {
        "gpu": gpu, "driver": driver, "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "target": "sm_120a", "flagtree": git_head(flagtree), "triton": triton.__version__,
        "flagtree_dirty": bool(subprocess.check_output(["git", "-C", str(flagtree), "status", "--porcelain"])),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu_memory_bytes": device.total_memory, "l2_flush_bytes": 256 * 1024 * 1024,
        "lightx2v_commit": LIGHTX2V_COMMIT, "cutlass_commit": git_head(args.lightx2v_dir.parent / "cutlass"),
        "checkpoint_commit": baseline["checkpoint_commit"], "checkpoint": str(args.model_dir),
        "reference": str(args.reference_dir / "reference_tensors.pt"), "attention": baseline["attention"],
    }
    if gpu != "NVIDIA GeForce RTX 5060 Ti" or baseline["attention"] != "torch_sdpa_cudnn":
        raise ValueError("Expected RTX 5060 Ti and the pinned cuDNN SDPA reference")
    for field in ("gpu", "driver", "torch", "flagtree", "target"):
        if environment[field] != baseline["environment"][field]:
            raise ValueError(f"Baseline environment mismatch for {field}")
    for field in ("lightx2v_commit", "cutlass_commit"):
        if environment[field] != baseline[field]:
            raise ValueError(f"Baseline revision mismatch for {field}")
    summary["environment"].update(environment)
    selected = set(reports)
    dit_spans = selected - {TEXT, VAE, QKV_OUT}
    if QKV_OUT in selected:
        dit_spans.update((QKV, OUT))
    fixture = json.loads((HERE / "prompts.json").read_text())
    shape = tuple(fixture["noise"]["shape"])
    size = fixture["height"], fixture["width"]
    reference = torch.load(args.reference_dir / "reference_tensors.pt", weights_only=True, map_location="cpu")
    config = json.loads((args.model_dir / "upstream/transformer/config.json").read_text())
    if (shape, size, fixture["steps"], len(fixture["token_ids"]), fixture["conditioning_start"],
        config["num_layers"], config["num_attention_heads"], config["attention_head_dim"],
        config["axes_dims_rope"], config["mlp_ratio"]) != (
            (1, 64, 1, 64, 64), (1024, 1024), 40, 104, 14, 32, 32, 128, [16, 56, 56], 3):
        raise ValueError("Fixture or DiT config differs from the pinned EMBER workload")
    config.update(dit_quantized=True, dit_quant_scheme="nvfp4", dit_quantized_ckpt=args.model_dir / DIT_FILE,
                  nvfp4_dynamic_activation_scale=True, attn_type="torch_sdpa", rope_type="flashinfer_rope",
                  rms_norm_type="fp32_variance", layer_norm_type="Triton", fused_qk_rms_norm=True,
                  fused_block_ops=True, modulate_type="triton", sample_guide_scale=fixture["cfg"],
                  latent_dtype="fp32", do_time_shift=False, infer_steps=fixture["steps"], model="qwen_image_21")

    print(f"Loading resident weights for {args.op}", flush=True)
    with torch.inference_mode():
        check("seeded_initial_latent", seeded_noise(), reference["initial_latent"])
        check("sigmas", torch.tensor(fixture["sigmas"], dtype=torch.float32), reference["sigmas"])
        reference = {name: value if name == "token_ids" else value.cuda() for name, value in reference.items()}
        if TEXT in selected:
            text = ResidentTextEncoder(args.model_dir, fixture)
            if len(text.layers) != 36:
                raise ValueError("Expected 36 Qwen3-VL text layers")
            ids, embeds = text.infer()
            check("token_ids", ids.unsqueeze(0), reference["token_ids"])
            check("conditioning", embeds, reference["conditioning"])
        if VAE in selected:
            vae = ResidentVAE(args.model_dir)
            # Keep the scheduler's original token-major contiguous layout.
            final_latent = reference["step_40_latent"].flatten(2).transpose(1, 2).contiguous()
            check("standalone_decoded_rgba", rgba(decode()), reference["decoded_rgba"])
        if dit_spans:
            dit = ResidentDiT(str(args.model_dir / "upstream/transformer"), config, torch.device("cuda"))
            infer = dit.transformer_infer
            scheduler = FixedEuler(config)
            dit.set_scheduler(scheduler)
            blocks = dit.transformer_weights.blocks
            if len(blocks) != 32 or not infer.use_fused_block_ops or infer.use_compile or infer.seq_parallel:
                raise ValueError("Expected 32 eager, fused, single-GPU DiT layers")
            attention = CudnnSDPA()
            for block in blocks:
                block.add_module("attention", attention)
                for name, n, k in (("q", 4096, 4096), ("k", 4096, 4096), ("v", 4096, 4096),
                                   ("out", 4096, 4096), ("gate_up", 24576, 4096), ("down", 4096, 12288)):
                    weight = getattr(block, name)
                    if weight.weight.shape != (n, k // 2) or not weight.dynamic_activation_scale:
                        raise ValueError(f"Unexpected NVFP4 projection {weight.weight_name}")
            inputs = prepare_request(reference["conditioning"], reference["initial_latent"], reference["sigmas"])
            initial_latents = scheduler.latents
            with patch.object(infer, "run_block", validate_block):
                step(inputs, 0)
            check("step_1_latent", scheduler.latents.transpose(1, 2).reshape(shape), reference["step_1_latent"])
            if args.op == "all":
                check_e2e(e2e(timed=False)[0], "untimed")
                inputs = prepare_request(reference["conditioning"], reference["initial_latent"], reference["sigmas"])
                initial_latents = scheduler.latents
        torch.cuda.synchronize()
        summary["numerics"] = "pass"
        print("Untimed numerical gate passed", flush=True)
        write_json(args.out_dir / "summary.json", summary)

        evict = torch.empty(environment["l2_flush_bytes"] // 4, device="cuda", dtype=torch.int32)
        evict.zero_()
        for index in range(1, args.runs + 1):
            attempt = {"index": index, "status": "started", "operator_ms": {}}
            summary["attempts"].append(attempt)
            write_json(args.out_dir / "summary.json", summary)
            try:
                timer = CudaSpans(torch, dit_spans | (selected & {TEXT, VAE}), evict)
                if TEXT in selected:
                    timer.call(TEXT, text.infer)
                if VAE in selected:
                    timer.call(VAE, decode)
                if dit_spans:
                    scheduler.latents = initial_latents
                    with patch.object(infer, "run_block", partial(block_replay, timer=timer)):
                        step(inputs, 0)
                values = timer.totals()
                attempt["operator_ms"] = {name: values[name] for name in reports}
                for name, report in reports.items():
                    report["runs"].append(values[name])
                    write_json(args.out_dir / f"runs_{name}.json", report)
                if args.op == "all":
                    outputs, timing = e2e(timed=True)
                    attempt["e2e"] = timing
                    check_e2e(outputs, f"run_{index}")
                    inputs = prepare_request(reference["conditioning"], reference["initial_latent"], reference["sigmas"])
                    initial_latents = scheduler.latents
            except BaseException as exc:
                attempt.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                raise
            else:
                attempt["status"] = "succeeded"
            finally:
                write_json(args.out_dir / "summary.json", summary)
            print(f"Run {index}: {attempt}", flush=True)


def reconcile(summary, medians):
    baseline = json.loads(Path(summary["environment"]["reference"]).with_name("sota_baseline.json").read_text())
    reference = baseline["median_e2e_ms"]
    block_ms = sum(medians[name] for name in PRIMARY[:5])
    isolated = 40 * block_ms + medians[VAE] + medians[TEXT]
    attempts = summary["attempts"]
    e2e_ms = statistics.median(run["e2e"]["wall_ms"] for run in attempts)
    prefill_ms = statistics.median(run["e2e"]["stages_ms"]["dit_cond_prefill_ms"] for run in attempts)
    per_run = []
    for attempt in attempts:
        ops = attempt["operator_ms"]
        step_ms = sum(ops[name] for name in PRIMARY[:5])
        stage = attempt["e2e"]["stages_ms"]
        request_overhead_ms = attempt["e2e"]["wall_ms"] - sum(stage.values())
        per_run.append({
            "index": attempt["index"],
            "isolated_sum_ms": 40 * step_ms + ops[VAE] + ops[TEXT],
            "denoise_stage_minus_isolated_dit_ms": stage["dit_40step_denoise_ms"] - 40 * step_ms,
            "text_stage_minus_isolated_text_ms": stage["text_encoder_ms"] - ops[TEXT],
            "vae_stage_minus_isolated_vae_ms": stage["vae_decode_ms"] - ops[VAE],
            "request_overhead_ms": request_overhead_ms,
            "prefill_ms": stage["dit_cond_prefill_ms"],
        })
    result = {
        "reference_e2e_ms": reference, "reference_e2e_runs_ms": baseline["e2e_runs_ms"],
        "measured_warm_e2e_ms": e2e_ms, "isolated_dit_step_ms": block_ms,
        "isolated_sum_ms": isolated, "isolated_sum_delta_ms": isolated - reference,
        "measured_prefill_ms": prefill_ms,
        "residual_after_prefill_ms": reference - isolated - prefill_ms,
        "relative_tolerance": RECONCILIATION_RTOL, "per_run": per_run,
    }
    summary["reconciliation"] = result
    if not (math.isclose(isolated, reference, rel_tol=RECONCILIATION_RTOL)
            and math.isclose(e2e_ms, reference, rel_tol=RECONCILIATION_RTOL)):
        raise ValueError(f"E2E reconciliation outside {RECONCILIATION_RTOL:.0%}: {result}")


def main():
    args = parse_args()
    command = shlex.join([sys.executable, *sys.argv])
    summary = {
        "command": command, "status": "started", "numerics": "pending",
        "software": SOFTWARE, "unit": "ms", "attempts": [], "reference_relative_rmse": {},
    }
    names = BOUNDARIES if args.op == "all" else (args.op,)
    reports = {}
    for name in names:
        boundary = BOUNDARIES[name]
        if "projection" in boundary:
            boundary += "; includes dynamic BF16-to-NVFP4 quantization, scale swizzle, and SM120 CUTLASS to BF16"
        boundary += ". CUDA events with a 256 MiB L2 eviction before each timed span, excluded from latency."
        reports[name] = {"command": command, "runs": [], "unit": "ms", "boundary": boundary, "software": SOFTWARE}
    try:
        configure_runtime(args)
        # The reports share the environment object that run() fills after verification.
        summary["environment"] = {}
        for report in reports.values():
            report["environment"] = summary["environment"]
        run(args, summary, reports)
        medians = {name: statistics.median(report["runs"]) for name, report in reports.items()}
        summary["median_ms"] = medians
        if args.op == "all":
            reconcile(summary, medians)
    except BaseException as exc:
        summary.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        if summary["numerics"] == "pending":
            summary["numerics"] = "fail"
        raise
    else:
        summary["status"] = "succeeded"
    finally:
        write_json(args.out_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
