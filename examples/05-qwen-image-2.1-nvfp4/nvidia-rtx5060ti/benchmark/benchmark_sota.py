#!/usr/bin/env python3
"""Benchmark resident LightX2V SM120 NVFP4 on the pinned EMBER workflow."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import statistics
import subprocess
import sys
import time


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


HERE = Path(__file__).resolve().parent
WORK = HERE.parent
SOTA = Path("/var/tmp/flagmega-sota")
MODEL = Path("/var/tmp/flagmega-models/BennyDaBall-Qwen-Image-2.1-NVFP4")
LIGHTX2V_COMMIT = "53979568be1b484f5eedca049d3ee1f7704c1c65"
CUTLASS_COMMIT = "f3fde58372d33e9a5650ba7b80fc48b3b49d40c8"
MODEL_COMMIT = "9d44d06ee09b57d7e16b984212978e6fffc678bf"
UPSTREAM_COMMIT = "d26bb61231c349cf6b7896fa83353113880e1ba3"
COMFYUI_COMMIT = "99073836d45f66053c45ba8564984e6def9cebba"
STAGES = ("text_encoder_ms", "dit_cond_prefill_ms", "dit_40step_denoise_ms", "vae_decode_ms")


def git_head(path):
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def verify_checksums(model_dir, paths):
    expected = {}
    for line in (model_dir / "SHA256SUMS").read_text().splitlines():
        sha, path = line.split(maxsplit=1)
        if path in paths:
            expected[path] = sha
    if set(expected) != set(paths):
        raise ValueError("SHA256SUMS must contain all three required weight files")
    for path, sha in expected.items():
        digest = hashlib.sha256()
        with (model_dir / path).open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != sha:
            raise ValueError(f"SHA256 mismatch for {path}")
        print(f"SHA256 OK {sha}  {path}", flush=True)
    return expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=MODEL)
    parser.add_argument("--lightx2v-dir", type=Path, default=SOTA / "LightX2V")
    parser.add_argument("--reference-dir", type=Path, default=WORK / ".local/sota-reference")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--runs-json", type=Path)
    parser.add_argument("--checks-only", action="store_true", help="Verify checksums and benchmark-independent GEMM numerics")
    parser.add_argument("--validate-only", action="store_true", help="Validate one untimed full render and save its PNG")
    args = parser.parse_args()
    if not (args.checks_only or args.validate_only) and (args.runs < 2 or args.runs_json is None):
        parser.error("provide --runs-json and at least two timed runs")
    job = os.environ.get("FLAGMEGA_JOB_DIR")
    if job:
        os.environ.setdefault("TRITON_CACHE_DIR", str(Path(job) / "triton-cache"))
    os.environ.setdefault("CUDA_HOME", "/usr/local/cuda-12.8")
    os.environ.setdefault("FLASHINFER_CUDA_ARCH_LIST", "12.0a")
    os.environ.setdefault("MAX_JOBS", "4")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    sys.path.insert(0, str(args.lightx2v_dir.resolve()))
    if git_head(args.lightx2v_dir) != LIGHTX2V_COMMIT:
        raise ValueError(f"Expected LightX2V at {LIGHTX2V_COMMIT}")
    run(args)


def run(args):
    from importlib.metadata import version
    from types import SimpleNamespace

    import numpy as np
    from PIL import Image
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    import triton

    from lightx2v.models.networks.qwen_image_21.infer.pre_infer import build_token_layout
    from lightx2v.models.schedulers.qwen_image_21.scheduler import QwenImage21Scheduler
    from lightx2v.utils.registry_factory import ATTN_WEIGHT_REGISTER
    from sota_lightx2v import (
        DIT_FILE, TEXT_FILE, VAE_FILE, ResidentDiT, ResidentTextEncoder, ResidentVAE, relative_rmse, verify_gemms,
    )

    class FixedEuler(QwenImage21Scheduler):
        def prepare(self, request):
            noise = torch.randn(request.latent_shape, dtype=torch.float32, device="cpu",
                                generator=torch.Generator(device="cpu").manual_seed(request.seed))
            self.latents = noise.flatten(2).transpose(1, 2).contiguous().cuda()
            self.sigmas = torch.tensor(fixture["sigmas"], dtype=torch.float32, device="cuda")
            self.timesteps = self.sigmas[:-1] * self.num_train_timesteps
            self.step_index = 0
            return noise

        def step_post(self):
            # Preserve ComfyUI's FP32 x0 and derivative rounding before each Euler update.
            sigma = self.sigmas[self.step_index]
            denoised = self.latents - self.noise_pred.float() * sigma
            derivative = (self.latents - denoised) / sigma
            self.latents = self.latents + derivative * (self.sigmas[self.step_index + 1] - sigma)

    class ForcedSDPA:
        def __init__(self, backend):
            self.backend = backend
            self.base = ATTN_WEIGHT_REGISTER["torch_sdpa"]()

        def apply(self, q, k, v):
            with sdpa_kernel(self.backend):
                return self.base.apply(q, k, v)

    def select_attention(q_tokens, k_tokens, heads, head_dim):
        generator = torch.Generator(device="cuda").manual_seed(21)
        q, k, v = [torch.randn((length, heads, head_dim), dtype=torch.bfloat16, device="cuda", generator=generator)
                   for length in (q_tokens, k_tokens, k_tokens)]
        default = ATTN_WEIGHT_REGISTER["torch_sdpa"]()
        with sdpa_kernel(SDPBackend.MATH):
            reference = torch.cat([default.apply(chunk, k, v) for chunk in q.split(256)]).float()
        candidates = {
            "torch_sdpa": lambda: default,
            "torch_sdpa_flash": lambda: ForcedSDPA(SDPBackend.FLASH_ATTENTION),
            "torch_sdpa_cudnn": lambda: ForcedSDPA(SDPBackend.CUDNN_ATTENTION),
            "flash_attn4": ATTN_WEIGHT_REGISTER["flash_attn4"],
            "flash_attn2": ATTN_WEIGHT_REGISTER["flash_attn2"],
            "sage_attn2": ATTN_WEIGHT_REGISTER["sage_attn2"],
        }
        stats, viable = {}, {}
        for name, factory in candidates.items():
            try:
                op = factory()
                error = relative_rmse(op.apply(q, k, v), reference)
                if not error < 5e-3:
                    stats[name] = {"status": "numerics_failed", "relative_rmse": error if np.isfinite(error) else None}
                else:
                    torch.cuda.synchronize()
                    events = [torch.cuda.Event(enable_timing=True) for _ in range(6)]
                    for index in range(5):
                        events[index].record()
                        op.apply(q, k, v)
                    events[-1].record()
                    events[-1].synchronize()
                    times = [start.elapsed_time(end) for start, end in zip(events, events[1:])]
                    stats[name] = {"status": "pass", "relative_rmse": error, "runs_ms": times}
                    viable[name] = op
            except Exception as exc:
                stats[name] = {"status": "unavailable", "error": f"{type(exc).__name__}: {exc}"}
            print(f"Attention {name}: {stats[name]}", flush=True)
        if not viable:
            raise RuntimeError(f"No attention backend passed: {stats}")
        choice = min(viable, key=lambda name: statistics.median(stats[name]["runs_ms"]))
        return choice, viable[choice], stats

    def image_stats(rgba):
        center = rgba[256:768, 256:768, :3]
        corners = np.concatenate([rgba[y:y + 128, x:x + 128, :3].reshape(-1, 3)
                                  for y in (0, 896) for x in (0, 896)])
        return {
            "mean": rgba.mean((0, 1), dtype=np.float64).tolist(),
            "std": rgba.std((0, 1), dtype=np.float64).tolist(),
            "center_rgb": center.mean((0, 1), dtype=np.float64).tolist(),
            "corner_rgb": corners.mean(0, dtype=np.float64).tolist(),
            "alpha_above_240_fraction": float((rgba[..., 3] > 240 / 255).mean()),
        }

    def save_png(outputs):
        args.reference_dir.mkdir(parents=True, exist_ok=True)
        pixels = (outputs["decoded_rgba"].cpu().numpy() * 255).round().astype(np.uint8)
        Image.fromarray(pixels).save(args.reference_dir / "sota_output_ember.png")

    def check_outputs(outputs, published):
        for name, expected_shape in {
            "conditioning": (len(fixture["token_ids"]) - fixture["conditioning_start"], 4096),
            "initial_latent": tuple(fixture["noise"]["shape"]),
            "step_1_latent": tuple(fixture["noise"]["shape"]),
            "step_40_latent": tuple(fixture["noise"]["shape"]),
            "decoded_rgba": (fixture["height"], fixture["width"], 4),
        }.items():
            if outputs[name].shape != expected_shape:
                raise ValueError(f"Invalid {name} shape {tuple(outputs[name].shape)}")
            tensor = outputs[name].float()
            if not tensor.isfinite().all() or not tensor.std() > 1e-4:
                raise ValueError(f"Non-finite or degenerate {name}")
        actual = image_stats(outputs["decoded_rgba"].float().cpu().numpy())
        print(f"Published RGBA: {published}\nGenerated RGBA: {actual}", flush=True)
        # The checkpoint publisher's EMBER image is opaque, with a dark surround
        # and a warmer, brighter center. Use broad bounds to allow backend differences.
        if not (np.max(np.abs(np.array(actual["mean"]) - published["mean"])) < 0.20
                and np.min(actual["std"][:3]) > 0.035
                and actual["alpha_above_240_fraction"] >= published["alpha_above_240_fraction"] - 0.10
                and actual["center_rgb"][0] > actual["corner_rgb"][0] + 0.05
                and actual["center_rgb"][0] > actual["center_rgb"][2] + 0.05):
            raise ValueError("EMBER RGBA channel or composition statistics differ from the published reference")
        return actual

    def pipeline(text, dit, vae, scheduler, timed):
        def mark(index):
            if timed:
                events[index].record()

        def latent_image(latents):
            return latents.transpose(1, 2).reshape(fixture["noise"]["shape"])

        events = [torch.cuda.Event(enable_timing=True) for _ in range(5)] if timed else []
        if timed:
            start = time.perf_counter_ns()
        mark(0)
        ids, embeds = text.infer()
        mark(1)
        shape = fixture["noise"]["shape"]
        request = SimpleNamespace(seed=fixture["noise"]["seed"], latent_shape=shape)
        initial = scheduler.prepare(request)
        layout = build_token_layout(torch.zeros(len(embeds), dtype=torch.bool), [(1, *shape[-2:])], config["axes_dims_rope"], dit.transformer_infer.rope)
        layout.repeats = layout.repeats.cuda()
        inputs = {"cond": {"prompt_embeds": embeds, "layout": layout}}
        dit.prefill_condition_kv(inputs)
        mark(2)
        for index in range(fixture["steps"]):
            scheduler.step_pre(index)
            dit.infer(inputs)
            scheduler.step_post()
            if index == 0:
                step1 = latent_image(scheduler.latents)
        mark(3)
        dit.clear_condition_kv()
        decoded = vae.decode(scheduler.latents, (fixture["height"], fixture["width"]))
        rgba = (decoded[0].float().permute(1, 2, 0) * 0.5 + 0.5).clamp_(0, 1).contiguous()
        mark(4)
        torch.cuda.synchronize()
        if timed:
            elapsed = (time.perf_counter_ns() - start) / 1e6
            metrics = {key: events[i].elapsed_time(events[i + 1]) for i, key in enumerate(STAGES)}
        outputs = {
            "token_ids": ids.unsqueeze(0), "initial_latent": initial, "sigmas": scheduler.sigmas,
            "conditioning": embeds, "step_1_latent": step1, "step_40_latent": latent_image(scheduler.latents),
            "decoded_rgba": rgba,
        }
        scheduler.clear()
        return outputs, (elapsed, metrics) if timed else None

    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError("Expected one leased SM120 CUDA GPU")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    fixture = json.loads((HERE / "prompts.json").read_text())
    checksums = verify_checksums(args.model_dir, (DIT_FILE, TEXT_FILE, VAE_FILE))
    with torch.inference_mode():
        gemm_errors = verify_gemms(args.model_dir)
        print(f"Standalone SM120 GEMM relative RMSE: {gemm_errors}", flush=True)
        if args.checks_only:
            return
        gpu, driver = subprocess.check_output([
            "nvidia-smi", "-i", os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
            "--query-gpu=name,driver_version", "--format=csv,noheader,nounits",
        ], text=True).strip().split(", ")
        flagtree_path = Path(triton.__file__).resolve().parents[1]
        environment = {"gpu": gpu, "driver": driver, "torch": str(torch.__version__), "flagtree": git_head(flagtree_path)}
        flagtree_status = subprocess.check_output(["git", "-C", str(flagtree_path), "status", "--porcelain"], text=True)
        environment.update(
            triton=triton.__version__, cuda=torch.version.cuda, target="sm_120a", flagtree_dirty=bool(flagtree_status),
            flashinfer=version("flashinfer-python"), sageattention=version("sageattention"), flash_attention_4=version("flash-attn-4"),
        )
        config = json.loads((args.model_dir / "upstream/transformer/config.json").read_text())
        config.update(dit_quantized=True, dit_quant_scheme="nvfp4", dit_quantized_ckpt=args.model_dir / DIT_FILE,
                      nvfp4_dynamic_activation_scale=True, attn_type="torch_sdpa", rope_type="flashinfer_rope",
                      rms_norm_type="fp32_variance", layer_norm_type="Triton", fused_qk_rms_norm=True,
                      fused_block_ops=True, modulate_type="triton", sample_guide_scale=fixture["cfg"],
                      latent_dtype="fp32", do_time_shift=False, infer_steps=fixture["steps"], model="qwen_image_21")
        print("Loading resident text, DiT and VAE weights", flush=True)
        text = ResidentTextEncoder(args.model_dir, fixture)
        dit = ResidentDiT(str(args.model_dir / "upstream/transformer"), config, torch.device("cuda"))
        vae = ResidentVAE(args.model_dir)
        scheduler = FixedEuler(config)
        dit.set_scheduler(scheduler)
        torch.cuda.synchronize()
        resident = torch.cuda.memory_allocated()
        print(f"CUDA allocated after weight loading: {resident} bytes", flush=True)
        with Image.open(args.model_dir / "assets/01_Text_to_Image.png") as image:
            if image.mode != "RGBA" or image.size != (fixture["width"], fixture["height"]):
                raise ValueError("Published EMBER reference must be a 1024x1024 RGBA image")
            published = image_stats(np.asarray(image, dtype=np.float32) / 255)
        print("Untimed validation and warmup", flush=True)
        warm, _ = pipeline(text, dit, vae, scheduler, timed=False)
        if args.validate_only:
            save_png(warm)
        warm_stats = check_outputs(warm, published)
        if args.validate_only:
            return
        prefix = warm["conditioning"].shape[0]
        attention, op, attention_results = select_attention(4096, 4096 + prefix, config["num_attention_heads"], config["attention_head_dim"])
        if attention != "torch_sdpa":
            for block in dit.transformer_weights.blocks:
                block.add_module("attention", op)
            del warm
            print(f"Untimed validation for selected backend {attention}", flush=True)
            warm, _ = pipeline(text, dit, vae, scheduler, timed=False)
            warm_stats = check_outputs(warm, published)
        save_png(warm)
        torch.save({key: value.cpu().contiguous() for key, value in warm.items()}, args.reference_dir / "reference_tensors.pt")
        del warm
        report = {
            "command": shlex.join([sys.executable, *sys.argv]), "unit": "%", "environment": environment,
            "e2e_total_ms": [], "stage_runs_ms": [], "attempts": [],
        }
        torch.cuda.reset_peak_memory_stats()
        for index in range(1, args.runs + 1):
            print(f"Timed E2E run {index}/{args.runs}", flush=True)
            elapsed = None
            try:
                outputs, (elapsed, stages) = pipeline(text, dit, vae, scheduler, timed=True)
                check_outputs(outputs, published)
                del outputs
            except BaseException as exc:
                failure = {"index": index, "status": "failed", "error": f"{type(exc).__name__}: {exc}"}
                if elapsed is not None:
                    failure.update(e2e_ms=elapsed, stages_ms=stages)
                report["attempts"].append(failure)
                write_json(args.runs_json.with_name("timing-attempts.json"), report)
                raise
            report["attempts"].append({"index": index, "status": "succeeded"})
            report["e2e_total_ms"].append(elapsed)
            report["stage_runs_ms"].append(stages)
            write_json(args.runs_json.with_name("timing-attempts.json"), report)
            print(f"E2E run {index}: {elapsed} ms, {stages}", flush=True)
        e2e = report["e2e_total_ms"]
        median = statistics.median(e2e)
        report.update(runs=[100.0 * median / value for value in e2e], runs_ms=[value / 4096.0 for value in e2e])
        stage_medians = {key: statistics.median(stage[key] for stage in report["stage_runs_ms"]) for key in STAGES}
        write_json(args.reference_dir / "sota_baseline.json", {
            "lightx2v_commit": LIGHTX2V_COMMIT, "cutlass_commit": CUTLASS_COMMIT, "checkpoint_commit": MODEL_COMMIT,
            "upstream_metadata_commit": UPSTREAM_COMMIT, "comfyui_workflow_commit": COMFYUI_COMMIT,
            "command": report["command"], "environment": environment, "attention": attention,
            "attention_benchmarks": attention_results, "median_e2e_ms": median, "e2e_runs_ms": e2e,
            "stage_runs_ms": report["stage_runs_ms"], **stage_medians, "relative_rmse": gemm_errors,
            "sha256": checksums, "rgba_stats": warm_stats, "published_rgba_stats": published,
            "resident_cuda_allocated_bytes": resident, "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
            "timing_boundary": "Warm uncached T2I wall clock through CUDA synchronize, including CPU request work and GPU RGBA conversion. Excludes load, JIT, warmup, disk output and validation.",
        })
        write_json(args.runs_json, report)


if __name__ == "__main__":
    main()
