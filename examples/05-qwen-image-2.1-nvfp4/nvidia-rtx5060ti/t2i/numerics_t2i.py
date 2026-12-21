#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare the T2I suite with the saved LightX2V boundary tensors."""

import argparse
import hashlib
import json
from contextlib import ExitStack, contextmanager
from math import log10
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from flagmega.runtime import load
from reference_w4a16 import condition_cache, text_conditioning
from build_t2i_suite import (
    PHASES,
    REFERENCE_DIR,
    WORKLOAD,
    initial_noise,
    latent_tokens,
    read_workload,
    rotary_dit,
    verify_suite,
)


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(1 << 20):
            checksum.update(chunk)
    return checksum.hexdigest()


def rotary_text(rows, dim, theta, device):
    # All three position axes coincide for text-only Qwen3-VL inputs.
    inv = (1.0 / torch.pow(theta, torch.arange(0, dim, 2, dtype=torch.float32) / dim)).to(device)
    phase = torch.arange(rows, dtype=torch.float32, device=device)[:, None] * inv
    return torch.stack((phase.cos(), phase.sin()), 1)


def decode_rgba(decoded):
    return (decoded[0].float().permute(1, 2, 0) * 0.5 + 0.5).clamp_(0, 1).contiguous()


def prepare_phase(runtime, inputs):
    if hasattr(runtime, "create_outputs"):
        output = runtime.create_outputs()
        runtime.prepare(*inputs, output=output)

        def invoke(*current):
            runtime.run_into(output, *current)
            return (output,)

        return invoke, (output,)

    fn = runtime.buffer_plan.function_map[runtime.ir_module.entry]
    bound = {}
    outputs = []
    for _, (buffer_id,) in fn.outputs:
        buffer = runtime.buffer_plan.buffer_map[buffer_id]
        value = torch.empty(buffer.shape, dtype=getattr(torch, buffer.dtype.value), device=inputs[0].device)
        bound[buffer_id] = value
        outputs.append(value)
    parameters = tuple(ids[0] for _, ids in fn.parameters)
    slots = tuple(arg["buffer"] for arg in runtime.prepare_arguments)

    def bind(current):
        values = dict(zip(parameters, current, strict=True))
        values.update(bound)
        return tuple(values[slot] for slot in slots)

    runtime.prepare(*bind(inputs))

    def invoke(*current):
        runtime.run_into(*bind(current))
        return tuple(outputs)

    return invoke, tuple(outputs)


@contextmanager
def prepare_pipeline(root, workload, device, *, verbose=False):
    with ExitStack() as stack, torch.inference_mode():
        runtimes = {name: stack.enter_context(load(root / name)) for name in PHASES}
        scratch_bytes = max(pool["nbytes"] for runtime in runtimes.values()
                            for pool in runtime.runtime_binding["pools"] if pool["storage"] == "workspace")
        scratch = torch.empty(scratch_bytes, dtype=torch.uint8, device=device)
        for name in PHASES:
            if verbose:
                print(f"Loading {name}", flush=True)
            runtimes[name].load(device, workspace=scratch)
        text = runtimes["text_encoder_prefill"]
        denoise = runtimes["dit_denoise_step"]
        vae = runtimes["vae_decode"]
        (_, (vae_input,)), = vae.buffer_plan.function_map[vae.ir_module.entry].parameters
        vae_dtype = getattr(torch, vae.buffer_plan.buffer_map[vae_input].dtype.value)
        start = workload["conditioning_start"]
        rows = len(workload["token_ids"])
        prefix = rows - start
        shape = tuple(workload["noise"]["shape"])
        height, width = shape[-2:]
        dim, theta = text.manifest["metadata"]["head_dim"], text.manifest["metadata"]["rope_theta"]
        axes = denoise.manifest["metadata"]["axes_dims_rope"]
        token_major_cache = bool(denoise.manifest["metadata"].get("model_entries"))

        def reference_cache(tensor):
            return tensor.transpose(0, 1).contiguous() if token_major_cache else tensor

        def text_inputs():
            ids = torch.tensor(workload["token_ids"], dtype=torch.int32, device=device)
            return ids, rotary_text(rows, dim, theta, device)

        def denoise_inputs():
            cond_rope, image_rope = rotary_dit(prefix, height, width, axes)
            return (cond_rope.to(device), image_rope.to(device),
                    torch.tensor(workload["sigmas"], dtype=torch.float32, device=device))

        cond_rope, image_rope, sigmas = denoise_inputs()
        text_prefill, (hidden,) = prepare_phase(text, text_inputs())
        cond_prefill, (k, v) = prepare_phase(runtimes["dit_cond_prefill"], (hidden[start:], cond_rope))
        latent = torch.empty((height * width, shape[1]), dtype=torch.bfloat16, device=device)
        # The compiled scalar-pointer ABI requires 16-byte alignment. Keep the
        # aligned binding and update its value when advancing the schedule.
        sigma = torch.empty_like(sigmas[:1])
        denoise_step, _ = prepare_phase(denoise, (latent, sigma, image_rope, k, v))
        vae_decode, _ = prepare_phase(vae, (latent.to(vae_dtype),))

        def denoise_latents(latents, image_rope, sigmas, k, v, *, trace=None):
            for i in range(workload["steps"]):
                sigma.copy_(sigmas[i:i + 1])
                (velocity,) = denoise_step(latents.bfloat16(), sigma, image_rope, k, v)
                # Match the FP32 x0 and derivative rounding of the reference Euler loop.
                denoised = latents - velocity.float() * sigma
                derivative = (latents - denoised) / sigma
                latents = latents + derivative * (sigmas[i + 1:i + 2] - sigma)
                if trace is not None:
                    if i == 0:
                        trace["step_1_latent"] = latents.T.reshape(shape).cpu()
                    torch.cuda.synchronize(device)
                    print(f"Numerical validation completed denoise step {i + 1}/{workload['steps']}", flush=True)
            return latents

        def run(*, capture=False, mark=None):
            if mark is not None:
                mark(0)
            (hidden,) = text_prefill(*text_inputs())
            conditioning = hidden[start:].contiguous()
            if mark is not None:
                mark(1)
            noise = initial_noise(workload)
            latents = latent_tokens(noise).to(device)
            cond_rope, image_rope, sigmas = denoise_inputs()
            k, v = cond_prefill(conditioning, cond_rope)
            if mark is not None:
                mark(2)
            trace = {}
            if capture:
                trace.update(token_ids=torch.tensor([workload["token_ids"]], dtype=torch.int64),
                             initial_latent=noise, sigmas=sigmas.cpu(), conditioning=conditioning.cpu(),
                             cond_k=reference_cache(k).cpu(), cond_v=reference_cache(v).cpu())
            latents = denoise_latents(latents, image_rope, sigmas, k, v, trace=trace if capture else None)
            if mark is not None:
                mark(3)
            (decoded,) = vae_decode(latents.to(vae_dtype))
            rgba = decode_rgba(decoded)
            if mark is not None:
                mark(4)
            torch.cuda.synchronize(device)
            if capture:
                trace.update(step_40_latent=latents.T.reshape(shape).cpu(), decoded_rgba=rgba.cpu())
                return trace
            return rgba

        torch.cuda.synchronize(device)

        def cond_prefill_reference(conditioning):
            k, v = cond_prefill(conditioning.to(device), cond_rope)
            return reference_cache(k).cpu(), reference_cache(v).cpu()

        def denoise_reference(k, v):
            latents = latent_tokens(initial_noise(workload)).to(device)
            trace = {}
            latents = denoise_latents(latents, image_rope, sigmas, reference_cache(k).to(device), reference_cache(v).to(device), trace=trace)
            return trace["step_1_latent"], latents.T.reshape(shape).cpu()

        def decode_reference(latents):
            (decoded,) = vae_decode(latent_tokens(latents).to(device=device, dtype=vae_dtype))
            return decode_rgba(decoded).cpu()

        run.cond_prefill_reference = cond_prefill_reference
        run.denoise_reference = denoise_reference
        run.decode_reference = decode_reference
        yield run


def validate_reference(reference, workload):
    shape = tuple(workload["noise"]["shape"])
    expected_shapes = {
        "token_ids": (1, len(workload["token_ids"])),
        "sigmas": (workload["steps"] + 1,),
        "initial_latent": shape,
        "conditioning": (len(workload["token_ids"]) - workload["conditioning_start"], 4096),
        "step_1_latent": shape,
        "step_40_latent": shape,
        "decoded_rgba": (workload["height"], workload["width"], 4),
    }
    for name, shape in expected_shapes.items():
        value = reference[name]
        if tuple(value.shape) != shape or not bool(value.isfinite().all()):
            raise ValueError(f"Invalid saved LightX2V tensor {name!r}.")
    for name, expected in {
        "token_ids": torch.tensor([workload["token_ids"]], dtype=torch.int64),
        "sigmas": torch.tensor(workload["sigmas"], dtype=torch.float32),
        "initial_latent": initial_noise(workload),
    }.items():
        if reference[name].dtype != expected.dtype or not torch.equal(reference[name], expected):
            raise ValueError(f"LightX2V and the workload disagree on {name!r}.")
    return expected_shapes


def tensor_metrics(current, expected):
    finite = bool(current.isfinite().all() and expected.isfinite().all())
    same_shape = current.shape == expected.shape
    report = {"shape": list(current.shape), "expected_shape": list(expected.shape), "finite": finite,
              "exact": same_shape and current.dtype == expected.dtype and torch.equal(current, expected),
              "max_abs": None, "cosine": None, "relative_rmse": None, "psnr_db": None}
    if finite and same_shape:
        a, b = current.double().flatten(), expected.double().flatten()
        error = a - b
        report["max_abs"] = float(error.abs().max())
        rms = float(b.square().mean().sqrt())
        mse = float(error.square().mean())
        if rms and bool(a.any()):
            report["cosine"] = float(torch.nn.functional.cosine_similarity(a, b, dim=0))
            report["relative_rmse"] = mse ** 0.5 / rms
        if mse:
            report["psnr_db"] = -10 * log10(mse)
    return report


def meets_limits(metrics, *, cosine, relative_rmse, psnr_db=None):
    return (metrics["cosine"] is not None and metrics["cosine"] >= cosine
            and metrics["relative_rmse"] < relative_rmse
            and (psnr_db is None or metrics["max_abs"] == 0 or metrics["psnr_db"] > psnr_db))


def check_limits(current, expected, **limits):
    report = tensor_metrics(current, expected)
    report.update(limits=limits)
    report["pass"] = meets_limits(report, **limits)
    return report


def nonzero_each_layer(value):
    return bool(value.flatten(1).ne(0).any(dim=1).all())


def rgba_stats(value):
    value = value.double()
    return {"mean": value.mean((0, 1)).tolist(), "std": value.std((0, 1), correction=0).tolist()}


def exact_match(current, expected):
    return current.dtype == expected.dtype and torch.equal(current, expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--workload", type=Path, default=WORKLOAD)
    parser.add_argument("--reference", type=Path, default=REFERENCE_DIR / "reference_tensors.pt")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--activation-precision", choices=("w4a16", "w4a4"), default="w4a16",
                        help="W4A4 requires LightX2V reference cond_k and cond_v tensors.")
    parser.add_argument("--published-image", type=Path)
    parser.add_argument("--image-output", type=Path)
    args = parser.parse_args()
    suite = verify_suite(args.suite)
    workload = read_workload(args.workload, suite)
    reference = torch.load(args.reference, weights_only=True, map_location="cpu")
    validate_reference(reference, workload)
    torch.cuda.set_device(args.device)
    checkpoints = {name: Path(path) for name, path in suite["checkpoints"].items()}
    model_root = checkpoints["text"].parents[1]
    if args.activation_precision == "w4a16":
        text_config = json.loads((model_root / "upstream/text_encoder/config.json").read_text())["text_config"]
        dit_config = json.loads((model_root / "upstream/transformer/config.json").read_text())
        start = workload["conditioning_start"]
        ids = reference["token_ids"][0].to(args.device)
        text_rope = rotary_text(ids.numel(), text_config["head_dim"], text_config["rope_theta"], args.device)
        cond_rope, _ = rotary_dit(ids.numel() - start, *reference["initial_latent"].shape[-2:],
                                 dit_config["axes_dims_rope"])
        expected_text = text_conditioning(checkpoints["text"], ids, text_rope, start, text_config).cpu()
        print("Computed full-stack W4A16 text oracle", flush=True)
    elif not all(name in reference for name in ("cond_k", "cond_v")):
        raise ValueError("W4A4 validation requires saved independent cond_k and cond_v reference tensors.")
    with prepare_pipeline(args.suite, workload, args.device, verbose=True) as run:
        isolated = run.decode_reference(reference["step_40_latent"])
        isolated_report = check_limits(isolated, reference["decoded_rgba"], cosine=0.9999,
                                       relative_rmse=5e-3, psnr_db=45)
        print(json.dumps({"isolated_vae": isolated_report}), flush=True)
        if args.activation_precision == "w4a4":
            isolated_k, isolated_v = run.cond_prefill_reference(reference["conditioning"])
            isolated_step_1, isolated_step_40 = run.denoise_reference(reference["cond_k"], reference["cond_v"])
        values = run(capture=True)
        repeat = run(capture=True)
    if args.activation_precision == "w4a16":
        expected_k, expected_v = condition_cache(checkpoints["dit"], values["conditioning"].to(args.device),
                                                  cond_rope.to(args.device), dit_config)
        conditioning_reports = {
            "conditioning_w4a16": check_limits(values["conditioning"], expected_text, cosine=0.999, relative_rmse=0.04),
            "cond_k": check_limits(values["cond_k"], expected_k.cpu(), cosine=0.999, relative_rmse=0.04),
            "cond_v": check_limits(values["cond_v"], expected_v.cpu(), cosine=0.999, relative_rmse=0.04),
        }
        for name in ("cond_k", "cond_v"):
            conditioning_reports[name]["nonzero_each_layer"] = nonzero_each_layer(values[name])
            conditioning_reports[name]["pass"] &= conditioning_reports[name]["nonzero_each_layer"]
    else:
        conditioning_reports = {}
        for name, isolated, cosine, relative_rmse in (
            ("cond_k", isolated_k, 0.97, 0.25),
            ("cond_v", isolated_v, 0.90, 0.45),
        ):
            expected = reference[name]
            conditioning_reports[f"{name}_layer0"] = check_limits(
                isolated[0], expected[0], cosine=0.999, relative_rmse=0.04)
            report = check_limits(isolated, expected, cosine=cosine, relative_rmse=relative_rmse)
            report["nonzero_each_layer"] = nonzero_each_layer(isolated)
            report["pipeline_nonzero_each_layer"] = nonzero_each_layer(values[name])
            report["pipeline_finite"] = bool(values[name].isfinite().all())
            report["pass"] &= (report["nonzero_each_layer"] and report["pipeline_nonzero_each_layer"]
                               and report["pipeline_finite"])
            conditioning_reports[name] = report
        conditioning_reports.update({
            "isolated_denoise_step_1": check_limits(isolated_step_1, reference["step_1_latent"],
                                                    cosine=0.9999, relative_rmse=0.005, psnr_db=45),
            "isolated_denoise_step_40": check_limits(isolated_step_40, reference["step_40_latent"],
                                                     cosine=0.995, relative_rmse=0.10),
        })
    reports = {
        name: {"pass": exact_match(values[name], reference[name])}
        for name in ("token_ids", "sigmas", "initial_latent")
    }
    reports.update({
        "conditioning": check_limits(values["conditioning"], reference["conditioning"],
                                     cosine=0.95, relative_rmse=0.28),
        **conditioning_reports,
        "step_1_latent": check_limits(values["step_1_latent"], reference["step_1_latent"],
                                      cosine=0.999, relative_rmse=0.03),
        "step_40_latent": check_limits(values["step_40_latent"], reference["step_40_latent"],
                                       cosine=0.95, relative_rmse=0.30),
        "decoded_rgba": check_limits(values["decoded_rgba"], reference["decoded_rgba"],
                                     cosine=0.97, relative_rmse=0.25),
        "isolated_vae": isolated_report,
    })
    same_repeat = {name: exact_match(value, repeat[name]) for name, value in values.items()}
    reports["deterministic_repeat"] = {"pass": all(same_repeat.values()), "exact": same_repeat}

    rgba = values["decoded_rgba"]
    pixels = (rgba * 255).round().byte().numpy()
    image_path = args.image_output or args.output.with_name("baseline_ember.png")
    image_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels).save(image_path)
    published_path = args.published_image or model_root / "assets/01_Text_to_Image.png"
    with Image.open(published_path) as image:
        published = torch.from_numpy(np.array(image.convert("RGBA"))).float() / 255
    stats = {"actual": rgba_stats(rgba), "reference": rgba_stats(reference["decoded_rgba"]),
             "published": rgba_stats(published)}
    stats_pass = all(
        max(abs(a - b) for a, b in zip(stats["actual"][moment], stats[other][moment], strict=True)) < limit
        for other, limit in (("reference", 0.06), ("published", 0.20))
        for moment in ("mean", "std")
    )
    reports["rgba_channels"] = {"pass": stats_pass, **stats}
    ok = all(result["pass"] for result in reports.values())
    report = {"ok": ok, "activation_precision": args.activation_precision,
              "artifacts": suite["artifacts"], "workload_sha256": digest(args.workload),
              "reference_sha256": digest(args.reference), "published_image_sha256": digest(published_path),
              "results": reports}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
