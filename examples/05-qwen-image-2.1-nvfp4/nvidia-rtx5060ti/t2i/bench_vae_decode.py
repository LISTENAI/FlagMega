#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Measure one resident VAE decode on the saved LightX2V latent."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

import torch
import triton

from flagmega.runtime import load

L2_FLUSH_BYTES = 256 * 1024 * 1024
BOUNDARY = (
    "One resident BF16 VAE decode from final Euler latents to [1, 4, 1024, 1024] RGBA. "
    "CUDA events with a 256 MiB L2 eviction before each timed span, excluded from latency."
)


def verify_artifact(artifact):
    output = subprocess.check_output(
        [sys.executable, "-m", "flagmega", "artifact", "verify", str(artifact), "--json"], text=True)
    manifest = json.loads(output)["artifact"]
    if (manifest["target"], manifest["codegen_backend"], manifest["status"]) != (
        "nvidia-sm120", "triton", "executable"
    ):
        raise ValueError("Expected a verified executable SM120 Triton artifact.")
    return manifest


def environment():
    device = torch.cuda.get_device_properties(0)
    if (device.major, device.minor) != (12, 0) or device.name != "NVIDIA GeForce RTX 5060 Ti":
        raise RuntimeError("The LightX2V comparison requires an RTX 5060 Ti (SM120).")
    tree = Path(triton.__file__).resolve().parent

    def git(*args):
        return subprocess.check_output(["git", "-C", str(tree), *args], text=True).strip()

    driver = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True).splitlines()
    return {
        "gpu": device.name, "driver": driver[0], "torch": str(torch.__version__),
        "cuda": torch.version.cuda, "target": "nvidia-sm120", "flagtree": git("rev-parse", "HEAD"),
        "flagtree_dirty": bool(git("status", "--porcelain")), "triton": triton.__version__,
        "l2_flush_bytes": L2_FLUSH_BYTES, "gpu_memory_bytes": device.total_memory,
        "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"),
    }


def profile_programs(runtime, invoke, path):
    dag = runtime._program_dag
    if dag is None or not dag.serial:
        raise RuntimeError("Per-program diagnostic requires the verified serial VAE program DAG.")

    class TimedProgram:
        def __init__(self, program):
            self.program = program
            self.start = torch.cuda.Event(enable_timing=True)
            self.end = torch.cuda.Event(enable_timing=True)

        def launch(self, *args, **kwargs):
            self.start.record()
            self.program.launch(*args, **kwargs)
            self.end.record()

    original = dag.prepared
    timed = tuple(TimedProgram(program) for program in original)
    dag.prepared = timed
    try:
        invoke()
        torch.cuda.synchronize()
    finally:
        dag.prepared = original
    programs = [
        {"symbol": spec["symbol"], "calls": list(spec["calls"]), "grid": list(spec["grid"]),
         "latency_ms": item.start.elapsed_time(item.end)}
        for spec, item in zip(dag.specs, timed, strict=True)
    ]
    programs.sort(key=lambda item: item["latency_ms"], reverse=True)
    path.write_text(json.dumps({"unit": "ms", "program_count": len(programs),
                                "top_programs": programs[:20]}, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile-output", type=Path, help="Defaults to vae_profile_breakdown.json beside --output")
    parser.add_argument("--no-profile", action="store_true")
    parser.add_argument("--result", type=Path, help="Also write the GPU executor result.json")
    args = parser.parse_args()
    if args.runs < 1 or args.warmup < 2:
        parser.error("Require at least one measured run and two untimed validation runs.")

    # Executor worktrees can share the experiment's fixture and numerics tools.
    here = Path(__file__).resolve().parent
    if not (here / "numerics_t2i.py").is_file():
        sys.path.insert(0, str((here.parent / ".local").resolve().parent / "t2i"))
    from build_t2i_suite import latent_tokens
    from numerics_t2i import check_limits, decode_rgba, prepare_phase

    artifact = args.artifact.resolve()
    manifest = verify_artifact(artifact)
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    report = {
        "command": shlex.join([sys.executable, *sys.argv]), "runs": [], "unit": "ms", "boundary": BOUNDARY,
        "artifact": str(artifact), "artifact_sha256": hashlib.sha256((artifact / "artifact.json").read_bytes()).hexdigest(),
        "environment": environment(), "reference": str(args.reference.resolve()),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    profile_output = args.profile_output or args.output.with_name("vae_profile_breakdown.json")

    def write_result(passed, notes):
        if args.result is None:
            return
        result = {"status": "succeeded" if passed else "failed",
                  "summary": "Measured resident VAE decode." if passed else "Isolated VAE numerical gate failed.",
                  "numerics": "pass" if passed else "fail", "runs_file": args.output.name,
                  "artifact": str(artifact), "files": [], "notes": notes}
        args.result.write_text(json.dumps(result, indent=2) + "\n")

    reference = torch.load(args.reference, weights_only=True, map_location="cpu")
    latent = reference["step_40_latent"]
    tokens = latent.contiguous() if latent.ndim == 2 else latent_tokens(latent)
    if tokens.shape != (4096, 64) or tokens.dtype != torch.float32:
        raise ValueError(f"Unexpected Euler latent shape or dtype: {tokens.shape}, {tokens.dtype}.")
    arg, = manifest["abi"]["functions"][0]["parameters"]
    tokens = tokens.to(device="cuda:0", dtype=getattr(torch, arg["type"]["dtype"]))

    with torch.inference_mode(), load(artifact) as runtime:
        runtime.load("cuda:0")
        run, _ = prepare_phase(runtime, (tokens,))

        def invoke():
            decoded, = run(tokens)
            return decoded

        first = invoke().clone()
        second = invoke()
        valid = all(out.shape == (1, 4, 1024, 1024) and out.dtype == torch.bfloat16
                    and bool(out.isfinite().all()) for out in (first, second))
        # A bytewise comparison also distinguishes signed zeros.
        deterministic = valid and torch.equal(first.view(torch.int16), second.view(torch.int16))
        gate = (check_limits(decode_rgba(second).cpu(), reference["decoded_rgba"],
                             cosine=0.9999, relative_rmse=0.005, psnr_db=45.0)
                if valid else {"pass": False})
        report["numerics"] = {"isolated_vae": gate, "valid_output": valid,
                              "bitwise_deterministic": deterministic, "pass": bool(deterministic and gate["pass"])}
        if not report["numerics"]["pass"]:
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            write_result(False, f"See {args.output} for the numerical gate output.")
            raise SystemExit(f"Isolated VAE numerical gate failed. See {args.output}")
        for _ in range(args.warmup - 2):
            invoke()
        torch.cuda.synchronize()

        evict = torch.empty(L2_FLUSH_BYTES // 4, device="cuda:0", dtype=torch.int32)
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))

        start.record()
        end.record()
        end.synchronize()
        for _ in range(args.runs):
            evict.zero_()
            start.record()
            invoke()
            end.record()
            end.synchronize()
            report["runs"].append(start.elapsed_time(end))
        args.output.write_text(json.dumps(report, indent=2) + "\n")

        if not args.no_profile:
            profile_output.parent.mkdir(parents=True, exist_ok=True)
            profile_programs(runtime, invoke, profile_output)
        notes = f"CUDA-event runs in milliseconds: {report['runs']}."
        if not args.no_profile:
            notes += f" Per-program diagnostics: {profile_output}."
        write_result(True, notes)


if __name__ == "__main__":
    main()
