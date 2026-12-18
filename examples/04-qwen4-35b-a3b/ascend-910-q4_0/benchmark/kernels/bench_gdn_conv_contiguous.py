#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check stateful convolution parity, then measure the verified Ascend artifacts."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import shlex
from statistics import median
import subprocess
import sys
from tempfile import mkdtemp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark_sota import write_json
from sota_per_op_bench import BOUNDARIES, WARMUPS, device_profile


CHANNELS = 8192
HISTORY = 3
ITERATIONS = 20
RUNS = 3
TARGET_MS = 0.3288
DEVICE = "npu:0"
GPU = "Ascend910_9382"
BASELINE = "tir.gdn_convolution.local"
CANDIDATE = "tir.gdn_convolution.ascend_contiguous"
TARGET_ARGS = ("--target", "ascend-910", "--topology", "ascend-910c-24aic", "--placement", "x=1/b")
HERE = Path(__file__).resolve()


def state_config():
    from flagmega import ir
    from flagmega.ir.schemas.states.gdn import GatedDeltaNetStateConfig

    return GatedDeltaNetStateConfig(1, 16, 32, 128, 128, HISTORY + 1, 128, activation_dtype=ir.DType.FLOAT32)


def compile_artifacts(evidence):
    from flagmega import ir
    from flagmega.cli import main

    config = state_config()
    assert config.conv_dim == CHANNELS

    class Convolution(ir.Module):
        def forward(self):
            qkv = self.input("qkv", ir.tensor_type("float32", (1, CHANNELS)), id="qkv")
            weight = self.input("weight", ir.tensor_type("float32", (CHANNELS, HISTORY + 1)), id="weight")
            state = self.input("state", config.ref_type, id="state")
            conv = ir.F.nn.gated_delta_net_convolution(
                qkv, state, weight, conv_kernel_size=HISTORY + 1,
                round_products=False, round_before_activation=False, name="conv",
            )
            self.function("main", (qkv, weight, state), (ir.F.tensors.get_item(conv, 0), state))

    def cli(log_name, *args):
        argv = [str(arg) for arg in (*args, "--json")]
        log_path = evidence / f"{log_name}.json"
        with log_path.open("w") as stdout, log_path.with_suffix(".stderr").open("w") as stderr:
            with redirect_stdout(stdout), redirect_stderr(stderr):
                code = main(argv)
        print(f"flagmega {shlex.join(argv)} -> {code} ({log_path})", flush=True)
        if code:
            raise subprocess.CalledProcessError(code, ["flagmega", *argv])
        return json.loads(log_path.read_text())

    checkpoint = evidence / "convolution.py"
    ir.emit_module(Convolution(dialect="high_level", stage="imported", entry="main").build(), checkpoint)
    cli("verify-imported", "verify", checkpoint, "--expect-stage", "imported", "--expect-dialect", "high_level")
    proposals = evidence / "proposals"
    cli("propose", "compile", "--input", checkpoint, *TARGET_ARGS,
        "--stop-after", "propose-tir", "--output", proposals)
    proposed = proposals / "ir/final.py"
    cli("verify-proposals", "verify", proposed, "--expect-stage", "selected_tir_variants",
        "--expect-dialect", "high_level")
    points = cli("candidates", "candidates", proposed)["selection_points"]
    point, = (point["id"] for point in points if any(c["id"] == BASELINE for c in point["alternatives"]))
    artifacts = {}
    for label, implementation, tasks in (("baseline", BASELINE, 1), ("candidate", CANDIDATE, 48)):
        plan = evidence / f"{label}-selection.json"
        selected = evidence / f"{label}-selected.py"
        artifact = evidence / label
        cli(f"select-{label}", "select", proposed, "--point", point, "--candidate", implementation,
            "--rationale", "Compare matched standalone convolution implementations", "--output", plan)
        cli(f"stage-{label}", "stage", "lower-tir", "--input", proposed, *TARGET_ARGS,
            "--decisions", plan, "--output", selected)
        cli(f"verify-selected-{label}", "verify", selected,
            "--expect-stage", "selected_tir", "--expect-dialect", "semantic_tir")
        cli(f"compile-{label}", "resume", "--input", selected, *TARGET_ARGS, "--emit-executable",
            "--dump-stages", "none", "--output", artifact)
        manifest = cli(f"verify-{label}", "artifact", "verify", artifact)["artifact"]
        call, = manifest["metadata"]["codegen_package_plan"]["calls"]
        assert call["implementation"] == implementation, call
        kernel, = manifest["codegen"]["kernels"]
        assert kernel["grid"] == [tasks, 1, 1], kernel
        print(f"{label} {implementation} grid={kernel['grid']}", flush=True)
        artifacts[label] = artifact
    return artifacts


def device_inputs():
    import torch
    import torch_npu  # Registers the NPU device and allocator.

    props = torch.npu.get_device_properties(DEVICE)
    assert props.name == GPU, props
    generator = torch.Generator().manual_seed(2857)

    def sample(*shape):
        return (torch.randn(shape, generator=generator) * 0.25).to(DEVICE)

    return sample(4, CHANNELS), sample(CHANNELS, HISTORY + 1), sample(1, CHANNELS // 8, HISTORY, 8)


def prepare(artifact, qkv, weight, history):
    import torch
    from flagmega.ir.schemas.states.gdn import GatedDeltaNetStateKind
    from flagmega.runtime import load

    runtime = load(artifact, device=DEVICE)
    output = torch.empty_like(qkv)
    state_buffers = dict(runtime.buffer_plan.function_map["main"].parameters)["state"]
    convolution, recurrent = state_buffers
    recurrent_shape = state_config().storage_shape(GatedDeltaNetStateKind.RECURRENT)
    tensors = {
        "qkv": qkv,
        "weight": weight,
        convolution: history,
        recurrent: torch.empty(recurrent_shape, dtype=torch.float32, device=DEVICE),
    }
    args = tuple(output if spec["role"] == "result" else
                 tensors[spec["buffer"] if spec["value"] == "state" else spec["value"]]
                 for spec in runtime.external_arguments)
    runtime.prepare(*args)
    return runtime, args, output


def verify_numerics(artifacts):
    import torch

    steps, weight, initial_history = device_inputs()
    qkv = steps[:1].clone()
    histories = {label: initial_history.clone() for label in artifacts}
    prepared = {label: prepare(path, qkv, weight, histories[label]) for label, path in artifacts.items()}
    errors = []
    for index, step in enumerate(steps, 1):
        qkv.copy_(step.unsqueeze(0))
        for runtime, args, _ in prepared.values():
            runtime.run_into(*args)
        torch.npu.synchronize()
        actual, expected = (prepared[label][2].cpu() for label in ("candidate", "baseline"))
        assert actual.shape == expected.shape == (1, CHANNELS)
        assert histories["candidate"].shape == histories["baseline"].shape == (1, CHANNELS // 8, HISTORY, 8)
        error = {
            "step": index,
            "output_max_abs_error": (actual - expected).abs().max().item(),
            "state_max_abs_error": (histories["candidate"].cpu() - histories["baseline"].cpu()).abs().max().item(),
        }
        assert all(value <= 1e-6 for key, value in error.items() if key != "step"), error
        errors.append(error)
        print(error, flush=True)
    return errors


def profile_worker(artifact):
    import torch

    steps, weight, history = device_inputs()
    runtime, args, _ = prepare(artifact, steps[:1], weight, history)
    torch.npu.synchronize()
    for _ in range(WARMUPS + ITERATIONS):
        runtime.run_into(*args)
        torch.npu.synchronize()


def profile(artifact, evidence, label, visible):
    results = []
    for index in range(1, RUNS + 1):
        run_dir = evidence / f"{label}-run-{index}"
        run_dir.mkdir()
        command = [
            "msprof", f"--output={run_dir}", "--task-time=on", "--ai-core=on",
            sys.executable, str(HERE), "--worker", str(artifact),
        ]
        with (run_dir / "stdout.log").open("w") as stdout, (run_dir / "stderr.log").open("w") as stderr:
            subprocess.run(command, check=True, stdout=stdout, stderr=stderr)
        result = device_profile(run_dir, visible, ITERATIONS)
        result.update(argv=command, latency_ms=result["mean_sum_device_tasks_us"] / 1000.0)
        results.append(result)
        print(f"{label} run {index} = {result['latency_ms']} ms", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Result directory (defaults to FLAGMEGA_JOB_DIR)")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker is not None:
        profile_worker(args.worker)
        return

    visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "")
    if not visible.isdecimal():
        raise RuntimeError("ASCEND_RT_VISIBLE_DEVICES must name one leased die.")
    job_dir = args.output.resolve() if args.output else Path(os.environ["FLAGMEGA_JOB_DIR"]).resolve()
    job_dir.mkdir(parents=True, exist_ok=True)
    evidence = Path(mkdtemp(prefix="gdn-conv-", dir=job_dir))
    print(f"Evidence directory {evidence}", flush=True)
    artifacts = compile_artifacts(evidence)
    errors = verify_numerics(artifacts)
    candidate = profile(artifacts["candidate"], evidence, "candidate", visible)
    baseline = profile(artifacts["baseline"], evidence, "baseline", visible)
    runs = [run["latency_ms"] for run in candidate]
    baseline_runs = [run["latency_ms"] for run in baseline]
    driver = re.search(r"Version:\s+([\d.]+)", subprocess.check_output(["npu-smi", "info"], text=True))
    assert driver is not None
    write_json(job_dir / "runs.json", {
        "command": shlex.join([sys.executable, *sys.argv]),
        "runs": runs, "runs_ms": runs, "median_ms": median(runs), "unit": "ms", "metric": "latency_ms",
        "direction": "lower", "boundary": BOUNDARIES["device"], "target_ms": TARGET_MS,
        "environment": {
            "gpu": GPU, "driver": driver[1], "cann": Path(os.environ["ASCEND_HOME_PATH"]).resolve().name,
            "torch": version("torch"), "torch_npu": version("torch-npu"), "flagtree": version("flagtree"),
            "ASCEND_RT_VISIBLE_DEVICES": visible,
        },
        "warmups": WARMUPS, "iterations": ITERATIONS, "numerics": errors,
        "candidate_implementation": CANDIDATE, "candidate_profiles": candidate,
        "baseline_implementation": BASELINE, "baseline_runs_ms": baseline_runs,
        "baseline_median_ms": median(baseline_runs), "baseline_profiles": baseline,
    })
    files = {
        "src/flagmega/targets/ascend/machine.py",
        "src/flagmega/codegen/triton/candidates/quantized/block_scaled.py",
        "src/flagmega/codegen/triton/implementation.py",
        "src/flagmega/codegen/triton/programs/kernel_programs.py",
        "src/flagmega/codegen/triton/kernel_call_renderers.py",
        "src/flagmega/codegen/triton/kernels/recurrent/gdn_convolution/platforms/ascend/c220/contiguous.py.jinja",
        "tests/codegen/triton/kernels/gdn_convolution/test_ascend_contiguous.py",
        str(HERE.relative_to(HERE.parents[5])),
    }
    write_json(job_dir / "result.json", {
        "status": "succeeded", "numerics": "pass", "runs_file": "runs.json", "files": sorted(files),
        "artifact": str(artifacts["candidate"]),
        "summary": f"{CANDIDATE} median {median(runs)} ms against {median(baseline_runs)} ms for {BASELINE}",
    })
    assert median(runs) <= TARGET_MS, f"Median {median(runs)} ms exceeds the {TARGET_MS} ms target."


if __name__ == "__main__":
    main()
