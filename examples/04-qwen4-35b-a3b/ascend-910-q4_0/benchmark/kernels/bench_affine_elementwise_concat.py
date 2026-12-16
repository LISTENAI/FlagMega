#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify and profile standalone FP32 vector-layout kernels on Ascend c220."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
import csv
from decimal import Decimal
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import shlex
from statistics import median
import subprocess
import sys
from tempfile import mkdtemp
from time import perf_counter

DEVICE = "npu:0"
TARGET_ARGS = ("--target", "ascend-910", "--topology", "ascend-910c-24aic", "--placement", "x=1/b")
BOUNDARY = "sum of msprof-visible device task durations per graph, batch one"
WARMUPS = 10
ITERATIONS = 20
RUNS = 3
LANES = 4
WIDTH = 8192
TIMED_CASES = ("add", "concat")

# Physical input shapes, with a trailing vector-lane dimension where present.
INPUT_SHAPES = {
    "add": ((1, WIDTH, LANES), (1, WIDTH, LANES)),
    "packed_add": ((1, WIDTH * LANES), (1, WIDTH, LANES)),
    "concat": ((1, WIDTH // 2, LANES), (1, WIDTH // 2, LANES)),
    "broadcast_to": ((1, 1, LANES),),
    "slice": ((1, WIDTH + 2, LANES),),
    "slice_to_shape": ((1, WIDTH + 2, LANES),),
    "strided_slice": ((1, 2 * WIDTH + 1, LANES),),
    "reverse_slice": ((1, WIDTH + 2, LANES),),
    "pad": ((1, WIDTH - 3, LANES),),
    "padded_add": ((1, WIDTH * LANES - 3), (1, WIDTH, LANES)),
}


def graph(case):
    from flagmega import ir

    class Graph(ir.Module):
        def forward(self):
            vector = ir.vector_type("float32", (LANES,))
            inputs = tuple(
                self.input(f"x{i}", ir.tensor_type(vector, shape[:-1]) if len(shape) == 3
                           else ir.tensor_type("float32", shape), id=f"x{i}")
                for i, shape in enumerate(INPUT_SHAPES[case])
            )
            if case in {"add", "packed_add", "padded_add"}:
                packing = None if case == "add" else {"axis": 1, "lanes": (LANES,)}
                if case == "padded_add":
                    packing["padding"] = {"pad_end": (0, 3), "pad_value": -1.5}
                result = ir.F.math.vectorized_binary(*inputs, binary_op="add", lhs_pack=packing)
            elif case == "concat":
                result = ir.F.tensors.concat(*inputs, axis=1)
            elif case == "broadcast_to":
                result = ir.F.tensors.broadcast_to(*inputs, shape=(1, WIDTH))
            elif case == "slice_to_shape":
                result = ir.F.tensors.slice_to_shape(*inputs, shape=(1, WIDTH))
            elif case == "pad":
                result = ir.F.tensors.pad(*inputs, pad_end=(0, 3), pad_value=-1.5)
            else:
                start, end, step = {
                    "slice": (1, WIDTH + 1, 1),
                    "strided_slice": (1, 2 * WIDTH + 1, 2),
                    "reverse_slice": (WIDTH, 0, -1),
                }[case]
                result = ir.F.tensors.slice(*inputs, starts=(start,), ends=(end,), steps=(step,), axes=(1,))
            self.function(case, inputs, (result,))

    return Graph(dialect="high_level", stage="imported", entry=case).build()


def compile_artifacts(evidence, commands):
    from flagmega import ir
    from flagmega.cli import main

    def cli(case, action, *args):
        argv = [*map(str, args), "--json"]
        output = evidence / f"{case}-{action}.json"
        error = output.with_suffix(".stderr")
        record = {"argv": ["flagmega", *argv], "stdout": str(output), "stderr": str(error)}
        commands.append(record)
        with output.open("w") as stdout, error.open("w") as stderr:
            with redirect_stdout(stdout), redirect_stderr(stderr):
                code = main(argv)
        record["exit_code"] = code
        if code:
            raise RuntimeError(f"{shlex.join(record['argv'])} exited {code}. See {output} and {error}")
        return json.loads(output.read_text())

    artifacts = {}
    for case in INPUT_SHAPES:
        checkpoint = ir.emit_module(graph(case), evidence / f"{case}.py")
        cli(case, "verify-ir", "verify", checkpoint, "--expect-stage", "imported", "--expect-dialect", "high_level")
        artifact = evidence / case
        cli(case, "compile", "compile", "--input", checkpoint, *TARGET_ARGS,
            "--emit-executable", "--dump-stages", "none", "--output", artifact)
        cli(case, "verify-tir", "verify", artifact / "ir/final.py",
            "--expect-stage", "bufferized_tir", "--expect-dialect", "bufferized_tir")
        manifest = cli(case, "verify-artifact", "artifact", "verify", artifact)["artifact"]
        artifacts[case] = {"path": str(artifact), "kernels": manifest["codegen"]["kernels"]}
    return artifacts


def host_inputs(case):
    import torch

    generator = torch.Generator().manual_seed(573)
    return tuple(torch.randn(shape, dtype=torch.float32, generator=generator) for shape in INPUT_SHAPES[case])


def reference(case, inputs):
    import torch

    x = inputs[0]
    if case == "add":
        return x + inputs[1]
    if case == "packed_add":
        return x.reshape_as(inputs[1]) + inputs[1]
    if case == "padded_add":
        return torch.nn.functional.pad(x, (0, 3), value=-1.5).reshape_as(inputs[1]) + inputs[1]
    if case == "concat":
        return torch.cat(inputs, dim=1)
    if case == "broadcast_to":
        return x.expand(1, WIDTH, LANES)
    if case == "slice":
        return x[:, 1:WIDTH + 1, :]
    if case == "slice_to_shape":
        return x[:, :WIDTH, :]
    if case == "strided_slice":
        return x[:, 1::2, :]
    if case == "reverse_slice":
        return x[:, 1:WIDTH + 1, :].flip((1,))
    return torch.nn.functional.pad(x, (0, 0, 0, 3), value=-1.5)


def prepare(path, inputs):
    from flagmega.runtime import load

    runtime = load(path, device=DEVICE)
    output = runtime.create_outputs()
    device_inputs = tuple(value.to(DEVICE) for value in inputs)
    runtime.prepare(*device_inputs, output=output)
    return runtime, output, device_inputs


def verify_numerics(artifacts, errors):
    import torch

    for case, artifact in artifacts.items():
        inputs = host_inputs(case)
        runtime, output, device_inputs = prepare(artifact["path"], inputs)
        runtime.run_into(output, *device_inputs)
        torch.npu.synchronize()
        actual, expected = output.cpu(), reference(case, inputs)
        if actual.shape != expected.shape or actual.dtype != expected.dtype:
            raise RuntimeError(f"{case} output shape or dtype differs from PyTorch")
        error = (actual - expected).abs().max().item()
        tolerance = 1e-5 if case.endswith("add") else 0.0
        errors[case] = {"max_abs_err": error, "tolerance": tolerance}
        if not math.isfinite(error) or error > tolerance:
            raise RuntimeError(f"{case} max_abs_err {error} exceeds {tolerance}")
        print(f"{case} max_abs_err={error}", flush=True)


def worker(evidence):
    import torch
    import torch_npu  # Registers the NPU device and allocator.

    for case in TIMED_CASES:
        runtime, output, inputs = prepare(evidence / case, host_inputs(case))
        torch.npu.synchronize()
        for _ in range(WARMUPS):
            runtime.run_into(output, *inputs)
        torch.npu.synchronize()
        for _ in range(ITERATIONS):
            runtime.run_into(output, *inputs)
        torch.npu.synchronize()


def read_profile(directory, visible, artifacts):
    path, = directory.glob("PROF_*/mindstudio_profiler_output/op_summary_*.csv")
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or {int(row["Device_id"]) for row in rows} != {int(visible)}:
        raise RuntimeError(f"Expected device tasks from the leased die {visible} in {path}")

    cases = {}
    for case in TIMED_CASES:
        kernels = artifacts[case]["kernels"]
        symbol, = (kernel["entry_symbol"] for kernel in kernels)
        tasks = sorted((row for row in rows if row["Op Name"] == symbol),
                       key=lambda row: Decimal(row["Task Start Time(us)"].strip()))
        if len(tasks) != WARMUPS + ITERATIONS or {row["Task Type"] for row in tasks} != {"AI_VECTOR_CORE"}:
            raise RuntimeError(f"Expected {WARMUPS + ITERATIONS} AIV tasks for {symbol} in {path}, found {len(tasks)}")
        durations = [float(row["Task Duration(us)"]) for row in tasks[WARMUPS:]]
        if any(not math.isfinite(duration) or duration <= 0 for duration in durations):
            raise RuntimeError(f"Invalid device duration for {symbol} in {path}")
        call_us = math.fsum(durations) / ITERATIONS
        cases[case] = {"symbol": symbol, "grid": kernels[0]["grid"],
                       "durations_us": durations, "mean_sum_device_tasks_us": call_us,
                       "latency_ms": call_us / 1000.0}
    return {"op_summary": str(path), "cases": cases}


def environment(evidence):
    import torch
    import torch_npu

    visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "")
    if not visible.isdecimal() or torch.npu.device_count() != 1:
        raise RuntimeError("A single ASCEND_RT_VISIBLE_DEVICES lease is required")
    props = torch.npu.get_device_properties(DEVICE)
    if (props.name, props.cube_core_num, props.vector_core_num) != ("Ascend910_9382", 24, 48):
        raise RuntimeError(f"This benchmark requires Ascend910_9382 c220 24 AIC / 48 AIV, got {props}")
    driver = subprocess.check_output(["npu-smi", "info"], text=True)
    (evidence / "npu-smi.txt").write_text(driver)
    flagtree = version("flagtree")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    return {
        "gpu": props.name, "target": "ascend-910", "topology": "ascend-910c-24aic",
        "cube_core_num": props.cube_core_num, "vector_core_num": props.vector_core_num,
        "ascend_rt_visible_devices": visible, "flagmega_base_revision": revision,
        "flagtree": flagtree, "flagtree_build": "local Ascend CANN wheel", "driver": driver.split("Version:", 1)[1].split()[0],
        "torch": torch.__version__, "torch_npu": torch_npu.__version__, "clock_policy": "device defaults",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="Defaults to FLAGMEGA_JOB_DIR")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
        return
    job = args.output_dir or os.environ.get("FLAGMEGA_JOB_DIR")
    if not job:
        parser.error("Set FLAGMEGA_JOB_DIR or pass --output-dir")
    job = Path(job).resolve()
    job.mkdir(parents=True, exist_ok=True)
    evidence = Path(mkdtemp(prefix="affine-elementwise-concat-", dir=job))
    start = perf_counter()
    document = {
        "command": shlex.join([sys.executable, *sys.argv]),
        "boundary": BOUNDARY, "metric": "latency_ms", "unit": "ms", "direction": "lower",
        "warmups": WARMUPS, "iterations": ITERATIONS, "numerics": {}, "commands": [], "trials": [],
    }
    result = {"status": "failed", "numerics": "not_run", "runs_file": "runs.json", "files": [],
              "notes": f"Raw logs and profiles in {evidence}"}
    try:
        document["environment"] = environment(evidence)
        artifacts = compile_artifacts(evidence, document["commands"])
        document["artifacts"] = artifacts
        result["numerics"] = "fail"
        verify_numerics(artifacts, document["numerics"])
        result["numerics"] = "pass"
        for repeat in range(1, RUNS + 1):
            profile = evidence / f"run-{repeat}"
            profile.mkdir()
            argv = ["msprof", f"--output={profile}", "--task-time=on", "--ai-core=on",
                    sys.executable, str(Path(__file__).resolve()), "--worker", str(evidence)]
            trial = {"run": repeat, "argv": argv, "logs": str(profile)}
            document["trials"].append(trial)
            before = perf_counter()
            with (profile / "stdout.log").open("w") as stdout, (profile / "stderr.log").open("w") as stderr:
                subprocess.run(argv, check=True, stdout=stdout, stderr=stderr)
            trial["wall_seconds"] = perf_counter() - before
            trial.update(read_profile(profile, document["environment"]["ascend_rt_visible_devices"], artifacts))
            for case, timing in trial["cases"].items():
                print(f"{case} run {repeat}: {timing['latency_ms']:.9f} ms", flush=True)
        document["runs_by_case_ms"] = {
            case: [trial["cases"][case]["latency_ms"] for trial in document["trials"]]
            for case in TIMED_CASES
        }
        document["runs_ms"] = document["runs"] = document["runs_by_case_ms"]["add"]
        document["median_ms"] = median(document["runs_ms"])
        files = subprocess.check_output(["git", "diff", "--name-only", "--", "src/flagmega"], text=True).splitlines()
        root = Path(subprocess.check_output(["git", "rev-parse", "--show-toplevel"], text=True).strip())
        test = "tests/codegen/triton/test_affine_vectorized_ascend.py"
        files.extend(path for path in (test, str(Path(__file__).resolve().relative_to(root))) if Path(path).is_file())
        result.update(status="succeeded", files=sorted(files), artifact=artifacts["add"]["path"],
                      summary=f"FP32 vector residual add median {document['median_ms']:.9f} ms")
    except Exception as error:
        result["summary"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        document["wall_seconds"] = perf_counter() - start
        document["wall_seconds_under_10"] = document["wall_seconds"] < 10
        (job / "runs.json").write_text(json.dumps(document, indent=2) + "\n")
        (job / "result.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
