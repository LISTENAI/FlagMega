#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compile, check, and profile batch-one FP32 GEMV on a leased Ascend die.

Run from the worktree root with the worker's leased ASCEND_RT_VISIBLE_DEVICES.

    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    source /usr/local/Ascend/cann-9.0.1/share/info/ascendnpu-ir/bin/set_env.sh
    source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1
    export PYTHONPATH="$PWD/src"
"""

import argparse
from contextlib import contextmanager, redirect_stdout
import csv
from decimal import Decimal
from importlib.metadata import version
from itertools import product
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


TARGET = "ascend-910"
GPU = "Ascend910_9382"
BOUNDARY = "sum of msprof-visible device task durations per graph, batch one"
WARMUPS = 10
ITERATIONS = 20
RUNS = 3
ALIGNED = (256, 2048)
UNALIGNED = (23, 263)
ATOL = 1e-5


def write_json(path, document):
    path.write_text(json.dumps(document, indent=2) + "\n")


def cli(evidence, name, *args):
    from flagmega.cli import main

    argv = [str(arg) for arg in args] + ["--json"]
    print(shlex.join([sys.executable, "-m", "flagmega", *argv]), flush=True)
    log = evidence / f"{name}.json"
    with log.open("w") as stream, redirect_stdout(stream):
        status = main(argv)
    if status:
        print(log.read_text(), file=sys.stderr)
        raise SystemExit(status)
    return json.loads(log.read_text())


def build_artifact(evidence, shape, label, candidate):
    from flagmega import ir

    n, k = shape
    name = f"{label}_{n}_{k}"

    class Projection(ir.Module):
        def forward(self):
            x = self.input("x", ir.tensor_type("float32", (1, k)))
            w = self.input("w", ir.tensor_type("float32", (n, k)))
            y = ir.F.math.matmul(x, w, transpose_b=True, output_data_type="float32")
            self.function(name, (x, w), (y,))

    checkpoint = evidence / f"{name}.py"
    ir.emit_module(Projection(dialect="high_level", stage="decomposed", entry=name).build(), checkpoint)
    cli(evidence, f"{name}-input", "verify", checkpoint, "--expect-stage", "decomposed",
        "--expect-dialect", "high_level")
    artifact = evidence / name
    if candidate:
        proposed = evidence / f"{name}-proposed"
        cli(evidence, f"{name}-propose", "compile", "--input", checkpoint, "--target", TARGET,
            "--stop-after", "propose-tir", "--output", proposed)
        checkpoint = proposed / "ir" / "final.py"
        points = cli(evidence, f"{name}-candidates", "candidates", checkpoint)["selection_points"]
        point, = (p["id"] for p in points if any(c["id"] == candidate for c in p["alternatives"]))
        plan = evidence / f"{name}-selection.json"
        cli(evidence, f"{name}-select", "select", checkpoint, "--point", point, "--candidate",
            candidate, "--rationale", "Benchmark this legal tile on the leased device.", "--output", plan)
        selected = evidence / f"{name}-selected.py"
        cli(evidence, f"{name}-lower", "stage", "lower-tir", "--input", checkpoint, "--target",
            TARGET, "--decisions", plan, "--output", selected)
        cli(evidence, f"{name}-selected-verify", "verify", selected, "--expect-stage", "selected_tir",
            "--expect-dialect", "semantic_tir")
        checkpoint = selected
    cli(evidence, f"{name}-compile", "compile", "--input", checkpoint, "--target", TARGET,
        "--dump-stages", "none", "--emit-executable", "--output", artifact)
    return artifact


@contextmanager
def projection(artifact, shape):
    import torch
    import torch_npu  # Registers the NPU backend.

    from flagmega.runtime import load

    n, k = shape
    generator = torch.Generator().manual_seed(171)
    x = torch.randn((1, k), dtype=torch.float32, generator=generator)
    w = torch.randn((n, k), dtype=torch.float32, generator=generator) / math.sqrt(k)
    device = "npu:0"  # Process-local index of ASCEND_RT_VISIBLE_DEVICES.
    inputs = (x.to(device), w.to(device))
    out = torch.empty((1, n), device=device)
    runtime = load(artifact, device=device)
    try:
        runtime.prepare(*inputs, output=out)
        yield torch, torch_npu, x, w, out, lambda: runtime.run_into(out, *inputs)
    finally:
        runtime.close()


def check_numerics(artifact, shape):
    with projection(artifact, shape) as (torch, torch_npu, x, w, out, run):
        gpu = torch.npu.get_device_name(0)
        if gpu != GPU:
            raise RuntimeError(f"Expected {GPU}, found {gpu}")
        run()
        # Ascend910_9382 casts double tensors to float, so compute the reference on CPU.
        reference = (x.double() @ w.double().t()).float()
        error = (out.cpu() - reference).abs().max().item()
        if not math.isfinite(error) or error > ATOL:
            raise RuntimeError(f"{artifact.name} {shape} max_abs_err={error} exceeds {ATOL}")
        environment = {
            "gpu": gpu,
            "flagtree": version("flagtree"),
            "torch": torch.__version__,
            "torch_npu": torch_npu.__version__,
            "ascend_rt_visible_devices": os.environ["ASCEND_RT_VISIBLE_DEVICES"],
        }
    return error, environment


def worker(artifacts):
    for artifact in artifacts:
        with projection(artifact, ALIGNED) as (torch, *_, run):
            for _ in range(WARMUPS + ITERATIONS):
                run()
                torch.npu.synchronize()


def read_profile(directory, symbols, visible):
    paths = sorted(directory.glob("PROF_*/mindstudio_profiler_output/op_summary_*.csv"))
    if len(paths) != 1:
        raise RuntimeError(f"Expected one msprof op_summary CSV under {directory}, got {paths}")
    with paths[0].open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    rows.sort(key=lambda row: Decimal(row["Task Start Time(us)"]))
    expected = [symbol for symbol in symbols.values() for _ in range(WARMUPS + ITERATIONS)]
    if [row["Op Name"] for row in rows] != expected or {int(row["Device_id"]) for row in rows} != {visible}:
        raise RuntimeError(f"Expected {WARMUPS + ITERATIONS} consecutive tasks per graph on die {visible} in {paths[0]}")
    times = {}
    for index, (label, symbol) in enumerate(symbols.items()):
        start = index * (WARMUPS + ITERATIONS)
        durations = [float(row["Task Duration(us)"]) for row in rows[start:start + WARMUPS + ITERATIONS]]
        if any(not math.isfinite(value) or value <= 0 for value in durations):
            raise RuntimeError(f"Invalid durations for {symbol} in {paths[0]}")
        times[label] = math.fsum(durations[WARMUPS:]) / (ITERATIONS * 1000.0)
    return times, paths[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", action="store_true", help="Profile all six legal tile configurations.")
    parser.add_argument("--baseline", type=Path, help="Directory holding verified scalar artifacts for both shapes.")
    parser.add_argument("--worker", type=Path, nargs="+", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
        return

    import flagmega

    start = perf_counter()
    if not Path(flagmega.__file__).resolve().is_relative_to(Path.cwd() / "src"):
        raise RuntimeError('Run from the worktree root with PYTHONPATH="$PWD/src".')
    visible = int(os.environ["ASCEND_RT_VISIBLE_DEVICES"])
    job = Path(os.environ["FLAGMEGA_JOB_DIR"]).resolve()
    evidence = Path(mkdtemp(prefix="fp32-gemv-", dir=job))
    prefix = "tir.dense_matmul.ascend_split_n_gemv_"
    choices = [("default", None)]
    if args.sweep:
        tiles = [f"tn{n}_bk{k}" for n, k in product((4, 8, 16), (256, 512))]
        choices = [(tile, prefix + tile) for tile in tiles]
    if args.baseline:
        choices.append(("baseline", None))
    errors, symbols, artifacts, selected = {}, {}, {}, {}
    for label, candidate in choices:
        errors[label] = {}
        for shape in (ALIGNED, UNALIGNED):
            n, k = shape
            artifact = (args.baseline / f"{n}-{k}" if label == "baseline"
                        else build_artifact(evidence, shape, label, candidate))
            verified = cli(evidence, f"{label}-{n}-{k}-artifact", "artifact", "verify", artifact)["artifact"]
            error, environment = check_numerics(artifact, shape)
            errors[label][f"{n}x{k}"] = error
            if shape == ALIGNED:
                artifacts[label] = artifact
                program, = verified["codegen"]["kernels"]
                symbols[label] = program["entry_symbol"]
                selected[label], = (record["candidate_id"] for record in verified["selections"])
                if label != "baseline" and not selected[label].startswith(prefix):
                    raise RuntimeError(f"Expected an Ascend split-N GEMV, selected {selected[label]}")

    runs = {label: [] for label in artifacts}
    profiles = []
    for index in range(1, RUNS + 1):
        directory = evidence / f"run-{index}"
        directory.mkdir()
        argv = ["msprof", f"--output={directory}", "--task-time=on", "--ai-core=on",
                sys.executable, str(Path(__file__).resolve()), "--worker", *map(str, artifacts.values())]
        print(shlex.join(argv), flush=True)
        with (directory / "msprof.log").open("w") as log:
            subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, check=True)
        times, profile = read_profile(directory, symbols, visible)
        profiles.append(str(profile.relative_to(job)))
        for label, time_ms in times.items():
            runs[label].append(time_ms)
    data = {
        label: {"implementation": selected[label], "runs_ms": values, "median_ms": median(values),
                "max_abs_err": errors[label]}
        for label, values in runs.items()
    }
    evidence_file = evidence / "measurements.json"
    write_json(evidence_file, {"cases": data, "profiles": profiles, "environment": environment,
                               "boundary": BOUNDARY, "wall_seconds": perf_counter() - start})
    print(evidence_file.read_text())
    if not args.sweep:
        values = runs["default"]
        command = shlex.join([sys.executable, *sys.argv])
        write_json(job / "runs.json", {
            "runs": values, "runs_ms": values, "unit": "ms", "metric": "latency_ms",
            "direction": "lower", "boundary": BOUNDARY, "environment": environment, "command": command,
        })
        write_json(job / "result.json", {
            "status": "succeeded", "numerics": "pass", "runs_file": "runs.json",
            "summary": f"{selected['default']} passed FP32 numerical parity on both shapes.",
            "artifact": str(artifacts["default"]),
            "evidence": str(evidence_file.relative_to(job)),
            "files": [
                str(Path(__file__).resolve().relative_to(Path.cwd())),
                "src/flagmega/targets/ascend/machine.py",
                "src/flagmega/codegen/triton/kernel_call_renderers.py",
                "src/flagmega/codegen/triton/kernels/matmul/dense_matmul/platforms/ascend/c220/split_n_gemv.py.jinja",
                "tests/codegen/triton/kernels/test_ascend_split_n_gemv.py",
            ],
        })


if __name__ == "__main__":
    main()
