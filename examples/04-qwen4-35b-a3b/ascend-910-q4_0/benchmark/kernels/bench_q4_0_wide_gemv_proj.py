#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify standalone Ascend GGML projections and profile batch-one Q4_0 GEMV."""

import argparse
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


TARGET = "ascend-910"
DEVICE = "npu:0"
SHAPES = ((12288, 2048), (8192, 2048), (2048, 4096), (260, 8192), (512, 2048))
ENCODINGS = ("Q4_0", "Q8_0")
WARMUPS = 10
ITERATIONS = 20
BOUNDARY = "sum of msprof-visible device task durations per graph, batch one"
MAX_ABS_ERROR = 5e-4
TARGET_LATENCY_MS = 0.0493
SCRIPT = Path(__file__).resolve()


def projection(n, k, encoding):
    from flagmega import ir
    from flagmega.ir.ops.math._quantized import BLOCK_BYTES

    class Projection(ir.Module):
        def forward(self):
            activation = self.input("activation", ir.tensor_type("float32", (1, k)))
            weight = self.weight(
                "weight", ir.tensor_type("uint8", (n, k // 32 * BLOCK_BYTES[encoding])),
                source="weights.gguf", key="weight",
            )
            scale = self.weight(
                "scale", ir.tensor_type("float32", (n, k // 32)),
                source="weights.gguf", key="scale",
            )
            result = ir.F.math.block_scaled_matmul(
                activation, weight, scale, weight_encoding=encoding, weight_block_n=1, weight_block_k=32,
                output_data_type="float32",
            )
            self.function("main", (activation,), (result,))

    return Projection(dialect="high_level", stage="imported", entry="main").build()


def command(argv, path):
    print(shlex.join(map(str, argv)), flush=True)
    with path.open("w") as log:
        subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, check=True)


def compile_projection(directory, n, k, encoding, cache):
    from flagmega import ir
    import gguf

    directory.mkdir()
    checkpoint = directory / "weights.gguf"
    _, weight, scale = fixture(n, k, encoding)
    # The GGUF reader needs a recognized metadata envelope even for an
    # explicit projection IR whose operands only use the tensor table.
    arch = "dflash"
    writer = gguf.GGUFWriter(checkpoint, arch=arch)
    try:
        for key, extent in (
            ("embedding_length", k), ("feed_forward_length", n), ("block_count", 1),
            ("attention.head_count", 1), ("attention.head_count_kv", 1), ("attention.key_length", k),
        ):
            writer.add_uint32(f"{arch}.{key}", extent)
        writer.add_array(f"{arch}.target_layers", [0])
        writer.add_tensor("weight", weight.numpy(), raw_dtype=gguf.GGMLQuantizationType[encoding])
        writer.add_tensor("scale", scale.numpy())
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
    finally:
        writer.close()
    source = ir.emit_module(projection(n, k, encoding), directory / "imported.py")
    artifact = directory / "artifact"
    cli = [sys.executable, "-m", "flagmega"]
    command([*cli, "verify", str(source), "--expect-stage", "imported", "--expect-dialect", "high_level", "--json"],
            directory / "verify-ir.json")
    selected = directory / "selected"
    command([*cli, "resume", "--input", str(source), "--output", str(selected), "--target", TARGET,
             "--stop-after", "lower-tir", "--dump-stages", "none", "--json"], directory / "lower-tir.json")
    selected_ir = selected / "ir" / "final.py"
    command([*cli, "verify", str(selected_ir), "--expect-stage", "selected_tir",
             "--expect-dialect", "semantic_tir", "--json"], directory / "verify-selected_tir.json")
    canonicalized = directory / "canonicalized.py"
    command([*cli, "stage", "canonicalize-packed-qkv-weights", "--input", str(selected_ir),
             "--output", str(canonicalized), "--target", TARGET, "--json"], directory / "canonicalize.json")
    command([*cli, "verify", str(canonicalized), "--expect-stage", "canonicalized_tir",
             "--expect-dialect", "semantic_tir", "--json"], directory / "verify-canonicalized_tir.json")
    command([*cli, "resume", "--input", str(canonicalized), "--output", str(artifact), "--target", TARGET,
             "--checkpoint", str(checkpoint), "--rdata-cache-dir", str(cache), "--emit-executable",
             "--dump-stages", "none", "--json"], directory / "compile.json")
    command([*cli, "artifact", "verify", str(artifact), "--json"], directory / "verify-artifact.json")
    return artifact


def fixture(n, k, encoding):
    import torch
    from flagmega.ir.ops.math._quantized import BLOCK_BYTES

    generator = torch.Generator().manual_seed(42)
    activation = torch.randn((1, k), generator=generator)
    weight = torch.randint(0, 256, (n, k // 32, BLOCK_BYTES[encoding]), generator=generator, dtype=torch.uint8)
    header = torch.randn((n, k // 32, 1), generator=generator).half() / 32
    weight[..., :2] = header.view(torch.uint8)
    return activation, weight.flatten(1), torch.ones((n, k // 32))


def prepared(artifact, host_args):
    import torch
    import torch_npu  # noqa: F401
    from flagmega.runtime import load

    args = tuple(value.to(DEVICE) for value in host_args)
    runtime = load(artifact, device=DEVICE)
    output = runtime.create_outputs()
    runtime.prepare(*args, output=output)
    return runtime, (output, *args), output


def check(artifact, n, k, encoding):
    import torch
    from flagmega.ir.ops.math._quantized import decode_native_rows

    host_args = fixture(n, k, encoding)
    weight = decode_native_rows(host_args[1], encoding, logical_k=k)
    reference = host_args[0].double() @ weight.double().T
    runtime, external, output = prepared(artifact, host_args[:1])
    try:
        runtime.run_into(*external)
        actual = output.cpu()
    finally:
        runtime.close()
    error = float((actual - reference).abs().max())
    print(f"{encoding} [{n}, {k}] max_abs_error={error}", flush=True)
    if not torch.isfinite(actual).all() or error > MAX_ABS_ERROR:
        raise RuntimeError(f"{encoding} [{n}, {k}] exceeded max_abs_error={MAX_ABS_ERROR}: {error}")
    return error


def profile_worker(artifact):
    import torch

    generator = torch.Generator().manual_seed(42)
    activation = torch.randn((1, SHAPES[0][1]), generator=generator)
    runtime, external, _ = prepared(artifact, (activation,))
    try:
        for _ in range(WARMUPS + ITERATIONS):
            runtime.run_into(*external)
        torch.npu.synchronize()
    finally:
        runtime.close()


def read_profile(directory, visible, entry_symbols):
    summary, = sorted(directory.glob("PROF_*/mindstudio_profiler_output/op_summary_*.csv"))
    with summary.open(newline="", encoding="utf-8-sig") as stream:
        rows = sorted(csv.DictReader(stream), key=lambda row: Decimal(row["Task Start Time(us)"].strip()))
    tasks = [row for row in rows if any(row["Op Name"].startswith(symbol) for symbol in entry_symbols)]
    if {int(task["Device_id"]) for task in tasks} != {int(visible)}:
        raise RuntimeError(f"Missing projection tasks on leased device {visible} in {summary}")
    per_graph = len(entry_symbols)
    names = [task["Op Name"] for task in tasks]
    if len(tasks) != (WARMUPS + ITERATIONS) * per_graph or names != names[:per_graph] * (WARMUPS + ITERATIONS):
        raise RuntimeError(f"Unexpected projection task sequence in {summary}: {names}")
    durations = [float(task["Task Duration(us)"]) for task in tasks[WARMUPS * per_graph:]]
    if any(not math.isfinite(duration) or duration <= 0 for duration in durations):
        raise RuntimeError(f"Invalid device task duration in {summary}")
    elapsed = math.fsum(durations) / ITERATIONS
    return {
        "op_summary": str(summary),
        "task_types": sorted({task["Task Type"] for task in tasks}),
        "mean_sum_device_tasks_us": elapsed,
        "latency_ms": elapsed / 1000.0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--only-primary", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--output-dir", type=Path, default=os.environ.get("FLAGMEGA_JOB_DIR"))
    args = parser.parse_args()
    if args.worker:
        profile_worker(args.worker)
        return 0
    visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "")
    if not visible.isdecimal() or args.output_dir is None:
        parser.error("Set one leased ASCEND_RT_VISIBLE_DEVICES ID and FLAGMEGA_JOB_DIR or --output-dir")
    job = args.output_dir.resolve()
    job.mkdir(parents=True, exist_ok=True)
    evidence = Path(mkdtemp(prefix="wide-proj-", dir=job))
    document = {
        "command": shlex.join([sys.executable, *sys.argv]),
        "target": TARGET, "encoding": ENCODINGS[0], "weight_shape": list(SHAPES[0]),
        "metric": "latency_ms", "unit": "ms", "direction": "lower", "boundary": BOUNDARY,
        "warmups": WARMUPS, "iterations": ITERATIONS, "target_latency_ms": TARGET_LATENCY_MS,
        "sota_reference_ms": 0.046864,
        "trials": [], "numerics": [],
    }
    files = subprocess.check_output(
        ["git", "ls-files", "-m", "-o", "--exclude-standard", "--",
         "src/flagmega", "tests", "docs/reference/stages.md", str(SCRIPT)], text=True,
    ).splitlines()
    result = {"status": "failed", "numerics": "not_run", "runs_file": "runs.json", "files": files,
              "notes": f"Raw logs, verified artifacts and profiles: {evidence}"}
    try:
        import torch
        import torch_npu

        hardware = torch.npu.get_device_properties(DEVICE)
        document["environment"] = {
            "device": hardware.name, "visible_device": visible,
            "vector_cores": hardware.vector_core_num, "torch": torch.__version__,
            "torch_npu": torch_npu.__version__, "flagtree": version("flagtree"),
            "flagmega_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        }
        command(["npu-smi", "info"], evidence / "device.log")
        cases = [(*SHAPES[0], ENCODINGS[0])] if args.only_primary else [
            (n, k, enc) for enc in ENCODINGS for n, k in SHAPES
        ]
        cache = evidence / "rdata-cache"
        artifacts = {(n, k, enc): compile_projection(evidence / f"{enc}-{n}-{k}", n, k, enc, cache)
                     for n, k, enc in cases}
        result["numerics"] = "fail"
        for (n, k, enc), artifact in artifacts.items():
            document["numerics"].append({
                "encoding": enc, "shape": [n, k], "max_abs_error": check(artifact, n, k, enc),
            })
        result["numerics"] = "pass"
        timed = artifacts[(*SHAPES[0], ENCODINGS[0])]
        result["artifact"] = str(timed)
        manifest = json.loads((timed / "artifact.json").read_text())
        entries = [spec.get("entry_symbol", spec["symbol"]) for spec in manifest["codegen"]["kernels"]]
        for index in range(1, 4):
            run_dir = evidence / f"run-{index}"
            run_dir.mkdir()
            argv = ["msprof", f"--output={run_dir}", "--task-time=on", "--ai-core=on",
                    sys.executable, str(SCRIPT), "--worker", str(timed)]
            start = perf_counter()
            command(argv, run_dir / "msprof.log")
            trial = read_profile(run_dir, visible, entries)
            document["trials"].append({"run": index, "argv": argv, "wall_seconds": perf_counter() - start, **trial})
            print(f"Run {index} {trial['latency_ms']:.9f} ms", flush=True)
        latency = median(trial["latency_ms"] for trial in document["trials"])
        target_met = latency <= TARGET_LATENCY_MS
        result.update(status="succeeded" if target_met else "failed", target_met=target_met,
                      summary=f"{latency:.9f} ms median", target_latency_ms=TARGET_LATENCY_MS)
    except (Exception, KeyboardInterrupt) as error:
        result["summary"] = f"{type(error).__name__}: {error}"
        print(result["summary"], file=sys.stderr)
    finally:
        values = [trial["latency_ms"] for trial in document["trials"]]
        document.update(runs=values, runs_ms=values)
        for name, data in (("runs.json", document), ("result.json", result)):
            temporary = job / f".{name}.tmp"
            temporary.write_text(json.dumps(data, indent=2) + "\n")
            temporary.replace(job / name)
    return int(result["status"] != "succeeded")


if __name__ == "__main__":
    sys.exit(main())
