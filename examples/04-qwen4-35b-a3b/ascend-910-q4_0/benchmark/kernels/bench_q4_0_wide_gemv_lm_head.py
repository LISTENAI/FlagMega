#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compile, verify, and profile the batch-one Q4_0 output projection."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from decimal import Decimal
from importlib.metadata import distribution
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
from statistics import mean, median
import subprocess
import sys
from tempfile import mkdtemp

import gguf
import numpy as np
import torch
import torch_npu

from flagmega import ir
from flagmega.ir.formats.quantized import native_linear
from flagmega.runtime import load

N, K = 248320, 2048
TARGET = "ascend-910"
DEVICE = "npu:0"
WARMUPS, ITERATIONS = 10, 20
BOUNDARY = "sum of msprof-visible device task durations per graph, batch one"
TOLERANCE = 5e-4
TARGET_LATENCY_MS = 0.6386
SOTA_LATENCY_MS = 0.606681
FILES = [
    "docs/reference/stages.md",
    "src/flagmega/passes/tir/lowering/canonicalize_planar_q4_weights.py",
    "src/flagmega/targets/ascend/machine.py",
    "src/flagmega/codegen/triton/candidates/quantized/block_scaled.py",
    "src/flagmega/codegen/triton/implementation.py",
    "src/flagmega/codegen/triton/kernel_call_renderers.py",
    "src/flagmega/codegen/triton/programs/kernel_programs.py",
    "src/flagmega/codegen/triton/renderers/quantized/ascend_vocab_gemv.py",
    "src/flagmega/codegen/triton/kernels/quantized/block_fp8/_function.py.jinja",
    "src/flagmega/codegen/triton/kernels/quantized/block_fp8/platforms/ascend/c220/vocab_gemv.py.jinja",
    "src/flagmega/ir/functional.py",
    "src/flagmega/ir/ops/tensors/__init__.py",
    "src/flagmega/ir/ops/tensors/encode_u8_as_f16.py",
    "tests/codegen/triton/kernels/block_fp8/test_ascend_vocab_gemv.py",
    "examples/04-qwen4-35b-a3b/ascend-910-q4_0/benchmark/kernels/bench_q4_0_wide_gemv_lm_head.py",
]


def write_json(path, data):
    scratch = path.with_suffix(".tmp")
    scratch.write_text(json.dumps(data, indent=2) + "\n")
    scratch.replace(path)


def run_logged(argv, path):
    print(shlex.join(map(str, argv)), flush=True)
    with path.open("w") as output:
        subprocess.run(argv, check=True, stdout=output, stderr=subprocess.STDOUT)


def compile_artifact(directory, checkpoint, weight_key, topology):
    class Gemv(ir.Module):
        def forward(self):
            value = self.input("value", ir.tensor_type("float32", (1, K)))
            weight = self.weight("weight", ir.tensor_type("uint8", (N, K // 32 * 18)),
                                 source=checkpoint.name, key=weight_key)
            scale = ir.F.builtin.splat_const(ir.tensor_type("float32", (N, K // 32)), 1.0)
            logits = ir.F.math.block_scaled_matmul(
                value, weight, scale, weight_encoding="Q4_0",
                weight_block_n=1, weight_block_k=32, output_data_type="float32",
            )
            self.function("main", (value,), (logits,))

    path = directory / "gemv.py"
    artifact = directory / "artifact"
    ir.emit_module(Gemv(dialect="high_level", stage="imported", entry="main").build(), path)
    cli = [sys.executable, "-m", "flagmega"]
    run_logged([*cli, "verify", path, "--expect-stage", "imported", "--expect-dialect", "high_level",
                "--json"], directory / "verify-input.log")
    stage_capture = "all" if os.environ.get("FLAGMEGA_JOB_DIR") else "none"
    compile_log = directory / "compile.log"
    cache_dir = os.environ.get("FLAGMEGA_RDATA_CACHE_DIR")
    cache_args = ["--rdata-cache-dir", cache_dir] if cache_dir else []
    run_logged([*cli, "compile", "--input", path, "--checkpoint", checkpoint, "--target", TARGET,
                "--topology", topology, "--emit-executable", "--dump-stages", stage_capture,
                *cache_args, "--output", artifact, "--json"], compile_log)
    verified_stages = {}
    if stage_capture == "all":
        compile_result = next(json.loads(line) for line in compile_log.read_text().splitlines()
                              if line.startswith('{"command": "compile"'))
        stage_manifest = Path(compile_result["stage_evidence"])
        def verify_boundary(entry):
            log = directory / f"verify-{entry['stage']}.log"
            run_logged([*cli, "verify", stage_manifest.parent / entry["checkpoint"],
                        "--expect-stage", entry["stage"], "--expect-dialect", entry["dialect"], "--json"], log)
            return entry["stage"], str(log)

        with ThreadPoolExecutor(max_workers=8) as pool:
            entries = json.loads(stage_manifest.read_text())["stages"]
            verified_stages = dict(pool.map(verify_boundary, entries))
    run_logged([*cli, "verify", artifact / "ir" / "final.py", "--expect-stage", "bufferized_tir",
                "--expect-dialect", "bufferized_tir", "--json"], directory / "verify-tir.log")
    run_logged([*cli, "artifact", "verify", artifact, "--json"], directory / "verify-artifact.log")
    return artifact, verified_stages


def activation():
    return torch.from_numpy(np.random.default_rng(87).standard_normal((1, K), dtype=np.float32))


def reference(value, checkpoint, weight_key):
    reader = gguf.GGUFReader(checkpoint)
    tensor, = (tensor for tensor in reader.tensors if tensor.name == weight_key)
    if tensor.tensor_type != gguf.GGMLQuantizationType.Q4_0 or tuple(tensor.shape) != (K, N):
        raise ValueError(f"Expected {weight_key} to contain a Q4_0 [{N}, {K}] matrix.")
    # Bound the decoded temporary while keeping the FP32 native_linear reference.
    packed = tensor.data.reshape(N, -1)
    chunks = (torch.from_numpy(packed[start:start + 4096].copy()) for start in range(0, N, 4096))
    return torch.cat([native_linear(value, chunk, "Q4_0") for chunk in chunks], dim=1)


def capture(runtime, output, value):
    stream = torch.npu.Stream(device=DEVICE)
    stream.wait_stream(torch.npu.current_stream())
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        runtime.run_into(output, value)
    torch.npu.current_stream().wait_stream(stream)
    return graph


def run_worker(artifact, mode, checkpoint, weight_key):
    host_value = activation()
    value = host_value.to(DEVICE)
    output = torch.empty((1, N), dtype=torch.float32, device=DEVICE)
    with load(artifact, device=DEVICE) as runtime:
        runtime.prepare(value, output=output)
        graph = capture(runtime, output, value)
        if mode == "numerics":
            graph.replay()
            actual = output.cpu()
            expected = reference(host_value, checkpoint, weight_key)
            report = dict(max_abs_err=(actual - expected).abs().max().item(),
                          argmax=actual.argmax().item(), baseline_argmax=expected.argmax().item(),
                          finite=bool(torch.isfinite(actual).all() and torch.isfinite(expected).all()),
                          dtype=str(actual.dtype), npu_graph=True)
            print(json.dumps(report), flush=True)
            assert report["finite"] and report["max_abs_err"] <= TOLERANCE, report
            assert report["argmax"] == report["baseline_argmax"], report
            assert actual.dtype == torch.float32, report
            return
        for _ in range(WARMUPS + ITERATIONS):
            graph.replay()
        torch.npu.synchronize()


def device_profile(directory, launches):
    paths = sorted(directory.glob("PROF_*/mindstudio_profiler_output/op_summary_*.csv"))
    if len(paths) != 1:
        raise RuntimeError(f"Expected one msprof op_summary CSV in {directory}, found {paths}")
    symbols = [symbol for symbol, _ in launches]
    with paths[0].open(newline="", encoding="utf-8-sig") as stream:
        all_rows = sorted(csv.DictReader(stream), key=lambda row: Decimal(row["Task Start Time(us)"].strip()))
    matches = [index for index, row in enumerate(all_rows)
               if any(row["Op Name"].startswith(symbol) for symbol in symbols)]
    # Include every task between the first and last graph tasks, so an
    # undeclared launch during replay fails verification instead of disappearing.
    rows = all_rows[matches[0]:matches[-1] + 1] if matches else []
    width = len(launches)
    expected = (WARMUPS + ITERATIONS) * width
    if not width or len(rows) != expected:
        raise RuntimeError(f"Expected {expected} tasks for {symbols} in {paths[0]}, got {len(rows)}")
    device_ids = {int(row["Device_id"]) for row in rows}
    if device_ids != {int(os.environ["ASCEND_RT_VISIBLE_DEVICES"])}:
        raise RuntimeError(f"Unexpected profiler device IDs {device_ids} in {paths[0]}")
    durations = []
    for start in range(0, len(rows), width):
        graph = rows[start:start + width]
        for row, (symbol, blocks) in zip(graph, launches, strict=True):
            if (not row["Op Name"].startswith(symbol) or int(row["Block Num"]) != blocks
                    or row["Task Type"] not in {"AI_VECTOR_CORE", "MIX_AIC", "AI_CORE"}):
                raise RuntimeError(f"Expected {symbol} with {blocks} blocks in {paths[0]}, got {row}")
        tasks = [float(row["Task Duration(us)"]) for row in graph]
        if any(not math.isfinite(duration) or duration <= 0 for duration in tasks):
            raise RuntimeError(f"Invalid task durations in {paths[0]}: {tasks}")
        durations.append(tasks)
    return dict(op_summary=str(paths[0]), symbols=symbols,
                block_counts=[blocks for _, blocks in launches], task_durations_us=durations,
                task_types=[row["Task Type"] for row in rows[:width]],
                mean_sum_device_tasks_us=mean(map(math.fsum, durations[WARMUPS:])))


def profile(command, directory, launches):
    directory.mkdir()
    argv = ["msprof", f"--output={directory}", "--task-time=on", "--ai-core=on", *command]
    run_logged(argv, directory / "msprof.log")
    data = device_profile(directory, launches)
    return dict(argv=[str(arg) for arg in argv], **data,
                latency_ms=data["mean_sum_device_tasks_us"] / 1000.0)


def environment():
    properties = torch.npu.get_device_properties(DEVICE)
    smi = subprocess.check_output(["npu-smi", "info"], text=True)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    flagtree = distribution("flagtree")
    wheel = flagtree.read_text("direct_url.json")
    return dict(gpu=properties.name, vector_cores=properties.vector_core_num, cube_cores=properties.cube_core_num,
                lease=os.environ["ASCEND_RT_VISIBLE_DEVICES"], driver=smi.splitlines()[1].strip(),
                torch=torch.__version__, torch_npu=torch_npu.__version__, flagtree=flagtree.version,
                flagtree_installation="wheel installed in the benchmark virtual environment",
                flagtree_wheel=json.loads(wheel) if wheel is not None else None,
                flagmega_base_revision=revision)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weight-key", default="output.weight")
    parser.add_argument("--topology", default="ascend-910c-24aic")
    parser.add_argument("--output-dir", type=Path, default=os.environ.get("FLAGMEGA_JOB_DIR"))
    parser.add_argument("--worker", choices=("numerics", "candidate"), help=argparse.SUPPRESS)
    parser.add_argument("--artifact", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        run_worker(args.artifact, args.worker, args.checkpoint, args.weight_key)
        return
    if args.output_dir is None or not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").isdigit():
        parser.error("Set FLAGMEGA_JOB_DIR or --output-dir and retain the single-device NPU lease.")
    job = args.output_dir.resolve()
    job.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(prefix="planar-q4-0-", dir=job))
    checkpoint = args.checkpoint.resolve()
    artifact, verified_stages = compile_artifact(directory, checkpoint, args.weight_key, args.topology)
    manifest_bytes = (artifact / "artifact.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    kernels = manifest["codegen"]["kernels"]
    selections = {record["candidate_id"] for record in manifest["selections"]}
    if "tir.block_fp8.ascend_split_k_planar_q4_0_gemv" not in selections:
        raise RuntimeError(f"Expected a tile-transposed Q4_0 artifact, selected {sorted(selections)}")
    module = ir.load_module(artifact / "ir" / "final.py")
    layout, = {node.metadata["planar_q4_0_layout"] for node in module.nodes
               if "planar_q4_0_layout" in node.metadata}
    worker = [sys.executable, str(Path(__file__).resolve()), "--artifact", str(artifact),
              "--checkpoint", str(checkpoint), "--weight-key", args.weight_key, "--worker"]
    numerics_log = directory / "numerics.log"
    run_logged([*worker, "numerics"], numerics_log)
    numerical = next(json.loads(line) for line in numerics_log.read_text().splitlines()
                     if line.startswith('{"max_abs_err"'))
    report = dict(command=shlex.join([sys.executable, *sys.argv]), unit="ms", metric="latency_ms",
                  boundary=BOUNDARY, target=TARGET, topology=args.topology, shape=[N, K],
                  checkpoint=str(checkpoint), weight_key=args.weight_key, activation_seed=87,
                  artifact=str(artifact), semantic_hash=manifest["semantic_hash"], planar_layout=layout,
                  artifact_manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
                  artifact_verify_log=str(directory / "verify-artifact.log"),
                  verified_boundaries=verified_stages,
                  target_latency_ms=TARGET_LATENCY_MS, sota_latency_ms=SOTA_LATENCY_MS,
                  sota_workload="same-shape zero-filled llama.cpp CANN microbenchmark",
                  warmups=WARMUPS, iterations=ITERATIONS, numerical=numerical,
                  environment=environment(), trials=[], runs=[])
    write_json(job / "runs.json", report)
    launches = [(kernel.get("entry_symbol", kernel["symbol"]), kernel["grid"][0]) for kernel in kernels]
    for index in range(1, 4):
        trial = profile([*worker, "candidate"], directory / f"candidate-{index}", launches)
        report["trials"].append(trial)
        report["runs"].append(trial["latency_ms"])
        write_json(job / "runs.json", report)
        print(f"candidate {index}: {trial['latency_ms']:.9f} ms", flush=True)
    value = median(report["runs"])
    report.update(median_ms=value, target_met=value <= TARGET_LATENCY_MS)
    write_json(job / "runs.json", report)
    write_json(job / "result.json", dict(
        status="succeeded", numerics="pass", runs_file="runs.json", artifact=str(artifact),
        summary=f"{layout.replace('_', ' ').capitalize()} planar Q4_0 GEMV median {value:.9f} ms "
                f"(target {TARGET_LATENCY_MS:.4f} ms)",
        files=FILES, target_met=report["target_met"], runs_ms=report["runs"], median_ms=value,
        target_latency_ms=TARGET_LATENCY_MS, target=TARGET, topology=args.topology, boundary=BOUNDARY,
        numerical=numerical, environment=report["environment"], artifact_verified=True,
        artifact_verify_log=report["artifact_verify_log"], verified_boundaries=list(verified_stages),
        notes=f"{TARGET} {args.topology}, {BOUNDARY}. Raw logs and profiles in {directory}",
    ))


if __name__ == "__main__":
    main()
