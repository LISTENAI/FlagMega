#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compile and measure batch-one native Q4_0 routed expert projections."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from decimal import Decimal
from importlib.metadata import version
from itertools import product
import json
import math
import os
from pathlib import Path
import re
import shlex
from statistics import mean, median
import subprocess
import sys
from tempfile import mkdtemp
from time import perf_counter

from flagmega import ir
from flagmega.ir.ops.core import construction_scope
from flagmega.ir.formats.quantized import BLOCK_BYTES, block_elements


PRIMARY = (256, 512, 2048, 8), (256, 2048, 512, 8)
PERTURBED = (12, 132, 256, 4), (12, 260, 128, 4)


def build_graph(part, shape, *, checkpoint_weights=False):
    experts, rows, width, routes = shape
    block = block_elements("Q4_0")
    blocks = width // block
    row_bytes = blocks * BLOCK_BYTES["Q4_0"]
    builder = ir.IRBuilder(dialect="high_level", stage="imported", metadata={"tokens_per_call": 1})
    gate_up = part == "gate_up"
    value = builder.var("value", ir.tensor_type("float32", (1 if gate_up else routes, width)), id="value")
    ids_dtype = "int64" if routes == PRIMARY[0][-1] else "int32"
    ids = builder.var("ids", ir.tensor_type(ids_dtype, (1, routes)), id="ids")
    bank_type = ir.tensor_type("uint8", (experts, rows, row_bytes))
    bank_names = ("gate", "up") if gate_up else ("bank",)
    if checkpoint_weights:
        banks = tuple(builder.weight(name, bank_type, source="fixture.gguf", key=name, id=name)
                      for name in bank_names)
        parameters = ()
    else:
        banks = tuple(builder.var(name, bank_type, id=name) for name in bank_names)
        parameters = banks
    scores = () if gate_up else (builder.var("scores", ir.tensor_type("float32", (1, routes)), id="scores"),)
    scale_type = ir.tensor_type("float32", (rows, blocks))
    with construction_scope(builder):
        scale = ir.F.builtin.splat_const(scale_type, 1.0)
        flat_banks = tuple(ir.F.tensors.reshape(bank, (experts, rows * row_bytes)) for bank in banks)
        results = []
        for route in range(routes):
            index = ir.F.tensors.reshape(
                ir.F.tensors.slice(ids, axes=(1,), starts=(route,), ends=(route + 1,)), (1,))
            activation = value if gate_up else ir.F.tensors.slice(value, starts=(route,), ends=(route + 1,))
            matrices = tuple(ir.F.tensors.reshape(ir.F.nn.embedding(index, flat), (rows, row_bytes))
                             for flat in flat_banks)
            projections = tuple(
                ir.F.math.block_scaled_matmul(
                    activation, matrix, scale, weight_block_n=1, weight_block_k=block,
                    weight_encoding="Q4_0", output_data_type="float32",
                )
                for matrix in matrices
            )
            if gate_up:
                gate, up = projections
                results.append(ir.F.math.mul(ir.F.math.silu(gate), up))
            else:
                score = ir.F.tensors.slice(scores[0], axes=(1,), starts=(route,), ends=(route + 1,))
                term = ir.F.math.mul(projections[0], ir.F.tensors.broadcast_to(score, shape=(1, rows)))
                result = term if route == 0 else ir.F.math.add(result, term)
        if gate_up:
            result = ir.F.tensors.concat(*results, axis=0, name="routed_result")
    builder.function(part, (value, ids, *parameters, *scores), (result,))
    return builder.build(entry=part)


PARTS = ("gate_up", "down")
WARMUPS, ITERATIONS = 10, 20
LIMIT_MS = 0.1489
MAX_ABS_ERR = 1e-4
BOUNDARY = "sum of msprof-visible device task durations per graph, batch one"
TARGET = "ascend-910"
TOPOLOGY = "ascend-910c-24aic"


def cases():
    return ((shape_name, part, shape)
            for shape_name, shapes in (("primary", PRIMARY), ("perturbed", PERTURBED))
            for part, shape in zip(PARTS, shapes, strict=True))


def cli(log, *args):
    command = [sys.executable, "-m", "flagmega", *map(str, args), "--json"]
    with log.open("a") as output:
        print(shlex.join(command), file=output, flush=True)
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        output.write(result.stdout)
        output.write(result.stderr)
        result.check_returncode()
    return json.loads(result.stdout)


def write_checkpoint(path, inputs):
    import gguf
    import numpy as np

    writer = gguf.GGUFWriter(path, arch="qwen3")
    # The checkpoint reader requires model metadata even when compiling supplied IR.
    writer.add_embedding_length(32)
    writer.add_head_count(1)
    writer.add_block_count(1)
    writer.add_feed_forward_length(32)
    writer.add_context_length(1)
    writer.add_tensor("token_embd.weight", np.zeros((1, 32), dtype=np.float32))
    for name, value in inputs.items():
        if value.ndim == 3:
            writer.add_tensor(name, value.numpy(), raw_dtype=gguf.GGMLQuantizationType.Q4_0)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def compile_case(directory, case):
    import torch

    shape_name, part, shape = case
    rdata_cache = directory / "rdata-cache"
    directory = directory / shape_name / part
    directory.mkdir(parents=True, exist_ok=True)
    source, artifact = directory / "unrolled.py", directory / "artifact"
    log = directory / "compile.log"
    checkpoint = directory / "fixture.gguf"
    write_checkpoint(checkpoint, inputs_for_case(torch, part, shape))
    ir.emit_module(build_graph(part, shape, checkpoint_weights=True), source)
    cli(log, "verify", source, "--expect-stage", "imported", "--expect-dialect", "high_level")
    report = cli(log, "compile", "--input", source, "--checkpoint", checkpoint, "--rdata-cache-dir", rdata_cache,
                 "--target", TARGET, "--topology", TOPOLOGY, "--codegen-backend", "triton", "--emit-executable",
                 "--dump-stages", "fuse-routed-expert-banks,lower-tir,canonicalize-packed-qkv-weights",
                 "--output", artifact)
    evidence_path = Path(report["stage_evidence"])
    stages = {stage["stage"]: evidence_path.parent / stage["checkpoint"]
              for stage in json.loads(evidence_path.read_text())["stages"]}
    fused_path = stages["routed_expert_banks_fused"]
    cli(log, "verify", fused_path, "--expect-stage", "routed_expert_banks_fused", "--expect-dialect", "high_level")
    fused = ir.load_module(fused_path)
    routed, = (node for node in fused.nodes if node.op == f"nn.routed_bank_{part}")
    assert routed.attrs["weight_encoding"] == "Q4_0"
    assert all(node.op != "nn.embedding" for node in fused.nodes)
    for stage in ("selected_tir", "canonicalized_tir"):
        cli(log, "verify", stages[stage], "--expect-stage", stage, "--expect-dialect", "semantic_tir")
    canonicalized = cli(log, "inspect", stages["canonicalized_tir"])
    assert any(point["selected"] == f"tir.routed_bank_{part}.q4_0_planar"
               for point in canonicalized["selection_points"]), canonicalized
    cli(log, "artifact", "verify", artifact)
    codegen = json.loads((artifact / "artifact.json").read_text())["codegen"]
    program, = codegen.get("kernels", (codegen,))
    if shape_name == "primary":
        assert program["grid"] == [48, 1, 1], program


def inputs_for_case(torch, part, shape):
    experts, rows, width, routes = shape
    generator = torch.Generator().manual_seed(4389)
    ids_dtype = torch.int64 if routes == PRIMARY[0][-1] else torch.int32
    ids = torch.randperm(experts, generator=generator)[:routes].to(ids_dtype).unsqueeze(0)
    value = torch.randn((1 if part == "gate_up" else routes, width), generator=generator)
    result = {"value": value, "ids": ids}
    for name in ("gate", "up") if part == "gate_up" else ("bank",):
        blocks = width // 32
        selected = torch.randint(0, 256, (routes, rows, blocks, 18), generator=generator, dtype=torch.uint8)
        # Exercise signed, independently varying half-precision block headers.
        scales = (torch.rand((routes, rows, blocks), generator=generator) - 0.5) * (1 / math.sqrt(width))
        selected[..., :2] = scales.to(torch.float16).unsqueeze(-1).view(torch.uint8)
        bank = torch.zeros((experts, rows, blocks * 18), dtype=torch.uint8)
        bank.index_copy_(0, ids[0].long(), selected.flatten(-2))
        result[name] = bank
    if part == "down":
        result["scores"] = torch.randn((1, routes), generator=generator).softmax(-1)
    return result


def load_case(directory, case, *, check):
    import torch
    import torch_npu  # Registers the NPU device.
    from flagmega.runtime import load

    shape_name, part, shape = case
    directory = directory / shape_name / part
    runtime = load(directory / "artifact", device="npu:0")
    inputs = inputs_for_case(torch, part, shape)
    result = runtime.create_outputs()
    module = ir.load_module(directory / "unrolled.py")
    parameters = module.function_map[module.entry].parameters
    sources = tuple(inputs[name].to("npu:0") for name in parameters)
    arguments = (result, *sources)
    runtime.prepare(*sources, output=result)
    error = None
    if check:
        from flagmega.evaluator import DictWeightResolver, TorchEvaluator

        expected, = TorchEvaluator(DictWeightResolver({})).run(build_graph(part, shape), inputs)
        runtime.run_into(*arguments)
        actual = result.cpu()
        error = (actual - expected).abs().max().item()
        if not math.isfinite(error) or error > MAX_ABS_ERR:
            raise AssertionError(
                f"{shape_name}/{part} max_abs_err={error}, limit={MAX_ABS_ERR}; "
                f"actual={actual.flatten()[:16].tolist()}, expected={expected.flatten()[:16].tolist()}"
            )
        print(f"{shape_name}/{part} max_abs_err={error:.9g}", flush=True)
    return runtime, arguments, error


def profile_worker(directory):
    start = perf_counter()
    import torch
    import torch_npu  # Registers the NPU device.

    graphs = [load_case(directory, ("primary", part, shape), check=False) for part, shape in zip(PARTS, PRIMARY)]
    torch.npu.synchronize()
    for _ in range(WARMUPS + ITERATIONS):
        for runtime, arguments, _ in graphs:
            runtime.run_into(*arguments)
    torch.npu.synchronize()
    print(f"worker_seconds={perf_counter() - start:.9f}", flush=True)


def profile(directory, workspace, symbols):
    directory.mkdir()
    command = ["msprof", f"--output={directory}", "--task-time=on", "--ai-core=on",
               sys.executable, str(Path(__file__).resolve()), "--worker", str(workspace)]
    start = perf_counter()
    log_path = directory / "msprof.log"
    with log_path.open("w") as log:
        print(shlex.join(command), file=log, flush=True)
        subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
    elapsed = perf_counter() - start
    worker_time = re.search(r"^worker_seconds=(\S+)$", log_path.read_text(), re.MULTILINE)
    if worker_time is None:
        raise RuntimeError(f"Profiling worker did not complete in {log_path}")
    summary, = directory.glob("PROF_*/mindstudio_profiler_output/op_summary_*.csv")
    with summary.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    timings = {part: [] for part in PARTS}
    for row in sorted(rows, key=lambda row: Decimal(row["Task Start Time(us)"].strip())):
        part = next((part for part, symbol in symbols.items() if symbol in row["Op Name"]), None)
        if part is not None:
            if int(row["Device_id"]) != int(os.environ["ASCEND_RT_VISIBLE_DEVICES"]):
                raise RuntimeError(f"Unexpected device for {part} in {summary}")
            duration = float(row["Task Duration(us)"])
            if not math.isfinite(duration) or duration <= 0:
                raise ValueError(f"Invalid duration for {part}: {duration}")
            timings[part].append(duration)
    for part, samples in timings.items():
        if len(samples) != WARMUPS + ITERATIONS:
            raise RuntimeError(f"{part}: expected {WARMUPS + ITERATIONS} device tasks, found {len(samples)} in {summary}")
    return {
        "argv": command,
        "op_summary": str(summary),
        "msprof_wall_seconds": elapsed,
        "worker_seconds": float(worker_time[1]),
        "gate_up_ms": mean(timings["gate_up"][WARMUPS:]) / 1_000,
        "down_ms": mean(timings["down"][WARMUPS:]) / 1_000,
    }


def environment():
    import torch
    import torch_npu
    import triton

    smi = subprocess.check_output(["npu-smi", "info"], text=True)
    version_match = re.search(r"\bVersion:\s*(\S+)", smi)
    return {
        "device": torch.npu.get_device_name(0),
        "triton_device": triton.runtime.driver.active.get_current_target().arch,
        "device_lease": os.environ["ASCEND_RT_VISIBLE_DEVICES"],
        "driver": version_match[1] if version_match is not None else None,
        "cann": str(Path(os.environ["ASCEND_HOME_PATH"]).resolve()),
        "flagtree": version("flagtree"),
        "torch": torch.__version__,
        "torch_npu": torch_npu.__version__,
    }


def write_json(path, document):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(document, indent=2) + "\n")
    temporary.replace(path)


def sweep(output):
    import torch
    import torch_npu  # Registers the NPU device.
    import triton
    from flagmega.runtime.backends.triton.kernels.ascend.c220.q4_0_routed import q4_0_down, q4_0_gate_up
    from flagmega.evaluator import DictWeightResolver, TorchEvaluator
    from flagmega.targets import Ascend910Target

    cores = Ascend910Target(topology=TOPOLOGY).machine.capability.vector_core_num
    evaluator = TorchEvaluator(DictWeightResolver({}))
    cases = (
        ("gate_up", q4_0_gate_up, PRIMARY[0], ((8, 16), (16, 8), (32, 4), (32, 8))),
        ("down", q4_0_down, PRIMARY[1], ((16, 8), (16, 16), (32, 8))),
    )
    measurements = []
    for part, kernel, shape, tiles in cases:
        _, rows, width, routes = shape
        source = inputs_for_case(torch, part, shape)
        expected, = evaluator.run(build_graph(part, shape), source)
        args = [value.to("npu:0") for value in source.values()]
        result = torch.empty_like(expected, device="npu:0")
        for (tile, blocks), stages in product(tiles, (1, 2)):
            gate_up = part == "gate_up"
            tasks = triton.cdiv(rows, tile) * (routes if gate_up else 1)
            grid = (min(cores, tasks),)
            constants = (rows, width, routes, tile, blocks, True, *((True,) if gate_up else ()), stages)
            kernel[grid](*args, result, *constants, num_warps=1, num_stages=1)
            error = (result.cpu() - expected).abs().max().item()
            timing = []
            if math.isfinite(error) and error <= MAX_ABS_ERR:
                for _ in range(3):
                    start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
                    start.record()
                    for _ in range(ITERATIONS):
                        kernel[grid](*args, result, *constants, num_warps=1, num_stages=1)
                    end.record()
                    end.synchronize()
                    timing.append(start.elapsed_time(end) / ITERATIONS)
            trial = {"part": part, "tile_n": tile, "blk_blocks": blocks, "num_stages": stages,
                     "max_abs_err": error if math.isfinite(error) else None, "event_ms": timing}
            print(json.dumps(trial), flush=True)
            measurements.append(trial)
    write_json(output / "sweep.json", {"environment": environment(), "trials": measurements})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--prepare-only", action="store_true", help="Compile and verify all four artifacts.")
    parser.add_argument("--workspace", type=Path, help="Reuse previously compiled artifacts.")
    parser.add_argument("--check-only", action="store_true", help="Verify parity without profiling.")
    parser.add_argument("--sweep", action="store_true", help="Measure alternate tile and stage counts with device events.")
    parser.add_argument("--output-dir", type=Path, default=os.environ.get("FLAGMEGA_JOB_DIR"))
    args = parser.parse_args()
    if args.worker is not None:
        profile_worker(args.worker)
        return
    if args.output_dir is None:
        parser.error("Set FLAGMEGA_JOB_DIR or pass --output-dir.")
    if not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").isdigit():
        parser.error("The worker needs a single Ascend device lease.")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.sweep:
        sweep(output)
        return
    start = perf_counter()
    workspace = args.workspace
    if workspace is None:
        workspace = Path(mkdtemp(prefix="routed-bank-", dir=output))
        print(f"Artifacts and logs in {workspace}", flush=True)
        with ThreadPoolExecutor(max_workers=4) as executor:
            list(executor.map(lambda case: compile_case(workspace, case), cases()))
    if args.prepare_only:
        return
    numerics = {f"{case[0]}/{case[1]}": load_case(workspace, case, check=True)[2] for case in cases()}
    if args.check_only:
        return
    provenance = environment()
    symbols = {}
    for part in PARTS:
        path = workspace / "primary" / part / "artifact" / "artifact.json"
        codegen = json.loads(path.read_text())["codegen"]
        program, = codegen.get("kernels", (codegen,))
        symbols[part] = program["entry_symbol"]
    evidence = Path(mkdtemp(prefix="routed-profile-", dir=workspace))
    commands = {f"{shape_name}/{part}": str(workspace / shape_name / part / "compile.log")
                for shape_name, part, _ in cases()}
    runs = [profile(evidence / f"run-{run}", workspace, symbols) for run in range(1, 4)]
    gate_times = [run["gate_up_ms"] for run in runs]
    gate_median = median(gate_times)
    down_times = [run["down_ms"] for run in runs]
    write_json(output / "runs.json", {
        "metric": "latency_ms", "unit": "ms", "direction": "lower", "boundary": BOUNDARY,
        "argv": [sys.executable, *sys.argv],
        "target": TARGET, "topology": TOPOLOGY, "threshold_ms": LIMIT_MS, "warmups": WARMUPS,
        "iterations": ITERATIONS, "numerics_max_abs_err": numerics, "runs": gate_times, "profiles": runs,
        "environment": provenance, "compile_logs": commands,
        "runs_ms": gate_times, "median_ms": gate_median, "down_runs_ms": down_times,
        "down_median_ms": median(down_times), "wall_seconds": perf_counter() - start,
    })
    passed = gate_median <= LIMIT_MS
    repo = Path(__file__).resolve().parents[5]
    changed = subprocess.check_output(
        ["git", "-C", str(repo), "ls-files", "--modified", "--others", "--exclude-standard"], text=True,
    ).splitlines()
    files = [path for path in changed if path.startswith(("src/flagmega/", "tests/"))
             or path == "docs/reference/stages.md"
             or path.endswith("/benchmark/kernels/" + Path(__file__).name)]
    write_json(output / "result.json", {
        "status": "succeeded" if passed else "failed", "numerics": "pass", "runs_file": "runs.json",
        "summary": f"Gate/up median {gate_median:.6f} ms (limit {LIMIT_MS} ms).",
        "artifact": str(workspace / "primary" / "gate_up" / "artifact"), "files": files,
    })
    print(f"gate/up: {gate_times} ms, median {gate_median:.6f} ms; down: {down_times} ms", flush=True)
    if not passed:
        raise SystemExit(f"Gate/up exceeds the {LIMIT_MS} ms target")


if __name__ == "__main__":
    main()
