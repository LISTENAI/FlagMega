# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify and profile an Ascend batch-one shared expert and residual injection."""

import argparse
from collections import defaultdict
from contextlib import ExitStack, closing
import csv
from decimal import Decimal
import json
import math
from pathlib import Path
import shlex
from statistics import median
import sys
import time

from bench_s2_unit1_qsa import command, environment, write_json


DEVICE = "npu:0"
TARGET = "ascend-910"
TOPOLOGY = "ascend-910c-24aic"
SEED = 2857
STREAMS = 4
WIDTH = 2048
HIDDEN = 512
TOLERANCE = 5e-4
NUMERICS_REPLAYS = 100
WARMUPS = 3
BOUNDARY = "sum of device task durations per batch-one shared-expert composite NPUGraph replay"
WEIGHT_FILE = "model.safetensors"


def make_workload(directory, *, n=HIDDEN, d=WIDTH, k=WIDTH, dependent=False, sibling_projection=False):
    import torch
    from safetensors.torch import save_file
    from flagmega import ir

    checkpoint = directory / "checkpoint"
    checkpoint.mkdir(parents=True, exist_ok=True)
    (checkpoint / "config.json").write_text("{}\n")
    generator = torch.Generator().manual_seed(SEED)
    tensors = {}
    hidden = n if n % 32 == 0 else 32
    for name, rows, cols in (("gate", n, k), ("up", n, k), ("down", d, hidden)):
        blocks = (rows, cols // 32)
        scales = torch.randint(-24, 25, blocks, generator=generator).half() / 4096
        codes = torch.randint(0, 256, (*blocks, 16), generator=generator, dtype=torch.uint8)
        packed = torch.cat((scales[..., None].view(torch.uint8), codes), dim=-1).flatten(-2)
        tensors[name] = torch.nn.functional.pad(packed, (0, -packed.shape[1] % 4)).view(torch.int32)
    save_file(tensors, checkpoint / WEIGHT_FILE)

    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    inputs = {name: builder.var(name, ir.tensor_type("float32", shape), id=name)
              for name, shape in input_shapes(n, d, k).items()}

    def apply(op, name, *operands, metadata=None, **attrs):
        prepared = ir.get_definition(op).prepare(operands, attrs)
        return builder.call(op, prepared.inputs, prepared.result_type, id=name, attrs=prepared.attrs,
                            effect=prepared.effect, metadata=metadata)

    def weight(name, rows, cols):
        stored = builder.weight(f"{name}_weight", ir.tensor_type("int32", tensors[name].shape),
                                source=WEIGHT_FILE, key=name)
        packed = apply("tensors.bitcast", f"{name}_bytes", stored, dtype="uint8")
        row_bytes = cols // 32 * 18
        if row_bytes % 4:
            packed = apply("tensors.slice", f"{name}_trim", packed, axes=(1,), starts=(0,), ends=(row_bytes,))
        scale = builder.call("builtin.splat_const", [], ir.tensor_type("float32", (rows, cols // 32)),
                             id=f"{name}_scale", attrs={"value": 1.0})
        return packed, scale

    activation = inputs["activation"]
    norm_policy = None
    if sibling_projection:
        norm_policy = {"kernel_num_warps": 4, "execution_mesh": ir.ExecutionMesh.fixed((1,)).to_data()}
    gate_norm = apply("nn.norm_stats", "gate_norm", activation, axis=-1, use_mean=False, metadata=norm_policy)
    if dependent:
        after = apply("nn.norm_stats", "dependent_norm", gate_norm, axis=-1, use_mean=False)
    if sibling_projection:
        projected = apply("math.matmul", "sibling_projection", inputs["norm_input"], inputs["routed_gate"],
                          transpose_b=True, round_product=True)
    up_norm = apply("nn.norm_stats", "up_norm", inputs["norm_input"], axis=-1, use_mean=False, metadata=norm_policy)
    shared = apply("nn.swiglu_block_scaled_matmul", "shared", activation, *weight("gate", n, k),
                   *weight("up", n, k), weight_encoding="Q4_0", weight_block_k=32,
                   activation_quantization="dynamic_fp8", metadata={"execution_mesh": ir.ExecutionMesh.dynamic().to_data()})
    result = apply("nn.gated_residual_inject", "inject", inputs["streams"], activation, inputs["routed_gate"],
                   inputs.get("hidden", shared), inputs["routed"], inputs["gates"], *weight("down", d, hidden),
                   down_activation_quantization="dynamic_fp8", apply_inject_scale=True, inject_offset=1)
    outputs = (gate_norm, up_norm, shared, result)
    if sibling_projection:
        outputs = (gate_norm, projected, up_norm, shared, result)
    if dependent:
        outputs = (outputs[0], after, *outputs[1:])
    builder.function("main", tuple(inputs.values()), outputs)
    return ir.emit_module(builder.build(entry="main"), directory / "imported.py"), checkpoint


def input_shapes(n, d, k):
    return {"activation": (1, k), "norm_input": (1, k),
            "streams": (1, STREAMS * d), "routed_gate": (1, k), "routed": (1, d), "gates": (1, STREAMS + 1),
            **({"hidden": (1, 32)} if n % 32 else {})}


def compile_artifact(directory, compiler, source, checkpoint, *, stage="imported"):
    directory.mkdir(parents=True, exist_ok=True)
    artifact = directory / "artifact"
    dialect = "high_level" if stage == "imported" else "semantic_tir"
    command(directory / "verify-input.json", *compiler, "verify", source,
            "--expect-stage", stage, "--expect-dialect", dialect, "--json")
    command(directory / "compile.json", *compiler, "compile", "--input", source, "--checkpoint", checkpoint,
            "--target", TARGET, "--topology", TOPOLOGY, "--placement", "x=1/b", "--no-rdata-cache",
            "--emit-executable", "--dump-stages", "none", "--output", artifact, "--json")
    command(directory / "verify-final.json", *compiler, "verify", artifact / "ir/final.py",
            "--expect-stage", "bufferized_tir", "--expect-dialect", "bufferized_tir", "--json")
    command(directory / "verify-artifact.json", *compiler, "artifact", "verify", artifact, "--json")
    return artifact


def fixture(n=HIDDEN, d=WIDTH, k=WIDTH, *, replays=NUMERICS_REPLAYS):
    import torch

    generator = torch.Generator().manual_seed(SEED + 1)
    return {name: torch.randn((replays, *shape), generator=generator) * 0.125
            for name, shape in input_shapes(n, d, k).items()}


def reference(checkpoint, data, *, dependent=False, sibling_projection=False):
    import torch
    from safetensors.torch import load_file

    weights = load_file(checkpoint / WEIGHT_FILE)

    def project(value, name):
        rows = weights[name].shape[0]
        groups = value.shape[-1] // 32
        blocks = weights[name].view(torch.uint8)[:, :groups * 18].reshape(rows, groups, 18)
        scales = blocks[..., :2].contiguous().view(torch.float16).float()
        packed = blocks[..., 2:]
        codes = torch.cat((packed & 15, packed >> 4), dim=-1).float() - 8
        return value @ (codes * scales).flatten(-2).T

    activation = data["activation"]
    gate_norm = activation.square().sum(dim=-1, keepdim=True)
    up_norm = data["norm_input"].square().sum(dim=-1, keepdim=True)
    gate = project(activation, "gate")
    shared = torch.nn.functional.silu(gate) * project(activation, "up")
    down = project(data.get("hidden", shared), "down")
    routed_scale = (data["activation"] * data["routed_gate"]).sum(dim=-1, keepdim=True).sigmoid()
    injection = (0.25 * data["gates"][..., 1:]).sigmoid() * 2
    merged = data["routed"] + down * routed_scale
    result = data["streams"] + (merged.transpose(-1, -2) * injection).transpose(-1, -2).flatten(-2)[:, None]
    outputs = gate_norm, up_norm, shared, result
    if sibling_projection:
        projected = (data["norm_input"] * data["routed_gate"]).sum(dim=-1, keepdim=True)
        outputs = gate_norm, projected, up_norm, shared, result
    return (outputs[0], gate_norm.square(), *outputs[1:]) if dependent else outputs


def prepare(artifact, data, stack):
    import torch
    from flagmega.runtime import load

    runtime = stack.enter_context(closing(load(artifact, device=DEVICE)))
    tensors = {name: values[0].to(DEVICE) for name, values in data.items()}
    outputs = []
    args = []
    for spec in runtime.external_arguments:
        if spec["role"] == "result":
            output = torch.empty(runtime.buffer_plan.buffer_map[spec["buffer"]].shape, dtype=torch.float32, device=DEVICE)
            outputs.append(output)
            args.append(output)
        else:
            args.append(tensors[spec["value"]])

    def step():
        runtime.run_into(*args)

    runtime.prepare(*args)
    step()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        step()
    return graph, tensors, outputs


def check(artifacts, checkpoint, data, *, dependent=False, sibling_projection=False):
    import torch

    expected = [value.to(DEVICE) for value in reference(
        checkpoint, data, dependent=dependent, sibling_projection=sibling_projection)]
    inputs = {name: value.to(DEVICE) for name, value in data.items()}
    replays = len(expected[0])
    maxima = dict.fromkeys((*artifacts, *(("candidate_vs_baseline",) if len(artifacts) == 2 else ())), 0.0)
    with ExitStack() as stack:
        graphs = {label: prepare(path, data, stack) for label, path in artifacts.items()}
        for i in range(replays):
            for graph, tensors, outputs in graphs.values():
                for name, value in tensors.items():
                    value.copy_(inputs[name][i])
                for output in outputs:
                    output.fill_(float("nan"))
                graph.replay()
            errors = {label: [torch.amax(torch.abs(value[i] - actual))
                              for value, actual in zip(expected, outputs, strict=True)]
                      for label, (_, _, outputs) in graphs.items()}
            if len(graphs) == 2:
                errors["candidate_vs_baseline"] = [
                    torch.amax(torch.abs(a - b)) for a, b in
                    zip(graphs["baseline"][2], graphs["candidate"][2], strict=True)]
            for label, values in errors.items():
                error = torch.stack(values).amax().item()
                if not math.isfinite(error) or error > TOLERANCE:
                    raise RuntimeError(f"{label} replay {i} max_abs_err={error} exceeds {TOLERANCE}")
                maxima[label] = max(maxima[label], error)
    return {"replays": replays, "max_abs_err": maxima, "threshold": TOLERANCE}


def schedules(artifacts):
    return {
        label: [entry["entry_symbol"] for entry in
                json.loads((artifact / "artifact.json").read_text())["codegen"]["kernels"]]
        for label, artifact in artifacts.items()
    }


def time_replays(artifacts, data, iterations):
    import torch

    result = {}
    with ExitStack() as stack:
        graphs = {label: prepare(path, data, stack)[0] for label, path in artifacts.items()}
        for label, graph in graphs.items():
            for _ in range(WARMUPS):
                graph.replay()
            torch.npu.synchronize()
            start = time.perf_counter_ns()
            for _ in range(iterations):
                graph.replay()
            torch.npu.synchronize()
            result[label] = (time.perf_counter_ns() - start) / (iterations * 1e6)
    return result


def read_profile(directory, artifacts, iterations):
    (csv_path,) = directory.glob("PROF_*/mindstudio_profiler_output/op_summary_*.csv")
    expected = schedules(artifacts)
    models = defaultdict(list)
    with csv_path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if row["Model ID"] != "4294967295":
                models[row["Device_id"], row["Model ID"]].append(row)
    if len(models) != len(expected) or len({device for device, _ in models}) != 1:
        raise RuntimeError(f"Incomplete graph coverage in {csv_path}")
    results = {}
    for rows in models.values():
        rows.sort(key=lambda row: Decimal(row["Task Start Time(us)"]))
        task_names = [row["Op Name"] for row in rows]
        (label,) = (label for label, names in expected.items() if task_names == names * (iterations + WARMUPS))
        count = len(expected[label])
        durations = [float(row["Task Duration(us)"]) for row in rows[count * WARMUPS:]]
        if not all(math.isfinite(value) and value > 0 for value in durations):
            raise RuntimeError(f"Invalid device task duration in {csv_path}")
        task_types = {row["Task Type"] for row in rows}
        if task_types != {"AI_VECTOR_CORE"}:
            raise RuntimeError(f"Expected pure AIV execution in {csv_path}, got {sorted(task_types)}.")
        results[label] = {
            "device_ms": math.fsum(durations) / (1000 * iterations),
            "launches": count,
            "task_types": sorted(task_types),
            "per_kernel_ms": {
                name: math.fsum(durations[index::count]) / (1000 * iterations)
                for index, name in enumerate(expected[label])
            },
        }
    return results, str(csv_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--baseline-compiler", help="FlagMega executable with the matrix and ungrouped schedules")
    parser.add_argument("--candidate-compiler", help="FlagMega executable for the candidate")
    parser.add_argument("--baseline-artifact", type=Path, help="Precompiled matrix baseline for this workload")
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--worker", nargs="+", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.iterations < 1 or (not args.worker and args.work_dir is None):
        parser.error("Specify a work directory and a positive iteration count.")
    if not args.worker and (args.baseline_compiler is None) == (args.baseline_artifact is None):
        parser.error("Specify exactly one of --baseline-compiler and --baseline-artifact.")
    if not args.worker and not args.build_only and not args.candidate_compiler:
        parser.error("Specify the candidate compiler for paired measurements.")

    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device(0)
    device = torch.npu.get_device_properties(0)
    if device.name != "Ascend910_9382":
        raise RuntimeError(f"Expected Ascend910_9382 on {DEVICE}, got {device.name}.")
    if args.worker:
        artifacts = dict(zip(("baseline", "candidate")[:len(args.worker)], args.worker, strict=True))
        time_replays(artifacts, fixture(), args.iterations)
        return

    directory = args.work_dir.resolve()
    source, checkpoint = make_workload(directory, sibling_projection=True)
    artifacts = {}
    if args.baseline_artifact:
        baseline = args.baseline_artifact.resolve()
        command(directory / "verify-baseline.json", "flagmega", "artifact", "verify", baseline, "--json")
        artifacts["baseline"] = baseline
    else:
        artifacts["baseline"] = compile_artifact(
            directory / "baseline", shlex.split(args.baseline_compiler), source, checkpoint)
    if args.candidate_compiler:
        artifacts["candidate"] = compile_artifact(
            directory / "candidate", shlex.split(args.candidate_compiler), source, checkpoint)
    if args.build_only:
        return

    expected = schedules(artifacts)
    if len(expected["candidate"]) >= len(expected["baseline"]):
        raise RuntimeError("The candidate must reduce the number of launches.")
    data = fixture()
    numerics = check(artifacts, checkpoint, data, sibling_projection=True)
    write_json(directory / "numerics.json", numerics)
    del data
    runs = []
    for run in range(1, 4):
        profile = directory / f"run-{run}"
        profile.mkdir()
        wall = time_replays(artifacts, fixture(), args.iterations)
        command(profile / "msprof.log", "msprof", f"--output={profile}", "--task-time=on", "--ai-core=on",
                sys.executable, Path(__file__).resolve(), "--iterations", args.iterations, "--worker",
                *artifacts.values())
        results, csv_path = read_profile(profile, artifacts, args.iterations)
        runs.append({"wall_ms": wall, "profile": csv_path, "device": results,
                     "command": (profile / "msprof.command").read_text().strip()})
    write_json(directory / "runs.json", {
        "target": TARGET, "topology": TOPOLOGY, "environment": environment(), "boundary": BOUNDARY,
        "workload": {"batch": 1, "activation_width": WIDTH, "shared_hidden": HIDDEN, "streams": STREAMS,
                     "fixture_seed": SEED, "iterations": args.iterations, "warmups": WARMUPS},
        "artifacts": {label: str(path) for label, path in artifacts.items()}, "numerics": numerics, "runs": runs,
        "device_medians_ms": {label: median(run["device"][label]["device_ms"] for run in runs) for label in artifacts},
        "wall_medians_ms": {label: median(run["wall_ms"][label] for run in runs) for label in artifacts},
    })


if __name__ == "__main__":
    main()
