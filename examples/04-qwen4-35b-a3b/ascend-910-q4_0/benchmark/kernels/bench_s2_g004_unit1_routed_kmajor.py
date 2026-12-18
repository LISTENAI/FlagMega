#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Check and profile batch-one routed Q4_0 expert banks on Ascend c220."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
import csv
from decimal import Decimal
from importlib.metadata import version
from itertools import product
import json
import math
import os
from pathlib import Path
import shlex
from statistics import fmean, median
import subprocess
import sys
import time
from typing import NamedTuple

import torch

from flagmega import ir
from flagmega.targets import Ascend910Target


TARGET = "ascend-910"
TOPOLOGY = "ascend-910c-24aic"
DEVICE = "npu:0"
CORES = Ascend910Target(topology=TOPOLOGY).machine.capability.vector_core_num
SHAPES = {"gate_up": (256, 512, 2048, 8), "down": (256, 2048, 512, 8)}

TOLERANCE = 5e-4
SEED = 4389
NUMERICAL_CASES = 5
SCENARIOS = 8
BOUNDARY = "sum of msprof AIV task durations per routed invocation in a batch-one NPUGraph replay"
WALL_BOUNDARY = "unprofiled host wall time per NPUGraph replay, averaged over warmed input scenarios"


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def run_logged(log, args):
    args = list(map(str, args))
    with log.open("w") as output:
        print(shlex.join(args), file=output, flush=True)
        result = subprocess.run(args, stdout=output, stderr=subprocess.STDOUT)
    if result.returncode:
        if args[:3] == [sys.executable, "-m", "flagmega"] and result.returncode == 30:
            print(log.read_text(), file=sys.stderr)
            raise SystemExit(30)
        raise RuntimeError(f"Command exited {result.returncode}. {log}\n{log.read_text()[-5000:]}")


def fixture(part, shape, scenarios=1):
    experts, rows, width, routes = shape
    generator = torch.Generator().manual_seed(SEED)
    groups = width // 32
    bank_names = ("gate", "up") if part == "gate_up" else ("bank",)
    banks = {}
    for name in bank_names:
        raw = torch.randint(0, 256, (experts, rows, groups, 18), generator=generator, dtype=torch.uint8)
        scales = (torch.rand((experts, rows, groups), generator=generator) - 0.5) / math.sqrt(width)
        raw[..., :2] = scales.to(torch.float16).unsqueeze(-1).view(torch.uint8)
        banks[name] = raw.flatten(-2)
    expert_order = torch.randperm(experts, generator=generator)
    ids = [expert_order.roll(-index * routes)[:routes].reshape(1, routes) for index in range(scenarios)]
    inputs = [
        {"value": torch.randn((1 if part == "gate_up" else routes, width), generator=generator),
         "ids": index,
         **({"scores": torch.randn((1, routes), generator=generator).softmax(-1)} if part == "down" else {})}
        for index in ids
    ]
    return banks, inputs


def planar(bank, tile_n=None, fp16_codes=False):
    experts, rows, row_bytes = bank.shape
    groups = row_bytes // 18
    raw = bank.reshape(experts, rows, groups, 18)
    codes, scales = raw[..., 2:], raw[..., :2]
    if tile_n is not None:
        codes = codes.reshape(experts, rows // tile_n, tile_n, groups, 16).permute(0, 1, 3, 4, 2)
        scales = scales.reshape(experts, rows // tile_n, tile_n, groups, 2).permute(0, 1, 3, 2, 4)
    if fp16_codes:
        codes = (codes.to(torch.float16) + 256).contiguous().view(torch.uint8)
    return torch.cat((codes.reshape(experts, -1), scales.reshape(experts, -1)), dim=1).reshape(experts, rows, -1)


def reference(part, banks, inputs):
    value = inputs["value"].double()
    selected = inputs["ids"].flatten()

    def dequantize(bank):
        _, rows, row_bytes = bank.shape
        packed = bank.index_select(0, selected).reshape(-1, rows, row_bytes // 18, 18)
        scale = packed[..., :2].contiguous().view(torch.float16).double()
        codes = packed[..., 2:].to(torch.int16)
        lanes = torch.cat(((codes & 15) - 8, (codes >> 4) - 8), dim=-1)
        return (lanes * scale).flatten(-2)

    if part == "gate_up":
        gate = dequantize(banks["gate"]) @ value[0]
        up = dequantize(banks["up"]) @ value[0]
        return torch.nn.functional.silu(gate) * up
    projected = (dequantize(banks["bank"]) @ value[:, :, None]).squeeze(-1)
    return (projected * inputs["scores"].double().reshape(-1, 1)).sum(dim=0, keepdim=True)


def max_error(actual, expected):
    error = (actual.cpu().double() - expected).abs().max().item()
    if not math.isfinite(error) or error > TOLERANCE:
        raise AssertionError(f"max_abs_err={error}, limit={TOLERANCE}")
    return error


def compile_artifact(directory, part, shape, banks, *, include_baseline=False, candidate_id=None):
    from safetensors.torch import save_file

    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = directory / "checkpoint"
    checkpoint.mkdir(exist_ok=True)
    (checkpoint / "config.json").write_text("{}\n")
    stored = {name: bank.view(torch.int32) for name, bank in banks.items()}
    save_file(stored, checkpoint / "model.safetensors")

    _, _, width, routes = shape
    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    gate_up = part == "gate_up"
    value = builder.var("value", ir.tensor_type("float32", (1 if gate_up else routes, width)), id="value")
    ids = builder.var("ids", ir.tensor_type("int64", (1, routes)), id="ids")
    operands, parameters = [value, ids], [value, ids]
    for name, bank in stored.items():
        weight = builder.weight(name, ir.tensor_type("int32", bank.shape), source="model.safetensors", key=name)
        cast = ir.get_definition("tensors.bitcast").prepare((weight,), {"dtype": "uint8"})
        operands.append(builder.call("tensors.bitcast", cast.inputs, cast.result_type, attrs=cast.attrs,
                                     effect=cast.effect))
    if not gate_up:
        scores = builder.var("scores", ir.tensor_type("float32", (1, routes)), id="scores")
        operands.append(scores)
        parameters.append(scores)
    op = f"nn.routed_bank_{part}"
    attrs = {"weight_encoding": "Q4_0", "activation_quantization": "none"}
    prepared = ir.get_definition(op).prepare(operands, attrs)
    output = builder.call(op, prepared.inputs, prepared.result_type, id=part, attrs=prepared.attrs,
                          effect=prepared.effect, metadata={"execution_mesh": ir.ExecutionMesh.dynamic().to_data(),
                                                           "kernel_program_kind": "ordinary"})
    builder.function("main", parameters, (output,))
    source = directory / "imported.py"
    ir.emit_module(builder.build(entry="main"), source)
    cli = (sys.executable, "-m", "flagmega")

    def verify(root, path, stage, dialect):
        run_logged(root / f"verify-{stage}.json",
                   (*cli, "verify", path, "--expect-stage", stage, "--expect-dialect", dialect, "--json"))

    target = ("--target", TARGET, "--topology", TOPOLOGY, "--placement", "x=1/b", "--codegen-backend", "triton")
    verify(directory, source, "imported", "high_level")
    proposals = directory / "proposals"
    run_logged(directory / "propose.log", (*cli, "compile", "--input", source, *target,
               "--stop-after", "propose-tir", "--dump-stages", "none", "--output", proposals, "--json"))
    proposal_ir = proposals / "ir/final.py"
    verify(directory, proposal_ir, "selected_tir_variants", "high_level")

    def emit(label):
        root = directory / label
        root.mkdir()
        decisions = ()
        implementation = (f"tir.routed_bank_{part}.q4_0_planar_buffered_kmajor" if label == "baseline"
                          else candidate_id)
        if implementation:
            plan = root / "selection.json"
            run_logged(root / "select.log", (*cli, "select", proposal_ir, "--point", f"tir.{part}",
                       "--candidate", implementation, "--output", plan,
                       "--rationale", "Select the routed schedule for paired replay validation.", "--json"))
            decisions = ("--decisions", plan)
        lowered, canonicalized = root / "selected.py", root / "canonicalized.py"
        run_logged(root / "lower.log", (*cli, "stage", "lower-tir", "--input", proposal_ir,
                   *decisions, *target, "--output", lowered, "--json"))
        verify(root, lowered, "selected_tir", "semantic_tir")
        run_logged(root / "canonicalize.log", (*cli, "stage", "canonicalize-packed-qkv-weights",
                   "--input", lowered, *target, "--output", canonicalized, "--json"))
        verify(root, canonicalized, "canonicalized_tir", "semantic_tir")
        artifact = root / "artifact"
        run_logged(root / "resume.log", (*cli, "resume", "--input", canonicalized, "--checkpoint", checkpoint,
                   *target, "--no-rdata-cache", "--emit-executable", "--dump-stages", "none",
                   "--output", artifact, "--json"))
        verify(root, artifact / "ir/final.py", "bufferized_tir", "bufferized_tir")
        run_logged(root / "verify-artifact.json", (*cli, "artifact", "verify", artifact, "--json"))
        analysis = root / "analysis.json"
        run_logged(root / "analyze.log", (*cli, "analyze", "--artifact", artifact, "--output", analysis, "--json"))
        if json.loads(analysis.read_text())["findings"]:
            raise RuntimeError(f"Unexpected analyzer findings in {analysis}")
        return artifact, canonicalized

    if include_baseline:
        with ThreadPoolExecutor(max_workers=2) as workers:
            return dict(zip(("baseline", "candidate"), workers.map(emit, ("baseline", "candidate")), strict=True))
    return emit("candidate")


class Schedule(NamedTuple):
    tile_n: int
    tile_k: int
    stages: int
    k_splits: int = 1
    route_groups: int = 1
    encoding: str = "u8"

    @property
    def launches(self):
        return 1 + (self.k_splits * self.route_groups > 1)


def schedules():
    options = {"gate_up/baseline": Schedule(64, 256, 1), "down/baseline": Schedule(64, 256, 2),
               "down/g004-tile32": Schedule(32, 256, 2), "down/g004-routes": Schedule(64, 256, 2, 1, 8)}
    for part, (_, rows, width, routes) in SHAPES.items():
        tilings = ((32, 1, 1), (64, 1, 1), (128, None, 1), (256, None, 1)) if part == "gate_up" else (
            (32, 1, 1), (64, 1, 1), (64, 1, 2), (64, 1, routes), (128, None, 1),
            (128, 1, math.lcm(CORES, rows // 128) // (rows // 128)), (128, 1, routes),
            (256, 1, math.lcm(CORES, rows // 256) // (rows // 256)), (256, 1, routes))
        for tile_n, splits, groups in tilings:
            base_tasks = rows // tile_n * (routes if part == "gate_up" else groups)
            k_splits = splits or math.lcm(CORES, base_tasks) // base_tasks
            encodings = ("u8", "fast-u8", "f16")
            if part == "down":
                encodings += ("lane-u8", "lane-f16")
                if groups == routes:
                    encodings += ("hoisted-u8", "hoisted-f16", "hoisted-tiled-u8", "hoisted-tiled-f16")
            for tile_k, encoding in product((64, 128, 256, 512), encodings):
                if width // tile_k < k_splits or tile_n * tile_k > 64 * 512:
                    continue
                if tile_n * tile_k > 64 * 256 and encoding.endswith("f16"):
                    continue
                if tile_k == 64 and tile_n < 128:
                    continue
                for stages in (1, 2):
                    label = f"{part}/{tile_n}-{tile_k}-{stages}-{k_splits}k-{groups}r-{encoding}"
                    options[label] = Schedule(tile_n, tile_k, stages, k_splits, groups, encoding)
    return options


def direct_launch(schedule, label, banks, inputs, result, weight_cache):
    import triton
    from flagmega.runtime.backends.triton.kernels.ascend.c220 import q4_0_routed as routed

    part, kind = label.split("/")
    tile_n, tile_k, stages, splits, groups, encoding = schedule
    _, rows, row_bytes = next(iter(banks.values())).shape
    width, routes = row_bytes // 18 * 32, inputs["ids"].numel()
    tiles = triton.cdiv(rows, tile_n)
    grid = min(CORES, tiles * (routes if part == "gate_up" else groups) * splits)
    fp16_codes = encoding.endswith("f16")
    tiled_partials = encoding.startswith("hoisted-tiled-")
    cache_key = (part, tile_n, fp16_codes)
    if cache_key not in weight_cache:
        weight_cache[cache_key] = tuple(planar(bank, tile_n, fp16_codes).to(DEVICE) for bank in banks.values())
    args = (inputs["value"], inputs["ids"], *weight_cache[cache_key])
    if part == "down":
        args += (inputs["scores"],)
    options = {"num_warps": 1, "num_stages": stages}
    if kind == "baseline" or kind.startswith("g004-"):
        kernel = getattr(routed, f"q4_0_kmajor_{part}")
        params = (stages,) if part == "gate_up" else (stages, groups)
    elif encoding.startswith("hoisted-"):
        kernel = routed.q4_0_down_route_partials
        params = (stages, fp16_codes, grid, tiled_partials)
    else:
        kernel = getattr(routed, f"q4_0_scheduled_{part}")
        params = (stages, splits)
        if part == "down":
            params += (groups,)
        params += (fp16_codes, encoding == "fast-u8")
        if part == "down":
            params += (encoding.startswith("lane-"),)
    elements = result.numel()
    partial_count = splits * groups
    if partial_count > 1:
        partials = torch.empty((2 * partial_count if part == "gate_up" else partial_count, elements),
                               dtype=torch.float32, device=DEVICE)

        def launch():
            kernel[(grid,)](*args, partials, rows, width, routes, tile_n, tile_k, *params, **options)
            reduce_tile = max(32, triton.next_power_of_2(triton.cdiv(elements, CORES)))
            if part == "gate_up":
                reducer = routed.q4_0_gate_up_reduce_silu
            elif tiled_partials:
                reducer = routed.q4_0_reduce_down_tiles
                reduce_tile = tile_n
            else:
                reducer = routed.q4_0_reduce_down_routes
            reducer[(triton.cdiv(elements, reduce_tile),)](
                partials, result, elements, partial_count, reduce_tile, num_warps=1)
    else:
        def launch():
            kernel[(grid,)](*args, result, rows, width, routes, tile_n, tile_k, *params, **options)
    return launch


def allocate_inputs(inputs):
    return {name: value.to(DEVICE) for name, value in inputs.items()}


def capture(launch):
    launch()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        launch()
    return graph


def switch_inputs(destination, source):
    for name, value in source.items():
        destination[name].copy_(value)


def check_graph(graph, inputs, scenarios, result, expected):
    outputs, errors = [], []
    for sample, oracle in zip(scenarios, expected, strict=True):
        switch_inputs(inputs, sample)
        graph.replay()
        torch.npu.synchronize()
        actual = result.cpu()
        outputs.append(actual)
        errors.append(max_error(actual, oracle))
    return outputs, max(errors)


def environment():
    import torch_npu

    driver = subprocess.check_output(["npu-smi", "info"], text=True)
    build = version("flagtree")
    return {
        "device": DEVICE,
        "gpu": torch.npu.get_device_name(0),
        "physical_device": os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "0").split(",")[0],
        "driver": next(line.strip() for line in driver.splitlines() if "npu-smi" in line),
        "pytorch": torch.__version__,
        "torch_npu": torch_npu.__version__,
        "cann": os.environ.get("ASCEND_HOME_PATH"),
        "flagtree": build,
        "flagtree_revision": build.partition(".git")[2],
        "flagtree_build": "installed Ascend CANN 9.0.1 wheel",
        "flagmega_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    }


def artifact_launch(artifact, inputs, stack):
    from flagmega.runtime import load

    runtime = stack.enter_context(closing(load(artifact, device=DEVICE)))
    args = tuple(inputs.values())
    result = runtime.create_outputs()
    runtime.prepare(*args, output=result)

    def launch():
        runtime.run_into(result, *args)

    return launch, result


def worker(directory, labels, iterations, warmups, artifact_root, wall_only=False):
    import torch_npu  # Registers npu before allocation.

    torch.npu.set_device(DEVICE)
    env = environment()
    if env["gpu"] != "Ascend910_9382":
        raise RuntimeError(f"Expected Ascend910_9382, got {env['gpu']}")
    prepared = {}
    for part, shape in SHAPES.items():
        if any(label.startswith(f"{part}/") for label in labels):
            banks, samples = fixture(part, shape, scenarios=SCENARIOS)
            expected = [reference(part, banks, inputs) for inputs in samples[:NUMERICAL_CASES]]
            prepared[part] = banks, [allocate_inputs(sample) for sample in samples], expected

    options = schedules()
    records = {}
    outputs = {}
    with ExitStack() as stack:
        # msprof reuses model IDs after an NPUGraph is destroyed.
        live_graphs = []
        weight_cache = {}
        for label in labels:
            part, kind = label.split("/")
            banks, samples, expected = prepared[part]
            inputs = {name: value.clone() for name, value in samples[0].items()}
            if artifact_root is not None:
                artifact = artifact_root / part / kind / "artifact"
                launch, result = artifact_launch(artifact, inputs, stack)
                manifest = json.loads((artifact / "artifact.json").read_text())
                grids = [kernel["grid"][0] for kernel in manifest["codegen"]["kernels"]]
                launches = len(grids)
            else:
                result = torch.empty(expected[0].shape, device=DEVICE, dtype=torch.float32)
                launch = direct_launch(options[label], label, banks, inputs, result, weight_cache)
                launches = options[label].launches
                grids = None
            try:
                graph = capture(launch)
                outputs[label], error = check_graph(graph, inputs, samples[:NUMERICAL_CASES], result, expected)
            except Exception as exc:
                if artifact_root is not None or kind == "baseline":
                    raise
                records[label] = {"error": str(exc)}
                print(f"{label} FAILED {exc}", flush=True)
                continue
            records[label] = {"max_abs_err": error, "launches": launches}
            if grids is not None:
                records[label]["artifact_blocks"] = grids
            live_graphs.append((label, graph, launch, result, inputs, samples))
            print(f"{label} max_abs_err={error:.8g}", flush=True)

        if artifact_root is not None:
            for part in SHAPES:
                error = max(max_error(a, b) for a, b in
                            zip(outputs[f"{part}/candidate"], outputs[f"{part}/baseline"], strict=True))
                records[f"{part}/candidate"]["baseline_max_abs_err"] = error

        if wall_only:
            elapsed = {label: [] for label, *_ in live_graphs}
            for index in range(SCENARIOS):
                ordered = live_graphs if index % 2 == 0 else live_graphs[::-1]
                for label, graph, _, _, inputs, samples in ordered:
                    switch_inputs(inputs, samples[index])
                    for _ in range(warmups):
                        graph.replay()
                    torch.npu.synchronize()
                    start = time.perf_counter_ns()
                    for _ in range(iterations):
                        graph.replay()
                    torch.npu.synchronize()
                    elapsed[label].append((time.perf_counter_ns() - start) / (iterations * 1e6))
            for label, values in elapsed.items():
                records[label]["wall_ms"] = fmean(values)
                records[label]["wall_samples_ms"] = values
        else:
            for iteration in range(warmups + iterations):
                for _, graph, _, _, inputs, samples in live_graphs:
                    switch_inputs(inputs, samples[iteration % len(samples)])
                    graph.replay()
            torch.npu.synchronize()
        filename = "wall.json" if wall_only else "worker.json"
        write_json(directory / filename, {"environment": env, "schedules": records})


def profile(directory, labels, iterations, warmups, artifact_root=None):
    directory.mkdir(parents=True, exist_ok=False)
    argv = ["msprof", f"--output={directory}", "--task-time=on", "--ai-core=on",
            sys.executable, str(Path(__file__).resolve()), "--worker", directory,
            "--iterations", iterations, "--warmups", warmups, "--labels", *labels]
    if artifact_root is not None:
        argv += ["--artifact-root", artifact_root]
    run_logged(directory / "msprof.log", argv)
    worker_data = json.loads((directory / "worker.json").read_text())
    records, env = worker_data["schedules"], worker_data["environment"]
    (summary,) = directory.glob("PROF_*/mindstudio_profiler_output/op_summary_*.csv")
    with summary.open(newline="", encoding="utf-8-sig") as stream:
        rows = sorted(csv.DictReader(stream), key=lambda row: Decimal(row["Task Start Time(us)"]))
    profiles = {}
    for row in rows:
        if row["Model ID"] != "4294967295":
            if row["Task Type"] != "AI_VECTOR_CORE" or row["Device_id"] != env["physical_device"]:
                raise RuntimeError(f"Unexpected task type or device in {summary}")
            profiles.setdefault((row["Device_id"], row["Model ID"]), []).append(row)
    valid = [label for label in labels if "max_abs_err" in records[label]]
    for label, tasks in zip(valid, profiles.values(), strict=True):
        launches = records[label]["launches"]
        count = NUMERICAL_CASES + warmups + iterations
        names = [task["Op Name"] for task in tasks[:launches]]
        grids = [int(task["Block Num"]) for task in tasks[:launches]]
        if ([task["Op Name"] for task in tasks] != names * count
                or [int(task["Block Num"]) for task in tasks] != grids * count
                or grids != records[label].get("artifact_blocks", grids)):
            raise RuntimeError(f"Unexpected graph task sequence or grid for {label} in {summary}")
        durations = [float(task["Task Duration(us)"]) for task in tasks[launches * (NUMERICAL_CASES + warmups):]]
        if not all(math.isfinite(value) and value > 0 for value in durations):
            raise RuntimeError(f"Invalid device task duration in {summary}")
        records[label]["device_ms"] = fmean(
            math.fsum(durations[index:index + launches]) for index in range(0, len(durations), launches)
        ) / 1000
        records[label]["task_names"] = names
        records[label]["task_blocks"] = grids
        records[label]["task_device_ms"] = [fmean(durations[index::launches]) / 1000
                                            for index in range(launches)]
    wall_argv = [*argv[4:argv.index("--labels")], "--wall-only", "--labels", *valid]
    if artifact_root is not None:
        wall_argv.extend(("--artifact-root", artifact_root))
    run_logged(directory / "wall.log", wall_argv)
    wall = json.loads((directory / "wall.json").read_text())["schedules"]
    for label in valid:
        records[label]["wall_ms"] = wall[label]["wall_ms"]
        records[label]["wall_samples_ms"] = wall[label]["wall_samples_ms"]
    return {"argv": [str(value) for value in argv], "wall_argv": [str(value) for value in wall_argv],
            "op_summary": str(summary), **worker_data}


def paired(output, iterations, warmups):
    artifact_root = output / "artifacts"
    labels = [f"{part}/{label}" for part in SHAPES for label in ("baseline", "candidate")]

    def build(case):
        part, shape = case
        banks, _ = fixture(part, shape)
        paths = compile_artifact(artifact_root / part, part, shape, banks, include_baseline=True)
        return {f"{part}/{label}": str(path) for label, (path, _) in paths.items()}

    artifacts = {}
    with ThreadPoolExecutor(max_workers=2) as workers:
        for builds in workers.map(build, SHAPES.items()):
            artifacts.update(builds)

    profiles = []
    for index in range(3):
        order = labels if index % 2 == 0 else labels[::-1]
        profiles.append(profile(output / f"pair-{index + 1}", order, iterations, warmups, artifact_root))

    def values(part, label, metric):
        return [run["schedules"][f"{part}/{label}"][metric] for run in profiles]

    def total(label, metric):
        return [math.fsum(pair) for pair in zip(*(values(part, label, metric) for part in SHAPES), strict=True)]

    runs_ms = total("candidate", "device_ms")
    write_json(output / "runs.json", {
        "runs": runs_ms, "runs_ms": runs_ms, "baseline_runs_ms": total("baseline", "device_ms"), "unit": "ms",
        "wall_runs_ms": total("candidate", "wall_ms"), "baseline_wall_runs_ms": total("baseline", "wall_ms"),
        "operators": {part: {label: {metric: values(part, label, metric) for metric in ("device_ms", "wall_ms")}
                             for label in ("baseline", "candidate")} for part in SHAPES},
        "profiles": profiles, "environment": profiles[0]["environment"],
        "target": TARGET, "topology": TOPOLOGY, "artifacts": artifacts,
        "boundary": BOUNDARY, "wall_boundary": WALL_BOUNDARY,
        "weight_source": "deterministic synthetic Q4_0 checkpoint per operator",
        "seed": SEED, "iterations": iterations, "warmups": warmups,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--wall-only", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--labels", nargs="+")
    parser.add_argument("--paired", action="store_true", help="Compile and profile three paired artifact runs")
    parser.add_argument("--artifact-root", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--iterations", type=int, default=40)
    parser.add_argument("--warmups", type=int, default=8)
    parser.add_argument("--repeat", type=int, default=1, help="Sweep runs with alternating profile order")
    args = parser.parse_args()
    if args.iterations < 1 or args.warmups < 0 or args.repeat < 1:
        parser.error("Require positive iterations and repeat count and nonnegative warmups")
    if args.worker:
        worker(args.worker, args.labels, args.iterations, args.warmups, args.artifact_root, args.wall_only)
    elif args.output:
        output = args.output.resolve()
        output.mkdir(parents=True, exist_ok=True)
        if args.paired:
            paired(output, args.iterations, args.warmups)
        else:
            labels = args.labels or list(schedules())
            if args.repeat == 1:
                data = profile(output / "sweep", labels, args.iterations, args.warmups)
            else:
                profiles = [profile(output / f"sweep-{index + 1}", labels if index % 2 == 0 else labels[::-1],
                                    args.iterations, args.warmups) for index in range(args.repeat)]
                measurements = {label: [run["schedules"][label].get("device_ms") for run in profiles]
                                for label in labels}
                data = {"profiles": profiles, "medians_ms": {
                    label: median(samples) for label, samples in measurements.items() if None not in samples
                }}
            write_json(output / "sweep.json", data)
    else:
        parser.error("An output directory is required")


if __name__ == "__main__":
    main()
