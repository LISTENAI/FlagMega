#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Profile a verified Ascend projection and routed-bank NPUGraph against Stage 1."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import replace
from decimal import Decimal
from importlib.metadata import distribution
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
from statistics import mean, median
import subprocess
import sys

import torch
from safetensors.torch import load_file, save_file

from flagmega import ir
from flagmega.ir.formats.quantized import native_linear

TARGET = "ascend-910"
TOPOLOGY = "ascend-910c-24aic"
VECTOR_CORES = 48
DEVICE = "npu:0"
BOUNDARY = "sum of msprof device task durations per replay of the batch-one composite NPUGraph"
PROJECTIONS = ((8192, 2048), (2048, 4096), (260, 8192), (32, 2048))
SWEEP_PROJECTIONS = (*PROJECTIONS, (8192, 256), (512, 2048))
DENSE = (("raw_key", 128, "float32", "bfloat16", True),
         ("index_query", 512, "float32", "bfloat16", True))
ROUTED = ("gate_up", "down")
SEED = 419
WARMUPS = 8
REPLAYS = 32
TOLERANCE = 5e-4
CHECKPOINT = "weights.safetensors"


def json_write(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def run_logged(command, log):
    print(shlex.join(map(str, command)), flush=True)
    with log.open("w") as stream:
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"Command exited {result.returncode}\n{log.read_text()}")


def q4_weight(shape, k, generator):
    blocks = (*shape, k // 32)
    scales = torch.randint(3, 19, blocks, generator=generator).to(torch.float16) / 512
    codes = torch.randint(0, 256, (*blocks, 16), dtype=torch.uint8, generator=generator)
    return torch.cat((scales[..., None].view(torch.uint8), codes), dim=-1).flatten(-2)


def make_workload(directory, projections=PROJECTIONS, dense=DENSE, routed=ROUTED, *, experts=256):
    directory.mkdir(parents=True, exist_ok=True)
    generator = torch.Generator().manual_seed(SEED)
    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    parameters, outputs = [], []
    inputs, weights, output_names = {}, {}, []

    def var(name, tensor):
        inputs[name] = tensor
        node = builder.var(name, ir.tensor_type(str(tensor.dtype).removeprefix("torch."), tensor.shape), id=name)
        parameters.append(node)
        return node

    def weight(name, tensor):
        stored = tensor.view(torch.int32) if tensor.dtype == torch.uint8 else tensor
        weights[name] = stored
        node = builder.weight(name, ir.tensor_type(str(stored.dtype).removeprefix("torch."), stored.shape),
                              source=CHECKPOINT, key=name)
        if tensor.dtype != torch.uint8:
            return node
        cast = ir.get_definition("tensors.bitcast").prepare((node,), {"dtype": "uint8"})
        return builder.call("tensors.bitcast", cast.inputs, cast.result_type, attrs=cast.attrs, effect=cast.effect)

    def project(name, op, operands, dtype, shape, **attrs):
        prepared = ir.get_definition(op).prepare(operands, attrs)
        assert prepared.result_type == ir.tensor_type(dtype, shape)
        dynamic = op.startswith("nn.routed_bank_") or (op == "math.matmul" and not attrs["round_product"])
        metadata = {"execution_mesh": ir.ExecutionMesh.dynamic().to_data(),
                    "kernel_program_kind": "ordinary"} if dynamic else None
        output = builder.call(op, prepared.inputs, prepared.result_type, id=name,
                              attrs=prepared.attrs, effect=prepared.effect, metadata=metadata)
        outputs.append(output)
        output_names.append(name)
        return output

    def activation(shape, dtype="float32"):
        return (torch.randn(shape, generator=generator) / 8).to(getattr(torch, dtype))

    for n, k in projections:
        name = f"q4_{n}x{k}"
        value = var(f"{name}_x", activation((1, k)))
        bank = weight(f"{name}_w", q4_weight((n,), k, generator))
        scale = builder.call("builtin.splat_const", [], ir.tensor_type("float32", (n, k // 32)),
                             attrs={"value": 1.0})
        project(name, "math.block_scaled_matmul", (value, bank, scale), "float32", (1, n),
                weight_encoding="Q4_0", weight_block_n=1, weight_block_k=32, output_data_type="float32")

    if routed:
        routes = 8
        ids = var("route_ids", torch.randperm(experts, generator=generator)[:routes].reshape(1, routes))
        gate_output = None
        attrs = {"weight_encoding": "Q4_0", "activation_quantization": "none"}
        if "gate_up" in routed:
            n, k = 512, 2048
            value = var("gate_up_x", activation((1, k)))
            gate = weight("gate_w", q4_weight((experts, n), k, generator))
            up = weight("up_w", q4_weight((experts, n), k, generator))
            gate_output = project("gate_up", "nn.routed_bank_gate_up", (value, ids, gate, up),
                                  "float32", (routes, n), **attrs)
        if "down" in routed:
            n, k = 2048, 512
            value = gate_output if gate_output is not None else var("down_x", activation((routes, k)))
            bank = weight("down_w", q4_weight((experts, n), k, generator))
            scores = var("route_scores", torch.softmax(torch.randn((1, routes), generator=generator), dim=-1))
            project("down", "nn.routed_bank_down", (value, ids, bank, scores), "float32", (1, n), **attrs)

    for name, n, dtype, weight_dtype, rounded in dense:
        k = 2048
        value = var(f"{name}_x", activation((1, k), dtype))
        matrix = var(f"{name}_w", activation((n, k), weight_dtype))
        project(name, "math.matmul", (value, matrix), dtype, (1, n), transpose_b=True, round_product=rounded)

    builder.function("main", parameters, outputs)
    ir.emit_module(builder.build(entry="main"), directory / "suite.py")
    checkpoint = directory / "checkpoint"
    checkpoint.mkdir(exist_ok=True)
    (checkpoint / "config.json").write_text("{}\n")
    save_file(weights, checkpoint / CHECKPOINT)
    save_file(inputs, directory / "inputs.safetensors")
    json_write(directory / "outputs.json", output_names)


def compile_artifact(workload, directory, *, stage1_cover_all_rows=False, verify_all_stages=False):
    directory.mkdir(parents=True)
    cli = [sys.executable, "-m", "flagmega"]
    source, artifact = workload / "suite.py", directory / "artifact"
    if stage1_cover_all_rows:
        # Stage 1's warp GEMV writes one row per CTA. Its ordinary program
        # must request four warps for the Stage 1 task planner to tile it.
        module = ir.load_module(source)
        nodes = tuple(replace(node, metadata={**node.metadata, "kernel_num_warps": 4})
                      if node.op == "math.matmul" and node.attrs.get("round_product") else node
                      for node in module.nodes)
        source = directory / "suite.py"
        ir.emit_module(replace(module, nodes=nodes), source)
    run_logged([*cli, "verify", source, "--expect-stage", "imported", "--expect-dialect", "high_level", "--json"],
               directory / "verify-input.log")
    compile_log = directory / "compile.log"
    run_logged([*cli, "compile", "--input", source, "--checkpoint", workload / "checkpoint", "--target", TARGET,
                "--topology", TOPOLOGY, "--emit-executable", "--no-rdata-cache", "--output", artifact, "--json",
                "--dump-stages", "all" if verify_all_stages else "none"], compile_log)
    if verify_all_stages:
        result = next(json.loads(line) for line in compile_log.read_text().splitlines()
                      if line.startswith('{"command": "compile"'))
        stage_manifest = Path(result["stage_evidence"])

        def verify_boundary(entry):
            run_logged([*cli, "verify", stage_manifest.parent / entry["checkpoint"],
                        "--expect-stage", entry["stage"], "--expect-dialect", entry["dialect"], "--json"],
                       directory / f"verify-{entry['stage']}.log")

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(verify_boundary, json.loads(stage_manifest.read_text())["stages"]))
    run_logged([*cli, "verify", artifact / "ir/final.py", "--expect-stage", "bufferized_tir",
                "--expect-dialect", "bufferized_tir", "--json"], directory / "verify-tir.log")
    run_logged([*cli, "artifact", "verify", artifact, "--json"], directory / "verify-artifact.log")
    return artifact


def references(workload):
    inputs = load_file(workload / "inputs.safetensors")
    weights = {key: value.view(torch.uint8) if value.dtype == torch.int32 else value
               for key, value in load_file(workload / "checkpoint" / CHECKPOINT).items()}
    module = ir.load_module(workload / "suite.py")
    names = json.loads((workload / "outputs.json").read_text())
    expected = {}
    ids = inputs.get("route_ids")
    if ids is not None:
        ids = ids.flatten().long()
    for name in names:
        x = inputs.get(f"{name}_x")
        if name.startswith("q4_"):
            expected[name] = native_linear(x, weights[f"{name}_w"], "Q4_0")
        elif name == "gate_up":
            g, u = (native_linear(x, weights[f"{part}_w"][ids].flatten(0, 1), "Q4_0").reshape(len(ids), -1)
                    for part in ("gate", "up"))
            expected[name] = torch.nn.functional.silu(g) * u
        elif name == "down":
            x = expected["gate_up"] if x is None else x
            scores = inputs["route_scores"].flatten()
            result = torch.zeros((1, weights["down_w"].shape[1]), dtype=torch.float32)
            for route, expert in enumerate(ids):
                result += native_linear(x[route:route + 1], weights["down_w"][expert], "Q4_0") * scores[route]
            expected[name] = result
        else:
            w = inputs[f"{name}_w"]
            if module.node_map[name].attrs.get("round_product"):
                expected[name] = (x * w.to(x.dtype)).float().sum(dim=1).to(x.dtype).unsqueeze(0)
            else:
                expected[name] = (x.float() @ w.float().T).to(x.dtype)
    return expected


def graph_worker(workload, artifact, *, check):
    import torch_npu  # Registers the NPU backend.
    from flagmega.runtime import load

    inputs = load_file(workload / "inputs.safetensors")
    names = json.loads((workload / "outputs.json").read_text())
    source = ir.load_module(workload / "suite.py")
    outputs = {}
    for name in names:
        result = source.node_map[name].type
        shape = tuple(dim.fixed_value for dim in result.shape)
        outputs[name] = torch.empty(shape, dtype=getattr(torch, result.dtype.value), device=DEVICE)
    with load(artifact, device=DEVICE) as runtime:
        device_inputs = {key: value.to(DEVICE) for key, value in inputs.items()}
        output_iter = iter(outputs.values())
        arguments = tuple(device_inputs[arg["value"]] if arg["role"] == "parameter" else next(output_iter)
                          for arg in runtime.external_arguments)
        assert next(output_iter, None) is None
        runtime.prepare(*arguments)
        if check:
            runtime.run_into(*arguments)
            torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            runtime.run_into(*arguments)
        if check:
            # A NaN sentinel detects unwritten rows on graph replay.
            for output in outputs.values():
                output.fill_(float("nan"))
            graph.replay()
            torch.npu.synchronize()
            expected = references(workload)
            errors = {}
            for name, result in outputs.items():
                actual = result.cpu().float()
                error = (actual - expected[name].float()).abs().max().item()
                if not math.isfinite(error) or error > TOLERANCE:
                    raise ValueError(f"{name} max_abs_err={error}, tolerance={TOLERANCE}")
                errors[name] = error
            return errors
        for _ in range(WARMUPS + REPLAYS):
            graph.replay()
        torch.npu.synchronize()


def profile(directory, workload, artifact):
    directory.mkdir()
    command = [sys.executable, Path(__file__).resolve(), "worker", "--workload", workload, "--artifact", artifact]
    argv = ["msprof", f"--output={directory}", "--task-time=on", "--ai-core=on", *command]
    run_logged(argv, directory / "msprof.log")
    summary, = directory.glob("PROF_*/mindstudio_profiler_output/op_summary_*.csv")
    manifest = json.loads((artifact / "artifact.json").read_text())
    kernels = manifest["codegen"]["kernels"]
    names = json.loads((workload / "outputs.json").read_text())
    if len(kernels) != len(names):
        raise ValueError(f"Expected one device program for each output, got {len(kernels)} for {names}")
    symbols = [kernel.get("entry_symbol", kernel["symbol"]) for kernel in kernels]
    rows = {symbol: [] for symbol in symbols}
    with summary.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            match = re.search(r"\bflagmega_main_program_\d+(?:_[A-Za-z0-9_]+)?\b", row["Op Name"])
            if not match or match[0] not in rows:
                continue
            if int(row["Device_id"]) != int(os.environ["ASCEND_RT_VISIBLE_DEVICES"]):
                raise ValueError(f"Profiled outside the assigned NPU: {row}")
            if row["Task Type"] not in {"AI_VECTOR_CORE", "MIX_AIC", "AI_CORE"}:
                raise ValueError(f"Unexpected projection task type: {row}")
            duration = float(row["Task Duration(us)"])
            if not math.isfinite(duration) or duration <= 0:
                raise ValueError(f"Invalid device task duration: {row}")
            rows[match[0]].append((Decimal(row["Task Start Time(us)"].strip()), duration, int(row["Block Num"])))
    breakdown = {}
    for symbol, kernel in zip(symbols, kernels, strict=True):
        name, = kernel["calls"]
        if name not in names:
            raise ValueError(f"Unexpected kernel call {name!r}")
        tasks = sorted(rows[symbol])
        # Some CANN versions execute the capture once as well as the explicit replays.
        if len(tasks) not in (WARMUPS + REPLAYS, WARMUPS + REPLAYS + 1):
            raise ValueError(f"{symbol}: expected {WARMUPS + REPLAYS} graph tasks, got {len(tasks)}")
        measured = tasks[-REPLAYS:]
        blocks = {task[2] for task in measured}
        expected_blocks = min(kernel["grid"][0], VECTOR_CORES)
        if blocks != {expected_blocks}:
            raise ValueError(f"{symbol}: runtime block counts {blocks}, expected {expected_blocks}")
        durations = [task[1] for task in measured]
        breakdown[name] = {"program": symbol, "grid": kernel["grid"], "profiled_blocks": blocks.pop(),
                           "durations_us": durations,
                           "ms": mean(durations) / 1000}
    return {"argv": list(map(str, argv)), "op_summary": str(summary), "by_op": breakdown,
            "ms": sum(op["ms"] for op in breakdown.values())}


def environment():
    import torch_npu

    tree = distribution("flagtree")
    wheel = tree.read_text("direct_url.json")
    smi = subprocess.check_output(["npu-smi", "info"], text=True)
    properties = torch.npu.get_device_properties(DEVICE)
    return {
        "gpu": properties.name, "vector_cores": properties.vector_core_num, "cube_cores": properties.cube_core_num,
        "lease": os.environ["ASCEND_RT_VISIBLE_DEVICES"], "driver": smi.splitlines()[1].strip(),
        "torch": torch.__version__, "torch_npu": torch_npu.__version__, "cann": "9.0.1",
        "flagtree": tree.version, "flagtree_installation": json.loads(wheel) if wheel else None,
        "flagmega_base_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    }


def compare(directory, workload, baseline, candidate):
    directory.mkdir(parents=True)
    artifacts = {"baseline": baseline, "candidate": candidate}
    checks, trials, artifact_records = {}, {}, {}
    script = Path(__file__).resolve()
    for name, artifact in artifacts.items():
        verify_log = directory / f"{name}-verify.log"
        run_logged([sys.executable, "-m", "flagmega", "artifact", "verify", artifact, "--json"], verify_log)
        manifest = (artifact / "artifact.json").read_bytes()
        artifact_records[name] = {"path": str(artifact), "sha256": hashlib.sha256(manifest).hexdigest(),
                                  "verification": str(verify_log)}
        log = directory / f"{name}-numerics.log"
        run_logged([sys.executable, script, "check", "--workload", workload, "--artifact", artifact], log)
        checks[name] = json.loads(log.read_text().splitlines()[-1])
        trials[name] = []
    for index in range(3):
        order = tuple(artifacts) if index % 2 == 0 else tuple(reversed(artifacts))
        for name in order:
            trials[name].append(profile(directory / f"{name}-{index + 1}", workload, artifacts[name]))
    runs = [trial["ms"] for trial in trials["candidate"]]
    baseline_runs = [trial["ms"] for trial in trials["baseline"]]
    per_op = {}
    for op in checks["candidate"]:
        baselines, candidates = ([trial["by_op"][op]["ms"] for trial in trials[name]]
                                 for name in artifacts)
        per_op[op] = {"baseline_runs_ms": baselines, "candidate_runs_ms": candidates,
                      "baseline_ms": median(baselines), "candidate_ms": median(candidates),
                      "max_abs_err": checks["candidate"][op],
                      "baseline_grid": trials["baseline"][0]["by_op"][op]["grid"],
                      "candidate_grid": trials["candidate"][0]["by_op"][op]["grid"]}
    with (workload / "checkpoint" / CHECKPOINT).open("rb") as stream:
        checkpoint_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    report = {"runs": runs, "runs_ms": runs, "unit": "ms", "baseline_runs_ms": baseline_runs,
              "median_ms": median(runs), "baseline_ms": median(baseline_runs),
              "environment": environment(), "target": TARGET, "topology": TOPOLOGY,
              "boundary": BOUNDARY, "seed": SEED, "warmups": WARMUPS, "replays": REPLAYS,
              "checkpoint_sha256": checkpoint_sha256, "artifacts": artifact_records, "numerics": checks,
              "per_op_ab": per_op, "trials": trials}
    json_write(directory / "runs.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "build", "check", "profile", "worker", "compare"))
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--artifact", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--verify-all-stages", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--stage1-cover-all-rows", action="store_true")
    parser.add_argument("--all-projections", action="store_true")
    args = parser.parse_args()
    if args.mode == "prepare":
        make_workload(args.workload, projections=SWEEP_PROJECTIONS if args.all_projections else PROJECTIONS)
    elif args.mode == "build":
        compile_artifact(args.workload, args.output_dir, stage1_cover_all_rows=args.stage1_cover_all_rows,
                         verify_all_stages=args.verify_all_stages)
    elif args.mode == "compare":
        report = compare(args.output_dir, args.workload, args.baseline, args.artifact)
        print(json.dumps({key: report[key] for key in ("runs_ms", "baseline_runs_ms", "per_op_ab")}), flush=True)
    elif args.mode == "profile":
        print(json.dumps(profile(args.output_dir, args.workload, args.artifact)), flush=True)
    else:
        print(json.dumps(graph_worker(args.workload, args.artifact, check=args.mode == "check")), flush=True)


if __name__ == "__main__":
    main()
