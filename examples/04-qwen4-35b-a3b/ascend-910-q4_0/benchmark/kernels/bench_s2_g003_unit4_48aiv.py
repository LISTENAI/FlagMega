#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare verified batch-one GDN, projection, and routed-bank NPUGraphs on Ascend.

Prepare one synthetic GGUF workload, then build an artifact from each checkout
using that same workload. Compare alternates baseline and candidate launches
over three pairs on the leased Ascend device. Each sample sums device task
times after eight warmup graph replays.
"""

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
import re
import shlex
from statistics import mean, median
import subprocess
import sys

import gguf
import torch
from safetensors.torch import load_file, save_file

from flagmega import ir
from flagmega.ir.formats.quantized import native_linear
from flagmega.ir.schemas.states.gdn import GatedDeltaNetStateConfig
from flagmega.runtime.states.gdn import create_gdn_state
from flagmega.ir.ops.nn.recurrent.gdn_recurrent_core import gated_delta_net_recurrent_core

TARGET = "ascend-910"
TOPOLOGY = "ascend-910c-24aic"
VECTOR_CORES = 48
DEVICE = "npu:0"
BOUNDARY = "sum of msprof device task durations per replay of the batch-one composite NPUGraph"
PROJECTIONS = ((8192, 2048), (2048, 4096))
SWEEP_PROJECTIONS = (*PROJECTIONS, (9216, 2048), (12288, 2048), (260, 8192), (8192, 256), (96, 96))
STATE = GatedDeltaNetStateConfig(1, 16, 32, 128, 128, 4, 2048, activation_dtype=ir.DType.FLOAT32)
GDN_ATTRS = {
    "num_key_heads": STATE.num_key_heads,
    "num_value_heads": STATE.num_value_heads,
    "key_head_dim": STATE.key_head_dim,
    "value_head_dim": STATE.value_head_dim,
    "epsilon": 1e-6,
    "qk_norm_mode": "add",
    "qk_norm_epsilon": 1e-6,
    "value_head_order": "tiled",
    "output_gate": "sigmoid",
    "round_beta": False,
    "packed_projection_q8_1": True,
    "b_weight_encoding": "Q4_0",
    "a_weight_encoding": "Q4_0",
}
ROUTED = ("gate_up", "down")
SEED = 419
WARMUPS = 8
REPLAYS = 32
TOLERANCE = 5e-4
CHECKPOINT = "weights.gguf"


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


def make_workload(directory, projections=PROJECTIONS, *, experts=256):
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
        weights[name] = tensor
        return builder.weight(name, ir.tensor_type("uint8", tensor.shape), source=CHECKPOINT, key=name)

    def project(name, op, operands, dtype, shape, **attrs):
        prepared = ir.get_definition(op).prepare(operands, attrs)
        assert prepared.result_type == ir.tensor_type(dtype, shape)
        dynamic = op.startswith("nn.routed_bank_")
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

    routes = 8
    ids = var("route_ids", torch.randperm(experts, generator=generator)[:routes].reshape(1, routes))
    attrs = {"weight_encoding": "Q4_0", "activation_quantization": "none"}
    hidden, expert_rows = 2048, 512
    value = var("gate_up_x", activation((1, hidden)))
    gate = weight("gate_w", q4_weight((experts, expert_rows), hidden, generator))
    up = weight("up_w", q4_weight((experts, expert_rows), hidden, generator))
    gate_output = project("gate_up", "nn.routed_bank_gate_up", (value, ids, gate, up),
                          "float32", (routes, expert_rows), **attrs)
    bank = weight("down_w", q4_weight((experts, hidden), expert_rows, generator))
    scores = var("route_scores", torch.softmax(torch.randn((1, routes), generator=generator), dim=-1))
    project("down", "nn.routed_bank_down", (gate_output, ids, bank, scores), "float32", (1, hidden), **attrs)

    state = create_gdn_state(STATE)
    state.recurrent.normal_(std=0.125, generator=generator)
    state_node = builder.var("state", STATE.ref_type, id="state")
    parameters.append(state_node)
    inputs.update(state_convolution=state.convolution, state_recurrent=state.recurrent)
    qkv = var("gdn_qkv", activation((1, STATE.conv_dim)))
    z = var("gdn_z", activation((1, STATE.num_value_heads * STATE.value_head_dim)))
    x = var("gdn_x", activation((1, hidden)))
    b_weight = weight("gdn_b_w", q4_weight((STATE.num_value_heads,), hidden, generator))
    a_weight = weight("gdn_a_w", q4_weight((STATE.num_value_heads,), hidden, generator))
    a_log = var("gdn_a_log", activation((STATE.num_value_heads,)))
    dt_bias = var("gdn_dt_bias", activation((STATE.num_value_heads,)))
    norm = var("gdn_norm", activation((STATE.value_head_dim,)) + 1)
    op = "nn.gdn_recurrent_core"
    prepared = ir.get_definition(op).prepare(
        (state_node, qkv, z, x, b_weight, a_weight, a_log, dt_bias, norm), GDN_ATTRS,
    )
    gdn = builder.call(op, prepared.inputs, prepared.result_type, id="gdn", attrs=prepared.attrs,
                       effect=prepared.effect)
    outputs.append(builder.call("builtin.get_item", (gdn,), ir.tensor_type("float32", (1, 4096)),
                                id="gdn_output", attrs={"index": 0}))
    output_names.append("gdn_output")

    builder.function("main", parameters, outputs)
    ir.emit_module(builder.build(entry="main"), directory / "suite.py")
    # The synthetic GGUF keeps the native packed ABI and exercises the same
    # materialized readonly path as the decode artifact on Ascend.
    writer = gguf.GGUFWriter(directory / CHECKPOINT, "qwen3")
    writer.add_embedding_length(32)
    writer.add_head_count(1)
    writer.add_block_count(1)
    writer.add_feed_forward_length(32)
    writer.add_context_length(1)
    writer.add_tensor("token_embd.weight", torch.zeros((1, 32)).numpy())
    for name, tensor in weights.items():
        writer.add_tensor(name, tensor.numpy(), raw_dtype=gguf.GGMLQuantizationType.Q4_0)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    save_file(inputs, directory / "inputs.safetensors")
    json_write(directory / "outputs.json", output_names)


def verify_boundary(cli, checkpoint, stage, dialect, log):
    run_logged([*cli, "verify", checkpoint, "--expect-stage", stage, "--expect-dialect", dialect, "--json"], log)


def verify_stage_receipt(cli, log, command, directory):
    result = next(json.loads(line) for line in log.read_text().splitlines()
                  if line.startswith(f'{{"command": "{command}"'))
    stage_manifest = Path(result["stage_evidence"])

    def verify_entry(entry):
        verify_boundary(cli, stage_manifest.parent / entry["checkpoint"], entry["stage"], entry["dialect"],
                        directory / f"verify-{entry['stage']}.log")

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(verify_entry, json.loads(stage_manifest.read_text())["stages"]))


def compile_artifact(workload, directory, *, verify_all_stages=False, selections=()):
    directory.mkdir(parents=True)
    cli = [sys.executable, "-m", "flagmega"]
    target = ["--target", TARGET, "--topology", TOPOLOGY]
    dump = ["--dump-stages", "all" if verify_all_stages else "none"]
    source, artifact = workload / "suite.py", directory / "artifact"
    verify_boundary(cli, source, "imported", "high_level", directory / "verify-input.log")
    command = "compile"
    if selections:
        from flagmega.selection import SelectionPlan, emit_plan, load_plan

        proposed, lowered = directory / "proposed", directory / "lowered.py"
        proposal_log = directory / "propose.log"
        run_logged([*cli, command, "--input", source, "--stop-after", "propose-tir", "--output", proposed,
                    *target, *dump, "--json"], proposal_log)
        checkpoint = proposed / "ir/final.py"
        verify_boundary(cli, checkpoint, "selected_tir_variants", "high_level", directory / "verify-proposed.log")
        records = []
        for point, candidate in selections:
            choice = directory / f"select-{point}.py"
            run_logged([*cli, "select", checkpoint, "--point", point, "--candidate", candidate, "--output", choice,
                        "--rationale", "Exercise an alternate launch and check output parity.",
                        "--json"], directory / f"select-{point}.log")
            selected = load_plan(choice)
            records.extend(selected.records)
        plan = emit_plan(SelectionPlan(selected.input_semantic_hash, tuple(records)), directory / "selection.py")
        run_logged([*cli, "stage", "lower-tir", "--input", checkpoint, "--decisions", plan, "--output", lowered,
                    *target, "--json"], directory / "lower.log")
        verify_boundary(cli, lowered, "selected_tir", "semantic_tir", directory / "verify-lowered.log")
        if verify_all_stages:
            verify_stage_receipt(cli, proposal_log, command, directory)
        command, source = "resume", lowered

    compile_log = directory / "compile.log"
    run_logged([*cli, command, "--input", source, "--checkpoint", workload / CHECKPOINT, *target,
                "--emit-executable", "--no-rdata-cache", "--output", artifact, *dump, "--json"], compile_log)
    if verify_all_stages:
        verify_stage_receipt(cli, compile_log, command, directory)
    verify_boundary(cli, artifact / "ir/final.py", "bufferized_tir", "bufferized_tir", directory / "verify-tir.log")
    run_logged([*cli, "artifact", "verify", artifact, "--json"], directory / "verify-artifact.log")
    return artifact


def references(workload):
    inputs = load_file(workload / "inputs.safetensors")
    weights = {tensor.name: torch.from_numpy(tensor.data.copy())
               for tensor in gguf.GGUFReader(workload / CHECKPOINT).tensors
               if tensor.tensor_type == gguf.GGMLQuantizationType.Q4_0}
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
        elif name == "gdn_output":
            state = create_gdn_state(STATE)
            state.convolution.copy_(inputs["state_convolution"])
            state.recurrent.copy_(inputs["state_recurrent"])
            expected[name], _ = gated_delta_net_recurrent_core(
                state=state, qkv=inputs["gdn_qkv"], z=inputs["gdn_z"], projection_input=inputs["gdn_x"],
                a_weight=weights["gdn_a_w"], b_weight=weights["gdn_b_w"],
                a_log=inputs["gdn_a_log"], dt_bias=inputs["gdn_dt_bias"],
                norm_weight=inputs["gdn_norm"], attrs=GDN_ATTRS,
            )
            expected["gdn_state"] = state.recurrent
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
        def argument(descriptor):
            value = descriptor["value"]
            if descriptor["role"] != "parameter":
                return next(output_iter)
            if value == "state":
                field = descriptor["buffer"].removeprefix("state.")
                value = f"state_{field}"
            return device_inputs[value]

        arguments = tuple(map(argument, runtime.external_arguments))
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
            for field in ("convolution", "recurrent"):
                name = f"state_{field}"
                device_inputs[name].copy_(inputs[name])
            graph.replay()
            torch.npu.synchronize()
            expected = references(workload)
            outputs["gdn_state"] = device_inputs["state_recurrent"]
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
    symbols = [kernel.get("entry_symbol", kernel["symbol"]) for kernel in kernels]
    rows = {symbol: [] for symbol in symbols}
    physical_device = int(os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "0").split(",")[0])
    with summary.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            match = re.search(r"\bflagmega_main_program_\d+(?:_[A-Za-z0-9_]+)?\b", row["Op Name"])
            if not match or match[0] not in rows:
                continue
            if int(row["Device_id"]) != physical_device:
                raise ValueError(f"Profiled outside the assigned NPU: {row}")
            if row["Task Type"] not in {"AI_VECTOR_CORE", "MIX_AIC", "AI_CORE"}:
                raise ValueError(f"Unexpected projection task type: {row}")
            duration = float(row["Task Duration(us)"])
            if not math.isfinite(duration) or duration <= 0:
                raise ValueError(f"Invalid device task duration: {row}")
            rows[match[0]].append((Decimal(row["Task Start Time(us)"].strip()), duration, int(row["Block Num"])))
    breakdown = {}
    for symbol, kernel in zip(symbols, kernels, strict=True):
        name, = (call for call in kernel["calls"] if call in {*names, "gdn"})
        name = "gdn_output" if name == "gdn" else name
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
        operator = breakdown.setdefault(name, {"programs": [], "grid": [0, 1, 1], "ms": 0.0})
        operator["programs"].append({"program": symbol, "grid": kernel["grid"], "profiled_blocks": blocks.pop(),
                                     "durations_us": durations})
        if kernel["grid"][0] > operator["grid"][0]:
            operator["grid"] = kernel["grid"]
        operator["ms"] += mean(durations) / 1000
    if set(breakdown) != set(names):
        raise ValueError(f"Missing profiled outputs: {set(names) - set(breakdown)}")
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
        "device": DEVICE, "lease": os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "0"),
        "driver": smi.splitlines()[1].strip(),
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
    for op in trials["candidate"][0]["by_op"]:
        baselines, candidates = ([trial["by_op"][op]["ms"] for trial in trials[name]]
                                 for name in artifacts)
        per_op[op] = {"baseline_runs_ms": baselines, "candidate_runs_ms": candidates,
                      "baseline_ms": median(baselines), "candidate_ms": median(candidates),
                      "max_abs_err": checks["candidate"][op],
                      "baseline_grid": trials["baseline"][0]["by_op"][op]["grid"],
                      "candidate_grid": trials["candidate"][0]["by_op"][op]["grid"]}
    with (workload / CHECKPOINT).open("rb") as stream:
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
    parser.add_argument("--all-projections", action="store_true")
    args = parser.parse_args()
    required = {
        "prepare": (), "build": ("output_dir",), "check": ("artifact",),
        "profile": ("output_dir", "artifact"), "worker": ("artifact",),
        "compare": ("output_dir", "baseline", "artifact"),
    }
    for option in required[args.mode]:
        if getattr(args, option) is None:
            parser.error(f"{args.mode} requires --{option.replace('_', '-')}")
    if args.mode == "prepare":
        make_workload(args.workload, projections=SWEEP_PROJECTIONS if args.all_projections else PROJECTIONS)
    elif args.mode == "build":
        compile_artifact(args.workload, args.output_dir, verify_all_stages=args.verify_all_stages)
    elif args.mode == "compare":
        report = compare(args.output_dir, args.workload, args.baseline, args.artifact)
        print(json.dumps({key: report[key] for key in ("runs_ms", "baseline_runs_ms", "per_op_ab")}), flush=True)
    elif args.mode == "profile":
        print(json.dumps(profile(args.output_dir, args.workload, args.artifact)), flush=True)
    else:
        print(json.dumps(graph_worker(args.workload, args.artifact, check=args.mode == "check")), flush=True)


if __name__ == "__main__":
    main()
