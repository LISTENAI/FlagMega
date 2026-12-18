#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compile and profile a batch-one Ascend grouped-stream Q4_0 prologue."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import replace
from decimal import Decimal
from hashlib import sha256
from importlib.metadata import distribution
import json
import math
import os
from pathlib import Path
import shlex
from shutil import copyfile
from statistics import median
import subprocess
import sys
from tempfile import mkdtemp

TARGET = "ascend-910"
DEVICE = "npu:0"
COUNT, WIDTH, RANK = 4, 2048, 256
PACKED = COUNT * WIDTH
MAX_ERROR = 5e-4
WARMUPS, ITERATIONS = 64, 200
SCRIPT = Path(__file__).resolve()


def build_graph(*, residual=False, injection=True, cofusion=None, callee=False):
    from flagmega import ir
    from flagmega.importer.models.qwen4_moe.decoder import hyper_mix_primitives

    class HcPrologue(ir.Module):
        def forward(self):
            packed = ir.tensor_type("float32", (1, PACKED))
            streams = self.input("streams", packed, id="streams")
            parameters = (streams,)
            if residual:
                delta = self.input("residual", packed, id="residual")
                parameters += (delta,)
                streams = ir.F.math.add(streams, delta, name="updated")

            def weight(name, dtype, shape, metadata=None):
                source = self.weight(name, ir.tensor_type(dtype, shape), id=name, source="weights.gguf",
                                     key=name, metadata=metadata)
                if not callee:
                    return source, source
                formal = self.builder.var(f"layer_{name}", source.type, id=f"layer_{name}", metadata=metadata)
                return formal, source

            rows = RANK + (COUNT if injection else 0)
            affine, affine_source = weight("affine", "bfloat16", (PACKED,))
            down, down_source = weight("down_weight", "uint8", (rows, PACKED // 32 * 18), {"gguf_encoding": "Q4_0"})
            up, up_source = weight("up_weight", "uint8", (PACKED, RANK // 32 * 18), {"gguf_encoding": "Q4_0"})
            mixed, gates = hyper_mix_primitives(
                streams, affine, down, up, None, hc_count=COUNT, epsilon=1e-6, stream_scale=0.25,
                mix_product_cast_dtype="float32", collapsed_dtype="float32", injection_scale=2,
                name="hc", down_rows=RANK if injection else None,
            )
            outputs = (mixed, gates) if injection else (mixed,)
            outputs = (*outputs, streams) if residual else outputs
            if not callee:
                self.function("main", parameters, outputs)
                return
            self.function("layer", (*parameters, affine, down, up), outputs, attrs={"reusable": True})
            actuals = tuple(self.input(f"main_{arg.id}", arg.type, id=f"main_{arg.id}") for arg in parameters)
            output_type = ir.TupleType(tuple(node.type for node in outputs)) if len(outputs) > 1 else outputs[0].type
            call = ir.F.builtin.call(*actuals, affine_source, down_source, up_source, callee="layer",
                                     result_type=output_type, name="invoke_layer")
            self.function("main", actuals, (call,))

    module = HcPrologue(dialect="high_level", stage="decomposed", entry="main").build()
    metadata = {"execution_mesh": ir.ExecutionMesh.dynamic().to_data(), "kernel_program_kind": "ordinary"}
    node = module.node_map[module.function_map["layer" if callee else "main"].outputs[0]]
    options = {} if cofusion is None else {"hc_prologue_cofusion": cofusion}
    return replace(module, metadata={**module.metadata, **options},
                   nodes=tuple(replace(n, metadata={**n.metadata, **metadata}) if n.id == node.id else n
                               for n in module.nodes))


def fixture(*, injection=True):
    import torch

    gen = torch.Generator().manual_seed(5702)

    def quantized(n, k):
        blocks = torch.randint(0, 256, (n, k // 32, 18), dtype=torch.uint8, generator=gen)
        scales = (torch.randn((n, k // 32, 1), generator=gen) * (0.2 / math.sqrt(k))).half()
        blocks[..., :2] = scales.view(torch.uint8)
        return blocks.flatten(1)

    weights = {
        "affine": (torch.randn((PACKED,), generator=gen) * 0.2).bfloat16(),
        "down_weight": quantized(RANK + (COUNT if injection else 0), PACKED),
        "up_weight": quantized(PACKED, RANK),
    }
    streams = torch.randn((1, PACKED), generator=gen)
    return weights, streams


def write_checkpoint(checkpoint, weights):
    import gguf
    import torch

    # Only the container metadata is used because the CLI receives editable IR.
    arch = "dflash"
    writer = gguf.GGUFWriter(checkpoint, arch)
    try:
        for key, value in (("embedding_length", WIDTH), ("feed_forward_length", RANK), ("block_count", 1),
                           ("attention.head_count", 1), ("attention.head_count_kv", 1),
                           ("attention.key_length", WIDTH)):
            writer.add_uint32(f"{arch}.{key}", value)
        writer.add_array(f"{arch}.target_layers", [0])
        for name, tensor in weights.items():
            if tensor.dtype == torch.bfloat16:
                writer.add_tensor(name, tensor.view(torch.uint8).numpy(),
                                  raw_dtype=gguf.GGMLQuantizationType.BF16)
            else:
                writer.add_tensor(name, tensor.numpy(), raw_dtype=gguf.GGMLQuantizationType.Q4_0)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
    finally:
        writer.close()


def command(args, log):
    argv = list(map(str, args))
    print(shlex.join(argv), flush=True)
    with log.open("w") as output:
        completed = subprocess.run(argv, stdout=output, stderr=subprocess.STDOUT)
    if completed.returncode:
        print(log.read_text(), file=sys.stderr)
        raise SystemExit(completed.returncode)


def cli(log, *args):
    command([sys.executable, "-m", "flagmega", *args, "--json"], log)
    return json.loads(next(line for line in reversed(log.read_text().splitlines()) if line.startswith("{")))


def verify_ir(log, source, stage, dialect):
    cli(log, "verify", source, "--expect-stage", stage, "--expect-dialect", dialect)


def compile_prologue(directory, *, all_stages=False, **graph_options):
    from flagmega import ir

    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = directory / "weights.gguf"
    weights, _ = fixture(injection=graph_options.get("injection", True))
    write_checkpoint(checkpoint, weights)
    source = ir.emit_module(build_graph(**graph_options), directory / "source.py")
    verify_ir(directory / "verify-source.json", source, "decomposed", "high_level")
    artifact = directory / "artifact"
    compiled = cli(directory / "compile.json", "resume", "--input", source, "--target", TARGET,
                   "--checkpoint", checkpoint, "--emit-executable", "--output", artifact,
                   "--dump-stages", "all" if all_stages else "hc_pre_formed")
    evidence = Path(compiled["stage_evidence"])
    stages = json.loads(evidence.read_text())["stages"]
    formed_stage, = (stage for stage in stages if stage["stage"] == "hc_pre_formed")
    formed = directory / "formed.py"
    copyfile(evidence.parent / formed_stage["checkpoint"], formed)
    with ThreadPoolExecutor(max_workers=8 if all_stages else 3) as pool:
        checks = [pool.submit(verify_ir, directory / f"verify-stage-{index:02d}-{stage['stage']}.json",
                              evidence.parent / stage["checkpoint"], stage["stage"], stage["dialect"])
                  for index, stage in enumerate(stages)]
        checks.append(pool.submit(verify_ir, directory / "verify-final.json", artifact / "ir/final.py",
                                  "bufferized_tir", "bufferized_tir"))
        checks.append(pool.submit(cli, directory / "verify-artifact.json", "artifact", "verify", artifact))
        for check in checks:
            check.result()
    analysis = cli(directory / "analyze.json", "analyze", "--artifact", artifact, "--pack", "kernel-v1")
    findings = analysis["analysis"]["findings"]
    assert not findings, findings
    return artifact


def manifest(artifact):
    return json.loads((artifact / "artifact.json").read_text())


def capture(artifact, streams, residual=None, *, injection=True):
    widths = (WIDTH, COUNT) if injection else (WIDTH,)
    if residual is not None:
        widths += (PACKED,)
    inputs = (streams,) if residual is None else (streams, residual)
    return capture_bindings(artifact, inputs, widths)


def capture_bindings(artifact, inputs, widths):
    import torch
    import torch_npu  # noqa: F401

    from flagmega.runtime import GeneratedTirSingleTensorModule, load

    runtime = load(artifact, device=DEVICE)
    outputs = tuple(torch.empty((1, width), device=DEVICE) for width in widths)
    inputs = tuple(value.to(DEVICE) for value in inputs)
    bindings = (*inputs, *outputs)
    single = isinstance(runtime, GeneratedTirSingleTensorModule)
    run_args = (*outputs, *inputs) if single else bindings
    try:
        runtime.prepare(*(inputs if single else bindings))
        runtime.run_into(*run_args)
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            runtime.run_into(*run_args)
        graph.replay()
        torch.npu.synchronize()
    except BaseException:
        runtime.close()
        raise
    return runtime, graph, outputs, bindings


def reference(weights, streams, residual=None):
    import torch
    from flagmega.ir.formats.quantized import decode_native_rows

    updated = streams if residual is None else streams + residual
    grouped = updated.reshape(1, COUNT, WIDTH)
    norm = grouped * (grouped.square().mean(-1, keepdim=True) + 1e-6).rsqrt()
    norm = norm * (weights["affine"].float().reshape(1, COUNT, WIDTH) + 1.0)
    down = norm.flatten(1) @ decode_native_rows(weights["down_weight"], "Q4_0").T
    head = torch.nn.functional.silu(down[:, :RANK] * 0.25)
    up = head @ decode_native_rows(weights["up_weight"], "Q4_0").T
    mixed = (norm * up.reshape_as(norm).sigmoid()).sum(1) * 0.25
    outputs = (mixed,)
    if down.shape[1] > RANK:
        outputs += (2.0 * (down[:, RANK:] * 0.25).sigmoid(),)
    return outputs if residual is None else (*outputs, updated)


def parity(artifacts, streams, expected, residual=None, *, injection=True):
    import torch

    all_outputs = []
    for artifact in artifacts:
        runtime, graph, outputs, bindings = capture(artifact, streams, residual, injection=injection)
        try:
            for _ in range(3):
                graph.replay()
                torch.npu.synchronize()
                for actual, ref in zip(outputs, expected, strict=True):
                    torch.testing.assert_close(actual.cpu(), ref, atol=MAX_ERROR, rtol=0)
            all_outputs.append(tuple(value.cpu() for value in outputs))
        finally:
            graph.reset()
            runtime.close()
            del bindings
    for actual, baseline in zip(all_outputs[-1], all_outputs[0], strict=True):
        torch.testing.assert_close(actual, baseline, atol=MAX_ERROR, rtol=0)
    return {
        "reference_max_abs_err": max((actual - ref).abs().max().item()
                                     for outputs in all_outputs for actual, ref in zip(outputs, expected, strict=True)),
        "baseline_max_abs_err": max((actual - baseline).abs().max().item()
                                    for actual, baseline in zip(all_outputs[-1], all_outputs[0], strict=True)),
    }


def profile_worker(artifacts):
    import torch
    import torch_npu  # noqa: F401

    torch.set_num_threads(1)
    inputs = (fixture()[1],)
    widths = (WIDTH, COUNT)
    captures = []
    replays = []
    try:
        for artifact in artifacts:
            bound = capture_bindings(artifact, inputs, widths)
            captures.append(bound)
            graph = bound[1]
            for _ in range(WARMUPS):
                graph.replay()
            torch.npu.synchronize()
            start = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            start.record()
            for _ in range(ITERATIONS):
                graph.replay()
            end.record()
            end.synchronize()
            replays.append(start.elapsed_time(end) / ITERATIONS)
    finally:
        for runtime, graph, _, _ in captures:
            graph.reset()
            if runtime is not None:
                runtime.close()
    print(json.dumps({"replay_ms": replays}), flush=True)


def read_profile(directory, artifacts, replays, labels):
    summaries = sorted(directory.glob("PROF_*/mindstudio_profiler_output/op_summary_*.csv"))
    layouts = [[kernel["entry_symbol"] for kernel in manifest(artifact)["codegen"]["kernels"]]
               for artifact in artifacts]
    expected_symbols = set().union(*map(set, layouts))
    tasks = []
    for summary in summaries:
        with summary.open(newline="", encoding="utf-8-sig") as stream:
            tasks.extend(row for row in csv.DictReader(stream) if row["Op Name"] in expected_symbols)
    tasks.sort(key=lambda row: Decimal(row["Task Start Time(us)"].strip()))
    physical_device = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").split(",", 1)[0]
    if physical_device and {row["Device_id"].strip() for row in tasks} != {physical_device}:
        raise RuntimeError(f"Unexpected device in {directory}")
    results = {}
    consumed = 0
    for key, layout, elapsed in zip(labels, layouts, replays, strict=True):
        launches = len(layout)
        count = (2 + WARMUPS + ITERATIONS) * launches
        window = tasks[consumed:consumed + count]
        if [task["Op Name"] for task in window] != layout * (2 + WARMUPS + ITERATIONS):
            raise RuntimeError(f"Unexpected {key} device-task sequence in {directory}")
        measured = window[-ITERATIONS * launches:]
        durations = [float(task["Task Duration(us)"]) for task in measured]
        if not all(math.isfinite(value) and value > 0 for value in [*durations, elapsed]):
            raise RuntimeError(f"Invalid device timing in {directory}")
        results[key] = {
            "launches": launches, "device_task_ms": math.fsum(durations) / ITERATIONS / 1000,
            "replay_ms": elapsed,
            "per_kernel_ms": {symbol: math.fsum(durations[index::launches]) / (ITERATIONS * 1000)
                              for index, symbol in enumerate(layout)},
        }
        consumed += count
    if consumed != len(tasks):
        raise RuntimeError(f"Unaccounted device tasks in {directory}")
    return {"summaries": list(map(str, summaries)), **results}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def driver_versions():
    visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "0").split(",")[0]
    topology = subprocess.check_output(["npu-smi", "info", "-m"], text=True)
    for line in topology.splitlines():
        fields = line.split()
        if len(fields) == 5 and fields[2] == visible and fields[0].isdecimal():
            card, chip = fields[:2]
            board = subprocess.check_output(["npu-smi", "info", "-t", "board", "-i", card, "-c", chip], text=True)
            return {key.strip(): value.strip() for key, _, value in
                    (field.partition(":") for field in board.splitlines())
                    if key.strip() in ("Software Version", "Firmware Version", "NPU Name")}
    raise RuntimeError(f"Unable to identify driver for Ascend logical device {visible}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--g004", type=Path, help="Two-launch baseline artifact.")
    parser.add_argument("--output", type=Path, help="Directory for builds, profiles, and runs.json.")
    parser.add_argument("--candidate", nargs=2, action="append", metavar=("LABEL", "ARTIFACT"),
                        help="Profile a prebuilt four-launch candidate. Defaults to building the current schedule.")
    parser.add_argument("--worker", type=Path, nargs="+", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        profile_worker(args.worker)
        return
    if not args.g004:
        parser.error("--g004 is required for paired profiling")

    import torch
    import torch_npu

    torch.set_num_threads(1)
    torch.npu.set_device(DEVICE)
    gpu = torch.npu.get_device_name(0)
    if gpu != "Ascend910_9382":
        raise RuntimeError(f"Expected Ascend910_9382, found {gpu}.")
    output = (args.output or Path(os.environ["FLAGMEGA_JOB_DIR"])).resolve()
    output.mkdir(parents=True, exist_ok=True)
    evidence = Path(mkdtemp(prefix="hc-prologue-", dir=output))
    artifacts = {"g004": args.g004.resolve()}
    if args.candidate:
        for label, path in args.candidate:
            if label in artifacts:
                parser.error(f"Duplicate artifact label {label!r}.")
            artifacts[label] = Path(path).resolve()
    else:
        artifacts["default"] = compile_prologue(evidence / "default")

    for label, artifact in artifacts.items():
        cli(evidence / f"{label}-verify-artifact.json", "artifact", "verify", artifact)
        launches = len(manifest(artifact)["codegen"]["kernels"])
        expected_launches = 2 if label == "g004" else 4
        if launches != expected_launches:
            raise RuntimeError(f"{label} has {launches} launches, expected {expected_launches}.")
    weights_hashes = {sha256((artifact.parent / "weights.gguf").read_bytes()).hexdigest()
                      for artifact in artifacts.values()}
    if len(weights_hashes) != 1:
        raise RuntimeError("Paired artifacts must use the same checkpoint.")
    weights, streams = fixture()
    expected = reference(weights, streams)
    errors = {}
    for label, artifact in artifacts.items():
        errors[label] = parity((artifacts["g004"], artifact), streams, expected)
        print(label, errors[label], flush=True)

    trials = []
    labels = tuple(artifacts)
    for index in range(3):
        directory = evidence / f"run-{index + 1}"
        directory.mkdir()
        shift = index * max(1, len(labels) // 3)
        order = (*labels[shift:], *labels[:shift])
        ordered_artifacts = [artifacts[label] for label in order]
        log = directory / "msprof.log"
        command(["msprof", f"--output={directory}", "--task-time=on", "--ai-core=on",
                 sys.executable, SCRIPT, "--worker", *ordered_artifacts], log)
        replays = json.loads(next(line for line in log.read_text().splitlines()
                                  if line.startswith('{"replay_ms":')))["replay_ms"]
        trials.append(read_profile(directory, ordered_artifacts, replays, order))
        print(json.dumps(trials[-1]), flush=True)

    metrics = ("device_task_ms", "replay_ms")
    medians = {label: {metric: median(trial[label][metric] for trial in trials) for metric in metrics}
               for label in labels}
    winners = [label for label in labels[1:] if all(
        medians[label][metric] < medians[other][metric]
        for other in labels if other != label for metric in metrics
    )]
    winner = winners[0] if winners else None
    flagtree = distribution("flagtree")
    write_json(output / "comparison.json", {
        "winner": winner, "medians": medians, "trials": trials, "numerics": errors,
        "target": TARGET, "gpu": gpu, "physical_device": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
        "flagtree": flagtree.version, "flagtree_install": json.loads(flagtree.read_text("direct_url.json") or "{}"),
        "torch": torch.__version__, "torch_npu": torch_npu.__version__,
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "driver": driver_versions(),
        "warmups": WARMUPS, "iterations": ITERATIONS, "checkpoint_sha256": weights_hashes.pop(),
        "boundary": "batch-one prologue NPUGraph device event elapsed time and msprof task-duration sum",
        "artifacts": {label: str(path) for label, path in artifacts.items()},
        "manifest_sha256": {label: sha256((path / "artifact.json").read_bytes()).hexdigest()
                            for label, path in artifacts.items()},
        "command": shlex.join([sys.executable, *sys.argv]),
    })
    print(json.dumps({"winner": winner, "medians": medians}, indent=2), flush=True)
    if winner:
        runs = [trial[winner]["device_task_ms"] for trial in trials]
        write_json(output / "runs.json", {
            "runs": runs, "runs_ms": runs, "baseline_runs_ms": [trial["g004"]["device_task_ms"] for trial in trials],
            "unit": "ms", "replay_runs_ms": [trial[winner]["replay_ms"] for trial in trials],
            "baseline_replay_runs_ms": [trial["g004"]["replay_ms"] for trial in trials],
            "comparison_file": "comparison.json",
        })


if __name__ == "__main__":
    main()
