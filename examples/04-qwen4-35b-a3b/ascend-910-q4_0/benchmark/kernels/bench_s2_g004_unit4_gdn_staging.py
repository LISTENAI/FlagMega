#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Pair Ascend c220 GDN device times and host-staged decode wall times."""

import argparse
from collections import OrderedDict
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean, median
import subprocess
import sys
from time import perf_counter_ns

import gguf
import torch
from safetensors.torch import load_file, save_file

from bench_s2_g003_unit4_48aiv import (
    CHECKPOINT, DEVICE, GDN_ATTRS, REPLAYS, STATE, TARGET, TOPOLOGY, TOLERANCE, WARMUPS,
    compile_artifact, environment, json_write, q4_weight, run_logged,
)
from flagmega import ir
from flagmega.runtime.states.gdn import create_gdn_state
from flagmega.ir.schemas.states.paged_attention import PagedAttentionStateConfig
from flagmega.ir.ops.nn.recurrent.gdn_convolution import gated_delta_net_convolution
from flagmega.ir.ops.nn.recurrent.gdn_recurrent_core import gated_delta_net_recurrent_core

SEED = 419
OUTPUTS = ("conv_output", "recurrent_output")


def make_workload(directory, *, tokens=1):
    directory.mkdir(parents=True)
    generator = torch.Generator().manual_seed(SEED)
    state = create_gdn_state(STATE)
    for tensor in (state.convolution, state.recurrent):
        tensor.normal_(std=0.125, generator=generator)
    inputs = {"state_convolution": state.convolution, "state_recurrent": state.recurrent}
    weights = {name: q4_weight((32,), 2048, generator) for name in ("b_weight", "a_weight")}
    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    state_node = builder.var("state", STATE.ref_type, id="state")
    parameters = [state_node]

    def operand(name, shape):
        tensor = torch.randn(shape, generator=generator) / 8
        if name == "norm_weight":
            tensor += 1
        inputs[name] = tensor
        node = builder.var(name, ir.tensor_type("float32", shape), id=name)
        parameters.append(node)
        return node

    def call(name, op, operands, attrs):
        prepared = ir.get_definition(op).prepare(operands, attrs)
        result = builder.call(op, prepared.inputs, prepared.result_type, id=name, attrs=prepared.attrs,
                              effect=prepared.effect)
        output = builder.call("builtin.get_item", (result,), prepared.result_type.fields[0],
                              id=f"{name}_output", attrs={"index": 0})
        return result, output

    conv, conv_out = call("conv", "nn.gdn_convolution",
                          (operand("qkv", (tokens, 8192)), state_node, operand("conv_weight", (8192, 1, 4))),
                          dict(conv_kernel_size=4, round_products=False, round_before_activation=False,
                               accumulation_order="chronological"))
    convolved_state = builder.call("builtin.get_item", (conv,), STATE.ref_type, attrs={"index": 1})
    z, x = operand("z", (tokens, 4096)), operand("projection_input", (tokens, 2048))
    b, a = (builder.weight(name, ir.tensor_type("uint8", packed.shape), source=CHECKPOINT, key=name)
            for name, packed in weights.items())
    _, recurrent_out = call("recurrent", "nn.gdn_recurrent_core",
                            (convolved_state, conv_out, z, x, b, a, operand("a_log", (32,)),
                             operand("dt_bias", (32,)), operand("norm_weight", (128,))), GDN_ATTRS)
    builder.function("main", parameters, (conv_out, recurrent_out))
    ir.emit_module(builder.build(entry="main"), directory / "suite.py")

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


def reference(workload, inputs):
    weights = {tensor.name: torch.from_numpy(tensor.data.copy())
               for tensor in gguf.GGUFReader(workload / CHECKPOINT).tensors
               if tensor.name in ("a_weight", "b_weight")}
    state = create_gdn_state(STATE)
    state.convolution.copy_(inputs["state_convolution"])
    state.recurrent.copy_(inputs["state_recurrent"])
    conv, _ = gated_delta_net_convolution(
        qkv=inputs["qkv"], state=state, conv_weight=inputs["conv_weight"], conv_kernel_size=4,
        round_products=False, round_before_activation=False, accumulation_order="chronological",
    )
    recurrent, _ = gated_delta_net_recurrent_core(
        state=state, qkv=conv, z=inputs["z"], projection_input=inputs["projection_input"],
        a_log=inputs["a_log"], dt_bias=inputs["dt_bias"], norm_weight=inputs["norm_weight"],
        **weights, attrs=GDN_ATTRS,
    )
    return dict(conv_output=conv, recurrent_output=recurrent,
                state_convolution=state.convolution, state_recurrent=state.recurrent)


def graph_worker(workload, artifact, *, check):
    import torch_npu  # Registers the device backend.
    from flagmega.runtime import load

    inputs = load_file(workload / "inputs.safetensors")
    device_inputs = {name: tensor.to(DEVICE) for name, tensor in inputs.items()}
    tokens = inputs["qkv"].shape[0]
    outputs = {name: torch.empty((tokens, width), device=DEVICE, dtype=torch.float32)
               for name, width in zip(OUTPUTS, (8192, 4096), strict=True)}
    with load(artifact, device=DEVICE) as runtime:
        def argument(descriptor):
            name = descriptor["value"]
            if descriptor["role"] != "parameter":
                return outputs[name.partition(".")[0]]
            if name == "state":
                name = "state_" + descriptor["buffer"].removeprefix("state.")
            return device_inputs[name]

        arguments = tuple(map(argument, runtime.external_arguments))
        runtime.prepare(*arguments)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            runtime.run_into(*arguments)
        if check:
            state_fields = ("state_convolution", "state_recurrent")
            for name in state_fields:
                device_inputs[name].copy_(inputs[name])
            actual = {**device_inputs, **outputs}
            reference_inputs = dict(inputs)
            max_errors = {}
            for step in range(3):
                for tensor in outputs.values():
                    tensor.fill_(float("nan"))
                graph.replay()
                torch.npu.synchronize()
                expected = reference(workload, reference_inputs)
                for name, tensor in expected.items():
                    error = (actual[name].cpu() - tensor).abs().max().item()
                    if not math.isfinite(error) or error > TOLERANCE:
                        raise ValueError(f"GDN {name} replay {step + 1} max_abs_err={error}, tolerance={TOLERANCE}")
                    max_errors[name] = max(max_errors.get(name, 0.0), error)
                reference_inputs.update((name, expected[name]) for name in state_fields)
            return max_errors
        for _ in range(WARMUPS + REPLAYS):
            graph.replay()
        torch.npu.synchronize()


def profile(directory, workload, artifact):
    directory.mkdir(parents=True)
    argv = ["msprof", f"--output={directory}", "--task-time=on", "--ai-core=on",
            sys.executable, Path(__file__).resolve(), "worker", "--workload", workload, "--artifact", artifact]
    run_logged(argv, directory / "msprof.log")
    summary, = directory.glob("PROF_*/mindstudio_profiler_output/op_summary_*.csv")
    kernels = json.loads((artifact / "artifact.json").read_text())["codegen"]["kernels"]
    fields = ("Task Duration(us)", "aic_mac_time(us)", "aic_mac_ratio", "aiv_vec_time(us)", "aiv_vec_ratio",
              "aiv_scalar_time(us)", "aiv_scalar_ratio", "aiv_mte2_time(us)", "aiv_mte2_ratio",
              "aiv_mte3_time(us)", "aiv_mte3_ratio")
    with summary.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    by_op = {"conv": [], "recurrent": []}
    replay_tasks = []
    lease = int(os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")[0])
    for kernel in kernels:
        symbol = kernel.get("entry_symbol", kernel["symbol"])
        op, = set(kernel["calls"]) & {"conv", "recurrent"}
        tasks = sorted((row for row in rows if row["Op Name"].partition(".")[0] == symbol),
                       key=lambda row: float(row["Task Start Time(us)"]))
        assert len(tasks) in (WARMUPS + REPLAYS, WARMUPS + REPLAYS + 1), (symbol, len(tasks))
        tasks = tasks[-REPLAYS:]
        assert {int(row["Device_id"]) for row in tasks} == {lease}
        assert {int(row["Block Num"]) for row in tasks} == {kernel["grid"][0]}
        assert {row["Task Type"] for row in tasks} == {"AI_VECTOR_CORE"}
        samples = {field: [float(row[field]) for row in tasks] for field in fields}
        assert all(math.isfinite(value) and value > 0 for value in samples["Task Duration(us)"])
        replay_tasks.append(tasks)
        by_op[op].append(dict(symbol=symbol, grid=kernel["grid"], durations_us=samples["Task Duration(us)"],
                              counters={field: mean(values) for field, values in samples.items()}))
    assert len(by_op["conv"]) == 1 and by_op["recurrent"]
    for replay in zip(*replay_tasks, strict=True):
        assert len({row["Stream ID"] for row in replay}) == 1
        starts = [float(row["Task Start Time(us)"]) for row in replay]
        assert all(left < right for left, right in zip(starts, starts[1:]))
    op_us = {op: sum(phase["counters"]["Task Duration(us)"] for phase in phases)
             for op, phases in by_op.items()}
    return dict(argv=list(map(str, argv)), op_summary=str(summary), by_op=by_op,
                op_us=op_us, ms=sum(op_us.values()) / 1000)


def table_fixture(directory):
    """Two shards with the decode model's 16 lookup heads and 136 bytes per row."""
    directory.mkdir(parents=True, exist_ok=True)
    heads, size, columns = 16, 257, 34
    values = torch.randint(0, 256, (heads * size, columns),
                           dtype=torch.int32, generator=torch.Generator().manual_seed(SEED))
    ends = (1799, heads * size)
    paths = tuple(directory / f"rows-{index}.bin" for index in range(len(ends)))
    header = b"table header" + bytes(20)
    for path, begin, end in zip(paths, (0, ends[0]), ends, strict=True):
        path.write_bytes(header + values[begin:end].numpy().tobytes())
    descriptor = dict(host_shape=[heads, columns], host_dtype="int32", row_bytes=columns * 4,
                      multipliers=[2**63 - 1, 3, 9], sizes=[size] * heads, offsets=list(range(0, heads * size, size)),
                      shards=[dict(source=i, offset=len(header), row_end=end) for i, end in enumerate(ends)])
    return paths, descriptor, values


def host_workload(directory):
    """Use the production state allocation and host-staging graph with a tiny bound program."""
    from flagmega.runtime.memory.host_staging import ArtifactHostLookupTable, GeneratedHostStagedDecodeModule

    paths, descriptor, values = table_fixture(directory)
    table = ArtifactHostLookupTable(paths, descriptor, eos=0, heads_per_ngram=8)
    runtime = object.__new__(GeneratedHostStagedDecodeModule)
    runtime._device = DEVICE
    runtime._io_device = torch.device(DEVICE)
    runtime._config = dict(vocab_size=257, eos_token_id=0, ngram_size=3)
    runtime._capacity = 4096
    runtime._staged_rows = runtime._tables = ((table, descriptor),)
    runtime._staging_cuda = False
    runtime._graph_compatible = runtime._staging_device = True
    runtime._cuda_graphs = OrderedDict()
    runtime._seen_cuda_graph_keys = OrderedDict()
    runtime._graph_stream = runtime._program_dag = runtime._io_guard = None
    runtime._needs_device_dptr = False
    runtime._require_loaded = runtime._require_prepared = lambda: None
    runtime._paged_config = runtime._index_config = PagedAttentionStateConfig(1, 1, 8, 16, 1)
    token_type = ir.tensor_type("int32", (1,))
    history_type = ir.tensor_type("int32", (1,))
    runtime._parameter_types = (token_type, STATE.ref_type, None, None, None, history_type)
    runtime._output_types = (history_type, token_type)
    runtime._io_contracts = tuple((name, torch.Tensor, (1,), torch.int32)
                                  for name in ("input_ids", "logits", "next_token"))
    runtime._binding_values = lambda token, state, logits, out: (
        token, *state.rows, *state.history, *state.next_history, logits, out,
    )

    def launch(values, stream=None):
        token, rows, history, next_history, logits, out = values
        logits.copy_(rows[0, :1])
        logits.add_(token).add_(history)
        next_history.copy_(logits)
        torch.remainder(logits, 257, out=out)

    runtime._launch_bound_eager = launch
    return runtime, table, values


def host_worker(directory):
    import torch_npu  # Registers the device backend.
    from flagmega.runtime.memory.host_staging import ArtifactHostLookupTable

    runtime, table, _ = host_workload(directory)
    gather_samples = []
    gather_into = ArtifactHostLookupTable.gather_into

    def gather(*args):
        start = perf_counter_ns()
        gather_into(table, *args)
        gather_samples.append((perf_counter_ns() - start) / 1000)

    table.gather_into = gather
    inputs = [torch.tensor([i % 257], device=DEVICE, dtype=torch.int32) for i in range(128)]
    round_samples = []
    try:
        warm = runtime.create_state()
        logits, token = runtime.create_outputs()
        # Warm both history bindings and capture the first when it recurs.
        for input_ids in inputs[:3]:
            runtime.run_into(logits, token, input_ids, warm)
        state = runtime.create_state()
        logits, token = runtime.create_outputs()
        for input_ids in inputs:
            runtime.run_into(logits, token, input_ids, state)
        assert len(runtime._cuda_graphs) == 3
        token.item()
        histories = state.history, state.next_history
        snapshot = tuple(value.clone() for pair in histories for value in pair)
        output = token.clone()
        context, length = state.context[:], state.length
        for _ in range(3):
            state.history, state.next_history = histories
            for tensor, saved in zip((*state.history, *state.next_history), snapshot, strict=True):
                tensor.copy_(saved)
            token.copy_(output)
            state.context[:], state.length = context, length
            token.item()
            destination = torch.empty_like(token)
            gather_samples.clear()
            start = perf_counter_ns()
            for _ in range(256):
                runtime.run_into(logits, destination, token, state)
                destination.item()
                token, destination = destination, token
            wall = (perf_counter_ns() - start) / 256_000
            round_samples.append(dict(wall_us=wall, gather_mean_us=mean(gather_samples),
                                      graphs=len(runtime._cuda_graphs)))
        assert all(sample["graphs"] == 3 for sample in round_samples)
        return round_samples
    finally:
        runtime._clear_cuda_graphs()
        table.close()


def compare(directory, workload, baseline, candidate, baseline_src=None):
    artifacts = {"baseline": baseline, "candidate": candidate}
    results, checks, host, provenance = ({}, {}, {}, {})
    directory.mkdir(parents=True)
    script = Path(__file__).resolve()
    for name, artifact in artifacts.items():
        run_logged([sys.executable, "-m", "flagmega", "artifact", "verify", artifact, "--json"],
                   directory / f"{name}-verify.log")
        analyze_log = directory / f"{name}-analyze.log"
        run_logged([sys.executable, "-m", "flagmega", "analyze", "--artifact", artifact, "--json"], analyze_log)
        analysis = json.loads(analyze_log.read_text().splitlines()[-1])["analysis"]
        assert not analysis["findings"], analysis["findings"]
        log = directory / f"{name}-numerics.log"
        run_logged([sys.executable, script, "check", "--workload", workload, "--artifact", artifact], log)
        checks[name] = json.loads(log.read_text().splitlines()[-1])
        provenance[name] = dict(
            path=str(artifact), verification=str(directory / f"{name}-verify.log"), analysis=str(analyze_log),
            sha256=hashlib.sha256((artifact / "artifact.json").read_bytes()).hexdigest(),
        )
        results[name], host[name] = [], []
    for index in range(3):
        for name in artifacts if index % 2 == 0 else reversed(artifacts):
            results[name].append(profile(directory / f"{name}-{index + 1}", workload, artifacts[name]))
            if baseline_src is None:
                continue
            env = dict(os.environ)
            if name == "baseline":
                env["PYTHONPATH"] = str(baseline_src)
            log = directory / f"host-{name}-{index + 1}.log"
            command = [sys.executable, script, "host", "--output-dir", directory / "host-rows"]
            with log.open("w") as stream:
                subprocess.run(command, env=env, check=True, stdout=stream, stderr=subprocess.STDOUT)
            host[name].append(json.loads(log.read_text().splitlines()[-1]))

    runs = [trial["ms"] for trial in results["candidate"]]
    baseline_runs = [trial["ms"] for trial in results["baseline"]]
    per_op = {}
    for op in ("conv", "recurrent"):
        per_op[op] = {
            name: [trial["op_us"][op] for trial in results[name]]
            for name in artifacts
        }
    repo = script.parents[5]
    measurement_environment = environment()
    measurement_environment["flagmega_base_revision"] = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True,
    ).strip()
    report = dict(
        runs=runs, runs_ms=runs, baseline_runs_ms=baseline_runs, unit="ms", median_ms=median(runs),
        baseline_ms=median(baseline_runs),
        environment=measurement_environment, target=TARGET, topology=TOPOLOGY, seed=SEED,
        warmup_replays=WARMUPS, measured_replays=REPLAYS, pairs=3,
        boundary="Sum of mean device task times per GDN pair replay, after warmup",
        trials=results, per_op_runs_us=per_op, numerics=checks, artifacts=provenance,
        checkpoint_sha256=hashlib.sha256((workload / CHECKPOINT).read_bytes()).hexdigest(),
    )
    if baseline_src is not None:
        report.update(
            host_boundary="Wall time per synthetic host-visible generated token, including destination.item()",
            host_staging_us_before=median(sample["wall_us"] for run in host["baseline"] for sample in run),
            host_staging_us_after=median(sample["wall_us"] for run in host["candidate"] for sample in run),
            host_trials=host,
        )
    json_write(directory / "runs.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "build", "check", "profile", "worker", "host", "compare"))
    for name in ("workload", "artifact", "output-dir", "baseline", "baseline-src"):
        parser.add_argument(f"--{name}", type=lambda value: Path(value).resolve())
    parser.add_argument("--recurrent-candidate", help="Override the recurrent implementation in build mode")
    args = parser.parse_args()
    required = {
        "prepare": ("workload",), "build": ("workload", "output_dir"),
        "check": ("workload", "artifact"), "worker": ("workload", "artifact"),
        "profile": ("workload", "artifact", "output_dir"), "host": ("output_dir",),
        "compare": ("workload", "artifact", "output_dir", "baseline"),
    }
    for name in required[args.mode]:
        if getattr(args, name) is None:
            parser.error(f"{args.mode} requires --{name.replace('_', '-')}")
    if args.mode == "prepare":
        make_workload(args.workload)
    elif args.mode == "build":
        selections = (("tir.recurrent", args.recurrent_candidate),) if args.recurrent_candidate else ()
        compile_artifact(args.workload, args.output_dir, verify_all_stages=True, selections=selections)
    elif args.mode == "profile":
        print(json.dumps(profile(args.output_dir, args.workload, args.artifact)), flush=True)
    elif args.mode == "host":
        print(json.dumps(host_worker(args.output_dir)), flush=True)
    elif args.mode == "compare":
        report = compare(args.output_dir, args.workload, args.baseline, args.artifact, args.baseline_src)
        print(json.dumps({key: report[key] for key in
                          ("runs_ms", "baseline_runs_ms", "host_staging_us_before", "host_staging_us_after")
                          if key in report}))
    else:
        print(json.dumps(graph_worker(args.workload, args.artifact, check=args.mode == "check")), flush=True)


if __name__ == "__main__":
    main()
