# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Build, check and profile batch-one C220 Q4_0 projections against the single-launch FP16-code baseline."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
import csv
from decimal import Decimal
from hashlib import sha256
from importlib.metadata import version
import json
from math import fsum, isfinite
import os
from pathlib import Path
import shlex
from statistics import median
import subprocess
import sys
from tempfile import mkdtemp


TARGET = "ascend-910"
DEVICE = "npu:0"
SHAPES = {"qkvz": (12288, 2048), "qg_siblings": (9216, 2048), "attention_output": (2048, 4096)}
MULTIPLICITY = {"qkvz": 30, "qg_siblings": 10, "attention_output": 40}
MODEL_SUFFIXES = {
    "qkvz": "_qkvz", "qg_siblings": "_qg.siblings",
    "attention_output": "_attention_output", "lm_head": "logits",
}
MODEL_MULTIPLICITY = {**MULTIPLICITY, "lm_head": 1}
NARROW_SHAPES = {**SHAPES, "qkvz": (8192, 2048)}
EDGE_CASES = {"small": (96, 96), "hc_projection": (260, 8192)}
WEIGHTS = "weights.gguf"
MAX_ABS_ERROR = 5e-4
WARMUPS = 4
REPLAYS = 20
MODEL_WARMUPS = 8
MODEL_REPLAYS = 24
COPIES = 16  # Independent rdata copies exceed the C220 L2 capacity in both arms.
BOUNDARY = "multiplicity-weighted sum of device task durations per batch-one NPUGraph replay"
SWEEP_COPIES = 24
# Tile width, K splits, groups per load, and pipeline stages.
SWEEP = {
    "qkvz": ((64, 1, 4, 1), (128, 1, 4, 1), (256, 1, 2, 1),
             (256, 3, 1, 1), (512, 3, 1, 1), (512, 6, 1, 1)),
    "qg_siblings": ((64, 1, 8, 1), (128, 1, 4, 1), (256, 1, 2, 1),
                    (256, 4, 1, 2), (512, 3, 1, 1), (512, 8, 1, 2)),
    "attention_output": ((64, 1, 8, 1), (128, 1, 4, 1), (256, 1, 2, 1),
                         (256, 6, 1, 1), (512, 12, 1, 1), (512, 12, 1, 2)),
}


def write_json(path, document):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def command(log, *argv):
    argv = [str(arg) for arg in argv]
    log.with_suffix(".command").write_text(shlex.join(argv) + "\n")
    with log.open("w") as output, log.with_suffix(".stderr").open("w") as errors:
        result = subprocess.run(argv, stdout=output, stderr=errors)
    if result.returncode == 30:
        raise SystemExit(30)
    if result.returncode:
        raise RuntimeError(f"{shlex.join(argv)} exited {result.returncode}\n"
                           f"{log.read_text()}\n{log.with_suffix('.stderr').read_text()}")
    return log.read_text()


def fixture(n, k, seed):
    import torch

    rng = torch.Generator().manual_seed(seed)
    activation = torch.randn((1, k), generator=rng)
    codes = torch.randint(0, 256, (n, k // 32, 16), dtype=torch.uint8, generator=rng)
    scales = (torch.randn((n, k // 32, 1), generator=rng) / 32).half()
    return activation, torch.cat((scales.view(torch.uint8), codes), dim=-1).flatten(1)


def make_workload(root, shapes):
    import torch
    import gguf

    from flagmega import ir

    root.mkdir(parents=True)
    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    args, outputs, weights = [], [], {}
    for seed, (name, (n, k)) in enumerate(shapes.items(), start=731):
        activation, native = fixture(n, k, seed)
        x = builder.var(name + "_x", ir.tensor_type("float32", activation.shape), id=name + "_x")
        weights[name + "_w"] = native
        weight = builder.weight(name + "_w", ir.tensor_type("uint8", native.shape), source=WEIGHTS, key=name + "_w")
        weights[name + "_scale"] = torch.ones((n, k // 32))
        scale = builder.weight(name + "_scale", ir.tensor_type("float32", (n, k // 32)),
                               source=WEIGHTS, key=name + "_scale")
        result = builder.call("math.block_scaled_matmul", (x, weight, scale),
                              ir.tensor_type("float32", (1, n)), id=name, attrs={
                                  "weight_encoding": "Q4_0", "weight_block_n": 1,
                                  "weight_block_k": 32, "output_data_type": "float32",
                              })
        args.append(x)
        if name == "hc_projection":
            gate_op = ir.get_definition("nn.hc_pre_down_gate")
            gate = gate_op.prepare((result,), {"up_rank": 256})
            value = builder.call(gate_op.op_name, gate.inputs, gate.result_type, id="gate", attrs=gate.attrs)
            for index, label in enumerate(("up", "inject")):
                item = ir.get_definition("builtin.get_item").prepare((value,), {"index": index})
                outputs.append(builder.call("builtin.get_item", item.inputs, item.result_type,
                                            id=label, attrs=item.attrs))
        else:
            outputs.append(result)
    builder.function("main", args, outputs)
    ir.emit_module(builder.build(entry="main"), root / "imported.py")
    # GGUF gives the Ascend runtime a fully materialized rdata image.
    arch = "dflash"
    writer = gguf.GGUFWriter(root / WEIGHTS, arch=arch)
    try:
        n, k = next(iter(shapes.values()))
        for key, value in (
            ("embedding_length", k), ("feed_forward_length", n), ("block_count", 1),
            ("attention.head_count", 1), ("attention.head_count_kv", 1), ("attention.key_length", k),
        ):
            writer.add_uint32(f"{arch}.{key}", value)
        writer.add_array(f"{arch}.target_layers", [0])
        for name, tensor in weights.items():
            dtype = gguf.GGMLQuantizationType.Q4_0 if tensor.dtype == torch.uint8 else None
            writer.add_tensor(name, tensor.numpy(), raw_dtype=dtype)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
    finally:
        writer.close()


def compile_artifact(workload, output, *, all_stages=False):
    output.mkdir(parents=True)
    artifact = output / "artifact"
    source = workload / "imported.py"
    cli = (sys.executable, "-m", "flagmega")
    command(output / "verify-imported.json", *cli, "verify", source, "--expect-stage", "imported",
            "--expect-dialect", "high_level", "--json")
    result = json.loads(command(
        output / "compile.json", *cli, "compile", "--input", source, "--target", TARGET,
        "--checkpoint", workload / WEIGHTS, "--output", artifact, "--emit-executable", "--no-rdata-cache",
        "--dump-stages", "all" if all_stages else "none", "--json",
    ))
    if all_stages:
        evidence = Path(result["stage_evidence"])

        def verify_stage(stage):
            command(output / f"verify-stage-{stage['stage']}.json", *cli, "verify",
                    evidence.parent / stage["checkpoint"], "--expect-stage", stage["stage"],
                    "--expect-dialect", stage["dialect"], "--json")

        with ThreadPoolExecutor(max_workers=16) as pool:
            list(pool.map(verify_stage, json.loads(evidence.read_text())["stages"]))
    command(output / "verify-final.json", *cli, "verify", artifact / "ir/final.py",
            "--expect-stage", "bufferized_tir", "--expect-dialect", "bufferized_tir", "--json")
    command(output / "verify-artifact.json", *cli, "artifact", "verify", artifact, "--json")
    report = json.loads(command(output / "analyze.json", *cli, "analyze", "--artifact", artifact, "--json"))
    assert report["analysis"]["findings"] == [], report["analysis"]["findings"]
    return artifact


def manifest(artifact):
    return json.loads((artifact / "artifact.json").read_text())


def projection_launches(artifact, shapes):
    launches = {}
    for index, kernel in enumerate(manifest(artifact)["codegen"]["kernels"]):
        name, = kernel["calls"]
        assert name in shapes, kernel
        launches.setdefault(name, []).append((index, kernel["entry_symbol"]))
    assert set(launches) == set(shapes)
    return launches


def model_projection_launches(artifact):
    launches = {name: [] for name in MODEL_SUFFIXES}
    calls = {name: Counter() for name in MODEL_SUFFIXES}
    for index, kernel in enumerate(manifest(artifact)["codegen"]["kernels"]):
        for call in kernel["calls"]:
            for name, suffix in MODEL_SUFFIXES.items():
                if call.endswith(suffix):
                    launches[name].append((index, kernel["entry_symbol"]))
                    calls[name][tuple(kernel["call_path"]), call] += 1
    for name, count in MODEL_MULTIPLICITY.items():
        assert len(calls[name]) == count
        phase_counts = set(calls[name].values())
        assert phase_counts <= ({3} if name == "lm_head" else {1, 2}) and len(phase_counts) == 1
    return launches


def prepared(runtime, activations, shapes):
    import torch

    parameters = {name + "_x": value for name, value in activations.items()}
    outputs = {}
    for name, (n, _) in shapes.items():
        if name == "hc_projection":
            outputs["up"] = torch.empty((1, 256), device=DEVICE)
            outputs["inject"] = torch.empty((1, n - 256), device=DEVICE)
        else:
            outputs[name] = torch.empty((1, n), device=DEVICE)
    result_order = iter(outputs.values())
    args = tuple(parameters[item["buffer"]] if item["role"] == "parameter" else next(result_order)
                 for item in runtime.prepare_arguments)
    runtime.prepare(*args)
    return args, outputs


def check_artifact(artifact, shapes):
    import torch
    import torch_npu  # noqa: F401

    from flagmega.ir.ops.math._quantized import decode_native_rows
    from flagmega.runtime import load

    torch.npu.set_device(DEVICE)
    activations, expected = {}, {}
    for seed, (name, (n, k)) in enumerate(shapes.items(), start=731):
        x, native = fixture(n, k, seed)
        weight = decode_native_rows(native, "Q4_0", logical_k=k)
        projected = x.float() @ weight.float().T
        activations[name] = x.to(DEVICE)
        if name == "hc_projection":
            expected["up"] = torch.nn.functional.silu(projected[:, :256] * 0.25)
            expected["inject"] = 2 * torch.sigmoid(projected[:, 256:] * 0.25)
        else:
            expected[name] = projected
    with closing(load(artifact, device=DEVICE)) as runtime:
        args, outputs = prepared(runtime, activations, shapes)
        runtime.run_into(*args)
        torch.npu.synchronize()
        eager = {name: value.cpu() for name, value in outputs.items()}
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            runtime.run_into(*args)
        for value in outputs.values():
            value.fill_(float("nan"))
        graph.replay()
        torch.npu.synchronize()
        errors = {}
        for name, value in outputs.items():
            actual = value.cpu()
            torch.testing.assert_close(actual, eager[name], rtol=0, atol=0)
            torch.testing.assert_close(actual, expected[name], atol=MAX_ABS_ERROR, rtol=0)
            errors[name] = (actual - expected[name]).abs().max().item()
    return errors


def profile_worker(artifact, evidence, shapes, names):
    import torch
    import torch_npu  # noqa: F401

    from flagmega.runtime import load

    torch.npu.set_device(DEVICE)
    activations = {name: torch.randn((1, k), generator=torch.Generator().manual_seed(seed)).to(DEVICE)
                   for seed, (name, (_, k)) in enumerate(shapes.items(), start=731)}
    launches = projection_launches(artifact, shapes)
    replay_ms = {}
    with ExitStack() as stack:
        replicas = []
        for _ in range(COPIES):
            runtime = stack.enter_context(closing(load(artifact, device=DEVICE)))
            args, _ = prepared(runtime, activations, shapes)
            runtime.run_into(*args)
            replicas.append((runtime, args))
        torch.npu.synchronize()
        graphs = {}
        for name in names:
            # Capture one shape at a time with the artifact's bound launches.
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                for runtime, args in replicas:
                    for index, _ in launches[name]:
                        runtime._prepared[index].launch(*args)
            graphs[name] = graph
        for name, graph in graphs.items():
            for _ in range(WARMUPS):
                graph.replay()
            torch.npu.synchronize()
            start = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            start.record()
            for _ in range(REPLAYS):
                graph.replay()
            end.record()
            end.synchronize()
            replay_ms[name] = start.elapsed_time(end) / (REPLAYS * COPIES)
    write_json(evidence / "replay-timing.json", replay_ms)


def profile_model_worker(artifact, evidence):
    import torch
    import torch_npu  # noqa: F401

    from flagmega.runtime import load

    prompts = json.loads((Path(__file__).resolve().parents[1] / "prompts.json").read_text())
    torch.npu.set_device(DEVICE)
    launches = model_projection_launches(artifact)
    with closing(load(artifact, device=DEVICE)) as runtime:
        state = runtime.create_state()
        logits, next_token = runtime.create_outputs()
        token = torch.tensor(prompts["32"][:1], device=DEVICE, dtype=torch.int32)
        runtime.prepare(token, state, logits=logits, next_token=next_token)
        values = runtime._binding_values(token, state, logits, next_token)
        args = runtime._external_values(values)
        runtime._launch_bound(values)
        torch.npu.synchronize()
        assert torch.isfinite(logits).all().item()
        write_json(evidence / "decode.json", {"finite_logits": True, "next_token": int(next_token.item())})

        # Capture each projection's actual layer invocations and packed weights.
        graphs = {}
        for name, entries in launches.items():
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                for index, _ in entries:
                    runtime._prepared[index].launch(*args)
            graphs[name] = graph
        replay_ms = {}
        for name, graph in graphs.items():
            for _ in range(MODEL_WARMUPS):
                graph.replay()
            torch.npu.synchronize()
            start = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            start.record()
            for _ in range(MODEL_REPLAYS):
                graph.replay()
            end.record()
            end.synchronize()
            replay_ms[name] = start.elapsed_time(end) / (MODEL_REPLAYS * MODEL_MULTIPLICITY[name])
    write_json(evidence / "replay-timing.json", replay_ms)


def read_model_profile(directory, artifact):
    # msprof can export graph-level hardware tasks without resolving op names.
    # Use MODEL_EXECUTE boundaries and validate the capture's exact task order.
    trace, = directory.glob("PROF_*/mindstudio_profiler_output/task_time_*.csv")
    launches = model_projection_launches(artifact)
    with trace.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    models = []
    streams = defaultdict(list)
    for row in sorted(rows, key=lambda row: Decimal(row["task_start(us)"])):
        assert int(row["Device_id"]) == int(os.environ["ASCEND_RT_VISIBLE_DEVICES"])
        kind = row["kernel_type"]
        if kind == "MODEL_EXECUTE":
            models.append([])
        elif kind in {"AI_CORE", "AI_VECTOR_CORE"}:
            streams[row["stream_id"]].append(row)
            if models:
                models[-1].append(row)
    repetitions = MODEL_WARMUPS + MODEL_REPLAYS
    if len(models) != repetitions * len(launches):
        # Some exports retain the replay streams and task IDs only.
        models.clear()
        previous_stop = Decimal(0)
        for entries in launches.values():
            stride = len(entries)
            candidates = [tasks for tasks in streams.values()
                          if len(tasks) == stride * repetitions
                          and [int(row["task_id"]) for row in tasks] == list(range(stride)) * repetitions]
            tasks, = candidates
            assert Decimal(tasks[0]["task_start(us)"]) >= previous_stop
            previous_stop = Decimal(tasks[-1]["task_stop(us)"])
            models.extend(tasks[i:i + stride] for i in range(0, len(tasks), stride))
    per_shape = {}
    per_launch = {}
    for group, (shape, entries) in enumerate(launches.items()):
        names = [name for _, name in entries]
        captures = models[group * repetitions:(group + 1) * repetitions]
        durations = defaultdict(list)
        for replay, tasks in enumerate(captures):
            assert len(tasks) == len(names)
            assert len({row["stream_id"] for row in tasks}) == 1
            assert [int(row["task_id"]) for row in tasks] == list(range(len(names)))
            for symbol, row in zip(names, tasks, strict=True):
                assert row["kernel_name"] in {"N/A", symbol, symbol + "_0"}
                duration = float(row["task_time(us)"])
                assert isfinite(duration) and duration > 0
                if replay >= MODEL_WARMUPS:
                    durations[symbol].append(duration)
        per_shape[shape] = fsum(fsum(values) for values in durations.values()) / (
            MODEL_REPLAYS * MODEL_MULTIPLICITY[shape] * 1000
        )
        per_launch.update({symbol: {"us": fsum(values) / len(values)} for symbol, values in durations.items()})
    replay_ms = json.loads((directory / "replay-timing.json").read_text())
    assert set(replay_ms) == set(per_shape)
    assert all(isfinite(time) and time > 0 for time in replay_ms.values())
    return {"ms": fsum(per_shape[shape] * count for shape, count in MULTIPLICITY.items()),
            "replay_ms": fsum(replay_ms[shape] * count for shape, count in MULTIPLICITY.items()),
            "per_shape_ms": per_shape, "per_shape_replay_ms": replay_ms,
            "launches": per_launch, "task_time_csv": str(trace)}


def read_profile(directory, artifact, shapes, multiplicity, *, full_model=False):
    if full_model:
        return read_model_profile(directory, artifact)
    summary, = directory.glob("PROF_*/mindstudio_profiler_output/op_summary_*.csv")
    launches = projection_launches(artifact, shapes)
    shape_by_symbol = {symbol: shape for shape in multiplicity for _, symbol in launches[shape]}
    graphs = defaultdict(list)
    with summary.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            symbol = row["Op Name"]
            if row["Model ID"] != "4294967295" and symbol in shape_by_symbol:
                assert int(row["Device_id"]) == int(os.environ["ASCEND_RT_VISIBLE_DEVICES"])
                graphs[shape_by_symbol[symbol], row["Model ID"]].append(row)
    assert len(graphs) == len(multiplicity)
    per_shape = {}
    per_launch = {}
    per_shape_span_ms = {}
    for (shape, _), rows in graphs.items():
        symbols = [symbol for _, symbol in launches[shape]]
        stride = len(symbols) * COPIES
        count = REPLAYS * COPIES
        rows.sort(key=lambda row: Decimal(row["Task Start Time(us)"]))
        assert [row["Op Name"] for row in rows] == symbols * COPIES * (WARMUPS + REPLAYS)
        measured = rows[WARMUPS * stride:]
        phases = defaultdict(list)
        for row in measured:
            phases[row["Op Name"]].append(row)
        for symbol, phase_rows in phases.items():
            times = [float(row["Task Duration(us)"]) for row in phase_rows]
            assert all(isfinite(time) and time > 0 for time in times)
            per_launch[symbol] = {"us": fsum(times) / len(times),
                                  "blocks": sorted({int(row["Block Num"]) for row in phase_rows})}
        per_shape[shape] = fsum(float(row["Task Duration(us)"]) for row in measured) / (count * 1000)
        spans = []
        for replay in range(REPLAYS):
            first, last = measured[replay * stride], measured[(replay + 1) * stride - 1]
            spans.append(float(Decimal(last["Task Start Time(us)"]) - Decimal(first["Task Start Time(us)"]))
                         + float(last["Task Duration(us)"]))
        per_shape_span_ms[shape] = fsum(spans) / (count * 1000)
    replay_ms = json.loads((directory / "replay-timing.json").read_text())
    assert set(replay_ms) == set(per_shape) == set(multiplicity)
    assert all(isfinite(time) and time > 0 for time in replay_ms.values())
    return {"ms": fsum(per_shape[shape] * count for shape, count in multiplicity.items()),
            "replay_ms": fsum(replay_ms[shape] * count for shape, count in multiplicity.items()),
            "per_shape_ms": per_shape, "per_shape_replay_ms": replay_ms,
            "per_shape_span_ms": per_shape_span_ms, "launches": per_launch, "op_summary": str(summary)}


def sweep_worker(evidence):
    import torch
    import torch_npu  # noqa: F401
    import triton
    import triton.language as tl

    from flagmega.codegen.triton.renderers.quantized.ascend_vocab_gemv import inline_f16_q4_0_gemv, reduce_inline_f16_q4_0_gemv
    from flagmega.ir.ops.math._quantized import decode_native_rows

    @triton.jit
    def wide_f16_sweep(x, w, y, K: tl.constexpr, N: tl.constexpr, TILE: tl.constexpr,
                       SPLITS: tl.constexpr, GROUPS: tl.constexpr, compute: tl.constexpr):
        compute(x, w, y, tl.program_id(0), K, N, TILE, SPLITS, GROUPS)

    torch.npu.set_device(DEVICE)
    captures = []
    for seed, (name, (n, k)) in enumerate(SHAPES.items(), start=731):
        activation, native = fixture(n, k, seed)
        reference = activation.double() @ decode_native_rows(native, "Q4_0", logical_k=k).double().T
        source = activation.to(DEVICE)
        blocks = native.reshape(n, k // 32, 18)
        copies_by_tile = {}
        for tile, splits, groups, stages in SWEEP[name]:
            if tile not in copies_by_tile:
                tiled = blocks.reshape(n // tile, tile, k // 32, 18).transpose(1, 2)
                codes = tiled[..., 2:].transpose(2, 3).half() + 256
                scales = tiled[..., :2].contiguous().view(torch.float16)
                packed = torch.cat((codes.flatten(), scales.flatten())).to(DEVICE)
                copies_by_tile[tile] = [packed.clone() for _ in range(SWEEP_COPIES)]
            copies = copies_by_tile[tile]
            output = torch.empty((1, n), device=DEVICE)
            partials = torch.empty((n * splits,), device=DEVICE) if splits > 1 else output

            def launch(weight):
                wide_f16_sweep[(n // tile * splits,)](
                    source, weight, partials, k, n, tile, splits, groups, inline_f16_q4_0_gemv,
                    num_warps=4, num_stages=stages, enable_ubuf_saving=groups > 1,
                )
                if splits > 1:
                    reduce_inline_f16_q4_0_gemv[(n // tile,)](
                        partials, output, tile, splits, num_warps=4, num_stages=1,
                    )

            launch(copies[0])
            actual = output.cpu().double()
            torch.testing.assert_close(actual, reference, atol=MAX_ABS_ERROR, rtol=0)
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                for weight in copies:
                    launch(weight)
            captures.append(({
                "shape": name, "tile_n": tile, "splits": splits, "group_tile": groups, "stages": stages,
                "max_abs_err": (actual - reference).abs().max().item(),
            }, graph, copies, source, output, partials))
    write_json(evidence / "schedules.json", [record for record, *_ in captures])
    for _, graph, *_ in captures:
        for _ in range(WARMUPS + REPLAYS):
            graph.replay()
        torch.npu.synchronize()


def sweep(evidence):
    directory = Path(mkdtemp(prefix="schedule-sweep-", dir=evidence))
    command(directory / "msprof.log", "msprof", f"--output={directory}", "--task-time=on", "--ai-core=on",
            sys.executable, Path(__file__).resolve(), "--sweep-worker", directory)
    summary, = directory.glob("PROF_*/mindstudio_profiler_output/op_summary_*.csv")
    schedules = json.loads((directory / "schedules.json").read_text())
    phases = ("wide_f16_sweep", "reduce_inline_f16_q4_0_gemv")
    graphs = defaultdict(list)
    with summary.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if row["Model ID"] != "4294967295" and row["Op Name"] in phases:
                assert int(row["Device_id"]) == int(os.environ["ASCEND_RT_VISIBLE_DEVICES"])
                graphs[row["Model ID"]].append(row)

    def start_time(row):
        return Decimal(row["Task Start Time(us)"])

    ordered = sorted((sorted(rows, key=start_time) for rows in graphs.values()),
                     key=lambda rows: start_time(rows[0]))
    for rows, schedule in zip(ordered, schedules, strict=True):
        expected = phases if schedule["splits"] > 1 else phases[:1]
        assert [row["Op Name"] for row in rows] == list(expected) * (SWEEP_COPIES * (WARMUPS + REPLAYS))
        measured = rows[len(expected) * SWEEP_COPIES * WARMUPS:]
        times = [float(row["Task Duration(us)"]) for row in measured]
        assert all(isfinite(time) and time > 0 for time in times)
        schedule["ms"] = fsum(times) / (1000 * REPLAYS * SWEEP_COPIES)
        schedule["blocks"] = sorted({int(row["Block Num"]) for row in measured[::len(expected)]})
    write_json(evidence / "schedule-sweep.json", {
        "unit": "ms", "boundary": "sum of standalone device task durations per projection",
        "op_summary": str(summary), "schedules": schedules,
        "best_per_shape": {name: min((case for case in schedules if case["shape"] == name),
                                    key=lambda case: case["ms"]) for name in SHAPES},
    })


def benchmark(evidence, baseline, candidate, *, narrow_qkvz=False, numerics_artifact=None):
    import torch
    import torch_npu

    root = Path(mkdtemp(prefix="wide-proj-", dir=evidence))
    full_model = numerics_artifact is not None
    shapes = NARROW_SHAPES if narrow_qkvz else SHAPES
    multiplicity = {"qkvz": 1} if narrow_qkvz else MULTIPLICITY
    artifacts = {"baseline": baseline, "candidate": candidate}
    if full_model:
        baseline_launches = model_projection_launches(baseline)
        assert all(len(baseline_launches[name]) == count for name, count in multiplicity.items())
    verified = {}
    errors = {}
    for label, artifact in artifacts.items():
        command(root / f"verify-{label}.json", sys.executable, "-m", "flagmega",
                "artifact", "verify", artifact, "--json")
        verified[label] = {
            "path": str(artifact.resolve()),
            "manifest_sha256": sha256((artifact / "artifact.json").read_bytes()).hexdigest(),
            "rdata_bytes": manifest(artifact)["rdata"]["nbytes"],
        }
        if not full_model:
            errors[label] = check_artifact(artifact, shapes)
    if full_model:
        command(root / "verify-numerics-artifact.json", sys.executable, "-m", "flagmega",
                "artifact", "verify", numerics_artifact, "--json")
        errors["candidate"] = check_artifact(numerics_artifact, shapes)
    write_json(root / "numerics.json", errors)
    hardware = torch.npu.get_device_properties(DEVICE)
    flagtree = version("flagtree")
    environment = {
        "device": DEVICE, "name": hardware.name, "vector_cores": hardware.vector_core_num,
        "torch": torch.__version__, "torch_npu": torch_npu.__version__, "flagtree": flagtree,
        "flagtree_revision": flagtree.partition(".git")[2], "flagtree_build": "installed CANN 9.0.1 wheel",
        "flagmega_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "npu_smi": subprocess.check_output(["npu-smi", "info"], text=True).splitlines()[0:3],
    }
    records = []
    for run in range(3):
        record = {}
        order = list(artifacts) if run % 2 == 0 else list(reversed(artifacts))
        for label in order:
            directory = root / f"pair-{run + 1}-{label}"
            directory.mkdir()
            worker_options = ["--narrow-qkvz"] if narrow_qkvz else []
            worker = "--full-model-worker" if full_model else "--worker"
            command(directory / "msprof.log", "msprof", f"--output={directory}", "--task-time=on",
                    f"--ai-core={'off' if full_model else 'on'}",
                    sys.executable, Path(__file__).resolve(), worker, artifacts[label],
                    "--output-dir", directory, *worker_options)
            record[label] = read_profile(directory, artifacts[label], shapes, multiplicity, full_model=full_model)
            record[label]["command"] = (directory / "msprof.command").read_text().strip()
            if full_model:
                record[label]["decode"] = json.loads((directory / "decode.json").read_text())
        records.append(record)
        print(json.dumps({key: value["ms"] for key, value in record.items()}), flush=True)
    runs = [record["candidate"]["ms"] for record in records]
    baseline_runs = [record["baseline"]["ms"] for record in records]
    per_shape = {}
    wins = {}
    candidate_launches = model_projection_launches(candidate) if full_model else projection_launches(candidate, shapes)
    profile_names = MODEL_MULTIPLICITY if full_model else multiplicity
    for name in profile_names:
        timings = {
            f"{label}_{metric}ms": median(record[label][field][name] for record in records)
            for label in artifacts
            for metric, field in (("", "per_shape_ms"), ("replay_", "per_shape_replay_ms"))
        }
        per_shape[name] = timings
        single_launch_count = profile_names[name] if full_model else 1
        if name in multiplicity and len(candidate_launches[name]) > single_launch_count:
            wins[name] = (timings["candidate_ms"] < timings["baseline_ms"]
                          and timings["candidate_replay_ms"] < timings["baseline_replay_ms"])
    files = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=all", "--",
         "src/flagmega/codegen/triton/kernels/quantized/block_fp8/_function.py.jinja",
         "src/flagmega/codegen/triton/implementation.py",
         "src/flagmega/codegen/triton/programs/kernel_programs.py",
         "src/flagmega/codegen/triton/kernel_call_renderers.py", "src/flagmega/targets/ascend/machine.py",
         "tests/codegen/triton/kernels/test_ascend_g004_wide_proj_f16_splitk.py",
         str(Path(__file__).resolve())], text=True,
    ).splitlines()
    write_json(evidence / "runs.json", {
        "runs": runs, "runs_ms": runs, "baseline_runs_ms": baseline_runs, "unit": "ms",
        "target": TARGET, "boundary": BOUNDARY, "multiplicity": multiplicity, "copies": 1 if full_model else COPIES,
        "workload": "packed full-model layer weights" if full_model else "independent packed Q4_0 fixtures",
        "geometry": {name: shapes[name] for name in multiplicity},
        "candidate_replay_runs_ms": [record["candidate"]["replay_ms"] for record in records],
        "baseline_replay_runs_ms": [record["baseline"]["replay_ms"] for record in records],
        "environment": environment, "artifacts": verified, "numerics_max_abs_err": errors, "pairs": records,
    })
    speedup = median(baseline_runs) / median(runs)
    write_json(evidence / "result.json", {
        "status": "succeeded" if all(wins.values()) else "failed",
        "artifact": str(candidate.resolve()),
        "numerics": "pass", "runs_file": "runs.json", "median_ms": median(runs),
        "baseline_ms": median(baseline_runs), "per_shape_ms": per_shape,
        "split_k_wins": wins, "speedup": speedup, "files": [line[3:] for line in files],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--make-workload", type=Path)
    parser.add_argument("--compile", nargs=2, type=Path, metavar=("WORKLOAD", "OUTPUT"))
    parser.add_argument("--all-stages", action="store_true")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--full-model-worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--sweep-worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--sweep", action="store_true", help="Profile standalone single-launch and split-K schedules.")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--numerics-artifact", type=Path, help="Check this projection artifact before profiling full models.")
    parser.add_argument("--narrow-qkvz", action="store_true", help="Profile the narrower QKVZ geometry.")
    parser.add_argument("--output-dir", type=Path, default=os.environ.get("FLAGMEGA_JOB_DIR"))
    args = parser.parse_args()
    if args.make_workload:
        make_workload(args.make_workload, NARROW_SHAPES if args.narrow_qkvz else SHAPES)
    elif args.compile:
        print(compile_artifact(*args.compile, all_stages=args.all_stages))
    elif args.worker:
        shapes = NARROW_SHAPES if args.narrow_qkvz else SHAPES
        profile_worker(args.worker, args.output_dir, shapes, ("qkvz",) if args.narrow_qkvz else SHAPES)
    elif args.full_model_worker:
        profile_model_worker(args.full_model_worker, args.output_dir)
    elif args.sweep_worker:
        sweep_worker(args.sweep_worker)
    elif args.sweep and args.output_dir:
        sweep(args.output_dir)
    elif args.baseline and args.candidate and args.output_dir:
        if args.narrow_qkvz and args.numerics_artifact:
            parser.error("The narrow QKVZ benchmark uses standalone artifacts.")
        benchmark(args.output_dir, args.baseline, args.candidate, narrow_qkvz=args.narrow_qkvz,
                  numerics_artifact=args.numerics_artifact)
    else:
        parser.error("Pass a build command or both --baseline and --candidate.")


if __name__ == "__main__":
    main()
