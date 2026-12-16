#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Measure paired batch-one shared-expert and router artifacts on Ascend C220."""

import argparse
from collections import defaultdict
from contextlib import ExitStack, contextmanager, redirect_stderr, redirect_stdout
import csv
from dataclasses import replace
from decimal import Decimal
from hashlib import sha256
from importlib.metadata import distribution
from importlib.util import module_from_spec, spec_from_file_location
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
TOPOLOGY = "ascend-910c-24aic"
WIDTH, HIDDEN, EXPERTS, TOP_K, STREAMS = 2048, 512, 256, 8, 4
ATOL = 5e-4
TARGET_MS = 0.022
WARMUP = 30
REPLAYS = 30
DEVICE = "npu:0"
BOUNDARY = "sum of SwiGLU and inject msprof task durations per batch-one NPUGraph replay"
HELPER_MODULE = "flagmega.codegen.triton.renderers.quantized.ascend_shared_expert_planar"
HELPER_FILE = "ascend_shared_expert_planar.py"
OPS = {
    "swiglu_block_scaled_matmul": "swiglu_block_scaled_matmul",
    "gated_residual_inject": "gated_residual_inject",
    "staged_routing": "router_topk",
    "dense_matmul": "router_topk",
}


def cli(evidence, name, *args):
    from flagmega.cli import main

    argv = [*map(str, args), "--json"]
    print(shlex.join([sys.executable, "-m", "flagmega", *argv]), flush=True)
    output = evidence / f"{name}.json"
    error = evidence / f"{name}.stderr"
    with output.open("w") as stdout, error.open("w") as stderr:
        with redirect_stdout(stdout), redirect_stderr(stderr):
            status = main(argv)
    if status:
        print(output.read_text() + error.read_text(), file=sys.stderr)
        raise SystemExit(status)
    return json.loads(output.read_text())


def fixture(directory, hidden=HIDDEN, width=WIDTH):
    import gguf
    import torch

    rng = torch.Generator().manual_seed(220)
    writer = gguf.GGUFWriter(directory / "fixture.gguf", arch="qwen3")
    writer.add_embedding_length(WIDTH)
    writer.add_feed_forward_length(HIDDEN)
    writer.add_block_count(1)
    writer.add_head_count(4)
    writer.add_context_length(128)
    writer.add_tensor("token_embd.weight", torch.zeros((1, WIDTH)).numpy())
    weights = {}
    for name, n, k in (("gate", hidden, WIDTH), ("up", hidden, WIDTH), ("down", width, hidden)):
        scales = torch.rand((n, k // 32, 1), generator=rng).mul_(0.25 / math.sqrt(k)).half()
        codes = torch.randint(0, 256, (n, k // 32, 16), dtype=torch.uint8, generator=rng)
        packed = torch.cat((scales.view(torch.uint8), codes), dim=-1).reshape(n, -1)
        writer.add_tensor(name, packed.numpy(), raw_dtype=gguf.GGMLQuantizationType.Q4_0)
        values = torch.cat((codes & 15, codes >> 4), dim=-1).float() - 8
        weights[name] = (values * scales.float()).reshape(n, k)
    weights["router"] = torch.randn((EXPERTS, WIDTH), generator=rng) / math.sqrt(WIDTH)
    writer.add_tensor("router", weights["router"].numpy())
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return weights


def source(path, hidden, width, *, legacy_router=False):
    from flagmega import ir

    class Layer(ir.Module):
        def forward(self):
            f = ir.F
            x = self.input("activation", ir.tensor_type("float32", (1, WIDTH)))
            streams = self.input("streams", ir.tensor_type("float32", (1, STREAMS * width)))
            gate_weight = self.input("gate_weight", ir.tensor_type("float32", (1, WIDTH)))
            routed = self.input("routed", ir.tensor_type("float32", (1, width)))
            gates = self.input("inject_gates", ir.tensor_type("float32", (1, STREAMS)))

            def weight(name, dtype, shape):
                return self.weight(name, ir.tensor_type(dtype, shape), source="fixture.gguf", key=name)

            def q4(name, n, k):
                return (weight(name, "uint8", (n, k // 32 * 18)),
                        f.builtin.splat_const(ir.tensor_type("float32", (n, k // 32)), 1.0))

            shared = f.nn.swiglu_block_scaled_matmul(
                x, *q4("gate", hidden, WIDTH), *q4("up", hidden, WIDTH),
                weight_encoding="Q4_0", weight_block_k=32, activation_quantization="dynamic_fp8",
                metadata={"execution_mesh": ir.ExecutionMesh.dynamic().to_data(),
                          "kernel_program_kind": "ordinary"})
            injected = f.nn.gated_residual_inject(
                streams, x, gate_weight, shared, routed, gates, *q4("down", width, hidden),
                down_activation_quantization="dynamic_fp8", apply_inject_scale=True,
                metadata={"execution_mesh": ir.ExecutionMesh.fixed((1,)).to_data(),
                          "kernel_program_kind": "ordinary"})
            logits = f.math.matmul(x, weight("router", "float32", (EXPERTS, WIDTH)), transpose_b=True)
            routes = f.nn.staged_routing(logits, f.builtin.none(), k=TOP_K, index_dtype="int64")
            self.function("main", (x, streams, gate_weight, routed, gates),
                          (shared, injected, *f.tensors.get_items(routes, 0, 1)))

    module = Layer(dialect="high_level", stage="dense_routing_formed", entry="main").build()
    if legacy_router:
        module = replace(module, metadata={**module.metadata, "router_topk_fusion": True})
    ir.emit_module(module, path)


def build(evidence, label, *, hidden=HIDDEN, width=WIDTH, verify_boundaries=True, legacy_router=False):
    checkpoint = evidence / f"{label}.py"
    source(checkpoint, hidden, width, legacy_router=legacy_router)
    cli(evidence, f"{label}-input", "verify", checkpoint,
        "--expect-stage", "dense_routing_formed", "--expect-dialect", "high_level")
    artifact = evidence / label
    report = cli(evidence, f"{label}-compile", "compile", "--input", checkpoint,
                 "--checkpoint", evidence / "fixture.gguf", "--target", TARGET, "--topology", TOPOLOGY,
                 "--emit-executable", "--output", artifact, "--dump-stages", "all" if verify_boundaries else "none")
    if verify_boundaries:
        manifest = Path(report["stage_evidence"])
        for item in json.loads(manifest.read_text())["stages"]:
            cli(evidence, f"{label}-verify-{item['stage']}", "verify", manifest.parent / item["checkpoint"],
                "--expect-stage", item["stage"], "--expect-dialect", item["dialect"])
    return artifact, *verify(evidence, label, artifact)


def verify(evidence, label, artifact):
    cli(evidence, f"{label}-final", "verify", artifact / "ir" / "final.py",
        "--expect-stage", "bufferized_tir", "--expect-dialect", "bufferized_tir")
    verified = cli(evidence, f"{label}-artifact-verify", "artifact", "verify", artifact)["artifact"]
    analysis = cli(evidence, f"{label}-analyze", "analyze", "--artifact", artifact)["analysis"]
    return verified, analysis


def samples(torch):
    rng = torch.Generator().manual_seed(64)

    def rand(width):
        return torch.randn((1, width), generator=rng)

    for index in range(6):
        x = rand(WIDTH)
        if index == 4:
            x.zero_()
        elif index == 5:
            x.mul_(0.03125)
        yield x, rand(WIDTH * STREAMS), rand(WIDTH) / math.sqrt(WIDTH), rand(WIDTH), rand(STREAMS)


@contextmanager
def kernel_helper(path):
    if path is None:
        yield
        return
    previous = sys.modules.get(HELPER_MODULE)
    spec = spec_from_file_location(HELPER_MODULE, path)
    module = module_from_spec(spec)
    sys.modules[HELPER_MODULE] = module
    try:
        spec.loader.exec_module(module)
        yield
    finally:
        if previous is None:
            sys.modules.pop(HELPER_MODULE, None)
        else:
            sys.modules[HELPER_MODULE] = previous


@contextmanager
def captured(artifact, helper=None):
    import torch
    import torch_npu  # Registers the NPU backend.
    from flagmega.runtime import load

    inputs = tuple(value.to(DEVICE) for value in next(samples(torch)))
    outputs = tuple(torch.empty((1, width), device=DEVICE, dtype=dtype) for width, dtype in (
        (HIDDEN, torch.float32), (STREAMS * WIDTH, torch.float32),
        (TOP_K, torch.float32), (TOP_K, torch.int64)))
    runtime = None
    try:
        args = (*inputs, *outputs)
        with kernel_helper(helper):
            runtime = load(artifact, device=DEVICE)
            runtime.prepare(*args)
            runtime.run_into(*args)
            torch.npu.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                runtime.run_into(*args)
        yield graph, inputs, outputs
    finally:
        if runtime is not None:
            runtime.close()


def replay_outputs(artifact, helper=None):
    import torch

    with captured(artifact, helper) as (graph, inputs, outputs):
        results = []
        for case in samples(torch):
            for dest, src in zip(inputs, case, strict=True):
                dest.copy_(src)
            graph.replay()
            torch.npu.synchronize()
            results.append(tuple(out.cpu() for out in outputs))
        return results


def check_parity(baseline, candidate, weights, *, baseline_helper=None):
    import torch

    before, after = replay_outputs(baseline, baseline_helper), replay_outputs(candidate)
    errors = defaultdict(float)
    for args, a, b in zip(samples(torch), before, after, strict=True):
        x, streams, gate_weight, routed, gates = args
        gate = x @ weights["gate"].T
        shared = gate.sigmoid() * gate * (x @ weights["up"].T)
        down = shared @ weights["down"].T
        branch = routed + down * (x * gate_weight).sum(dim=-1, keepdim=True).sigmoid()
        injected = streams + (branch[:, None, :] * (2 * (gates * 0.25).sigmoid())[:, :, None]).reshape_as(streams)
        for name, old, new, expected in zip(("swiglu", "inject"), a[:2], b[:2], (shared, injected), strict=True):
            differences = [(old - expected).abs().max().item(), (new - expected).abs().max().item(),
                           (new - old).abs().max().item()]
            if any(not math.isfinite(error) or error > ATOL for error in differences):
                raise RuntimeError(f"{name} baseline/reference, candidate/reference, and A/B errors {differences} "
                                   f"exceed {ATOL}")
            errors[name] = max(errors[name], *differences)
        for old, new in zip(a[2:], b[2:], strict=True):
            if not torch.equal(old.view(torch.uint8), new.view(torch.uint8)):
                raise RuntimeError(f"Router parity failed for {old} vs {new}")
        logits = x @ weights["router"].T
        ids = torch.argsort(logits, dim=-1, descending=True, stable=True)[:, :TOP_K]
        if not torch.equal(b[3], ids):
            raise RuntimeError(f"Router indices differ from stable FP32 reference: {b[3]} vs {ids}")
    return dict(errors)


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n")
    temp.replace(path)


def schedule(verified):
    codegen = verified["codegen"]
    calls = {call["call"]: OPS[call["family"]]
             for call in codegen["runtime_binding"]["call_abi"]["kernel_calls"]}
    return [(kernel["entry_symbol"], calls[kernel["calls"][0]]) for kernel in codegen["kernels"]]


def read_profile(directory, schedules):
    path, = directory.glob("PROF_*/mindstudio_profiler_output/op_summary_*.csv")
    graphs = defaultdict(list)
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if row["Model ID"] != "4294967295":
                graphs[row["Device_id"], row["Model ID"]].append(row)
    if len(graphs) != len(schedules) or len({dev for dev, _ in graphs}) != 1:
        raise RuntimeError(f"Expected paired graphs on one device in {path}")
    runs = {}
    for rows in graphs.values():
        rows.sort(key=lambda row: Decimal(row["Task Start Time(us)"]))
        names = [row["Op Name"] for row in rows]
        label, = (label for label, steps in schedules.items()
                  if names == [name for name, _ in steps] * (WARMUP + REPLAYS))
        by_op = defaultdict(list)
        for row, (_, op) in zip(rows[WARMUP * len(schedules[label]):], schedules[label] * REPLAYS, strict=True):
            duration = float(row["Task Duration(us)"])
            if not math.isfinite(duration) or duration <= 0:
                raise RuntimeError(f"Invalid task duration for {label} in {path}")
            by_op[op].append(duration)
        runs[label] = {op: math.fsum(times) / (REPLAYS * 1000) for op, times in by_op.items()}
    if runs.keys() != schedules.keys():
        raise RuntimeError(f"Incomplete graph coverage in {path}")
    return runs, path, int(next(iter(graphs))[0])


def profile(evidence, artifacts, schedules, baseline_helper):
    pairs, paths = [], []
    profiler_device = None
    for index in range(3):
        directory = evidence / f"run-{index + 1}"
        directory.mkdir()
        order = tuple(artifacts.values())
        if index % 2:
            order = order[::-1]
        argv = ["msprof", f"--output={directory}", "--task-time=on", "--ai-core=off",
                sys.executable, str(Path(__file__).resolve()), "--worker", *map(str, order),
                "--baseline", str(artifacts["baseline"]), "--baseline-helper", str(baseline_helper)]
        print(shlex.join(argv), flush=True)
        with (directory / "msprof.log").open("w") as log:
            subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, check=True)
        values, path, device = read_profile(directory, schedules)
        if profiler_device is not None and profiler_device != device:
            raise RuntimeError("Profiling device changed between runs")
        profiler_device = device
        pairs.append(values)
        paths.append(path)
        print(json.dumps(values), flush=True)
    return pairs, paths, profiler_device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-baseline", action="store_true", help="Build before applying the split-K change.")
    parser.add_argument("--baseline", type=Path, help="Baseline artifact built from the same fixture.")
    parser.add_argument("--baseline-helper", type=Path, help="Shared-expert helper used to build the baseline.")
    parser.add_argument("--worker", type=Path, nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        import torch

        with ExitStack() as stack:
            graphs = [
                stack.enter_context(captured(artifact, args.baseline_helper if artifact == args.baseline else None))[0]
                for artifact in args.worker
            ]
            for _ in range(WARMUP + REPLAYS):
                for graph in graphs:
                    graph.replay()
            torch.npu.synchronize()
        return
    job = Path(os.environ["FLAGMEGA_JOB_DIR"]).resolve()
    evidence = Path(mkdtemp(prefix="shared-router-", dir=job))
    weights = fixture(evidence)
    if args.build_baseline:
        import flagmega.codegen.triton.renderers.quantized.ascend_shared_expert_planar as helper

        artifact, _, _ = build(evidence, "baseline")
        copyfile(helper.__file__, evidence / HELPER_FILE)
        print(artifact, flush=True)
        return
    if args.baseline is None:
        parser.error("--build-baseline or --baseline required")
    baseline = args.baseline.resolve()
    baseline_helper = args.baseline_helper or baseline.parent / HELPER_FILE
    fixture_digest = sha256((evidence / "fixture.gguf").read_bytes()).hexdigest()
    if sha256((baseline.parent / "fixture.gguf").read_bytes()).hexdigest() != fixture_digest:
        raise RuntimeError("Baseline and candidate fixture bytes differ.")
    best, _ = verify(evidence, "baseline", baseline)
    baseline_calls = best["codegen"]["runtime_binding"]["call_abi"]["kernel_calls"]
    baseline_layouts = {call["family"]: (call["parameters"].get("planar_q4_0_layout"),
                                        call["parameters"].get("planar_q4_0_tile_n")) for call in baseline_calls}
    if (baseline_layouts.get("swiglu_block_scaled_matmul") != ("matrix", None)
            or baseline_layouts.get("gated_residual_inject") != ("tiled_transposed_f16_codes", 64)):
        raise RuntimeError("Build the baseline with the original g004 shared-expert layouts.")
    candidate, verified, candidate_analysis = build(evidence, "candidate")
    if candidate_analysis["findings"]:
        raise RuntimeError(f"Structural findings in {evidence / 'candidate-analyze.json'}")
    schedules = {"baseline": schedule(best), "candidate": schedule(verified)}
    if len(schedules["baseline"]) != 4 or len(schedules["candidate"]) != 5:
        raise RuntimeError(f"Expected one baseline and two candidate SwiGLU launches, with two router phases in each: {schedules}")
    artifacts = {"baseline": baseline, "candidate": candidate}
    errors = check_parity(*artifacts.values(), weights, baseline_helper=baseline_helper)
    print(f"Bitwise router parity and max_abs_err={errors}", flush=True)
    pairs, paths, profiler_device = profile(evidence, artifacts, schedules, baseline_helper)
    per_op = {
        op: {label: median(pair[label][op] for pair in pairs) for label in artifacts}
        for op in dict.fromkeys(op for _, op in schedules["baseline"])
    }
    measured_ops = ("swiglu_block_scaled_matmul", "gated_residual_inject")
    before = [math.fsum(pair["baseline"][op] for op in measured_ops) for pair in pairs]
    after = [math.fsum(pair["candidate"][op] for op in measured_ops) for pair in pairs]
    limits = dict(zip(measured_ops, (0.022, 0.0169), strict=True))
    improved = median(after) < median(before) and all(
        per_op[op]["candidate"] <= min(per_op[op]["baseline"], limit) for op, limit in limits.items()
    )
    import torch
    import torch_npu
    import triton

    flagtree = distribution("flagtree")
    npu_smi = subprocess.check_output(["npu-smi", "-v"], text=True).strip()
    candidate_calls = verified["codegen"]["runtime_binding"]["call_abi"]["kernel_calls"]
    inject, = (call for call in candidate_calls if call["family"] == "gated_residual_inject")
    inject_tile = inject["parameters"]["planar_q4_0_tile_n"]
    write_json(job / "runs.json", {
        "runs": after, "runs_ms": after, "baseline_runs_ms": before, "unit": "ms",
        "metric": "latency_ms", "direction": "lower", "boundary": BOUNDARY,
        "warmup_replays_per_graph": WARMUP, "replays_per_graph": REPLAYS, "inject_tile_n": inject_tile,
        "inject_layout": inject["parameters"]["planar_q4_0_layout"],
        "per_pair_per_op_ms": pairs, "profiles": [str(path.relative_to(job)) for path in paths],
        "max_abs_err": errors, "bitwise_router_parity": True,
        "environment": {
            "target": TARGET, "hardware": torch.npu.get_device_name(0), "device": DEVICE,
            "profiler_device_id": profiler_device,
            "ascend_rt_visible_devices": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
            "cann": "9.0.1", "flagtree": flagtree.version, "triton": triton.__version__,
            "flagtree_install": json.loads(flagtree.read_text("direct_url.json") or "{}"),
            "npu_smi": npu_smi,
            "torch": torch.__version__, "torch_npu": torch_npu.__version__,
            "flagmega_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        },
        "artifact_sha256": sha256((candidate / "artifact.json").read_bytes()).hexdigest(),
        "baseline_artifact_sha256": sha256((artifacts["baseline"] / "artifact.json").read_bytes()).hexdigest(),
        "baseline_helper_sha256": sha256(baseline_helper.read_bytes()).hexdigest(),
        "fixture_sha256": fixture_digest,
        "command": shlex.join([sys.executable, *sys.argv]),
    })
    result = {
        "status": "succeeded" if improved else "failed",
        "numerics": "pass", "runs_file": "runs.json",
        "median_ms": median(after), "baseline_ms": median(before), "per_op_ab_ms": per_op,
        "target_ms": TARGET_MS, "target_met": median(after) <= TARGET_MS,
        "inject_tile_n": inject_tile,
        "artifact": str(candidate), "baseline_artifact": str(artifacts["baseline"]),
        "files": [
            "src/flagmega/passes/tir/canonicalize_planar_q4_weights.py",
            "src/flagmega/codegen/triton/renderers/quantized/ascend_shared_expert_planar.py",
            "src/flagmega/codegen/triton/renderers/quantized/swiglu_block_scaled_matmul_renderer.py",
            "src/flagmega/codegen/triton/kernels/quantized/swiglu_block_scaled_matmul/platforms/ascend/c220/q4_0_planar.py.jinja",
            "src/flagmega/codegen/triton/renderers/residual/gated_residual_inject_renderer.py",
            "src/flagmega/codegen/triton/kernels/residual/gated_residual_inject/platforms/ascend/c220/q4_0_planar.py.jinja",
            "src/flagmega/codegen/triton/candidates/quantized/swiglu_block_scaled_matmul.py",
            "src/flagmega/codegen/triton/programs/kernel_programs.py",
            "src/flagmega/targets/ascend/machine.py",
            "tests/compiler/test_ascend_g004_shared_expert_and_router.py",
            str(Path(__file__).resolve().relative_to(Path.cwd())),
        ],
    }
    write_json(job / "result.json", result)
    print(json.dumps(result, indent=2), flush=True)
    if not improved:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
