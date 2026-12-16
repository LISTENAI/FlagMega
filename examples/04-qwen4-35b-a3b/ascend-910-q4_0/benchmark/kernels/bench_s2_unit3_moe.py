#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compile and profile a batch-one Qwen4 MoE shared expert, injection and router."""

import argparse
from dataclasses import replace
import csv
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import distribution
import json
import math
import os
from pathlib import Path
import shlex
from statistics import median
import subprocess
import sys
from types import SimpleNamespace

TARGET = "ascend-910"
DEVICE = "npu:0"
HIDDEN = 2048
SHARED = 512
EXPERTS = 256
ROUTES = 8
STREAMS = 4
MAX_ERROR = 5e-4
WARMUPS = 5
ITERATIONS = 20
SCRIPT = Path(__file__).resolve()


def build_graph(*, formed=False):
    from flagmega import ir
    from flagmega.importer.qwen4_moe.decoder import hyper_inject, linear
    from flagmega.ir.ops.math._quantized import BLOCK_BYTES

    class Moe(ir.Module):
        def forward(self):
            def input_row(name, width):
                return self.input(name, ir.tensor_type("float32", (1, width)), id=name)

            def weight(name, n, k, encoding=None):
                width = k // 32 * BLOCK_BYTES[encoding] if encoding else k
                return self.weight(
                    name, ir.tensor_type("uint8" if encoding else "float32", (n, width)),
                    source="weights.gguf", key=name, id=name,
                    metadata={"gguf_encoding": encoding} if encoding else None,
                )

            f = ir.F
            x = input_row("x", HIDDEN)
            routed = input_row("routed", HIDDEN)
            streams = input_row("streams", STREAMS * HIDDEN)
            hc_gates = input_row("hc_gates", STREAMS)
            gate = linear(x, weight("gate_weight", SHARED, HIDDEN, "Q4_0"), name="gate")
            up = linear(x, weight("up_weight", SHARED, HIDDEN, "Q4_0"), name="up")
            glu = f.math.mul(f.math.silu(gate), up, name="glu")
            down = linear(glu, weight("down_weight", HIDDEN, SHARED, "Q4_0"), name="down")
            logit = linear(x, weight("scalar_weight", 1, HIDDEN), name="shared_logit")
            scale = f.tensors.broadcast_to(f.math.sigmoid(logit), shape=(1, HIDDEN))
            merged = f.math.add(routed, f.math.mul(down, scale))
            output = (f.nn.hyper_inject(streams, merged, hc_gates) if formed else
                      hyper_inject(streams, merged, hc_gates, SimpleNamespace(hidden_size=HIDDEN, hc_count=STREAMS)))
            logits = linear(x, weight("router_weight", EXPERTS, HIDDEN), name="router_logits")
            scores, indices = f.tensors.get_items(f.tensors.top_k(f.nn.softmax(logits, axis=-1), k=ROUTES), 0, 1)
            total = f.math.reduce_sum(scores, axes=(-1,), keep_dims=True)
            scores = f.math.div(scores, f.tensors.broadcast_to(total, shape=(1, ROUTES)))
            self.function("main", (x, routed, streams, hc_gates), (output, scores, indices))

    return Moe(dialect="high_level", stage="imported", entry="main").build()


def fixture():
    import torch

    rng = torch.Generator().manual_seed(42)

    def packed(n, k):
        blocks = torch.randint(0, 256, (n, k // 32, 18), dtype=torch.uint8, generator=rng)
        blocks[..., :2] = (torch.randn((n, k // 32, 1), generator=rng) * 0.012).half().view(torch.uint8)
        return blocks.flatten(1)

    weights = {
        "gate_weight": packed(SHARED, HIDDEN),
        "up_weight": packed(SHARED, HIDDEN),
        "down_weight": packed(HIDDEN, SHARED),
        "scalar_weight": torch.randn((1, HIDDEN), generator=rng) * HIDDEN**-0.5,
        "router_weight": torch.randn((EXPERTS, HIDDEN), generator=rng) * HIDDEN**-0.5,
    }
    args = (
        torch.randn((1, HIDDEN), generator=rng) * 0.2,
        torch.randn((1, HIDDEN), generator=rng) * 0.1,
        torch.randn((1, STREAMS * HIDDEN), generator=rng),
        torch.rand((1, STREAMS), generator=rng),
    )
    # Duplicate confidently selected rows to exercise the lower-index tie break.
    weights["router_weight"][:2] = args[0] * 0.05
    return weights, args


def write_checkpoint(path):
    import gguf

    # A recognized GGUF envelope is sufficient for an explicitly supplied IR.
    arch = "dflash"
    writer = gguf.GGUFWriter(path, arch)
    try:
        for key, value in (("embedding_length", HIDDEN), ("feed_forward_length", SHARED),
                           ("block_count", 1), ("attention.head_count", 1),
                           ("attention.head_count_kv", 1), ("attention.key_length", HIDDEN)):
            writer.add_uint32(f"{arch}.{key}", value)
        writer.add_array(f"{arch}.target_layers", [0])
        weights, _ = fixture()
        for name, tensor in weights.items():
            encoding = gguf.GGMLQuantizationType.Q4_0 if tensor.ndim == 2 and tensor.element_size() == 1 else None
            writer.add_tensor(name, tensor.numpy(), raw_dtype=encoding)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
    finally:
        writer.close()


def command(argv, log):
    argv = list(map(str, argv))
    print(shlex.join(argv), flush=True)
    with log.open("w") as stream:
        completed = subprocess.run(argv, stdout=stream, stderr=subprocess.STDOUT)
    if completed.returncode:
        print(log.read_text(), file=sys.stderr)
        raise SystemExit(completed.returncode)


def verify_ir(path, stage, dialect, directory):
    command([sys.executable, "-m", "flagmega", "verify", path, "--expect-stage", stage,
             "--expect-dialect", dialect, "--json"], directory / f"verify-{stage}.json")


def compile_block(directory, *, baseline=False, dump_stages=False):
    from flagmega import ir

    directory.mkdir(parents=True, exist_ok=True)
    cli = [sys.executable, "-m", "flagmega"]
    checkpoint = directory / "weights.gguf"
    write_checkpoint(checkpoint)
    source = ir.emit_module(build_graph(), directory / "imported.py")
    verify_ir(source, "imported", "high_level", directory)
    common = ("--target", TARGET, "--json")
    if baseline:
        pre_fusion = directory / "pre-fusion"
        command([*cli, "resume", "--input", source, "--output", pre_fusion,
                 "--stop-after", "form-hc-pre", "--dump-stages", "none", *common], directory / "pre-fusion.json")
        pre_ir = pre_fusion / "ir" / "final.py"
        verify_ir(pre_ir, "hc_pre_formed", "high_level", directory)
        # Keep shared-expert and router operations separate in the reference.
        unfused = ir.load_module(pre_ir)
        source = ir.emit_module(replace(
            unfused, stage="shared_expert_and_inject_fused",
            metadata={**unfused.metadata, "router_topk_fusion": False},
        ), directory / "unfused.py")
        verify_ir(source, "shared_expert_and_inject_fused", "high_level", directory)
        proposed = directory / "proposed"
        command([*cli, "resume", "--input", source, "--output", proposed,
                 "--stop-after", "propose-tir", "--dump-stages", "none", *common], directory / "propose.json")
        candidates = proposed / "ir" / "final.py"
        verify_ir(candidates, "selected_tir_variants", "high_level", directory)
        command([*cli, "candidates", candidates, "--json"], directory / "candidates.json")
        candidate_data = json.loads((directory / "candidates.json").read_text())
        point, = (
            point for point in candidate_data["selection_points"]
            if any(item["id"] == "tir.staged_routing.local256" for item in point["alternatives"])
        )
        selection = directory / "baseline-selection.json"
        command([*cli, "select", candidates, "--point", point["id"], "--candidate", "tir.staged_routing.local256",
                 "--rationale", "Preserve the unfused reference routing kernel", "--output", selection, "--json"],
                directory / "select.json")
        source = directory / "selected.py"
        command([*cli, "stage", "lower-tir", "--input", candidates, "--output", source,
                 "--decisions", selection, *common], directory / "selected.json")
        verify_ir(source, "selected_tir", "semantic_tir", directory)
    artifact = directory / "artifact"
    compile_log = directory / "compile.json"
    command([*cli, "resume", "--input", source, "--output", artifact, *common,
             "--checkpoint", checkpoint, "--emit-executable", "--rdata-cache-dir", directory / "rdata-cache",
             "--dump-stages", "all" if dump_stages else "none"], compile_log)
    if dump_stages:
        evidence = Path(json.loads(compile_log.read_text().splitlines()[-1])["stage_evidence"])
        stages = json.loads(evidence.read_text())["stages"]
        with ThreadPoolExecutor(max_workers=4) as executor:
            verifications = [
                executor.submit(verify_ir, evidence.parent / stage["checkpoint"],
                                stage["stage"], stage["dialect"], directory)
                for stage in stages
            ]
            for verification in verifications:
                verification.result()
    verify_ir(artifact / "ir" / "final.py", "bufferized_tir", "bufferized_tir", directory)
    command([*cli, "artifact", "verify", artifact, "--json"], directory / "verify-artifact.json")
    return artifact


def manifest(artifact):
    return json.loads((artifact / "artifact.json").read_text())


def capture(artifact, args):
    import torch
    import torch_npu  # noqa: F401
    from flagmega.runtime import load

    runtime = load(artifact, device=DEVICE)
    outputs = (
        torch.empty((1, STREAMS * HIDDEN), device=DEVICE),
        torch.empty((1, ROUTES), device=DEVICE),
        torch.empty((1, ROUTES), dtype=torch.int64, device=DEVICE),
    )
    args = tuple(value.to(DEVICE) for value in args)
    bindings = (*args, *outputs)
    runtime.prepare(*bindings)
    runtime.run_into(*bindings)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        runtime.run_into(*bindings)
    graph.replay()
    torch.npu.synchronize()
    return runtime, graph, outputs, args


def check(before, after):
    import torch
    from flagmega.ir.ops.math._quantized import decode_native_rows

    weights, args = fixture()
    records = []
    for name, use_zero_input in (("random_with_ties", False), ("all_router_scores_equal", True)):
        inputs = (torch.zeros_like(args[0]), *args[1:]) if use_zero_input else args
        baseline = capture(before, inputs)
        candidate = capture(after, inputs)
        try:
            expected = tuple(tensor.cpu() for tensor in baseline[2])
            actual = tuple(tensor.cpu() for tensor in candidate[2])
            x, routed, streams, hc_gates = inputs
            gate = x @ decode_native_rows(weights["gate_weight"], "Q4_0", logical_k=HIDDEN).T
            up = x @ decode_native_rows(weights["up_weight"], "Q4_0", logical_k=HIDDEN).T
            down = (torch.nn.functional.silu(gate) * up) @ decode_native_rows(
                weights["down_weight"], "Q4_0", logical_k=SHARED).T
            branch = routed + down * (x @ weights["scalar_weight"].T).sigmoid()
            reference = streams + (branch[:, None, :] * hc_gates[:, :, None]).flatten(1)
            torch.testing.assert_close(expected[0], reference, atol=MAX_ERROR, rtol=0)
            torch.testing.assert_close(actual[0], expected[0], atol=MAX_ERROR, rtol=0)
            torch.testing.assert_close(actual[1], expected[1], atol=0, rtol=0)
            torch.testing.assert_close(actual[2], expected[2], atol=0, rtol=0)
            if use_zero_input:
                torch.testing.assert_close(actual[2], torch.arange(ROUTES).reshape(1, ROUTES))
            else:
                torch.testing.assert_close(actual[2][0, :2], torch.tensor([0, 1]))
            records.append({
                "case": name, "max_abs_error": (actual[0] - expected[0]).abs().max().item(),
                "routing_weights_exact": True, "routing_indices_exact": True,
            })
        finally:
            baseline[1].reset()
            candidate[1].reset()
            baseline[0].close()
            candidate[0].close()
    return records


def profile_worker(artifacts):
    import torch

    _, args = fixture()
    # Keep both models alive so CANN cannot reuse a profiled graph's model ID.
    captures = []
    try:
        for artifact in artifacts:
            bound = capture(artifact, args)
            captures.append(bound)
            for _ in range(WARMUPS + ITERATIONS):
                bound[1].replay()
            torch.npu.synchronize()
    finally:
        for runtime, graph, _, _ in captures:
            graph.reset()
            runtime.close()


def entry_symbols(artifact):
    return [kernel["entry_symbol"] for kernel in manifest(artifact)["codegen"]["kernels"]]


def read_profile(directory, artifacts):
    from decimal import Decimal

    summaries = sorted(directory.glob("PROF_*/mindstudio_profiler_output/op_summary_*.csv"))
    if not summaries:
        raise RuntimeError(f"No msprof operator summary in {directory}")
    rows = []
    for summary in summaries:
        with summary.open(newline="", encoding="utf-8-sig") as stream:
            rows.extend(csv.DictReader(stream))
    rows.sort(key=lambda row: Decimal(row["Task Start Time(us)"].strip()))
    symbols = [entry_symbols(artifact) for artifact in artifacts]
    all_symbols = set().union(*map(set, symbols))
    tasks = [row for row in rows if row["Op Name"] in all_symbols]
    if len(tasks) == 0:
        raise RuntimeError(f"No FlagMega device tasks in {summaries}")
    if {task["Device_id"].strip() for task in tasks} != {os.environ["ASCEND_RT_VISIBLE_DEVICES"]}:
        raise RuntimeError(f"Unexpected device IDs in {summaries}")
    results = []
    cursor = 0
    for expected in symbols:
        launches = len(expected)
        # One eager warmup and one initial graph replay before measured replays.
        count = (2 + WARMUPS + ITERATIONS) * launches
        window = tasks[cursor:cursor + count]
        if [task["Op Name"] for task in window] != expected * (2 + WARMUPS + ITERATIONS):
            raise RuntimeError(f"Unexpected FlagMega device task sequence in {summaries}")
        cursor += count
        measured = window[-ITERATIONS * launches:]
        durations = [float(task["Task Duration(us)"]) for task in measured]
        if not all(math.isfinite(duration) and duration > 0 for duration in durations):
            raise RuntimeError(f"Invalid device task duration in {summaries}")
        results.append({
            "latency_ms": math.fsum(durations) / ITERATIONS / 1000,
            "kernel_ms": {symbol: math.fsum(durations[index::launches]) / ITERATIONS / 1000
                          for index, symbol in enumerate(expected)},
            "routing_ms": math.fsum(durations[launches - 1::launches]) / ITERATIONS / 1000,
            "launches": launches,
        })
    if cursor != len(tasks):
        raise RuntimeError(f"Unaccounted FlagMega tasks in {summaries}")
    return {"summaries": list(map(str, summaries)), "before": results[0], "after": results[1]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=os.environ.get("FLAGMEGA_JOB_DIR"))
    parser.add_argument("--worker", type=Path, nargs=2, help=argparse.SUPPRESS)
    parser.add_argument("--compile-only", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--baseline", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--all-boundaries", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--artifacts", type=Path, nargs=2, metavar=("BASELINE", "CANDIDATE"))
    args = parser.parse_args()
    if args.worker:
        profile_worker(args.worker)
        return
    if args.compile_only:
        compile_block(args.compile_only, baseline=args.baseline, dump_stages=args.all_boundaries)
        return
    if args.output_dir is None or not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").isdecimal():
        parser.error("Set one leased ASCEND_RT_VISIBLE_DEVICES ID and FLAGMEGA_JOB_DIR or --output-dir")

    import torch
    import torch_npu
    from tempfile import mkdtemp

    job = args.output_dir.resolve()
    job.mkdir(parents=True, exist_ok=True)
    evidence = Path(mkdtemp(prefix="moe-", dir=job))
    command(["npu-smi", "info"], evidence / "device.log")
    if args.artifacts:
        artifacts = args.artifacts
        for index, artifact in enumerate(artifacts):
            command([sys.executable, "-m", "flagmega", "artifact", "verify", artifact, "--json"],
                    evidence / f"verify-artifact-{index}.json")
    else:
        artifacts = (compile_block(evidence / "before", baseline=True),
                     compile_block(evidence / "after", dump_stages=bool(os.environ.get("FLAGMEGA_JOB_DIR"))))
    parity = check(*artifacts)
    print(json.dumps(parity), flush=True)
    trials = []
    for index in range(1, 4):
        run = evidence / f"run-{index}"
        run.mkdir()
        command(["msprof", f"--output={run}", "--task-time=on", "--ai-core=on", sys.executable,
                 SCRIPT, "--worker", *artifacts], run / "msprof.log")
        trial = read_profile(run, artifacts)
        trials.append(trial)
        print(json.dumps(trial), flush=True)
    hardware = torch.npu.get_device_properties(DEVICE)
    flagtree = distribution("flagtree")
    driver_info = Path("/usr/local/Ascend/driver/version.info")
    driver = next((line.partition("=")[2] for line in driver_info.read_text().splitlines()
                   if line.startswith("Version=")), None) if driver_info.is_file() else None
    runs = [trial["after"]["latency_ms"] for trial in trials]
    baseline_runs = [trial["before"]["latency_ms"] for trial in trials]
    result = {
        "status": "succeeded", "numerics": "pass", "runs_file": "runs.json",
        "median_ms": median(runs), "baseline_ms": median(baseline_runs),
        "launches_before": trials[0]["before"]["launches"], "launches_after": trials[0]["after"]["launches"],
        "files": [
            "docs/reference/stages.md",
            "src/flagmega/codegen/triton/candidates/moe/staged_routing.py",
            "src/flagmega/codegen/triton/candidates/quantized/swiglu_block_scaled_matmul.py",
            "src/flagmega/codegen/triton/renderers/residual/gated_residual_inject_renderer.py",
            "src/flagmega/codegen/triton/programs/kernel_programs.py",
            "src/flagmega/codegen/triton/kernels/residual/gated_residual_inject/platforms/ascend/c220/q4_0_planar.py.jinja",
            "src/flagmega/codegen/triton/kernels/moe/staged_routing/platforms/ascend/c220/vector_topk.py.jinja",
            "src/flagmega/codegen/triton/kernels/quantized/swiglu_block_scaled_matmul/platforms/ascend/c220/q4_0_planar.py.jinja",
            "src/flagmega/codegen/triton/renderers/moe/routing_renderer.py",
            "src/flagmega/codegen/triton/renderers/quantized/swiglu_block_scaled_matmul_renderer.py",
            "src/flagmega/ir/functional.py",
            "src/flagmega/ir/ops/nn/residual/gated_residual_inject.py",
            "src/flagmega/ir/ops/nn/quantized/swiglu_block_scaled_matmul.py",
            "src/flagmega/passes/graph/residual/form_hyper_inject.py",
            "src/flagmega/passes/graph/residual/fuse_shared_expert_and_inject.py",
            "src/flagmega/passes/tir/canonicalize_planar_q4_weights.py",
            "src/flagmega/stages.py",
            "src/flagmega/targets/ascend/machine.py",
            "src/flagmega/targets/ascend_910.py",
            "tests/compiler/test_ascend_moe_shared_inject.py",
            str(SCRIPT.relative_to(SCRIPT.parents[5])),
        ],
        "artifacts": list(map(str, artifacts)), "evidence": str(evidence),
    }
    timings = {
        "runs": runs, "runs_ms": runs, "baseline_runs_ms": baseline_runs, "unit": "ms",
        "environment": {
            "gpu": hardware.name, "driver": driver or (evidence / "device.log").read_text().splitlines()[1].split()[2],
            "visible_device": os.environ["ASCEND_RT_VISIBLE_DEVICES"], "vector_cores": hardware.vector_core_num,
            "torch": torch.__version__, "torch_npu": torch_npu.__version__, "flagtree": flagtree.version,
            "flagtree_build": json.loads(flagtree.read_text("direct_url.json") or "{}"),
            "flagmega_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        },
        "target": TARGET, "boundary": "mean sum of device task durations per batch-one NPUGraph replay",
        "iterations": ITERATIONS, "warmups": WARMUPS, "trials": trials, "numerics": parity,
    }
    for filename, data in (("runs.json", timings), ("result.json", result)):
        (job / filename).write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
