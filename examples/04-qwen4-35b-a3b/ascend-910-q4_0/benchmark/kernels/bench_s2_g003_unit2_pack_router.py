#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare batch-one QSA projections and router in paired Ascend NPUGraphs."""

import argparse
from collections import defaultdict
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import csv
from decimal import Decimal
from hashlib import sha256
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import shlex
from statistics import median
import subprocess
import sys
from tempfile import mkdtemp

TARGET = "ascend-910"
TOPOLOGY = "ascend-910c-24aic"
WIDTH, EXPERTS, ROUTES = 2048, 256, 8
DENSE_WIDTHS = (128, 512)
Q4_WIDTHS = (8192, 512, 512)
REPLAYS = 20
ATOL = 5e-4
BOUNDARY = "sum of msprof op_summary device task durations per batch-one NPUGraph replay"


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


def fixture(directory):
    import gguf
    import torch

    rng = torch.Generator().manual_seed(220)
    writer = gguf.GGUFWriter(directory / "fixture.gguf", arch="qwen3")
    writer.add_embedding_length(WIDTH)
    writer.add_feed_forward_length(WIDTH)
    writer.add_block_count(1)
    writer.add_head_count(4)
    writer.add_context_length(128)
    writer.add_tensor("token_embd.weight", torch.zeros((1, WIDTH)).numpy())
    router = torch.randn((EXPERTS, WIDTH), generator=rng) / math.sqrt(WIDTH)
    writer.add_tensor("router", router.numpy())
    for index, size in enumerate(DENSE_WIDTHS):
        weight = (torch.randn((size, WIDTH), generator=rng) * 0.001).bfloat16().view(torch.uint8)
        writer.add_tensor(f"dense_{index}", weight.numpy(), raw_dtype=gguf.GGMLQuantizationType.BF16)
    for index, size in enumerate(Q4_WIDTHS):
        scales = torch.full((size, WIDTH // 32, 1), 0.00025, dtype=torch.float16)
        codes = torch.randint(0, 256, (size, WIDTH // 32, 16), dtype=torch.uint8, generator=rng)
        weight = torch.cat((scales.view(torch.uint8), codes), dim=-1).reshape(size, -1)
        writer.add_tensor(f"quantized_{index}", weight.numpy(), raw_dtype=gguf.GGMLQuantizationType.Q4_0)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def source(path, stage):
    from flagmega import ir

    class Composite(ir.Module):
        def forward(self):
            f = ir.F
            x = self.input("x", ir.tensor_type("float32", (1, WIDTH)))

            def weight(name, dtype, shape):
                return self.weight(name, ir.tensor_type(dtype, shape), source="fixture.gguf", key=name)

            router = f.math.matmul(x, weight("router", "float32", (EXPERTS, WIDTH)), transpose_b=True)
            routing_metadata = None
            if stage == "call_invariants_hoisted":
                routing_metadata = {
                    "execution_mesh": ir.ExecutionMesh.fixed((1,), axes=("b",)).to_data(),
                    "kernel_program_kind": "ordinary",
                }
            routes = f.nn.staged_routing(
                router, f.builtin.none(), k=ROUTES, index_dtype="int64", metadata=routing_metadata)
            projections = []
            for index, size in enumerate(DENSE_WIDTHS):
                name = f"dense_{index}"
                projections.append(f.math.matmul(x, weight(name, "bfloat16", (size, WIDTH)), transpose_b=True,
                                                 round_product=True, name=f"{name}_projection"))
            for index, size in enumerate(Q4_WIDTHS):
                name = f"quantized_{index}"
                shape = (size, WIDTH // 32)
                packed = weight(name, "uint8", (size, shape[1] * 18))
                scales = f.builtin.splat_const(ir.tensor_type("float32", shape), 1.0)
                projections.append(f.math.block_scaled_matmul(
                    x, packed, scales, weight_encoding="Q4_0", weight_block_n=1, weight_block_k=32,
                    name=f"{name}_projection"))
            # Use the same headwise normalization and rotary consumer as QSA.
            head = 128
            affine = f.builtin.splat_const(ir.tensor_type("float32", (head,)), 1.0)
            cos = f.builtin.splat_const(ir.tensor_type("float32", (1, 1, head)), 0.8)
            sin = f.builtin.splat_const(ir.tensor_type("float32", (1, 1, head)), 0.6)
            outputs = []
            for projection, size in zip(projections, (*DENSE_WIDTHS, *Q4_WIDTHS), strict=True):
                heads = f.tensors.reshape(projection, (1, size // head, head))
                norm = f.nn.rms_norm_rope(heads, affine, cos, sin, epsilon=1.0, rotary_dim=head)
                outputs.append(f.tensors.reshape(norm, (1, size)))
            self.function("main", (x,), (*f.tensors.get_items(routes, 0, 1), *outputs))

    ir.emit_module(Composite(dialect="high_level", stage=stage, entry="main").build(), path)


def build(evidence, label, *, verify_boundaries=True):
    # The baseline starts after Ascend's pre-vectorization rewrites. All later
    # stages, checkpoint bytes, and runtime inputs are shared with the candidate.
    stage = "call_invariants_hoisted" if label == "baseline" else "dense_routing_formed"
    checkpoint = evidence / f"{label}.py"
    source(checkpoint, stage)
    cli(evidence, f"{label}-source", "verify", checkpoint, "--expect-stage", stage,
        "--expect-dialect", "high_level")
    artifact = evidence / label
    report = cli(evidence, f"{label}-compile", "compile", "--input", checkpoint, "--checkpoint", evidence / "fixture.gguf",
                 "--target", TARGET, "--topology", TOPOLOGY, "--emit-executable", "--output", artifact,
                 "--dump-stages", "all" if verify_boundaries else "none")
    if verify_boundaries:
        manifest = Path(report["stage_evidence"])
        for item in json.loads(manifest.read_text())["stages"]:
            cli(evidence, f"{label}-verify-{item['stage']}", "verify", manifest.parent / item["checkpoint"],
                "--expect-stage", item["stage"], "--expect-dialect", item["dialect"])
    verified = cli(evidence, f"{label}-artifact-verify", "artifact", "verify", artifact)["artifact"]
    analysis = cli(evidence, f"{label}-analyze", "analyze", "--artifact", artifact)["analysis"]
    return artifact, verified, analysis


def input_samples(torch):
    rng = torch.Generator().manual_seed(64)
    return [torch.randn((1, WIDTH), generator=rng) for _ in range(4)] + [torch.zeros((1, WIDTH))]


@contextmanager
def captured(artifact):
    import torch
    import torch_npu  # Registers the NPU backend.

    from flagmega.runtime import load

    device = "npu:0"
    x = input_samples(torch)[0].to(device)
    outputs = [torch.empty((1, ROUTES), device=device, dtype=dtype)
               for dtype in (torch.float32, torch.int64)]
    outputs.extend(torch.empty((1, size), device=device) for size in (*DENSE_WIDTHS, *Q4_WIDTHS))
    runtime = load(artifact, device=device)
    try:
        args = (x, *outputs)
        runtime.prepare(*args)
        runtime.run_into(*args)
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            runtime.run_into(*args)
        yield torch, torch_npu, graph, x, outputs, runtime
    finally:
        runtime.close()


def check_parity(artifacts):
    results = {}
    for label, artifact in artifacts.items():
        with captured(artifact) as (torch, torch_npu, graph, x, outputs, runtime):
            environment = {
                "gpu": torch.npu.get_device_name(0),
                "flagtree": version("flagtree"),
                "torch": torch.__version__,
                "torch_npu": torch_npu.__version__,
                "cann": "9.0.1",
                "ascend_rt_visible_devices": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
                "flagmega_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            }
            results[label] = []
            for sample in input_samples(torch):
                x.copy_(sample)
                graph.replay()
                torch.npu.synchronize()
                results[label].append([tensor.cpu() for tensor in outputs])

            if label == "candidate":
                # Leave a non-owner tile one epoch behind to exercise local
                # recomputation on an input with distinct router scores.
                flags, = (value for key, value in runtime.diagnostic_workspace().items()
                          if key.endswith(".workspace.router_flags"))
                flags[8:16].sub_(1)
                x.copy_(input_samples(torch)[0])
                graph.replay()
                torch.npu.synchronize()
                for result, reference in zip(outputs[:2], results[label][0][:2], strict=True):
                    if not torch.equal(result.cpu().view(torch.uint8), reference.view(torch.uint8)):
                        raise RuntimeError("Router recomputation differs bitwise from the parallel projection")
    errors = []
    for before, after in zip(results["baseline"], results["candidate"], strict=True):
        if any(not torch.equal(before[i].view(torch.uint8), after[i].view(torch.uint8)) for i in (0, 1)):
            raise RuntimeError("Router weights or expert indices differ bitwise")
        errors.extend((a - b).abs().max().item() for a, b in zip(before[2:], after[2:], strict=True))
    if any(not math.isfinite(value) or value > ATOL for value in errors):
        raise RuntimeError(f"Projection errors exceed {ATOL}: {errors}")
    return max(errors), environment


def profile(directory, schedules):
    path, = directory.glob("PROF_*/mindstudio_profiler_output/op_summary_*.csv")
    graphs = defaultdict(list)
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if row["Model ID"] != "4294967295":
                graphs[row["Device_id"], row["Model ID"]].append(row)
    if len(graphs) != len(schedules) or len({device for device, _ in graphs}) != 1:
        raise RuntimeError(f"Expected both graphs on the same device in {path}")
    runs = {}
    for rows in graphs.values():
        rows.sort(key=lambda row: Decimal(row["Task Start Time(us)"]))
        names = [row["Op Name"] for row in rows]
        label, = (label for label, symbols in schedules.items() if names == symbols * REPLAYS)
        durations = [float(row["Task Duration(us)"]) for row in rows]
        if any(not math.isfinite(value) or value <= 0 for value in durations):
            raise RuntimeError(f"Invalid task durations for {label} in {path}")
        runs[label] = math.fsum(durations) / (REPLAYS * 1000)
    if runs.keys() != schedules.keys():
        raise RuntimeError(f"Missing paired timings in {path}")
    return runs, path, int(next(iter(graphs))[0])


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        for artifact in args.worker:
            with captured(artifact) as (torch, _, graph, _, _, _):
                for _ in range(REPLAYS):
                    graph.replay()
                torch.npu.synchronize()
        return

    job = Path(os.environ["FLAGMEGA_JOB_DIR"]).resolve()
    evidence = Path(mkdtemp(prefix="pack-router-", dir=job))
    fixture(evidence)
    artifacts, schedules = {}, {}
    for label in ("baseline", "candidate"):
        artifact, manifest, analysis = build(evidence, label)
        artifacts[label] = artifact
        schedules[label] = [kernel["entry_symbol"] for kernel in manifest["codegen"]["kernels"]]
        if label == "candidate" and analysis["findings"]:
            raise RuntimeError(f"Structural findings in {evidence / 'candidate-analyze.json'}")
    if len(schedules["baseline"]) - len(schedules["candidate"]) != 4:
        raise RuntimeError("Expected one fused router and three fewer sibling projection launches")
    error, environment = check_parity(artifacts)
    print(f"Bitwise router parity and projection max_abs_err={error}", flush=True)

    paired_runs, profiles = [], []
    for index in range(3):
        directory = evidence / f"run-{index + 1}"
        directory.mkdir()
        order = tuple(artifacts.values())
        if index % 2:
            order = order[::-1]
        argv = ["msprof", f"--output={directory}", "--task-time=on", "--ai-core=on",
                sys.executable, str(Path(__file__).resolve()), "--worker", *map(str, order)]
        print(shlex.join(argv), flush=True)
        with (directory / "msprof.log").open("w") as log:
            subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, check=True)
        times, report, device = profile(directory, schedules)
        if environment.setdefault("profiler_device_id", device) != device:
            raise RuntimeError("Profiling device changed between runs")
        paired_runs.append(times)
        profiles.append(str(report.relative_to(job)))
    before = [run["baseline"] for run in paired_runs]
    after = [run["candidate"] for run in paired_runs]
    write_json(job / "runs.json", {
        "runs": after, "runs_ms": after, "baseline_runs_ms": before, "unit": "ms", "metric": "latency_ms",
        "direction": "lower", "boundary": BOUNDARY, "environment": environment, "profiles": profiles,
        "projection_max_abs_err": error, "bitwise_router_parity": True, "bitwise_router_recomputation": True,
        "artifact_sha256": sha256((artifacts["candidate"] / "artifact.json").read_bytes()).hexdigest(),
        "baseline_artifact_sha256": sha256((artifacts["baseline"] / "artifact.json").read_bytes()).hexdigest(),
        "command": shlex.join([sys.executable, *sys.argv]),
    })
    result = {
        "status": "succeeded", "numerics": "pass", "runs_file": "runs.json", "median_ms": median(after),
        "baseline_ms": median(before), "launches_before": len(schedules["baseline"]),
        "launches_after": len(schedules["candidate"]), "artifact": str(artifacts["candidate"]),
        "baseline_artifact": str(artifacts["baseline"]),
        "files": [
            "docs/reference/stages.md",
            "src/flagmega/passes/graph/moe/form_router_staged_topk.py",
            "src/flagmega/passes/graph/matmul/pack_sibling_projections.py",
            "src/flagmega/codegen/triton/candidates/moe/staged_routing.py",
            "src/flagmega/codegen/triton/renderers/moe/routing_renderer.py",
            "src/flagmega/codegen/triton/kernels/moe/staged_routing/platforms/ascend/c220/router_topk.py.jinja",
            "src/flagmega/codegen/triton/kernels/moe/staged_routing/platforms/ascend/c220/vector_topk.py.jinja",
            "src/flagmega/targets/ascend/machine.py",
            "src/flagmega/stages.py",
            "src/flagmega/targets/ascend_910.py",
            "tests/compiler/test_ascend_g003_router_and_packing.py",
            str(Path(__file__).resolve().relative_to(Path.cwd())),
        ],
    }
    write_json(job / "result.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
