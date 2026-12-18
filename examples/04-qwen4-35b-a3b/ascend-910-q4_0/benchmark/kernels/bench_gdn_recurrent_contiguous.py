#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compile, check, and profile the batch-one Ascend GDN recurrence."""

import argparse
import csv
from decimal import Decimal
from functools import partial
from importlib import metadata, util
import json
import math
import os
from pathlib import Path
import re
import shlex
from statistics import mean, median
import subprocess
import sys
from tempfile import mkdtemp
import traceback

TARGET = "ascend-910"
DEVICE = "npu:0"
BASELINE_SYMBOL = "flagmega_main_program_10_ascend_rows_0"
BOUNDARY = "sum of msprof-visible device task durations per graph, batch one"
WARMUPS, ITERATIONS, RUNS = 10, 20, 3
HEADS, KEY_HEADS, KEY_DIM, VALUE_DIM, PROJECTION_DIM = 32, 16, 128, 128, 2048
TOLERANCE = 1e-5
UB_LIMIT_BYTES = 192 * 1024
IMPLEMENTATION = "tir.gdn_recurrent.ascend_contiguous"
SWEEP = ((32, 1, ""), (32, 2, "_s2"), (64, 1, "_v64"), (64, 2, "_v64_s2"), (128, 1, "_v128"))
ATTRS = dict(
    num_value_heads=HEADS, num_key_heads=KEY_HEADS, key_head_dim=KEY_DIM, value_head_dim=VALUE_DIM,
    epsilon=9.999999974752427e-07, qk_norm_mode="add", qk_norm_epsilon=1e-6,
    round_normalized_qk=False, round_beta=False, round_core=False,
    gate_math_mode="accurate", norm_math_mode="accurate", output_gate="sigmoid", value_head_order="tiled",
    b_weight_encoding="Q4_0", a_weight_encoding="Q4_0", packed_projection_q8_1=True,
)
SEEDS = (1751, 7963)


def write_json(path, data):
    staging = path.with_suffix(".tmp")
    staging.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    staging.replace(path)


def command(log, *argv):
    argv = [str(arg) for arg in argv]
    log.with_suffix(".command").write_text(shlex.join(argv) + "\n")
    with log.open("w") as out, log.with_suffix(".stderr").open("w") as err:
        completed = subprocess.run(argv, stdout=out, stderr=err)
    if completed.returncode == 30:
        raise SystemExit(30)
    if completed.returncode:
        raise RuntimeError(f"Command exited {completed.returncode}: {shlex.join(argv)}\n"
                           f"{log.read_text()[-4000:]}\n{log.with_suffix('.stderr').read_text()[-4000:]}")


def fixture(seed):
    import torch

    from flagmega import ir
    from flagmega.ir.schemas.states.gdn import GatedDeltaNetStateConfig
    from flagmega.runtime.states.gdn import create_gdn_state

    config = GatedDeltaNetStateConfig(1, KEY_HEADS, HEADS, KEY_DIM, VALUE_DIM, 4, PROJECTION_DIM,
                                     activation_dtype=ir.DType.FLOAT32)
    generator = torch.Generator().manual_seed(seed)

    def normal(shape, scale):
        return torch.randn(shape, generator=generator) * scale

    def packed_weight():
        blocks = (HEADS, PROJECTION_DIM // 32)
        scales = normal(blocks, 0.025).half()
        codes = torch.randint(0, 256, (*blocks, 16), dtype=torch.uint8, generator=generator)
        return torch.cat((scales.view(torch.uint8).reshape(*blocks, 2), codes), dim=2).flatten(1)

    state = create_gdn_state(config)
    state.recurrent.copy_(normal(state.recurrent.shape, 0.1))
    projection = normal((1, PROJECTION_DIM), 0.25)
    projection[:, :32] = 0
    return config, {
        "state": state, "qkv": normal((1, config.conv_dim), 0.25),
        "z": normal((1, HEADS * VALUE_DIM), 0.5), "projection_input": projection,
        "b_weight": packed_weight(), "a_weight": packed_weight(),
        "a_log": normal((HEADS,), 0.25), "dt_bias": normal((HEADS,), 0.25),
        "norm_weight": 1 + normal((VALUE_DIM,), 0.2),
    }


def emit_graph(path):
    from flagmega import ir

    config, values = fixture(SEEDS[0])
    types = {name: config.ref_type if name == "state" else
             ir.tensor_type(str(value.dtype).removeprefix("torch."), value.shape)
             for name, value in values.items()}

    class Graph(ir.Module):
        def forward(self):
            inputs = {name: self.input(name, type_, id=name) for name, type_ in types.items()}
            result = ir.F.nn.gated_delta_net_recurrent_core(**inputs, **ATTRS, name="recurrent")
            self.function("main", tuple(inputs.values()), (ir.F.tensors.get_item(result, 0),))

    graph = Graph(dialect="high_level", stage="imported", entry="main",
                  metadata={"gdn_recurrent_autobuffer": True}).build()
    ir.emit_module(graph, path)


def build_artifacts(directory):
    imported = directory / "imported.py"
    emit_graph(imported)
    command(directory / "verify-imported.json", "flagmega", "verify", imported,
            "--expect-stage", "imported", "--expect-dialect", "high_level", "--json")
    proposal = directory / "proposals"
    compile_args = ("--target", TARGET, "--codegen-backend", "triton", "--json")
    command(directory / "propose.json", "flagmega", "resume", "--input", imported, "--output", proposal,
            "--stop-after", "selected_tir_variants", "--dump-stages", "none", *compile_args)
    candidates = proposal / "ir" / "final.py"
    command(directory / "verify-proposals.json", "flagmega", "verify", candidates,
            "--expect-stage", "selected_tir_variants", "--expect-dialect", "high_level", "--json")
    for tile, stages, suffix in SWEEP:
        name = f"v{tile}-s{stages}"
        path = directory / name
        path.mkdir()
        decisions, selected, artifact = path / "selection.json", path / "selected.py", path / "artifact"
        implementation = IMPLEMENTATION + suffix
        command(path / "select.json", "flagmega", "select", candidates, "--point", "tir.recurrent",
                "--candidate", implementation, "--output", decisions, "--rationale", "Measure the UB tile and pipeline depth",
                "--json")
        command(path / "lower.json", "flagmega", "stage", "lower-tir", "--input", candidates, "--decisions",
                decisions, "--output", selected, *compile_args)
        command(path / "verify-lowered.json", "flagmega", "verify", selected,
                "--expect-stage", "selected_tir", "--expect-dialect", "semantic_tir", "--json")
        command(path / "compile.json", "flagmega", "resume", "--input", selected, "--output", artifact,
                "--emit-executable", "--dump-stages", "none", *compile_args)
        command(path / "verify-artifact.json", "flagmega", "artifact", "verify", artifact, "--json")
        yield {"name": name, "tile_v": tile, "num_stages": stages, "implementation": implementation,
               "artifact": str(artifact)}


def load_program(artifact, entry_symbol=None):
    package = json.loads((artifact / "artifact.json").read_text())["codegen"]
    if entry_symbol is None:
        kernel, = package["kernels"]
        entry_symbol = kernel.get("entry_symbol", kernel["symbol"])
    else:
        kernel = next(k for k in package["kernels"] if k.get("entry_symbol", k["symbol"]) == entry_symbol)
    source = next(entry["source"] for entry in package["program_sources"] if entry["symbol"] == entry_symbol)
    spec = util.spec_from_file_location(entry_symbol, artifact / source)
    module = util.module_from_spec(spec)
    spec.loader.exec_module(module)
    program = getattr(module, entry_symbol)
    if kernel["grid"] != [HEADS, 1, 1] or kernel["requires_grid_wide_sync"]:
        raise RuntimeError(f"Unexpected GDN grid or synchronization in {artifact}")
    return package, kernel, program


def prepare(artifact, values, *, baseline=False):
    import torch

    package, kernel, program = load_program(artifact, BASELINE_SYMBOL if baseline else None)
    binding = package["runtime_binding"]
    values = values.copy()
    state = values.pop("state")
    operands = {name: value.to(DEVICE) for name, value in values.items()}
    recurrent = state.recurrent.to(DEVICE)
    convolution = state.convolution.to(DEVICE)
    if baseline:
        # Layer zero's fixed ABI in the verified baseline program. All pointers
        # unused by this isolated entry can alias a single device allocation.
        workspace_size = next(pool["nbytes"] for pool in binding["pools"] if pool["name"] == "workspace")
        workspace = torch.empty(workspace_size // 4, dtype=torch.float32, device=DEVICE)
        for name, offset in (("qkv", 8256), ("projection_input", 16448), ("z", 26688)):
            value = operands[name].flatten()
            workspace[offset:offset + value.numel()].copy_(value)
        output = workspace[4096:8192].view(1, -1)
        arguments = {
            "state_0": convolution, "state_1": recurrent, "layer_id": 0,
            "linear_attn_in_proj_b_weight": operands["b_weight"],
            "linear_attn_in_proj_a_weight": operands["a_weight"],
            "linear_attn_a_log": operands["a_log"], "linear_attn_dt_bias": operands["dt_bias"],
            "linear_attn_norm_weight": operands["norm_weight"], "workspace": workspace.view(torch.uint8),
        }
        prefix = kernel["calls"][0].removesuffix("recurrent")
        required = {prefix + name if name != "workspace" else name: value for name, value in arguments.items()}
        if not required.keys() <= set(program.arg_names):
            raise RuntimeError("The baseline program parameter names have changed")
        args = [required.get(name, workspace) for name in program.arg_names]
    else:
        operands.update({"state.convolution": convolution, "state.recurrent": recurrent})
        output = torch.empty_like(operands["z"])
        args = [output if arg["role"] == "result" else operands[arg["buffer"]]
                for arg in binding["arguments"]]
        args.extend(torch.empty(pool["nbytes"], dtype=torch.uint8, device=DEVICE) for pool in binding["pools"])
        args = [args[arg["source"]] for arg in kernel["argument_bindings"] if arg["kind"] == "argument"]
    if len(args) != len(program.arg_names):
        raise RuntimeError(f"Incomplete launch argument binding for {program.__name__}")
    launch = partial(program[tuple(kernel["grid"])], *args, num_warps=kernel["num_warps"],
                     num_stages=kernel.get("compile_options", {}).get("num_stages", 1), enable_fp_fusion=False)
    return launch, output, recurrent, kernel.get("entry_symbol", kernel["symbol"])


def max_abs_error(actual, expected):
    error = float((actual.cpu().float() - expected.cpu().float()).abs().max().item())
    if not math.isfinite(error):
        raise RuntimeError("Non-finite numerical difference")
    return error


def worker(plan, check, case_name):
    import torch
    import torch_npu
    import triton

    device_name = torch.npu.get_device_name(0)
    if device_name != "Ascend910_9382" or triton.runtime.driver.active.get_current_target().arch != "Ascend910_9382":
        raise RuntimeError(f"Expected Ascend910_9382, got {device_name}")
    if check:
        from flagmega.ir.ops.nn.recurrent.gdn_recurrent_core import gated_delta_net_recurrent_core

        driver = subprocess.check_output(["npu-smi", "info"], text=True)
        profile = {
            "gpu": device_name, "driver": next(line.strip() for line in driver.splitlines() if "npu-smi" in line),
            "pytorch": torch.__version__, "torch_npu": torch_npu.__version__,
            "triton": triton.__version__, "flagtree": metadata.version("flagtree"),
            "visible_device": os.environ["ASCEND_RT_VISIBLE_DEVICES"], "architecture": "c220",
            "flagmega_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        }
        write_json(plan.parent / "environment.json", profile)
        measurements = {}
        cases = [case for case in json.loads(plan.read_text()) if case["name"] in ("baseline", case_name)]
        if len(cases) != 2:
            raise RuntimeError(f"Expected the baseline and {case_name} in {plan}")
        for seed in SEEDS:
            _, values = fixture(seed)
            reference_values = {**values, "state": fixture(seed)[1]["state"]}
            reference_output, reference_state = gated_delta_net_recurrent_core(**reference_values, attrs=ATTRS)
            expected = (reference_output, reference_state.recurrent)
            baseline_output = None
            for case in cases:
                name = case["name"]
                evidence = {"seed": seed}
                measurements.setdefault(name, []).append(evidence)
                try:
                    launch, output, state, symbol = prepare(Path(case["artifact"]), values, baseline=name == "baseline")
                    compiled = launch()
                    torch.npu.synchronize()
                    actual = (output.cpu(), state.cpu())
                    if name == "baseline":
                        baseline_output = actual
                    evidence.update(
                        symbol=symbol,
                        reference=dict(zip(("output", "state"), map(max_abs_error, actual, expected), strict=True)),
                        baseline=dict(zip(("output", "state"), map(max_abs_error, actual, baseline_output), strict=True)),
                    )
                    evidence["max_abs_err"] = max(*evidence["reference"].values(), *evidence["baseline"].values())
                    evidence["status"] = "pass" if evidence["max_abs_err"] <= TOLERANCE else "fail"
                    ub_bits = getattr(getattr(compiled, "metadata", None), "required_ub_bits", 0)
                    if ub_bits:
                        evidence["compiler_reported_ub_bytes"] = (ub_bits + 7) // 8
                        if ub_bits > UB_LIMIT_BYTES * 8:
                            raise RuntimeError(f"Kernel requires {ub_bits} UB bits")
                except Exception as error:
                    evidence.update(status="error", error=str(error))
                    overflow = re.search(r"ub overflow, requires (\d+) bits while (\d+) bits available", str(error))
                    if overflow:
                        evidence.update(required_ub_bits=int(overflow[1]), available_ub_bits=int(overflow[2]))
                    traceback.print_exc()
                finally:
                    write_json(plan.parent / f"parity-{case_name}.json", measurements)
                if name == "baseline" and evidence["status"] != "pass":
                    raise RuntimeError(f"Baseline numerical gate failed: {evidence}")
            if evidence["status"] == "error":
                break
        return

    _, values = fixture(SEEDS[0])
    launches = [prepare(Path(case["artifact"]), values, baseline=case["name"] == "baseline")[0]
                for case in json.loads(plan.read_text())]
    torch.npu.synchronize()
    for launch in launches:
        for _ in range(WARMUPS + ITERATIONS):
            launch()
        torch.npu.synchronize()


def parse_profile(directory, cases, visible):
    path, = sorted(directory.glob("PROF_*/mindstudio_profiler_output/op_summary_*.csv"))
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    symbols = {case["symbol"] for case in cases}
    captured = [
        (symbol, row) for row in sorted(rows, key=lambda row: Decimal(row["Task Start Time(us)"].strip()))
        for symbol in symbols if symbol in row["Op Name"]
    ]
    per_case = WARMUPS + ITERATIONS
    expected = [case["symbol"] for case in cases for _ in range(per_case)]
    if [symbol for symbol, _ in captured] != expected:
        names = sorted({row["Op Name"] for row in rows})
        raise RuntimeError(f"Expected {len(expected)} ordered GDN tasks in {path}, saw {len(captured)}. Tasks: {names}")
    if {int(row["Device_id"]) for _, row in captured} != {int(visible)}:
        raise RuntimeError(f"Profile {path} does not match the leased device {visible}")
    timings = {}
    for index, case in enumerate(cases):
        durations = [float(row["Task Duration(us)"]) for _, row in
                     captured[index * per_case + WARMUPS:(index + 1) * per_case]]
        if not all(math.isfinite(duration) and duration > 0 for duration in durations):
            raise RuntimeError(f"Invalid task duration in {path} for {case['name']}")
        elapsed_us = math.fsum(durations) / ITERATIONS
        timings[case["name"]] = {"op_summary": str(path), "mean_sum_device_tasks_us": elapsed_us,
                                "latency_ms": elapsed_us / 1000.0}
    return timings


def profile_sweep(output, evidence, cases):
    plan = evidence / "plan.json"
    write_json(plan, cases)
    worker_argv = (sys.executable, Path(__file__).resolve())
    parity = {}
    for case in cases[1:]:
        name = case["name"]
        # A device exception can invalidate the process's stream. Check each
        # configuration with a fresh process and an independently run baseline.
        command(evidence / name / "parity.log", *worker_argv, "--worker", plan, "--check", name)
        record = json.loads((evidence / f"parity-{name}.json").read_text())
        parity.setdefault("baseline", []).extend(record["baseline"])
        parity[name] = record[name]
    write_json(evidence / "parity.json", parity)
    profile_verified(output, evidence, cases, parity)


def profile_verified(output, evidence, cases, parity):
    baseline = Path(cases[0]["artifact"])
    plan = evidence / "plan.json"
    worker_argv = (sys.executable, Path(__file__).resolve())
    eligible = [dict(case, symbol=parity[case["name"]][0]["symbol"]) for case in cases
                if len(parity[case["name"]]) >= len(SEEDS)
                and all(record["status"] == "pass" for record in parity[case["name"]])]
    if len(eligible) == 1:
        raise RuntimeError(f"No candidate passed the numerical and compile gates in {evidence}")
    write_json(plan, eligible)
    timing = {case["name"]: [] for case in eligible}
    environment = json.loads((evidence / "environment.json").read_text())
    for index in range(1, RUNS + 1):
        profile = evidence / f"run-{index}"
        profile.mkdir()
        command(profile / "msprof.log", "msprof", f"--output={profile}", "--task-time=on", "--ai-core=on",
                *worker_argv, "--worker", plan)
        for name, run in parse_profile(profile, eligible, environment["visible_device"]).items():
            timing[name].append(run)
        write_json(evidence / "timing.json", timing)
    latencies = {name: [run["latency_ms"] for run in runs] for name, runs in timing.items()}
    winner = min(eligible[1:], key=lambda case: median(latencies[case["name"]]))
    runs = latencies[winner["name"]]
    baseline_manifest = json.loads((baseline / "artifact.json").read_text())
    profile_commands = [(evidence / f"run-{index}" / "msprof.command").read_text().strip()
                        for index in range(1, RUNS + 1)]
    report = {
        "metric": "latency_ms", "unit": "ms", "direction": "lower", "boundary": BOUNDARY, "target": TARGET,
        "command": profile_commands[0], "profile_commands": profile_commands,
        "runs": runs, "runs_ms": runs, "latency_ms": median(runs), "mean_latency_ms": mean(runs),
        "environment": environment, "warmups": WARMUPS, "iterations": ITERATIONS, "fixture_seeds": SEEDS,
        "ub_limit_bytes": UB_LIMIT_BYTES,
        "winner": winner, "baseline": {**cases[0], "source_sha256": baseline_manifest["codegen"]["source_sha256"],
                                         "runs": latencies["baseline"]},
        "cases": cases, "parity": parity, "profiles": timing,
    }
    write_json(output / "runs.json", report)
    write_json(output / "result.json", {
        "status": "succeeded", "numerics": "pass", "runs_file": "runs.json",
        "summary": f"{winner['implementation']} passed parity and had median device latency {median(runs)} ms.",
        "implementation": winner["implementation"], "latency_ms": median(runs),
        "max_abs_err": max(record["max_abs_err"] for record in parity[winner["name"]]),
        "artifact": winner["artifact"], "evidence": str(evidence),
    })


def run_sweep(output, baseline):
    evidence = Path(mkdtemp(prefix="gdn-contiguous-", dir=output))
    print(evidence, flush=True)
    command(evidence / "verify-baseline.json", "flagmega", "artifact", "verify", baseline, "--json")
    cases = [{"name": "baseline", "artifact": str(baseline), "symbol": BASELINE_SYMBOL}, *build_artifacts(evidence)]
    profile_sweep(output, evidence, cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--check", metavar="CASE", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker is not None:
        worker(args.worker, args.check is not None, args.check)
        return
    if args.output_dir is None and not os.environ.get("FLAGMEGA_JOB_DIR"):
        parser.error("Set FLAGMEGA_JOB_DIR or pass --output-dir")
    if not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").isdecimal():
        parser.error("Use one leased ASCEND_RT_VISIBLE_DEVICES device")
    output = (args.output_dir or Path(os.environ["FLAGMEGA_JOB_DIR"])).resolve()
    work_dir = Path(os.environ.get("FLAGMEGA_WORK_DIR", Path(__file__).resolve().parents[2]))
    baseline = (args.baseline or work_dir / ".local/optimize/artifacts/baseline").resolve()
    output.mkdir(parents=True, exist_ok=True)
    run_sweep(output, baseline)


if __name__ == "__main__":
    main()
