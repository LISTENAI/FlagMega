# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Run compiled Qwen4 operator suites against their decode-one artifacts."""

import argparse
import json
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from flagmega import ir

from _prefill_graphs import GDN, INDEX, KV, TOKENS, gdn_graph, qsa_graph

PARITY_LENGTHS = (2, 17, 32, 128, 1024, 2048)
TIMING_LENGTHS = (32, 128, 1024, 2048)
PAST_LENGTHS = {"gdn": (0,), "qsa": (0, 263, 2053)}
GRAPHS = {"gdn": gdn_graph, "qsa": qsa_graph}
LAYERS = {"gdn": 30, "qsa": 10}
TOKEN_INPUTS = {"gdn": 4, "qsa": 6}


def compile_graph(path, graph, *, one_owner=False):
    path.mkdir(parents=True, exist_ok=True)
    checkpoint = ir.emit_module(graph, path / "imported.py")
    artifact = path / "artifact"

    def cli(*arguments):
        subprocess.run((sys.executable, "-m", "flagmega", *map(str, arguments), "--json"), check=True)

    cli("verify", checkpoint, "--expect-stage", "imported", "--expect-dialect", "high_level")
    placement = ("--placement", "x=1/b") if one_owner else ()
    cli("compile", "--input", checkpoint, "--target", "nvidia-sm120", "--topology", "nvidia-rtx5060ti",
        *placement, "--emit-executable", "--output", artifact)
    cli("verify", artifact / "ir/final.py", "--expect-stage", "bufferized_tir", "--expect-dialect", "bufferized_tir")
    cli("artifact", "verify", artifact)
    return artifact


def _inputs(suite, tokens, past, layers, device):
    import torch

    from flagmega.abi.states.gdn import GatedDeltaNetStateKind
    from flagmega.abi.states.paged_attention import create_paged_attention_state

    rng = torch.Generator(device=device).manual_seed(5300 + 3 * tokens + past)

    def normal(*shape, dtype=torch.float32, scale=1.):
        return (torch.randn(shape, generator=rng, device=device) * scale).to(dtype)

    if suite == "gdn":
        states = tuple(normal(*GDN.storage_shape(kind), scale=0.02) for kind in GatedDeltaNetStateKind)
        arrays = (
            normal(tokens, 8192, scale=0.25), normal(tokens, 4096),
            normal(tokens, 32), normal(tokens, 32), normal(8192, 4, scale=0.25),
            normal(32, scale=0.25) - 1., normal(32, scale=0.25) - 2.,
            normal(128, scale=0.05) + 1.,
        )
        return arrays, states, tuple(torch.empty((tokens, 4096), device=device) for _ in range(layers))

    state_parts = []
    for config in (KV, INDEX):
        paged = create_paged_attention_state(config, device=device)
        paged.kv_caches.normal_(generator=rng)
        paged.seq_lens.fill_(past)
        paged.block_table[0].copy_(torch.randperm(config.num_blocks, device=device, generator=rng))
        state_parts.extend((paged.kv_caches, paged.query_start_loc, paged.seq_lens,
                            paged.slot_mapping, paged.block_table))
    bf16 = torch.bfloat16
    arrays = (
        normal(tokens, 16, 256), normal(tokens, 16, 256), normal(tokens, 2, 256),
        normal(tokens, 2, 256, dtype=bf16), normal(tokens, 4, 128),
        normal(tokens, 1, 128, dtype=bf16), normal(256, scale=0.05),
        normal(128, dtype=bf16, scale=0.05),
    )
    return arrays, tuple(state_parts), tuple(torch.empty((tokens, 16, 256), device=device) for _ in range(layers))


def _check_bits(name, actual, expected):
    import torch

    if not torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)):
        delta = (actual.float() - expected.float()).abs()
        return f"{name}: max_abs={delta.max().item():.9g}"
    return None


def _check_flash_output(name, actual, expected):
    import torch

    difference = actual - expected
    max_abs = difference.abs().max().item()
    reference_norm = torch.linalg.vector_norm(expected).item()
    error_norm = torch.linalg.vector_norm(difference).item()
    rel_l2 = error_norm / reference_norm if reference_norm else float("inf")
    if torch.isfinite(difference).all() and (max_abs <= 5e-3 or rel_l2 <= 5e-3):
        return None
    return f"{name}: max_abs={max_abs:.9g}, rel_l2={rel_l2:.9g}"


def parity(suite, candidate, decode, tokens, past, device, *, layers=1, metrics=None):
    arrays, state, outputs = _inputs(suite, tokens, past, layers, device)
    reference_state = tuple(part.clone() for part in state)
    reference_outputs = tuple(part.clone() for part in outputs)
    args = (*arrays, *state, *outputs)
    candidate.prepare(*args)
    candidate.run_into(*args)

    def decode_args(row):
        inputs = tuple(value[row:row + 1] if i < TOKEN_INPUTS[suite] else value
                       for i, value in enumerate(arrays))
        return (*inputs, *reference_state, *(output[row:row + 1] for output in reference_outputs))

    decode.prepare(*decode_args(0))
    for row in range(tokens):
        decode.run_into(*decode_args(row))

    names = (("convolution history", 0), ("recurrent state", 1)) if suite == "gdn" else (
        ("KV cache", 0), ("KV sequence length", 2), ("index cache", 5), ("index sequence length", 7),
    )
    if suite == "gdn":
        failures = [_check_bits(names[0][0], state[0], reference_state[0])]
        measurements = {"recurrent_state": (state[1] - reference_state[1]).abs().max().item()}
        measurements.update({
            f"layer {i} output": (output - expected).abs().max().item()
            for i, (output, expected) in enumerate(zip(outputs, reference_outputs, strict=True))
        })
        failures += [f"{name}: max_abs={value:.9g}" for name, value in measurements.items()
                     if not value <= 5e-3]
        if metrics is not None:
            metrics.update(measurements)
    else:
        failures = [_check_bits(name, state[i], reference_state[i]) for name, i in names]
        check_output = _check_flash_output if past + tokens <= 2048 else _check_bits
        failures += [check_output(f"layer {i} output", output, expected)
                     for i, (output, expected) in enumerate(zip(outputs, reference_outputs, strict=True))]
    errors = [error for error in failures if error]
    print(json.dumps({"tokens": tokens, "past": past, "pass": not errors, "errors": errors}), flush=True)
    return errors


def _measure(suite, runtime, tokens, layers, runs, device):
    import torch

    arrays, state, outputs = _inputs(suite, tokens, 0, layers, device)
    initial_state = tuple(part.clone() for part in state)
    args = (*arrays, *state, *outputs)
    runtime.prepare(*args)
    runtime.run_into(*args)
    times = []
    for _ in range(runs):
        for actual, initial in zip(state, initial_state, strict=True):
            actual.copy_(initial)
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        runtime.run_into(*args)
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return times


def _revision(path):
    return subprocess.check_output(("git", "-C", str(path), "rev-parse", "HEAD"), text=True).strip()


def main(suite):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--runs-json", type=Path)
    parser.add_argument("--parity-only", action="store_true")
    args = parser.parse_args()
    if args.runs < 2:
        parser.error("--runs must be at least 2")

    import torch
    import triton

    from flagmega.runtime import load

    if not torch.cuda.is_available() or torch.cuda.get_device_capability(args.device) != (12, 0):
        parser.error("The benchmark requires a visible SM120 CUDA device.")
    torch.cuda.set_device(args.device)
    layers = LAYERS[suite]
    builder = GRAPHS[suite]
    with TemporaryDirectory(prefix=f"flagmega-sm120-prefill-{suite}-") as directory:
        work = Path(directory)
        decode_artifact = compile_graph(work / "decode", builder(1), one_owner=True)
        candidate_artifact = compile_graph(work / "prefill", builder(TOKENS), one_owner=True)
        with closing(load(candidate_artifact, device=args.device)) as candidate, closing(
                load(decode_artifact, device=args.device)) as decode:
            checks = []
            for past in PAST_LENGTHS[suite]:
                for tokens in PARITY_LENGTHS:
                    check = {"tokens": tokens, "past": past}
                    max_abs = {} if suite == "gdn" else None
                    check["errors"] = parity(suite, candidate, decode, tokens, past, args.device, metrics=max_abs)
                    if max_abs is not None:
                        check["max_abs"] = max_abs
                    checks.append(check)
            resources = candidate.resource_report
        if any(check["errors"] for check in checks):
            raise SystemExit("Decode-one parity failed. Timing requires a passing parity gate.")
        if suite == "gdn" and any(resource["shared_memory_bytes"] > 98304 or resource["spill_bytes"]
                                  for resource in resources):
            raise SystemExit(f"GDN resource gate failed. {resources}")
        if args.parity_only:
            return
        artifact = compile_graph(work / "layers", builder(TOKENS, layers=layers), one_owner=True)
        with closing(load(artifact, device=args.device)) as runtime:
            timings = {str(t): _measure(suite, runtime, t, layers, args.runs, args.device) for t in TIMING_LENGTHS}

    driver = subprocess.check_output(
        ("nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"), text=True).splitlines()[0]
    result = {
        "command": sys.argv, "metric": "prefill_operator_suite_latency", "unit": "ms",
        "boundary": f"CUDA events around one {layers}-layer synthetic operator-suite invocation",
        "baseline": "FlagMega sequential decode-one artifact",
        "numerics": "pass", "prompt_len": 1024, "runs": timings["1024"], "runs_ms": timings["1024"],
        "runs_ms_by_tokens": timings, "parity": checks, "resources": resources,
        "environment": {
            "target": "nvidia-sm120", "gpu": torch.cuda.get_device_name(args.device), "driver": driver,
            "pytorch": torch.__version__, "flagmega_revision": _revision(Path(__file__).resolve().parent),
            "flagtree_revision": _revision(Path(triton.__file__).resolve().parent),
        },
    }
    contents = json.dumps(result, indent=2, allow_nan=False) + "\n"
    print(contents, end="")
    if args.runs_json:
        args.runs_json.parent.mkdir(parents=True, exist_ok=True)
        args.runs_json.write_text(contents)
