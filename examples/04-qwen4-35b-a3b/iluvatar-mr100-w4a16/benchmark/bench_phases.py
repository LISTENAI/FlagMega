#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Rank generated Triton launch families on one MR100 using a verified full-model artifact.

Run with --artifact real14 --tokenizer /model --output /work/t15.json.
An optional whitespace-separated --ids-file adds a second case after the
recorded 34-token prompt. The outer worker owns the process timeout.
"""

import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter, perf_counter_ns
from unittest.mock import patch

# Verbatim diagnose.py PROMPT_IDS, including the internal EOS tokens.
PROMPT_IDS = (
    248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046,
    198, 248045, 846, 198, 96328, 102357, 96878, 99549, 10992, 96220,
    96227, 97913, 97035, 98436, 1710, 248046, 198, 248045, 74455, 198,
    248068, 248069,
)
DECODE_STEPS = 2
WARMUP_STEPS = 4
GRAPH_RUNS = 2
MAX_LAUNCHES_PER_FORWARD = 8192
RTOL, ATOL = 0.01, 0.003
TARGET = "iluvatar-mr100"

DEFINITION = re.compile(r"^( {0,4})def (\w+)\(")
TIR_CALL = re.compile(r"^\s*#\s*tir\.call\s+(.+?)\s*->\s*([^\s/@]+)/([^\s]+)\s+\(")
PYTHON_CALL = re.compile(r"(?<![\w.])(\w+)\s*\(")


def checkpoint(report, output, phase, **fields):
    report["phase"] = phase
    event = {"phase": phase, **fields}
    print(json.dumps(event, ensure_ascii=False, allow_nan=False), flush=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(report, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
            handle.flush()
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)


def verify_artifact(artifact, report):
    command = [sys.executable, "-m", "flagmega", "artifact", "verify", str(artifact), "--json"]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    verification = report["artifact_verification"] = {
        "command": command, "exit_code": completed.returncode,
        "stdout": completed.stdout, "stderr": completed.stderr,
    }
    if completed.returncode:
        raise subprocess.CalledProcessError(completed.returncode, command)
    response = json.loads(completed.stdout)
    if response.get("ok") is not True:
        raise RuntimeError("FlagMega artifact verification did not pass")
    verification["ok"] = True


def read_source(path):
    """Index TIR annotations and direct calls in split or combined generated Python."""
    annotations = defaultdict(set)
    references = defaultdict(set)
    scope = ""
    function = None
    with path.open(encoding="utf-8") as lines:
        for line in lines:
            definition = DEFINITION.match(line)
            if definition:
                indent, name = definition.groups()
                if not indent:
                    scope = name if name.startswith("_flagmega_build_") else ""
                function = (scope, name)
            elif line and not line[0].isspace():
                function = None
            elif function is not None and (comment := TIR_CALL.match(line)):
                annotations[function].add(comment.groups())
            elif function is not None and not line.lstrip().startswith("#"):
                references[function].update(PYTHON_CALL.findall(line))
    return annotations, references


def source_calls(index, symbol):
    annotations, references = index
    pending = [("_flagmega_build_" + symbol, symbol), ("", symbol)]
    visited = set()
    calls = set()
    while pending:
        entry = pending.pop()
        if entry in visited:
            continue
        visited.add(entry)
        calls.update(annotations.get(entry, ()))
        pending.extend((entry[0], name) for name in references.get(entry, ()))
    return sorted(calls)


def program_map(artifact, codegen):
    from flagmega.artifacts.program_sources import program_source_records
    from flagmega.io.artifact_paths import resolve_artifact_path

    specs = codegen.get("kernels") or [codegen]
    sources = {symbol: row["source"] for row in program_source_records(codegen) for symbol in row["symbols"]}
    aliases = codegen.get("program_entry_aliases", {})
    indexes, programs = {}, {}
    for spec in specs:
        symbol = spec["symbol"]
        entry = spec.get("entry_symbol", symbol)
        while entry in aliases:  # The artifact verifier has checked for alias cycles.
            entry = aliases[entry]
        source = sources.get(entry, codegen["source"])
        if source not in indexes:
            indexes[source] = read_source(resolve_artifact_path(artifact, source))
        calls = source_calls(indexes[source], entry)
        families = sorted({f"{family}/{variant}" for _, family, variant in calls})
        attribution = "generated_tir_call"
        if not families and spec.get("family"):
            families = [f"{spec['family']}/{spec['variant']}" if spec.get("variant") else spec["family"]]
            attribution = "manifest"
        if not families:
            # Compiler-generated helper launches can have no tir.call annotation.
            families = [symbol]
            attribution = "generated_symbol"
        if symbol in programs:
            raise RuntimeError(f"Repeated invocation symbol in codegen: {symbol}")
        programs[symbol] = {
            "entry_symbol": entry, "source": source, "families": families,
            "attribution": attribution, "manifest_calls": spec.get("calls", []),
            "tir_calls": [{"call": call, "family": family, "variant": variant} for call, family, variant in calls],
        }
    if all(row["attribution"] == "generated_symbol" for row in programs.values()):
        raise RuntimeError(f"No TIR family annotations found for {codegen['symbol']}")
    return programs


def launch_bindings(runtime, bucket, programs):
    """Use the runtime's ordered manifest-to-prepared binding, including entry aliases."""
    if not runtime._prepared or getattr(runtime, "_expert_bank", None) is not None:
        raise RuntimeError(f"{bucket}: expected prepared direct Triton launches without an expert bank")
    specs = runtime.codegen.get("kernels") or [runtime.codegen]
    bindings = {}
    for spec, jit, binding in zip(specs, runtime.kernels, runtime._prepared, strict=True):
        kernel = getattr(binding, "prepared", binding)
        symbol = spec["symbol"]
        entry = programs[symbol]["entry_symbol"]
        actual_entry = getattr(getattr(jit, "fn", jit), "__name__", None)
        if actual_entry != entry:
            raise RuntimeError(f"{bucket}: {symbol} bound to {actual_entry}, expected {entry}")
        programs[symbol]["compiled_symbol"] = kernel.compiled_kernel.name
        bindings[kernel] = (bucket, symbol)
    if len(bindings) != len(specs):
        raise RuntimeError(f"{bucket}: prepared launch bindings are ambiguous")
    return bindings


class LaunchTimer:
    """Keep one reusable event pair per possible launch in a single forward."""

    def __init__(self, torch, device, bindings, capacity):
        from flagmega.runtime.core.device_backend import torch_stream
        from flagmega.runtime.core.prepared import PreparedKernel
        from triton.runtime.driver import driver

        if not 0 < capacity <= MAX_LAUNCHES_PER_FORWARD:
            raise ValueError(f"Event capacity {capacity} is outside 1..{MAX_LAUNCHES_PER_FORWARD}")
        self.cuda, self.device = torch.cuda, device
        self.bindings = bindings
        self.prepared_type = PreparedKernel
        self.original = PreparedKernel._launch
        self.driver = driver
        self.torch_stream = torch_stream
        self.streams = {}
        self.events = [(self.cuda.Event(enable_timing=True), self.cuda.Event(enable_timing=True))
                       for _ in range(capacity)]
        self.expected = Counter()
        self.limit = 0
        self.records = []
        # CUDA event handles are created on first record. Set them up before timing.
        stream = self.cuda.current_stream(device)
        for start, end in self.events:
            start.record(stream)
            end.record(stream)
        self.cuda.synchronize(device)

    def scope(self, expected):
        self.expected = expected
        self.limit = expected.total()
        self.records.clear()
        if self.cuda.is_current_stream_capturing():
            raise RuntimeError("Eager instrumentation started during graph capture")

        def timed_launch(kernel, arguments, *, stream=None, grid=None):
            self.wrap(kernel, arguments, stream=stream, grid=grid)

        return patch.object(self.prepared_type, "_launch", timed_launch)

    def wrap(self, kernel, arguments, *, stream=None, grid=None):
        invocation = self.bindings.get(kernel)
        if invocation not in self.expected or len(self.records) >= self.limit:
            raise RuntimeError(f"Unexpected prepared invocation: {kernel.compiled_kernel.name}")
        if stream is None:
            active = self.driver.active
            stream = active.get_current_stream(active.get_current_device())
        pointer = int(getattr(stream, "cuda_stream", stream))
        if pointer not in self.streams:
            self.streams[pointer] = self.torch_stream(self.cuda, self.device, stream)
        actual = self.streams[pointer]
        start, end = self.events[len(self.records)]
        start.record(actual)
        self.original(kernel, arguments, stream=stream, grid=grid)
        end.record(actual)
        self.records.append((invocation, pointer))

    def collect(self):
        self.cuda.synchronize(self.device)
        actual = Counter(invocation for invocation, _ in self.records)
        if not actual or actual != self.expected:
            raise RuntimeError(f"Incomplete launch trace: missing={list((self.expected - actual).items())[:8]}, "
                               f"extra={list((actual - self.expected).items())[:8]}")
        rows = []
        for (invocation, stream), (start, end) in zip(self.records, self.events):
            elapsed = start.elapsed_time(end)
            if not math.isfinite(elapsed) or elapsed < 0:
                raise RuntimeError(f"Invalid CUDA event timing for {invocation}: {elapsed}")
            rows.append((invocation, stream, elapsed))
        return rows


def aggregate(rows, programs):
    by_symbol = defaultdict(list)
    by_family = defaultdict(list)
    streams = Counter()
    for (bucket, symbol), stream, milliseconds in rows:
        families = tuple(programs[bucket][symbol]["families"])
        by_symbol[bucket, symbol].append(milliseconds)
        by_family[families].append(milliseconds)
        streams[stream] += 1

    def rank(groups, key):
        return sorted(
            [{**key(name), "launches": len(groups[name]), "gpu_ms": math.fsum(groups[name])}
             for name in sorted(groups)],
            key=lambda row: row["gpu_ms"], reverse=True,
        )

    return {
        "launches": len(rows), "summed_event_ms": math.fsum(row[2] for row in rows),
        "zero_duration_launches": sum(row[2] == 0 for row in rows),
        "stream_launches": {hex(stream): count for stream, count in sorted(streams.items())},
        "families": rank(by_family, lambda name: {"families": name}),
        "symbols": rank(by_symbol, lambda name: {"bucket": name[0], "symbol": name[1]}),
    }


def compare_logits(torch, graph, other):
    comparisons = []
    for reference, actual in zip(graph, other, strict=True):
        if actual.shape != reference.shape:
            raise RuntimeError("Full-vocabulary logits shapes differ")
        delta = (actual - reference).abs()
        matches = torch.isclose(actual, reference, atol=ATOL, rtol=RTOL)
        comparisons.append({
            "elements": actual.numel(), "exact_matches": int((actual == reference).sum()),
            "outside_tolerance": int((~matches).sum()),
            "max_abs": float(delta.max()), "mean_abs": float(delta.mean()),
        })
    return comparisons


def rollout(torch, backend, prompt, replayed, *, steps=DECODE_STEPS, forced=None, snapshot=False,
            timer=None, expected_prefill=None, expected_decode=None, progress=None):
    torch.cuda.synchronize(backend.device)
    backend.reset()
    torch.cuda.synchronize(backend.device)
    rows, logits, launches = [], [], []
    generated = None
    for step in range(steps + 1):
        consumed = len(prompt) + step
        input_id = None if step == 0 else (generated if forced is None else forced[step - 1])
        if progress:
            progress("start", step, consumed)
        start_replay = len(replayed)
        expected = expected_prefill if step == 0 else expected_decode
        with (timer.scope(expected) if timer else nullcontext()):
            started = perf_counter_ns()
            if step == 0:
                backend.prefill(prompt)
            else:
                backend.append(input_id)
            generated = backend.sample()
            wall_ms = (perf_counter_ns() - started) / 1e6
        # sample() is the host-visible boundary. Drain auxiliary streams
        # before querying events, reading logits, resetting, or timing again.
        if timer:
            launches.append(timer.collect())
        else:
            torch.cuda.synchronize(backend.device)
        if backend.state.length != consumed or backend.length != consumed:
            raise RuntimeError(f"Expected cache length {consumed}, got {backend.state.length}/{backend.length}")
        row = {
            "phase": "prefill" if step == 0 else "decode", "consumed_tokens": consumed,
            "input_id": input_id, "host_id": generated, "wall_ms": wall_ms,
            "graph_replays": sum(replayed[start_replay:]),
        }
        if not 0 <= generated < backend.vocab_size:
            raise RuntimeError(f"Invalid host-visible token {generated} at prefix length {consumed}")
        if snapshot and step <= DECODE_STEPS:
            values = backend.logits.detach().cpu().float().flatten()
            if values.numel() != backend.vocab_size or not torch.isfinite(values).all().item():
                raise RuntimeError(f"Missing or nonfinite full-vocabulary logits at prefix length {consumed}")
            row["device_id"] = int(backend.token.item())
            row["logits_argmax"] = int(values.argmax())
            logits.append(values)
        rows.append(row)
        if progress:
            progress("done", step, consumed, row)
    return rows, logits, launches


def run_case(torch, backend, prompt, case, artifact, progress):
    model = backend.model
    decode = model.bucket_runtime("decode")
    original_replay = decode._replay_step
    replayed = []

    def observe_replay(*args, **kwargs):
        result = original_replay(*args, **kwargs)
        replayed.append(bool(result))
        return result

    def step_progress(mode):
        return lambda status, step, consumed, row=None: progress(
            f"{mode}_{status}", step=step, consumed_tokens=consumed, observation=row,
        )

    chunks = [prompt[i:i + model.max_prefill_tokens] for i in range(0, len(prompt), model.max_prefill_tokens)]
    prefill_buckets = ["decode" if len(chunk) == 1 else model.select_bucket({"tokens": len(chunk)})
                       for chunk in chunks]
    case["prefill_chunks"] = [{"tokens": len(chunk), "bucket": bucket}
                             for chunk, bucket in zip(chunks, prefill_buckets, strict=True)]
    with patch.object(decode, "_replay_step", observe_replay):
        progress("graph_warmup")
        warm, graph_logits, _ = rollout(torch, backend, prompt, replayed, steps=WARMUP_STEPS,
                                        snapshot=True, progress=step_progress("graph_warmup"))
        case["warmup"] = warm
        if not all(row["graph_replays"] == 1 for row in warm[-2:]):
            raise RuntimeError("Graph warmup did not replay decode at both history parities")
        graph = warm[:DECODE_STEPS + 1]
        if any(row["graph_replays"] != 1 for row in graph[1:]):
            graph, graph_logits, _ = rollout(torch, backend, prompt, replayed, snapshot=True,
                                             progress=step_progress("graph_numerics"))
            if any(row["graph_replays"] != 1 for row in graph[1:]):
                raise RuntimeError("Graph numerics run missed decode graph replay")
        case["graph_numerics_forwards"] = graph
        graph_ids = [row["host_id"] for row in graph]
        case["graph_latency"] = []
        for run in range(1, GRAPH_RUNS + 1):
            progress("graph_run_started", run=run)
            warmed_graphs = {key: entry[0] for key, entry in decode._cuda_graphs.items()}
            rows, _, _ = rollout(torch, backend, prompt, replayed)
            case["graph_latency"].append({
                "run": run, "forwards": rows,
                "decode_median_ms": median(row["wall_ms"] for row in rows[1:]),
                "decode_tokens_per_second": 1000 * DECODE_STEPS / math.fsum(row["wall_ms"] for row in rows[1:]),
            })
            if any(row["graph_replays"] != 1 for row in rows[1:]):
                raise RuntimeError(f"Measured graph run {run} missed decode graph replay")
            if any(warmed_graphs.get(key) is not entry[0] for key, entry in decode._cuda_graphs.items()):
                raise RuntimeError(f"Measured graph run {run} captured a new graph")
            if [row["host_id"] for row in rows] != graph_ids:
                raise RuntimeError(f"Measured graph run {run} changed greedy IDs")
            progress("graph_run_complete", run=run)

        with patch.dict(os.environ, {"FLAGMEGA_DISABLE_CUDA_GRAPH": "1"}):
            before_eager = len(replayed)
            control, eager_logits, _ = rollout(torch, backend, prompt, replayed, forced=graph_ids,
                                                snapshot=True, progress=step_progress("eager_control"))
            case["eager_control"] = control
            progress("eager_control_complete")
            programs, bindings = {}, {}
            for bucket in sorted(set(prefill_buckets) | {"decode"}):
                runtime = model.bucket_runtime(bucket)
                programs[bucket] = program_map(artifact, runtime.codegen)
                bindings.update(launch_bindings(runtime, bucket, programs[bucket]))
            case["programs"] = programs
            prefill_counts = Counter(prefill_buckets)
            expected_prefill = Counter({key: prefill_counts[key[0]] for key in bindings.values()
                                        if key[0] in prefill_counts})
            expected_decode = Counter(key for key in bindings.values() if key[0] == "decode")
            timer = LaunchTimer(torch, backend.device, bindings,
                                max(expected_prefill.total(), expected_decode.total()))
            trace, trace_logits, launches = rollout(
                torch, backend, prompt, replayed, forced=graph_ids, snapshot=True, timer=timer,
                expected_prefill=expected_prefill, expected_decode=expected_decode,
                progress=step_progress("eager_trace"),
            )
            if len(replayed) != before_eager:
                raise RuntimeError("The eager control or trace attempted CUDA graph replay")
        case["eager_trace"] = {
            "forwards": trace, "prefill": aggregate(launches[0], programs),
            "decode": aggregate([row for forward in launches[1:] for row in forward], programs),
            "per_decode_forward": [aggregate(forward, programs) for forward in launches[1:]],
        }
        progress("eager_trace_complete")
        modes = (graph, control, trace)
        greedy_ok = all([row["host_id"] for row in mode] == graph_ids
                        and all(row["host_id"] == row["device_id"] == row["logits_argmax"] for row in mode)
                        for mode in modes)
        graph_vs_eager = compare_logits(torch, graph_logits, eager_logits)
        eager_vs_trace = compare_logits(torch, eager_logits, trace_logits)
        case["numerics"] = {
            "rtol": RTOL, "atol": ATOL, "greedy_matches_argmax_and_other_modes": greedy_ok,
            "graph_vs_eager": graph_vs_eager, "eager_vs_instrumented": eager_vs_trace,
        }
        if not greedy_ok or any(row["outside_tolerance"] for row in graph_vs_eager + eager_vs_trace):
            raise RuntimeError("Full-logits or greedy-ID comparison failed on matched prefixes")
        return graph_ids


def benchmark(args, report, progress):
    if not (args.artifact / "artifact.json").is_file():
        raise FileNotFoundError(f"Missing local artifact: {args.artifact / 'artifact.json'}")
    if not (args.tokenizer / "config.json").is_file():
        raise FileNotFoundError(f"Missing local tokenizer config: {args.tokenizer / 'config.json'}")
    verify_artifact(args.artifact, report)
    manifest_bytes = (args.artifact / "artifact.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    report.update(target=manifest.get("target"), artifact_status=manifest.get("status"),
                  manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest())
    if report["target"] != TARGET or report["artifact_status"] != "executable":
        raise ValueError(f"Expected an executable {TARGET} artifact")
    progress("artifact_verified")

    import torch
    import triton

    from flagmega.serving.backend import ArtifactBackend
    from flagmega.serving.chat import load_tokenizer

    if not (getattr(torch, "corex", False) and torch.cuda.is_available() and torch.cuda.device_count() == 1):
        raise RuntimeError("Expose exactly one CoreX MR100 through CUDA_VISIBLE_DEVICES")
    device = "cuda:0"
    gpu = torch.cuda.get_device_name(device)
    if not re.search(r"\bMR[- ]?V?100\b", gpu, re.IGNORECASE):
        raise RuntimeError(f"Expected a CoreX MR100, got {gpu}")
    torch.set_num_threads(1)
    properties = torch.cuda.get_device_properties(device)
    report["environment"] = {
        "gpu": gpu, "device": device, "device_memory_bytes": properties.total_memory,
        "torch": str(torch.__version__), "torch_cuda_build": torch.version.cuda,
        "driver_version": getattr(properties, "driver_version", None),
        "triton": triton.__version__, "triton_module": triton.__file__,
        "flagtree_revision": os.environ.get("FLAGTREE_REVISION") or getattr(triton, "__git_version__", None),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    progress("backend_load")
    with torch.inference_mode(), patch.dict(os.environ, {"FLAGMEGA_DISABLE_CUDA_GRAPH": "0"}):
        backend = ArtifactBackend.load(args.artifact, device=device, cuda_graph=True, warmups=0)
        try:
            model = backend.model
            if (model.result_kind != "host_staged_logits_token_state" or backend.num_layers != 40
                    or model.ir_module.metadata.get("numerical_contract") != "qwen4-gguf-w4a16-g32"
                    or "decode" not in model.bucket_ids or not callable(getattr(model, "prefill_into", None))):
                raise RuntimeError("Expected a full 40-layer Qwen4 W4A16 host-staged prefill/decode artifact")
            tokenizer, eos = load_tokenizer(args.tokenizer, backend)
            report.update(load_ms=backend.load_ms, prepare_ms=backend.prepare_ms,
                          capacity=backend.capacity, eos_ids=eos)
            progress("backend_ready")
            prompts = [("natural_34", PROMPT_IDS)]
            if args.ids_file is not None:
                prompts.append(("ids_file", None))
            for name, prompt in prompts:
                if prompt is None:
                    with args.ids_file.open(encoding="utf-8") as handle:
                        raw = handle.read(20 * backend.capacity + 1)
                    if len(raw) > 20 * backend.capacity:
                        raise ValueError("IDs file exceeds the artifact context input limit")
                    prompt = tuple(map(int, raw.split()))
                if not 2 <= len(prompt) <= backend.capacity - WARMUP_STEPS:
                    raise ValueError(f"{name}: prompt length must leave room for {WARMUP_STEPS} decode forwards")
                if any(not 0 <= token < backend.vocab_size for token in prompt):
                    raise ValueError(f"{name}: token ID outside the artifact vocabulary")
                case = report["cases"][name] = {"prompt_ids": prompt, "prompt_tokens": len(prompt)}
                progress("case_started", case=name)

                def case_progress(phase, *, case=case, name=name, **fields):
                    if fields.get("observation") is not None:
                        case.setdefault("observations", []).append({"event": phase, **fields["observation"]})
                    progress(phase, case=name, **fields)

                ids = run_case(torch, backend, prompt, case, args.artifact, case_progress)
                case["greedy_ids"] = ids
                case["greedy_text"] = tokenizer.decode(ids, skip_special_tokens=True)
                case["status"] = "passed"
                progress("case_complete", case=name)
        finally:
            backend.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--ids-file", type=Path, help="Run an additional prompt from whitespace-separated IDs")
    parser.add_argument("--output", type=Path,
                        default=Path(os.environ.get("FLAGMEGA_JOB_DIR") or ".") / "result.json")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.is_relative_to(args.artifact.resolve()) or output.is_relative_to(args.tokenizer.resolve()):
        parser.error("Write the report outside the artifact and tokenizer directories")
    if args.ids_file is not None and output == args.ids_file.resolve():
        parser.error("Write the report outside the IDs file path")
    output.parent.mkdir(parents=True, exist_ok=True)

    report = {
        "schema": "flagmega.mr100-phase-timing/v1", "status": "running",
        "command": [sys.executable, *sys.argv], "artifact": str(args.artifact.resolve()),
        "tokenizer": str(args.tokenizer.resolve()), "ids_file": str(args.ids_file) if args.ids_file else None,
        "cases": {},
        "boundary": {
            "wall_ms": "Backend prefill/append through host-visible greedy ID; excludes reset, logits copies and trace readback",
            "gpu_ms": "CUDA event intervals around prepared Triton launches on their actual streams; summed intervals can overlap and include launch gaps",
            "continuation": "Fixed length, including after EOS. Eager modes consume the graph warmup's greedy IDs.",
        },
    }
    started = perf_counter()

    def progress(phase, **fields):
        report["elapsed_seconds"] = perf_counter() - started
        checkpoint(report, output, phase, **fields)

    try:
        progress("starting", result_path=str(output))
        benchmark(args, report, progress)
        report["status"] = "succeeded"
        progress("complete")
        return 0
    except Exception as error:
        report.update(status="failed", failed_phase=report.get("phase"),
                      error={"type": type(error).__name__, "message": str(error)})
        progress("failed", **report["error"])
        if isinstance(error, subprocess.CalledProcessError):
            return error.returncode
        return 30 if type(error).__name__ == "ReviewRequired" else 1


if __name__ == "__main__":
    raise SystemExit(main())
