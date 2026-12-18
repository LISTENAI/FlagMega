# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Measure the SM120 MTP vocabulary projection and greedy sampling graph."""

import argparse
from dataclasses import asdict, dataclass, replace
import importlib.util
from itertools import product
import json
from pathlib import Path
import shlex
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory

import torch
import triton
from triton.compiler.errors import CompilationError
from triton.runtime.errors import OutOfResources, PTXASError

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from bench_iq4_xs_q8_1_lm_head import (
    Config as SingleConfig, FLUSH_BYTES, K, N, _capture, _environment, _fill_input,
    _fill_weights, _independent_reference, _resources, _times, _write, configured_single,
)
from bench_iq4_xs_q8_1_lm_head_m6 import parity, prepare, project, resource_gate
from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1 import lm_head as renderer
from flagmega.runtime.backends.triton.kernels.nvidia.sm120.iq4_xs_q8_1.common import dp4a_single_row, q8_prepare
from flagmega.codegen.triton.templates import KernelTemplateSpec, TritonTemplateRegistry

BOUNDARY = (
    "CUDA-event ms for one CUDA graph: 5x [M=1 IQ4_XS x Q8_1 LM head + greedy partials "
    "+ greedy finalize] + 1x [M=6 LM head + greedy partials + greedy finalize], "
    "N=248320, K=5120, two 675430400-byte weights in order 0,1,0,1,0,1; "
    "three warmup replays and a 64 MB L2 flush before each timed replay"
)
DTYPES = (torch.float32, torch.bfloat16)
PARTIALS = 243
KEEP = 3


BASELINE_SINGLE = SingleConfig()
BASELINE_MULTI = renderer.MultirowConfig(warps=4, rows_per_warp=2, cache_mode=0, registers=128)


def emit(**fields):
    print(json.dumps(fields, allow_nan=False), flush=True)


def greedy_resource_gate(kernel):
    resources = _resources(kernel)
    resources["dynamic_shared"] = resources["shared"]
    resources["static_shared"] = kernel.metadata.static_shared
    resources["shared"] += resources["static_shared"]
    resources["ttgir_convert_layout_count"] = resources.pop("convert_layout")
    resources["ptx_bar_sync_count"] = kernel.asm["ptx"].count("bar.sync")
    if resources["shared"] > 256 or any(resources[key] for key in (
        "n_spills", "ptxas_spill_store_bytes", "ptxas_spill_load_bytes",
        "ttgir_convert_layout_count",
    )):
        raise ValueError(f"Greedy sampler resource gate failed: {resources}")
    return resources


def greedy_jit(directory, rows):
    path = directory / f"greedy_m{rows}.py"
    fields = dict(
        family="greedy_sample", variant="sm120_two_pass", signature="X, Y, V, I",
        logits="X", result="Y", partial_max="V", partial_index="I", vocab_size=N,
        tile=1024, partials=PARTIALS, finalize_tile=256, batch=rows,
    )
    source = TritonTemplateRegistry().render_kernel(
        KernelTemplateSpec("greedy_sample", "sm120_two_pass", "nvidia", "sm120"),
        {"render_calls": [dict(fields, native_phase=phase, symbol=phase)
                          for phase in ("partials", "finalize")]},
    ).source
    path.write_text("import triton\nimport triton.language as tl\n" + source)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def random_weights(slot):
    weight = torch.empty((N, K // 256 * 136), dtype=torch.uint8, device="cuda")
    blocks = N * (K // 256)
    _fill_weights[(triton.cdiv(blocks, 32),)](
        weight, blocks, (0xa36758d7 + (1 + slot) * 0x9e3779b9) & 0xffffffff, 32,
        enable_fp_fusion=False,
    )
    return weight


@dataclass
class Reference:
    q8: torch.Tensor
    baseline: torch.Tensor
    frozen: torch.Tensor
    dense_q8: torch.Tensor
    dense_input: torch.Tensor


class Case:
    def __init__(self, label, rows, slot, weight, sampler, seed):
        self.label = label
        self.rows = rows
        self.slot = slot
        self.weight = weight
        self.sampler = sampler
        self.logits = torch.empty((rows, N), dtype=torch.float32, device="cuda")
        self.token = torch.empty(rows, dtype=torch.int32, device="cuda")
        self.partial_max = torch.empty((rows, PARTIALS), dtype=torch.float32, device="cuda")
        self.partial_index = torch.empty_like(self.partial_max, dtype=torch.int32)
        x = torch.empty((rows, K), dtype=torch.float32, device="cuda")
        _fill_input[(1,)](x, rows * K, triton.next_power_of_2(rows * K), seed)
        self.refs = {dtype: self.reference(x.to(dtype)) for dtype in DTYPES}

    def lm_head(self, config, q8, logits):
        if self.rows == 1:
            return config.launch(q8, self.weight, logits)
        return project(config, q8, self.weight, logits)

    def partials(self):
        return self.sampler.partials[(PARTIALS, self.rows, 1)](
            self.logits, self.token, self.partial_max, self.partial_index, num_warps=4,
        )

    def finalize(self):
        return self.sampler.finalize[(self.rows, 1, 1)](
            self.logits, self.token, self.partial_max, self.partial_index, num_warps=4,
        )

    def reference(self, values):
        q8 = torch.empty((self.rows, K // 32, 36), dtype=torch.uint8, device="cuda")
        prepare(values, q8)
        trusted_q8 = torch.empty_like(q8)
        q8_prepare[(K // 128,)](
            values, trusted_q8, K, ROWS=self.rows, num_warps=4,
            enable_fp_fusion=False, enable_static_shared=False,
        )
        if not torch.equal(q8, trusted_q8):
            raise ValueError(f"Q8 bytes differ for {self.label} {values.dtype}")
        baseline, frozen = torch.empty_like(self.logits), torch.empty_like(self.logits)
        self.lm_head(BASELINE_SINGLE if self.rows == 1 else BASELINE_MULTI, q8, baseline)
        for i in range(self.rows):
            dp4a_single_row[(N,)](
                trusted_q8[i], self.weight, self.weight, frozen[i], frozen[i], N, K, 0,
                num_warps=4, num_stages=1, enable_fp_fusion=False, enable_static_shared=True,
            )
        dense_q8, dense_input = zip(*(
            _independent_reference(values[i], self.weight, trusted_q8[i])
            for i in range(self.rows)
        ), strict=True)
        return Reference(q8, baseline, frozen, torch.stack(dense_q8), torch.stack(dense_input))

    def check_lm_head(self, config, dtype, ref):
        stats = resource_gate(self.lm_head(config, ref.q8, self.logits))
        if not torch.equal(self.logits, ref.baseline):
            raise ValueError(f"g002 bit-exact gate failed for {self.label} {dtype}")
        top1 = self.logits.argmax(dim=1)
        if not torch.equal(top1, ref.frozen.argmax(dim=1)):
            raise ValueError(f"Frozen dp4a_single_row argmax differs for {self.label} {dtype}")
        subset = torch.cat((self.logits[:, :2048], self.logits[:, -2048:]), dim=1)
        return dict(
            lm_head=stats,
            dp4a=parity(self.logits, ref.frozen, 0.999999, 1e-5, "dp4a_single_row"),
            dense_q8=parity(subset, ref.dense_q8, 0.999999, 1e-5, "dequantized Q8"),
            dense_input=parity(subset, ref.dense_input, 0.999, 0.01, "dense input"),
        )

    def check(self, config):
        checks = []
        for dtype, ref in self.refs.items():
            stats = self.check_lm_head(config, dtype, ref)
            partials = greedy_resource_gate(self.partials())
            finalize = greedy_resource_gate(self.finalize())
            expected = self.logits.argmax(dim=1).to(torch.int32)
            if not torch.equal(self.token, expected):
                raise ValueError(f"Greedy argmax differs for {self.label} {dtype}")
            checks.append(dict(case=self.label, rows=self.rows, slot=self.slot, dtype=str(dtype),
                               **stats, greedy_partials=partials, greedy_finalize=finalize,
                               argmax=self.token.tolist()))
        return checks

    def launches(self, config):
        q8 = self.refs[torch.float32].q8
        return (("lm_head", lambda: self.lm_head(config, q8, self.logits)),
                ("greedy_partials", self.partials), ("greedy_finalize", self.finalize))


def capture(cases, configs, *, components=False):
    launches = [(case, phase, launch) for case, config in zip(cases, configs, strict=True)
                for phase, launch in case.launches(config)]
    events = [torch.cuda.Event(enable_timing=True, external=True)
              for _ in range(1 + len(launches))] if components else []
    for event in events:
        event.record()

    def run():
        if events:
            events[0].record()
        for i, (_, _, launch) in enumerate(launches, start=1):
            launch()
            if events:
                events[i].record()

    graph = _capture(run)

    def read_components():
        return [dict(case=case.label, rows=case.rows, slot=case.slot, phase=phase,
                     ms=events[i].elapsed_time(events[i + 1]))
                for i, (case, phase, _) in enumerate(launches)]

    return graph, read_components


def composite(cases, baseline, candidate, eviction, count):
    graphs = [capture(cases, configs)[0] for configs in (baseline, candidate)]
    runs = [[], []]
    # Alternate measurement order for the two configurations on each pair.
    for i in range(count):
        for index in (i % 2, 1 - i % 2):
            runs[index].extend(_times(graphs[index], eviction, 1))

    breakdown = {}
    for key, configs in (("baseline", baseline), ("candidate", candidate)):
        graph, read = capture(cases, configs, components=True)
        breakdown[key] = []
        for _ in range(count):
            _times(graph, eviction, 1)
            breakdown[key].append(read())
    return runs, breakdown


def single_geometry():
    for warps, rows, batch, cache, loop, regs in product(
        (4, 8), (1, 2, 4, 8), (1, 2), ("", ".cg", "no_allocate"), (0, 1, 2), (64, 80, 96, 128),
    ):
        if rows % batch == 0:
            yield SingleConfig(warps, rows, batch, registers=regs, cache=cache, loop_mode=loop)


def multi_geometry():
    for warps, rows, cache, regs in product((4, 8), (2, 4), (0, 4), (80, 96, 128)):
        yield renderer.MultirowConfig(warps=warps, rows_per_warp=rows, cache_mode=cache, registers=regs)


def sweep(phase, geometries, timed_cases, gate_cases, eviction, count):
    records, seen = [], set()

    def run(config):
        if config in seen:
            return
        seen.add(config)
        try:
            checks = [check for case in gate_cases for check in case.check(config)]
            graph, _ = capture(timed_cases, [config] * len(timed_cases))
            runs = _times(graph, eviction, count)
        except (CompilationError, PTXASError, OutOfResources, ValueError) as exc:
            emit(phase=phase, rejected=asdict(config), error=str(exc))
            return
        ms = median(runs)
        emit(phase=phase, config=asdict(config), checks=checks, runs_ms=runs, median_ms=ms)
        records.append((ms, config))

    def best():
        return sorted(records, key=lambda record: record[0])[:KEEP]

    for config in geometries:
        run(config)
    if not records:
        raise RuntimeError(f"No {phase} sweep configuration passed the pre-timing gates")
    for _, config in best():
        for stream, min_ctas, grid in product((0, 1), (1, 2, 3, 4), (0, 864, 1728)):
            stream = type(config.stream_store)(stream)
            run(replace(config, stream_store=stream, min_ctas=min_ctas, grid=grid))
    return [config for _, config in best()]


def validate_sampler(sampler, rows):
    logits = torch.zeros((rows, N), dtype=torch.float32, device="cuda")
    token = torch.empty(rows, dtype=torch.int32, device="cuda")
    values = torch.empty((rows, PARTIALS), dtype=torch.float32, device="cuda")
    indices = torch.empty_like(values, dtype=torch.int32)
    for name, grid in (("partials", (PARTIALS, rows, 1)), ("finalize", (rows, 1, 1))):
        kernel = getattr(sampler, name)[grid](logits, token, values, indices, num_warps=4)
        try:
            greedy_resource_gate(kernel)
        except ValueError as exc:
            raise ValueError(f"sm120_two_pass {name}, batch={rows}: {exc}") from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--runs-json", type=Path)
    parser.add_argument("--sweep", action="store_true")
    args = parser.parse_args()
    if args.runs < 2:
        parser.error("--runs must be at least 2")
    command = shlex.join([sys.executable, *sys.argv])
    env = _environment()
    if env["gpu"] != "NVIDIA GeForce RTX 5060 Ti" or torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError("This benchmark requires a GeForce RTX 5060 Ti (SM120)")
    env.update(target="nvidia-sm120", cuda=torch.version.cuda, sm_count=torch.cuda.get_device_properties(0).multi_processor_count,
               flagmega=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent,
                                                text=True).strip())
    emit(command=command, environment=env, boundary=BOUNDARY)
    with TemporaryDirectory(prefix="flagmega-greedy-") as directory, torch.cuda.stream(torch.cuda.Stream()):
        samplers = {rows: greedy_jit(Path(directory), rows) for rows in range(1, 7)}
        for rows, sampler in samplers.items():
            validate_sampler(sampler, rows)
        weights = [random_weights(slot) for slot in range(2)]
        single_cases = [Case(f"decode_{i}", 1, i % 2, weights[i % 2], samplers[1], 0xe66fa1b0 + i)
                        for i in range(5)]
        multi_cases = [Case(f"verify_m{rows}", rows, 1, weights[1], samplers[rows], 0xe66fa1b5)
                       for rows in range(2, 7)]
        cases = single_cases + multi_cases[-1:]
        eviction = torch.zeros(FLUSH_BYTES // 4, dtype=torch.uint32, device="cuda")
        baseline = [BASELINE_SINGLE] * 5 + [BASELINE_MULTI]
        baseline_checks = [check for case in single_cases for check in case.check(BASELINE_SINGLE)]
        baseline_checks += [check for case in multi_cases for check in case.check(BASELINE_MULTI)]
        emit(gate="g002", checks=baseline_checks)

        pairs = [(configured_single(), renderer.MULTIROW_CONFIG)]
        if args.sweep:
            singles = sweep("A", single_geometry(), single_cases, single_cases, eviction, args.runs)
            multis = sweep("B", multi_geometry(), multi_cases[-1:], multi_cases, eviction, args.runs)
            pairs = list(product(singles, multis))

        results = []
        for single, multi in pairs:
            checks = [check for case in single_cases for check in case.check(single)]
            checks += [check for case in multi_cases for check in case.check(multi)]
            (baseline_runs, runs), breakdown = composite(
                cases, baseline, [single] * 5 + [multi], eviction, args.runs,
            )
            record = dict(
                command=command, config=dict(single=asdict(single), multi=asdict(multi)),
                baseline_config=dict(single=asdict(BASELINE_SINGLE), multi=asdict(BASELINE_MULTI)),
                runs=runs, runs_ms=runs, baseline_runs=baseline_runs,
                baseline_median_ms=median(baseline_runs), candidate_median_ms=median(runs),
                delta_ms=median(runs) - median(baseline_runs), unit="ms", metric="latency_ms",
                direction="lower", boundary=BOUNDARY, environment=env, numerics="pass",
                checks=checks, components=breakdown,
                components_boundary="Separate replays with external CUDA events around each launch",
            )
            emit(phase="C" if args.sweep else "official", **record)
            results.append(record)
        winner = min(results, key=lambda record: record["candidate_median_ms"])
        if args.sweep:
            emit(winner=winner["config"], runs_ms=winner["runs_ms"])
        if args.runs_json:
            _write(args.runs_json, winner)


if __name__ == "__main__":
    main()
