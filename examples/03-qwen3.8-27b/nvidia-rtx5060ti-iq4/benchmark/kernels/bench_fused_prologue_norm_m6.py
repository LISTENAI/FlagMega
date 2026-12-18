# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Measure SM120 norm wave overlap and tune the NextN projection and embedding."""

import argparse
from dataclasses import asdict
from itertools import product
import importlib.util
import json
import os
from pathlib import Path
import random
import shlex
import subprocess
from statistics import median
import sys
import tempfile

import torch
import triton
import triton.language as tl

for _path in (Path(__file__).resolve().parent, Path(__file__).resolve().parents[1],
              Path(__file__).resolve().parents[2] / "mtp"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from bench_fused_norm_q8_prepare import COMPILE_OPTIONS, D, EPS, LAYERS, _g001_norm_q8, _g001_stats, _write
from bench_fused_norm_q8_prepare_m6 import (
    _activation, _dequantize, _environment, _inputs, _launch, _q8, _stats, default_geometry, numerical_gate,
)
from bench_iq4_xs_q8_1_attn_proj import Config, LUT, accepted_prepare, activation, dot_references, weight
from bench_iq4_xs_q8_1_attn_proj_m6 import project, projection
from bench_iq4_xs_q8_1_mlp_glu import kernel_stats
from flagmega.codegen.triton import templates
from flagmega.runtime.backends.triton.kernels.nvidia.sm120.iq4_xs_q8_1.mlp_down import iq4_xs_q8_mlp_down_wpr_dp4a
from flagmega.runtime.backends.triton.kernels.nvidia.sm120.iq4_xs_q8_1.warp_row import iq4_q8_gemm_warp_row
from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1.warp_row import (
    MULTIROW_PROJECTION_CONFIGS, PROJECTION_CONFIGS, MultirowConfig,
)
from flagmega.runtime.backends.triton.kernels.nvidia.sm120.norm_q8 import dual_rms_norm_q8_sm120

MTP = (5120, 10240, 0)
G001_NORMS = {
    "A": dict(num_warps=32, keep_in_regs=True, num_stages=1),
    "B": dict(num_warps=4, groups_per_warp=1, col_share=False, num_stages=3),
    "C": dict(num_warps=32, vec=8, tile=8192, num_stages=3),
}
G001_GEMV = Config(4, 1, 56, 1, False)
G001_GEMM = MultirowConfig("dp4a", 8, 80, 4, rows_per_warp=2)
DOWN_GEOMETRIES = ((320, 8, 80), (320, 2, 64), (640, 2, 64), (1280, 2, 128))
RESOURCE_KEYS = ("n_spills", "ptxas_spill_store_bytes", "ptxas_spill_load_bytes", "ttgir_convert_layout_count")
NORM_REPEATS = 32
PROJECTION_REPEATS = 48
BOUNDARY = (
    "CUDA-event marginal cost of 64 layers and final norm at M=6 "
    "(64 add_rms_norm_q8 + 64 add_norm_stats + 65 norm_apply_q8, following N=5120 K=1024 "
    "draining projections), plus verified artifact embedding/RoPE/seed statistics, "
    "five NextN prologues through eh_proj and seed statistics, a full-accept KV sync (g001 T=6, candidate T=5), "
    "and GDN state-bank management. Component CUDA-event intervals are summed."
)


def check_resources(kernel):
    result = kernel_stats(kernel)
    if any(result[key] for key in RESOURCE_KEYS):
        raise ValueError(f"SM120 resource gate failed: {result}")
    return result


def capture(launch):
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        launch()
    stream.synchronize()
    with torch.cuda.graph(graph, stream=stream):
        launch()
    return graph


def timed(graph, repeats):
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(repeats):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / repeats


def pair(graph, baseline, runs, repeats):
    for _ in range(4):
        graph.replay()
        baseline.replay()
    measured = []
    for run in range(runs):
        order = (baseline, graph) if run % 2 else (graph, baseline)
        samples = {item: timed(item, repeats) for item in order}
        measured.append((samples[graph], samples[baseline]))
    return measured


@triton.jit
def _down_drain(Q, W, R, Y, ROWS: tl.constexpr, GRID: tl.constexpr):
    # The same two-warp instruction stream handles successive N slices
    # while each CTA stays resident on the SM.
    WIDTH: tl.constexpr = GRID * 4
    for tile in tl.range(5120 // WIDTH, loop_unroll_factor=1):
        iq4_xs_q8_mlp_down_wpr_dp4a(Q, W + tile * WIDTH * 544,
                                   R + tile * WIDTH * ROWS, Y + tile * WIDTH * ROWS,
                                   WIDTH, 1024, ROWS, True, 2, 2, 1, 0, False, True)


class NormWave:
    def __init__(self, rows):
        self.rows = rows
        self.values, self.weights = _inputs(rows, LAYERS)
        self.drain_weights = [weight(D, 1024, 1911 + index) for index in range(32)]
        self.q = torch.empty((rows, 32, 36), dtype=torch.uint8, device="cuda")
        check_resources(accepted_prepare[(8,)](self.values[0, 0, :, :1024].contiguous(), self.q,
                                        1024, rows, num_warps=4))
        self.drain_a = _activation(rows)
        self.drain_c = _activation(rows)
        self.residuals = [_activation(rows) for _ in range(LAYERS)]
        self.hidden = [self.values[0, 0], *(_activation(rows) for _ in range(LAYERS))]
        self.stats = [self.hidden[0].float().square().sum(dim=1).reshape(1, rows, 1),
                      *(_stats(rows) for _ in range(LAYERS))]
        self.out_a, self.out_b, self.bf16_b = zip(
            *((_q8(rows), _q8(rows), _activation(rows)) for _ in range(LAYERS + 1)), strict=True)
        self.projection_resources = {}

    def drain(self, family, layer, down):
        w = self.drain_weights[(2 * layer + (family == "C")) % len(self.drain_weights)]
        if family == "A":
            return iq4_q8_gemm_warp_row[(1280,)](
                self.q, w, self.drain_a, self.drain_a, D, 1024, self.rows, 0, False,
                2, 2, 4, True, True, 1, num_warps=2, maxnreg=128, num_stages=1, **COMPILE_OPTIONS)
        grid, warps, cap = down
        if warps == 8:
            return iq4_xs_q8_mlp_down_wpr_dp4a[(grid,)](
                self.q, w, self.values[layer, 2], self.drain_c, D, 1024, self.rows, True,
                8, 2, 1, 1, False, True, num_warps=8, maxnreg=cap, num_stages=1, **COMPILE_OPTIONS)
        if grid < 1280:
            return _down_drain[(grid,)](self.q, w, self.values[layer, 2], self.drain_c, self.rows, grid,
                                        num_warps=2, maxnreg=cap, num_stages=1, **COMPILE_OPTIONS)
        return iq4_xs_q8_mlp_down_wpr_dp4a[(grid,)](
            self.q, w, self.values[layer, 2], self.drain_c, D, 1024, self.rows, True,
            2, 2, 4, 1, False, True, num_warps=2, maxnreg=cap, num_stages=1, **COMPILE_OPTIONS)

    def graph(self, geometries, down, *, drain_families=("A", "C")):
        for family in drain_families:
            key = f"{family}:{down if family == 'C' else (1280, 2, 128)}"
            if key not in self.projection_resources:
                self.projection_resources[key] = check_resources(self.drain(family, 0, down))

        def launch():
            for layer, (gamma, post_gamma) in enumerate(self.weights):
                if "B" in geometries:
                    _launch("B", geometries["B"], self.rows, self.hidden[layer], self.stats[layer], gamma,
                            self.out_b[layer], self.bf16_b[layer], dual=layer == LAYERS or layer % 4 != 3)
                if layer == LAYERS:
                    break
                if "A" in drain_families:
                    self.drain("A", layer, down)
                if "A" in geometries:
                    _launch("A", geometries["A"], self.rows, self.drain_a, self.hidden[layer], post_gamma,
                            self.residuals[layer], self.out_a[layer])
                if "C" in drain_families:
                    self.drain("C", layer, down)
                if "C" in geometries:
                    _launch("C", geometries["C"], self.rows, self.drain_c,
                            self.residuals[layer] if "A" in geometries else self.values[layer, 0],
                            self.hidden[layer + 1], self.stats[layer + 1])

        return capture(launch)


def gate_norm(rows, geometry):
    evidence = numerical_gate(rows, geometry)
    x, addend, out = (_activation(rows).zero_() for _ in range(3))
    q8, stats, gamma = _q8(rows), _stats(rows).zero_(), torch.ones(D, device="cuda")
    args = {"A": (x, addend, gamma, out, q8), "B": (x, stats, gamma, q8, out),
            "C": (x, addend, out, stats)}
    evidence["resources"] = {
        f"{family}.dual={dual}" if family == "B" else family:
        check_resources(_launch(family, geometry[family], rows, *args[family], dual=dual))
        for family in geometry for dual in ((False, True) if family == "B" else (False,))
    }
    return evidence


def sweep_norm(rows, runs, report, save):
    wave = NormWave(rows)
    report["norm_sweep"] = {}
    for family in ("A", "C"):
        contenders = []
        records = report["norm_sweep"][family] = []
        for warps, tile, stages in product((8, 16, 32), (True, False) if family == "A" else (4, 8), (1, 3)):
            geometry = dict(num_warps=warps, num_stages=stages)
            if family == "A":
                geometry["keep_in_regs"] = tile
            else:
                geometry.update(vec=tile, tile=warps * 32 * tile)
            record = dict(geometry=geometry)
            records.append(record)
            try:
                record["gate"] = gate_norm(rows, {family: geometry})
                contenders.append(record)
            except (AssertionError, RuntimeError, ValueError) as error:
                record["rejected"] = str(error)
            save()
        downs = DOWN_GEOMETRIES if family == "C" else DOWN_GEOMETRIES[:1]
        for down in downs:
            baseline = wave.graph({}, down, drain_families=(family,))
            random.Random(24).shuffle(contenders)
            for record in contenders:
                graph = wave.graph({family: record["geometry"]}, down, drain_families=(family,))
                pairs = pair(graph, baseline, runs, NORM_REPEATS)
                record.setdefault("drains", {})[str(down)] = {
                    "paired_ms": pairs, "delta_ms": [candidate - alone for candidate, alone in pairs],
                }
                save()
        report.setdefault("selected_norm", {})[family] = min(
            contenders, key=lambda rec: median(rec["drains"][str(DOWN_GEOMETRIES[0])]["delta_ms"]))["geometry"]
        save()
    report["drain_resources"] = wave.projection_resources
    save()


def projection_data(rows):
    x = activation(rows * MTP[1], 8915).reshape(rows, MTP[1])
    q = torch.empty((rows, 320, 36), device="cuda", dtype=torch.uint8)
    accepted_prepare[(80,)](x, q, MTP[1], rows, num_warps=4)
    cases = [projection("mtp_eh_proj", index, weight(*MTP[:2], 7123 + index), rows) for index in range(5)]
    return x, q, cases


def sweep_projection(runs, report, save):
    report["mtp_projection_sweep"] = {}
    for rows in range(1, 6):
        x, q, cases = projection_data(rows)
        lut = torch.tensor(LUT, device="cuda", dtype=torch.float32)
        _, exact = dot_references(cases[0].weight, list(x), list(q), lut)
        expected = exact.to(torch.bfloat16).view(torch.int16)
        records = report["mtp_projection_sweep"][rows] = []
        configs = (Config(w, r, cap, cache, pipe) if rows == 1 else
                   MultirowConfig("dp4a", w, cap, cache, rows_per_warp=r, pipelined=pipe)
                   for cache, w, r, cap, pipe in product((1, 4), (2, 4, 8), (1, 2), (48, 56, 64, 80),
                                                        (False, True)))
        accepted = []
        for config in configs:
            report_config = dict(config=asdict(config))
            records.append(report_config)
            try:
                kernel = project(q, cases[0], config)
                report_config["resources"] = check_resources(kernel)
                if not torch.equal(cases[0].outputs[0].view(torch.int16), expected):
                    raise ValueError("BF16 output differs bitwise from the integer-dot reference")
                accepted.append((config, report_config))
            except (AssertionError, RuntimeError, ValueError, triton.CompilationError) as error:
                report_config["rejected"] = str(error)
        save()
        baseline_config = G001_GEMV if rows == 1 else G001_GEMM
        baseline = capture(lambda: [project(q, case, baseline_config) for case in cases])
        random.Random(821).shuffle(accepted)
        for config, record in accepted:
            graph = capture(lambda: [project(q, case, config) for case in cases])
            record["paired_ms"] = pair(graph, baseline, runs, PROJECTION_REPEATS)
            record["runs_ms"] = [value[0] for value in record["paired_ms"]]
        save()
    single = min((rec for rec in report["mtp_projection_sweep"][1] if "runs_ms" in rec),
                 key=lambda rec: median(rec["runs_ms"]))
    eligible = [{tuple(rec["config"].items()): median(rec["runs_ms"]) for rec in
                 report["mtp_projection_sweep"][rows] if "runs_ms" in rec} for rows in range(2, 6)]
    common = eligible[0].keys() & eligible[1].keys() & eligible[2].keys() & eligible[3].keys()
    multi = min(sorted(common), key=lambda config: sum(group[config] for group in eligible))
    report["selected_projection"] = {"single": single["config"], "multi": dict(multi)}
    save()


@triton.jit
def _embedding_seed(X, W, Y, S, DECODE: tl.constexpr, ROWS: tl.constexpr, TILE: tl.constexpr):
    for row in tl.range(ROWS):
        token = tl.load(X + row)
        for start in tl.range(0, 5120, TILE):
            feature = start + tl.arange(0, TILE)
            active = feature < 5120
            value = DECODE(W, token, feature, active, 5120, tl.bfloat16)
            value = tl.where(token == 5, 0, value).to(tl.bfloat16)
            tl.store(Y + row * 5120 + feature, value, active)
        sum_square = tl.full((128,), 0.0, tl.float32)
        for start in tl.range(0, 5120, 128):
            index = start + tl.arange(0, 128)
            value = tl.load(Y + row * 5120 + index).to(tl.float32)
            sum_square += value * value
        tl.store(S + row, tl.sum(sum_square, 0))


def embedding_decoder(path, directory, name):
    # Use the production template's IQ4_XS helper for both implementations.
    source = path.read_text().split("{% if render_calls is defined %}", 1)[0].replace("{{ mesh_size }}", "1")
    rendered = directory / f"{name}.py"
    rendered.write_text("import triton\nimport triton.language as tl\n" + source)
    spec = importlib.util.spec_from_file_location(name, rendered)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module._flagmega_iq4_xs_embedding


def embedding_graphs(rows, tiles):
    directory = Path(templates.__file__).parent / "kernels/embedding/embedding"
    with tempfile.TemporaryDirectory() as temp:
        baseline = embedding_decoder(directory / "decode.py.jinja", Path(temp), "prologue_embedding_g001")
        candidate = embedding_decoder(directory / "platforms/nvidia/sm120/decode.py.jinja",
                                      Path(temp), "prologue_embedding_sm120")
        result = {}
        for row_count in rows:
            tokens = torch.arange(row_count, device="cuda", dtype=torch.int32)
            tokens[-1] = 5 if row_count > 1 else 0
            packed = torch.zeros((6, 20, 136), dtype=torch.uint8, device="cuda")
            packed[..., :2] = torch.tensor([0, 60], dtype=torch.uint8, device="cuda")
            packed[..., 2:4] = 170
            packed[..., 4:8] = 17
            codes = torch.arange(16, device="cuda", dtype=torch.uint8)
            packed[..., 8:] = (codes | ((15 - codes) << 4)).repeat(8)
            table = torch.tensor(LUT, dtype=torch.float32, device="cuda")
            expected = table[torch.cat((codes, 15 - codes)).long()].repeat(160).to(torch.bfloat16)
            expected = expected.expand(row_count, -1).clone()
            expected[tokens == 5] = 0
            out, stats = _activation(row_count), _stats(row_count)

            def launch(decoder, tile):
                return _embedding_seed[(1,)](tokens, packed, out, stats, decoder, row_count, tile,
                                               num_warps=4, num_stages=1, **COMPILE_OPTIONS)

            for tile in (16, *tiles):
                decoder = baseline if tile == 16 else candidate
                health = check_resources(launch(decoder, tile))
                assert torch.equal(out.view(torch.int16), expected.view(torch.int16)), (row_count, tile)
                assert torch.equal(stats.view(-1), expected.float().square().sum(dim=1)), (row_count, tile)
                graph = capture(lambda: launch(decoder, tile))
                result[row_count, tile] = (graph, health, (tokens, packed, out, stats))
        return result


def sweep_embedding(runs, report, save):
    tiles = (256, 512, 1024)
    graphs = embedding_graphs((1, 6), tiles)
    records = report["embedding_sweep"] = []
    for rows, tile in product((1, 6), tiles):
        graph, health, _ = graphs[rows, tile]
        baseline, _, _ = graphs[rows, 16]
        records.append(dict(rows=rows, tile=tile, resources=health, paired_ms=pair(graph, baseline, runs, 256)))
    report["selected_embedding"] = min(
        tiles, key=lambda tile: sum(median(pair[0] for pair in item["paired_ms"])
                                   for item in records if item["tile"] == tile))
    save()


def gate_dual(rows):
    values, weights = _inputs(rows, 0)
    lhs, rhs = values[0, :2]
    gamma, delta = weights[0]
    out = torch.empty((rows, 320, 36), device="cuda", dtype=torch.uint8)
    compiled = dual_rms_norm_q8_sm120[(rows, 2)](
        lhs, gamma, rhs, delta, out, D, EPS, 16, True, num_warps=16, num_stages=1, **COMPILE_OPTIONS)
    health = check_resources(compiled)
    zero = torch.zeros_like(lhs)
    bias = torch.zeros_like(gamma)
    reference = [_q8(rows), _q8(rows)]
    bf16, stats = _activation(rows), _stats(rows)
    for source, scale, packed in zip((lhs, rhs), (gamma, delta), reference, strict=True):
        for row in range(rows):
            _g001_stats(source[row], zero[row], bf16[row], stats[:, row])
            _g001_norm_q8(source[row], stats[:, row], scale, bias, bf16[row], packed[row])
    actual, codes = _dequantize(out)
    expected, ref_codes = _dequantize(torch.cat(reference, dim=1))
    fp32 = torch.cat(tuple(
        value.float() * (value.float().square().mean(dim=1, keepdim=True) + EPS).rsqrt() * scale
        for value, scale in ((lhs, gamma), (rhs, delta))), dim=1)
    diff = int((codes.short() - ref_codes.short()).abs().max())
    cosine = float(torch.nn.functional.cosine_similarity(actual, expected).min())
    fp32_cosine = float(torch.nn.functional.cosine_similarity(actual, fp32.double()).min())
    assert (diff <= 1 and cosine > 0.99999 and fp32_cosine >= 0.999
            and torch.isfinite(actual).all()), (rows, diff, cosine, fp32_cosine)
    return dict(resources=health, max_code_difference=diff, min_cosine=cosine, min_fp32_cosine=fp32_cosine)


def artifact_component(path, component, runs, candidate):
    from flagmega.runtime import load, prepare_jit_kernel
    from flagmega.runtime.programs.kernel_programs import _verify_source_program_literals
    from flagmega.runtime.core.module import _resource_contract
    from flagmega.runtime.hal.nvidia.launch import compilation_knobs, compilation_options
    from flagmega.runtime.programs.program_arguments import project_arguments
    from numerics_mtp import FIRST_TOKEN, LENGTH, SLOT, external_values, read_prompt, HERE

    subprocess.run([sys.executable, "-m", "flagmega", "artifact", "verify", str(path), "--json"],
                   check=True, stdout=subprocess.DEVNULL)
    runtime = load(path, device="cuda:0")
    try:
        codegen = runtime.codegen
        target = runtime.manifest["target"]
        specs = codegen["kernels"]
        # Benchmark the entries recorded in each verified artifact. In particular,
        # g001's full schedule binds a sibling MLP down version that has since
        # changed. None of its MLP down entries belong to these intervals.
        _verify_source_program_literals(codegen, specs, runtime.kernels)
        values = external_values(runtime, "cuda:0")
        ids = values["input_ids"]
        prompt = read_prompt(HERE / "benchmark/prompts.json")[:6]
        if component == "embedding":
            ids.copy_(torch.tensor(prompt[:ids.numel()], dtype=ids.dtype, device=ids.device))
        elif component == "draft":
            ids.fill_(FIRST_TOKEN)
        else:
            start = 1 if candidate else 0
            ids.copy_(torch.tensor(prompt[start:start + ids.numel()], dtype=ids.dtype, device=ids.device))
        if "hidden_input" in values:
            full_hidden = activation(6 * D, 39580).reshape(6, D)
            start = 1 if candidate and component == "kv" else 0
            values["hidden_input"].copy_(full_hidden[start:start + ids.numel()].reshape_as(values["hidden_input"]))
        arguments = tuple(values.values())
        runtime._validate_external_arguments(arguments)
        assert not runtime._needs_device_dptr and not codegen["host_tensor_descriptor_specs"]
        pools = tuple(runtime._pool_values[pool["name"]] for pool in runtime.runtime_binding["pools"])
        roots = (*arguments, *pools, *runtime._function_offset_values)
        entries = tuple(zip(specs, runtime.kernels, strict=True))
        if component == "embedding":
            selected = tuple(entry for entry in entries if entry[0]["entry_symbol"] == "flagmega_main_program_0")
            repetitions = 1
        elif component == "draft":
            stop = next(index for index, (spec, _) in enumerate(entries)
                        if "layer_64_call.norm_stats" in spec["calls"])
            selected = entries[:stop + 1]
            repetitions = 5
        else:
            selected = entries
            repetitions = 1
        assert selected
        programs = []
        health = {}
        with compilation_knobs(target):
            for spec, kernel in selected:
                assert spec["program_kind"] == "ordinary"
                contract = _resource_contract({**codegen, "num_warps": spec["num_warps"]}, target, device="cuda:0",
                                              requires_grid_wide_sync=spec["requires_grid_wide_sync"])
                options = compilation_options(
                    contract, target, floating_point_contract=runtime.ir_module.metadata.get("floating_point_contract"))
                if spec.get("compile_options", {}).get("ptx_options") == "":
                    options.pop("ptx_options", None)
                options.update(spec.get("compile_options", {}))
                local = project_arguments(spec["argument_bindings"], roots)
                dynamic = spec["dynamic_argument_indices"]
                program = prepare_jit_kernel(kernel, local, dynamic, grid=tuple(spec["grid"]), contract=contract,
                                             allocation_device="cuda:0", **options)
                programs.append((program, tuple(local[index] for index in dynamic)))
                health[spec["entry_symbol"]] = check_resources(program.compiled_kernel)

        def launch():
            if component == "kv":
                position = int(candidate)
                values[LENGTH].fill_(position)
                values[SLOT].fill_(position)
            for _ in range(repetitions):
                for program, dynamic in programs:
                    program.launch(*dynamic)

        graph = capture(launch)
        for _ in range(10):
            graph.replay()
        samples = [timed(graph, 128) for _ in range(runs)]
        graph.reset()
        return {"artifact": str(path), "runs_ms": samples, "resources": health,
                "entries": [spec["entry_symbol"] for spec, _ in selected]}
    finally:
        runtime.close()


def gdn_management(runs):
    from flagmega.dialects.quantized.iq4_xs_q8_1.ops.gdn_fused_q8 import STATE_VIEWS

    banks = []
    for dtype, shape in STATE_VIEWS.values():
        value = torch.ones((48, *shape[1:], *dtype.lanes), device="cuda", dtype=getattr(torch, dtype.elem_type.value))
        banks.append((value, torch.empty_like(value)))
    length, saved = (torch.zeros(1, device="cuda", dtype=torch.int32) for _ in range(2))

    def launch(backup):
        if backup:
            for live, destination in banks:
                destination.copy_(live)
        saved.copy_(length)

    candidate = capture(lambda: launch(False))
    baseline = capture(lambda: launch(True))
    return dict(paired_ms=pair(candidate, baseline, runs, 128), bytes_copied_by_g001=sum(
        live.numel() * live.element_size() for live, _ in banks), common_work="save draft sequence length")


def wave_measurement(rows, runs):
    wave = NormWave(rows)
    candidate = {key: value for key, value in default_geometry(rows).items() if key in G001_NORMS}
    down = DOWN_GEOMETRIES[0]
    graphs = (
        wave.graph(candidate, down), wave.graph(G001_NORMS, down), wave.graph({}, down),
    )
    measurements = []
    for index in range(runs):
        order = (0, 1, 2) if index % 2 == 0 else (2, 1, 0)
        samples = {i: timed(graphs[i], NORM_REPEATS) for i in order}
        measurements.append([samples[i] for i in range(3)])
    return dict(config=candidate, g001_config=G001_NORMS, raw_ms=measurements,
                paired_ms=[[a - control, b - control] for a, b, control in measurements],
                resources=wave.projection_resources)


def benchmark(rows, runs, report, save, suite, baseline):
    if rows != 6:
        raise ValueError("The 64-layer suite boundary requires six verifier rows.")
    config = json.loads((suite / "suite.json").read_text())
    g001_config = json.loads((baseline / "suite.json").read_text())
    if (config["checkpoint"], config["target"]) != (g001_config["checkpoint"], g001_config["target"]):
        raise ValueError("Candidate and g001 must use the same checkpoint and target.")
    report["checkpoint"] = config["checkpoint"]
    report["baseline"] = str(baseline)
    report["candidate"] = str(suite)
    report["numerical_gate"] = {
        "norm": gate_norm(rows, {key: value for key, value in default_geometry(rows).items() if key in G001_NORMS}),
        "dual": {count: gate_dual(count) for count in range(1, 7)},
    }
    components = report["components"] = {}
    components["norm_wave"] = wave_measurement(rows, runs)
    components["gdn_management"] = gdn_management(runs)
    save()
    for name, artifact, baseline_artifact in (
        ("embedding", "verify_t6", "verify_t6"),
        ("draft", "draft_mtp1", "draft_mtp1"),
        ("kv", "draft_kv_t5", "draft_kv_t6"),
    ):
        candidate = artifact_component(suite / artifact, name, runs, True)
        g001 = artifact_component(baseline / baseline_artifact, name, runs, False)
        components[name] = dict(candidate=candidate, g001=g001,
                                paired_ms=list(zip(candidate["runs_ms"], g001["runs_ms"], strict=True)))
        save()
    pairs = [tuple(sum(items) for items in zip(*run, strict=True))
             for run in zip(*(item["paired_ms"] for item in components.values()), strict=True)]
    candidate, g001 = [list(samples) for samples in zip(*pairs, strict=True)]
    assert all(sample > 0 for sample in (*candidate, *g001))
    report.update(runs=candidate, runs_ms=candidate, baseline_runs_ms=g001, paired_ms=pairs,
                  numerics="pass")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, choices=range(1, 7), default=6)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--runs-json", type=Path, required=True)
    parser.add_argument("--sweep", choices=("norm", "projection", "embedding"))
    job_dir = os.environ.get("FLAGMEGA_JOB_DIR")
    parser.add_argument("--suite", type=Path, default=Path(job_dir) / "suite" if job_dir else None)
    parser.add_argument("--baseline-suite", type=Path, default=Path(__file__).resolve().parents[2]
                        / ".local/optimize/artifacts/g001_mtp_suite")
    args = parser.parse_args()
    if args.runs < 2 or torch.cuda.get_device_capability() != (12, 0):
        parser.error("Requires at least two runs on SM120 CUDA")
    report = dict(command=shlex.join([sys.executable, *sys.argv]), unit="ms", environment=_environment(),
                  rows=args.rows, boundary=BOUNDARY, runs=[], runs_ms=[])

    report["environment"]["flagmega"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    report["environment"]["target"] = "nvidia-sm120"
    device = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    graphics, memory = subprocess.check_output(
        ["nvidia-smi", "-i", device, "--query-gpu=clocks.applications.graphics,clocks.applications.memory",
         "--format=csv,noheader"], text=True).strip().split(", ", 1)
    report["environment"]["application_clocks"] = {"graphics": graphics, "memory": memory}

    def save():
        _write(args.runs_json, report)

    if args.sweep == "norm":
        sweep_norm(args.rows, args.runs, report, save)
    elif args.sweep == "projection":
        sweep_projection(args.runs, report, save)
    elif args.sweep == "embedding":
        sweep_embedding(args.runs, report, save)
    else:
        if args.suite is None:
            parser.error("--suite is required outside a dispatched job")
        benchmark(args.rows, args.runs, report, save, args.suite, args.baseline_suite)
    save()


if __name__ == "__main__":
    main()
