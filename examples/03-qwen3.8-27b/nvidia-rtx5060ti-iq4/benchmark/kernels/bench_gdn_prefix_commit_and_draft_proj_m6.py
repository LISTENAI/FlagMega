# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare the g002 and candidate SM120 prefix commit and draft projections."""
import argparse
from dataclasses import asdict, replace
from hashlib import sha256
import importlib.util
from itertools import product
import json
from pathlib import Path
from statistics import median
import re
import shlex
import sys

import torch
import triton
import triton.language as tl
from triton.errors import TritonError

import flagmega

for _path in (Path(__file__).resolve().parent, Path(__file__).resolve().parents[1],
              Path(__file__).resolve().parents[2] / "mtp"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from bench_gdn_fused_2launch_q8 import CONV_OPTIONS, GATE_OPTIONS
from bench_gdn_layer_core_m6 import environment
from bench_iq4_xs_q8_1_attn_proj import Config, activation, capture, time_graph, weight
from bench_iq4_xs_q8_1_attn_proj_m6 import OPTIONS, Projection, prepare
from bench_iq4_xs_q8_1_mlp_glu import kernel_stats
from flagmega.codegen.triton import kernel_call_renderers
from flagmega.codegen.triton.programs import structured_programs
from flagmega.runtime.backends.triton.kernels.nvidia.sm120.iq4_xs_q8_1 import common as iq4_q8_kernels
from flagmega.codegen.triton.candidates.recurrent import gdn_fused_q8 as gdn_fused_q8_metadata
from flagmega.runtime.backends.triton.kernels.nvidia.sm120 import gdn_q8 as gdn
from flagmega.runtime.backends.triton.kernels.nvidia.sm120.iq4_xs_q8_1 import warp_row
from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1 import warp_row as renderer

LAYERS, ROWS, COUNT, ROTATIONS = 48, 6, 3, 4
DRAFT_ROTATIONS = 5
DRAFT = ((12288, 5120, 2), (1024, 5120, 0), (1024, 5120, 0), (5120, 6144, 0))
EH = (5120, 10240, 0)
COMPONENTS = ("prep_m6", "commit_prep_c3", "commit_core_c3", "draft_m1_5x", "draft_kv_eh_m4")
FUSION = dict(enable_fp_fusion=False)
PREP_OPTIONS = dict(enable_fp_fusion=True, ptx_options=renderer.PTX_OPTIONS)
BOUNDARY = ("GPU CUDA-event milliseconds per composite step: 48x M=6 GDN prep, "
            "one 48-layer COUNT=3 prefix commit, 5x M=1 draft Q/K/V/O, and 1x M=4 draft EH")
MIN_GAIN_MS = 0.25
TRANSACTION_ORDER = (COMPONENTS[3], *COMPONENTS[:3], COMPONENTS[4])


def snapshot_module(directory, rel_path):
    rel_path = Path(rel_path)
    package = ".".join(rel_path.relative_to("src").parent.parts)
    name = f"{package}._g002_{rel_path.stem}"
    path = directory / rel_path.name
    spec = importlib.util.spec_from_file_location(name, path)
    snapshot = importlib.util.module_from_spec(spec)
    sys.modules[name] = snapshot
    spec.loader.exec_module(snapshot)
    return snapshot


def write_json(path, data):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, indent=2) + "\n")
    pending.replace(path)


def empty(shape, dtype=torch.float32):
    return torch.empty(shape, device="cuda", dtype=dtype)


class Workload:
    def __init__(self):
        gen = torch.Generator(device="cuda").manual_seed(4242)

        def random(shape, dtype=torch.float32):
            return torch.randn(shape, device="cuda", dtype=dtype, generator=gen)

        self.histories = [random((LAYERS, 1280, 3, 8), torch.bfloat16) for _ in range(2)]
        self.states = [random((LAYERS, 48, 128, 128)).mul_(0.05) for _ in range(2)]
        self.qkv = random((LAYERS, ROWS, 10240), torch.bfloat16)
        self.x = random((LAYERS, ROWS, 5120), torch.bfloat16)
        packed = [
            (random((10240, 4)), weight(48, 5120, 123 + l), weight(48, 5120, 847 + l),
             random((48,)).mul_(0.3), random((48,)).mul_(0.3).sub_(1.))
            for l in range(LAYERS)
        ]
        sections = [part.view(torch.uint8).flatten() for layer in packed for part in layer]
        offsets = [0]
        for section in sections:
            offsets.append(offsets[-1] + section.numel())
        self.rdata = torch.cat(sections)
        self.offsets = torch.tensor(offsets[:-1], device="cuda", dtype=torch.int64).reshape(LAYERS, 5)
        self.weights = [
            tuple(self.rdata[offsets[l * 5 + j]:offsets[l * 5 + j + 1]].view(part.dtype)
                  for j, part in enumerate(layer))
            for l, layer in enumerate(packed)
        ]
        self.traces = torch.tensor([(q.data_ptr(), x.data_ptr()) for q, x in zip(self.qkv, self.x, strict=True)],
                                   device="cuda", dtype=torch.int64)
        self.verify_history = random(self.histories[0].shape, torch.bfloat16)
        self.verify_out = empty(self.verify_history.shape, torch.bfloat16)
        self.verify_conv = empty((ROWS, 10240))
        self.verify_beta = empty((ROWS, 48))
        self.verify_gate = empty((ROWS, 48))
        self.done = empty((48,), torch.int32)
        self.normalized = empty((LAYERS, ROWS, 10240))
        self.beta, self.gate = empty((LAYERS, ROWS, 48)), empty((LAYERS, ROWS, 48))
        self.commit_constants = (tl.float32, tl.float32, tl.float32, *CONV_OPTIONS[1:], GATE_OPTIONS[-1])
        self.draft = [tuple(self.projection(shape, 1, i, 4100 + i * 16 + j)
                            for j, shape in enumerate(DRAFT)) for i in range(DRAFT_ROTATIONS)]
        self.eh = [self.projection(EH, ROWS, i, 5100 + i) for i in range(ROTATIONS)]
        self.q = {}
        for rows, k in ((1, 5120), (1, 6144), *((m, 10240) for m in range(2, ROWS + 1))):
            for slot in range(DRAFT_ROTATIONS if rows == 1 else ROTATIONS):
                source = activation(rows * k, 6800 + slot + k + rows).reshape(rows, k)
                q = empty((rows, k // 32, 36), torch.uint8)
                config = (renderer.PREPARE_WARPS[k], 48) if rows == 1 else renderer.MULTIROW_PREPARE_CONFIGS[k]
                prepare(source, q, config)
                self.q[rows, k, slot] = q

    @staticmethod
    def projection(shape, rows, slot, seed):
        n, k, mode = shape
        outputs = ((rows, 24, 256),) * 2 if mode == 2 else ((rows, n),)
        return Projection("draft", slot, shape, weight(n, k, seed),
                          tuple(empty(s, torch.bfloat16) for s in outputs))

    def prep(self, module, layer, rows=ROWS, geometry=(128, 4, 64)):
        grid, warps, cap = geometry
        conv, wa, wb, dt, decay = self.weights[layer]
        options = dict(PREP_NUM_WARPS=warps, CONV_HEADS_PER_CTA=80 // (grid - 48)) if grid != 128 or warps != 4 else {}
        return module._gdn_prep_fused_q8_kernel[(grid,)](
            self.verify_history[layer], self.qkv[layer], conv, self.verify_conv,
            self.x[layer], wa, wb, dt, decay, self.verify_beta, self.verify_gate,
            self.done, *CONV_OPTIONS, True, *GATE_OPTIONS, ROWS=rows,
            history_out=self.verify_out[layer], num_warps=warps, maxnreg=cap, **options, **PREP_OPTIONS)

    def prep_outputs(self, layer, rows):
        return (self.verify_out[layer], self.verify_conv[:rows], self.verify_beta[:rows],
                self.verify_gate[:rows], self.done)

    def commit_prep(self, module, bank, count=COUNT):
        return module._gdn_commit_prefix_prep_kernel[(128, LAYERS)](
            self.histories[bank], self.histories[1-bank], self.traces, self.rdata, self.offsets,
            self.normalized, self.beta, self.gate, ROWS, count, *self.commit_constants,
            num_warps=4, maxnreg=64, **FUSION)

    def commit_core(self, module, bank, count=COUNT, geometry=None, layers=LAYERS):
        if geometry is None:
            grid, warps, cap, options = (48, 8, layers), 4, 128, {}
        else:
            tile, warps, cap, axis, cache = geometry
            axes = (128 // tile, 48) if axis == 1 else (48, 128 // tile)
            grid = (*axes, layers)
            options = dict(TILE_V=tile, NUM_WARPS=warps, CTA_ORDER=axis, BACKUP_CACHE=cache)
        return module._gdn_commit_prefix_kernel[grid](
            self.normalized, self.beta, self.gate, self.states[bank], self.states[1-bank],
            ROWS, count, True, num_warps=warps, maxnreg=cap, **options, **FUSION)

    def project(self, module, p, config, rows):
        n, k, mode = p.shape
        q = self.q[rows, k, p.slot]
        y, z = p.outputs[0], p.outputs[-1]
        if isinstance(config, Config):
            return module.iq4_q8_gemv_warp_row[(triton.cdiv(n, config.warps * config.rows),)](
                q, p.weight, y, z, n, k, mode, False, config.warps, config.rows, config.cache,
                config.pipelined, num_warps=config.warps, maxnreg=config.maxnreg,
                enable_static_shared=False, ptx_options=renderer.PTX_OPTIONS, **OPTIONS)
        return module.iq4_q8_gemm_warp_row[(triton.cdiv(n, config.tile),)](
            q, p.weight, y, z, N=n, K=k, ROWS=rows, MODE=mode, OUT_FP32=False,
            num_warps=config.num_warps, maxnreg=config.maxnreg, enable_static_shared=False,
            ptx_options=config.ptx_options, **config.constexprs(), **OPTIONS)

    def step(self, modules, slot, component=None, prep=None, core=None, draft=None, eh=None):
        if component is None:
            for part in TRANSACTION_ORDER:
                self.step(modules, slot, part, prep, core, draft, eh)
            return
        kernels, projection, config = modules
        if component == COMPONENTS[0]:
            for layer in range(LAYERS):
                self.prep(kernels, layer, **({} if prep is None else {"geometry": prep}))
        elif component == COMPONENTS[1]:
            self.commit_prep(kernels, slot % 2)
        elif component == COMPONENTS[2]:
            self.commit_core(kernels, slot % 2, geometry=core)
        elif component == COMPONENTS[3]:
            for i in range(5):
                for p in self.draft[(slot + i) % DRAFT_ROTATIONS]:
                    self.project(projection, p, Config(*config.PROJECTION_CONFIGS[p.shape]) if draft is None
                                 else draft[p.shape], 1)
        elif component == COMPONENTS[4]:
            self.project(projection, self.eh[slot], config.MULTIROW_PROJECTION_CONFIGS[EH] if eh is None else eh, 4)


def capture_steps(step, slots):
    def launch():
        for slot in range(slots):
            step(slot)

    launch()
    return capture(launch)


def graph_samples(step, runs, slots=ROTATIONS):
    graph, stream = capture_steps(step, slots)
    return [duration / slots for duration in time_graph(graph, stream, runs)]


def measure_pair(work, baseline, runs, prep, core):
    variants = {
        "baseline": (baseline, {}),
        "candidate": ((gdn, warp_row, renderer), dict(prep=prep, core=core)),
    }
    result = {name: {} for name in variants}
    banks = (*work.histories, *work.states)
    initial_banks = tuple(bank.clone() for bank in banks)
    for component in (None, *COMPONENTS):
        slots = DRAFT_ROTATIONS if component == COMPONENTS[3] else ROTATIONS
        if component == COMPONENTS[2]:
            work.commit_prep(baseline[0], 0)
        graphs = {}
        recorded = {}
        for name, (modules, options) in variants.items():
            graphs[name] = capture_steps(
                lambda slot: work.step(modules, slot, component, **options), slots)
            recorded[name] = []
        for run in range(runs):
            order = variants if run % 2 == 0 else reversed(variants)
            for name in order:
                for bank, initial in zip(banks, initial_banks, strict=True):
                    bank.copy_(initial)
                graph, stream = graphs[name]
                stream.wait_stream(torch.cuda.current_stream())
                recorded[name].append(next(time_graph(graph, stream, 1)) / slots)
        for name, times in recorded.items():
            result[name][component or "total"] = dict(runs_ms=times, median_ms=median(times))
    return result


def resources(kernel, *, sass=False):
    stats = kernel_stats(kernel)
    stats["ptx_local_instructions"] = len(re.findall(r"\b(?:ld|st)\.local\b", kernel.asm["ptx"]))
    if sass:
        stats["sass_local_instructions"] = len(re.findall(r"\b(?:LDL|STL)(?:\.|\s)", kernel.asm["sass"]))
    return stats


def assert_resources(stats):
    zero = ("n_spills", "ptxas_spill_store_bytes", "ptxas_spill_load_bytes",
            "ttgir_convert_layout_count", "ptx_local_instructions")
    if any(stats[key] for key in zero) or stats.get("sass_local_instructions", 0):
        raise ValueError(f"Resource gate failed: {stats}")


def differing_bytes(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    return torch.count_nonzero(actual.contiguous().view(torch.uint8) !=
                               expected.contiguous().view(torch.uint8)).item()


def compare_outputs(actual, expected):
    differences = [differing_bytes(a, b) for a, b in zip(actual, expected, strict=True)]
    if any(differences):
        raise ValueError(f"Byte parity failed: {differences}")


def projection_outputs(p, rows):
    return tuple(output[:rows] for output in p.outputs)


def verify_prep(work, baseline, config, *, layers=LAYERS, sass=False):
    stats = {}
    for rows in range(1, ROWS + 1):
        for layer in range(layers):
            work.prep(baseline, layer, rows)
            expected = tuple(t.clone() for t in work.prep_outputs(layer, rows))
            compiled = work.prep(gdn, layer, rows, config)
            stats[rows] = resources(compiled, sass=sass) if layer == 0 else stats[rows]
            assert_resources(stats[rows])
            compare_outputs(work.prep_outputs(layer, rows), expected)
    return stats


def verify_commit(work, baseline, geometry, *, sass=False):
    from numerics_mtp import GdnPrefixCommit

    # Use the same per-layer, single-row replay as audit_commit.
    prefix = GdnPrefixCommit.__new__(GdnPrefixCommit)
    prefix.layers, prefix.rows = LAYERS, ROWS
    prefix.banks = work.histories, work.states
    prefix.weights = work.weights
    prefix.trace_tensors = tuple(t for pair in zip(work.qkv, work.x, strict=True) for t in pair)
    prefix.prep_constants = work.commit_constants
    prefix.tiled_heads = True
    stats = {}
    for count in range(1, ROWS):
        work.commit_prep(baseline, 0, count)
        work.commit_core(baseline, 0, count)
        baseline_history = work.histories[1].clone()
        baseline_state = work.states[1].clone()
        prep = work.commit_prep(gdn, 0, count)
        core = work.commit_core(gdn, 0, count, geometry)
        item = {"prep": resources(prep, sass=sass), "core": resources(core, sass=sass)}
        for kernel in item.values():
            assert_resources(kernel)
        compare_outputs((work.histories[1], work.states[1]), (baseline_history, baseline_state))
        history_diff = state_diff = 0
        for layer, history, state in prefix.sequential_reference(count, parity=0):
            history_diff += differing_bytes(work.histories[1][layer], history)
            state_diff += differing_bytes(work.states[1][layer], state.reshape(48, 128, 128))
        if history_diff or state_diff:
            raise ValueError(f"Count {count} differs from sequential_reference: {history_diff}, {state_diff}")
        stats[count] = dict(**item, history_differing_bytes=history_diff, recurrent_differing_bytes=state_diff)
    return stats


def verify_projections(work, baseline, baseline_configs, draft, eh):
    stats = {}
    for p in (p for group in work.draft for p in group):
        work.project(baseline, p, Config(*baseline_configs.PROJECTION_CONFIGS[p.shape]), 1)
        expected = tuple(t.clone() for t in p.outputs)
        kernel = work.project(warp_row, p, draft[p.shape], 1)
        if str(p.shape) not in stats:
            stats[str(p.shape)] = resources(kernel, sass=True)
        assert_resources(stats[str(p.shape)])
        compare_outputs(p.outputs, expected)
    for rows in range(2, ROWS + 1):
        for p in work.eh:
            work.project(baseline, p, baseline_configs.MULTIROW_PROJECTION_CONFIGS[EH], rows)
            expected = tuple(t.clone() for t in projection_outputs(p, rows))
            kernel = work.project(warp_row, p, eh, rows)
            if f"eh_m{rows}" not in stats:
                stats[f"eh_m{rows}"] = resources(kernel, sass=True)
            assert_resources(stats[f"eh_m{rows}"])
            compare_outputs(projection_outputs(p, rows), expected)
    return stats


class Sweep:
    def __init__(self, ledger, runs):
        self.ledger, self.runs = ledger, runs

    def rank(self, name, configs, check, launch, qualify=None):
        results = []
        seen = set()
        for config in configs:
            if config in seen:
                continue
            seen.add(config)
            entry = {"component": name, "config": config if isinstance(config, tuple) else asdict(config)}
            try:
                stats = check(config)
                entry["resources"] = stats
                assert_resources(stats)
                times = graph_samples(lambda slot: launch(config, slot), self.runs)
                entry["runs_ms"] = times
                results.append((median(times), config))
            except (TritonError, RuntimeError, ValueError) as error:
                entry["error"] = str(error).strip()[-2400:]
            print(json.dumps(entry), file=self.ledger, flush=True)
        if not results:
            raise RuntimeError(f"No candidate passed the {name} sweep")
        # Recheck all numerically supported row counts before selecting a
        # timing winner. A candidate can compile cleanly at one row count.
        for duration, config in sorted(results, key=lambda entry: entry[0]):
            try:
                if qualify is not None:
                    qualify(config)
            except (TritonError, RuntimeError, ValueError) as error:
                print(json.dumps({"component": name, "rejected_winner": str(config),
                                  "error": str(error)}), file=self.ledger, flush=True)
                continue
            print(f"{name}: {len(results)}/{len(seen)} passed, {duration:.6f} ms, {config}", flush=True)
            return config
        raise RuntimeError(f"No candidate passed the full {name} gate")


def sweep_prep(work, kernels, sweep):
    work.prep(kernels, 0)
    expected = tuple(t.clone() for t in work.prep_outputs(0, ROWS))

    def check(geometry):
        kernel = work.prep(gdn, 0, geometry=geometry)
        compare_outputs(work.prep_outputs(0, ROWS), expected)
        return resources(kernel)

    return sweep.rank(
        "prep_m6", ((*g, cap) for g, cap in product(((128, 4), (68, 4), (128, 2), (128, 1)),
                                                   (48, 64, 80, 96))),
        check, lambda g, _: work.step((gdn, warp_row, renderer), 0, COMPONENTS[0], prep=g),
        lambda g: verify_prep(work, kernels, g, layers=1))


def sweep_workload(work, baseline, ledger, runs, exhaustive):
    kernels, projection, config = baseline
    sweep = Sweep(ledger, runs)
    prep = sweep_prep(work, kernels, sweep)

    work.commit_prep(gdn, 0)
    work.commit_core(kernels, 0, layers=1)
    expected_state = work.states[1][0].clone()

    def check_core(geometry):
        kernel = work.commit_core(gdn, 0, geometry=geometry, layers=1)
        compare_outputs((work.states[1][0],), (expected_state,))
        return resources(kernel)

    # Preserve the original source during the screen. The two distinct
    # 151 MB state banks already exceed L2 for each replay.
    core = sweep.rank(
        "commit_core_c3", (g for g in product((8, 16, 32), (2, 4, 8), (48, 64, 80, 96, 128),
                                            (0, 1, 2), (1, 2)) if g[0] % g[1] == 0),
        check_core, lambda g, _: work.commit_core(gdn, 0, geometry=g),
        lambda g: verify_commit(work, kernels, g))

    draft = {}
    for shape in dict.fromkeys(DRAFT):
        index = DRAFT.index(shape)
        p = work.draft[0][index]
        work.project(projection, p, Config(*config.PROJECTION_CONFIGS[shape]), 1)
        expected_outputs = tuple(t.clone() for t in p.outputs)

        def check_draft(candidate):
            kernel = work.project(warp_row, p, candidate, 1)
            compare_outputs(p.outputs, expected_outputs)
            return resources(kernel)

        draft[shape] = sweep.rank(
            f"draft_m1_{shape}", (Config(*g) for g in product((2, 4, 8), (1, 2), (48, 56, 64, 80),
                                                              (0, 1, 4), (False, True))),
            check_draft, lambda candidate, slot: work.project(warp_row, work.draft[slot][index], candidate, 1))

    eh = sweep_eh(work, projection, config, sweep, exhaustive)
    return dict(prep=prep, core=core, draft={str(k): asdict(v) for k, v in draft.items()}, eh=asdict(eh))


def sweep_draft_composite(work, baseline, ledger, runs):
    projection, config = baseline[1:]
    sweep = Sweep(ledger, runs)
    shapes = tuple(dict.fromkeys(DRAFT))
    selected = {shape: Config(*config.PROJECTION_CONFIGS[shape]) for shape in shapes}
    for shape in shapes:
        index = DRAFT.index(shape)
        p = work.draft[0][index]
        work.project(projection, p, selected[shape], 1)
        expected = tuple(t.clone() for t in p.outputs)

        def check(candidate):
            kernel = work.project(warp_row, p, candidate, 1)
            compare_outputs(p.outputs, expected)
            return resources(kernel)

        def launch(candidate, slot):
            work.step((gdn, warp_row, renderer), slot, COMPONENTS[3],
                      draft={**selected, shape: candidate})

        selected[shape] = sweep.rank(
            f"composite_draft_{shape}", (Config(*g) for g in product((2, 4, 8), (1, 2),
                                                                    (48, 56, 64, 80), (0, 1, 4),
                                                                    (False, True))),
            check, launch)
    return {str(shape): asdict(config) for shape, config in selected.items()}


def sweep_eh(work, projection, config, sweep, exhaustive):
    p = work.eh[0]
    work.project(projection, p, config.MULTIROW_PROJECTION_CONFIGS[EH], 4)
    expected_eh = tuple(t.clone() for t in projection_outputs(p, 4))

    def check_eh(candidate):
        kernel = work.project(warp_row, p, candidate, 4)
        compare_outputs(projection_outputs(p, 4), expected_eh)
        return resources(kernel)

    def qualify_eh(candidate):
        for rows in range(2, ROWS + 1):
            work.project(projection, p, config.MULTIROW_PROJECTION_CONFIGS[EH], rows)
            expected = tuple(t.clone() for t in projection_outputs(p, rows))
            assert_resources(resources(work.project(warp_row, p, candidate, rows)))
            compare_outputs(projection_outputs(p, rows), expected)

    geometry = dict(num_warps=(2, 4, 8), rows_per_warp=(1, 2, 4), maxnreg=(64, 80, 96, 112, 128),
                    cache_mode=(1, 4), pipelined=(False, True), unroll=(0, 1),
                    stream_store=(False, True), q_evict_last=(False, True), min_ctas=(1, 2))
    base = config.MULTIROW_PROJECTION_CONFIGS[EH]

    def rank_eh(name, choices):
        return sweep.rank(name, choices, check_eh,
                          lambda candidate, slot: work.project(warp_row, work.eh[slot], candidate, 4),
                          qualify_eh)

    if exhaustive:
        eh = rank_eh("draft_eh_m4", (replace(base, **dict(zip(geometry, values, strict=True)))
                                     for values in product(*geometry.values())))
    else:
        keys = ("num_warps", "rows_per_warp", "maxnreg", "cache_mode")
        eh = rank_eh("draft_eh_m4_geometry", (replace(base, **dict(zip(keys, values, strict=True)))
                                              for values in product(*(geometry[k] for k in keys))))
        keys = ("pipelined", "unroll", "stream_store", "q_evict_last", "min_ctas")
        eh = rank_eh("draft_eh_m4_options", (replace(eh, **dict(zip(keys, values, strict=True)))
                                             for values in product(*(geometry[k] for k in keys))))
        keys = ("num_warps", "rows_per_warp", "maxnreg", "cache_mode")
        eh = rank_eh("draft_eh_m4_polish", (replace(eh, **dict(zip(keys, values, strict=True)))
                                            for values in product(*(geometry[k] for k in keys))))
    return eh


def provenance_paths():
    import numerics_mtp

    repo = Path(__file__).resolve().parents[5]
    package = Path(flagmega.__file__).resolve().parent
    package_sources = [
        Path(module.__file__).resolve()
        for module in (gdn, renderer, gdn_fused_q8_metadata, structured_programs, kernel_call_renderers)
    ] + [
        package / "codegen/triton/kernels/recurrent/gdn_fused_q8/platforms/nvidia/sm120/two_launch_q8.py.jinja",
    ]
    checkout_sources = [
        Path(__file__).resolve(), Path(numerics_mtp.__file__).resolve(),
        repo / "tests/codegen/triton/candidates/test_gdn_fused_2launch_q8.py",
        repo / "tests/compiler/test_iq4_xs_q8_1_warp_row.py",
    ]
    owned_sources = {
        (Path("src/flagmega") / path.relative_to(package)).as_posix(): path
        for path in package_sources
    }
    owned_sources.update({path.relative_to(repo).as_posix(): path for path in checkout_sources})
    return owned_sources, Path(iq4_q8_kernels.__file__).resolve()


def final_report(work, baseline, args):
    from numerics_mtp import PREFIX_COMMIT_CORE

    parameters = gdn_fused_q8_metadata.SM120_GDN_FUSED_Q8_MULTIROW_IMPLEMENTATION.parameters
    prep = (parameters.get("prep_grid", 128), parameters.get("prep_num_warps", 4),
            parameters["prep_maxnreg"])
    draft = {shape: Config(*renderer.PROJECTION_CONFIGS[shape]) for shape in set(DRAFT)}
    eh = renderer.MULTIROW_PROJECTION_CONFIGS[EH]
    gates = {
        "prep": verify_prep(work, baseline[0], prep, sass=True),
        "commit": verify_commit(work, baseline[0], PREFIX_COMMIT_CORE, sass=True),
        "projection": verify_projections(work, *baseline[1:], draft, eh),
    }
    print("M=1..6 prep, COUNT=1..5 commit, and draft numerical and resource gates passed", flush=True)
    report = measure_pair(work, baseline, args.runs, prep, PREFIX_COMMIT_CORE)
    runs = report["candidate"]["total"]["runs_ms"]
    gain = report["baseline"]["total"]["median_ms"] - median(runs)
    owned_sources, protected = provenance_paths()
    protected_sha256 = sha256(protected.read_bytes()).hexdigest()
    if protected_sha256 != "917b36093fc4ec7d8597129e20c8d7e7d1935b2170a3ce387ce3552ee9b5b0b4":
        raise RuntimeError("Protected IQ4 kernel hash changed")
    env = environment()
    env["flagtree_build_method"] = "local CMake TritonRelBuildWithAsserts"
    env["triton_version"] = triton.__version__
    report.update({
        "target": "nvidia-sm120",
        "environment": env,
        "source_sha256": {name: sha256(path.read_bytes()).hexdigest()
                          for name, path in owned_sources.items()},
        "protected_iq4_sha256": protected_sha256,
        "boundary": BOUNDARY,
        "baseline_name": "g002",
        "baseline_sha256": {p.name: sha256(p.read_bytes()).hexdigest()
                            for p in sorted((args.job_dir / "g002").glob("*.py"))},
        "command": shlex.join([sys.executable, *sys.argv]),
        "runs": runs,
        "runs_ms": runs,
        "median_ms": median(runs),
        "gain_ms": gain,
        "performance_gate": {"minimum_gain_ms": MIN_GAIN_MS, "passed": gain >= MIN_GAIN_MS},
        "commit_state_bytes": sum(t.nbytes for t in work.states),
        "draft_weight_bytes": sum(p.weight.nbytes for slots in work.draft for p in slots),
        "eh_weight_bytes": sum(p.weight.nbytes for p in work.eh),
        "geometry": dict(prep=prep, core=PREFIX_COMMIT_CORE, draft={str(k): asdict(v) for k, v in draft.items()},
                         eh=asdict(eh)),
        "measurement_order": TRANSACTION_ORDER,
        "metric": "composite GPU kernel time",
        "unit": "ms/step",
        "prompt": "deterministic synthetic inputs, seed 4242",
        "sampling": "none",
        "context": "ROWS=6, COUNT=3, 5 M=1 draft steps, M=4 EH",
        "gates": gates,
    })
    write_json(args.job_dir / "runs.json", report)
    print(json.dumps({key: report[key] for key in ("baseline", "candidate", "gain_ms", "performance_gate")},
                     indent=2), flush=True)
    # The job status records successful execution and numerical qualification.
    # The performance threshold determines whether the candidate qualifies for rollout.
    write_json(args.job_dir / "result.json", {
        "status": "succeeded", "numerics": "pass", "target": report["target"],
        "boundary": BOUNDARY, "baseline": "g002", "runs_ms": runs, "gain_ms": gain,
        "performance_gate": report["performance_gate"], "runs_file": str(args.job_dir / "runs.json"),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--job-dir", type=Path, required=True)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--baseline-only", action="store_true")
    actions.add_argument("--sweep", action="store_true")
    actions.add_argument("--sweep-prep", action="store_true")
    actions.add_argument("--sweep-eh", action="store_true")
    actions.add_argument("--sweep-draft-composite", action="store_true")
    parser.add_argument("--exhaustive-eh", action="store_true")
    args = parser.parse_args()
    if args.runs != 3:
        parser.error("The job receipt requires exactly three runs")
    if (torch.cuda.get_device_capability() != (12, 0) or
            torch.cuda.get_device_name() != "NVIDIA GeForce RTX 5060 Ti"):
        raise RuntimeError("Requires an NVIDIA GeForce RTX 5060 Ti (SM120)")
    baseline_dir = args.job_dir / "g002"
    source_dir = Path("src", "flagmega")
    baseline = tuple(snapshot_module(baseline_dir, source_dir / filename) for filename in (
        "runtime/backends/triton/kernels/nvidia/sm120/gdn_q8.py", "runtime/backends/triton/kernels/nvidia/sm120/iq4_xs_q8_1/warp_row.py",
        "codegen/triton/renderers/quantized/iq4_xs_q8_1/warp_row.py",
    ))
    work = Workload()
    if args.baseline_only:
        compiled = work.prep(baseline[0], 0)
        (args.job_dir / "g002-prep-m6.ptx").write_text(compiled.asm["ptx"])
        print(kernel_stats(compiled), flush=True)
        stats = {}
        for component in (None, *COMPONENTS):
            times = graph_samples(lambda slot: work.step(baseline, slot, component), args.runs)
            stats[component or "total"] = dict(runs_ms=times, median_ms=median(times))
        result = dict(environment=environment(), baseline=stats,
                      source_sha256={p.name: sha256(p.read_bytes()).hexdigest()
                                     for p in sorted(baseline_dir.glob("*.py"))})
        write_json(args.job_dir / "baseline.json", result)
        print(json.dumps(result, indent=2), flush=True)
    elif args.sweep:
        with (args.job_dir / "sweep.jsonl").open("w") as ledger:
            winners = sweep_workload(work, baseline, ledger, args.runs, args.exhaustive_eh)
        write_json(args.job_dir / "winners.json", winners)
    elif args.sweep_prep:
        with (args.job_dir / "sweep-prep.jsonl").open("w") as ledger:
            prep = sweep_prep(work, baseline[0], Sweep(ledger, args.runs))
        write_json(args.job_dir / "winner-prep.json", dict(prep=prep))
    elif args.sweep_eh:
        with (args.job_dir / "sweep-eh.jsonl").open("w") as ledger:
            eh = sweep_eh(work, *baseline[1:], Sweep(ledger, args.runs), args.exhaustive_eh)
        write_json(args.job_dir / "winner-eh.json", asdict(eh))
    elif args.sweep_draft_composite:
        with (args.job_dir / "sweep-draft-composite.jsonl").open("w") as ledger:
            draft = sweep_draft_composite(work, baseline, ledger, args.runs)
        write_json(args.job_dir / "winner-draft-composite.json", draft)
    else:
        final_report(work, baseline, args)


if __name__ == "__main__":
    main()
