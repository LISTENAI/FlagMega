# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Gate, sweep and time the SM120 six-row IQ4_XS attention projection suite."""
import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from itertools import product
import json
import math
from pathlib import Path
import shlex
from statistics import median
import sys

import torch
import triton

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from bench_iq4_xs_q8_1_attn_proj import (
    Config, LUT, SHAPES, accepted_prepare, activation, capture, dot_references,
    environment, output_metrics, time_graph, weight,
)
from bench_iq4_xs_q8_1_mlp_glu import kernel_stats
from flagmega.runtime.backends.triton.kernels.nvidia.sm120.iq4_xs_q8_1.warp_row import iq4_q8_gemm_mma, iq4_q8_gemm_warp_row, iq4_q8_gemv_warp_row, q8_prepare_warp_row, q8_prepare_warp_row_m
from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1.warp_row import (
    MULTIROW_PREPARE_CONFIGS, MULTIROW_PROJECTION_CONFIGS, PREPARE_WARPS,
    PROJECTION_CONFIGS, PTX_OPTIONS, MultirowConfig,
)

KERNEL = "iq4_q8_attn_proj_m6"
BOUNDARY = (
    "64-layer multi-row T=6 GDN+GQA IQ4_XS projection suite total GPU kernel time per verify step "
    "(shared Q8_1 prepare (M=6) + 48x[10240,5120] + 48x[6144,5120] + 64x[5120,6144] + "
    "16x[12288,5120] + 32x[1024,5120] at M=6, >=128MB cold-DRAM rotating weights, CUDA events)"
)
GPU = "NVIDIA GeForce RTX 5060 Ti"
MTP = (5120, 10240, 0)
GEMV_PREPARE_GEOMETRIES = tuple(product((4, 8), (48, 80)))
OPTIONS = dict(num_stages=1, enable_fp_fusion=False)


@dataclass
class Projection:
    family: str
    slot: int
    shape: tuple
    weight: torch.Tensor
    outputs: tuple

    @property
    def rows(self):
        return self.outputs[0].shape[0]


def projection(family, slot, w, rows=6):
    n, k = SHAPES[family] if family != "mtp_eh_proj" else MTP[:2]
    mode = 2 if family == "gqa_qg" else 0
    outputs = ((rows, 24, 256),) * 2 if mode else ((rows, n),)
    return Projection(family, slot, (n, k, mode), w,
                      tuple(torch.empty(s, dtype=torch.bfloat16, device="cuda") for s in outputs))


def workload():
    seed = 0xa36758d7

    def next_seed():
        nonlocal seed
        seed = (seed + 0x9e3779b9) & 0xffffffff
        return seed

    weights = {f: [weight(n, k, next_seed()) for _ in range(4)] for f, (n, k) in SHAPES.items()}
    groups = []
    for layer in range(64):
        slot = layer % 4
        gdn = slot != 3
        rotation = (layer - layer // 4) % 4 if gdn else (layer // 4) % 4
        families = ("gdn_qkv", "gdn_z") if gdn else ("gqa_qg", "gqa_k", "gqa_v")
        groups.append((activation(6 * 5120, next_seed()).reshape(6, 5120), [
            projection(f, rotation, weights[f][rotation]) for f in families]))
        groups.append((activation(6 * 6144, next_seed()).reshape(6, 6144), [
            projection("out", slot, weights["out"][slot])]))
    rotation_bytes = sum(w.numel() for slots in weights.values() for w in slots)
    logical_bytes = sum(p.weight.numel() for _, calls in groups for p in calls)
    if (len(groups), sum(len(calls) for _, calls in groups), rotation_bytes, logical_bytes) != (
            128, 208, 401080320, 3832545280):
        raise ValueError("Cold rotation or model projection inventory differs from the timing contract")
    n, k, _ = MTP
    mtp = (activation(6 * k, next_seed()).reshape(6, k), [
        projection("mtp_eh_proj", 0, weight(n, k, next_seed()))])
    return groups, mtp, rotation_bytes, logical_bytes


def prepare(x, q, config):
    rows, k = x.shape
    if isinstance(config, MultirowConfig):
        return q8_prepare_warp_row_m[(triton.cdiv(rows * (k // 32), config.tile),)](
            x, q, K=k, ROWS=rows, **config.constexprs(), num_warps=config.num_warps,
            maxnreg=config.maxnreg, enable_static_shared=False, ptx_options=config.ptx_options, **OPTIONS)
    warps, cap = config
    return q8_prepare_warp_row[(triton.cdiv(rows * (k // 32), warps),)](
        x, q, k, warps, rows, num_warps=warps, maxnreg=cap, enable_static_shared=False,
        ptx_options=PTX_OPTIONS, **OPTIONS)


def project(q, p, config, *, fp32_output=None):
    n, k, mode = p.shape
    rows = q.shape[0]
    fp32 = fp32_output is not None
    y, z = (fp32_output, fp32_output) if fp32 else (p.outputs[0], p.outputs[-1])
    mode = 0 if fp32 else mode
    if isinstance(config, Config):
        return iq4_q8_gemv_warp_row[(triton.cdiv(n, config.warps * config.rows),)](
            q, p.weight, y, z, n, k, mode, fp32, config.warps, config.rows, config.cache,
            config.pipelined, num_warps=config.warps, maxnreg=config.maxnreg,
            enable_static_shared=False, ptx_options=PTX_OPTIONS, **OPTIONS)
    jit = iq4_q8_gemm_mma if config.algorithm == "mma" else iq4_q8_gemm_warp_row
    return jit[(triton.cdiv(n, config.tile),)](
        q, p.weight, y, z, N=n, K=k, ROWS=rows, MODE=mode, OUT_FP32=fp32,
        num_warps=config.num_warps, maxnreg=config.maxnreg,
        enable_static_shared=bool(config.shared_bytes), ptx_options=config.ptx_options,
        **config.constexprs(), **OPTIONS)


def resource_gate(kernel, shared_bytes=0):
    stats = kernel_stats(kernel)
    if (any(stats[key] for key in ("n_spills", "ptxas_spill_store_bytes", "ptxas_spill_load_bytes",
                                  "ttgir_convert_layout_count"))
            or stats["shared_bytes"] != shared_bytes or shared_bytes > 4096
            or stats["ptx_bar_sync_count"] > (2 if shared_bytes else 0)):
        raise ValueError(f"Resource gate failed: {stats}")
    return stats


def gate_prepare(groups, row_counts, configs):
    q8_inputs = {}
    stats = {}
    for rows in row_counts:
        for x, _ in groups:
            k = x.shape[1]
            q = torch.empty((rows, k // 32, 36), dtype=torch.uint8, device=x.device)
            expected = torch.empty_like(q)
            for dtype in (torch.bfloat16, torch.float32):
                # FP32 samples have additional mantissa bits to exercise tie behavior.
                source = x[:rows] if dtype == torch.bfloat16 else (
                    x[:rows].float() + torch.arange(k, device=x.device).remainder(11) * (2. ** -19))
                accepted_prepare[(triton.cdiv(k // 32, 4),)](source, expected, k, rows, num_warps=4)
                geometries = GEMV_PREPARE_GEOMETRIES if rows == 1 else (configs[k],)
                for config in geometries:
                    compiled = prepare(source, q, config)
                    key = f"{rows},{k},{dtype}"
                    if rows == 1:
                        key += f",{config[0]},{config[1]}"
                    if key not in stats:
                        stats[key] = resource_gate(compiled)
                    if not torch.equal(q, expected):
                        raise ValueError(f"Q8_1 byte parity failed for {key}")
                if dtype == torch.bfloat16:
                    q8_inputs[id(x), rows] = q.clone()
    return q8_inputs, stats


@dataclass
class Reference:
    q8: torch.Tensor
    p: Projection
    exact: torch.Tensor
    integer_dot: torch.Tensor


def references(groups, q8_inputs, max_rows):
    by_weight = defaultdict(list)
    for x, calls in groups:
        q = q8_inputs[id(x), max_rows]
        for p in calls:
            by_weight[p.family, p.slot].append((x, q, p))
    lut = torch.tensor(LUT, device="cuda", dtype=torch.float32)
    by_shape = defaultdict(list)
    for calls in by_weight.values():
        xs = [v for x, _, _ in calls for v in x[:max_rows]]
        qs = [v for _, q, _ in calls for v in q]
        exact, dot = dot_references(calls[0][2].weight, xs, qs, lut)
        for (x, _, p), fp, int_dot in zip(calls, exact.split(max_rows), dot.split(max_rows), strict=True):
            by_shape[p.shape].append((x, p, fp, int_dot))
    return {rows: {shape: [Reference(q8_inputs[id(x), rows], p, fp[:rows], d[:rows])
                           for x, p, fp, d in entries]
                   for shape, entries in by_shape.items()} for rows in {rows for _, rows in q8_inputs}}


def fields(x, mode):
    if not mode:
        return (x,)
    x = x.reshape(x.shape[0], 24, 2, 256)
    return tuple(x[:, :, i, :] for i in range(2))


def dot_metrics(actual, expected, *, bit_exact, bf16):
    if bf16:
        expected = expected.to(torch.bfloat16)
    if bit_exact:
        bits = torch.int16 if bf16 else torch.int32
        if not torch.equal(actual.contiguous().view(bits), expected.contiguous().view(bits)):
            raise ValueError("DP4A Q8_1 integer-dot bit parity failed")
        return 1., 0.
    cosine, rel = output_metrics(actual, expected)
    # FP32 also meets the standalone fast-iteration gate.
    if cosine < (.9999 if bf16 else .99999) or rel > (.005 if bf16 else 1e-5):
        raise ValueError(f"MMA Q8_1 integer-dot parity failed: cosine={cosine}, rel_err={rel}")
    return cosine, rel


def gate_projections(entries, config):
    rows, n = entries[0].exact.shape
    bit_exact = not isinstance(config, MultirowConfig) or config.algorithm == "dp4a"
    shared = config.shared_bytes if isinstance(config, MultirowConfig) else 0
    fp32 = torch.empty((rows, n), dtype=torch.float32, device="cuda")
    results = dict(projections=len(entries), tensors=0, min_cosine=1., max_rel_err=0.,
                   min_q8_cosine=1., max_q8_rel_err=0.)
    kernels = {}
    for ref in entries:
        kbf = project(ref.q8, ref.p, config)
        kfp = project(ref.q8, ref.p, config, fp32_output=fp32)
        if not kernels:
            kernels = dict(bf16=resource_gate(kbf, shared), fp32=resource_gate(kfp, shared))
        mode = ref.p.shape[2]
        outputs = [o[:rows] for o in ref.p.outputs]
        for actual, exact, dot in zip((*outputs, fp32), (*fields(ref.exact, mode), ref.exact),
                                      (*fields(ref.integer_dot, mode), ref.integer_dot), strict=True):
            cos, err = output_metrics(actual, exact)
            dot_cos, dot_err = dot_metrics(actual, dot, bit_exact=bit_exact, bf16=actual.dtype == torch.bfloat16)
            results["min_cosine"] = min(results["min_cosine"], cos)
            results["max_rel_err"] = max(results["max_rel_err"], err)
            results["min_q8_cosine"] = min(results["min_q8_cosine"], dot_cos)
            results["max_q8_rel_err"] = max(results["max_q8_rel_err"], dot_err)
            results["tensors"] += 1
    return dict(**results, kernels=kernels)


def gate_all(refs, configs):
    checks = {}
    for rows, shapes in sorted(refs.items()):
        row_configs = ({s: Config(*c) for s, c in PROJECTION_CONFIGS.items()} if rows == 1 else configs)
        checks[rows] = {shape_key(shape): gate_projections(entries, row_configs[shape])
                        for shape, entries in shapes.items()}
        print(json.dumps(dict(rows=rows, numerics=checks[rows])), flush=True)
    return checks


def shape_key(shape):
    return ",".join(map(str, shape))


def screen_geometries(algorithm):
    if algorithm == "dp4a":
        for (warps, rpw), pipe, unroll in product(
                ((2, 2), (4, 2), (8, 2), (2, 4), (4, 4)), (False, True), (0, 1)):
            for cache in ((0, 1, 4, 3) if (warps, rpw) == (4, 2) else (0, 1, 4)):
                yield MultirowConfig("dp4a", warps, 128, cache, rows_per_warp=rpw,
                                     pipelined=pipe, unroll=unroll)
    else:
        for (warps, split), load, cache in product(
                ((4, 1), (4, 2), (4, 4), (8, 2), (8, 4)), (0, 1), (1, 3, 4)):
            yield MultirowConfig("mma", warps, 128, cache, k_split=split, load_mode=load)


def record_trial(ledger, item):
    with ledger.open("a") as out:
        out.write(json.dumps(item) + "\n")


def graph_samples(launches, runs):
    graph, stream = capture(launches)
    yield from time_graph(graph, stream, runs)


def sweep(refs, groups, ledger, runs):
    winners = {}
    for shape, entries in refs[6].items():
        exemplar = entries[0]
        n, k, _ = shape
        count = triton.cdiv(128 * 1024 ** 2, exemplar.p.weight.numel())
        rotating = [projection(exemplar.p.family, i, weight(n, k, 87031 + i)) for i in range(count)]
        qualified = {}
        for algorithm in ("dp4a", "mma"):
            trials = {}

            def measure(config, phase):
                if config in trials:
                    return
                item = dict(shape=shape, rows=6, family=algorithm, phase=phase, config=asdict(config),
                            projections_per_graph=count, runs_ms=[])
                trials[config] = item
                try:
                    item["gate"] = gate_projections(entries, config)
                    item["runs_ms"].extend(graph_samples(
                        lambda: [project(exemplar.q8, p, config) for p in rotating], runs))
                    item["median_ms_per_projection"] = median(item["runs_ms"]) / count
                except (ValueError, RuntimeError, triton.CompilationError) as error:
                    item["error"] = str(error)
                record_trial(ledger, item)

            def ranked():
                return sorted((item for item in trials.values() if "median_ms_per_projection" in item),
                              key=lambda item: item["median_ms_per_projection"])

            for config in screen_geometries(algorithm):
                measure(config, "screen")
            finalists = ranked()[:5 if algorithm == "dp4a" else 3]
            caps = (80, 96, 112, 128) if algorithm == "dp4a" else (80, 96, 128)
            for item, cap, ctas in product(finalists, caps, (1, 2, 3, 4)):
                config = MultirowConfig(**item["config"])
                measure(replace(config, maxnreg=cap, min_ctas=ctas), "refine")
            if algorithm == "dp4a":
                for item in ranked()[:2]:
                    config = MultirowConfig(**item["config"])
                    for stream, evict in ((True, True), (False, False), (True, False)):
                        measure(replace(config, stream_store=stream, q_evict_last=evict), "stores-and-q8")
            qualified[algorithm] = ranked()[:3]
            print(json.dumps(dict(shape=shape, algorithm=algorithm, trials=len(trials),
                                  finalists=qualified[algorithm])), flush=True)
        if not all(qualified.values()):
            raise ValueError(f"No gated head-to-head result for {shape} at M=6")
        winners[shape_key(shape)] = sorted(
            [item for items in qualified.values() for item in items],
            key=lambda item: item["median_ms_per_projection"])
        ledger.with_suffix(".json").write_text(json.dumps(winners, indent=2) + "\n")

    for k in PREPARE_WARPS:
        subset = [(x, calls) for x, calls in groups if x.shape[1] == k]
        xs = [x for x, _ in subset]
        q = torch.empty((6, k // 32, 36), dtype=torch.uint8, device="cuda")
        qualified = []
        for warps, cap, ctas, packed in product((2, 4, 8), (32, 48, 80), (1, 2, 4), (True, False)):
            config = MultirowConfig("prepare", warps, cap, 0, min_ctas=ctas, packed_store=packed)
            item = dict(prepare_k=k, rows=6, config=asdict(config), runs_ms=[])
            try:
                _, item["gate"] = gate_prepare(subset, (6,), {k: config})
                # Keep the MTP preparation timing long enough to resolve a single launch.
                copies = triton.cdiv(64, len(xs))
                item["runs_ms"].extend(graph_samples(
                    lambda: [prepare(x, q, config) for x in xs * copies], runs))
                item["median_ms_per_prepare"] = median(item["runs_ms"]) / (len(xs) * copies)
                qualified.append(item)
            except (ValueError, RuntimeError, triton.CompilationError) as error:
                item["error"] = str(error)
            record_trial(ledger, item)
        if not qualified:
            raise ValueError(f"No gated preparation config for K={k}")
        winners[f"prepare,{k}"] = sorted(qualified, key=lambda item: item["median_ms_per_prepare"])[:3]
        ledger.with_suffix(".json").write_text(json.dumps(winners, indent=2) + "\n")
    return winners


def suite_launches(groups, rows, configs, prep):
    q = {k: torch.empty((rows, k // 32, 36), dtype=torch.uint8, device="cuda") for k in (5120, 6144)}

    def launches():
        for x, calls in groups:
            k = x.shape[1]
            prepare(x[:rows], q[k], prep[k])
            for p in calls:
                project(q[k], p, configs[p.shape])

    return launches


def polish(groups, winners, ledger, runs):
    configs = {shape: MultirowConfig(**winners[shape_key(shape)][0]["config"])
               for shape in MULTIROW_PROJECTION_CONFIGS}
    prep = {k: MultirowConfig(**winners[f"prepare,{k}"][0]["config"]) for k in PREPARE_WARPS}

    def measure(coordinate):
        item = dict(coordinate=coordinate, configs={shape_key(s): asdict(c) for s, c in configs.items()},
                    prepare={k: asdict(c) for k, c in prep.items()}, runs_ms=[])
        try:
            launches = suite_launches(groups, 6, configs, prep)
            launches()
            item["runs_ms"].extend(graph_samples(launches, runs))
            item["median_ms"] = median(item["runs_ms"])
        except (ValueError, RuntimeError, triton.CompilationError) as error:
            item["error"] = str(error)
        record_trial(ledger, item)
        return item.get("median_ms", math.inf)

    if not math.isfinite(measure("stage-a")):
        raise ValueError("Full suite failed with Stage A winners.")
    for choices, coordinates in ((configs, [shape for shape in configs if shape != MTP]),
                                 (prep, [5120, 6144])):
        for key in coordinates:
            coordinate = f"prepare,{key}" if isinstance(key, int) else shape_key(key)
            finalists = winners[coordinate][:3]
            if choices is configs and len({item["family"] for item in finalists}) == 1:
                runner = next(item for item in winners[coordinate]
                              if item["family"] != finalists[0]["family"])
                if runner["median_ms_per_projection"] <= finalists[0]["median_ms_per_projection"] * 1.05:
                    finalists = [*finalists[:2], runner]
            best, best_ms = choices[key], measure(coordinate)
            for item in finalists:
                config = MultirowConfig(**item["config"])
                if config == choices[key]:
                    continue
                choices[key] = config
                elapsed = measure(coordinate)
                if elapsed < best_ms:
                    best, best_ms = config, elapsed
            choices[key] = best
    median_ms = measure("final")
    if not math.isfinite(median_ms):
        raise ValueError("Full suite failed with the polished configs.")
    result = dict(configs={shape_key(s): asdict(c) for s, c in configs.items()},
                  prepare={k: asdict(c) for k, c in prep.items()}, median_ms=median_ms)
    ledger.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


def timing(args, groups, rotation_bytes, logical_bytes, checks, prepare_stats, env):
    rows = args.rows
    configs = (MULTIROW_PROJECTION_CONFIGS if rows > 1 else
               {shape: Config(*c) for shape, c in PROJECTION_CONFIGS.items()})
    prep = MULTIROW_PREPARE_CONFIGS if rows > 1 else {k: (w, 48) for k, w in PREPARE_WARPS.items()}
    launches = suite_launches(groups, rows, configs, prep)
    launches()
    graph, stream = capture(launches)
    result = dict(command=shlex.join([sys.executable, *sys.argv]), runs=[], unit="ms",
                  environment=env, kernel=KERNEL, metric="latency_ms", direction="lower", rows=rows,
                  boundary=BOUNDARY.replace("T=6", f"T={rows}").replace("M=6", f"M={rows}"),
                  logical_bytes=logical_bytes, rotation_bytes=rotation_bytes,
                  configs={shape_key(s): asdict(c) for s, c in configs.items()},
                  prepare={k: asdict(c) if isinstance(c, MultirowConfig) else c for k, c in prep.items()},
                  prepare_resources=prepare_stats, numerics=checks)
    for value in time_graph(graph, stream, args.runs):
        if not math.isfinite(value) or value <= 0.:
            raise ValueError(f"Invalid GPU timing {value!r}")
        result["runs"].append(value)
        args.runs_json.write_text(json.dumps(result, indent=2) + "\n")
        print(f"time\t{KERNEL}\t{len(result['runs'])}\t{value!r} ms", flush=True)
    print(json.dumps(dict(median_ms=median(result["runs"]), runs=result["runs"])), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, choices=range(1, 7), default=6)
    parser.add_argument("--runs", type=int, default=3)
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument("--runs-json", type=Path)
    output.add_argument("--sweep", type=Path, metavar="LEDGER_JSONL")
    output.add_argument("--polish", type=Path, metavar="STAGE_A_JSON")
    output.add_argument("--gate-only", action="store_true")
    args = parser.parse_args()
    if args.runs < 2 or ((args.sweep or args.polish) and args.rows != 6):
        parser.error("Require at least two timing samples and M=6 for a sweep.")
    torch.set_float32_matmul_precision("highest")
    env = environment()
    if env["gpu"] != GPU or torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError(f"Require the leased RTX 5060 Ti, got {env}")
    groups, mtp, rotation_bytes, logical_bytes = workload()
    if args.polish:
        polish(groups, json.loads(args.polish.read_text()), args.polish.with_name("suite_polish.jsonl"), args.runs)
        return
    full = [*groups, mtp]
    row_counts = (args.rows,) if args.gate_only or args.sweep else range(1, 7)
    q8_inputs, prepare_stats = gate_prepare(full, row_counts, MULTIROW_PREPARE_CONFIGS)
    refs = references(full, q8_inputs, max(row_counts))
    if args.sweep:
        sweep(refs, full, args.sweep, args.runs)
        return
    checks = gate_all(refs, MULTIROW_PROJECTION_CONFIGS)
    if not args.gate_only:
        timing(args, groups, rotation_bytes, logical_bytes, checks, prepare_stats, env)


if __name__ == "__main__":
    main()
