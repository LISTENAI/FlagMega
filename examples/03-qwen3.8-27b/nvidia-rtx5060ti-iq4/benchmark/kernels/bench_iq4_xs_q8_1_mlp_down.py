#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Numerically gated cold-DRAM MLP down benchmark for one to six rows."""
import argparse
import itertools
import json
from pathlib import Path
import shlex
import statistics
import subprocess
import sys

import torch
from flagmega.runtime.backends.triton.kernels.nvidia.sm120.iq4_xs_q8_1 import mlp_down as kernels
from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1.mlp_down import prepare_geometry, projection_geometry

N, K, LAYERS, SLOTS = 5120, 17408, 64, 4
LUT = [-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113]
FLAGTREE = "/mnt/home-nas/work/repo/flagtree"


def mix(x):
    x = ((x ^ (x >> 16)) * 0x7feb352d) & 0xffffffff
    x = ((x ^ (x >> 15)) * 0x846ca68b) & 0xffffffff
    return x ^ (x >> 16)


def noise(bits):
    return (bits >> 8).float() * (2.0 / 16777216.0) - 1.


def fill_iq4(seed):
    # Same unsigned integer mix, scale, and code generation as fill_iq4.
    bits = mix(torch.arange(N*K//256, device="cuda", dtype=torch.int64) ^ seed)
    blocks = torch.empty((bits.numel(), 136), device="cuda", dtype=torch.uint8)
    blocks[:, :2] = ((1.5 + .5 * noise(bits)) * 1e-5).half().view(torch.uint8).reshape(-1, 2)
    blocks[:, 2] = (bits >> 16).byte()
    blocks[:, 3] = (bits >> 24).byte()
    for j in range(4):
        blocks[:, 4+j] = (bits >> (8*j)).byte()
    for j in range(32):
        code = mix((bits + j*0x9e3779b9) & 0xffffffff)
        blocks[:, 8+4*j:12+4*j] = code.int().view(torch.uint8).reshape(-1,4)
    return blocks.reshape(N, K//256*136)


def dequant(w):
    blocks = w.reshape(N,K//256,136)
    dw = blocks[..., :2].contiguous().view(torch.float16).float()
    hi = blocks[..., 2].int() | (blocks[...,3].int()<<8)
    g = torch.arange(8, device="cuda")
    lo = blocks[..., 4+g//2].int() >> (4*(g%2))
    scale = ((lo & 15) | (((hi[...,None] >> (2*g)) & 3) << 4))-32
    codes = blocks[...,8:].reshape(N,K//256,8,16).long()
    lut = torch.tensor(LUT,device="cuda",dtype=torch.float32)
    val = torch.cat((lut[codes & 15], lut[codes >> 4]), dim=-1)
    return val.reshape(N,K//32,32), (dw * scale).reshape(N,K//32)


def quant_reference(x):
    groups = x.float().reshape(*x.shape[:-1], K // 32, 32)
    d = groups.abs().amax(-1,keepdim=True) * (1./127.)
    q = torch.where(d == 0, 0., torch.round(groups/d)).clamp(-127,127)
    return q, d.half().float()


class Bench:
    def __init__(self, rows=1):
        self.rows = rows
        self.seed = 0xa36758d7
        self.weights = [fill_iq4(self.key()) for _ in range(SLOTS)]
        x, r = [], []
        for _ in range(LAYERS):
            x.append(self.random(K))
            r.append(self.random(N))
        x, r = torch.stack(x)[:, None], torch.stack(r)[:, None]
        if rows > 1:
            extra_x = self.random(LAYERS * (rows - 1) * K).reshape(LAYERS, rows - 1, K)
            extra_r = self.random(LAYERS * (rows - 1) * N).reshape(LAYERS, rows - 1, N)
            x, r = torch.cat((x, extra_x), dim=1), torch.cat((r, extra_r), dim=1)
        self.data = {}
        self.refs = {}
        self.q_refs = {}
        torch.backends.cuda.matmul.allow_tf32 = False
        for dtype in (torch.float32, torch.bfloat16):
            self.data[dtype] = (x.to(dtype), r.to(dtype), torch.empty_like(r, dtype=dtype))
            self.refs[dtype] = (torch.empty_like(r), torch.empty_like(r))
            q, d = quant_reference(self.data[dtype][0])
            full_d = self.data[dtype][0].float().reshape_as(q).abs().amax(-1) * (1. / 127.)
            header = torch.stack((d.squeeze(-1), full_d * q.sum(-1)), dim=-1).half()
            packed = torch.cat((header.view(torch.uint8), q.to(torch.int8).view(torch.uint8)), dim=-1)
            self.q_refs[dtype] = (q, d, packed)
        self.q = torch.empty((rows, K // 32, 36), device="cuda", dtype=torch.uint8)

        for slot, w in enumerate(self.weights):
            codes, scales = dequant(w)
            mat = (codes * scales[..., None]).reshape(N, K)
            for dtype, (x, _, _) in self.data.items():
                raw, quant = self.refs[dtype]
                raw[slot::SLOTS] = x[slot::SLOTS].float() @ mat.T
                q, d, _ = self.q_refs[dtype]
                q = q[slot::SLOTS].reshape(-1, K // 32, 32)
                d = d[slot::SLOTS].reshape(-1, K // 32)
                acc = torch.zeros((q.shape[0], N), device="cuda")
                # The 32 signed-byte products and their sum are exact in FP32.
                for start in range(0, K // 32, 32):
                    end = min(start + 32, K // 32)
                    dots = torch.bmm(codes[:, start:end].transpose(0, 1),
                                     q[:, start:end].permute(1, 2, 0))
                    partial = dots * scales[:, start:end].T[:, :, None] * d[:, start:end].T[:, None, :]
                    acc += partial.sum(0).T
                quant[slot::SLOTS] = acc.reshape(-1, rows, N)
            del mat, codes, scales
        torch.cuda.synchronize()

    def key(self):
        self.seed = (self.seed+0x9e3779b9)&0xffffffff
        return self.seed

    def random(self,n):
        return .5*noise(mix(torch.arange(n,device="cuda",dtype=torch.int64)^self.key()))

    @staticmethod
    def options(warps, budget, ptx_options=""):
        return dict(num_warps=warps, maxnreg=budget, num_stages=1, enable_fp_fusion=False,
                    enable_static_shared=False, ptx_options=ptx_options)

    def prepare(self, x, prep, rows):
        warps, groups, *tuning = prep
        packed_store, min_ctas, budget = tuning if rows > 1 else (True, 0, 32)
        kwargs = {"PACKED_STORE": packed_store} if rows > 1 else {}
        ptx = f"--minnctapersm={min_ctas}" if min_ctas else ""
        return kernels.q8_prepare_mlp_down[(rows * (K // 32) // (warps * groups),)](
            x, self.q, K, warps, groups, ROWS=rows, **kwargs, **self.options(warps, budget, ptx))

    def down(self, r, y, weight, config, residual, rows):
        implementation, *geometry, budget = config
        ptx = ""
        if implementation == "wpr_dp4a":
            min_ctas = geometry.pop()
            ptx = f"--minnctapersm={min_ctas}" if min_ctas else ""
            warps, rows_per_warp, *_ = geometry
            tile = warps * rows_per_warp
            fn = kernels.iq4_xs_q8_mlp_down_wpr_dp4a
        elif implementation == "mma":
            split, tiles, *_ = geometry
            warps, tile = split * tiles, 16 * tiles
            fn = kernels.iq4_xs_q8_mlp_down_mma
        elif implementation == "dp4a_smem":
            warps, rows_per_warp = geometry
            tile = warps * rows_per_warp
            fn = kernels.iq4_xs_q8_mlp_down_dp4a_smem
        else:
            warps, rows_per_warp, _, _ = geometry
            tile = warps * rows_per_warp or 1
            fn = kernels.iq4_xs_q8_mlp_down if rows_per_warp else kernels.iq4_xs_q8_mlp_down_4w
        args = (rows, residual) if implementation != "m1" else (residual,)
        return fn[(N // tile,)](self.q, weight, r, y, N, K, *args, *geometry,
                                **self.options(warps, budget, ptx))

    def launch(self, dtype, prep, config, rows, residual=True, verify_q=False):
        x, r, y = self.data[dtype]
        if verify_q:
            actual_q = torch.empty_like(self.q_refs[dtype][2][:, :rows])
        for i in range(LAYERS):
            p = self.prepare(x[i], prep, rows)
            d = self.down(r[i], y[i], self.weights[i % SLOTS], config, residual, rows)
            if verify_q:
                actual_q[i].copy_(self.q[:rows])
        q_matches = not verify_q or torch.equal(actual_q, self.q_refs[dtype][2][:, :rows])
        return p, d, q_matches

    @staticmethod
    def stats(k):
        return dict(n_regs=k.n_regs, n_spills=k.n_spills,
                    convert_layout=k.asm["ttgir"].count("ttg.convert_layout"),
                    shared=k.metadata.shared)

    @staticmethod
    def clean(stats, *, zero_shared=False):
        return all(s["n_spills"] == 0 and s["convert_layout"] == 0
                   and (not zero_shared or s["shared"] == 0) for s in stats)

    def gate(self, prep, config, rows):
        checks = []
        for dtype in self.data:
            for residual in (False, True):
                p, d, q_matches = self.launch(dtype, prep, config, rows, residual, verify_q=True)
                stats = [self.stats(p), self.stats(d)]
                _, r, y = self.data[dtype]
                raw, quant = self.refs[dtype]
                actual = y[:, :rows].double()
                for kind, target in (("exact", quant), ("raw", raw)):
                    target = target[:, :rows]
                    expected = (target + r[:, :rows].float() if residual else target).double()
                    cosine = torch.nn.functional.cosine_similarity(actual, expected, dim=-1)
                    peak = torch.maximum(actual.abs().amax(-1), expected.abs().amax(-1))
                    relative = (actual - expected).abs().amax(-1) / peak
                    valid = (torch.isfinite(actual).all() & torch.isfinite(expected).all()
                             & (actual.norm(dim=-1) > 0).all() & (expected.norm(dim=-1) > 0).all())
                    c, e = float(cosine.min()), float(relative.max())
                    limit = (.999, .01) if kind == "raw" else (
                        (.99999, 1e-4) if dtype == torch.float32 else (.9999, .01))
                    passed = (bool(valid) and c > limit[0] and e <= limit[1]
                              and q_matches and self.clean(stats, zero_shared=config[0] == "wpr_dp4a"))
                    checks.append(dict(rows=rows, dtype=str(dtype), residual=residual, reference=kind,
                                       min_cosine=c, max_rel_err=e, q8_bytes_match=q_matches,
                                       passed=passed, stats=stats))
        return all(c["passed"] for c in checks), checks

    def time(self, prep, config, runs, dtype, rows, *, part="combined"):
        def workload():
            if part == "combined":
                self.launch(dtype, prep, config, rows)
            else:
                x, r, y = self.data[dtype]
                for i in range(LAYERS):
                    if part == "prepare":
                        self.prepare(x[i], prep, rows)
                    else:
                        self.down(r[i], y[i], self.weights[i % SLOTS], config, True, rows)

        if part == "down":
            # Give every isolated projection its own prequantized activation.
            x, _, _ = self.data[dtype]
            q = self.q
            layers_q = torch.empty((LAYERS, *q.shape), device=q.device, dtype=q.dtype)
            for i in range(LAYERS):
                self.q = layers_q[i]
                self.prepare(x[i], prep, rows)

            def workload():
                _, r, y = self.data[dtype]
                for i in range(LAYERS):
                    self.q = layers_q[i]
                    self.down(r[i], y[i], self.weights[i % SLOTS], config, True, rows)
                self.q = q

        workload()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            workload()
        values = []
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for _ in range(runs):
            for _ in range(3):
                graph.replay()
            start.record()
            graph.replay()
            end.record()
            end.synchronize()
            values.append(start.elapsed_time(end))
        return values


def write(path,data):
    pending = path.with_suffix(".json.tmp")
    pending.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def default_geometry(rows):
    if rows == 1:
        return (kernels.PREP_WARPS, kernels.PREP_GROUPS), ("m1", *kernels.DOWN_CONFIG)
    return prepare_geometry(rows), projection_geometry(rows)


def sweep(bench, rows, dtype, runs, job, all_rows, previous=()):
    prep, config = default_geometry(rows)
    path = job / f"sweep_m{rows}.json"
    results = list(previous)
    checked = {(tuple(e["prep"]), tuple(e["config"])) for e in results}

    def test(p, c):
        if (tuple(p), tuple(c)) in checked:
            return
        entry = dict(rows=rows, prep=p, config=c)
        try:
            x, r, y = bench.data[dtype]
            prepare = bench.prepare(x[0], p, rows)
            down = bench.down(r[0], y[0], bench.weights[0], c, True, rows)
            entry["stats"] = [bench.stats(prepare), bench.stats(down)]
            if bench.clean(entry["stats"]):
                passed, checks = bench.gate(p, c, rows)
                entry.update(passed=passed, checks=checks)
                if passed:
                    entry["runs"] = bench.time(p, c, runs, dtype, rows)
            else:
                entry["passed"] = False
        except Exception:
            import traceback
            entry["error"] = traceback.format_exc()
        results.append(entry)
        checked.add((tuple(p), tuple(c)))
        write(path, results)
        print({k: v for k, v in entry.items() if k != "checks"}, flush=True)
        return entry

    def winner(entries):
        return min((e for e in entries if "runs" in e),
                   key=lambda e: statistics.median(e["runs"]), default=None)

    if rows == 1 and all_rows:
        test(prep, config)
    elif rows == 1:
        test(prep, config)
        for p in ((4, 4), (4, 2)):
            test(p, config)
        prep_winner = winner(results)
        if prep_winner is None:
            raise RuntimeError("No prepare geometry passed the gate")
        prep = tuple(prep_winner["prep"])
        for (w, r), u, ld, reg in itertools.product(
                ((2, 1), (4, 1), (8, 1), (2, 2), (4, 2), (4, 0)),
                (1, 2), (False, True), (32, 40, 48, 56)):
            test(prep, ("m1", w, r, u, ld, reg))

    best = winner(results)
    if best is None:
        raise RuntimeError(f"No M={rows} configuration passed the gate")
    print("WINNER", rows, best["prep"], best["config"], best["runs"], flush=True)
    write(job / f"winner_m{rows}.json", best)
    if rows == 1:
        write(job / "sweep.json", results)
        write(job / "winner.json", best)



def sweep_multirow(bench, rows, runs, job, seeds):
    """Search projection geometry, scheduling, occupancy, then Q8 preparation."""
    prep, default = default_geometry(rows)
    path = job / f"sweep_m{rows}.json"
    results = []
    tested = set()
    dtypes = (torch.float32, torch.bfloat16)

    def record(entry):
        results.append(entry)
        write(path, results)
        print({k: v for k, v in entry.items() if k != "checks"}, flush=True)

    def test(p, c, stage):
        if (p, c, stage == "prepare") in tested:
            return
        tested.add((p, c, stage == "prepare"))
        entry = dict(rows=rows, prep=p, config=c, stage=stage)
        if stage == "prepare":
            stats = {}
            matches = {}
            for dtype in dtypes:
                x, _, _ = bench.data[dtype]
                expected = bench.q_refs[dtype][2][:, :rows]
                actual = torch.empty_like(expected)
                for i in range(LAYERS):
                    kernel = bench.prepare(x[i], p, rows)
                    actual[i].copy_(bench.q[:rows])
                stats[str(dtype)] = bench.stats(kernel)
                matches[str(dtype)] = torch.equal(actual, expected)
            entry.update(stats=stats, q8_bytes_match=matches,
                         passed=all(matches.values()) and bench.clean(stats.values(), zero_shared=True))
        else:
            # Compile and prune the measured specialization before running
            # the full two-dtype gate, which also covers no-residual output.
            stats = {}
            for dtype in dtypes:
                x, r, y = bench.data[dtype]
                prepare = bench.prepare(x[0], p, rows)
                down = bench.down(r[0], y[0], bench.weights[0], c, True, rows)
                stats[str(dtype)] = [bench.stats(prepare), bench.stats(down)]
            entry.update(stats=stats, passed=False)
            if all(bench.clean(pair, zero_shared=True) for pair in stats.values()):
                passed, checks = bench.gate(p, c, rows)
                entry.update(passed=passed, checks=checks)
        if entry["passed"]:
            entry["runs_ms"] = {
                str(dtype).removeprefix("torch."): bench.time(
                    p, c, runs, dtype, rows, part="prepare" if stage == "prepare" else "combined")
                for dtype in dtypes
            }
        record(entry)

    def rank(entry):
        medians = [statistics.median(values) for values in entry["runs_ms"].values()]
        return max(medians), sum(medians)

    def best(stage=None):
        return sorted((e for e in results if e["passed"] and
                       (e["stage"] == stage if stage else e["stage"] != "prepare")), key=rank)

    test(prep, default, "geometry")
    for config in seeds:
        test(prep, config, "geometry")
    geometries = ((2, 1), (4, 1), (8, 1), (2, 2), (4, 2), (8, 2), (2, 4), (4, 4))
    for warps, rpw in geometries:
        # Begin with enough registers for the largest tiles, then vary
        # occupancy around the finalists.
        test(prep, ("wpr_dp4a", warps, rpw, 4, 1, False, True, 0, 128), "geometry")
    if rows == 6:
        for warps, rpw in geometries:
            for ceiling in (56, 64, 80, 96):
                test(prep, ("wpr_dp4a", warps, rpw, 4, 1, False, True, 0, ceiling), "geometry")

        tested_geometries = set()
        for candidate in best("geometry"):
            kind, warps, rpw, *_, budget = candidate["config"]
            if (warps, rpw) in tested_geometries:
                continue
            tested_geometries.add((warps, rpw))
            for cache, pipeline, unroll, evict in itertools.product(
                    (4, 5, 1), (False, True), (1, 2), (True, False)):
                test(prep, (kind, warps, rpw, cache, unroll, pipeline, evict, 0, budget), "schedule")

        tested_schedules = set()
        for candidate in best():
            *schedule, _, _ = candidate["config"]
            if tuple(schedule) in tested_schedules:
                continue
            tested_schedules.add(tuple(schedule))
            for ceiling, min_ctas in itertools.product((56, 64, 80, 96, 128), (0, 1, 2, 4)):
                test(prep, (*schedule, min_ctas, ceiling), "occupancy")
            if len(tested_schedules) == 4:
                break

        for candidate in best()[:4]:
            kind, warps, rpw, cache, _, pipeline, evict, min_ctas, budget = candidate["config"]
            test(prep, (kind, warps, rpw, cache, 0, pipeline, evict, min_ctas, budget), "unroll")

    projection = best()
    if not projection:
        raise RuntimeError(f"No clean M={rows} projection passed the gate")
    test(prep, tuple(projection[0]["config"]), "prepare")
    prep_shapes = ((2, 1), (2, 2), (4, 1), (4, 2), (4, 4), (8, 1), (8, 2), (8, 4))
    prep_seeds = (32, 48, 64) if rows == 6 else (48,)
    for (warps, groups), packed, budget in itertools.product(prep_shapes, (True, False), prep_seeds):
        test((warps, groups, packed, 0, budget), tuple(projection[0]["config"]), "prepare")
    if rows == 6:
        for candidate in best("prepare")[:4]:
            warps, groups, packed, _, budget = candidate["prep"]
            for min_ctas in (1, 2, 4):
                test((warps, groups, packed, min_ctas, budget),
                     tuple(projection[0]["config"]), "prepare")
    for candidate, q8 in itertools.product(projection[:4], best("prepare")[:4]):
        test(tuple(q8["prep"]), tuple(candidate["config"]), "combined")

    # Confirm the best combined results after warming up both variants.
    finalists = best()[:5]
    for entry in finalists:
        entry["selection_runs_ms"] = entry["runs_ms"]
        entry["runs_ms"] = {
            str(dtype).removeprefix("torch."): bench.time(
                tuple(entry["prep"]), tuple(entry["config"]), runs, dtype, rows)
            for dtype in dtypes
        }
        print("FINALIST", rows, entry["prep"], entry["config"], entry["runs_ms"], flush=True)
    winner = min(finalists, key=rank)
    write(path, results)
    write(job / f"winner_m{rows}.json", winner)
    print("WINNER", rows, winner["prep"], winner["config"], winner["runs_ms"], flush=True)
    return [tuple(entry["config"]) for entry in sorted(finalists, key=rank)]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--rows", type=int, choices=range(1, 7), default=1)
    parser.add_argument("--dtype", choices=("float32", "bfloat16"))
    parser.add_argument("--job-dir", type=Path, required=True)
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--breakdown", action="store_true")
    parser.add_argument("--all-rows", action="store_true")
    args = parser.parse_args()
    if args.runs < 2:
        parser.error("--runs requires at least two measurements")
    job = args.job_dir
    gpu = torch.cuda.get_device_name(0)
    assert gpu == "NVIDIA GeForce RTX 5060 Ti" and torch.cuda.get_device_capability(0) == (12, 0)
    print("CUDA device", gpu, "torch", torch.__version__, flush=True)
    rows_to_test = list(range(6, 0, -1)) if args.all_rows else [args.rows]
    bench = Bench(max(rows_to_test))
    env = dict(gpu=gpu, driver=subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True).strip(),
        torch=str(torch.__version__),
        flagtree=subprocess.check_output(["git", "-C", FLAGTREE, "rev-parse", "HEAD"], text=True).strip())
    command = shlex.join([sys.executable, *sys.argv])
    if args.sweep:
        seeds = []
        if args.rows in (2, 3, 4, 5) and not args.all_rows:
            winner = job / "winner_m6.json"
            if winner.exists():
                seeds = [tuple(json.loads(winner.read_text())["config"])]
        for rows in rows_to_test:
            if rows == 1:
                dtype = getattr(torch, args.dtype or "bfloat16")
                sweep(bench, rows, dtype, args.runs, job, args.all_rows)
            else:
                winners = sweep_multirow(bench, rows, args.runs, job, seeds)
                if rows == 6:
                    seeds = list(dict.fromkeys(winners))
        return

    gates = []
    for rows in rows_to_test:
        prep, config = default_geometry(rows)
        _, checks = bench.gate(prep, config, rows)
        gates.extend(checks)
    write(job / ("numerics_all_rows.json" if args.all_rows else "numerics.json"), gates)
    print(json.dumps(gates), flush=True)
    if not all(check["passed"] for check in gates):
        raise RuntimeError("Numerical or compilation gate failed")

    if args.breakdown:
        breakdown = {}
        for rows in rows_to_test:
            prep, config = default_geometry(rows)
            breakdown[rows] = {
                name: {part: bench.time(prep, config, args.runs, getattr(torch, name), rows, part=part)
                       for part in ("prepare", "down", "combined")}
                for name in ("float32", "bfloat16")
            }
        write(job / "breakdown.json", dict(command=command, environment=env, runs_ms=breakdown))
        print(json.dumps(breakdown), flush=True)
        return

    measurements = []
    for rows in rows_to_test:
        prep, config = default_geometry(rows)
        dtype = args.dtype or ("bfloat16" if rows == 1 else "float32")
        companion = "float32" if dtype == "bfloat16" else "bfloat16"
        for index, output_dtype in enumerate((dtype, companion)):
            runs = bench.time(prep, config, args.runs, getattr(torch, output_dtype), rows)
            result = dict(command=command, runs=runs, runs_ms=runs, unit="ms", environment=env,
                          rows=rows, dtype=output_dtype)
            measurements.append(result)
            print(f"RUNS M={rows} {output_dtype}", runs, flush=True)
            if not args.all_rows:
                name = "runs.json" if index == 0 else (
                    "f32_runs.json" if output_dtype == "float32" else "bf16_runs.json")
                write(job / name, result)
    if args.all_rows:
        write(job / "all_rows_runs.json", measurements)


if __name__ == "__main__":
    main()
