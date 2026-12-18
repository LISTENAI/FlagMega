# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Gate and time one CUDA graph replay of SM120 multi-row GQA decode."""

import argparse
from dataclasses import asdict, replace
from itertools import product
import json
import os
from pathlib import Path
import re
import shlex
from statistics import median
import subprocess
import sys
from types import SimpleNamespace

import torch
import triton
from triton.errors import TritonError

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from bench_gdn_layer_core import graph_kernel_count
from bench_gqa_decode_attn import loop_barriers, time_replays
from flagmega.runtime.backends.triton.kernels.nvidia.sm120.gqa_decode import DEFAULT_CONFIG, MULTIROW_DEFAULT_CONFIGS, MultiRowDecodeConfig, launch_decode_layer, launch_decode_layer_m
from flagmega.ir import tensor_type
from flagmega.runtime.states.paged_attention import PagedAttentionState
from flagmega.ir.schemas.states.paged_attention import PagedAttentionStateConfig
from flagmega.ir.ops.nn.attention.paged_attention import paged_attention_scalar_value
from flagmega.ir.ops.nn.attention.rope import RoPE


GATE_POSITIONS = (0, 1, 32, 96, 160, 254, 300)
HEAD_ROW_TILES = ((2, 2), (1, 6), (6, 1), (3, 2), (2, 3), (1, 3), (3, 1), (1, 2), (2, 1))
WARP_UNROLL_TILES = ((4, 1), (4, 2), (4, 4), (8, 1), (8, 2))


class Workload:
    def __init__(self, rows, pos, layers, dtype):
        self.rows, self.pos, self.layers, self.dtype = rows, pos, layers, dtype
        self.pages = max(4, triton.cdiv(pos + rows, 256))
        self.physical_pages = (3, 1, 0, 2, *range(4, self.pages))
        self.table = torch.tensor([self.physical_pages], device="cuda", dtype=torch.int32)
        self.seq_lens = torch.full((1,), pos, device="cuda", dtype=torch.int32)
        self.slot_mapping = torch.full((1,), -1, device="cuda", dtype=torch.int64)
        self.query_start_loc = torch.full((2,), -1, device="cuda", dtype=torch.int32)
        rng = torch.Generator(device="cuda").manual_seed(104729)

        def rand(shape, std=0.5, mean=0.0, dtype=dtype):
            values = torch.randn(shape, device="cuda", generator=rng, dtype=torch.float32)
            return (values * std + mean).to(dtype)

        self.cache = torch.empty((self.pages, layers, 2, 256, 4, 256), device="cuda", dtype=dtype)
        self.active_pages = self.physical_pages[:triton.cdiv(pos + rows, 256)]
        for page in self.active_pages:
            self.cache[page].copy_(rand(self.cache.shape[1:]))
        self.new_slots = tuple((self.physical_pages[t // 256], t % 256) for t in range(pos, pos + rows))
        freqs = 10000000.0 ** (-torch.arange(32, device="cuda", dtype=torch.float32) / 32)
        angles = (torch.arange(pos, pos + rows, device="cuda")[:, None, None] * freqs).repeat(1, 1, 2)
        self.cosine, self.sine = angles.cos(), angles.sin()
        self.q = rand((layers, rows, 24, 256))
        self.gate = rand(self.q.shape)
        self.k = rand((layers, rows, 4, 256))
        self.v = rand(self.k.shape)
        self.q_weight = rand((layers, 256), 0.2, 1.0, torch.float32)
        self.k_weight = rand(self.q_weight.shape, 0.2, 1.0, torch.float32)
        self.out = torch.empty_like(self.q)

    def reset(self):
        # Rewind the shared cursor. Prefix rows stay fixed and each launch
        # replaces the whole appended chunk and its metadata.
        self.seq_lens.fill_(self.pos)

    def launch(self, config):
        launch = launch_decode_layer if self.rows == 1 else launch_decode_layer_m
        kernels = []
        for i in range(self.layers):
            kernels.extend(launch(
                self.q[i], self.gate[i], self.k[i], self.v[i], self.q_weight[i], self.k_weight[i],
                self.cosine, self.sine, self.cache, self.seq_lens, self.slot_mapping, self.table, self.out[i], i,
                round_intermediates=self.dtype == torch.bfloat16, advance_sequence=i == self.layers - 1,
                config=config, query_start_loc=self.query_start_loc,
            ))
        return kernels

    def cache_rows(self):
        return torch.stack([self.cache[page, :, :, offset] for page, offset in self.new_slots], dim=2)


def reference(work):
    bf16 = work.dtype == torch.bfloat16
    if bf16:
        config = PagedAttentionStateConfig(work.layers, 4, 256, block_size=256, num_blocks=work.pages)
        state = PagedAttentionState(
            work.cache.clone().view(config.storage_shape), work.query_start_loc.clone(),
            torch.full_like(work.seq_lens, work.pos), work.slot_mapping.clone(), work.table, config,
        )
        query_type = tensor_type("bfloat16", (work.rows, 24, 256))
        context = SimpleNamespace(torch=torch)
    else:
        head_to_kv = torch.arange(24, device="cuda") // 6
        positions = torch.arange(work.pos + work.rows, device="cuda")
        causal = positions <= positions[-work.rows:, None]

    def norm_rope(x, weight):
        wide = x.float()
        norm = (wide * torch.rsqrt(wide.square().mean(-1, keepdim=True) + 1e-6) * weight).to(x.dtype)
        return RoPE.apply_rotary(norm, work.cosine, work.sine, 64, torch)

    outputs, cache_rows = [], []
    for i in range(work.layers):
        q = norm_rope(work.q[i], work.q_weight[i])
        k = norm_rope(work.k[i], work.k_weight[i])
        v = work.v[i]
        if bf16:
            state.append(k, v, layer_id=i, advance_sequence=i == work.layers - 1)
            attended = paged_attention_scalar_value(
                q, query_type, state, i, scale=0.0625, layout=("seq", "head", "dim"),
                context=context, probability_rounding="normalized" if work.rows == 1 else "none",
            )
        else:
            pages = work.cache[list(work.active_pages), i]
            prefix = pages.transpose(0, 1).reshape(2, -1, 4, 256)[:, :work.pos]
            keys = torch.cat((prefix[0], k))[:, head_to_kv]
            values = torch.cat((prefix[1], v))[:, head_to_kv]
            scores = torch.einsum("thd,shd->ths", q, keys) * 0.0625
            probs = scores.masked_fill(~causal[:, None, :], -torch.inf).softmax(-1)
            attended = torch.einsum("ths,shd->thd", probs, values)
        gate = work.gate[i].float().sigmoid().to(work.dtype)
        outputs.append((attended.to(work.dtype) * gate).to(work.dtype))
        cache_rows.append(torch.stack((k, v)))
    return torch.stack(outputs), torch.stack(cache_rows)


def metrics(actual, expected, dtype, label):
    # Use the original GQA benchmark's per-layer peak-relative metric.
    actual, expected = (tensor.double().flatten(1) for tensor in (actual, expected))
    abs_error = (actual - expected).abs().amax(-1)
    peak = torch.maximum(actual.abs().amax(-1), expected.abs().amax(-1))
    norm = actual.norm(dim=1) * expected.norm(dim=1)
    cosine = ((actual * expected).sum(dim=1) / norm).clamp(-1, 1)
    rel_error = abs_error / peak
    valid = actual.isfinite().all(dim=1) & expected.isfinite().all(dim=1) & (norm > 0)
    if dtype == torch.float32:
        valid &= (cosine > 0.999999) & (abs_error <= 1e-5)
    else:
        valid &= (cosine > 0.9999) & (rel_error <= 1e-2)
    if not valid.all().item():
        index = int((~valid).nonzero()[0].item())
        raise ValueError(f"{label} layer {index}: cosine={cosine[index].item()}, "
                         f"max_abs_diff={abs_error[index].item()}, max_rel_err={rel_error[index].item()}")
    return {"cosine": cosine.min().item(), "max_abs_diff": abs_error.max().item(),
            "max_rel_err": rel_error.max().item()}


def compare(work, expected):
    metadata = (work.slot_mapping.tolist(), work.query_start_loc.tolist(), work.seq_lens.tolist())
    if metadata != ([work.pos], [0, work.rows], [work.pos + work.rows]):
        raise ValueError(f"GQA metadata for rows={work.rows}, pos={work.pos}: {metadata}")
    output, rows = expected
    actual = work.cache_rows()
    return {
        label: metrics(actual_tensor, expected_tensor, work.dtype, label)
        for label, actual_tensor, expected_tensor in (
            ("output", work.out, output), ("key", actual[:, 0], rows[:, 0]), ("value", actual[:, 1], rows[:, 1]),
        )
    }


def audit_kernels(kernels):
    reports = {}
    for kernel in dict.fromkeys(kernels):
        name = kernel.name
        ptx, ttgir = kernel.asm["ptx"], kernel.asm["ttgir"]
        if not name.startswith("flagmega_main_") or ("attn" in name and not re.search(r"scf\.(?:for|while)\b", ttgir)):
            raise ValueError(f"Unexpected kernel symbol or missing KV loop: {name}")
        report = {
            "n_regs": kernel.n_regs,
            "n_spills": kernel.n_spills,
            "shared_bytes": kernel.metadata.shared,
            "local_memory_declarations": len(re.findall(r"(?m)^\s*\.local\s", ptx)),
            "ttgir_convert_layout_count": ttgir.count("ttg.convert_layout"),
            "hot_loop_cta_barriers": loop_barriers(ptx),
        }
        if any(report[k] for k in report.keys() - {"n_regs", "shared_bytes"}):
            raise ValueError(f"{name} resource gate: {report}")
        if reports.setdefault(name, report) != report:
            raise ValueError(f"{name} has per-layer resource variation: {reports[name]}, {report}")
    return reports


def validate(config, work, expected):
    work.reset()
    work.slot_mapping.fill_(-1)
    work.query_start_loc.fill_(-1)
    work.out.fill_(float("nan"))
    for page, offset in work.new_slots:
        work.cache[page, :, :, offset].fill_(float("nan"))
    kernels = work.launch(config)
    return {"numerics": compare(work, expected), "audit": audit_kernels(kernels)}


def gate_rows(rows, config, *, layers=2, positions=GATE_POSITIONS):
    reports = []
    for pos, dtype in product(positions, (torch.float32, torch.bfloat16)):
        work = Workload(rows, pos, layers, dtype)
        reports.append({"rows": rows, "pos": pos, "dtype": str(dtype), **validate(config, work, reference(work))})
    return reports


def capture(work, config, stream):
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        work.reset()
        work.launch(config)
        work.reset()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph, stream=stream):
        work.launch(config)
    launches = graph_kernel_count(graph)
    if launches != work.layers + 1:
        raise ValueError(f"Expected {work.layers + 1} graph launches, found {launches}")
    graph.instantiate()
    return graph, launches


def configurations(rows):
    if rows == 6:
        geometries = HEAD_ROW_TILES
    else:
        geometries = ((1, rows), (3, 1), (2, 1), (2, 2))
    for (heads, tile_rows), (warps, unroll), early_value, bf16_query in product(
        geometries, WARP_UNROLL_TILES, (False, True), (False, True) if rows == 6 else (True,),
    ):
        yield MultiRowDecodeConfig(heads, tile_rows, warps, unroll,
                                   issue_v_with_k=early_value, q_in_bf16=bf16_query)


def sweep(rows, work, stream, path, runs):
    expected = reference(work)
    tried, passing = set(), []

    def measure(config):
        if config in tried:
            return
        tried.add(config)
        entry = {"rows": rows, "config": asdict(config), "runs": []}
        try:
            entry.update(validate(config, work, expected))
            graph, entry["launches"] = capture(work, config, stream)
            for elapsed in time_replays(work, graph, stream, runs):
                entry["runs"].append(elapsed)
            passing.append((median(entry["runs"]), config, entry))
        except (ValueError, TritonError, RuntimeError) as error:
            entry["error"] = str(error)
        print(json.dumps(entry), file=log, flush=True)

    with path.open("w") as log:
        for config in configurations(rows):
            measure(config)
        if rows == 6:
            seen_geometries = set()
            for _, config, _ in sorted(passing, key=lambda point: point[0]):
                geometry = (config.heads_per_cta, config.rows_per_cta, config.num_warps, config.kv_unroll)
                if geometry in seen_geometries:
                    continue
                seen_geometries.add(geometry)
                for cap, clamped in product((None, 80, 96, 128), (False, True)):
                    measure(replace(config, maxnreg=cap, clamped_tiles=clamped))
                if len(seen_geometries) == 3:
                    break

        # Recheck the best timed candidates over the complete matrix before
        # promoting one. Store rejected finalists alongside all sweep samples.
        for elapsed, config, entry in sorted(passing, key=lambda point: point[0]):
            finalist = {"rows": rows, "config": entry["config"], "median_ms": elapsed}
            try:
                finalist["full_gates"] = gate_rows(rows, config)
            except (ValueError, TritonError, RuntimeError) as error:
                finalist["error"] = str(error)
                print(json.dumps(finalist), file=log, flush=True)
                continue
            print(json.dumps(finalist), file=log, flush=True)
            print(f"M={rows} sweep winner: {json.dumps(entry)}", flush=True)
            return
    raise RuntimeError(f"No fully qualified M={rows} configuration. See {path}.")


def environment():
    gpu = torch.cuda.get_device_properties(0)
    name, driver = subprocess.check_output(
        ["nvidia-smi", "-i", f"GPU-{gpu.uuid}", "--query-gpu=name,driver_version", "--format=csv,noheader"],
        text=True,
    ).strip().split(", ")
    flagtree = subprocess.check_output(
        ["git", "-C", str(Path(triton.__file__).resolve().parents[2]), "rev-parse", "HEAD"], text=True,
    ).strip()
    return {"gpu": name, "driver": driver, "torch": torch.__version__, "flagtree": flagtree}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=6, choices=range(1, 7))
    parser.add_argument("--seq-len", type=int, default=96, help="number of cached prefix tokens")
    parser.add_argument("--layers", type=int, default=16, choices=range(1, 17))
    parser.add_argument("--runs", type=int, default=3)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--runs-json", type=Path)
    mode.add_argument("--sweep", type=Path, metavar="SWEEP_JSONL")
    args = parser.parse_args()
    if args.runs < 2 or not 0 <= args.seq_len <= 4096 - args.rows:
        parser.error("expected at least two runs and a prefix and chunk fitting in 4096 tokens")
    if args.sweep and args.rows == 1:
        parser.error("the sweep is for rows 2 through 6")
    if torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError("the benchmark requires the leased SM120 GPU")

    work = Workload(args.rows, args.seq_len, args.layers, torch.bfloat16)
    stream = torch.cuda.Stream()
    if args.sweep:
        sweep(args.rows, work, stream, args.sweep, args.runs)
        return

    configs = {1: DEFAULT_CONFIG, **MULTIROW_DEFAULT_CONFIGS}
    for rows, config in configs.items():
        for report in gate_rows(rows, config):
            print(f"gate {json.dumps(report)}", flush=True)
    config = configs[args.rows]
    # Also gate the actual layer count and prefix that will be timed.
    timing_gate = validate(config, work, reference(work))
    print(f"timed config {json.dumps(asdict(config))} gate {json.dumps(timing_gate)}", flush=True)
    graph, launches = capture(work, config, stream)
    print(f"CUDA graph kernel launches: {launches}", flush=True)
    result = {
        "command": shlex.join([f"PYTHONPATH={os.environ.get('PYTHONPATH', '')}", sys.executable, *sys.argv]),
        "runs": [],
        "unit": "ms",
        "environment": environment(),
    }
    for i, ms in enumerate(time_replays(work, graph, stream, args.runs), 1):
        print(f"run {i}: {ms} ms", flush=True)
        result["runs"].append(ms)
        args.runs_json.write_text(json.dumps(result, indent=2) + "\n")
    print(f"median: {median(result['runs'])} ms", flush=True)


if __name__ == "__main__":
    main()
