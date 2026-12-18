# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Validate and time the 64-layer cold-DRAM IQ4_XS projection suite on SM120."""
import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
from functools import partial
from itertools import product
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

import torch
import triton
import triton.language as tl

from flagmega.runtime.backends.triton.kernels.nvidia.sm120.iq4_xs_q8_1.common import q8_prepare as accepted_prepare
from flagmega.runtime.backends.triton.kernels.nvidia.sm120.iq4_xs_q8_1.warp_row import iq4_q8_gemv_warp_row, q8_prepare_warp_row

KERNEL = "iq4_q8_attn_proj"
BOUNDARY = (
    "64-layer batch-1 GDN+GQA IQ4_XS projection suite total GPU kernel time per decode step "
    "(shared Q8_1 prepare + 48x[10240,5120] + 48x[6144,5120] + 64x[5120,6144] + "
    "16x[12288,5120] + 32x[1024,5120], >=128MB cold-DRAM rotating weights, CUDA events)"
)
SHAPES = {"gdn_qkv": (10240, 5120), "gdn_z": (6144, 5120), "gqa_qg": (12288, 5120),
          "gqa_k": (1024, 5120), "gqa_v": (1024, 5120), "out": (5120, 6144)}
LUT = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]


@triton.jit
def _mix(bits):
    bits = (bits ^ (bits >> 16)) * 0x7feb352d
    bits = (bits ^ (bits >> 15)) * 0x846ca68b
    return bits ^ (bits >> 16)


@triton.jit
def _noise(bits):
    return (bits >> 8).to(tl.float32) * (2. / 16777216.) - 1.


@triton.jit
def _fill_iq4(W, blocks, seed, B: tl.constexpr):
    # Exact packed bytes of sota_per_op_bench.py's fill_iq4, including the
    # deliberately small FP16 super-block scale and little-endian header.
    record = tl.program_id(0) * B + tl.arange(0, B)
    offset = tl.arange(0, 32)
    bits = _mix(record.to(tl.uint32) ^ seed.to(tl.uint32))
    delta = ((1.5 + .5 * _noise(bits)) * 1e-5).to(tl.float16).to(tl.uint16, bitcast=True)
    w = W.to(tl.pointer_type(tl.uint32))
    tl.store(w + record * 34, delta.to(tl.uint32) | (bits & 0xffff0000), record < blocks)
    tl.store(w + record * 34 + 1, bits, record < blocks)
    codes = _mix(bits[:, None] + offset[None, :].to(tl.uint32) * 0x9e3779b9)
    tl.store(w + record[:, None] * 34 + 2 + offset[None, :], codes, record[:, None] < blocks)


@triton.jit
def _fill_input(X, seed, K: tl.constexpr, B: tl.constexpr):
    index = tl.program_id(0) * B + tl.arange(0, B)
    value = .5 * _noise(_mix(index.to(tl.uint32) ^ seed.to(tl.uint32)))
    tl.store(X + index, value, index < K)


def weight(n, k, seed):
    result = torch.empty((n, k // 256, 136), dtype=torch.uint8, device="cuda")
    count = n * (k // 256)
    _fill_iq4[(triton.cdiv(count, 32),)](result, count, seed, 32, enable_fp_fusion=False)
    return result


def activation(k, seed):
    result = torch.empty(k, dtype=torch.bfloat16, device="cuda")
    _fill_input[(triton.cdiv(k, 256),)](result, seed, k, 256)
    return result


@dataclass(frozen=True)
class Config:
    warps: int
    rows: int
    maxnreg: int
    cache: int
    pipelined: bool


@dataclass
class Projection:
    slot: int
    family: str
    weight: torch.Tensor
    outputs: tuple

    @property
    def mode(self):
        return 2 if self.family == "gqa_qg" else 0

    @property
    def shape(self):
        return (*SHAPES[self.family], self.mode)


def make_projection(family, slot, w):
    n, _ = SHAPES[family]
    shapes = ((1, 24, 256),) * 2 if family == "gqa_qg" else ((1, n),)
    return Projection(slot, family, w, tuple(torch.empty(s, dtype=torch.bfloat16, device="cuda") for s in shapes))


def workload():
    seed = 0xa36758d7

    def next_seed():
        nonlocal seed
        seed = (seed + 0x9e3779b9) & 0xffffffff
        return seed

    weights = {family: [weight(n, k, next_seed()) for _ in range(4)] for family, (n, k) in SHAPES.items()}
    groups = []
    for layer in range(64):
        slot = layer % 4
        gdn = slot != 3
        family_slot = (layer - layer // 4) % 4 if gdn else (layer // 4) % 4
        families = ("gdn_qkv", "gdn_z") if gdn else ("gqa_qg", "gqa_k", "gqa_v")
        groups.append((activation(5120, next_seed()), [
            make_projection(f, family_slot, weights[f][family_slot]) for f in families]))
        groups.append((activation(6144, next_seed()), [make_projection("out", slot, weights["out"][slot])]))
    footprint = sum(w.numel() for slots in weights.values() for w in slots)
    payload = sum(p.weight.numel() for _, calls in groups for p in calls)
    if (len(groups), sum(len(calls) for _, calls in groups), footprint, payload) != (
            128, 208, 401080320, 3832545280):
        raise ValueError("Projection suite diverged from projections()")
    return groups, footprint, payload


def prepare(x, q, warps):
    k = x.numel()
    return q8_prepare_warp_row[(triton.cdiv(k // 32, warps),)](
        x, q, k, warps, num_warps=warps, num_stages=1, maxnreg=48,
        enable_fp_fusion=False, ptx_options="--minnctapersm=1")


def project(q, projection, config, *, fp32_output=None):
    n, k, mode = projection.shape
    y = projection.outputs[0] if fp32_output is None else fp32_output
    z = projection.outputs[-1] if fp32_output is None else fp32_output
    return iq4_q8_gemv_warp_row[(triton.cdiv(n, config.warps * config.rows),)](
        q, projection.weight, y, z, n, k, mode, fp32_output is not None,
        config.warps, config.rows, config.cache, config.pipelined,
        num_warps=config.warps, num_stages=1, maxnreg=config.maxnreg,
        enable_fp_fusion=False, ptx_options="--minnctapersm=1")


def resources(kernel):
    return dict(n_regs=kernel.n_regs, n_spills=kernel.n_spills, shared=kernel.metadata.shared,
                convert_layout=kernel.asm["ttgir"].count("ttg.convert_layout"))


def check_resources(kernel):
    stats = resources(kernel)
    if any(stats[key] for key in ("n_spills", "shared", "convert_layout")):
        raise ValueError(f"Resource gate failed: {stats}")
    return stats


def unpack_fields(output, mode):
    if mode == 0:
        return (output.flatten(),)
    return tuple(output.reshape(24, 2, 256)[:, i, :].flatten() for i in range(2))


def dequantize(w, lut):
    """Decode IQ4_XS directly from the on-disk bytes in FP32."""
    n, blocks, _ = w.shape
    delta = w[..., :2].contiguous().view(torch.float16).squeeze(-1).float()
    high = w[..., 2:4].contiguous().view(torch.int16).squeeze(-1).int()
    g = torch.arange(8, device=w.device, dtype=torch.int32)
    packed = w[..., 4:8].int()
    low = (packed[..., g // 2] >> (4 * (g % 2))) & 15
    scales = low + (((high[..., None] >> (g * 2)) & 3) << 4) - 32
    codes = w[..., 8:].reshape(n, blocks, 8, 16).long()
    quant = lut[torch.cat((codes & 15, codes >> 4), dim=-1)]
    return quant, scales, delta


def dot_references(weight_bytes, xs, q8s, lut):
    # Each Q8 integer dot fits exactly in binary32. Batched matmul computes
    # it independently of the packet decoder. Apply one FP32 FMA per lane
    # and K-step, then reproduce the butterfly to compare every output bit.
    x = torch.stack(xs, dim=1).float()
    q8 = torch.stack(q8s, dim=1)
    dq = q8[..., :2].contiguous().view(torch.float16).squeeze(-1).float()
    q = q8[..., 4:].contiguous().view(torch.int8).float().transpose(1, 2).contiguous()
    exact, q8_exact = [], []
    for w in weight_bytes.split(512):
        n = w.shape[0]
        quant, scale, delta = dequantize(w, lut)
        dequant = quant * (scale * delta[..., None])[..., None]
        exact.append(dequant.reshape(n, -1) @ x)
        dots = torch.bmm(quant.reshape(n, -1, 32).transpose(0, 1).contiguous(), q)
        dots = (dots * scale.reshape(n, -1).T[..., None]).reshape(-1, 32, n, x.shape[1])
        d = (delta.repeat_interleave(8, dim=1).T[..., None] * dq[:, None, :]).reshape_as(dots)
        total = torch.zeros_like(dots[0])
        for group_dots, group_scales in zip(dots, d):
            total = (total.double() + group_dots.double() * group_scales.double()).float()
        lanes = torch.arange(32, device=w.device)
        for shift in (16, 8, 4, 2, 1):
            total = total + total[lanes ^ shift]
        q8_exact.append(total[0])
    return torch.cat(exact, dim=0).T, torch.cat(q8_exact, dim=0).T


def output_metrics(output, exact):
    actual, ref = output.flatten().double(), exact.flatten().double()
    norm, ref_norm = torch.linalg.vector_norm(actual), torch.linalg.vector_norm(ref)
    cosine = (torch.dot(actual, ref) / (norm * ref_norm)).item()
    relative_error = ((actual - ref).abs().max() / ref.abs().max()).item()
    if not (torch.isfinite(actual).all() and torch.isfinite(ref).all()
            and norm > 0 and ref_norm > 0 and cosine > .999 and relative_error <= .01):
        raise ValueError(f"FP32 dequantized matvec gate failed: cosine={cosine}, rel_err={relative_error}")
    return cosine, relative_error


def numerical_gate(groups, configs, prepare_warps):
    by_weight = defaultdict(list)
    q8_inputs = {}
    for x, calls in groups:
        k = x.numel()
        q = torch.empty((k // 32, 36), dtype=torch.uint8, device="cuda")
        accepted = torch.empty_like(q)
        for warps in {prepare_warps[k], 4, 8}:
            check_resources(prepare(x, q, warps))
            accepted_prepare[(triton.cdiv(k // 32, 4),)](x, accepted, k, num_warps=4)
            if not torch.equal(accepted, q):
                raise ValueError(f"Q8_1 byte parity failed for K={k}, warps={warps}")
        q8_inputs[id(x)] = q
        for p in calls:
            check_resources(project(q, p, configs[p.shape]))
            by_weight[p.family, p.slot].append((x, q, p))
    lut = torch.tensor(LUT, device="cuda", dtype=torch.float32)
    min_cosine, max_rel_err, tensors = 1., 0., 0
    parity = {}
    for calls in by_weight.values():
        weight_bytes = calls[0][2].weight
        exact, q8_exact = dot_references(weight_bytes, [x for x, _, _ in calls],
                                         [q for _, q, _ in calls], lut)
        for ref, packed_ref, (x, q, p) in zip(exact, q8_exact, calls, strict=True):
            for output, fp32, q8_dot in zip(p.outputs, unpack_fields(ref, p.mode),
                                            unpack_fields(packed_ref, p.mode), strict=True):
                if not torch.equal(output.flatten().view(torch.int16), q8_dot.to(torch.bfloat16).view(torch.int16)):
                    raise ValueError(f"Q8_1 dot parity failed for {p.family}, slot {p.slot}")
                cosine, error = output_metrics(output, fp32)
                min_cosine, max_rel_err = min(min_cosine, cosine), max(max_rel_err, error)
                tensors += 1
            if not p.mode:
                fp32_output = torch.empty_like(packed_ref)
                check_resources(project(q, p, configs[p.shape], fp32_output=fp32_output))
                if not torch.equal(fp32_output.view(torch.int32), packed_ref.view(torch.int32)):
                    raise ValueError(f"FP32 Q8_1 dot bit parity failed for {p.family}, slot {p.slot}")
            parity.setdefault(p.shape, {}).setdefault(p.slot, (x, q, p, packed_ref.clone()))
    result = dict(projections=208, tensors=tensors, min_cosine=min_cosine, max_rel_err=max_rel_err,
                  prepare_byte_parity=True, exact_q8_dot_parity=True)
    print(json.dumps({"numerics": result}), flush=True)
    return result, parity, q8_inputs


def capture(call):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        call()
    return graph, stream


def time_graph(graph, stream, runs):
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(runs):
        with torch.cuda.stream(stream):
            for _ in range(3):
                graph.replay()
            start.record()
            graph.replay()
            stop.record()
        stop.synchronize()
        yield start.elapsed_time(stop)


def replay_group(q, calls, configs):
    for p in calls:
        project(q, p, configs[p.shape])


def sweep(groups, parity, q8_inputs, sweep_file):
    winners, prepare_warps = {}, {}
    with sweep_file.open("w") as ledger:
        def record(row):
            ledger.write(json.dumps(row) + "\n")
            ledger.flush()

        for shape, slots in parity.items():
            best = math.inf
            slots = list(slots.values())
            candidates = product(((4, 1), (4, 2), (2, 2), (2, 1), (8, 1)), range(3),
                                 (False, True), (48, 56, 64, 80))
            for (warps, rows), cache, pipe, maxnreg in candidates:
                config = Config(warps, rows, maxnreg, cache, pipe)
                row = dict(shape=shape, config=asdict(config))
                try:
                    for _, q, p, ref in slots:
                        row.update(resources(project(q, p, config)))
                        if row["n_spills"] or row["convert_layout"] or row["shared"]:
                            raise ValueError("Resource gate")
                        for output, expected in zip(p.outputs, unpack_fields(ref, p.mode), strict=True):
                            if not torch.equal(output.flatten().view(torch.int16),
                                               expected.to(torch.bfloat16).view(torch.int16)):
                                raise ValueError("Q8_1 dot parity")
                    def replay():
                        for _, q, p, _ in slots:
                            project(q, p, config)
                    graph, stream = capture(replay)
                    times = list(time_graph(graph, stream, 3))
                    row["runs_ms"] = times
                    if median(times) < best:
                        best, winners[shape] = median(times), config
                except Exception as error:
                    row["failure"] = f"{type(error).__name__}: {error}"
                record(row)
            if shape not in winners:
                raise ValueError(f"No spill-free, numerically qualified config for {shape}")
            print("sweep winner", shape, winners[shape], best, "ms/rotation", flush=True)

        for k in (5120, 6144):
            inputs = [x for x, _ in groups if x.numel() == k]
            q = torch.empty_like(q8_inputs[id(inputs[0])])
            best = math.inf
            for warps in (4, 8):
                row = dict(prepare_k=k, warps=warps, **check_resources(prepare(inputs[0], q, warps)))
                def replay():
                    for x in inputs:
                        prepare(x, q, warps)
                graph, stream = capture(replay)
                times = list(time_graph(graph, stream, 3))
                row["runs_ms"] = times
                record(row)
                if median(times) < best:
                    best, prepare_warps[k] = median(times), warps
            print("prepare sweep winner", k, prepare_warps[k], best, "ms/64 prepares", flush=True)
    sweep_file.with_suffix(".json").write_text(json.dumps(
        {"configs": {",".join(map(str, key)): asdict(value) for key, value in winners.items()},
         "prepare_warps": prepare_warps}, indent=2) + "\n")


def environment():
    gpu, driver = subprocess.check_output([
        "nvidia-smi", "-i", os.environ["CUDA_VISIBLE_DEVICES"], "--query-gpu=name,driver_version",
        "--format=csv,noheader"], text=True).strip().split(", ", 1)
    flagtree = Path(triton.__file__).resolve().parents[2]
    revision = subprocess.check_output(["git", "-C", str(flagtree), "rev-parse", "HEAD"], text=True).strip()
    return dict(gpu=gpu, driver=driver, torch=torch.__version__, flagtree=revision)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--runs-json", type=Path)
    parser.add_argument("--sweep", type=Path, metavar="LEDGER_JSONL")
    parser.add_argument("--gate-only", action="store_true")
    args = parser.parse_args()
    if args.runs < 2 or (not (args.sweep or args.gate_only) and args.runs_json is None):
        parser.error("At least two runs and an output path are required for the final measurement")
    torch.set_float32_matmul_precision("highest")
    if torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError("This sweep is qualified only for SM120")
    groups, footprint, payload = workload()
    configs = {(*shape, 2 if family == "gqa_qg" else 0): Config(4, 1, 80, 0, False)
               for family, shape in SHAPES.items()}
    prepare_warps = {5120: 8, 6144: 8}
    if not args.sweep:
        from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1.warp_row import PROJECTION_CONFIGS, PREPARE_WARPS
        configs = {key: Config(*value) for key, value in PROJECTION_CONFIGS.items()}
        prepare_warps = PREPARE_WARPS
    numerics, parity, q8_inputs = numerical_gate(groups, configs, prepare_warps)
    if args.gate_only:
        return
    if args.sweep:
        sweep(groups, parity, q8_inputs, args.sweep)
        return

    q = torch.empty(6144 // 32 * 36, dtype=torch.uint8, device="cuda")
    prepare_stats = {}
    shape_stats = {}
    for x, calls in groups:
        k = x.numel()
        if k not in prepare_stats:
            prepare_stats[k] = check_resources(prepare(x, q, prepare_warps[k]))
        for p in calls:
            if p.shape not in shape_stats:
                shape_stats[p.shape] = check_resources(project(q, p, configs[p.shape]))
    def replay():
        for x, calls in groups:
            prepare(x, q, prepare_warps[x.numel()])
            replay_group(q, calls, configs)

    graph, stream = capture(replay)
    result = dict(command=" ".join(map(__import__("shlex").quote, [sys.executable, *sys.argv])),
                  kernel=KERNEL, boundary=BOUNDARY, metric="latency_ms", unit="ms", direction="lower",
                  runs=[], environment=environment(), numerics=numerics,
                  logical_bytes=payload, rotation_bytes=footprint,
                  prepare={k: dict(warps=prepare_warps[k], **stats) for k, stats in prepare_stats.items()},
                  shapes={",".join(map(str, shape)): dict(**asdict(configs[shape]), **stats)
                          for shape, stats in shape_stats.items()})
    for value in time_graph(graph, stream, args.runs):
        print(f"time\t{KERNEL}\t{len(result['runs']) + 1}\t{value!r} ms", flush=True)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid CUDA-event timing: {value!r}")
        result["runs"].append(value)
        args.runs_json.write_text(json.dumps(result, indent=2) + "\n")
    med = median(result["runs"])
    gb_s = payload / (med * 1e6)
    print(json.dumps(dict(median_ms=med, GB_s=gb_s, percent_448=100 * gb_s / 448.,
                          prepare=result["prepare"], shapes=result["shapes"])), flush=True)


if __name__ == "__main__":
    main()
