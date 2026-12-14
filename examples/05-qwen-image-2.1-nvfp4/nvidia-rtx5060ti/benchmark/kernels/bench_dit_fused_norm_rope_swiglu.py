#!/usr/bin/env python3
"""Offline SM120 audit and cold-L2 RTX 5060 Ti timing for the fused DiT blocks."""

import argparse
from dataclasses import dataclass, field, replace
from functools import partial
import importlib.util
import json
import math
import os
from pathlib import Path
import shlex
import statistics
import subprocess
import sys
import tempfile

import triton

from flagmega.codegen.triton.renderers.tensor.static_tensor import fused_tensor_fields
from flagmega.codegen.triton.families.static_tensor import plan_task_geometry
from flagmega.codegen.triton.templates import KernelTemplateSpec, TritonTemplateRegistry
from flagmega.ir import TupleType, tensor_type

from offline_probe import compile_case, passes, require_sm120, verify_loaded_kernel


BOUNDARY = ("One denoise step, 32 layers × (norm1 and scale, QK RMSNorm and 3-axis RoPE, "
            "fused residual/norm/scale, fused residual add)")
LAYERS = 32
EVICT_BYTES = 256 * 1024 * 1024
TIMED_FAMILIES = ("row_norm_scale", "qk_rms_norm_rope", "gated_residual_norm_scale", "gated_residual_add")


@dataclass(frozen=True)
class Case:
    group: str
    family: str
    inputs: tuple
    outputs: tuple
    attrs: dict = field(default_factory=dict)
    split: bool | None = None
    pair_aligned: bool = True
    tile_override: tuple[int, int] | None = None

    @property
    def name(self):
        return f"{self.group}_{self.family}"

    @property
    def arg_names(self):
        return tuple(f"arg{i}" for i in range(len(self.inputs) + len(self.outputs)))

    @property
    def fp32_input(self):
        return 4 if self.family == "qk_rms_norm_rope" else None

    def render(self, registry):
        input_count = len(self.inputs)
        fields = fused_tensor_fields(self.family, self.inputs, self.arg_names[:input_count], self.outputs,
                                     self.arg_names[input_count:], ("True",) * len(self.outputs), self.attrs,
                                     pair_aligned=self.pair_aligned)
        fields.update(symbol=self.name, family=self.family, signature=", ".join(self.arg_names))
        types = tuple(tensor_type("bfloat16", shape) for shape in self.outputs)
        tasks, warps = plan_task_geometry(self.family, types[0] if len(types) == 1 else TupleType(types), 4)
        assert tasks == fields["tasks"]
        if self.split is not None:
            fields["split"] = self.split
            tasks = self.outputs[0][0]
        if self.tile_override is not None:
            tile, warps = self.tile_override
            rows, width = self.outputs[0]
            tiles = triton.cdiv(width, tile)
            fields.update(tile=tile, tiles_w=tiles)
            tasks = rows * tiles
        fields["tasks"] = tasks
        source = registry.render_kernel(KernelTemplateSpec(self.family, "local"), {
            "render_calls": [fields], "tasks_per_owner": tasks, "single_owner_cta_tasks": tasks > 1,
            "distributed_entry": False, "mesh_hierarchy": (1,),
        }).source
        return source, tasks, warps


def make_cases(group, rows, width, hq, hk, head_width, mlp_width, *, interleaved, packed, tiny=False):
    matrix, vector, mlp = (rows, width), (1, width), (rows, mlp_width)
    q, k = (rows, hq, head_width), (rows, hk, head_width)
    swiglu = ((rows, 2 * mlp_width),) if packed else (mlp, mlp)
    return [
        Case(group, "row_norm_scale", (matrix, vector), (matrix,),
             dict(epsilon=1e-6, mode="rms" if tiny else "layer", round_before_scale=not tiny)),
        Case(group, "qk_rms_norm_rope", (q, k, (head_width,), (head_width,), (rows, 2, head_width // 2)),
             (q, k), dict(epsilon=1e-6, interleaved=interleaved, round_before_weight=not tiny,
                          weight_offset=0.25 if tiny else 0., round_products=not interleaved)),
        Case(group, "gated_residual_norm_scale", (matrix, matrix, vector, vector), (matrix, matrix), dict(epsilon=1e-6)),
        Case(group, "strided_swiglu", swiglu, (mlp,)),
        Case(group, "gated_residual_add", (matrix, matrix, vector), (matrix,)),
    ]


def cases():
    probes = [
        *make_cases("dit", 4096, 4096, 32, 32, 128, 12288, interleaved=True, packed=True),
        *make_cases("cond", 90, 4096, 32, 32, 128, 12288, interleaved=True, packed=True),
        *make_cases("text", 104, 4096, 32, 8, 128, 12288, interleaved=False, packed=False),
        *make_cases("tiny", 1, 10, 3, 1, 10, 7, interleaved=True, packed=True, tiny=True),
        *make_cases("tiny_split_half", 3, 10, 2, 1, 10, 7, interleaved=False, packed=False, tiny=True),
    ]

    offsets = [replace(case, group=case.group + "_affine", attrs={**case.attrs, "scale_offset": 1.})
               for case in probes if case.group in ("dit", "cond")
               and case.family in ("row_norm_scale", "gated_residual_norm_scale")]
    tiny_qk = next(case for case in probes if case.name == "tiny_qk_rms_norm_rope")
    return [*probes, *offsets, replace(tiny_qk, group="unaligned", pair_aligned=False)]


def tile_sweep_cases(probes):
    tiles = {
        "strided_swiglu": ((1024, 4), (2048, 8)),
        "gated_residual_add": tuple((tile, warps) for tile in (1024, 2048, 4096) for warps in (4, 8)),
    }
    return [replace(case, group=f"sweep_{tile}x{warps}", tile_override=(tile, warps))
            for case in probes if case.group == "dit" and case.family in tiles
            for tile, warps in tiles[case.family]]


def render_kernels(probes, work):
    registry = TritonTemplateRegistry()
    sources = ["import triton\nimport triton.language as tl\nimport triton.experimental.tle as tle\n"]
    geometry = {}
    for case in probes:
        source, tasks, warps = case.render(registry)
        sources.append(source)
        geometry[case.name] = tasks, warps
    path = work / "rendered_dit_fused_norm_rope_swiglu.py"
    path.write_text("\n".join(sources))
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return {name: (getattr(module, name), *launch) for name, launch in geometry.items()}


def offline(probes, work):
    # Audit both short-sequence decompositions. Production uses head tiles
    # to give the short sequences more CTAs.
    probes = [*probes, *(replace(case, group=case.group + "_one_cta", split=False) for case in probes
                         if case.family == "qk_rms_norm_rope" and case.group in ("cond", "text"))]
    kernels = render_kernels(probes, work)
    records = []
    for case in probes:
        fn, tasks, warps = kernels[case.name]
        signature = {name: "*fp32" if i == case.fp32_input else "*bf16" for i, name in enumerate(case.arg_names)}
        record = compile_case(fn, signature, {}, warps, 1, case.name, enable_fp_fusion=False,
                              pointer_alignment=16 if case.pair_aligned else 2)
        record.update(tasks=tasks, input_shapes=case.inputs, output_shapes=case.outputs)
        records.append(record)
    failed = [record["case"] for record in records if not passes(record)]
    report = {"target": "sm_120a", "ok": not failed, "cases": records, "failed": failed}
    (work / "offline-audit.json").write_text(json.dumps(report, indent=2) + "\n")
    if failed:
        raise SystemExit(f"Offline SM120 gate failed: {failed}")
    print(f"Offline SM120 gate passed for {len(records)} specializations", flush=True)



def torch_reference(torch, case, inputs, *, lightx2v):
    """Replay the unfused BF16 operators or the explicit LightX2V round-trips."""
    family = case.family
    attrs = case.attrs
    x = inputs[0]

    def normalize(value, mode):
        fp32 = value.float()
        if mode == "layer" and not lightx2v:
            return torch.nn.functional.layer_norm(fp32, (fp32.shape[-1],), eps=attrs["epsilon"])
        if mode == "layer":
            fp32 = fp32 - fp32.mean(dim=-1, keepdim=True)
        return fp32 * (fp32.square().mean(dim=-1, keepdim=True) + attrs["epsilon"]).rsqrt()

    def multiply(value, weight):
        if lightx2v:
            return (value.float() * weight.float()).bfloat16()
        return (value * weight).bfloat16()

    def scale(normalized, weight):
        offset = attrs.get("scale_offset", 0.)
        if offset:
            weight = (weight.float() + offset).bfloat16()
        return multiply(normalized, weight)

    def residual(value, update, gate):
        product = multiply(update, gate)
        return (value.float() + product.float()).bfloat16() if lightx2v else value + product

    def rotate(value, weight, table):
        normalized = normalize(value, "rms")
        if attrs["round_before_weight"]:
            normalized = normalized.bfloat16()
        weight = weight.float() + attrs["weight_offset"] if attrs["weight_offset"] else weight
        normalized = multiply(normalized, weight)

        if attrs["interleaved"]:
            if lightx2v:
                pairs = normalized.reshape(*normalized.shape[:-1], -1, 2)
                first, second = pairs.unbind(-1)
            else:
                first, second = normalized[..., ::2], normalized[..., 1::2]
        else:
            first, second = normalized.chunk(2, dim=-1)
        cos, sin = table.unsqueeze(1).unbind(-2)
        if attrs["round_products"]:
            cos, sin = cos.bfloat16(), sin.bfloat16()
            out_first = multiply(first, cos) - multiply(second, sin)
            out_second = multiply(second, cos) + multiply(first, sin)
        else:
            out_first = first.float() * cos - second.float() * sin
            out_second = second.float() * cos + first.float() * sin
        out = (torch.stack((out_first, out_second), dim=-1).flatten(-2) if attrs["interleaved"]
               else torch.cat((out_first, out_second), dim=-1))
        return out.bfloat16()

    if family == "row_norm_scale":
        normalized = normalize(x, attrs["mode"])
        if attrs["round_before_scale"]:
            normalized = normalized.bfloat16()
        return (scale(normalized, inputs[1]),)
    if family == "qk_rms_norm_rope":
        _, key, q_weight, k_weight, table = inputs
        return rotate(x, q_weight, table), rotate(key, k_weight, table)
    if family == "gated_residual_norm_scale":
        result = residual(*inputs[:3])
        return result, scale(normalize(result, "layer").bfloat16(), inputs[3])
    if family == "gated_residual_add":
        return (residual(*inputs),)
    gate, up = x.chunk(2, dim=-1) if len(inputs) == 1 else inputs
    activated = (gate.float() / (1. + (-gate.float()).exp())).bfloat16() if lightx2v else torch.nn.functional.silu(gate)
    return (multiply(activated, up),)


def parity_inputs(torch, case, *, device):
    inputs = [torch.randn(shape, dtype=torch.bfloat16, device=device) for shape in case.inputs]
    # Keep weighted reference values in a range where an individual BF16
    # rounding step can satisfy the absolute bound even across reduction trees.
    if case.family == "row_norm_scale":
        inputs[1].clamp_(-2., 2.).mul_(1 / 64)
    if case.family == "gated_residual_norm_scale":
        inputs[3].clamp_(-2., 2.).mul_(1 / 64)
    if case.attrs.get("scale_offset"):
        inputs[-1].sub_(case.attrs["scale_offset"])
    if case.family == "qk_rms_norm_rope":
        for weight in inputs[2:4]:
            weight.clamp_(-2., 2.).mul_(1 / 64)
        rows, _, half = case.inputs[4]
        phase = torch.randn((rows, half), device=device, dtype=torch.float32)
        inputs[4] = torch.stack((phase.cos(), phase.sin()), dim=1)
        if case.group in ("tiny", "unaligned"):
            # Bit patterns for ±min subnormal, ±zero and ±normal BF16.
            edge = torch.tensor([1, -32767, 0, -32768, 16256, -16512], dtype=torch.int16, device=device)
            for value in inputs[:2]:
                value.view(torch.int16).flatten()[:edge.numel()].copy_(edge)
        if not case.pair_aligned:
            inputs[:4] = [unaligned_tensor(torch, value.shape, device).copy_(value) for value in inputs[:4]]
    return tuple(inputs)


def unaligned_tensor(torch, shape, device):
    return torch.empty(math.prod(shape) + 1, device=device, dtype=torch.bfloat16)[1:].view(shape)


def errors(torch, actual, expected, *, check_ulp):
    finite = bool(torch.isfinite(actual).all() & torch.isfinite(expected).all())
    ref = expected.float()
    diff = actual.float() - ref
    rms = ref.square().mean().sqrt().item()
    rmse = diff.square().mean().sqrt().item()
    max_abs = diff.abs().max().item()
    stats = {"finite": finite, "max_abs": max_abs, "rel_rmse": rmse / max(rms, 1e-30)}
    if check_ulp:
        def ordered_bits(value):
            bits = value.view(torch.int16).to(torch.int32)
            return torch.where(bits < 0, -32768 - bits, bits)
        stats["max_bf16_ulp"] = (ordered_bits(actual) - ordered_bits(expected)).abs().max().item()
    stats["ok"] = finite and max_abs <= 1e-3 and stats["rel_rmse"] <= 1e-3 and stats.get("max_bf16_ulp", 0) <= 1
    return stats


def bind(kernel, inputs, outputs):
    fn, tasks, warps = kernel
    return partial(fn[(tasks,)], *inputs, *outputs, num_warps=warps, num_stages=1, enable_fp_fusion=False)


def check_gpu_numerics(torch, probes, kernels, work):
    stats, numerics = {}, {}
    for case in probes:
        inputs = parity_inputs(torch, case, device="cuda")
        outputs = tuple(torch.empty(shape, device="cuda", dtype=torch.bfloat16) if case.pair_aligned
                        else unaligned_tensor(torch, shape, "cuda") for shape in case.outputs)
        kernel = bind(kernels[case.name], inputs, outputs)()
        verify_loaded_kernel(kernel)
        stats[case.name] = dict(registers=kernel.n_regs, spills=kernel.n_spills, shared=kernel.metadata.shared,
                                convert_layout=kernel.asm["ttgir"].count("ttg.convert_layout"))
        checks = {}
        for label, lightx2v in (("flagmega_unfused", False), ("lightx2v_rounding", True)):
            reference = torch_reference(torch, case, inputs, lightx2v=lightx2v)
            checks[label] = [errors(torch, actual, expected,
                                    check_ulp=case.family in ("gated_residual_add", "strided_swiglu")
                                    or case.family == "gated_residual_norm_scale" and i == 0)
                             for i, (actual, expected) in enumerate(zip(outputs, reference, strict=True))]
        numerics[case.name] = checks
        print(json.dumps({"case": case.name, "numerics": checks, "kernel_stats": stats[case.name]}), flush=True)
    failed = [name for name, checks in numerics.items()
              if not all(item["ok"] for comparison in checks.values() for item in comparison)]
    (work / "gpu-numerics.json").write_text(json.dumps({"cases": numerics, "failed": failed}, indent=2) + "\n")
    if failed:
        raise RuntimeError(f"Untimed GPU numerical gate failed: {failed}")
    return numerics, stats


class CudaSpans:
    """Pre-initialize event pairs, with L2 eviction outside each recorded span."""

    def __init__(self, torch, launches, evict):
        self.launches = launches
        self.evict = evict
        self.pairs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in launches]
        for start, end in self.pairs:
            start.record()
            end.record()
        torch.cuda.synchronize()

    def replay(self):
        for (_, launch), (start, end) in zip(self.launches, self.pairs, strict=True):
            self.evict.zero_()
            start.record()
            launch()
            end.record()
        self.pairs[-1][1].synchronize()
        return [(family, start.elapsed_time(end))
                for (family, _), (start, end) in zip(self.launches, self.pairs, strict=True)]


def dit_launches(torch, probes, kernels):
    timed = {case.family: case for case in probes if case.group == "dit" and case.family in TIMED_FAMILIES}

    def make_layer_inputs(shape):
        return torch.empty((LAYERS, *shape), device="cuda", dtype=torch.bfloat16).normal_().unbind()

    row, qk, gated, add = (timed[name] for name in TIMED_FAMILIES)
    x, s1 = (make_layer_inputs(shape) for shape in row.inputs)
    q, k, wq, wk = (make_layer_inputs(shape) for shape in qk.inputs[:4])
    _, update_shape, gate_shape, scale_shape = gated.inputs
    attention, gate1, scale2 = (make_layer_inputs(shape) for shape in (update_shape, gate_shape, scale_shape))
    mlp, gate2 = (make_layer_inputs(shape) for shape in add.inputs[1:])
    rows, _, half = qk.inputs[4]
    phase = torch.randn((rows, half), device="cuda", dtype=torch.float32)
    rotary = torch.stack((phase.cos(), phase.sin()), dim=1)

    def scratch(case):
        return tuple(torch.empty(shape, device="cuda", dtype=torch.bfloat16) for shape in case.outputs)

    row_out, qk_out, gated_out, add_out = (scratch(case) for case in (row, qk, gated, add))
    launches = []
    for i in range(LAYERS):
        launches.extend((
            (row.family, bind(kernels[row.name], (x[i], s1[i]), row_out)),
            (qk.family, bind(kernels[qk.name], (q[i], k[i], wq[i], wk[i], rotary), qk_out)),
            (gated.family, bind(kernels[gated.name], (x[i], attention[i], gate1[i], scale2[i]), gated_out)),
            (add.family, bind(kernels[add.name], (gated_out[0], mlp[i], gate2[i]), add_out)),
        ))
    return launches


def time_dit(torch, probes, kernels, evict, runs):
    timer = CudaSpans(torch, dit_launches(torch, probes, kernels), evict)
    timer.replay()
    totals = []
    breakdown = {name: [] for name in TIMED_FAMILIES}
    for run in range(runs):
        spans = timer.replay()
        totals.append(math.fsum(ms for _, ms in spans))
        for family in breakdown:
            breakdown[family].append(math.fsum(ms for name, ms in spans if name == family))
        print(json.dumps({"run": run + 1, "latency_ms": totals[-1],
                          "breakdown_ms": {name: values[-1] for name, values in breakdown.items()}}), flush=True)
    return totals, breakdown


def time_swiglu(torch, case, kernel, evict, runs):
    packed = torch.empty((LAYERS, *case.inputs[0]), device="cuda", dtype=torch.bfloat16).normal_()
    output = torch.empty(case.outputs[0], device="cuda", dtype=torch.bfloat16)
    launches = [(case.family, bind(kernel, (source,), (output,))) for source in packed.unbind()]
    timer = CudaSpans(torch, launches, evict)
    timer.replay()
    return [math.fsum(ms for _, ms in timer.replay()) for _ in range(runs)]


def time_tile_sweep(torch, probes, kernels, evict, runs):
    sweep = [case for case in probes if case.tile_override is not None]
    sample = {}
    for case in sweep:
        if case.family not in sample:
            inputs = tuple(torch.empty(shape, device="cuda", dtype=torch.bfloat16).normal_() for shape in case.inputs)
            outputs = tuple(torch.empty(shape, device="cuda", dtype=torch.bfloat16) for shape in case.outputs)
            sample[case.family] = inputs, outputs
    timings = {}
    for case in sweep:
        launch = bind(kernels[case.name], *sample[case.family])
        timer = CudaSpans(torch, [(case.family, launch)] * LAYERS, evict)
        timer.replay()
        times = [math.fsum(ms for _, ms in timer.replay()) for _ in range(runs)]
        timings.setdefault(case.family, {})[case.name] = {"runs_ms": times, "median_ms": statistics.median(times)}
    return {family: {"cases": records, "fastest_median": min(records, key=lambda name: records[name]["median_ms"])}
            for family, records in timings.items()}


def gpu_benchmark(probes, work, args):
    import torch

    require_sm120()
    gpu = torch.cuda.get_device_name()
    if gpu != "NVIDIA GeForce RTX 5060 Ti" or torch.cuda.device_count() != 1:
        raise RuntimeError(f"Expected one leased RTX 5060 Ti, got {gpu}")
    driver = subprocess.check_output([
        "nvidia-smi", "-i", os.environ.get("CUDA_VISIBLE_DEVICES", "0"), "--query-gpu=driver_version",
        "--format=csv,noheader,nounits",
    ], text=True).strip()
    flagtree_checkout = Path(triton.__file__).resolve().parents[1]
    git = ["git", "-C", str(flagtree_checkout)]
    environment = dict(gpu=gpu, driver=driver, torch=str(torch.__version__), cuda=torch.version.cuda,
                       triton=triton.__version__, flagtree=subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip(),
                       flagtree_dirty=bool(subprocess.check_output([*git, "status", "--porcelain"])),
                       target="sm_120a", l2_flush_bytes=EVICT_BYTES)
    kernels = render_kernels(probes, work)
    with torch.inference_mode():
        numerics, kernel_stats = check_gpu_numerics(torch, probes, kernels, work)
        evict = torch.empty(EVICT_BYTES // 4, device="cuda", dtype=torch.int32)
        runs, breakdown = time_dit(torch, probes, kernels, evict, args.runs)
        swiglu = next(case for case in probes if case.name == "dit_strided_swiglu")
        torch.cuda.empty_cache()
        diagnostic = time_swiglu(torch, swiglu, kernels[swiglu.name], evict, args.runs)
        sweep = time_tile_sweep(torch, probes, kernels, evict, args.runs) if args.sweep else None

    output = dict(runs=runs, unit="ms", boundary=BOUNDARY, command=shlex.join([sys.executable, *sys.argv]),
                  environment=environment, breakdown_ms=breakdown, swiglu_32layers_ms=diagnostic,
                  numerics={"status": "pass", "cases": numerics}, kernel_stats=kernel_stats)
    if sweep is not None:
        output["tile_sweep"] = sweep
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"swiglu_32layers_ms": diagnostic, "output": str(args.out)}), flush=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Compile cubins and audit resources with CUDA hidden")
    parser.add_argument("--runs", type=int, default=3, help="Number of timed GPU replays")
    parser.add_argument("--out", type=Path, help="GPU timing JSON output")
    parser.add_argument("--sweep", action="store_true", help="Audit and optionally time alternate SwiGLU and residual tiles")
    args = parser.parse_args()
    if not args.offline and (args.out is None or args.runs < 2):
        parser.error("GPU mode requires --out and at least two --runs")
    with tempfile.TemporaryDirectory(prefix="flagmega-fused-blocks-") as scratch:
        work = Path(os.environ.setdefault("FLAGMEGA_JOB_DIR", str(args.out.parent if args.out else scratch))).resolve()
        work.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("TRITON_CACHE_DIR", str(work / "triton-cache"))
        probes = cases()
        if args.sweep:
            probes += tile_sweep_cases(probes)
        if args.offline:
            offline(probes, work)
        else:
            gpu_benchmark(probes, work, args)


if __name__ == "__main__":
    main()
