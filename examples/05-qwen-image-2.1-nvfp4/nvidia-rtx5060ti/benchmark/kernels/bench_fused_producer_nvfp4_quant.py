# SPDX-License-Identifier: Apache-2.0
"""Audit and benchmark the SM120 fused producer and dynamic NVFP4 quantizer."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
import json
import math
import os
from pathlib import Path
import re
import shlex
from statistics import median
import subprocess
import sys

import triton
import triton.language as tl

from flagmega.codegen.triton.renderers.tensor.static_tensor import fused_tensor_fields
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.nvfp4_amax_partials import nvfp4_amax_partials
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.nvfp4_quantize_activation import _quantize_tile, nvfp4_quantize_activation
from flagmega.dialects.quantized.nvfp4.ops.ops import AMAX_TILE
from nvfp4_sweep import AMAX_SIG, QUANT_PTX, QUANT_SIG
from offline_probe import compile_case, passes

REPO = Path(__file__).resolve().parents[5]
TEMPLATES = REPO / "src/flagmega/codegen/triton"
BENCH_CACHE = REPO / "build/fused-producer-nvfp4/triton"
PRODUCERS = {
    "row_norm_scale": (4096, ("X", "Scale"), ("Y",)),
    "gated_residual_norm_scale": (4096, ("X", "Update", "Gate", "Scale"), ("R", "Y")),
    "strided_swiglu": (12288, ("Packed",), ("Y",)),
}
GRID_CAPS = (256, 288, 432, 512, 576, 1024)
REQUIRED_QUANT_PTX = (*QUANT_PTX, "ld.global.v4")
PRODUCER_ATTRS = {"mode": "layer", "epsilon": 1e-6, "round_before_scale": True, "scale_offset": 1.0}


def producer_shapes(family, rows, width):
    if family == "row_norm_scale":
        return (rows, width), (width,)
    if family == "gated_residual_norm_scale":
        return (rows, width), (rows, width), (width,), (width,)
    return ((rows, width * 2),)


@lru_cache(maxsize=None)
def producer_kernel(family, rows, partials, width=None, hoist_bf16=None):
    from flagmega.codegen.triton.templates import KernelTemplateSpec, TritonTemplateRegistry

    from projection_artifact import import_generated

    default_width, pointers, results = PRODUCERS[family]
    width = width or default_width
    output_shapes = ((rows, width),) * len(results)
    signature = dict.fromkeys((*pointers, *results), "*bf16")
    if partials:
        results += ("Amax",)
        output_shapes += ((partials,),)
        signature["Amax"] = "*fp32"
    fields = fused_tensor_fields(family, producer_shapes(family, rows, width), pointers, output_shapes,
                                 results, ("True",) * len(results),
                                 {**PRODUCER_ATTRS, "amax_partials": partials})
    name = f"{family}_m{rows}_k{width}_p{partials}"
    if hoist_bf16 is not None:
        fields["gate_scale_bf16"] = hoist_bf16
        name += "_bf16" if hoist_bf16 else "_fp32"
    call = dict(fields, family=family, symbol=name, signature=", ".join(signature))
    rendered = TritonTemplateRegistry().render_kernel(
        KernelTemplateSpec(family, "local"),
        {"render_calls": [call], "tasks_per_owner": fields["tasks"], "single_owner_cta_tasks": True},
    )
    directory = Path(os.environ["FLAGMEGA_JOB_DIR"]) / "producer-probes"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.py"
    path.write_text("import triton\nimport triton.language as tl\n"
                    "from triton.language.extra import libdevice\n" + rendered.source)
    warps = 4 if family == "strided_swiglu" or width < 2048 else 8
    return getattr(import_generated(path), name), signature, warps, fields["tasks"]


def quant_constants(rows, width, partials, bg, warps, cap, contiguous=False):
    return dict(GROUPS=rows * width // 16, P=partials, BG=bg, WARPS=warps,
                STORE_MULTIPLIER=True, NUM_CTAS=cap, TASK=None, CONTIGUOUS=contiguous)


def audit_producer(family, rows, partials, stages, width=None, hoist_bf16=None):
    fn, signature, warps, _ = producer_kernel(family, rows, partials, width, hoist_bf16)
    row = compile_case(fn, signature, {}, warps, stages, f"{fn.__name__}-s{stages}", verbose=False)
    row["ok"] = passes(row) and (width is not None or row["vector_load"])
    return row


def audit_quant(rows, width, partials, bg, warps, cap, contiguous, stages):
    constants = quant_constants(rows, width, partials, bg, warps, cap, contiguous)
    label = f"quant-m{rows}-k{width}-p{partials}-b{bg}-w{warps}-c{cap}-chunk{int(contiguous)}-s{stages}"
    row = compile_case(nvfp4_quantize_activation, QUANT_SIG, constants, warps, stages, label, verbose=False)
    row["ok"] = passes(row) and row["vector_load"] and set(QUANT_PTX).issubset(row["quant"])
    return row


def audit_amax(rows, width, partials, stages):
    label = f"amax-m{rows}-k{width}-p{partials}-s{stages}"
    const = dict(SIZE=rows * width, P=partials, TILE=AMAX_TILE, TASK=None)
    row = compile_case(nvfp4_amax_partials, AMAX_SIG, const, 4, stages, label, verbose=False)
    row["ok"] = passes(row) and row["vector_load"]
    return row


def offline_job(job):
    audit, args = job
    try:
        return audit(*args)
    except Exception as error:
        return dict(case=audit.__name__, args=args, error=str(error), ok=False)


def seed_quant_cache(config):
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    # Match NVIDIA's runtime target and options, including its pointer specialization.
    # The audited compile has a different cache key because it asks ptxas for a log.
    width, p, bg, warps, cap, contiguous = config
    constants = quant_constants(4096, width, p, bg, warps, cap, contiguous)
    signature = {**QUANT_SIG, **dict.fromkeys(constants, "constexpr")}
    attrs = {(i,): [["tt.divisibility", 16]] for i in range(len(QUANT_SIG))}
    src = ASTSource(nvfp4_quantize_activation, signature, constants, attrs=attrs)
    triton.compile(src, target=GPUTarget("cuda", 120, 32),
                   options=dict(num_warps=warps, num_stages=3, debug=triton.knobs.runtime.debug,
                                instrumentation_mode=triton.knobs.compilation.instrumentation_mode))
    return 1


def write_json(output, result):
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")


def run_offline(output, workers):
    jobs = [(audit_producer, args) for args in product(PRODUCERS, (90, 104, 4096), (128, 256, 512), (1, 3))]
    jobs.extend((audit_quant, args) for args in product(
        (4096,), (4096, 12288), (128, 256, 512, 1024), (64, 128), (4, 8), GRID_CAPS, (False, True), (1, 3)))
    jobs.extend((audit_amax, args) for args in product((4096,), (4096, 12288), (128, 256, 512, 1024), (1, 3)))
    jobs.extend((audit_producer, ("gated_residual_norm_scale", 4096, p, stages, None, hoist))
                for p, stages, hoist in product((256, 512), (1, 3), (False, True)))
    # Exercise tails independently of the aligned DiT shapes.
    jobs.extend((audit_producer, (family, 17, 1024, stages, 1152))
                for family, stages in product(PRODUCERS, (1, 3)))
    jobs.extend((audit_quant, (17, 128, 128, 64, 4, 0, False, stages)) for stages in (1, 3))
    jobs.extend((audit_producer, (family, 4096, 0, stages))
                for family, stages in product(PRODUCERS, (1, 3)))
    jobs.extend((audit_g001, args) for args in product((4096, 12288), (1, 3), ("amax", "quantize")))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(offline_job, jobs, chunksize=2))
    write_json(output, rows)
    failed = [row for row in rows if not row["ok"]]
    print(f"{len(rows) - len(failed)}/{len(rows)} offline SM120 cases passed. Results in {output}", flush=True)
    if failed:
        raise RuntimeError(f"{len(failed)} offline SM120 cases failed. See {output}.")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        seeded = sum(pool.map(seed_quant_cache, product((4096, 12288), (256, 512, 1024),
                                                        (64, 128), (4, 8), GRID_CAPS, (False, True)), chunksize=2))
    print(f"Seeded {seeded} runtime quantizer specializations.", flush=True)


def audit_artifact_offline(artifact, stages=(1, 3)):
    from projection_artifact import INSTRUCTIONS

    rows = []
    for entry in artifact.entries:
        fn = getattr(artifact.source, entry["symbol"])
        instructions = {inst for name in entry["calls"]
                        for inst in INSTRUCTIONS.get(artifact.calls[name]["family"], ())}
        for depth in stages:
            row = compile_case(fn, artifact.signature(), {}, entry["num_warps"], depth,
                               f"artifact-{entry['symbol']}-s{depth}", verbose=False)
            emitted = row["mma"] + row["quant"] + (["ld.global.v4"] if row["vector_load"] else [])
            assert passes(row) and instructions.issubset(emitted), row
            rows.append(row)
    return rows


def build_dit_artifact(root, checkpoint):
    from flagmega import ir
    from flagmega.importer.core.checkpoint import checkpoint_from_path
    from flagmega.importer.formats.nvfp4 import nvfp4_layout

    from dit_nvfp4_step import CHECKPOINT, SPANS, weight_key
    from projection_artifact import ProjectionArtifact, compile_artifact

    checkpoint = checkpoint or CHECKPOINT
    source = checkpoint_from_path(checkpoint)

    class DiTLayer(ir.Module):
        def forward(self):
            f = ir.F
            inputs = []

            def bf16(name, shape):
                value = self.input(name, ir.tensor_type("bfloat16", shape), id=name)
                inputs.append(value)
                return value

            shape = (4096, 4096)
            row_x = bf16("row_x", shape)
            row_scale = bf16("row_scale", (4096,))
            residue = bf16("residual_in", shape)
            update = bf16("update", shape)
            gate = bf16("gate", (4096,))
            scale = bf16("scale", (4096,))
            packed = bf16("packed", (4096, 24576))
            attn_out = bf16("attn_out", shape)
            normed = f.nn.row_norm_scale(row_x, row_scale, name="normed", **PRODUCER_ATTRS)
            gated = f.nn.gated_residual_norm_scale(
                residue, update, gate, scale, name="gated", epsilon=PRODUCER_ATTRS["epsilon"],
                scale_offset=PRODUCER_ATTRS["scale_offset"])
            residual = f.tensors.get_item(gated, 0, name="residual")
            modulated = f.tensors.get_item(gated, 1, name="modulated")
            swiglu = f.nn.strided_swiglu(packed, name="swiglu")
            outputs = []
            for x, names in zip((normed, attn_out, modulated, swiglu), SPANS.values(), strict=True):
                for name in names:
                    key = weight_key(0, name)
                    layout = nvfp4_layout(source, key)
                    assert layout is not None, key
                    weight = []
                    for leaf in (key, layout.block_scale, layout.tensor_scale):
                        info = source.tensor_info(leaf)
                        weight.append(self.weight(leaf, ir.tensor_type(info.dtype, info.shape),
                                                  source=info.source, key=leaf))
                    outputs.append(f.nn.block_scaled_fp4_matmul(x, *weight, swizzled=layout.swizzled, name=name))
            self.function("main", inputs, (*outputs, residual))

    root.mkdir(parents=True, exist_ok=True)
    graph = ir.emit_module(DiTLayer(dialect="high_level", stage="imported", entry="main",
                                   metadata={"execution_mesh": 1, "kernel_program_kind": "ordinary"}).build(),
                           root / "source.py")
    artifact = root / "artifact"
    compile_artifact(graph, checkpoint, artifact)
    projection = ProjectionArtifact(artifact)
    amax, = (call for call in projection.calls.values() if call["family"] == "nvfp4_amax_partials")
    assert amax["inputs"][0]["buffers"][0]["runtime_argument"] == "attn_out", amax
    assert sum(call["family"] == "nvfp4_quantize_activation" for call in projection.calls.values()) == 4
    assert all(sum(call["family"] == family for call in projection.calls.values()) == 1 for family in PRODUCERS)
    return projection


@triton.jit
def g001_amax(X, A, SIZE: tl.constexpr, P: tl.constexpr, TILE: tl.constexpr):
    task = tl.program_id(0)
    offset = task * TILE + tl.arange(0, TILE)
    value = tl.full((TILE,), 0, tl.float32)
    for start in range(0, SIZE, P * TILE):
        x = tl.load(X + start + offset, start + offset < SIZE, 0).to(tl.float32)
        value = tl.maximum(value, tl.abs(x))
    tl.store(A + task, tl.max(value, 0))


@triton.jit
def g001_quant(X, A, Q, S, G, GROUPS: tl.constexpr, P: tl.constexpr):
    task = tl.program_id(0)
    amax = tl.max(tl.load(A + tl.arange(0, P)), 0)
    scale = 2688.0 * tl.div_rn(1.0, tl.maximum(amax, 1e-12))
    tl.store(G, scale, task == 0)
    _quantize_tile(X, Q, S, scale, task, GROUPS, 64, 4, True, False)


def audit_g001(width, stages, kind):
    groups = 4096 * width // 16
    if kind == "amax":
        fn, sig, constants = g001_amax, AMAX_SIG, dict(SIZE=groups * 16, P=256, TILE=AMAX_TILE)
    else:
        fn, sig, constants = g001_quant, QUANT_SIG, dict(GROUPS=groups, P=256)
    row = compile_case(fn, sig, constants, 4, stages, f"g001-{kind}-k{width}-s{stages}", verbose=False)
    row["ok"] = passes(row) and (kind == "amax" or row["vector_load"] and set(QUANT_PTX).issubset(row["quant"]))
    return row


def _environment():
    import torch

    from offline_probe import require_sm120

    require_sm120()
    props = torch.cuda.get_device_properties(0)
    if "RTX 5060 Ti" not in props.name:
        raise RuntimeError(f"Expected RTX 5060 Ti, got {props.name}.")
    driver = subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                     text=True).splitlines()[0]
    flagtree = subprocess.check_output(
        ["git", "-C", str(Path(triton.__file__).resolve().parents[2]), "rev-parse", "HEAD"], text=True).strip()
    revision = subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD"], text=True).strip()
    return dict(gpu=props.name, sm_count=props.multi_processor_count, driver=driver, cuda=torch.version.cuda,
                torch=torch.__version__, triton=triton.__version__, flagtree_revision=flagtree,
                flagmega_revision=revision, target="nvidia-sm120", codegen_backend="triton", seed=42,
                l2_flush_bytes=256 * 1024**2)


def _flush_buffer():
    import torch

    return torch.empty(256 * 1024**2, dtype=torch.uint8, device="cuda")


def _quant_buffers(x):
    import torch

    rows, width = x.shape
    return (torch.empty((rows, width // 2), dtype=torch.uint8, device=x.device),
            torch.empty((rows, width // 16), dtype=torch.uint8, device=x.device),
            torch.empty((1,), dtype=torch.float32, device=x.device))


def _check_exact(actual, expected):
    import torch

    assert actual.dtype == expected.dtype, (actual.dtype, expected.dtype)
    bits = {torch.bfloat16: torch.int16, torch.float32: torch.int32}.get(actual.dtype, actual.dtype)
    if not torch.equal(actual.view(bits), expected.view(bits)):
        torch.testing.assert_close(actual.view(bits), expected.view(bits), rtol=0, atol=0)


def _normalize_fp4_zero(q):
    sign_mask = ((q & 0x07 != 0).to(q.dtype) << 3) | ((q & 0x70 != 0).to(q.dtype) << 7)
    return q & (0x77 | sign_mask)


def _check_quant(actual, baseline):
    q, s, g = actual
    ref_q, ref_s, ref_g = baseline
    _check_exact(g, ref_g)
    _check_exact(s, ref_s)
    _check_exact(_normalize_fp4_zero(q), ref_q)


def _check_partials(family, activation, partial, baseline_partial):
    import torch

    p = partial.numel()
    if family == "strided_swiglu":
        tile = min(1024, triton.next_power_of_2(activation.shape[1]))
        padded = torch.nn.functional.pad(activation.abs(), (0, -activation.shape[1] % tile))
        tile_max = padded.reshape(-1, tile).amax(dim=-1).float()
    elif family is not None:
        tile_max = activation.abs().amax(dim=-1).float()
    else:
        flat = activation.abs().flatten()
        padded = torch.nn.functional.pad(flat, (0, -flat.numel() % (p * AMAX_TILE)))
        tile_max = padded.reshape(-1, AMAX_TILE).amax(dim=-1).float()
    expected = torch.nn.functional.pad(tile_max, (0, -tile_max.numel() % p)).reshape(-1, p).amax(dim=0)
    _check_exact(partial, expected)
    _check_exact(partial.max(), baseline_partial.max())
    _check_exact(partial.max(), activation.abs().max().float())


def _producer_launch(family, inputs, outputs, partial=None, hoist_bf16=None):
    rows, width = outputs[-1].shape
    fn, _, warps, tasks = producer_kernel(family, rows, 0 if partial is None else partial.numel(),
                                          width, hoist_bf16)
    args = (*inputs, *outputs, partial) if partial is not None else (*inputs, *outputs)
    return lambda: fn[(tasks,)](*args, num_warps=warps, num_stages=3)


def _baseline_steps(x, quant, partial, producer=None):
    p = partial.numel()
    groups = x.numel() // 16
    steps = [] if producer is None else [producer]
    steps.append(("amax", lambda: g001_amax[(p,)](x, partial, x.numel(), p, AMAX_TILE,
                                                 num_warps=4, num_stages=3)))
    steps.append(("quantize", lambda: g001_quant[(triton.cdiv(groups, 64),)](
        x, partial, *quant, groups, p, num_warps=4, num_stages=3)))
    return tuple(steps)


def _make_calibration_input(shape, device="cuda"):
    import torch

    return torch.randn(shape, dtype=torch.bfloat16, device=device)


def _cuda_samples(launch, evict, runs, cold):
    import torch

    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(runs)]
    for start, end in events:
        start.record()
        end.record()
    torch.cuda.synchronize()
    for start, end in events:
        if cold:
            evict.zero_()
        else:
            launch()
        start.record()
        launch()
        end.record()
    torch.cuda.synchronize()
    return [start.elapsed_time(end) for start, end in events]


def _sweep_times(launch, evict, runs):
    return dict(cold_ms=_cuda_samples(launch, evict, runs, cold=True),
                warm_ms=_cuda_samples(launch, evict, runs, cold=False))


def _sweep_quant(width, evict, runs):
    import torch

    from nvfp4_sweep import loaded_resources

    x = _make_calibration_input((4096, width))
    baseline, quant = _quant_buffers(x), _quant_buffers(x)
    partial = torch.empty(256, dtype=torch.float32, device=x.device)
    amax, base = (launch for _, launch in _baseline_steps(x, baseline, partial))
    amax()
    baseline_audit = loaded_resources(base(), REQUIRED_QUANT_PTX)
    yield dict(kind="quantize_baseline", width=width, resources=baseline_audit, **_sweep_times(base, evict, runs))
    reference = (_normalize_fp4_zero(baseline[0]), *baseline[1:])
    for p in (256, 512, 1024):
        partials = torch.empty(p, dtype=torch.float32, device=x.device)
        amax_kernel = nvfp4_amax_partials[(p,)](x, partials, x.numel(), p, AMAX_TILE,
                                               num_warps=4, num_stages=3)
        loaded_resources(amax_kernel, ())
        _check_partials(None, x, partials, partial)
        for bg, warps, cap, contiguous in product((64, 128), (4, 8), GRID_CAPS, (False, True)):
            kwargs = quant_constants(4096, width, p, bg, warps, cap, contiguous)

            def launch():
                return nvfp4_quantize_activation[(cap,)](
                    x, partials, *quant, **kwargs, num_warps=warps, num_stages=3)

            row = dict(kind="quantize", width=width, p=p, bg=bg, warps=warps, max_ctas=cap, contiguous=contiguous)
            try:
                row["resources"] = loaded_resources(launch(), REQUIRED_QUANT_PTX)
                _check_quant(quant, reference)
            except (AssertionError, RuntimeError, triton.compiler.errors.CompilationError) as error:
                row.update(ok=False, error=str(error))
            else:
                row.update(ok=True, **_sweep_times(launch, evict, runs))
            yield row


def _sweep_producer(family, evict, runs):
    import torch

    from nvfp4_sweep import loaded_resources

    width, _, names = PRODUCERS[family]
    inputs = tuple(_make_calibration_input(shape) for shape in producer_shapes(family, 4096, width))
    baseline = tuple(torch.empty((4096, width), dtype=torch.bfloat16, device="cuda") for _ in names)
    outputs = tuple(torch.empty_like(value) for value in baseline)
    unfused = _producer_launch(family, inputs, baseline)
    partial = torch.empty(256, dtype=torch.float32, device="cuda")

    def standalone():
        return g001_amax[(256,)](baseline[-1], partial, 4096 * width, 256, AMAX_TILE, num_warps=4, num_stages=3)

    def base():
        unfused()
        standalone()

    audit = dict(producer=loaded_resources(unfused(), ("ld.global.v4",)),
                 amax=loaded_resources(standalone(), ()))
    yield dict(kind="producer_baseline", family=family, resources=audit, **_sweep_times(base, evict, runs))
    variants = (False, True) if family == "gated_residual_norm_scale" else (None,)
    for p, hoist in product((256, 512), variants):
        amax = torch.empty(p, dtype=torch.float32, device="cuda")
        launch = _producer_launch(family, inputs, outputs, amax, hoist)
        row = dict(kind="producer", family=family, p=p, hoist_bf16=hoist)
        try:
            row["resources"] = loaded_resources(launch(), ("ld.global.v4",))
            for result, reference in zip(outputs, baseline, strict=True):
                _check_exact(result, reference)
            _check_partials(family, outputs[-1], amax, partial)
        except (AssertionError, RuntimeError, triton.compiler.errors.CompilationError) as error:
            row.update(ok=False, error=str(error))
        else:
            row.update(ok=True, **_sweep_times(launch, evict, runs))
        yield row


def _select_config(rows):
    def cost(row):
        return median(row["cold_ms"])

    quant = {(r["width"], r["p"], r["bg"], r["warps"], r["max_ctas"], r["contiguous"]): r
             for r in rows if r["kind"] == "quantize" and r["ok"]}
    producers = {}
    for r in rows:
        if r["kind"] == "producer" and r["ok"]:
            key = r["family"], r["p"]
            producers[key] = min(producers.get(key, r), r, key=cost)

    candidates = []
    for p, bg, warps, cap, contiguous in product((256, 512), (64, 128), (4, 8), GRID_CAPS, (False, True)):
        config = bg, warps, cap, contiguous
        try:
            fused_producers = [producers[family, p] for family in PRODUCERS]
            fused_main = quant[(4096, p, *config)]
            fused_wide = quant[(12288, p, *config)]
            attention = quant[(4096, 256, *config)]
        except KeyError:
            continue
        # 64 fused 4096-wide activations, 32 fused 12288-wide activations,
        # and 32 standalone post-attention 4096-wide activations at P=256.
        score = (64 * cost(fused_main) + 32 * cost(fused_wide) + 32 * cost(attention)
                 + sum(count * cost(row) for count, row in zip((1, 63, 32), fused_producers, strict=True)))
        candidates.append(dict(p=p, bg=bg, warps=warps, max_ctas=cap, contiguous=contiguous,
                               hoist_bf16=producers["gated_residual_norm_scale", p]["hoist_bf16"], score_ms=score))
    if not candidates:
        raise RuntimeError("No configuration passed across the 32-layer producer and quantizer boundary.")
    return min(candidates, key=lambda candidate: candidate["score_ms"])


def _apply_config(best):
    configs = (
        (REPO / "src/flagmega/targets/nvidia/sm120/passes/lower_nvfp4.py",
         r"(?m)^PRODUCER_AMAX_PARTIALS = \d+$", f'PRODUCER_AMAX_PARTIALS = {best["p"]}'),
        (REPO / "src/flagmega/targets/nvidia/sm120/target.py", r'(?m)^    "quantize": \{.+\},$',
         f'    "quantize": {{"num_warps": {best["warps"]}, "groups_per_cta": {best["bg"]}, '
         f'"max_ctas": {best["max_ctas"]}, "contiguous": {best["contiguous"]}}},'),
        (TEMPLATES / "kernels/residual/gated_residual_norm_scale/local.py.jinja",
         r"call\.gate_scale_bf16 \| default\((?:true|false)\)",
         f'call.gate_scale_bf16 | default({str(best["hoist_bf16"]).lower()})'),
    )
    edits = []
    for path, pattern, replacement in configs:
        edited, count = re.subn(pattern, replacement, path.read_text())
        if count != 1:
            raise RuntimeError(f"Expected one configuration line in {path}, found {count}.")
        edits.append((path, edited))
    for path, source in edits:
        path.write_text(source)


def sweep(output, runs):
    env = _environment()
    evict = _flush_buffer()
    rows = []
    for width in (4096, 12288):
        rows.extend(_sweep_quant(width, evict, runs))
        write_json(output, dict(environment=env, cases=rows))
    for family in PRODUCERS:
        rows.extend(_sweep_producer(family, evict, runs))
        write_json(output, dict(environment=env, cases=rows))
    winner = _select_config(rows)
    write_json(output, dict(environment=env, cases=rows, winner=winner))
    _apply_config(winner)
    print(json.dumps(winner), flush=True)


def _buffers(call, role):
    return tuple(binding for value in call[role] for binding in value["buffers"])


def _dit_spans(artifact):
    from dit_nvfp4_step import SPANS

    by_output = {binding["actual"]: key for key, call in artifact.calls.items()
                 for binding in _buffers(call, "outputs")}
    entries = {name: entry for entry in artifact.entries for name in entry["calls"]}
    assert all(len(entry["calls"]) == 1 for entry in artifact.entries)
    spans = []
    for projectors in SPANS.values():
        q, s, g, *_ = _buffers(artifact.calls[projectors[0]], "inputs")
        quant_id = by_output[q["actual"]]
        assert all(by_output[binding["actual"]] == quant_id for binding in (s, g))
        quant = artifact.calls[quant_id]
        activation, amax = _buffers(quant, "inputs")
        producer_id = by_output[amax["actual"]]
        producer = artifact.calls[producer_id]
        family = producer["family"]
        assert family == "nvfp4_amax_partials" or by_output[activation["actual"]] == producer_id
        for name in projectors:
            assert all(by_output[binding["actual"]] == quant_id for binding in _buffers(artifact.calls[name], "inputs")[:3])
        spans.append((entries[producer_id], entries[quant_id], tuple(entries[name] for name in projectors)))
    assert len(artifact.entries) == sum(2 + len(gemms) for _, _, gemms in spans)
    return spans


def _allocate_dit(artifact, device):
    import torch

    values = {}
    for arg in artifact.bindings:
        value_type = artifact.types[arg["value"]]
        shape = tuple(dim["value"] for dim in value_type["shape"])
        values[arg["value"]] = (_make_calibration_input(shape, device=device) if arg["role"] == "parameter"
                                else torch.empty(shape, dtype=getattr(torch, value_type["dtype"]), device=device))
    size = artifact.manifest["metadata"]["buffer_plan"]["workspace_bytes"]
    values["workspace"] = torch.empty(size, dtype=torch.uint8, device=device)
    values["rdata"] = artifact.readonly_image().to(device)
    roots = {arg["name"]: values[arg["value"]] for arg in artifact.bindings}
    roots.update(workspace=values["workspace"], rdata=values["rdata"])
    return values, roots


def _bound_tensor(roots, binding):
    import torch

    from dit_nvfp4_step import buffer_view

    storage = roots[binding["runtime_argument"]].view(torch.uint8).reshape(-1)
    return buffer_view(storage, binding)


def _gemm_parity(artifact, gemm_entries, args, roots, quant, resources):
    import torch

    from dit_nvfp4_step import buffer_view, weights_for_call
    from flagmega.dialects.quantized.nvfp4.ops.ops import decode_operands
    from flagmega.dialects.quantized.nvfp4.ops.packing import unswizzle_block_scale
    from nvfp4_sweep import loaded_resources
    from projection_artifact import INSTRUCTIONS

    q, s, g = quant
    activation = decode_operands(q, s)
    errors = {}
    for entry in gemm_entries:
        name, = entry["calls"]
        call = artifact.calls[name]
        resources[entry["symbol"]] = loaded_resources(artifact.launch(entry, args),
                                                       INSTRUCTIONS["nvfp4_dot_scaled_matmul"])
        w, scales, scale = (buffer_view(roots["rdata"], binding) for binding in weights_for_call(call))
        if call["semantic_attrs"]["swizzled"]:
            scales = unswizzle_block_scale(scales, w.shape[0], w.shape[1] // 8)
        binding, = _buffers(call, "outputs")
        out = _bound_tensor(roots, binding)
        assert bool(torch.isfinite(out).all()), name
        error_sq, ref_sq = [], []
        for start in range(0, w.shape[0], 512):
            end = start + 512
            reference = ((activation @ decode_operands(w[start:end], scales[start:end]).T) * (scale / g)).bfloat16()
            ref = reference.float()
            error_sq.append((out[:, start:end].float() - ref).square().sum())
            ref_sq.append(ref.square().sum())
        rrmse = (torch.stack(error_sq).sum() / torch.stack(ref_sq).sum().clamp_min(1e-20)).sqrt().item()
        assert rrmse < 5e-3, (name, rrmse)
        errors[name] = rrmse
    return errors


def _validate_dit_span(artifact, span, args, roots, resources):
    import torch

    from nvfp4_sweep import loaded_resources

    producer_entry, quant_entry, gemm_entries = span
    producer_call = artifact.calls[producer_entry["calls"][0]]
    quant_call = artifact.calls[quant_entry["calls"][0]]

    def tensor(binding):
        return _bound_tensor(roots, binding)

    x, partial = map(tensor, _buffers(quant_call, "inputs"))
    quant = tuple(map(tensor, _buffers(quant_call, "outputs")))
    family = producer_call["family"]
    baseline_producer = None
    if family in PRODUCERS:
        outputs = tuple(map(tensor, _buffers(producer_call, "outputs")[:-1]))
        baseline_outputs = tuple(torch.empty_like(out) for out in outputs)
        inputs = tuple(map(tensor, _buffers(producer_call, "inputs")))
        baseline_producer = (family, _producer_launch(family, inputs, baseline_outputs))
        baseline_x = baseline_outputs[-1]
    else:
        assert family == "nvfp4_amax_partials"
        baseline_x = x
    baseline_q = _quant_buffers(baseline_x)
    baseline_a = torch.empty(256, dtype=torch.float32, device=x.device)
    baseline = _baseline_steps(baseline_x, baseline_q, baseline_a, producer=baseline_producer)
    for stage, launch in baseline:
        instructions = REQUIRED_QUANT_PTX if stage == "quantize" else ()
        resources[f"g001/{quant_entry['symbol']}/{stage}"] = loaded_resources(launch(), instructions)

    def produce():
        return artifact.launch(producer_entry, args)

    def quantize():
        return artifact.launch(quant_entry, args)

    resources[producer_entry["symbol"]] = loaded_resources(produce(), ("ld.global.v4",))
    if family in PRODUCERS:
        for result, reference in zip(outputs, baseline_outputs, strict=True):
            _check_exact(result, reference)
    _check_partials(family if family in PRODUCERS else None, x, partial, baseline_a)
    resources[quant_entry["symbol"]] = loaded_resources(quantize(), REQUIRED_QUANT_PTX)
    _check_quant(quant, (_normalize_fp4_zero(baseline_q[0]), *baseline_q[1:]))
    errors = _gemm_parity(artifact, gemm_entries, args, roots, quant, resources)
    return ((family if family in PRODUCERS else "amax", produce), ("quantize", quantize)), baseline, errors


def _time_schedule(schedule, evict):
    import torch

    events = [tuple(torch.cuda.Event(enable_timing=True) for _ in range(len(span) + 1)) for span in schedule]
    for markers in events:
        for event in markers:
            event.record()
    torch.cuda.synchronize()
    for markers, span in zip(events, schedule, strict=True):
        evict.zero_()
        markers[0].record()
        for (_, launch), event in zip(span, markers[1:], strict=True):
            launch()
            event.record()
    torch.cuda.synchronize()

    durations = {}
    spans = []
    for markers, span in zip(events, schedule, strict=True):
        spans.append(markers[0].elapsed_time(markers[-1]))
        for (stage, _), start, end in zip(span, markers[:-1], markers[1:], strict=True):
            durations.setdefault(stage, []).append(start.elapsed_time(end))
    assert all(math.isfinite(ms) and ms > 0 for ms in spans)
    return math.fsum(spans), {stage: math.fsum(samples) for stage, samples in durations.items()}


def _dit_schedule(spans):
    row, attention, gated, swiglu = spans
    return [row, attention, gated, swiglu] + [gated, attention, gated, swiglu] * 31


def measure(root, checkpoint, runs, output):
    from collections import Counter

    from dit_nvfp4_step import CHECKPOINT

    env = _environment()
    checkpoint = checkpoint or CHECKPOINT
    artifact = build_dit_artifact(root, checkpoint)
    spans = _dit_spans(artifact)
    values, roots = _allocate_dit(artifact, "cuda")
    args = artifact.entry_args(values)
    resources, errors = {}, {}
    candidate, baseline = [], []
    for span in spans:
        fused, reference, gemm_errors = _validate_dit_span(artifact, span, args, roots, resources)
        candidate.append(fused)
        baseline.append(reference)
        errors.update(gemm_errors)
    print(f"DiT numerical gate passed. Projection RRMSE {json.dumps(errors)}", flush=True)

    candidate_schedule, baseline_schedule = _dit_schedule(candidate), _dit_schedule(baseline)
    counts = Counter(stage for span in candidate_schedule for stage, _ in span)
    assert counts == dict(row_norm_scale=1, gated_residual_norm_scale=63, strided_swiglu=32,
                          amax=32, quantize=128), counts
    assert Counter(stage for span in baseline_schedule for stage, _ in span) == dict(counts, amax=128)
    evict = _flush_buffer()
    fused_runs, baseline_runs = [], []
    for index in range(runs):
        order = ((candidate_schedule, fused_runs), (baseline_schedule, baseline_runs))
        for schedule, results in (order if index % 2 == 0 else reversed(order)):
            results.append(_time_schedule(schedule, evict))
        print(json.dumps(dict(run=index + 1, fused_ms=fused_runs[-1][0],
                              baseline_ms=baseline_runs[-1][0])), flush=True)

    def stage_medians(samples):
        return {stage: median(run[1][stage] for run in samples) for stage in samples[0][1]}

    times = [run[0] for run in fused_runs]
    original = [run[0] for run in baseline_runs]
    write_json(output, dict(command=shlex.join([sys.executable, *sys.argv]), artifact=str(artifact.path),
                            checkpoint=str(checkpoint), environment=env, unit="ms", metric="latency_ms",
                            direction="lower", numerics="pass", boundary="32-layer DiT producer and dynamic NVFP4 quantization",
                            inputs="Seeded BF16 calibration tensors replayed over a representative checkpoint layer",
                            fusion=dict(fused=96, total=128), stage_counts=dict(counts), runs=times,
                            baseline_runs_ms=original, per_stage_median_ms=stage_medians(fused_runs),
                            baseline_per_stage_median_ms=stage_medians(baseline_runs),
                            delta_ms=median(times) - median(original), delta_definition="median(fused) - median(baseline)",
                            resource_audit=resources,
                            gemm_relative_rmse=errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--offline", action="store_true")
    modes.add_argument("--sweep", action="store_true")
    modes.add_argument("--dit-step", action="store_true")
    parser.add_argument("--runs", type=int)
    parser.add_argument("--offline-workers", type=int, default=12)
    parser.add_argument("--out-json", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if (args.runs is not None and args.runs <= 0) or args.offline_workers <= 0:
        parser.error("Run and worker counts must be positive.")
    root = Path(os.environ.setdefault("FLAGMEGA_JOB_DIR", str(REPO / "build/fused-producer-nvfp4")))
    os.environ.setdefault("TRITON_CACHE_DIR", str(BENCH_CACHE))
    if args.offline:
        run_offline(args.out_json or root / "fused-producer-offline.json", args.offline_workers)
    elif args.sweep:
        sweep(args.out_json or root / "fused-producer-sweep.json", args.runs or 3)
    else:
        measure(root / "fused-producer-dit", args.checkpoint, args.runs or 3, args.out_json or root / "runs.json")


if __name__ == "__main__":
    main()
