#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare packed deferred HC normalization in a 76-launch CUDA graph."""

import argparse
from collections import Counter
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import re
from statistics import median
import tempfile

import torch
import triton

from flagmega.codegen.triton.templates import TritonTemplateRegistry

TEMPLATE = "kernels/residual/hc_pre_norm/local.py.jinja"


def artifact_geometry(artifact):
    manifest = json.loads((artifact / "artifact.json").read_text())
    prefill = next(bucket for bucket in manifest["buckets"] if bucket["id"] == "prefill")
    codegen = prefill["codegen"]
    counts = Counter(kernel["entry_symbol"] for kernel in codegen["kernels"])
    warps = {kernel["entry_symbol"]: kernel["num_warps"] for kernel in codegen["kernels"]}
    programs = []
    for program in codegen["program_sources"]:
        name = program["symbol"]
        if counts[name] not in (10, 28):
            continue
        source = (artifact / program["source"]).read_text()
        if "# tir.call " in source and " -> hc_pre_norm/local" in source:
            assert "col = tl.arange(0, 2048)" in source and "codes = libdevice.rint" in source
            programs.append((name, counts[name], warps[name], "x = libdevice.add_rn" in source))
    if sum(count for _, count, _, _ in programs) != 76:
        raise ValueError(f"Expected 76 deferred normalization calls, found {programs}")
    return programs


def load_kernels(path, template, *, stream_bf16=False, round_output_bf16=False):
    registry = TritonTemplateRegistry()
    calls = []
    for strict in (False, True):
        calls.append(dict(
            family="hc_pre_norm", symbol=f"normalize_{int(strict)}",
            signature="streams, PrevDelta, PrevGate, weight, updated, norm, packed_out",
            streams="streams", residual="PrevDelta", injection="PrevGate", weight="weight", updated="updated",
            result="norm", packed_output="packed_out", tokens=2048, hc_count=4, packed=8192, width=2048,
            epsilon=1e-6, weight_bias=1.0, weight_stride=0, dynamic_grid=True, block_width=2048,
            round_residual_product=strict,
            stream_bf16=stream_bf16, round_output_bf16=round_output_bf16,
        ))
    source = registry.environment.from_string(template).render(render_calls=calls, platform="nvidia", target_architecture="sm120")
    path.write_text("import triton\nimport triton.language as tl\nfrom triton.language.extra import libdevice\n"+source)
    spec = spec_from_file_location(path.stem, path)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.normalize_0, mod.normalize_1


def outputs(tokens, device, stream_dtype=torch.float32):
    return (
        torch.empty((tokens, 8192), dtype=stream_dtype, device=device),
        torch.empty((tokens, 8192), dtype=torch.bfloat16, device=device),
        torch.empty((tokens, 8208), dtype=torch.uint8, device=device),
    )


def resources(kernel):
    sass = kernel.asm["sass"]
    return dict(regs=kernel.n_regs, smem=kernel.metadata.shared, spills=kernel.n_spills,
                spill_load=len(re.findall(r"\bLDL(?:\.|\s)", sass)),
                spill_store=len(re.findall(r"\bSTL(?:\.|\s)", sass)))


def graph_for(kernels, programs, inputs, dest, tokens, override, group=1):
    def launch(warps, strict, index):
        return kernels[strict][(tokens * (4 // group),)](
            *inputs[index], *dest[index], num_warps=override or warps, enable_fp_fusion=False,
        )

    states = {name: resources(launch(warps, strict, index))
              for index, (name, _, warps, strict) in enumerate(programs)}
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for index, (_, count, warps, strict) in enumerate(programs):
            for _ in range(count):
                launch(warps, strict, index)
    return graph, states


def compare(reference, candidate):
    exact = True
    max_error = 0.0
    for expected, actual in zip(reference, candidate, strict=True):
        for left, right in zip(expected, actual, strict=True):
            if not torch.isfinite(left).all().item() or not torch.isfinite(right).all().item():
                raise ValueError("The normalization graph produced a nonfinite output.")
            if left.dtype != right.dtype:
                right = right.to(left.dtype)
            if torch.equal(left.view(torch.uint8), right.view(torch.uint8)):
                continue
            exact = False
            for a, b in zip(left.split(128), right.split(128), strict=True):
                max_error = max(max_error, (a.float() - b.float()).abs().max().item())
    return exact, max_error


def time_graph(graph):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end)


def tuning_variants(before):
    yield "updated_evict_first", before.replace(
        "offset, x{{ store_mask }})", 'offset, x{{ store_mask }}, eviction_policy="evict_first")',
    ), None
    for warps in (4, 8, 16):
        for modifier in ("", ".cs", ".wt"):
            src = before if not modifier else before.replace(
                "offset, x{{ store_mask }})", f'offset, x{{{{ store_mask }}}}, cache_modifier="{modifier}")',
            )
            yield f"warps{warps}_{modifier or 'default'}", src, warps
    source = before.replace("offset{{ load_mask }})", 'offset{{ load_mask }}, cache_modifier=".cg")')
    yield "cg_load_cs_store", source.replace(
        "offset, x{{ store_mask }})", 'offset, x{{ store_mask }}, cache_modifier=".cs")',
    ), 4
    yield "all_streaming", before.replace(
        "offset, x{{ store_mask }})", 'offset, x{{ store_mask }}, cache_modifier=".cs")',
    ).replace("offset, v{{ store_mask }})", 'offset, v{{ store_mask }}, cache_modifier=".cs")'), 4


def layout_variants(before):
    reduce = "inverse = tl.rsqrt("
    streaming = 'offset, x{{ store_mask }}, eviction_policy="evict_first")'
    update_store = "offset, x{{ store_mask }})"
    yield "delta_evict_last", before.replace("+ col{{ load_args }})",
                                             '+ col{{ load_args }}, eviction_policy="evict_last")'), None, 1
    yield "streams_evict_first", before.replace(
        "call.streams }} + offset{{ load_mask }})",
        'call.streams }} + offset{{ load_mask }}, eviction_policy="evict_first")',
    ), None, 1
    yield "early_affine", before.replace(
        reduce, 'affine_pointer = {{ call.weight }} + token * {{ call.weight_stride }} + stream * {{ call.width }}\n'
        'affine = tl.load(affine_pointer + col{{ load_mask }}, eviction_policy="evict_last").to(tl.float32)\n'
        + reduce, 1,
    ).replace('affine = tl.load({{ call.weight }} + token * {{ call.weight_stride }}\n'
              '                 + stream * {{ call.width }} + col{{ load_mask }}, eviction_policy="evict_last").to(tl.float32)\n',
              ""), None, 1
    for align in (8, 16):
        yield f"contiguous_{align}", before.replace("tl.max_contiguous(col, 4)",
                                                     f"tl.max_contiguous(col, {align})"), None, 1
    for group in (2, 4):
        pattern = '{{ normalize_stream(call) | indent(4, true) }}'
        stream_group = f'    stream_start = (task_id % {4 // group}) * {group}'
        body = before.replace('    token = task_id // {{ call.hc_count }}', f'    token = task_id // {4 // group}')
        body = body.replace('    stream = task_id % {{ call.hc_count }}', stream_group)
        body = body.replace(pattern, f'    for group_index in tl.static_range({group}):\n'
                            '        stream = stream_start + group_index\n'
                            '{{ normalize_stream(call) | indent(8, true) }}')
        for suffix, source in (("default", body), ("evict_first", body.replace(update_store, streaming))):
            yield f"group_{group}_{suffix}", source, None, group


def measure(args, directory, programs, before, candidate):
    baseline_kernels = load_kernels(directory / "before.py", before, round_output_bf16=args.native_bf16)
    if args.native_bf16:
        unrounded_kernels = load_kernels(directory / "unrounded.py", before)
    if args.tune:
        candidates = [(name, source, warps, 1) for name, source, warps in tuning_variants(before)]
    elif args.tune_layout:
        candidates = list(layout_variants(before))
    else:
        candidates = [("candidate", candidate, None, 1)]
    results = {}
    gen = torch.Generator(device=args.device).manual_seed(7235)
    for tokens in (2048, 19):
        inputs = [tuple(torch.randn(shape, dtype=dtype, device=args.device, generator=gen) for shape, dtype in (
            ((tokens, 8192), torch.float32), ((tokens, 2048), torch.float32),
            ((tokens, 4), torch.float32), ((8192,), torch.bfloat16),
        )) for _ in programs]
        candidate_inputs = inputs
        dtype = torch.float32
        if args.native_bf16:
            # Begin both kernels with exactly the same representable stream values.
            dtype = torch.bfloat16
            candidate_inputs = [(streams.to(dtype), *rest) for streams, *rest in inputs]
            inputs = [(streams.float(), *rest) for streams, *rest in candidate_inputs]
        reference = [outputs(tokens, args.device) for _ in programs]
        dest = [outputs(tokens, args.device, dtype) for _ in programs]
        base_graph, base_resources = graph_for(baseline_kernels, programs, inputs, reference, tokens, None)
        base_graph.replay()
        comparison = {}
        if args.native_bf16:
            unrounded = [outputs(tokens, args.device) for _ in programs]
            unrounded_graph, _ = graph_for(unrounded_kernels, programs, inputs, unrounded, tokens, None)
            unrounded_graph.replay()
            exact, error = compare(unrounded, reference)
            comparison.update(unrounded_reference_exact=exact, unrounded_reference_max_abs_err=error)
        rows = results[str(tokens)] = []
        for index, (name, source, override, group) in enumerate(candidates):
            kernels = load_kernels(directory / f"candidate_{index}.py", source, stream_bf16=args.native_bf16)
            graph, state = graph_for(kernels, programs, candidate_inputs, dest, tokens, override, group)
            for _ in range(2):
                base_graph.replay()
                graph.replay()
            exact, error = compare(reference, dest)
            if not exact:
                row = dict(name=name, exact=exact, max_abs_err=error,
                           before_resources=base_resources, after_resources=state, **comparison)
                print(json.dumps({"tokens": tokens, **row}), flush=True)
                rows.append(row)
                continue
            before_ms, after_ms = [], []
            for run in range(args.runs):
                if run % 2:
                    after_ms.append(time_graph(graph))
                    before_ms.append(time_graph(base_graph))
                else:
                    before_ms.append(time_graph(base_graph))
                    after_ms.append(time_graph(graph))
            row = dict(name=name, before_ms=before_ms, after_ms=after_ms, before_median_ms=median(before_ms),
                       after_median_ms=median(after_ms), before_resources=base_resources, after_resources=state,
                       exact=exact, max_abs_err=error, **comparison)
            print(json.dumps({"tokens": tokens, **row}), flush=True)
            rows.append(row)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path, help="Verified SM120 baseline artifact")
    parser.add_argument("--before-template", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--runs", type=int, default=5)
    tuning = parser.add_mutually_exclusive_group()
    tuning.add_argument("--tune", action="store_true")
    tuning.add_argument("--tune-layout", action="store_true")
    tuning.add_argument("--native-bf16", action="store_true",
                        help="Compare BF16 streams with explicitly rounded FP32 streams.")
    args = parser.parse_args()
    if args.runs < 2:
        parser.error("--runs must be at least 2")
    torch.cuda.set_device(args.device)
    programs = artifact_geometry(args.artifact)
    candidate = (TritonTemplateRegistry().root / TEMPLATE).read_text()
    if args.native_bf16 and args.before_template is not None:
        parser.error("--native-bf16 compares storage dtypes using the same template")
    if not args.native_bf16 and args.before_template is None:
        parser.error("--before-template is required unless using --native-bf16")
    before = args.before_template.read_text() if args.before_template is not None else candidate
    with tempfile.TemporaryDirectory(prefix="hc-pre-norm-") as directory:
        results = measure(args, Path(directory), programs, before, candidate)
    args.output.write_text(json.dumps(
        dict(target="nvidia-sm120", gpu=torch.cuda.get_device_name(), torch=torch.__version__,
             triton=triton.__version__, baseline=str(args.artifact), programs=programs, results=results),
        indent=2,
    ) + "\n")
    if not (args.tune or args.tune_layout):
        rows = [row for group in results.values() for row in group]
        if not all(row["exact"] for row in rows):
            raise RuntimeError("The candidate differs from the baseline outputs.")
        if any(state[field] for row in rows for state in row["after_resources"].values()
               for field in ("spills", "spill_load", "spill_store")):
            raise RuntimeError("The candidate uses spill loads or stores.")


if __name__ == "__main__":
    main()
