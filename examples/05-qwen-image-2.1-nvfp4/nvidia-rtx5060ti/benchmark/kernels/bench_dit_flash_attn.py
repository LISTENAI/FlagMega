"""Tune and verify two-phase BF16 sequence attention on SM120."""
import argparse
from functools import partial
from itertools import product
import json
import math
import os
from pathlib import Path
import re
import runpy
import shlex
from statistics import median
import subprocess
import sys
from tempfile import mkdtemp
import traceback

import triton
import triton.language as tl
import triton.experimental.tle.language as tle

from offline_probe import BF16_MMA


@triton.jit
def attend_phase(K, V, q, row, q_block, m, l, acc, L: tl.constexpr,
                 HK: tl.constexpr, D: tl.constexpr, BM: tl.constexpr,
                 BN: tl.constexpr, CAUSAL: tl.constexpr, SCALE: tl.constexpr,
                 PRE_SCALE: tl.constexpr, TRANSPOSE_K: tl.constexpr,
                 MMA_LAYOUT: tl.constexpr, PIN_ACC: tl.constexpr):
    d = tl.arange(0, D)
    col = tl.arange(0, BN)
    end = tl.minimum(L, (q_block + 1) * BM) if CAUSAL else L
    for start in tl.range(tl.cdiv(end, BN)):
        t = start * BN + col
        if TRANSPOSE_K:
            k_ptr = K + t[:, None] * (HK * D) + d[None, :]
            if L % BN == 0:
                k_row = tl.load(k_ptr)
            else:
                k_row = tl.load(k_ptr, t[:, None] < L, 0)
            k = tl.trans(k_row)
        else:
            k_ptr = K + t[None, :] * (HK * D) + d[:, None]
            if L % BN == 0:
                k = tl.load(k_ptr)
            else:
                k = tl.load(k_ptr, t[None, :] < L, 0)
        v_ptr = V + t[:, None] * (HK * D) + d[None, :]
        if L % BN == 0:
            v = tl.load(v_ptr)
        else:
            v = tl.load(v_ptr, t[:, None] < L, 0)

        if PIN_ACC:
            qk_acc = tle.gpu.set_layout(tl.zeros((BM, BN), tl.float32), MMA_LAYOUT)
            scores = tl.dot(q, k, qk_acc)
        else:
            scores = tl.dot(q, k)
        if not PRE_SCALE:
            scores *= SCALE
        if CAUSAL:
            scores = tl.where((t[None, :] <= row[:, None]) & (t[None, :] < L),
                              scores, float("-inf"))
        elif L % BN != 0:
            scores = tl.where(t[None, :] < L, scores, float("-inf"))
        new_m = tl.maximum(m, tl.max(scores, 1))
        alpha = tl.math.exp2(m - new_m)
        p = tl.math.exp2(scores - new_m[:, None])
        l = l * alpha + tl.sum(p, 1)
        acc = tl.dot(p.to(tl.bfloat16), v, acc * alpha[:, None])
        m = new_m
    return m, l, acc


@triton.jit
def flash(Q, CK, CV, IK, IV, O, LQ: tl.constexpr, LC: tl.constexpr, LI: tl.constexpr,
          HQ: tl.constexpr, HK: tl.constexpr, D: tl.constexpr, BM: tl.constexpr,
          BN: tl.constexpr, CAUSAL: tl.constexpr, WM: tl.constexpr, WN: tl.constexpr,
          PRE_SCALE: tl.constexpr, TRANSPOSE_K: tl.constexpr, PIN_ACC: tl.constexpr):
    tiles_q: tl.constexpr = tl.cdiv(LQ, BM)
    task = tl.program_id(0)
    head = (task // tiles_q).to(tl.int32)
    q_block = (task % tiles_q).to(tl.int32)
    q_offset = head.to(tl.int64) * D
    kv_offset = (head // (HQ // HK)).to(tl.int64) * D
    row = q_block * BM + tl.arange(0, BM)
    d = tl.arange(0, D)
    q_ptr = Q + q_offset + row[:, None] * (HQ * D) + d[None, :]
    if LQ % BM == 0:
        q = tl.load(q_ptr)
    else:
        q = tl.load(q_ptr, row[:, None] < LQ, 0)
    scale: tl.constexpr = (D ** -0.5) * 1.4426950408889634
    if PRE_SCALE:
        q = (q * scale).to(tl.bfloat16)
    m = tl.full((BM,), float("-inf"), tl.float32)
    l = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, D), tl.float32)
    mma_layout: tl.constexpr = tle.gpu.MmaEncoding([2, 0], [WM, WN], [16, 8])
    if PIN_ACC:
        acc = tle.gpu.set_layout(acc, mma_layout)
    if LC > 0:
        m, l, acc = attend_phase(CK + kv_offset, CV + kv_offset, q, row, q_block,
                                  m, l, acc, LC, HK, D, BM, BN, False,
                                  scale, PRE_SCALE, TRANSPOSE_K, mma_layout, PIN_ACC)
    m, l, acc = attend_phase(IK + kv_offset, IV + kv_offset, q, row, q_block,
                              m, l, acc, LI, HK, D, BM, BN, CAUSAL,
                              scale, PRE_SCALE, TRANSPOSE_K, mma_layout, PIN_ACC)
    ro = q_block * BM + tle.gpu.set_layout(tl.arange(0, BM), tle.gpu.SlicedEncoding(1, mma_layout))
    do = tle.gpu.set_layout(tl.arange(0, D), tle.gpu.SlicedEncoding(0, mma_layout))
    tl.store(O + q_offset + ro[:, None] * (HQ * D) + do[None, :], acc / l[:, None], ro[:, None] < LQ)


SHAPES = {
    "dit": dict(LQ=4096, LC=90, LI=4096, HQ=32, HK=32, D=128, CAUSAL=False),
    "cond": dict(LQ=90, LC=0, LI=90, HQ=32, HK=32, D=128, CAUSAL=True),
    "text": dict(LQ=104, LC=0, LI=104, HQ=32, HK=8, D=128, CAUSAL=True),
    "d64": dict(LQ=37, LC=5, LI=37, HQ=1, HK=1, D=64, CAUSAL=False),
    "vae": dict(LQ=4096, LC=0, LI=4096, HQ=1, HK=1, D=1152, CAUSAL=False),
}
FLASH_SHAPES = ("dit", "cond", "text", "d64")
DEFAULT_CONFIG = dict(block_m=64, block_n=32, mma_warps_m=4, mma_warps_n=1,
                      num_warps=4, num_stages=1, cache_modifier="", early_k_prefetch=True,
                      use_exp2=True, double_buffer=False, hoist_acc_scale=False)
EXPECTED_CONFIGS = {
    "dit": {**DEFAULT_CONFIG, "block_n": 64, "hoist_acc_scale": True},
    "cond": {**DEFAULT_CONFIG, "block_n": 128, "use_exp2": False},
    "text": {**DEFAULT_CONFIG, "block_n": 64},
    "d64": DEFAULT_CONFIG,
}
ATTEMPT2_TILES = ((64, 64, 4), (128, 64, 8), (64, 32, 4), (128, 32, 8), (32, 32, 2))


def v2_configs():
    yield "g001-control", DEFAULT_CONFIG
    for bm, bn, db, early_k, maxnreg in (
        (64, 64, False, True, None),
        (64, 64, False, False, None),
        (64, 32, True, True, None),
        (128, 64, True, True, None),
        (128, 64, False, True, None),
        (64, 64, True, True, None),
        (128, 32, True, True, None),
        (128, 128, False, True, None),
        (64, 32, False, True, None),
        (64, 32, False, True, 168),
        (64, 128, False, True, None),
    ):
        label = f"{bm}x{bn}-{'db' if db else 'sb'}"
        if not early_k:
            label += "-late-k"
        tuning = dict(DEFAULT_CONFIG, block_m=bm, block_n=bn, mma_warps_m=bm // 16,
                      num_warps=bm // 16, double_buffer=db, hoist_acc_scale=True,
                      early_k_prefetch=early_k)
        if maxnreg is not None:
            label += f"-r{maxnreg}"
            tuning["maxnreg"] = maxnreg
        for cache in ("", ".cg"):
            yield label + ("-cg" if cache else ""), dict(tuning, cache_modifier=cache)


def compile_options(tuning):
    return {key: tuning[key] for key in ("num_warps", "num_stages", "maxnreg") if key in tuning}


def config(bm, bn, wm, wn, stages, pre_scale=False, transpose_k=False, pin_acc=False):
    return dict(BM=bm, BN=bn, WM=wm, WN=wn, PRE_SCALE=pre_scale,
                TRANSPOSE_K=transpose_k, PIN_ACC=pin_acc, num_warps=wm * wn, num_stages=stages)


def sweep_configs():
    warp_layouts = ((1, 4), (2, 2), (4, 1), (2, 4), (4, 2), (8, 1))
    for bm, bn, (wm, wn), stages, transpose_k, pre_scale in product(
            (64, 128), (32, 64, 128), warp_layouts, (1, 2, 3), (False, True), (False, True)):
        yield config(bm, bn, wm, wn, stages, pre_scale, transpose_k)


def attempt2_configs():
    for bm, bn, wm in ATTEMPT2_TILES:
        tuning = dict(block_m=bm, block_n=bn, mma_warps_m=wm, mma_warps_n=1,
                      num_warps=wm, num_stages=1, cache_modifier="", early_k_prefetch=True)
        yield tuning
        if bn == 64:
            yield {**tuning, "cache_modifier": ".cg"}
        if bm == bn == 64:
            yield {**tuning, "early_k_prefetch": False}


def attempt2_constants(shape, tuning):
    return dict(**shape, BM=tuning["block_m"], BN=tuning["block_n"],
                WM=tuning["mma_warps_m"], WN=tuning["mma_warps_n"], STAGES=tuning["num_stages"],
                CACHE=tuning["cache_modifier"], EARLY_K=tuning["early_k_prefetch"],
                USE_EXP2=tuning.get("use_exp2", True),
                REVERSE_K=shape["CAUSAL"] and shape["LC"] == 0 and shape["LI"] <= 128
                and shape["HQ"] != shape["HK"],
                DOUBLE_BUFFER=tuning.get("double_buffer", False),
                HOIST_ACC_SCALE=tuning.get("hoist_acc_scale", False),
                task=None, writer=True)


def inputs_for(shape):
    import torch

    lq, lc, li, hq, hk, d, _ = shape.values()
    def tensor(length, heads):
        return torch.randn((length, heads, d), device="cuda", dtype=torch.bfloat16)

    return tensor(lq, hq), tensor(max(lc, 1), hk), tensor(max(lc, 1), hk), tensor(li, hk), tensor(li, hk)


def reference(shape, inputs):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(False)
    q, ck, cv, ik, iv = inputs
    repeat = shape["HQ"] // shape["HK"]
    k = torch.cat((ck[:shape["LC"]], ik)).transpose(0, 1).repeat_interleave(repeat, dim=0)
    v = torch.cat((cv[:shape["LC"]], iv)).transpose(0, 1).repeat_interleave(repeat, dim=0)
    with sdpa_kernel(SDPBackend.MATH):
        ref = torch.nn.functional.scaled_dot_product_attention(
            q.transpose(0, 1), k, v, is_causal=shape["CAUSAL"])
    return ref.transpose(0, 1)


def check_numerics(out, ref):
    import torch

    torch.testing.assert_close(out, ref, rtol=0.04, atol=0.008)
    assert torch.isfinite(out).all().item(), "non-finite output"
    relative_rmse = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
    assert relative_rmse <= 5e-3, relative_rmse
    return relative_rmse


def check_resources(kernel, *, attempt2=False):
    from offline_probe import instruction_counts

    ptx = kernel.asm["ptx"]
    resources = dict(shared=kernel.metadata.shared, spills=kernel.n_spills,
                     convert_layout=kernel.asm["ttgir"].count("ttg.convert_layout"),
                     bf16_mma=BF16_MMA in ptx, registers=kernel.n_regs)
    assert resources["spills"] == resources["convert_layout"] == 0, resources
    assert resources["shared"] <= 101376 and resources["bf16_mma"], resources
    if attempt2:
        resources.update(global_scratch_size=kernel.metadata.global_scratch_size,
                         **instruction_counts(ptx))
        check_attempt2_instructions(resources)
    return resources


def check_attempt2_instructions(resources):
    assert resources["global_scratch_size"] == 0, resources
    assert all(resources[key] > 0 for key in ("cp_async_cg", "stmatrix", "ldmatrix", "fma_rn_f32")), resources


def cold_spans(launches, evict):
    import torch

    pairs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
             for _ in launches]
    for start, end in pairs:
        start.record()
        end.record()
    torch.cuda.synchronize()
    for (start, end), launch in zip(pairs, launches, strict=True):
        evict.zero_()
        start.record()
        launch()
        end.record()
    pairs[-1][1].synchronize()
    return math.fsum(start.elapsed_time(end) for start, end in pairs)


def run_legacy_sweep(name):
    import torch
    from offline_probe import require_sm120

    require_sm120()
    shape = SHAPES[name]
    inputs = inputs_for(shape)
    out = torch.empty_like(inputs[0])
    ref = reference(shape, inputs)
    evict = torch.empty(256 << 20, dtype=torch.uint8, device="cuda")
    for tuning in sweep_configs():
        grid = (triton.cdiv(shape["LQ"], tuning["BM"]) * shape["HQ"],)
        def launch():
            return flash[grid](*inputs, out, **shape, **tuning)

        report = dict(case=name, config=tuning, runs=[])
        try:
            kernel = flash.warmup(*inputs, out, grid=grid, **shape, **tuning)
            kernel._init_handles()
            report["resources"] = check_resources(kernel)
            launch()
            report["relative_rmse"] = check_numerics(out, ref)
            for _ in range(2):
                report["runs"].append(cold_spans([launch] * 4, evict) / 4)
        except Exception as error:
            report["error"] = str(error)
        finally:
            print(json.dumps(report), flush=True)


def run_partition_q():
    import torch
    from offline_probe import require_sm120

    require_sm120()
    torch.manual_seed(0)
    workload = {}
    for name in ("dit", "cond", "text"):
        shape = SHAPES[name]
        inputs = inputs_for(shape)
        workload[name] = (shape, inputs, torch.empty_like(inputs[0]), reference(shape, inputs))
    evict = torch.empty(256 << 20, dtype=torch.uint8, device="cuda")
    configs = [config(64, 32, 1, 4, 1)]
    for bm, bn, wm, stage_count in ((64, 64, 4, 3), (64, 32, 4, 2), (128, 64, 8, 2)):
        configs.extend(config(bm, bn, wm, 1, stages, pin_acc=True)
                       for stages in range(1, stage_count + 1))
    for tuning in configs:
        report = dict(config=tuning, cases={}, runs=[])
        try:
            for name, (shape, inputs, out, ref) in workload.items():
                grid = (triton.cdiv(shape["LQ"], tuning["BM"]) * shape["HQ"],)
                kernel = flash[grid](*inputs, out, **shape, **tuning)
                report["cases"][name] = dict(resources=check_resources(kernel),
                                             relative_rmse=check_numerics(out, ref))
            shape, inputs, out, _ = workload["dit"]
            grid = (triton.cdiv(shape["LQ"], tuning["BM"]) * shape["HQ"],)

            def launch():
                flash[grid](*inputs, out, **shape, **tuning)

            for _ in range(2):
                report["runs"].append(cold_spans([launch] * 32, evict))
        except Exception as error:
            report["error"] = f"{name}: {error}"
        print(json.dumps(report), flush=True)


BOUNDARY = (
    "One denoise step, 32 pairs of prefix+image K/V concatenations and cuDNN SDPA. "
    "CUDA events with a 256 MiB L2 eviction before each timed span, excluded from latency."
)


def attention_module(shape):
    from flagmega import ir

    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    width, hk = shape["D"], shape["HK"]

    def tensor(tokens, heads):
        return ir.tensor_type("bfloat16", (tokens, heads, width))

    q = builder.var("query", tensor(shape["LQ"], shape["HQ"]), id="query")
    k = builder.var("key", tensor(shape["LI"], hk), id="key")
    v = builder.var("value", k.type, id="value")
    inputs = (q, k, v)
    if shape["LC"]:
        pk = builder.var("prefix_key", tensor(shape["LC"], hk), id="prefix_key")
        pv = builder.var("prefix_value", pk.type, id="prefix_value")
        inputs += (pk, pv)
        combined = tensor(shape["LC"] + shape["LI"], hk)
        k = builder.call("tensors.concat", (pk, k), combined, attrs={"axis": 0})
        v = builder.call("tensors.concat", (pv, v), combined, attrs={"axis": 0})
    out = builder.call("nn.sequence_attention", (q, k, v), q.type, attrs={"causal": shape["CAUSAL"]},
                       metadata={"execution_mesh": 1, "kernel_program_kind": "ordinary"})
    builder.function("main", inputs, (out,))
    return builder.build(entry="main")


def flagmega_cli(*args):
    argv = [sys.executable, "-m", "flagmega", *map(str, args), "--json"]
    print(shlex.join(argv), flush=True)
    process = subprocess.run(argv, capture_output=True, text=True)
    print(process.stdout, end="", flush=True)
    if process.stderr:
        print(process.stderr, end="", file=sys.stderr, flush=True)
    if process.returncode == 30:
        raise SystemExit(30)
    process.check_returncode()
    result = json.loads(process.stdout)
    assert result["ok"], result
    return result


def compile_attention(name, shape, root):
    from flagmega import ir

    source = ir.emit_module(attention_module(shape), root / f"{name}.py")
    artifact = root / name
    flagmega_cli("verify", source, "--expect-stage", "imported", "--expect-dialect", "high_level")
    flagmega_cli("compile", "--input", source, "--target", "nvidia-sm120", "--codegen-backend", "triton",
                 "--emit-executable", "--output", artifact, "--dump-stages", "none")
    final = artifact / "ir/final.py"
    flagmega_cli("verify", final, "--expect-stage", "bufferized_tir", "--expect-dialect", "bufferized_tir")
    manifest = flagmega_cli("artifact", "verify", artifact)["artifact"]
    assert manifest["target"] == "nvidia-sm120" and manifest["status"] == "executable"
    assert len(manifest["codegen"]["kernels"]) == 1, "Expected one attention launch after concat fusion"
    module = ir.load_module(final)
    definition, = module.kernel_definitions
    selection = definition.dispatch.microkernel
    variant = "sm120_flash" if name in FLASH_SHAPES else "sm120_chunked"
    assert selection.implementation == f"tir.sequence_attention.{variant}", selection
    parameters = {}
    if name in FLASH_SHAPES:
        assert set(("block_m", "block_n", "mma_warps_m", "mma_warps_n", "num_warps",
                    "num_stages", "use_exp2")) <= selection.parameters.keys()
        parameters = {key: selection.parameters.get(key, default) for key, default in DEFAULT_CONFIG.items()}
        if "maxnreg" in selection.parameters:
            parameters["maxnreg"] = selection.parameters["maxnreg"]
        assert parameters == EXPECTED_CONFIGS[name], (name, parameters)
        grid = triton.cdiv(shape["LQ"], parameters["block_m"]) * shape["HQ"]
        kernel, = manifest["codegen"]["kernels"]
        assert kernel["grid"] == [grid, 1, 1]
        assert kernel["num_warps"] == parameters["num_warps"]
    return artifact, parameters, manifest["codegen"]


def rendered_entry(artifact, codegen):
    namespace = runpy.run_path(str(artifact / codegen["source"]))
    kernel, = codegen["kernels"]
    return namespace[kernel["symbol"]]


def rendered_attention(entry):
    # Each generated program encloses its call and the tunable attention helper.
    call, = (value for name, value in entry.get_capture_scope().items()
             if name.startswith("_flagmega_main_call_"))
    return call.get_capture_scope()["_sm120_flash" + call.__name__]


def double_buffer_loop(ptx):
    lines = ptx.splitlines()
    labels = {line.split(":", 1)[0]: index for index, line in enumerate(lines)
              if line.startswith("$L__BB")}
    branch = re.compile(r"\bbra(?:\.uni)?\s+(\$L__BB\w+);")
    backedges = [(labels[match[1]], index) for index, line in enumerate(lines)
                 if (match := branch.search(line)) and labels[match[1]] < index]
    start, stop = max(backedges, key=lambda edge: edge[1] - edge[0])
    loop = lines[start:stop]
    code = "\n".join(loop)
    wait = r"cp\.async\.wait_group\s+(\d+);"
    # Accumulator scaling uses register operands. The other mul.f32 instructions here
    # multiply the softmax maximum by an immediate.
    reg_mul = r"\bmul\.f32\s+%\w+,\s*%\w+,\s*%\w+;"
    fragments = re.split(wait, code)
    return dict(barriers=code.count("bar.sync"), branches=sum(bool(branch.search(line)) for line in loop),
                wait_groups=list(map(int, fragments[1::2])),
                acc_muls_before_waits=[len(re.findall(reg_mul, block)) for block in fragments[:-1:2]])


def offline_attention(fn, signature, constants, tuning, directory):
    from offline_probe import compile_with_ptxas_log, instruction_counts, passes
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    attrs = {(index,): [["tt.divisibility", 16]]
             for index, name in enumerate(fn.arg_names) if name in signature}
    src = ASTSource(fn, {**signature, **dict.fromkeys(constants, "constexpr")}, constants, attrs=attrs)
    kernel, log = compile_with_ptxas_log(
        lambda: triton.compile(src, target=GPUTarget("cuda", 120, 64), options=compile_options(tuning))
    )
    ptx = kernel.asm["ptx"]
    ttgir = kernel.asm["ttgir"]
    directory.mkdir(exist_ok=True)
    for suffix in ("ttgir", "ptx", "cubin"):
        data = kernel.asm[suffix]
        (directory / f"kernel.{suffix}").write_bytes(data if isinstance(data, bytes) else data.encode())
    (directory / "ptxas.log").write_text(log)
    stats = dict(shared=kernel.metadata.shared, registers=int(re.search(r"Used (\d+) registers", log)[1]),
                 spill_stores=kernel.metadata.ptxas_spill_store_bytes,
                 spill_loads=kernel.metadata.ptxas_spill_load_bytes,
                 convert_layout=ttgir.count("ttg.convert_layout"),
                 global_scratch_size=kernel.metadata.global_scratch_size,
                 bf16_mma=BF16_MMA in ptx, cubin_bytes=len(kernel.asm["cubin"]),
                 bar_sync=ptx.count("bar.sync"), mul_f32=ptx.count("mul.f32"),
                 **instruction_counts(ptx))
    try:
        assert passes(stats) and stats["bf16_mma"], stats
        check_attempt2_instructions(stats)
        if tuning["double_buffer"]:
            loop = stats["steady_state"] = double_buffer_loop(ptx)
            assert loop["barriers"] == 4 and loop["branches"] == 0, loop
            assert loop["wait_groups"] == [2, 2, 2, 2], loop
            acc_muls = tuning["block_m"] * SHAPES["dit"]["D"] // (32 * tuning["num_warps"])
            assert loop["acc_muls_before_waits"] == [0, acc_muls, 0, acc_muls], loop
    except AssertionError:
        return stats, False
    return stats, True


def run_offline():
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "", "Hide CUDA devices for offline compilation"
    job = Path(os.environ["FLAGMEGA_JOB_DIR"]).resolve()
    root = Path(mkdtemp(prefix="offline-artifacts-", dir=job))
    audit = job / "offline-v2"
    audit.mkdir(exist_ok=True)
    failed = []
    with (job / "offline_v2.jsonl").open("w") as log:
        def verify(fn, signature, constants, tuning, label):
            report = dict(case=label, config=tuning, offline_pass=False)
            try:
                report["resources"], report["offline_pass"] = offline_attention(
                    fn, signature, constants, tuning, audit / label)
            except Exception as error:
                report["error"] = str(error)
                traceback.print_exc()
            print(json.dumps(report), flush=True)
            print(json.dumps(report), file=log, flush=True)
            if not report["offline_pass"]:
                failed.append(label)

        for name in FLASH_SHAPES:
            artifact, selected, codegen = compile_attention(name, SHAPES[name], root)
            entry = rendered_entry(artifact, codegen)
            verify(entry, dict.fromkeys(entry.arg_names, "*bf16"), {}, selected, f"artifact-{name}")
            if name == "dit":
                kernel = rendered_attention(entry)
                signature = dict.fromkeys(("Q", "CK", "CV", "IK", "IV", "O"), "*bf16")
                for label, tuning in v2_configs():
                    verify(kernel, signature, attempt2_constants(SHAPES[name], tuning), tuning, label)
    if any(label.startswith("artifact-") for label in failed):
        raise SystemExit(f"Offline SM120 artifact gate failed: {failed}")
    print(json.dumps(dict(offline="pass", target="cuda:120:64", artifacts=str(root),
                          rejected_candidates=failed)), flush=True)


def run_attempt2(name, runs, out_log=None):
    import torch
    from offline_probe import require_sm120

    require_sm120()
    torch.manual_seed(0)
    sweep = out_log is not None
    if sweep:
        out_log.parent.mkdir(parents=True, exist_ok=True)
        out_log.write_text("")
    root = Path(mkdtemp(prefix="sweep-artifacts-", dir=out_log.parent if sweep else None)).resolve()
    artifact, selected, codegen = compile_attention(name, SHAPES[name], root)
    kernel = rendered_attention(rendered_entry(artifact, codegen))
    names = FLASH_SHAPES if sweep else (name,)
    workload = {}
    for case in names:
        shape = SHAPES[case]
        inputs = inputs_for(shape)
        workload[case] = (shape, inputs, torch.empty_like(inputs[0]), reference(shape, inputs))
    evict = torch.empty(256 << 20, dtype=torch.uint8, device="cuda")

    def publish(record):
        line = json.dumps(record, allow_nan=False)
        print(line, flush=True)
        if sweep:
            with out_log.open("a") as stream:
                print(line, file=stream)

    spans = 32 if sweep else 4
    publish(dict(command=shlex.join([sys.executable, *sys.argv]), environment=environment(),
                 artifact=str(artifact), case=name, timed_spans=spans))
    passing = []
    for tuning in attempt2_configs() if sweep else (selected,):
        report = dict(config=tuning, cases={}, runs_ms=[])
        launches = {}
        try:
            for case, (shape, inputs, out, ref) in workload.items():
                grid = (triton.cdiv(shape["LQ"], tuning["block_m"]) * shape["HQ"],)
                launch = partial(kernel[grid], *inputs, out, **attempt2_constants(shape, tuning),
                                 num_warps=tuning["num_warps"], num_stages=tuning["num_stages"])
                compiled = launch()
                report["cases"][case] = {"resources": check_resources(compiled, attempt2=True),
                                         "relative_rmse": check_numerics(out, ref)}
                launches[case] = launch
            case = name
            for _ in range(runs):
                elapsed = cold_spans([launches[name]] * spans, evict)
                assert math.isfinite(elapsed) and elapsed > 0, elapsed
                report["runs_ms"].append(elapsed if sweep else elapsed / spans)
            passing.append((median(report["runs_ms"]), tuning))
        except Exception as error:
            report["error"] = f"{case}: {error}"
        publish(report)
    if not passing:
        raise SystemExit("No Attempt 2 configuration passed the resource and numerical gates")
    if sweep:
        best_ms, best = min(passing, key=lambda value: value[0])
        publish(dict(best_config=best, median_ms=best_ms))


def run_v2_sweep(runs, out_log):
    import torch
    from offline_probe import require_sm120

    require_sm120()
    torch.manual_seed(0)
    job = Path(os.environ["FLAGMEGA_JOB_DIR"]).resolve()
    offline = {record["case"]: record for record in
               map(json.loads, (job / "offline_v2.jsonl").read_text().splitlines())}
    root = Path(mkdtemp(prefix="sweep-v2-artifacts-", dir=job))
    shape = SHAPES["dit"]
    artifact, _, codegen = compile_attention("dit", shape, root)
    kernel = rendered_attention(rendered_entry(artifact, codegen))
    batches = [inputs_for(shape) for _ in range(8)]
    outputs = [torch.empty_like(inputs[0]) for inputs in batches]
    ref = reference(shape, batches[0])
    evict = torch.empty(256 << 20, dtype=torch.uint8, device="cuda")

    with out_log.open("w") as log:
        def publish(report):
            line = json.dumps(report, allow_nan=False)
            print(line, flush=True)
            print(line, file=log, flush=True)

        publish(dict(command=shlex.join([sys.executable, *sys.argv]), environment=environment(),
                     artifact=str(artifact), case="dit", timed_spans=32, boundary=BOUNDARY))
        passing = []
        for label, tuning in v2_configs():
            audit = offline[label]
            assert tuning == audit["config"], audit
            report = dict(candidate=label, config=tuning, offline=audit, runs_ms=[])
            if not audit["offline_pass"]:
                report["status"] = "offline_rejected"
            elif label.startswith("64x128-") and not any(
                    case != "g001-control" and time < 194.8550 for time, case, _ in passing):
                report["status"] = "followup_skipped"
            else:
                try:
                    grid = (triton.cdiv(shape["LQ"], tuning["block_m"]) * shape["HQ"],)
                    launch = partial(kernel[grid], **attempt2_constants(shape, tuning),
                                     **compile_options(tuning))
                    launches = [partial(launch, *inputs, out)
                                for inputs, out in zip(batches, outputs, strict=True)]
                    report["resources"] = check_resources(launches[0](), attempt2=True)
                    report["relative_rmse"] = check_numerics(outputs[0], ref)
                    for run in launches:
                        run()
                    torch.cuda.synchronize()
                    for _ in range(runs):
                        elapsed = cold_spans(launches * 4, evict)
                        assert math.isfinite(elapsed) and elapsed > 0, elapsed
                        report["runs_ms"].append(elapsed)
                    report["status"] = "measured"
                    report["median_ms"] = median(report["runs_ms"])
                    passing.append((report["median_ms"], label, tuning))
                except Exception as error:
                    report.update(status="gpu_rejected", error=str(error))
            publish(report)
        if not passing:
            raise SystemExit("No configuration passed the GPU resource and numerical gates")
        best_ms, label, best = min(passing, key=lambda value: value[0])
        publish(dict(best_candidate=label, best_config=best, median_ms=best_ms))


def attention_arguments(shape, inputs):
    q, pk, pv, k, v = inputs
    return (q, k, v, pk, pv) if shape["LC"] else (q, k, v)


def environment():
    import torch

    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0]
    smi = ["nvidia-smi", f"--id={gpu or '0'}", "--query-gpu=name,driver_version", "--format=csv,noheader"]
    name, driver = subprocess.check_output(smi, text=True).strip().split(", ", 1)
    git = ["git", "-C", str(Path(triton.__file__).resolve().parent)]
    revision = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    dirty = bool(subprocess.check_output([*git, "status", "--porcelain"], text=True))
    return dict(gpu=name, driver=driver, torch=torch.__version__, cuda=torch.version.cuda,
                triton=triton.__version__, flagtree=revision, flagtree_dirty=dirty,
                target="nvidia-sm120", cuda_visible_devices=gpu, l2_flush_bytes=256 << 20)


def run_flagmega(runs, out_json):
    import torch
    from flagmega.runtime import load
    from offline_probe import require_sm120

    require_sm120()
    torch.manual_seed(0)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    root = Path(mkdtemp(prefix="attention-artifacts-", dir=out_json.parent)).resolve()
    artifacts = {name: compile_attention(name, shape, root) for name, shape in SHAPES.items()}

    numerics, resources = {}, {}
    for name, shape in SHAPES.items():
        artifact, _, _ = artifacts[name]
        runtime = load(artifact, device="cuda:0")
        inputs = inputs_for(shape)
        out = torch.empty_like(inputs[0])
        args = attention_arguments(shape, inputs)
        runtime.prepare(*args, output=out)
        if name in FLASH_SHAPES:
            prepared, = runtime._prepared
            resources[name] = check_resources(prepared.compiled_kernel, attempt2=True)
        runtime.run_into(out, *args)
        numerics[name] = check_numerics(out, reference(shape, inputs))
        print(json.dumps(dict(case=name, relative_rmse=numerics[name],
                              resources=resources.get(name))), flush=True)
        if name == "dit":
            dit = runtime
    timings = []
    shape = SHAPES["dit"]
    evict = torch.empty(256 << 20, dtype=torch.uint8, device="cuda")
    launches = []
    for _ in range(8):
        inputs = inputs_for(shape)
        args = attention_arguments(shape, inputs)
        launch = partial(dit.run_into, torch.empty_like(inputs[0]), *args)
        launch()
        launches.append(launch)
    torch.cuda.synchronize()
    for _ in range(runs):
        elapsed = cold_spans(launches * 4, evict)
        assert math.isfinite(elapsed) and elapsed > 0, elapsed
        timings.append(elapsed)
        print(json.dumps(dict(run=len(timings), milliseconds=elapsed)), flush=True)

    out_json.write_text(json.dumps(dict(
        command=shlex.join([sys.executable, *sys.argv]), runs=timings, unit="ms", boundary=BOUNDARY,
        software="flagmega-sm120-triton-tle", environment=environment(),
        artifacts={name: str(artifact) for name, (artifact, _, _) in artifacts.items()},
        parameters=artifacts["dit"][1], numerics=numerics, kernel_resources=resources,
    ), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true", help="Audit v2 candidates and selected SM120 artifacts on CPU")
    mode.add_argument("--sweep-attempt2", action="store_true", help="Time passing Attempt 2 tiles across 32 cold DiT spans")
    mode.add_argument("--sweep-v2", action="store_true", help="Time offline-passing v2 candidates across 32 cold DiT spans")
    mode.add_argument("--mode", choices=("standalone", "sweep", "partition-q", "flagmega-denoise-step"))
    parser.add_argument("--shape", choices=FLASH_SHAPES, default="dit")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--out-json", "--output", type=Path)
    parser.add_argument("--out-log", type=Path, help="Write sweep results as JSON lines")
    args = parser.parse_args()
    if args.runs < 2:
        parser.error("at least two runs are required")
    if args.offline:
        run_offline()
    elif args.sweep_v2:
        if args.out_log is None:
            parser.error("--sweep-v2 requires --out-log")
        run_v2_sweep(args.runs, args.out_log)
    elif args.sweep_attempt2:
        if args.out_log is None:
            parser.error("--sweep-attempt2 requires --out-log")
        run_attempt2("dit", args.runs, args.out_log)
    elif args.mode == "flagmega-denoise-step" or (args.mode is None and args.out_json is not None):
        if args.out_json is None:
            parser.error("flagmega-denoise-step requires --out-json")
        run_flagmega(args.runs, args.out_json)
    elif args.mode == "partition-q":
        run_partition_q()
    elif args.mode == "sweep":
        run_legacy_sweep(args.shape)
    else:
        run_attempt2(args.shape, args.runs)
