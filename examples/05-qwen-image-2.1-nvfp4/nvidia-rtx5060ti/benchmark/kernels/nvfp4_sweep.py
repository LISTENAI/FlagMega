# SPDX-License-Identifier: Apache-2.0
"""Offline compile and GPU measurement of the same SM120 specializations."""

from itertools import product
from pathlib import Path
import json
import os

import triton

from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.nvfp4_amax_partials import nvfp4_amax_partials
from flagmega.codegen.triton.microkernels.matmul.platforms.nvidia.sm120.dense_projection import dense_projection_sm120
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.nvfp4_dot_scaled_matmul import nvfp4_dot_scaled_matmul
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.nvfp4_quantize_activation import nvfp4_quantize_activation
from flagmega.codegen.triton.families.platforms.nvidia.sm120.projection import mma_warps
from flagmega.dialects.quantized.nvfp4.ops.ops import AMAX_TILE, decode_operands, quantize_activation

GEMM_MMA = "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3"
DENSE_MMA = "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"
QUANT_PTX = ("cvt.rn.satfinite.e2m1x2.f32", "cvt.rn.satfinite.e4m3x2.f32")
AMAX_SIG = dict(X="*bf16", A="*fp32")
QUANT_SIG = dict(X="*bf16", A="*fp32", Q="*u8", S="*u8", G="*fp32")
GEMM_SIG = dict(A="*u8", AS="*u8", AG="*fp32", B="*u8", BS="*u8", BG="*fp32", O="*bf16")
DENSE_SIG = dict(X="*bf16", W="*bf16", O="*bf16")

TILES = ((64, 64, 128), (128, 64, 128), (128, 128, 128), (128, 256, 128), (128, 128, 256))
LARGE = ((4096, 4096, 4096), (4096, 24576, 4096), (4096, 4096, 12288))
SHAPES = (*LARGE, *((m, n, k) for m in (90, 104)
                    for n, k in ((1024, 4096), (4096, 4096), (12288, 4096), (4096, 12288))))
# Imported DiT and conditioning projections plus alternate image and modulation widths.
DENSE_SHAPES = (
    (4096, 4096, 64), (1, 4096, 256), (1, 4096, 4096), (1, 16384, 4096),
    (4096, 64, 4096), (90, 4096, 4096), (1, 24576, 4096), (1, 8192, 4096),
    (4096, 256, 4096), (1, 24576, 256),
)


def gemm_constants(m, n, k, bm, bn, bk, warps, stages, group_m, swizzled, even_m=None, even_n=None):
    wm, wn = mma_warps(bm, bn, warps)
    return dict(M=m, N=n, K=k, BM=bm, BN=bn, BK=bk, WM=wm, WN=wn, STAGES=stages,
                GROUP_M=group_m, SWIZZLED=swizzled,
                EVEN_M=m % bm == 0 if even_m is None else even_m,
                EVEN_N=n % bn == 0 if even_n is None else even_n)


def gemm_configs():
    for (bm, bn, bk), warps, stages, group_m, swizzled in product(
        TILES, (4, 8), (1, 2, 3, 4), (1, 4, 8), (False, True)
    ):
        yield bm, bn, bk, warps, stages, group_m, swizzled


def quant_configs():
    return product((128, 256), (16, 32, 64, 128), (4, 8))


def _offline_cases():
    for m, k in ((4096, 4096), (4096, 12288), (90, 4096), (104, 12288)):
        for p in (128, 256):
            yield "amax", dict(SIZE=m*k, P=p, TILE=AMAX_TILE), 4, 1, f"amax-{m}-{k}-{p}"
        for p, bg, warps in quant_configs():
            yield ("quant", dict(GROUPS=m*k//16, P=p, BG=bg, WARPS=warps), warps, 1,
                   f"quant-{m}-{k}-{p}-{bg}-{warps}")
    for even_m, even_n in product((False, True), repeat=2):
        m, n = (4096 if even_m else 90), (4096 if even_n else 4097)
        for bm, bn, bk, warps, stages, group_m, swizzled in gemm_configs():
            values = gemm_constants(m, n, 4096, bm, bn, bk, warps, stages, group_m, swizzled)
            yield ("gemm", values, warps, stages,
                   f"gemm-{m}-{n}-{bm}-{bn}-{bk}-{warps}-{stages}-{group_m}-{int(swizzled)}")
    for m, n, k in DENSE_SHAPES:
        bm, bn, bk = (16 if m <= 16 else 32), 64, 32
        wm, wn = mma_warps(bm, bn, 4)
        yield "dense", dict(M=m, N=n, K=k, BM=bm, BN=bn, BK=bk, WM=wm, WN=wn), 4, 1, f"dense-{m}-{n}-{k}"


def _compile(job):
    from offline_probe import compile_case, passes

    kind, constants, warps, stages, label = job
    fn, signature, instructions = {
        "amax": (nvfp4_amax_partials, AMAX_SIG, ()),
        "quant": (nvfp4_quantize_activation, QUANT_SIG, QUANT_PTX),
        "gemm": (nvfp4_dot_scaled_matmul, GEMM_SIG, (GEMM_MMA,)),
        "dense": (dense_projection_sm120, DENSE_SIG, (DENSE_MMA,)),
    }[kind]
    try:
        row = compile_case(fn, signature, {**constants, "TASK": None}, warps, stages, label, verbose=False)
        row["ok"] = (passes(row) and all(inst in row["mma"] + row["quant"] for inst in instructions)
                     and (kind != "quant" or row["vector_load"]))
    except Exception as error:
        row = dict(case=label, constants=constants, warps=warps, stages=stages, error=str(error), ok=False)
    return {"kind": kind, **row}


def run_offline(output, workers):
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(_compile, _offline_cases(), chunksize=4))
    output.write_text(json.dumps(rows, indent=2) + "\n")
    for kind in ("amax", "quant", "gemm", "dense"):
        cases = [row for row in rows if row["kind"] == kind]
        print(f"{kind}: {sum(row['ok'] for row in cases)}/{len(cases)} passed")
    if any(not row["ok"] for row in rows if row["kind"] != "gemm"):
        raise RuntimeError(f"Offline quantizer or BF16 gate failed. See {output}")
    for even_m, even_n in product((False, True), repeat=2):
        if not any(row["ok"] and row["constants"]["EVEN_M"] == even_m and row["constants"]["EVEN_N"] == even_n
                   for row in rows if row["kind"] == "gemm"):
            raise RuntimeError(f"No passing GEMM for masking mode {(even_m, even_n)}. See {output}")


def check_amax(x, partials):
    import torch

    torch.testing.assert_close(partials.amax(), x.float().abs().amax(), rtol=1e-6, atol=1e-7)


def check_quant(x, q, s, g, *, store_multiplier=False):
    import torch

    expected = quantize_activation(x, x.float().abs().amax(), store_multiplier=store_multiplier)
    torch.testing.assert_close(g, expected[2], rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(s, expected[1], rtol=0, atol=0)
    torch.testing.assert_close(q & 0x77, expected[0] & 0x77, rtol=0, atol=0)
    # Both zero signs have identical E2M1 values.
    sign_mask = ((q & 7 != 0).to(torch.uint8) << 3) | ((q & 0x70 != 0).to(torch.uint8) << 7)
    torch.testing.assert_close(q & sign_mask, expected[0] & sign_mask, rtol=0, atol=0)


def check_output(out, ref):
    import torch

    assert bool(torch.isfinite(out).all())
    error = float((out.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-20))
    assert error < 5e-3, error
    torch.testing.assert_close(out, ref, rtol=0.025, atol=0.05)
    return error


def loaded_resources(kernel, instructions):
    from offline_probe import verify_loaded_kernel

    verify_loaded_kernel(kernel)
    assert all(inst in kernel.asm["ptx"] for inst in instructions)
    return dict(registers=kernel.n_regs, spills=kernel.n_spills, shared=kernel.metadata.shared,
                convert_layout=kernel.asm["ttgir"].count("ttg.convert_layout"),
                num_stages=kernel.metadata.num_stages, maxnreg=kernel.metadata.maxnreg)


def sweep(output, runs, shapes=SHAPES):
    import torch
    from triton.testing import do_bench_cudagraph
    from offline_probe import require_sm120

    require_sm120()
    rows = []

    def trial(kind, config, launch, validate, instructions):
        row = dict(kind=kind, config=config)
        try:
            row.update(validate(launch(), instructions))
        except Exception as error:
            row.update(ok=False, error=str(error))
        else:
            row.update(ok=True, runs_ms=[do_bench_cudagraph(launch, rep=20, return_mode="median")
                                         for _ in range(runs)])
        rows.append(row)

    for m, k in sorted({(m, k) for m, _, k in shapes}):
        x = torch.randn((m, k), dtype=torch.bfloat16, device="cuda")
        q = torch.empty((m, k // 2), dtype=torch.uint8, device="cuda")
        s = torch.empty((m, k // 16), dtype=torch.uint8, device="cuda")
        g = torch.empty((1,), device="cuda")
        for p, bg, warps in quant_configs():
            partial = torch.empty((p,), device="cuda")

            def amax():
                return nvfp4_amax_partials[(p,)](x, partial, m*k, p, AMAX_TILE, num_warps=4, num_stages=1)

            def quantize():
                amax()
                return nvfp4_quantize_activation[(triton.cdiv(m*k//16, bg),)](
                    x, partial, q, s, g, m*k//16, p, bg, warps, num_warps=warps, num_stages=1)

            def validate_quant(kernel, instructions):
                resources = loaded_resources(kernel, (*instructions, "ld.global.v4"))
                resources["amax"] = loaded_resources(amax(), ())
                check_amax(x, partial)
                check_quant(x, q, s, g)
                return resources

            trial("quantize", dict(m=m, k=k, p=p, bg=bg, warps=warps),
                  quantize, validate_quant, QUANT_PTX)

        q, s, g = quantize_activation(x, x.float().abs().amax())
        a = decode_operands(q, s)
        for _, n, _ in (shape for shape in shapes if (shape[0], shape[2]) == (m, k)):
            b = torch.randint(0, 256, (n, k//2), dtype=torch.uint8, device="cuda")
            bs = torch.rand((n, k//16), device="cuda").to(torch.float8_e4m3fn).view(torch.uint8)
            bg = torch.tensor(0.125, device="cuda")
            swizzled_bs = bs.reshape(n//128, 4, 32, k//64, 4).permute(0, 3, 2, 1, 4).contiguous()
            ref = ((a @ decode_operands(b, bs).T) * (g * bg)).bfloat16()
            out = torch.empty_like(ref)
            for bm, bn, bk, warps, stages, group_m, swizzled in gemm_configs():
                constants = gemm_constants(m, n, k, bm, bn, bk, warps, stages, group_m, swizzled)

                def launch():
                    return nvfp4_dot_scaled_matmul[(triton.cdiv(m,bm)*triton.cdiv(n,bn),)](
                        q, s, g, b, swizzled_bs if swizzled else bs, bg, out, **constants,
                        num_warps=warps, num_stages=stages)

                def validate_gemm(kernel, instructions):
                    return dict(loaded_resources(kernel, instructions), relative_rmse=check_output(out, ref))

                trial("gemm", dict(constants, warps=warps), launch, validate_gemm, (GEMM_MMA,))
        output.write_text(json.dumps(rows, indent=2) + "\n")
        print(f"Sweep results through M={m}, K={k} written to {output}", flush=True)
    for m, n, k in shapes:
        if not any(row["ok"] and row["kind"] == "gemm"
                   and tuple(row["config"][d] for d in "MNK") == (m, n, k) for row in rows):
            raise RuntimeError(f"No passing GPU GEMM for {(m, n, k)}")
    for m, k in {(shape[0], shape[2]) for shape in shapes}:
        if not any(row["ok"] and row["kind"] == "quantize"
                   and (row["config"]["m"], row["config"]["k"]) == (m, k) for row in rows):
            raise RuntimeError(f"No passing GPU quantizer for {(m, k)}")
