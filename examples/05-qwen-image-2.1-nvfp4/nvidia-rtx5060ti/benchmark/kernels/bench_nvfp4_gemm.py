"""NVFP4 block-16 GEMM and dynamic BF16 quantizer."""
import triton
import triton.language as tl
import triton.experimental.tle.language as tle


@triton.jit
def nvfp4_gemm(A, B, AS, BS, O, GLOBAL, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SWIZZLED: tl.constexpr):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK // 2)
    g = tl.arange(0, BK // 16)
    acc = tl.zeros((BM, BN), tl.float32)
    for i in range(K // BK):
        kk = i * (BK // 2) + k
        gg = i * (BK // 16) + g
        a = tl.load(A + m[:, None] * (K // 2) + kk[None, :], m[:, None] < M, 0)
        b = tl.load(B + n[None, :] * (K // 2) + kk[:, None], n[None, :] < N, 0)
        sa = tl.load(AS + m[:, None] * (K // 16) + gg[None, :], m[:, None] < M, 0).to(tl.float8e4nv, bitcast=True)
        if SWIZZLED:
            offset = ((n[:, None] // 128) * (K // 64) + gg[None, :] // 4) * 512
            offset += (n[:, None] % 32) * 16 + (n[:, None] % 128 // 32) * 4 + gg[None, :] % 4
        else:
            offset = n[:, None] * (K // 16) + gg[None, :]
        sb = tl.load(BS + offset, n[:, None] < N, 0).to(tl.float8e4nv, bitcast=True)
        acc = tl.dot_scaled(a, sa, "e2m1", b, sb, "e2m1", acc)
    out_layout: tl.constexpr = tle.gpu.MmaEncoding([2, 0], [2, 2], [16, 8])
    tl.store(tle.gpu.set_layout(O + m[:, None] * N + n[None, :], out_layout), acc * tl.load(GLOBAL), (m[:, None] < M) & (n[None, :] < N))


@triton.jit
def quantize(X, Q, S, GLOBAL, GROUPS: tl.constexpr, BG: tl.constexpr):
    group = tl.program_id(0) * BG + tl.arange(0, BG)
    pair = tl.arange(0, 8)
    offset = group[:, None] * 16 + pair[None, :] * 2
    lo = tl.load(X + offset, group[:, None] < GROUPS, 0).to(tl.float32)
    hi = tl.load(X + offset + 1, group[:, None] < GROUPS, 0).to(tl.float32)
    global_scale = tl.load(GLOBAL)
    scale = tl.max(tl.maximum(tl.abs(lo), tl.abs(hi)), 1) / (6.0 * global_scale)
    # Round block scale to E4M3 before quantizing the FP4 values.
    bits = tl.inline_asm_elementwise(
        "{ .reg .b16 s; cvt.rn.satfinite.e4m3x2.f32 s, $1, $1; cvt.u32.u16 $0, s; }",
        constraints="=r,f", args=[scale], dtype=tl.uint32, is_pure=True, pack=1)
    s = bits.to(tl.uint8).to(tl.float8e4nv, bitcast=True)
    layout: tl.constexpr = tle.gpu.BlockEncoding([1, 1], [16, 2], [1, 4], [0, 1])
    scale_layout: tl.constexpr = tle.gpu.SlicedEncoding(1, layout)
    tl.store(tle.gpu.set_layout(S + group, scale_layout), bits.to(tl.uint8), group < GROUPS)
    denom = s.to(tl.float32) * global_scale
    inv = tl.where(denom > 0, 1.0 / denom, 0.0)
    packed = tl.inline_asm_elementwise(
        "{ .reg .b8 p; cvt.rn.satfinite.e2m1x2.f32 p, $2, $1; mov.b32 $0, {p,p,p,p}; }",
        constraints="=r,f,f", args=[lo * inv[:, None], hi * inv[:, None]],
        dtype=tl.uint32, is_pure=True, pack=1).to(tl.uint8)
    tl.store(Q + offset // 2, packed, group[:, None] < GROUPS)


GEMM_MMA = "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3"
QUANT_PTX = ("cvt.rn.satfinite.e2m1x2.f32", "cvt.rn.satfinite.e4m3x2.f32")


def cases():
    for m in (104, 4096):
        for k in (4096, 12288):
            yield (quantize, dict(X="*bf16", Q="*u8", S="*u8", GLOBAL="*fp32"),
                   dict(GROUPS=m*k//16, BG=16), 4, 1, f"quant-m{m}-k{k}", QUANT_PTX)
            for n in (4096, 12288, 24576):
                for swizzled in (False, True):
                    yield (nvfp4_gemm, dict(A="*u8", B="*u8", AS="*u8", BS="*u8", O="*bf16", GLOBAL="*fp32"),
                           dict(M=m, N=n, K=k, BM=64, BN=64, BK=128, SWIZZLED=swizzled),
                           4, 1, f"gemm-m{m}-n{n}-k{k}-swizzle{int(swizzled)}", (GEMM_MMA,))


def swizzle_scales(scales):
    # [N, G] -> [N//128, G//4, 32, 4, 4] in contiguous storage.
    n, g = scales.shape
    return (scales.reshape(n//128, 4, 32, g//4, 4)
            .permute(0, 3, 2, 1, 4).contiguous())


def decode(packed, scales, global_scale):
    import torch
    lut = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.,
                        -0., -.5, -1., -1.5, -2., -3., -4., -6.], device=packed.device)
    result = torch.empty((*packed.shape[:-1], packed.shape[-1]*2), device=packed.device)
    result[..., 0::2] = lut[(packed & 15).long()]
    result[..., 1::2] = lut[(packed >> 4).long()]
    return (result.reshape(*scales.shape, 16) * scales.view(torch.float8_e4m3fn).float().unsqueeze(-1)
            * global_scale).reshape(result.shape)


def check_quantization(x, q, s, global_scale):
    import torch
    groups = x.float().reshape(*s.shape, 16)
    expected_scale = (groups.abs().amax(-1) / (6 * global_scale)).clamp(max=448).to(torch.float8_e4m3fn)
    torch.testing.assert_close(s.view(torch.float8_e4m3fn).float(), expected_scale.float(), rtol=0, atol=0)
    denom = expected_scale.float().unsqueeze(-1) * global_scale
    normalized = torch.where(denom > 0, groups / denom, 0.)
    actual = decode(q, s, global_scale).reshape(groups.shape)
    actual_normalized = torch.where(denom > 0, actual / denom, 0.)
    # Nearest representable FP4 value, including exact ties and saturation.
    abs_x = normalized.abs()
    nearest = torch.zeros_like(abs_x)
    for boundary, value in zip((.25, .75, 1.25, 1.75, 2.5, 3.5, 5.), (.5, 1., 1.5, 2., 3., 4., 6.)):
        nearest = torch.where(abs_x > boundary, value, nearest)
    torch.testing.assert_close((actual_normalized - normalized).abs(),
                               (nearest - abs_x).abs(), rtol=1e-4, atol=1e-5)


def run_gpu(m, n, k, swizzled):
    import torch
    from offline_probe import benchmark, require_sm120, verify_loaded_kernel
    require_sm120()
    assert m in (104, 4096) and n in (4096, 12288, 24576) and k in (4096, 12288)
    x = torch.randn((m, k), dtype=torch.bfloat16, device="cuda")
    # Tensor scale is computed once, outside the quantizer measurement.
    ag = (x.float().abs().amax() / (448 * 6)).clamp_min(1e-12)
    wg = torch.tensor(0.125, device="cuda")
    g = ag * wg
    q = torch.empty((m, k//2), dtype=torch.uint8, device="cuda")
    s = torch.empty((m, k//16), dtype=torch.uint8, device="cuda")
    b = torch.randint(0, 256, (n, k//2), dtype=torch.uint8, device="cuda")
    bs = torch.rand((n, k//16), device="cuda").to(torch.float8_e4m3fn).view(torch.uint8)
    bs_storage = swizzle_scales(bs) if swizzled else bs
    out = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")

    def quant():
        return quantize[(triton.cdiv(m*k//16, 16),)](x, q, s, ag, m*k//16, 16, num_warps=4, num_stages=1)

    def gemm():
        return nvfp4_gemm[(triton.cdiv(m, 64), triton.cdiv(n, 64))](
            q, b, s, bs_storage, out, g, m, n, k, 64, 64, 128, swizzled, num_warps=4, num_stages=1)

    verify_loaded_kernel(quant())
    check_quantization(x, q, s, ag)
    verify_loaded_kernel(gemm())
    # The native path contracts FP4 values with E4M3 scales and applies tensor scales in FP32.
    ref = (decode(q, s, ag) @ decode(b, bs, wg).T).to(torch.bfloat16)
    torch.testing.assert_close(out, ref, rtol=0.025, atol=0.05)
    print("GPU quantizer and GEMM parity passed", flush=True)
    benchmark(quant, "quantize (tensor scale precomputed)")
    benchmark(gemm, "nvfp4 gemm (packed input/weight)")
    benchmark(lambda: (quant(), gemm()), "quantize + gemm")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    import os
    from pathlib import Path

    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--offline", action="store_true")
    modes.add_argument("--sweep", action="store_true")
    modes.add_argument("--dit-step", action="store_true")
    modes.add_argument("--prepare-dit", action="store_true", help="Compile and audit the DiT artifact on CPU.")
    parser.add_argument("--runs", type=int)
    parser.add_argument("--out-json", type=Path)
    parser.add_argument("--offline-workers", type=int, default=8)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--artifact", type=Path, help="Reuse a verified representative DiT artifact.")
    parser.add_argument("--m", type=int, default=104)
    parser.add_argument("--n", type=int, default=4096)
    parser.add_argument("--k", type=int, default=4096)
    parser.add_argument("--swizzled", action="store_true")
    args = parser.parse_args()
    if args.runs is not None and args.runs <= 0:
        parser.error("--runs must be positive")
    root = Path(os.environ.get("FLAGMEGA_JOB_DIR", "."))
    if args.offline:
        from nvfp4_sweep import run_offline
        os.environ.setdefault("FLAGMEGA_JOB_DIR", str(root.resolve()))
        run_offline(args.out_json or root / "offline-sweep.json", args.offline_workers)
    elif args.sweep:
        from nvfp4_sweep import sweep
        sweep(args.out_json or root / "sweep.json", args.runs or 2)
    elif args.dit_step or args.prepare_dit:
        from dit_nvfp4_step import CHECKPOINT, build_artifact, measure
        checkpoint = args.checkpoint or CHECKPOINT
        if args.prepare_dit:
            os.environ.setdefault("FLAGMEGA_JOB_DIR", str(root.resolve()))
            build_artifact(root / "dit-projection", checkpoint).audit_offline()
        else:
            measure(root / "dit-projection", checkpoint, args.runs or 3, args.out_json or root / "runs.json",
                    args.artifact)
    else:
        run_gpu(args.m, args.n, args.k, args.swizzled)
