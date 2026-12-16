# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import triton
import triton.language as tl
import triton.experimental.tle.language as tle


@triton.jit
def nvfp4_dot_scaled_matmul(A, AS, AG, B, BS, BG, O,
                           M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                           BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                           WM: tl.constexpr, WN: tl.constexpr, STAGES: tl.constexpr,
                           GROUP_M: tl.constexpr, SWIZZLED: tl.constexpr,
                           EVEN_M: tl.constexpr, EVEN_N: tl.constexpr,
                           ACTIVATION_SCALE_IS_MULTIPLIER: tl.constexpr = False, TASK=None):
    pid = tl.program_id(0) if TASK is None else TASK
    tiles_m: tl.constexpr = (M + BM - 1) // BM
    tiles_n: tl.constexpr = (N + BN - 1) // BN
    first_m = (pid // (GROUP_M * tiles_n)) * GROUP_M
    if tiles_m % GROUP_M:
        group_m = tl.minimum(tiles_m - first_m, GROUP_M)
    else:
        group_m = GROUP_M
    inner = pid % (GROUP_M * tiles_n)
    pid_m = first_m + inner % group_m
    pid_n = inner // group_m
    m = pid_m * BM + tl.arange(0, BM)
    n = pid_n * BN + tl.arange(0, BN)
    k = tl.arange(0, BK // 2)
    g = tl.arange(0, BK // 16)
    narrow_tile: tl.constexpr = BM <= 64 and BN <= 64
    acc = tl.zeros((BM, BN), tl.float32)
    for i in tl.range(0, tl.cdiv(K, BK), num_stages=STAGES):
        kk = i * (BK // 2) + k
        mask_a = tl.full((BM, 1), True, tl.int1) if EVEN_M else m[:, None] < M
        mask_b = tl.full((BN, 1), True, tl.int1) if EVEN_N else n[:, None] < N
        if K % BK:
            valid_k = kk < K // 2
        else:
            valid_k = tl.full((BK // 2,), True, tl.int1)
        a = tl.load(A + m[:, None] * (K // 2) + kk[None, :], mask_a & valid_k[None, :], 0)
        b = tl.load(B + n[None, :] * (K // 2) + kk[:, None], mask_b.T & valid_k[:, None], 0)
        if narrow_tile:
            # Narrow tiles can rematerialize the scale broadcasts from
            # per-group vectors without extending a wide tile's live ranges.
            sa = tl.full((BM, BK // 16), 0, tl.uint8)
            sb = tl.full((BN, BK // 16), 0, tl.uint8)
            for j in tl.static_range(BK // 16):
                gg = i * (BK // 16) + j
                ascale = tl.load(AS + m * (K // 16) + gg, (m < M) & (gg < K // 16), 0)
                if SWIZZLED:
                    offset = ((n // 128) * (K // 64) + gg // 4) * 512
                    offset += (n % 32) * 16 + (n % 128 // 32) * 4 + gg % 4
                else:
                    offset = n * (K // 16) + gg
                bscale = tl.load(BS + offset, (n < N) & (gg < K // 16), 0)
                sa = tl.where(g[None, :] == j, ascale[:, None], sa)
                sb = tl.where(g[None, :] == j, bscale[:, None], sb)
        else:
            gg = i * (BK // 16) + g
            valid_g = gg < K // 16 if K % BK else tl.full((BK // 16,), True, tl.int1)
            sa = tl.load(AS + m[:, None] * (K // 16) + gg[None, :],
                         mask_a & valid_g[None, :], 0)
            if SWIZZLED:
                offset = ((n[:, None] // 128) * (K // 64) + gg[None, :] // 4) * 512
                offset += (n[:, None] % 32) * 16 + (n[:, None] % 128 // 32) * 4 + gg[None, :] % 4
            else:
                offset = n[:, None] * (K // 16) + gg[None, :]
            sb = tl.load(BS + offset, mask_b & valid_g[None, :], 0)
        sa = sa.to(tl.float8e4nv, bitcast=True)
        sb = sb.to(tl.float8e4nv, bitcast=True)
        acc = tl.dot_scaled(a, sa, "e2m1", b, sb, "e2m1", acc)

    layout: tl.constexpr = tle.gpu.MmaEncoding([2, 0], [WM, WN], [16, 8])
    if ACTIVATION_SCALE_IS_MULTIPLIER:
        alpha = tl.div_rn(tl.load(BG), tl.load(AG))
    else:
        alpha = tl.load(AG) * tl.load(BG)
    result = acc * alpha
    if narrow_tile:
        output = tle.gpu.set_layout(O + m[:, None] * N + n[None, :], layout)
        tl.store(output, result, (m[:, None] < M) & (n[None, :] < N))
    else:
        mo = pid_m * BM + tle.gpu.set_layout(tl.arange(0, BM), tle.gpu.SlicedEncoding(1, layout))
        no = pid_n * BN + tle.gpu.set_layout(tl.arange(0, BN), tle.gpu.SlicedEncoding(0, layout))
        tl.store(O + mo[:, None] * N + no[None, :], result, (mo[:, None] < M) & (no[None, :] < N))
