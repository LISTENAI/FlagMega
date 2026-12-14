# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120 BF16 frame convolution with contiguous HWIO weights."""

import triton
import triton.experimental.tle.language as tle
import triton.language as tl


@triton.jit
def implicit_gemm_conv(
    X, W, B, R, O, task, writer, H: tl.constexpr, WIDTH: tl.constexpr,
    C: tl.constexpr, N: tl.constexpr, KH: tl.constexpr, KW: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, STAGES: tl.constexpr,
    GROUP_M: tl.constexpr, WM: tl.constexpr, WN: tl.constexpr, RESIDUAL: tl.constexpr,
):
    task = task.to(tl.int32)
    M: tl.constexpr = H * WIDTH
    MT: tl.constexpr = triton.cdiv(M, BM)
    NT: tl.constexpr = triton.cdiv(N, BN)
    K: tl.constexpr = KH * KW * C
    group = task // (GROUP_M * NT)
    first_m = group * GROUP_M
    if MT % GROUP_M:
        group_m = tl.minimum(MT - first_m, GROUP_M)
    else:
        group_m = GROUP_M
    within = task % (GROUP_M * NT)
    mi = first_m + within % group_m
    ni = within // group_m
    m = mi * BM + tl.arange(0, BM)
    n = ni * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    y = m // WIDTH
    x = m % WIDTH
    acc = tl.full((BM, BN), 0., tl.float32)
    for block in tl.range(triton.cdiv(K, BK), num_stages=STAGES, loop_unroll_factor=1):
        r = block * BK + k
        if KH == 1 and KW == 1:
            a = tl.load(X + m[:, None] * C + r[None, :],
                        (m[:, None] < M) & (r[None, :] < C), 0.)
        elif C % BK == 0:
            tap = block // (C // BK)
            c = block % (C // BK) * BK + k
            sy = y + tap // KW - KH // 2
            sx = x + tap % KW - KW // 2
            valid = (m < M) & (sy >= 0) & (sy < H) & (sx >= 0) & (sx < WIDTH)
            a = tl.load(X + ((sy * WIDTH + sx) * C)[:, None] + c[None, :], valid[:, None], 0.)
        else:
            tap = r // C
            sy = y[:, None] + tap[None, :] // KW - KH // 2
            sx = x[:, None] + tap[None, :] % KW - KW // 2
            valid = ((m[:, None] < M) & (sy >= 0) & (sy < H) & (sx >= 0) & (sx < WIDTH)
                     & (r[None, :] < K))
            a = tl.load(X + (sy * WIDTH + sx) * C + (r % C)[None, :], valid, 0.)
        b = tl.load(W + r[:, None] * N + n[None, :], (n[None, :] < N) & (r[:, None] < K), 0.)
        acc = tl.dot(a, b, acc)
    layout: tl.constexpr = tle.gpu.MmaEncoding([2, 0], [WM, WN], [16, 8])
    mo = mi * BM + tle.gpu.set_layout(tl.arange(0, BM), tle.gpu.SlicedEncoding(1, layout))
    no = ni * BN + tle.gpu.set_layout(tl.arange(0, BN), tle.gpu.SlicedEncoding(0, layout))
    bias = tl.load(B + no, no < N, 0.).to(tl.float32)
    value = acc + bias[None, :]
    offset = mo[:, None] * N + no[None, :]
    valid = (mo[:, None] < M) & (no[None, :] < N) & writer
    if RESIDUAL:
        skip = tl.load(R + offset, valid, 0.).to(tl.float32)
        value = value.to(tl.bfloat16).to(tl.float32) + skip
    tl.store(O + offset, value, valid)
