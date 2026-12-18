# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import triton
import triton.experimental.tle.language as tle
import triton.language as tl


@triton.jit
def dense_projection_sm120(X, W, OUTPUT, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                           BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                           WM: tl.constexpr, WN: tl.constexpr, APPLY_SILU: tl.constexpr = False, TASK=None):
    pid = tl.program_id(0) if TASK is None else TASK
    tiles_n: tl.constexpr = (N + BN - 1) // BN
    row = pid // tiles_n * BM
    col = pid % tiles_n * BN
    m = row + tl.arange(0, BM)
    n = col + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    layout: tl.constexpr = tle.gpu.MmaEncoding([2, 0], [WM, WN], [16, 8])
    acc = tl.zeros((BM, BN), tl.float32)
    for start in range(0, K, BK):
        k = start + kk
        a = tl.load(X + m[:, None] * K + k[None, :], (m[:, None] < M) & (k[None, :] < K), 0)
        b = tl.load(W + n[None, :] * K + k[:, None], (n[None, :] < N) & (k[:, None] < K), 0)
        acc = tl.dot(a, b, acc)
    if APPLY_SILU:
        acc = acc.to(tl.bfloat16).to(tl.float32)
        acc = tl.div_rn(acc, 1.0 + tl.exp(-acc))
    # Keep the output address independent of the input operand address trees.
    result_row_offsets = tl.arange(0, BM) * N
    result_col_offsets = tl.arange(0, BN)
    output = tle.gpu.set_layout(OUTPUT + row * N + col + result_row_offsets[:, None] + result_col_offsets[None, :],
                                layout)
    tl.store(output, acc, (m[:, None] < M) & (n[None, :] < N))


@triton.jit
def dense_gemv_sm120(X, W, OUTPUT, N: tl.constexpr, K: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                    APPLY_SILU: tl.constexpr = False, TASK=None):
    pid = tl.program_id(0) if TASK is None else TASK
    # Each warp reduces one feature. Use slices of the same layout for both operands and the result.
    layout: tl.constexpr = tle.gpu.BlockEncoding([1, 8], [1, 32], [4, 1], [1, 0])
    n = pid * BN + tle.gpu.set_layout(tl.arange(0, BN), tle.gpu.SlicedEncoding(1, layout))
    kk = tle.gpu.set_layout(tl.arange(0, BK), tle.gpu.SlicedEncoding(0, layout))
    partial = tle.gpu.set_layout(tl.zeros((BN, BK), tl.float32), layout)
    for start in range(0, K, BK):
        k = start + kk
        x = tl.load(X + k, k < K, 0).to(tl.float32)
        w = tl.load(W + n[:, None] * K + k[None, :], (n[:, None] < N) & (k[None, :] < K), 0).to(tl.float32)
        partial += x[None, :] * w
    acc = tl.sum(partial, 1)
    if APPLY_SILU:
        acc = acc.to(tl.bfloat16).to(tl.float32)
        acc = tl.div_rn(acc, 1.0 + tl.exp(-acc))
    tl.store(OUTPUT + n, acc, n < N)
