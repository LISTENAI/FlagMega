# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120 weight-only E2M1 GEMV with row-major E4M3FN scales."""

import triton
import triton.language as tl
from triton.experimental.tle.language import gpu


@triton.jit
def nvfp4_gemv_tile(
    x, weights, scales, y, weight_rows, scale_rows, out_rows, active,
    K: tl.constexpr, TN: tl.constexpr, TK: tl.constexpr, WARPS: tl.constexpr,
    ROWS_PER_WARP: tl.constexpr, VEC: tl.constexpr, X_STRIDE: tl.constexpr,
    GLOBAL_SCALE: tl.constexpr, UNROLL: tl.constexpr = None,
):
    layout: tl.constexpr = gpu.BlockEncoding(
        [1, VEC], [ROWS_PER_WARP, 32 // ROWS_PER_WARP], [WARPS, 1], [1, 0],
    )
    weight_rows = tl.multiple_of(weight_rows.to(tl.int32), 16)
    weights = weights + weight_rows[:, None]
    scale_rows = scale_rows.to(tl.int32)
    pair = tl.arange(0, TK // 2)
    group = tl.arange(0, TK // 16)
    acc = gpu.set_layout(tl.zeros((TN, TK // 2), tl.float32), layout)
    for start in tl.range(0, K, TK, loop_unroll_factor=UNROLL):
        col = start // 2 + pair
        valid = col < K // 2
        addresses = gpu.set_layout(tl.broadcast_to(weights + col[None, :], (TN, TK // 2)), layout)
        mask = gpu.set_layout(active[:, None] & valid[None, :], layout)
        packed = tl.load(addresses, mask, 0, eviction_policy="evict_first")
        halves = tl.inline_asm_elementwise(
            """{
                .reg .b8 p0, p1, p2, p3;
                mov.b32 {p0, p1, p2, p3}, $4;
                cvt.rn.f16x2.e2m1x2 $0, p0;
                cvt.rn.f16x2.e2m1x2 $1, p1;
                cvt.rn.f16x2.e2m1x2 $2, p2;
                cvt.rn.f16x2.e2m1x2 $3, p3;
            }""",
            "=r,=r,=r,=r,r", [packed], tl.uint32, is_pure=True, pack=4,
        )
        low = halves.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
        high = (halves >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
        x0 = tl.load(x + (2 * col) * X_STRIDE, valid, 0).to(tl.float32)
        x1 = tl.load(x + (2 * col + 1) * X_STRIDE, valid, 0).to(tl.float32)
        group_col = start // 16 + group
        scale = tl.load(scales + scale_rows[:, None] + group_col[None, :],
                        active[:, None] & (group_col[None, :] < K // 16), 0,
                        eviction_policy="evict_first")
        scale = scale.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        repeated = tl.reshape(tl.broadcast_to(scale[:, :, None], (TN, TK // 16, 8)), (TN, TK // 2))
        acc = tl.fma(low * x0[None, :] + high * x1[None, :], gpu.set_layout(repeated, layout), acc)
    tl.store(y + out_rows, tl.sum(acc, axis=1) * GLOBAL_SCALE, active)
