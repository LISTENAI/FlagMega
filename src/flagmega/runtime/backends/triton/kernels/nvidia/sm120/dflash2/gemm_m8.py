# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Row-INT8 and BF16 block projections with FP32 accumulation."""

import triton as tr
import triton.language as tl


@tr.jit
def _add_dot_fragment(acc, partial):
    # Round each fragment before accumulating in IEEE FP32. Passing the
    # long-running sum to MMA instead loses small terms on SM120.
    return tl.inline_asm_elementwise(
        "add.rn.f32 $0, $1, $2;", "=f,f,f", [acc, partial], dtype=tl.float32, is_pure=True, pack=1,
    )


@tr.jit
def _wait_for_predecessor():
    tl.inline_asm_elementwise(
        "griddepcontrol.wait; mov.u32 $0, 0;", "=r,~{memory}", [], tl.int32, False, 1,
    )


@tr.jit
def _launch_dependents():
    tl.inline_asm_elementwise(
        "griddepcontrol.launch_dependents; mov.u32 $0, 0;", "=r,~{memory}", [], tl.int32, False, 1,
    )


@tr.jit
def _weight_tile_offset(n, k, K: tl.constexpr):
    return (n // 16) * (16 * K) + (k // 256) * (16 * 256) + (n % 16) * 256 + k % 256


@tr.jit
def gemm_bf16_m8(X, W, Y, Base, Act, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                 BN: tl.constexpr, BK: tl.constexpr, CONV: tl.constexpr = False, PDL: tl.constexpr = False):
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    m = tl.arange(0, 16)
    k = tl.arange(0, BK)
    accum = tl.zeros((BN, 16), tl.float32)
    if PDL:
        _wait_for_predecessor()
    for block in range(K // BK):
        col = block * BK + k
        w = tl.load(W + n[:, None] * K + col[None, :], n[:, None] < N, 0,
                    eviction_policy="evict_last")
        x = tl.load(X + (m[None, :] % 8) * K + col[:, None], (m[None, :] % 8) < M, 0)
        hi = x.to(tl.bfloat16)
        lo = (x - hi.to(tl.float32)).to(tl.bfloat16)
        pair = tl.where(m[None, :] < 8, hi, lo)
        accum = _add_dot_fragment(accum, tl.dot(w, pair))
    hi, lo = tl.split(tl.permute(tl.reshape(accum, (BN, 2, 8)), (2, 0, 1)))
    row = tl.arange(0, 8)
    y = hi + lo
    if PDL:
        _launch_dependents()
    if CONV:
        groups: tl.constexpr = K // 16
        dyn_offset = n % 4 * groups + n // 4
        tl.store(Y + row[:, None] * N + dyn_offset[None, :], y, row[:, None] < M)
        tap0, tap1 = tl.split(tl.reshape(y, (8, BN // 4, 2, 2)))
        cur, unused0 = tl.split(tap0)
        past, unused1 = tl.split(tap1)
        group = tl.program_id(0) * (BN // 4) + tl.arange(0, BN // 4)
        channel = group[:, None] * 16 + tl.arange(0, 16)[None, :]
        a = tl.load(Base + channel).to(tl.float32) + cur[:, :, None]
        b = tl.load(Base + K + channel).to(tl.float32) + past[:, :, None]
        x = tl.load(X + row[:, None, None] * K + channel[None, :, :])
        prev = tl.load(X + (row[:, None, None] - 1) * K + channel[None, :, :], row[:, None, None] > 0, 0)
        tl.store(Act + row[:, None, None] * K + channel[None, :, :], a * x + b * prev)
    else:
        tl.store(Y + row[:, None] * N + n[None, :], y, (row[:, None] < M) & (n[None, :] < N))


@tr.jit
def gemm_mma(X, W, WS, Y, M, N: tl.constexpr, K: tl.constexpr,
             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
             GROUP: tl.constexpr = 0, WIDE_X: tl.constexpr = False, PACKED: tl.constexpr = False):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for start in range(K // BK):
        col = start * BK + k
        x = tl.load(X + m[:, None] * K + col[None, :], m[:, None] < M, 0)
        a = x.to(tl.bfloat16)
        offset = _weight_tile_offset(n[None, :], col[:, None], K) if PACKED else n[None, :] * K + col[:, None]
        b = tl.load(W + offset, n[None, :] < N, 0)
        if GROUP and GROUP != K:
            sg = start * (BK // GROUP) + tl.arange(0, BK // GROUP)
            scales = tl.load(WS + n[None, :] * (K // GROUP) + sg[:, None], n[None, :] < N, 0)
            scale = tl.broadcast_to(scales[:, None, :], (BK // GROUP, GROUP, BN))
            b = b.to(tl.float32) * tl.reshape(scale, (BK, BN)).to(tl.float32)
        wh = b.to(tl.bfloat16)
        dot = tl.dot(a, wh)
        if WIDE_X:
            residual = x - a.to(tl.float32)
            low = residual.to(tl.bfloat16)
            tail = (residual - low.to(tl.float32)).to(tl.bfloat16)
            dot = _add_dot_fragment(dot, _add_dot_fragment(tl.dot(low, wh), tl.dot(tail, wh)))
        if GROUP and GROUP != K:
            wl = (b - wh.to(tl.float32)).to(tl.bfloat16)
            dot = _add_dot_fragment(dot, tl.dot(a, wl))
            if WIDE_X:
                dot = _add_dot_fragment(dot, tl.dot(low, wl))
        acc = _add_dot_fragment(acc, dot)
    if GROUP == K:
        acc *= tl.load(WS + n, n < N, 0)[None, :]
    tl.store(Y + m[:, None] * N + n[None, :], acc, (m[:, None] < M) & (n[None, :] < N))


@tr.jit
def _dot_bf16_wide(w, x):
    hi = x.to(tl.bfloat16)
    lo = (x - hi.to(tl.float32)).to(tl.bfloat16)
    return _add_dot_fragment(tl.dot(w, hi), tl.dot(w, lo))


@tr.jit
def _dot_bf16_packed(w, x, SPLIT: tl.constexpr, BN: tl.constexpr):
    hi = x.to(tl.bfloat16)
    lo = (x - hi.to(tl.float32)).to(tl.bfloat16)
    # Place the high and low fragments in separate columns of one MMA.
    pair = tl.join(hi, lo).permute(0, 1, 3, 2).reshape(SPLIT, 32, 16)
    dot = tl.dot(w, pair)
    high, low = tl.split(dot.reshape(SPLIT, BN, 2, 8).permute(0, 1, 3, 2))
    return _add_dot_fragment(high, low)


@tr.jit
def gemm_m8(X, W, WS, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                      BN: tl.constexpr, SPLIT: tl.constexpr, SWIGLU: tl.constexpr = False,
                      WEIGHT_EVICTION: tl.constexpr = "evict_first", PDL: tl.constexpr = False):
    """Use FP32 scales on exact INT8-code × BF16 fragment dot products."""
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    m = tl.arange(0, 8)
    k = tl.arange(0, 32)
    s = tl.arange(0, SPLIT)
    acc = tl.zeros((SPLIT, BN, 8), tl.float32)
    WIDE: tl.constexpr = X.dtype.element_ty == tl.float32
    PACKED: tl.constexpr = WIDE and SPLIT <= 8 and not SWIGLU
    if PDL:
        _wait_for_predecessor()
    for block in tl.range(K // (32 * SPLIT), num_stages=3 if PACKED else None):
        group = block * SPLIT + s
        col = group[:, None] * 32 + k[None, :]
        offset = _weight_tile_offset(n[None, :, None], col[:, None, :], K)
        w = tl.load(W + offset, n[None, :, None] < N, 0, eviction_policy=WEIGHT_EVICTION)
        x = tl.load(X + m[None, None, :] * K + col[:, :, None], m[None, None, :] < M, 0)
        scale = tl.load(WS + n[None, :] * (K // 32) + group[:, None], n[None, :] < N, 0)
        w = w.to(tl.bfloat16)
        if PACKED:
            dot = _dot_bf16_packed(w, x, SPLIT, BN)
        elif WIDE:
            dot = _dot_bf16_wide(w, x)
        else:
            dot = tl.dot(w, x.to(tl.bfloat16))
        acc = tl.fma(dot, scale[:, :, None].to(tl.float32), acc)
    y = tl.trans(tl.sum(acc, 0))
    if PDL:
        _launch_dependents()
    if SWIGLU:
        gate, up = tl.split(tl.reshape(y, (8, BN // 2, 2)))
        y = gate * tl.sigmoid(gate) * up
        dst = tl.program_id(0) * (BN // 2) + tl.arange(0, BN // 2)
        tl.store(Y + m[:, None] * (N // 2) + dst[None, :], y,
                 (m[:, None] < M) & (dst[None, :] < N // 2))
    else:
        tl.store(Y + m[:, None] * N + n[None, :], y, (m[:, None] < M) & (n[None, :] < N))
