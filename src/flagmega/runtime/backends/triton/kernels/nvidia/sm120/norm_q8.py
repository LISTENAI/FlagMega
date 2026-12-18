# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
# Triton JIT parameters and constexpr names follow the generated launch ABI.
"""Warp-owned Q8_1 records and single-CTA residual statistics for SM120."""

import triton
import triton.language as tl
from triton.experimental.tle.language import gpu

from flagmega.runtime.backends.triton.kernels.portable.q8_packets import _q8_lanes, _warp_lanes


@triton.jit
def _store_q8_record(Q, group, lane, q, header):
    tl.store(Q + group * 36 + 4 + lane, q.to(tl.uint8))
    tl.store(Q.to(tl.pointer_type(tl.uint32)) + group * 9, header, lane == 0)


@triton.jit
def add_rms_norm_q8_sm120(SRC, ADDEND, GAMMA, RES_OUT, Q_OUT, D: tl.constexpr,
                         EPS: tl.constexpr, WARPS: tl.constexpr, KEEP_IN_REGS: tl.constexpr):
    tl.static_assert(WARPS == 8 or WARPS == 16 or WARPS == 32)
    tl.static_assert(D % (WARPS * 32) == 0)
    row = tl.program_id(0)
    row_off = row * D
    E: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [WARPS, 1], [1, 0])
    ITERS: tl.constexpr = D // (WARPS * 32)
    warp, lane = _warp_lanes(WARPS, E)
    ss = gpu.set_layout(tl.zeros((WARPS, 32), tl.float32), E)
    saved = ()
    for it in tl.static_range(ITERS):
        offset = (it * WARPS + warp) * 32 + lane
        value = (tl.load(SRC + row_off + offset) + tl.load(ADDEND + row_off + offset)).to(tl.bfloat16)
        tl.store(RES_OUT + row_off + offset, value)
        wide = value.to(tl.float32)
        ss += wide * wide
        if KEEP_IN_REGS:
            saved += (wide,)

    total = tl.sum(tl.sum(ss, axis=1), axis=0)
    inv_rms = tl.rsqrt(tl.maximum(total / float(D), 0.0) + EPS)
    for it in tl.static_range(ITERS):
        group = it * WARPS + warp
        offset = group * 32 + lane
        # Each thread reloads only its own residual elements.
        x = saved[it] if KEEP_IN_REGS else tl.load(RES_OUT + row_off + offset).to(tl.float32)
        y = (x * inv_rms * tl.load(GAMMA + offset).to(tl.float32) + 0.0).to(tl.bfloat16)
        q, header = _q8_lanes(y.to(tl.float32))
        _store_q8_record(Q_OUT, row * (D // 32) + group, lane, q, header)


@triton.jit
def dual_rms_norm_q8_sm120(E_IN, E_GAMMA, H_IN, H_GAMMA, Q_OUT, D: tl.constexpr,
                          EPS: tl.constexpr, WARPS: tl.constexpr, KEEP_IN_REGS: tl.constexpr):
    tl.static_assert(D % (WARPS * 32) == 0)
    row = tl.program_id(0)
    half = tl.program_id(1)
    source = E_IN if half == 0 else H_IN
    gamma = E_GAMMA if half == 0 else H_GAMMA
    E: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [WARPS, 1], [1, 0])
    warp, lane = _warp_lanes(WARPS, E)
    ss = gpu.set_layout(tl.zeros((WARPS, 32), tl.float32), E)
    saved = ()
    for it in tl.static_range(D // (WARPS * 32)):
        offset = (it * WARPS + warp) * 32 + lane
        wide = tl.load(source + row * D + offset).to(tl.float32)
        ss += wide * wide
        if KEEP_IN_REGS:
            saved += (wide,)
    total = tl.sum(tl.sum(ss, axis=1), axis=0)
    inv_rms = tl.rsqrt(tl.maximum(total / float(D), 0.0) + EPS)
    for it in tl.static_range(D // (WARPS * 32)):
        group = it * WARPS + warp
        offset = group * 32 + lane
        wide = saved[it] if KEEP_IN_REGS else tl.load(source + row * D + offset).to(tl.float32)
        y = (wide * inv_rms * tl.load(gamma + offset).to(tl.float32) + 0.0).to(tl.bfloat16)
        q, header = _q8_lanes(y.to(tl.float32))
        _store_q8_record(Q_OUT, (2 * row + half) * (D // 32) + group, lane, q, header)


@triton.jit
def norm_apply_q8_sm120(X, STATS, GAMMA, Q_OUT, BF16_OUT, D: tl.constexpr,
                       EPS: tl.constexpr, DUAL_OUTPUT: tl.constexpr, WARPS: tl.constexpr = 8,
                       ROWS: tl.constexpr = 1, GROUPS_PER_WARP: tl.constexpr = 1,
                       COL_SHARE: tl.constexpr = False):
    tl.static_assert(D % (WARPS * 32 * GROUPS_PER_WARP) == 0)
    E: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [WARPS, 1], [1, 0])
    warp, lane = _warp_lanes(WARPS, E)
    for g in tl.static_range(GROUPS_PER_WARP):
        group = (tl.program_id(0) * GROUPS_PER_WARP + g) * WARPS + warp
        offset = group * 32 + lane
        gamma = tl.load(GAMMA + offset).to(tl.float32)
        for i in tl.static_range(ROWS if COL_SHARE else 1):
            row = i if COL_SHARE else tl.program_id(1)
            ss = tl.load(STATS + row).to(tl.float32)
            inv_rms = tl.rsqrt(tl.maximum(ss / float(D), 0.0) + EPS)
            row_offset = row * D + offset
            x = tl.load(X + row_offset).to(tl.float32)
            # Match the affine add with a frozen +0 bias, including signed zeros.
            y = (x * inv_rms * gamma + 0.0).to(tl.bfloat16)
            if DUAL_OUTPUT:
                tl.store(BF16_OUT + row_offset, y)
            q, header = _q8_lanes(y.to(tl.float32))
            _store_q8_record(Q_OUT, row * (D // 32) + group, lane, q, header)


@triton.jit
def add_norm_stats_sm120_fast(SRC, ADDEND, OUT, STATS, D: tl.constexpr,
                             TILE: tl.constexpr, VEC: tl.constexpr, WARPS: tl.constexpr):
    tl.static_assert(TILE == WARPS * 32 * VEC)
    row = tl.program_id(0)
    E: tl.constexpr = gpu.BlockEncoding([VEC], [32], [WARPS], [0])
    index = gpu.set_layout(tl.arange(0, TILE), E)
    ss = gpu.set_layout(tl.zeros((TILE,), tl.float32), E)
    for it in tl.static_range(triton.cdiv(D, TILE)):
        offset = it * TILE + index
        active = offset < D
        row_offset = row * D + offset
        value = (tl.load(SRC + row_offset, active, 0)
                 + tl.load(ADDEND + row_offset, active, 0)).to(tl.bfloat16)
        tl.store(OUT + row_offset, value, active)
        wide = value.to(tl.float32)
        ss += wide * wide
    tl.store(STATS + row, tl.sum(ss, axis=0))


@triton.jit
def norm_stats_sm120_fast(SRC, STATS, D: tl.constexpr, TILE: tl.constexpr,
                         VEC: tl.constexpr, WARPS: tl.constexpr):
    tl.static_assert(TILE == WARPS * 32 * VEC)
    row = tl.program_id(0)
    E: tl.constexpr = gpu.BlockEncoding([VEC], [32], [WARPS], [0])
    index = gpu.set_layout(tl.arange(0, TILE), E)
    ss = gpu.set_layout(tl.zeros((TILE,), tl.float32), E)
    for it in tl.static_range(triton.cdiv(D, TILE)):
        offset = it * TILE + index
        wide = tl.load(SRC + row * D + offset, offset < D, 0).to(tl.float32)
        ss += wide * wide
    tl.store(STATS + row, tl.sum(ss, axis=0))


@triton.jit
def norm_apply_sm120_fast(X, STATS, GAMMA, BIAS, OUT, D: tl.constexpr,
                         EPS: tl.constexpr, VEC: tl.constexpr, WARPS: tl.constexpr):
    TILE: tl.constexpr = WARPS * 32 * VEC
    E: tl.constexpr = gpu.BlockEncoding([VEC], [32], [WARPS], [0])
    row = tl.program_id(1)
    offset = tl.program_id(0) * TILE + gpu.set_layout(tl.arange(0, TILE), E)
    active = offset < D
    ss = tl.load(STATS + row)
    inv_rms = tl.rsqrt(tl.maximum(ss / float(D), 0.0) + EPS)
    row_offset = row * D + offset
    x = tl.load(X + row_offset, active, 0).to(tl.float32)
    gamma = tl.load(GAMMA + offset, active, 0)
    bias = tl.load(BIAS + offset, active, 0)
    tl.store(OUT + row_offset, (x * inv_rms * gamma + bias).to(tl.bfloat16), active)
