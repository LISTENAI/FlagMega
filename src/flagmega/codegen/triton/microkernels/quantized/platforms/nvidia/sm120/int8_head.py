# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120 INT8 head with conservative bounds and exact greedy refinement."""

import triton as tr
import triton.language as tl
from triton.experimental.tle.language import gpu
from triton.language.extra import libdevice
from triton.language.extra.cuda import num_warps


@tr.jit
def _dp4a(a, b, c):
    return tl.inline_asm_elementwise(
        "dp4a.s32.s32 $0, $1, $2, $3;",
        "=r,r,r,r", [a, b, c], dtype=tl.int32, is_pure=True, pack=1,
    )


@tr.jit
def project(x, codes, middle, low, scales, logits, upper, lower_max, threshold, candidates, count,
            N: tl.constexpr, K: tl.constexpr, TILE: tl.constexpr, MODE: tl.constexpr,
            REFINE_CTAS: tl.constexpr = 0, SCALE_BLOCK_K: tl.constexpr = 128):
    first = tl.program_id(0) * TILE
    lane = tl.arange(0, TILE)
    if MODE == "tighten" or MODE == "refine_tightened" or (MODE == "refine" and REFINE_CTAS):
        total = tl.load(count)
        best_lower = -float("inf")
        if MODE == "refine_tightened":
            cutoff = tl.load(threshold)
        for start in tl.range(first, total, REFINE_CTAS * TILE):
            idx = start + lane
            row = tl.load(candidates + idx, idx < total, N)
            if MODE == "tighten":
                lower = _project_rows(
                    x, codes, middle, low, scales, logits, upper, row, N, K, TILE, MODE, SCALE_BLOCK_K,
                )
                best_lower = tl.maximum(best_lower, lower)
            else:
                if MODE == "refine_tightened":
                    active = tl.load(upper + row, row < N, -float("inf")) >= cutoff
                    row = tl.where(active, row, N)
                _project_rows(x, codes, middle, low, scales, logits, upper, row, N, K, TILE, "refine", SCALE_BLOCK_K)
        if MODE == "tighten":
            tl.store(lower_max + tl.program_id(0), best_lower)
    elif MODE == "seed":
        row = tl.load(candidates + first + lane, first + lane < REFINE_CTAS, N)
        dot = _project_rows(x, codes, middle, low, scales, logits, upper, row, N, K, TILE, MODE, SCALE_BLOCK_K)
        tl.store(lower_max + tl.program_id(0), tl.max(tl.where(row < N, dot, -float("inf")), 0))
    else:
        row = first + lane
        if MODE == "refine":
            row = tl.load(candidates + row, row < tl.load(count), N)
        lower = _project_rows(x, codes, middle, low, scales, logits, upper, row, N, K, TILE, MODE, SCALE_BLOCK_K)
        if MODE == "screen" or MODE == "screen4":
            tl.store(lower_max + tl.program_id(0), lower)


@tr.jit
def _project_rows(x, codes, middle, low, scales, logits, upper, row,
                  N: tl.constexpr, K: tl.constexpr, TILE: tl.constexpr, MODE: tl.constexpr,
                  SCALE_BLOCK_K: tl.constexpr):
    tl.static_assert(SCALE_BLOCK_K == 32 or SCALE_BLOCK_K == 128)
    valid = row < N
    lower = -float("inf")
    if MODE != "refine" or tl.sum(valid.to(tl.int32), 0) != 0:
        layout: tl.constexpr = gpu.BlockEncoding([1, 1, 16], [4, 1, 8], [1, 2, 1], [2, 1, 0])
        byte4_layout: tl.constexpr = gpu.BlockEncoding([1, 1, 2], [4, 1, 8], [1, 2, 1], [2, 1, 0])
        byte2_layout: tl.constexpr = gpu.BlockEncoding([1, 1, 1], [4, 1, 8], [1, 2, 1], [2, 1, 0])
        if SCALE_BLOCK_K == 32:
            subblock_layout: tl.constexpr = gpu.BlockEncoding([1, 1, 1, 16], [4, 1, 4, 2], [1, 2, 1, 1],
                                                              [3, 2, 1, 0])
            scale_layout: tl.constexpr = gpu.SlicedEncoding(3, subblock_layout)
        cols = tl.arange(0, 128)
        acc = gpu.set_layout(tl.zeros((TILE, 2, 128), tl.float32), layout)
        radius = tl.zeros((TILE, 2), tl.float32)
        for base in tl.range(0, K // 128, 2):
            block = base + tl.arange(0, 2)
            a = tl.load(x + block[:, None] * 128 + cols[None, :])
            if SCALE_BLOCK_K == 32:
                scale_block = block[:, None] * 4 + tl.arange(0, 4)[None, :]
                offsets = row[:, None, None] * (K // 32) + scale_block[None, :, :]
                mask = valid[:, None, None] & (scale_block[None, :, :] < K // 32)
                scale = tl.load(scales + gpu.set_layout(offsets, scale_layout), gpu.set_layout(mask, scale_layout), 0)
                lane_scale = tl.reshape(tl.broadcast_to(scale[:, :, :, None], (TILE, 2, 4, 32)), (TILE, 2, 128))
            else:
                scale = tl.load(scales + row[:, None] * (K // 128) + block[None, :], valid[:, None], 0)
                lane_scale = scale[:, :, None]
            if MODE == "full":
                address = gpu.set_layout(row[:, None, None] * K + block[None, :, None] * 128
                                         + cols[None, None, :], layout)
                w = tl.load(codes + address, valid[:, None, None], 0, eviction_policy="evict_first").to(tl.float32)
            elif MODE == "screen4":
                addr4 = gpu.set_layout(row[:, None, None] * (K // 8)
                                       + block[None, :, None] * 16 + tl.arange(0, 16)[None, None, :], byte4_layout)
                hi = tl.load(codes + addr4, valid[:, None, None], 0, eviction_policy="evict_first")
                hi = tl.reshape((hi[:, :, :, None] >> (4 * tl.arange(0, 8))) & 15, (TILE, 2, 128)).to(tl.int32)
                w = (tl.where(hi < 8, hi, hi - 16) * 16).to(tl.float32) + 7.5
            elif MODE == "tighten":
                addr2 = gpu.set_layout(row[:, None, None] * (K // 16)
                                       + block[None, :, None] * 8 + tl.arange(0, 8)[None, None, :], byte2_layout)
                mid = tl.load(middle + addr2, valid[:, None, None], 0)
                mid = tl.reshape((mid[:, :, :, None] >> (2 * tl.arange(0, 16))) & 3, (TILE, 2, 128))
                w = mid.to(tl.float32) * 4.0 - 6.0
            else:
                addr4 = gpu.set_layout(row[:, None, None] * (K // 8)
                                       + block[None, :, None] * 16 + tl.arange(0, 16)[None, None, :], byte4_layout)
                addr2 = gpu.set_layout(row[:, None, None] * (K // 16)
                                       + block[None, :, None] * 8 + tl.arange(0, 8)[None, None, :], byte2_layout)
                hi = tl.load(codes + addr4, valid[:, None, None], 0, eviction_policy="evict_first")
                mid = tl.load(middle + addr2, valid[:, None, None], 0, eviction_policy="evict_first")
                hi = tl.reshape((hi[:, :, :, None] >> (4 * tl.arange(0, 8))) & 15, (TILE, 2, 128)).to(tl.int32)
                mid = tl.reshape((mid[:, :, :, None] >> (2 * tl.arange(0, 16))) & 3, (TILE, 2, 128))
                six = tl.where(hi < 8, hi, hi - 16) * 16 + 4 * mid.to(tl.int32)
                if MODE == "refine" or MODE == "seed":
                    tail = tl.load(low + addr2, valid[:, None, None], 0)
                    tail = tl.reshape((tail[:, :, :, None] >> (2 * tl.arange(0, 16))) & 3, (TILE, 2, 128))
                    w = (six + tail.to(tl.int32)).to(tl.float32)
                else:
                    w = six.to(tl.float32) + 1.5
            if MODE == "screen" or MODE == "screen4" or MODE == "tighten":
                abs_rows = gpu.set_layout(tl.broadcast_to(tl.abs(a)[None, :, :], (TILE, 2, 128)), layout)
                if SCALE_BLOCK_K == 32:
                    # Apply each sub-block's scale before summing its L1 contributions.
                    radius += tl.sum(abs_rows * tl.abs(lane_scale.to(tl.float32)), 2)
                else:
                    radius += tl.sum(abs_rows, 2) * tl.abs(scale.to(tl.float32))
            acc = tl.fma(gpu.set_layout(w * a[None, :, :], layout), lane_scale, acc)
        dot = tl.sum(tl.sum(acc, 2), 1)
        if MODE == "seed":
            lower = dot
        if MODE == "tighten":
            dot += tl.load(logits + row, valid, 0)
        if MODE != "seed":
            tl.store(logits + row, dot, valid)
        if MODE == "screen" or MODE == "screen4" or MODE == "tighten":
            # Include rounding in both dot products and the incremental sum.
            residual: tl.constexpr = 7.5 if MODE == "screen4" else 1.5
            rounding: tl.constexpr = 512.0 if MODE == "tighten" else 256.0
            floor: tl.constexpr = 1.0e-6 if MODE == "screen" else 1.0e-5
            error = tl.sum(radius, 1) * (residual + rounding * K * 2.0**-23) + floor
            tl.store(upper + row, dot + error, valid)
            lower = tl.max(tl.where(valid, dot - error, -float("inf")), 0)
    return lower


@tr.jit
def compact(upper, threshold, out, count, N: tl.constexpr, BLOCK: tl.constexpr, indices=None, total=None):
    scan_layout: tl.constexpr = gpu.BlockEncoding(
        [max(1, BLOCK // (32 * num_warps()))], [32], [num_warps()], [0]
    )
    linear = gpu.set_layout(tl.program_id(0) * BLOCK + tl.arange(0, BLOCK), scan_layout)
    row = tl.load(indices + linear, linear < tl.load(total), N) if indices is not None else linear
    keep = (row < N) & (tl.load(upper + row, row < N, -float("inf")) >= tl.load(threshold))
    prefix = tl.cumsum(keep.to(tl.int32))
    increment = tl.sum(keep.to(tl.int32), 0)
    if increment:
        offset = tl.atomic_add(count, increment, sem="relaxed")
        tl.store(out + offset + prefix - 1, row, keep)


@tr.jit
def select_seeds(logits, indices, N: tl.constexpr, BLOCK: tl.constexpr):
    start = tl.program_id(0) * BLOCK
    row = start + tl.arange(0, BLOCK)
    scores = tl.load(logits + row, row < N, -float("inf"))
    tl.store(indices + tl.program_id(0), start + tl.argmax(scores, 0))


@tr.jit
def max_blocks(values, out, count, N: tl.constexpr, BLOCK: tl.constexpr, RESET: tl.constexpr = False,
               KEEP_EXISTING: tl.constexpr = False):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    v = tl.max(tl.load(values + row, row < N, -float("inf")), 0)
    if KEEP_EXISTING:
        v = tl.maximum(v, tl.load(out + tl.program_id(0)))
    tl.store(out + tl.program_id(0), v)
    if RESET:
        tl.store(count, 0)


@tr.jit
def prep_x_q8(x_ptr, scratch_ptr, K: tl.constexpr):
    """Quantize K=2048 fp32 activation into 64 Q8_1 blocks + conservative error weights."""
    nb: tl.constexpr = K // 32
    blk = tl.arange(0, nb)
    col = tl.arange(0, 32)
    xv = tl.load(x_ptr + blk[:, None] * 32 + col[None, :]).to(tl.float32)
    amax = tl.max(tl.abs(xv), 1)
    d = tl.where(amax > 0.0, amax / 127.0, 0.0)
    inv_d = tl.where(amax > 0.0, 127.0 / amax, 0.0)
    qf = tl.minimum(tl.maximum(libdevice.rint(xv * inv_d[:, None]), -127.0), 127.0)
    qi = qf.to(tl.int32)
    x_abs_sum = tl.sum(tl.abs(xv), 1)
    x_res_sum = tl.sum(tl.abs(xv - qf * d[:, None]), 1)
    x_sum = tl.sum(qf, 1) * d
    err3 = x_abs_sum * (15.5 + 256.0 * K * 2.0**-23) + x_res_sum * (112.5 + 256.0 * K * 2.0**-23)
    err6 = x_abs_sum * (1.5 + 512.0 * K * 2.0**-23) + x_res_sum * (126.5 + 512.0 * K * 2.0**-23)
    q_u8 = (qi & 0xFF).to(tl.uint32)
    q_4 = tl.reshape(q_u8, (nb, 8, 4))
    shifts = tl.arange(0, 4)[None, None, :] * 8
    q_words = tl.sum(q_4 << shifts, 2).to(tl.int32)
    g = tl.arange(0, 8)
    tl.store(scratch_ptr.to(tl.pointer_type(tl.int32)) + blk[:, None] * 8 + g[None, :], q_words)
    sf = scratch_ptr.to(tl.pointer_type(tl.float32))
    tl.store(sf + 512 + blk, d)
    tl.store(sf + 576 + blk, x_sum)
    tl.store(sf + 640 + blk, err3)
    tl.store(sf + 704 + blk, err6)


@tr.jit
def screen3_dp4a(
    scratch_ptr, hi2_ptr, b5_ptr, scales_ptr, logits, upper,
    N: tl.constexpr, TILE_N: tl.constexpr, NUM_WARPS: tl.constexpr,
):
    """1-warp-per-row DP4A lossless 3-bit screen for K=2048 (64 blocks of 32)."""
    layout: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [NUM_WARPS, 1], [1, 0])
    row_layout: tl.constexpr = gpu.SlicedEncoding(1, layout)
    lane_layout: tl.constexpr = gpu.SlicedEncoding(0, layout)
    lane = gpu.set_layout(tl.arange(0, 32), lane_layout)
    row = tl.program_id(0) * TILE_N + gpu.set_layout(tl.arange(0, TILE_N), row_layout)
    valid = row < N
    x_q8 = scratch_ptr.to(tl.pointer_type(tl.int32))
    sf = scratch_ptr.to(tl.pointer_type(tl.float32))
    x_d, x_sum, x_err3 = sf + 512, sf + 576, sf + 640
    acc = gpu.set_layout(tl.zeros((TILE_N, 32), tl.float32), layout)
    rad = gpu.set_layout(tl.zeros((TILE_N, 32), tl.float32), layout)
    for half in tl.static_range(2):
        blk = lane + half * 32
        xd = tl.load(x_d + blk)[None, :]
        xs = tl.load(x_sum + blk)[None, :]
        xe = tl.load(x_err3 + blk)[None, :]
        xb = blk * 8
        xq0 = tl.load(x_q8 + xb + 0)[None, :]
        xq1 = tl.load(x_q8 + xb + 1)[None, :]
        xq2 = tl.load(x_q8 + xb + 2)[None, :]
        xq3 = tl.load(x_q8 + xb + 3)[None, :]
        xq4 = tl.load(x_q8 + xb + 4)[None, :]
        xq5 = tl.load(x_q8 + xb + 5)[None, :]
        xq6 = tl.load(x_q8 + xb + 6)[None, :]
        xq7 = tl.load(x_q8 + xb + 7)[None, :]
        w_off = row[:, None] * 64 + blk[None, :]
        sc = tl.load(scales_ptr + w_off, valid[:, None], 0.0, eviction_policy="evict_first").to(tl.float32)
        h2_lo = tl.load(hi2_ptr + w_off * 2 + 0, valid[:, None], 0, eviction_policy="evict_first")
        h2_hi = tl.load(hi2_ptr + w_off * 2 + 1, valid[:, None], 0, eviction_policy="evict_first")
        b5 = tl.load(b5_ptr + w_off, valid[:, None], 0, eviction_policy="evict_first")
        d0 = _dp4a(((((h2_lo >> 0) & 0x03030303) << 1) | ((b5 >> 0) & 0x01010101)).to(tl.int32) ^ 0x04040404, xq0, 0)
        d0 = _dp4a(((((h2_lo >> 2) & 0x03030303) << 1) | ((b5 >> 1) & 0x01010101)).to(tl.int32) ^ 0x04040404, xq1, d0)
        d0 = _dp4a(((((h2_lo >> 4) & 0x03030303) << 1) | ((b5 >> 2) & 0x01010101)).to(tl.int32) ^ 0x04040404, xq2, d0)
        d0 = _dp4a(((((h2_lo >> 6) & 0x03030303) << 1) | ((b5 >> 3) & 0x01010101)).to(tl.int32) ^ 0x04040404, xq3, d0)
        d0 = _dp4a(((((h2_hi >> 0) & 0x03030303) << 1) | ((b5 >> 4) & 0x01010101)).to(tl.int32) ^ 0x04040404, xq4, d0)
        d0 = _dp4a(((((h2_hi >> 2) & 0x03030303) << 1) | ((b5 >> 5) & 0x01010101)).to(tl.int32) ^ 0x04040404, xq5, d0)
        d0 = _dp4a(((((h2_hi >> 4) & 0x03030303) << 1) | ((b5 >> 6) & 0x01010101)).to(tl.int32) ^ 0x04040404, xq6, d0)
        d0 = _dp4a(((((h2_hi >> 6) & 0x03030303) << 1) | ((b5 >> 7) & 0x01010101)).to(tl.int32) ^ 0x04040404, xq7, d0)
        acc = tl.fma(sc, d0.to(tl.float32) * (32.0 * xd) - 112.5 * xs, acc)
        rad = tl.fma(tl.abs(sc), xe, rad)
    dot = tl.sum(acc, 1)
    err = tl.sum(rad, 1) + 1.0e-5
    tl.store(logits + row, dot, valid)
    tl.store(upper + row, dot + err, valid)


@tr.jit
def tighten6_dp4a(
    scratch_ptr, b4_ptr, mid2_ptr, scales_ptr, logits, upper, lower_max, candidates, count,
    N: tl.constexpr, TILE_N: tl.constexpr, NUM_WARPS: tl.constexpr, CTAS: tl.constexpr,
):
    """Tighten 3-bit candidates to conservative 6-bit bounds using b4 + mid2 DP4A."""
    layout: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [NUM_WARPS, 1], [1, 0])
    row_layout: tl.constexpr = gpu.SlicedEncoding(1, layout)
    lane_layout: tl.constexpr = gpu.SlicedEncoding(0, layout)
    lane = gpu.set_layout(tl.arange(0, 32), lane_layout)
    row_idx_lane = gpu.set_layout(tl.arange(0, TILE_N), row_layout)
    x_q8 = scratch_ptr.to(tl.pointer_type(tl.int32))
    sf = scratch_ptr.to(tl.pointer_type(tl.float32))
    x_d, x_sum, x_err6 = sf + 512, sf + 576, sf + 704
    total = tl.load(count)
    first = tl.program_id(0) * TILE_N
    best_lower = -float("inf")
    for start in tl.range(first, total, CTAS * TILE_N):
        idx = start + row_idx_lane
        row = tl.load(candidates + idx, idx < total, N)
        valid = row < N
        acc = gpu.set_layout(tl.zeros((TILE_N, 32), tl.float32), layout)
        rad = gpu.set_layout(tl.zeros((TILE_N, 32), tl.float32), layout)
        for half in tl.static_range(2):
            blk = lane + half * 32
            xd = tl.load(x_d + blk)[None, :]
            xs = tl.load(x_sum + blk)[None, :]
            xe = tl.load(x_err6 + blk)[None, :]
            xb = blk * 8
            xq0 = tl.load(x_q8 + xb + 0)[None, :]
            xq1 = tl.load(x_q8 + xb + 1)[None, :]
            xq2 = tl.load(x_q8 + xb + 2)[None, :]
            xq3 = tl.load(x_q8 + xb + 3)[None, :]
            xq4 = tl.load(x_q8 + xb + 4)[None, :]
            xq5 = tl.load(x_q8 + xb + 5)[None, :]
            xq6 = tl.load(x_q8 + xb + 6)[None, :]
            xq7 = tl.load(x_q8 + xb + 7)[None, :]
            w_off = row[:, None] * 64 + blk[None, :]
            sc = tl.load(scales_ptr + w_off, valid[:, None], 0.0).to(tl.float32)
            b4 = tl.load(b4_ptr + w_off, valid[:, None], 0)
            m2_lo = tl.load(mid2_ptr + w_off * 2 + 0, valid[:, None], 0)
            m2_hi = tl.load(mid2_ptr + w_off * 2 + 1, valid[:, None], 0)
            d0 = _dp4a(((((b4 >> 0) & 0x01010101) << 2) | ((m2_lo >> 0) & 0x03030303)).to(tl.int32), xq0, 0)
            d0 = _dp4a(((((b4 >> 1) & 0x01010101) << 2) | ((m2_lo >> 2) & 0x03030303)).to(tl.int32), xq1, d0)
            d0 = _dp4a(((((b4 >> 2) & 0x01010101) << 2) | ((m2_lo >> 4) & 0x03030303)).to(tl.int32), xq2, d0)
            d0 = _dp4a(((((b4 >> 3) & 0x01010101) << 2) | ((m2_lo >> 6) & 0x03030303)).to(tl.int32), xq3, d0)
            d0 = _dp4a(((((b4 >> 4) & 0x01010101) << 2) | ((m2_hi >> 0) & 0x03030303)).to(tl.int32), xq4, d0)
            d0 = _dp4a(((((b4 >> 5) & 0x01010101) << 2) | ((m2_hi >> 2) & 0x03030303)).to(tl.int32), xq5, d0)
            d0 = _dp4a(((((b4 >> 6) & 0x01010101) << 2) | ((m2_hi >> 4) & 0x03030303)).to(tl.int32), xq6, d0)
            d0 = _dp4a(((((b4 >> 7) & 0x01010101) << 2) | ((m2_hi >> 6) & 0x03030303)).to(tl.int32), xq7, d0)
            acc = tl.fma(sc, d0.to(tl.float32) * (4.0 * xd) - 14.0 * xs, acc)
            rad = tl.fma(tl.abs(sc), xe, rad)
        dot = tl.sum(acc, 1) + tl.load(logits + row, valid, 0.0)
        err = tl.sum(rad, 1) + 1.0e-5
        tl.store(logits + row, dot, valid)
        tl.store(upper + row, dot + err, valid)
        best_lower = tl.maximum(best_lower, tl.max(tl.where(valid, dot - err, -float("inf")), 0))
    tl.store(lower_max + tl.program_id(0), best_lower)


@tr.jit
def exact_rows_dp4a_planes(
    x_ptr, hi2_ptr, b5_ptr, b4_ptr, mid2_ptr, lo2_ptr, scales_ptr, logits, lower_max, candidates, count,
    N: tl.constexpr, TILE_N: tl.constexpr, NUM_WARPS: tl.constexpr, MODE: tl.constexpr, CTAS: tl.constexpr,
):
    """Exact FP32 dot product over all 5 DP4A planes (for seed and final refine)."""
    layout: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [NUM_WARPS, 1], [1, 0])
    row_layout: tl.constexpr = gpu.SlicedEncoding(1, layout)
    lane_layout: tl.constexpr = gpu.SlicedEncoding(0, layout)
    lane = gpu.set_layout(tl.arange(0, 32), lane_layout)
    row_idx_lane = gpu.set_layout(tl.arange(0, TILE_N), row_layout)
    first = tl.program_id(0) * TILE_N
    if MODE == "seed":
        total = CTAS
        step = total + 1
    else:
        total = tl.load(count)
        step = CTAS * TILE_N
    best_seed = -float("inf")
    for start in tl.range(first, total, step):
        idx = start + row_idx_lane
        row = tl.load(candidates + idx, idx < total, N)
        valid = row < N
        acc = gpu.set_layout(tl.zeros((TILE_N, 32), tl.float32), layout)
        for half in tl.static_range(2):
            blk = lane + half * 32
            w_off = row[:, None] * 64 + blk[None, :]
            sc = tl.load(scales_ptr + w_off, valid[:, None], 0.0).to(tl.float32)
            h2_lo = tl.load(hi2_ptr + w_off * 2 + 0, valid[:, None], 0)
            h2_hi = tl.load(hi2_ptr + w_off * 2 + 1, valid[:, None], 0)
            b5 = tl.load(b5_ptr + w_off, valid[:, None], 0)
            b4 = tl.load(b4_ptr + w_off, valid[:, None], 0)
            m2_lo = tl.load(mid2_ptr + w_off * 2 + 0, valid[:, None], 0)
            m2_hi = tl.load(mid2_ptr + w_off * 2 + 1, valid[:, None], 0)
            l2_lo = tl.load(lo2_ptr + w_off * 2 + 0, valid[:, None], 0)
            l2_hi = tl.load(lo2_ptr + w_off * 2 + 1, valid[:, None], 0)
            blk_sum = gpu.set_layout(tl.zeros((TILE_N, 32), tl.float32), layout)
            for g in tl.static_range(8):
                h2w = h2_lo if g < 4 else h2_hi
                m2w = m2_lo if g < 4 else m2_hi
                l2w = l2_lo if g < 4 else l2_hi
                s2 = (g % 4) * 2
                u8_4 = (
                    (((h2w >> s2) & 0x03030303) << 6)
                    | (((b5 >> g) & 0x01010101) << 5)
                    | (((b4 >> g) & 0x01010101) << 4)
                    | (((m2w >> s2) & 0x03030303) << 2)
                    | ((l2w >> s2) & 0x03030303)
                )
                xb = blk * 32 + g * 4
                for byte_i in tl.static_range(4):
                    w_i8 = ((u8_4 >> (8 * byte_i)) & 0xFF).to(tl.uint8).to(tl.int8, bitcast=True).to(tl.float32)
                    xv = tl.load(x_ptr + xb + byte_i)[None, :]
                    blk_sum = tl.fma(w_i8, xv, blk_sum)
            acc = tl.fma(sc, blk_sum, acc)
        dot = tl.sum(acc, 1)
        if MODE == "seed":
            best_seed = tl.maximum(best_seed, tl.max(tl.where(valid, dot, -float("inf")), 0))
        else:
            tl.store(logits + row, dot, valid)
    if MODE == "seed":
        tl.store(lower_max + tl.program_id(0), best_seed)


@tr.jit
def _argmax_pair(a_value, a_index, b_value, b_index):
    a_nan = ~(tl.abs(a_value) <= float("inf"))
    b_nan = ~(tl.abs(b_value) <= float("inf"))
    tied = (a_value == b_value) | (a_nan & b_nan)
    choose_a = (a_nan & ~b_nan) | (~b_nan & (a_value > b_value)) | (tied & (a_index < b_index))
    return tl.where(choose_a, a_value, b_value), tl.where(choose_a, a_index, b_index)


@tr.jit
def screened_argmax(logits, candidates, count, result, N: tl.constexpr):
    total = tl.load(count)
    valid_list = (total > 0) & (total <= N)
    limit = tl.where(valid_list, total, N)
    lane = tl.arange(0, 128)
    best_value = -float("inf")
    best_index = N
    for start in tl.range(0, limit, 128):
        pos = start + lane
        row = tl.load(candidates + pos, pos < total, N) if valid_list else pos
        value = tl.load(logits + row, row < N, -float("inf"))
        local_value, local_index = tl.reduce((value, tl.minimum(row, N)), 0, _argmax_pair)
        best_value, best_index = _argmax_pair(best_value, best_index, local_value, local_index)
    tl.store(result, best_index)
