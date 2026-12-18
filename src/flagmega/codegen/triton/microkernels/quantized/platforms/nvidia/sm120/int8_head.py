# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120 INT8 head with conservative bounds and exact greedy refinement."""

import triton as tr
import triton.language as tl
from triton.experimental.tle.language import gpu
from triton.language.extra.cuda import num_warps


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
def max_blocks(values, out, count, N: tl.constexpr, BLOCK: tl.constexpr, RESET: tl.constexpr = False):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(out + tl.program_id(0), tl.max(tl.load(values + row, row < N, -float("inf")), 0))
    if RESET:
        tl.store(count, 0)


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
