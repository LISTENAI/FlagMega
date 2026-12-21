# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Unpack native Q6_K for BF16 and symmetric per-row INT8 Tensor Core projections."""

import triton
import triton.language as tl


@triton.jit
def _q6_k_decode_tile(weight, row, active, block, K: tl.constexpr, N: tl.constexpr, BK: tl.constexpr):
    # Each 64-code quarter has two contiguous low-nibble lanes and one
    # shared high-bit lane. Expand each lane only after loading all its bytes.
    quarter = block * (BK // 64) + tl.arange(0, BK // 64)
    base = weight + row[:, None] * (K // 256 * 210) + (quarter[None, :] // 4) * 210
    lane = tl.arange(0, 32)
    half = quarter // 2 % 2
    nibble = quarter % 2 * 4
    low0 = tl.load(base[:, :, None] + (half * 64)[None, :, None] + lane[None, None, :],
                   active[:, None, None], 0)
    low1 = tl.load(base[:, :, None] + (half * 64)[None, :, None] + 32 + lane[None, None, :],
                   active[:, None, None], 0)
    hi = tl.load(base[:, :, None] + 128 + (half * 32)[None, :, None] + lane[None, None, :],
                 active[:, None, None], 0)
    hi = hi >> nibble[None, :, None]
    q0 = ((low0 >> nibble[None, :, None]) & 15) | ((hi & 3) << 4)
    q1 = ((low1 >> nibble[None, :, None]) & 15) | ((hi & 12) << 2)
    codes = tl.join(q0, q1).permute(0, 1, 3, 2).reshape(N, BK // 64, 4, 16)
    scale = tl.load(base[:, :, None] + 192 + ((quarter % 4) * 4)[None, :, None]
                    + tl.arange(0, 4)[None, None, :], active[:, None, None], 0).to(tl.int8)
    # The weight buffer is byte-addressable, including external weight views.
    d_low = tl.load(base + 208, active[:, None], 0).to(tl.uint16)
    d_high = tl.load(base + 209, active[:, None], 0).to(tl.uint16)
    d = (d_low | (d_high << 8)).to(tl.float16, bitcast=True)
    mult = scale.to(tl.float32) * d[:, :, None].to(tl.float32)
    decoded = (codes.to(tl.int32) - 32).to(tl.float32) * mult[:, :, :, None]
    return decoded.reshape(N, BK)


@triton.jit
def _row_int8_buffers(scratch, ROWS: tl.constexpr, K: tl.constexpr):
    # One INT8 code per element plus one FP32 scale per row fits well inside
    # the original 2-byte-per-element BF16 scratch footprint (K >= 256).
    codes = scratch.to(tl.pointer_type(tl.int8))
    scales = (codes + ROWS * K).to(tl.pointer_type(tl.float32))
    return codes, scales


@triton.jit
def _store_row_int8(value, scratch, row, active, ROWS: tl.constexpr, K: tl.constexpr):
    codes, scales = _row_int8_buffers(scratch, ROWS, K)
    fvalue = value.to(tl.float32)
    amax = tl.max(tl.abs(fvalue), 1)
    scale = amax / 127.0
    inv_scale = tl.where(amax > 0, 127.0 / amax, 0.0)
    scaled = fvalue * inv_scale[:, None]
    quantized = tl.inline_asm_elementwise(
        "cvt.rni.sat.s8.f32 $0, $1;", "=r,f", [scaled], dtype=tl.int32, is_pure=True, pack=1,
    )
    tl.store(codes + row[:, None] * K + tl.arange(0, K)[None, :], quantized.to(tl.int8), active[:, None])
    tl.store(scales + row, scale, active)


@triton.jit
def q6_k_unpack(value, weight, dense_value, dense_weight, tokens,
                N: tl.constexpr, K: tl.constexpr, PAIRED: tl.constexpr,
                ROWS: tl.constexpr = 8, CAST_BLOCK: tl.constexpr = 1024,
                AFFINE: tl.constexpr = False, MAX_TOKENS: tl.constexpr = 1):
    task = tl.program_id(0)
    weight_rows: tl.constexpr = N * (2 if PAIRED else 1)
    weight_tasks: tl.constexpr = triton.cdiv(weight_rows, ROWS) * (K // 256)
    if AFFINE:
        tl.static_assert((ROWS * 256) % K == 0 and K % 256 == 0)
        row_batch: tl.constexpr = (ROWS * 256) // K
        token_batch: tl.constexpr = 2048 // K if K < 2048 else 1
        if tokens >= 256:
            if task < weight_tasks:
                row = task * row_batch + tl.arange(0, row_batch)
                active = row < weight_rows
                source = row // 2 + (row % 2) * N if PAIRED else row
                w = _q6_k_decode_tile(weight, source, active, 0, K, row_batch, K)
                _store_row_int8(w, dense_weight, row, active, weight_rows, K)
            else:
                base_tok = (task - weight_tasks) * token_batch
                if base_tok < tokens:
                    row = base_tok + tl.arange(0, token_batch)
                    active = row < tokens
                    x = tl.load(value + row[:, None] * K + tl.arange(0, K)[None, :], active[:, None], 0)
                    _store_row_int8(x, dense_value, row, active, MAX_TOKENS, K)
            return
    if task < weight_tasks:
        block = task % (K // 256)
        row = task // (K // 256) * ROWS + tl.arange(0, ROWS)
        # Publish paired gate/up columns next to each other for the epilogue.
        source = row // 2 + (row % 2) * N if PAIRED else row
        w = _q6_k_decode_tile(weight, source, row < weight_rows, block, K, ROWS, 256)
        k = block * 256 + tl.arange(0, 256)
        tl.store(dense_weight + row[:, None] * K + k[None, :], w, row[:, None] < weight_rows)
    else:
        i = (task - weight_tasks) * CAST_BLOCK + tl.arange(0, CAST_BLOCK)
        x = tl.load(value + i, i < tokens * K, 0)
        tl.store(dense_value + i, x.to(tl.bfloat16), i < tokens * K)


@triton.jit
def _multiply_row_int8(value, weight, m, n, tokens, N: tl.constexpr, K: tl.constexpr,
                       MAX_TOKENS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                       BK: tl.constexpr):
    a, a_scale = _row_int8_buffers(value, MAX_TOKENS, K)
    b, b_scale = _row_int8_buffers(weight, N, K)
    acc = tl.zeros((BM, BN), tl.int32)
    for block in tl.range(K // BK, num_stages=3):
        k = block * BK + tl.arange(0, BK)
        x = tl.load(a + m[:, None] * K + k[None, :], m[:, None] < tokens, 0)
        w = tl.load(b + n[:, None] * K + k[None, :], n[:, None] < N, 0)
        acc = tl.dot(x, tl.trans(w), acc, out_dtype=tl.int32)
    sa = tl.load(a_scale + m, m < tokens, 0)
    sb = tl.load(b_scale + n, n < N, 0)
    return acc.to(tl.float32) * sa[:, None] * sb[None, :]


@triton.jit
def q6_k_mma(
    value, weight, output, tokens, task,
    N: tl.constexpr, K: tl.constexpr, PAIRED: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    STAGES: tl.constexpr, GROUP_M: tl.constexpr,
    AFFINE: tl.constexpr = False, MAX_TOKENS: tl.constexpr = 1,
):
    tl.static_assert(BLOCK_K % 64 == 0 and K % BLOCK_K == 0)
    outputs_per_tile: tl.constexpr = BLOCK_N // (2 if PAIRED else 1)
    tiles_n: tl.constexpr = triton.cdiv(N, outputs_per_tile)
    tiles_m = tl.cdiv(tokens, BLOCK_M)
    group_size: tl.constexpr = 8 if AFFINE and N >= 9216 else GROUP_M
    group = task // (group_size * tiles_n)
    first_m = group * group_size
    group_m = tl.minimum(tiles_m - first_m, group_size)
    in_group = task % (group_size * tiles_n)
    tile_m = first_m + in_group % group_m
    tile_n = in_group // group_m
    m = tile_m * BLOCK_M + tl.arange(0, BLOCK_M)
    column = tl.arange(0, BLOCK_N)
    n = tile_n * outputs_per_tile + column // (2 if PAIRED else 1)
    row = tile_n * BLOCK_N + column
    if AFFINE and tokens >= 256:
        weight_rows: tl.constexpr = N * (2 if PAIRED else 1)
        result = _multiply_row_int8(
            value, weight, m, row, tokens, weight_rows, K, MAX_TOKENS, BLOCK_M, BLOCK_N, BLOCK_K,
        )
        if PAIRED:
            gate, up = tl.split(result.reshape(BLOCK_M, outputs_per_tile, 2))
            result = (gate * tl.sigmoid(gate)) * up
            out_n = tile_n * outputs_per_tile + tl.arange(0, outputs_per_tile)
            tl.store(output + m[:, None] * N + out_n[None, :], result,
                     (m[:, None] < tokens) & (out_n[None, :] < N))
        else:
            tl.store(output + m[:, None] * N + n[None, :], result, (m[:, None] < tokens) & (n[None, :] < N))
        return
    if BLOCK_M == 128 and BLOCK_N == 128:
        # Process 128x128 BF16 fallback in two 64x128 halves with BK=64 so the
        # small-token fallback stays spill-free on SM120.
        for half in range(2):
            row_start = tile_m * BLOCK_M + half * 64
            if row_start < tokens:
                mh = row_start + tl.arange(0, 64)
                acc = tl.zeros((64, 128), tl.float32)
                for block in tl.range(K // 64, num_stages=1):
                    k = block * 64 + tl.arange(0, 64)
                    x = tl.load(value + mh[:, None] * K + k[None, :], mh[:, None] < tokens, 0)
                    w = tl.trans(tl.load(weight + row[:, None] * K + k[None, :], n[:, None] < N, 0))
                    acc = tl.dot(x, w, acc)
                if PAIRED:
                    gate, up = tl.split(acc.reshape(64, outputs_per_tile, 2))
                    acc = (gate * tl.sigmoid(gate)) * up
                    out_n = tile_n * outputs_per_tile + tl.arange(0, outputs_per_tile)
                    tl.store(output + mh[:, None] * N + out_n[None, :], acc,
                             (mh[:, None] < tokens) & (out_n[None, :] < N))
                else:
                    tl.store(output + mh[:, None] * N + n[None, :], acc, (mh[:, None] < tokens) & (n[None, :] < N))
        return
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for block in tl.range(K // BLOCK_K, num_stages=STAGES):
        k = block * BLOCK_K + tl.arange(0, BLOCK_K)
        x = tl.load(value + m[:, None] * K + k[None, :], m[:, None] < tokens, 0)
        w = tl.trans(tl.load(weight + row[:, None] * K + k[None, :], n[:, None] < N, 0))
        acc = tl.dot(x, w, acc)
    if PAIRED:
        gate, up = tl.split(acc.reshape(BLOCK_M, outputs_per_tile, 2))
        acc = (gate * tl.sigmoid(gate)) * up
    out_n = tile_n * outputs_per_tile + tl.arange(0, outputs_per_tile)
    tl.store(output + m[:, None] * N + out_n[None, :], acc,
             (m[:, None] < tokens) & (out_n[None, :] < N))
