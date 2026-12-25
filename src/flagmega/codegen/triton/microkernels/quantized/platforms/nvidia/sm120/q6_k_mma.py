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
    live = active[:, None] & (quarter[None, :] < K // 64)
    base = weight + row[:, None] * (K // 256 * 210) + (quarter[None, :] // 4) * 210
    lane = tl.arange(0, 32)
    half = quarter // 2 % 2
    nibble = quarter % 2 * 4
    low0 = tl.load(base[:, :, None] + (half * 64)[None, :, None] + lane[None, None, :],
                   live[:, :, None], 0)
    low1 = tl.load(base[:, :, None] + (half * 64)[None, :, None] + 32 + lane[None, None, :],
                   live[:, :, None], 0)
    hi = tl.load(base[:, :, None] + 128 + (half * 32)[None, :, None] + lane[None, None, :],
                 live[:, :, None], 0)
    hi = hi >> nibble[None, :, None]
    q0 = ((low0 >> nibble[None, :, None]) & 15) | ((hi & 3) << 4)
    q1 = ((low1 >> nibble[None, :, None]) & 15) | ((hi & 12) << 2)
    codes = tl.join(q0, q1).permute(0, 1, 3, 2).reshape(N, BK // 64, 4, 16)
    scale = tl.load(base[:, :, None] + 192 + ((quarter % 4) * 4)[None, :, None]
                    + tl.arange(0, 4)[None, None, :], live[:, :, None], 0).to(tl.int8)
    # The weight buffer is byte-addressable, including external weight views.
    d_low = tl.load(base + 208, live, 0).to(tl.uint16)
    d_high = tl.load(base + 209, live, 0).to(tl.uint16)
    d = (d_low | (d_high << 8)).to(tl.float16, bitcast=True)
    mult = scale.to(tl.float32) * d[:, :, None].to(tl.float32)
    decoded = (codes.to(tl.int32) - 32).to(tl.float32) * mult[:, :, :, None]
    return decoded.reshape(N, BK)


@triton.jit
def _row_int8_buffers(scratch, rows, K: tl.constexpr):
    # One INT8 code per element plus one FP32 scale per row fits well inside
    # the original 2-byte-per-element BF16 scratch footprint (K >= 256).
    codes = scratch.to(tl.pointer_type(tl.int8))
    scales = (codes + tl.cast(rows, tl.int64) * K).to(tl.pointer_type(tl.float32))
    return codes, scales


@triton.jit
def _load_int8_source(value, source, active, block, K: tl.constexpr, ROWS: tl.constexpr,
                      BK: tl.constexpr, PACKED: tl.constexpr):
    if PACKED:
        return _q6_k_decode_tile(value, source, active, block, K, ROWS, BK)
    k = block * BK + tl.arange(0, BK)
    return tl.load(value + source[:, None] * K + k[None, :],
                   active[:, None] & (k[None, :] < K), 0).to(tl.float32)


@triton.jit
def _quantize_row_tile(tile, amax):
    inv_scale = tl.where(amax > 0, 127.0 / amax, 0.0)
    return tl.inline_asm_elementwise(
        "cvt.rni.sat.s8.f32 $0, $1;", "=r,f", [tile * inv_scale[:, None]],
        dtype=tl.int32, is_pure=True, pack=1,
    ).to(tl.int8)


@triton.jit
def _store_row_int8(value, scratch, row, source, active, rows,
                    K: tl.constexpr, ROWS: tl.constexpr, PACKED: tl.constexpr):
    codes, scales = _row_int8_buffers(scratch, rows, K)
    # Packed rows that fit in one tile can reuse the decoded values for quantization.
    bk: tl.constexpr = min(4096 if PACKED and K <= 4096 else 2048, triton.next_power_of_2(K))
    lane = tl.arange(0, bk)
    if bk < K:
        partial_max = tl.zeros((ROWS, bk), tl.float32)
        for block in tl.range(triton.cdiv(K, bk), loop_unroll_factor=1):
            tile = _load_int8_source(value, source, active, block, K, ROWS, bk, PACKED)
            partial_max = tl.maximum(partial_max, tl.abs(tile), propagate_nan=tl.PropagateNan.NONE)
        amax = tl.max(partial_max, 1)
        for block in tl.range(triton.cdiv(K, bk), loop_unroll_factor=1):
            k = block * bk + lane
            tile = _load_int8_source(value, source, active, block, K, ROWS, bk, PACKED)
            tl.store(codes + row[:, None] * K + k[None, :], _quantize_row_tile(tile, amax),
                     active[:, None] & (k[None, :] < K))
    else:
        tile = _load_int8_source(value, source, active, 0, K, ROWS, bk, PACKED)
        amax = tl.max(tl.abs(tile), 1)
        tl.store(codes + row[:, None] * K + lane[None, :], _quantize_row_tile(tile, amax),
                 active[:, None] & (lane[None, :] < K))
    tl.store(scales + row, amax / 127.0, active)


@triton.jit
def q6_k_unpack(value, weight, dense_value, dense_weight, tokens,
                N: tl.constexpr, K: tl.constexpr, PAIRED: tl.constexpr,
                ROWS: tl.constexpr = 8, CAST_BLOCK: tl.constexpr = 1024,
                AFFINE: tl.constexpr = False, MAX_TOKENS: tl.constexpr = 1,
                DIRECT_BF16: tl.constexpr = False):
    task = tl.program_id(0)
    weight_rows: tl.constexpr = N * (2 if PAIRED else 1)
    weight_tasks: tl.constexpr = triton.cdiv(weight_rows, ROWS) * (K // 256)
    if AFFINE:
        tl.static_assert(K % 256 == 0)
        # The shared BF16 launch envelope also covers the INT8 tasks.
        row_batch: tl.constexpr = max(1, (ROWS * 256) // triton.next_power_of_2(K))
        packed_tasks: tl.constexpr = triton.cdiv(weight_rows, row_batch)
        token_batch: tl.constexpr = 4
        if tokens >= 256:
            if task < packed_tasks:
                row = task * row_batch + tl.arange(0, row_batch)
                source = row // 2 + (row % 2) * N if PAIRED else row
                _store_row_int8(weight, dense_weight, row, source, row < weight_rows, weight_rows,
                                K, row_batch, True)
            else:
                base_tok = (task - packed_tasks) * token_batch
                if base_tok < tokens:
                    row = base_tok + tl.arange(0, token_batch)
                    _store_row_int8(value, dense_value, row, row, row < tokens, tokens, K, token_batch, False)
            return
    if task < weight_tasks:
        block = task % (K // 256)
        row = task // (K // 256) * ROWS + tl.arange(0, ROWS)
        # Publish paired gate/up columns next to each other for the epilogue.
        source = row // 2 + (row % 2) * N if PAIRED else row
        w = _q6_k_decode_tile(weight, source, row < weight_rows, block, K, ROWS, 256)
        k = block * 256 + tl.arange(0, 256)
        tl.store(dense_weight + row[:, None] * K + k[None, :], w, row[:, None] < weight_rows)
    elif not DIRECT_BF16:
        i = (task - weight_tasks) * CAST_BLOCK + tl.arange(0, CAST_BLOCK)
        x = tl.load(value + i, i < tokens * K, 0)
        tl.store(dense_value.to(tl.pointer_type(tl.bfloat16)) + i, x.to(tl.bfloat16), i < tokens * K)


@triton.jit
def _multiply_row_int8(value, weight, m, n, tokens, N: tl.constexpr, K: tl.constexpr,
                       MAX_TOKENS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                       BK: tl.constexpr):
    a, a_scale = _row_int8_buffers(value, tokens, K)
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
def _store_projection(output, m, n, values, tokens, N: tl.constexpr, column_start, TILE_N: tl.constexpr,
                      SPLIT_OUTPUTS, SPLIT_RANGES: tl.constexpr):
    active = m[:, None] < tokens
    if SPLIT_RANGES is not None:
        for i in tl.static_range(len(SPLIT_RANGES)):
            lo, hi = SPLIT_RANGES[i]
            if (column_start < hi) & (column_start + TILE_N > lo):
                tl.store(SPLIT_OUTPUTS[i] + m[:, None] * (hi - lo) + (n[None, :] - lo),
                         values, active & (n[None, :] >= lo) & (n[None, :] < hi))
    else:
        tl.store(output + m[:, None] * N + n[None, :], values, active & (n[None, :] < N))


@triton.jit
def q6_k_mma(
    value, weight, output, tokens, task,
    N: tl.constexpr, K: tl.constexpr, PAIRED: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    STAGES: tl.constexpr, GROUP_M: tl.constexpr,
    AFFINE: tl.constexpr = False, MAX_TOKENS: tl.constexpr = 1,
    SPLIT_OUTPUTS=None, SPLIT_RANGES: tl.constexpr = None,
    BF16_SOURCE=None,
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
    column_start = tile_n * outputs_per_tile
    n = column_start + column // (2 if PAIRED else 1)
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
            _store_projection(output, m, n, result, tokens, N, column_start, outputs_per_tile,
                              SPLIT_OUTPUTS, SPLIT_RANGES)
        return
    value = value.to(tl.pointer_type(tl.bfloat16)) if BF16_SOURCE is None else BF16_SOURCE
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
                    x = tl.load(value + mh[:, None] * K + k[None, :], mh[:, None] < tokens, 0).to(tl.bfloat16)
                    w = tl.trans(tl.load(weight + row[:, None] * K + k[None, :], n[:, None] < N, 0))
                    acc = tl.dot(x, w, acc)
                if PAIRED:
                    gate, up = tl.split(acc.reshape(64, outputs_per_tile, 2))
                    acc = (gate * tl.sigmoid(gate)) * up
                    out_n = tile_n * outputs_per_tile + tl.arange(0, outputs_per_tile)
                    tl.store(output + mh[:, None] * N + out_n[None, :], acc,
                             (mh[:, None] < tokens) & (out_n[None, :] < N))
                else:
                    _store_projection(output, mh, n, acc, tokens, N, column_start, outputs_per_tile,
                                      SPLIT_OUTPUTS, SPLIT_RANGES)
        return
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for block in tl.range(K // BLOCK_K, num_stages=STAGES):
        k = block * BLOCK_K + tl.arange(0, BLOCK_K)
        x = tl.load(value + m[:, None] * K + k[None, :], m[:, None] < tokens, 0).to(tl.bfloat16)
        w = tl.trans(tl.load(weight + row[:, None] * K + k[None, :], n[:, None] < N, 0))
        acc = tl.dot(x, w, acc)
    if PAIRED:
        gate, up = tl.split(acc.reshape(BLOCK_M, outputs_per_tile, 2))
        acc = (gate * tl.sigmoid(gate)) * up
    out_n = tile_n * outputs_per_tile + tl.arange(0, outputs_per_tile)
    _store_projection(output, m, out_n, acc, tokens, N, column_start, outputs_per_tile,
                      SPLIT_OUTPUTS, SPLIT_RANGES)
