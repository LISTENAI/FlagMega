# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
# Triton JIT parameters and constexpr names follow the generated launch ABI.
"""Ascend vector tiles for projections with native GGML weights."""

import triton
import triton.language as tl

from flagmega.runtime.backends.triton.kernels.ascend.c220.extensions import extension as al
from flagmega.runtime.backends.triton.kernels.ascend.c220.vocab_gemv import f16_q4_0_accumulate
from flagmega.runtime.backends.triton.kernels.portable.ggml_dequant import load_small_block_codes


@triton.jit
def wide_proj_source(source, K: tl.constexpr, BURST: tl.constexpr):
    block = tl.arange(0, triton.next_power_of_2(K // 32))
    if BURST:
        # Group activations by nibble position in each two-byte payload word.
        lane = tl.arange(0, 8)
        x = source + block[:, None] * 32 + lane[None, :] * 2
        active = block[:, None] < K // 32
        return (tl.load(x, active, 0.0).to(tl.float32), tl.load(x + 1, active, 0.0).to(tl.float32),
                tl.load(x + 16, active, 0.0).to(tl.float32), tl.load(x + 17, active, 0.0).to(tl.float32))
    else:
        lane = tl.arange(0, 32)
        return tl.load(source + block[:, None] * 32 + lane[None, :],
                       block[:, None] < K // 32, 0.0).to(tl.float32)


@triton.jit
def wide_q4_burst_dot(x0, x1, x2, x3, weight, row_offsets, row_mask, K: tl.constexpr):
    TILE_N: tl.constexpr = row_offsets.shape[0]
    BLOCKS: tl.constexpr = 32 if K % 1024 == 0 else 16
    # Each Q4_0 block has one FP16 scale followed by eight packed words.
    WORDS: tl.constexpr = 9
    BURST_WORDS: tl.constexpr = triton.next_power_of_2(BLOCKS * WORDS)
    word_lane = tl.arange(0, BURST_WORDS)
    block_lane = tl.arange(0, BLOCKS)
    packed_lane = tl.arange(0, BLOCKS * 8)
    scale_index = tl.broadcast_to((block_lane * WORDS)[None, :], (TILE_N, BLOCKS))
    code_index = (packed_lane >> 3) * WORDS + 1 + (packed_lane & 7)
    code_index = tl.broadcast_to(code_index[None, :], (TILE_N, BLOCKS * 8))
    weight_f16 = weight.to(tl.pointer_type(tl.float16))
    acc = tl.zeros((TILE_N, BLOCKS), tl.float32)
    for start in tl.range(0, K // 32, BLOCKS):
        words = tl.load(
            weight_f16 + (row_offsets[:, None] >> 1) + start * WORDS + word_lane[None, :],
            row_mask[:, None] & (word_lane[None, :] < BLOCKS * WORDS), other=0.0,
        )
        scales = tl.gather(words, scale_index, 1).to(tl.float32)
        codes = tl.reshape(tl.gather(words, code_index, 1), (TILE_N, BLOCKS, 8)).to(tl.int16, bitcast=True)
        even_low = ((codes & 15) - 8).to(tl.float32)
        odd_low = (((codes >> 8) & 15) - 8).to(tl.float32)
        even_high = (((codes >> 4) & 15) - 8).to(tl.float32)
        odd_high = (((codes >> 12) & 15) - 8).to(tl.float32)
        even_x = al.extract_slice(x0, (start, 0), (BLOCKS, 8), (1, 1))
        odd_x = al.extract_slice(x1, (start, 0), (BLOCKS, 8), (1, 1))
        even_x_high = al.extract_slice(x2, (start, 0), (BLOCKS, 8), (1, 1))
        odd_x_high = al.extract_slice(x3, (start, 0), (BLOCKS, 8), (1, 1))
        products = (even_low * even_x[None, :, :] + odd_low * odd_x[None, :, :]
                    + even_high * even_x_high[None, :, :] + odd_high * odd_x_high[None, :, :])
        acc += scales * tl.sum(products, 2)
    return tl.sum(acc, 1)


@triton.jit
def wide_proj_dot(activation, weight, row_offsets, row_mask, K: tl.constexpr, Q4: tl.constexpr):
    TILE_N: tl.constexpr = row_offsets.shape[0]
    BLOCKS: tl.constexpr = min(8, triton.next_power_of_2(K // 32))
    acc = tl.zeros((TILE_N, BLOCKS), tl.float32)
    for start in tl.range(0, K // 32, BLOCKS):
        blocks = start + tl.arange(0, BLOCKS)
        scales, codes = load_small_block_codes(weight, row_offsets, blocks, row_mask, blocks < K // 32, Q4)
        if Q4:
            lo = al.extract_slice(activation, (start, 0), (BLOCKS, 16), (1, 1))
            hi = al.extract_slice(activation, (start, 16), (BLOCKS, 16), (1, 1))
            products = ((codes & 15) - 8).to(tl.float32) * lo[None, :, :]
            products += ((codes >> 4) - 8).to(tl.float32) * hi[None, :, :]
        else:
            values = al.extract_slice(activation, (start, 0), (BLOCKS, 32), (1, 1))
            products = codes.to(tl.float32) * values[None, :, :]
        acc += scales * tl.sum(products, 2)
    return tl.sum(acc, 1)


@triton.jit
def planar_q4_source(source, K: tl.constexpr):
    block = tl.arange(0, triton.next_power_of_2(K // 32))
    lane = tl.arange(0, 32)
    activation = tl.load(source + block[:, None] * 32 + lane[None, :],
                         block[:, None] < K // 32, 0.0).to(tl.float32)
    lo = al.extract_slice(activation, (0, 0), (block.shape[0], 16), (1, 1))
    hi = al.extract_slice(activation, (0, 16), (block.shape[0], 16), (1, 1))
    return lo, hi


@triton.jit
def planar_q4_activation(lo, hi, start, GROUPS: tl.constexpr):
    xlo = al.extract_slice(lo, (start // 32, 0), (GROUPS, 16), (1, 1))
    xhi = al.extract_slice(hi, (start // 32, 0), (GROUPS, 16), (1, 1))
    return tl.reshape(xlo, (GROUPS * 16,)), tl.reshape(xhi, (GROUPS * 16,))


@triton.jit
def planar_q4_k_major(lo, hi, weight, tile_start, N: tl.constexpr, K: tl.constexpr,
                      BN: tl.constexpr, BK: tl.constexpr, EXPAND_SCALES: tl.constexpr,
                      STAGES: tl.constexpr = None, FP16_CODES: tl.constexpr = False):
    """Reduce a tile whose packed bytes and FP16 headers are contiguous along N."""
    GROUPS: tl.constexpr = BK // 32
    if FP16_CODES:
        return f16_q4_0_accumulate(lo, hi, weight, tile_start // BN, 0, K // 32, K, N, BN, GROUPS)
    col = tl.arange(0, BN)
    code_tile = weight + tile_start * (K // 2) + col[None, :]
    scale_base = (weight + N * (K // 2)).to(tl.pointer_type(tl.float16))
    scale_tile = scale_base + tile_start * (K // 32) + col[None, :]
    acc = tl.zeros((BK // 2, BN), tl.float32) if EXPAND_SCALES else tl.zeros((GROUPS, BN), tl.float32)
    for start in tl.range(0, K, BK, num_stages=STAGES):
        lane = start // 2 + tl.arange(0, BK // 2)
        block = start // 32 + tl.arange(0, GROUPS)
        codes = tl.load(code_tile + lane[:, None] * BN).to(tl.int16)
        scale = tl.load(scale_tile + block[:, None] * BN).to(tl.float32)
        xlo, xhi = planar_q4_activation(lo, hi, start, GROUPS)
        products = ((codes & 15) - 8).to(tl.float32) * xlo[:, None]
        products = tl.fma(((codes >> 4) - 8).to(tl.float32), xhi[:, None], products)
        if EXPAND_SCALES:
            expanded = tl.reshape(tl.broadcast_to(scale[:, None, :], (GROUPS, 16, BN)), (BK // 2, BN))
            acc = tl.fma(products, expanded, acc)
        else:
            acc = tl.fma(tl.sum(tl.reshape(products, (GROUPS, 16, BN)), 1), scale, acc)
    return tl.sum(acc, 0)


@triton.jit
def planar_q4_matrix(lo, hi, weight, rows, active, N: tl.constexpr, K: tl.constexpr,
                     BK: tl.constexpr, ROW_PLANAR: tl.constexpr, STAGES: tl.constexpr = None):
    """Compute masked tails and narrow projections from dense planar rows."""
    BN: tl.constexpr = rows.shape[0]
    GROUPS: tl.constexpr = BK // 32
    if ROW_PLANAR:
        code_row = weight + rows[:, None] * (K // 2 + K // 16)
        scale_row = (code_row + K // 2).to(tl.pointer_type(tl.float16))
    else:
        code_row = weight + rows[:, None] * (K // 2)
        scale_base = (weight + N * (K // 2)).to(tl.pointer_type(tl.float16))
        scale_row = scale_base + rows[:, None] * (K // 32)
    acc = tl.zeros((BN, BK // 2), tl.float32)
    for start in tl.range(0, K, BK, num_stages=STAGES):
        lane = start // 2 + tl.arange(0, BK // 2)
        block = start // 32 + tl.arange(0, GROUPS)
        codes = tl.load(code_row + lane[None, :], active[:, None], 0).to(tl.int16)
        scale = tl.load(scale_row + block[None, :], active[:, None], 0).to(tl.float32)
        xlo, xhi = planar_q4_activation(lo, hi, start, GROUPS)
        products = ((codes & 15) - 8).to(tl.float32) * xlo[None, :]
        products = tl.fma(((codes >> 4) - 8).to(tl.float32), xhi[None, :], products)
        expanded = tl.reshape(tl.broadcast_to(scale[:, :, None], (BN, GROUPS, 16)), (BN, BK // 2))
        acc = tl.fma(products, expanded, acc)
    return tl.sum(acc, 1)
