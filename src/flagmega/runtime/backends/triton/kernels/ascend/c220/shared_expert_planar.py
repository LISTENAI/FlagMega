# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
# Triton JIT parameters and constexpr names follow the generated launch ABI.
"""Tile-major Q4_0 projection shared by the Ascend expert kernels."""

import triton
import triton.language as tl

from flagmega.runtime.backends.triton.kernels.ascend.c220.extensions import extract_slice
from flagmega.runtime.backends.triton.kernels.ascend.c220.small_block_proj import planar_q4_source
from flagmega.runtime.backends.triton.kernels.ascend.c220.vocab_gemv import f16_q4_0_accumulate


@triton.jit
def shared_expert_source(source, K: tl.constexpr, FP16_CODES: tl.constexpr, CENTERED: tl.constexpr = False):
    lo, hi = planar_q4_source(source, K)
    if CENTERED:
        return lo, hi * 0.0625, tl.zeros((lo.shape[0],), tl.float32)
    # A packed byte holds low + 16 * high. Use a single high-nibble
    # extraction and fold the Q4_0 zero point into the activation.
    bias = -8.0 * tl.sum(lo + hi, 1)
    if FP16_CODES:
        # The two FP16 operands both include a bias of 256. The second
        # operand retains the high digit scaled by 16.
        delta = hi * 0.0625 - lo
        bias -= 16.0 * tl.sum(hi, 1)
    else:
        delta = hi - 16.0 * lo
    return lo, delta, bias


@triton.jit
def shared_expert_chunk(lo, hi, bias, codes, scales, start,
                        BN: tl.constexpr, BK: tl.constexpr, FP16_CODES: tl.constexpr,
                        CENTERED: tl.constexpr):
    GROUPS: tl.constexpr = BK // 32
    columns = tl.arange(0, BN)
    lanes = start // 2 + tl.arange(0, BK // 2)
    blocks = start // 32 + tl.arange(0, GROUPS)
    packed = tl.load(codes + lanes[:, None] * BN + columns[None, :])
    scale = tl.load(scales + blocks[:, None] * BN + columns[None, :]).to(tl.float32)
    xlo = extract_slice(lo, (start // 32, 0), (GROUPS, 16), (1, 1)).reshape((BK // 2, 1))
    xhi = extract_slice(hi, (start // 32, 0), (GROUPS, 16), (1, 1)).reshape((BK // 2, 1))
    if FP16_CODES:
        # The low nibble occupies bits 2–5 of the FP16 mantissa.
        high = (packed.to(tl.uint16, bitcast=True) & 0xffc0).to(tl.float16, bitcast=True)
    else:
        high = packed.to(tl.int16) >> 4
    if CENTERED:
        # The FP16 differences are exact. Center both nibbles before widening
        # the products, with the high activation already divided by 16.
        packed = (packed - high) - tl.full((), 8.0, tl.float16)
        high -= tl.full((), 384.0, tl.float16)
    products = tl.fma(packed.to(tl.float32), xlo, high.to(tl.float32) * xhi)
    sums = tl.sum(products.reshape((GROUPS, 16, BN)), 1)
    if not CENTERED:
        sums += extract_slice(bias, (start // 32,), (GROUPS,), (1,))[:, None]
    return sums, scale


@triton.jit
def shared_expert_tile(lo, hi, bias, weight, rows, N: tl.constexpr, K: tl.constexpr,
                       BN: tl.constexpr, BK: tl.constexpr, FP16_CODES: tl.constexpr,
                       CENTERED: tl.constexpr = False):
    GROUPS: tl.constexpr = BK // 32
    if FP16_CODES:
        weight = weight.to(tl.pointer_type(tl.float16))
    scales = (weight + N * (K // 2)).to(tl.pointer_type(tl.float16))
    codes = weight + rows * (K // 2)
    scales = scales + rows * (K // 32)
    if K == BK:
        sums, scale = shared_expert_chunk(lo, hi, bias, codes, scales, 0, BN, BK, FP16_CODES, CENTERED)
        acc = sums * scale
    else:
        acc = tl.zeros((GROUPS, BN), tl.float32)
        for start in tl.range(0, K, BK, num_stages=1 if FP16_CODES else 2):
            sums, scale = shared_expert_chunk(lo, hi, bias, codes, scales, start, BN, BK, FP16_CODES, CENTERED)
            acc = tl.fma(sums, scale, acc)
    return tl.sum(acc, 0)


@triton.jit
def shared_expert_split_k(source, weight, tile, split, N: tl.constexpr, K: tl.constexpr,
                         BN: tl.constexpr, SPLITS: tl.constexpr):
    GROUPS: tl.constexpr = K // 32
    SPAN: tl.constexpr = triton.cdiv(GROUPS, SPLITS)
    LAST: tl.constexpr = (GROUPS - 1) % SPAN + 1
    BLOCK: tl.constexpr = min(8, LAST & -LAST)
    start = split * SPAN
    count = tl.minimum(SPAN, GROUPS - start)
    lane = tl.arange(0, triton.next_power_of_2(SPAN))
    offsets = (start + lane[:, None]) * 32 + tl.arange(0, 16)[None, :]
    # An interior split can load a full code block past its K range. The
    # activation mask zeros those lanes, and the final split ends on a full block.
    lo = tl.load(source + offsets, lane[:, None] < count, 0)
    hi = tl.load(source + offsets + 16, lane[:, None] < count, 0)
    return f16_q4_0_accumulate(lo, hi, weight, tile, start, count, K, N, BN, BLOCK)
