# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Warp-row FP32 projections over a bounded group of active tokens."""

import triton
import triton.language as tl
from triton.experimental.tle.language import gpu

from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120 import pdl


@triton.jit
def _warp_dot(x, weights, out, first_token, tokens, N: tl.constexpr, K: tl.constexpr, ROWS: tl.constexpr,
              BK: tl.constexpr, VEC: tl.constexpr, COUNT: tl.constexpr, split_outputs, SPLITS: tl.constexpr):
    layout: tl.constexpr = gpu.BlockEncoding([1, VEC], [1, 32], [ROWS, 1], [1, 0])
    k_offset = gpu.set_layout(tl.arange(0, BK), gpu.SlicedEncoding(0, layout))
    task = tl.program_id(0) % tl.cdiv(N, ROWS)
    row = task * ROWS + gpu.set_layout(tl.arange(0, ROWS), gpu.SlicedEncoding(1, layout))
    valid = row < N
    acc = ()
    for _ in tl.static_range(COUNT):
        acc += (gpu.set_layout(tl.zeros((ROWS, BK), tl.float32), layout),)
    for start in range(tl.cdiv(K, BK)):
        k = start * BK + k_offset
        w = tl.load(weights + row[:, None] * K + k[None, :], valid[:, None] & (k[None, :] < K), 0.).to(tl.float32)
        updated = ()
        for offset in tl.static_range(COUNT):
            token = first_token + offset
            activation = tl.load(x + token * K + k, (token < tokens) & (k < K), 0.)
            updated += (tl.fma(activation[None, :], w, acc[offset]),)
        acc = updated
    for offset in tl.static_range(COUNT):
        token = first_token + offset
        value = tl.sum(acc[offset], 1)
        if out is not None:
            tl.store(out + token * N + row, value, (token < tokens) & valid)
        for i in tl.static_range(len(SPLITS)):
            first, last = SPLITS[i]
            tl.store(split_outputs[i] + token * (last - first) + row - first, value,
                     (token < tokens) & (row >= first) & (row < last))


@triton.jit(do_not_specialize=["tokens"])
def router_warp_fma(x, weights, out, tokens, N: tl.constexpr, K: tl.constexpr, ROWS: tl.constexpr,
                    BK: tl.constexpr, VEC: tl.constexpr, TOKEN_TILE: tl.constexpr, PDL: tl.constexpr,
                    split_outputs=(), SPLITS: tl.constexpr = ()):
    """Keep each token's FP32 accumulation and reduction order independent of the window."""
    first = tl.program_id(0) // tl.cdiv(N, ROWS) * TOKEN_TILE
    if first >= tokens:
        return
    if PDL:
        pdl.wait()
    if tokens - first <= 2:
        _warp_dot(x, weights, out, first, tokens, N, K, ROWS, BK, VEC, 2, split_outputs, SPLITS)
    else:
        _warp_dot(x, weights, out, first, tokens, N, K, ROWS, BK, VEC, TOKEN_TILE, split_outputs, SPLITS)
    if PDL:
        pdl.launch_dependents()
