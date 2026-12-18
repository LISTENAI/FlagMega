# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
# Triton JIT parameters and constexpr names follow the generated launch ABI.
"""Triton device implementation for NVIDIA router logits."""

import triton
import triton.language as tl
from triton.experimental.tle.language import gpu
from triton.language.extra.cuda import num_warps

from flagmega.ir.schemas.router_layout import INPUT_ALIGNMENT

_INPUT_ALIGNMENT = tl.constexpr(INPUT_ALIGNMENT)


@triton.jit
def router_row_k256(activation, weights, result, K: tl.constexpr, BLOCK_K: tl.constexpr,
                    MASKED_K: tl.constexpr = False):
    tl.static_assert(num_warps() == 4, "FP32 router logits require a four-warp reduction")
    expert = tl.program_id(0)
    activation = tl.multiple_of(activation, _INPUT_ALIGNMENT)
    if K % _INPUT_ALIGNMENT == 0:
        weights = tl.multiple_of(weights, _INPUT_ALIGNMENT)
    weights_row = weights + expert.to(tl.int64) * K
    lane_k = tl.arange(0, BLOCK_K)
    accumulator = tl.full((), 0.0, tl.float32)
    for start in tl.range(0, K, BLOCK_K):
        if MASKED_K:
            mask = (start + lane_k) < K
            x = tl.load(activation + start + lane_k, mask, other=0.0)
            w = tl.load(weights_row + start + lane_k, mask, other=0.0)
        else:
            x = tl.load(activation + start + lane_k)
            w = tl.load(weights_row + start + lane_k)
        # An explicit non-FTZ, non-contractible round-to-nearest multiply
        # preserves the old store/reload boundary, including subnormals.
        products = tl.inline_asm_elementwise(
            "mul.rn.f32 $0, $1, $2;", "=f,f,f", [x, w], dtype=tl.float32, is_pure=True, pack=1,
        )
        accumulator += tl.sum(products, axis=0)
    tl.store(result + expert, accumulator)


_ROUTER_ROWS = tl.constexpr(
    gpu.BlockEncoding([1, 1, 1, 1, 2], [1, 1, 1, 32, 1], [4, 1, 1, 1, 1], [4, 3, 2, 1, 0])
)


@triton.jit
def router_four_rows_k256(activation, weights, result, K: tl.constexpr):
    tl.static_assert(num_warps() == 4 and K % 256 == 0)
    row_layout: tl.constexpr = gpu.SlicedEncoding(1, gpu.SlicedEncoding(1, gpu.SlicedEncoding(
        3, gpu.SlicedEncoding(4, _ROUTER_ROWS)
    )))
    expert = 4 * tl.program_id(0) + tl.arange(0, 4)
    k = (128 * tl.arange(0, 2)[:, None, None, None] + 64 * tl.arange(0, 2)[None, :, None, None]
         + 2 * tl.arange(0, 32)[None, None, :, None] + tl.arange(0, 2)[None, None, None, :])
    address = gpu.set_layout(expert[:, None, None, None, None].to(tl.int64) * K + k[None, :, :, :, :],
                             _ROUTER_ROWS)
    activation = tl.multiple_of(activation, _INPUT_ALIGNMENT)
    weights = tl.multiple_of(weights, _INPUT_ALIGNMENT)
    accumulator = gpu.set_layout(tl.full((4,), 0.0, tl.float32), row_layout)
    for start in tl.range(0, K, 256, loop_unroll_factor=2):
        x = tl.load(activation + start + k).to(tl.float32)
        w = tl.load(weights + start + address).to(tl.float32)
        products = tl.inline_asm_elementwise(
            "mul.rn.f32 $0, $1, $2;", "=f,f,f", [x[None, :, :, :, :], w],
            dtype=tl.float32, is_pure=True, pack=1,
        )
        # Reduce pairs and lanes first. The two chunk axes then preserve
        # the legacy cross-warp order (c0 + c2) + (c1 + c3).
        chunks = tl.sum(tl.sum(products, 4), 3)
        accumulator += tl.sum(tl.sum(chunks, 1), 1)
    tl.store(result + gpu.set_layout(expert, row_layout), accumulator)
