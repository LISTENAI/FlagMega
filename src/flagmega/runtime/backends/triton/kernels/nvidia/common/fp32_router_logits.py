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
    accumulator = tl.zeros((BLOCK_K,), dtype=tl.float32)
    for start in tl.range(0, K, BLOCK_K, loop_unroll_factor=4):
        if MASKED_K:
            mask = (start + lane_k) < K
            x = tl.load(activation + start + lane_k, mask, other=0.0)
            w = tl.load(weights_row + start + lane_k, mask, other=0.0, eviction_policy="evict_first")
        else:
            x = tl.load(activation + start + lane_k)
            w = tl.load(weights_row + start + lane_k, eviction_policy="evict_first")
        # Inline PTX expects FP32 register contents. Convert BF16 weights
        # before the non-FTZ multiply that preserves the store/reload rounding.
        products = tl.inline_asm_elementwise(
            "mul.rn.f32 $0, $1, $2;", "=f,f,f", [x.to(tl.float32), w.to(tl.float32)],
            dtype=tl.float32, is_pure=True, pack=1,
        )
        accumulator += products
    tl.store(result + expert, tl.sum(accumulator, axis=0))


_ROUTER_ROWS = tl.constexpr(
    gpu.BlockEncoding([1, 8], [1, 32], [4, 1], [1, 0])
)


@triton.jit
def router_four_rows_k256(activation, weights, result, K: tl.constexpr):
    tl.static_assert(num_warps() == 4 and K % 256 == 0)
    row_layout: tl.constexpr = gpu.SlicedEncoding(1, _ROUTER_ROWS)
    expert = 4 * tl.program_id(0) + tl.arange(0, 4)
    k = tl.arange(0, 256)
    address = gpu.set_layout(expert[:, None].to(tl.int64) * K + k[None, :], _ROUTER_ROWS)
    activation = tl.multiple_of(activation, _INPUT_ALIGNMENT)
    weights = tl.multiple_of(weights, _INPUT_ALIGNMENT)
    accumulator = gpu.set_layout(tl.zeros((4, 256), tl.float32), _ROUTER_ROWS)
    for start in tl.range(0, K, 256, loop_unroll_factor=4):
        x = tl.load(activation + start + k).to(tl.float32)
        w = tl.load(weights + start + address, eviction_policy="evict_first").to(tl.float32)
        products = tl.inline_asm_elementwise(
            "mul.rn.f32 $0, $1, $2;", "=f,f,f", [x[None, :], w],
            dtype=tl.float32, is_pure=True, pack=1,
        )
        accumulator += products
    tl.store(result + gpu.set_layout(expert, row_layout), tl.sum(accumulator, axis=1))
