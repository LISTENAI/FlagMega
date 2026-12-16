# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton device implementation for NVIDIA router logits."""

import triton
import triton.language as tl
from triton.language.extra.cuda import num_warps

from flagmega.ir.ops.nn.moe.fp32_router_logits import INPUT_ALIGNMENT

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
