# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import triton
import triton.language as tl
from triton.experimental.tle.language import gpu

from flagmega.runtime.backends.triton.kernels.portable.ggml_dequant import q8_1_quantize


@triton.jit
def collapse_q8(norm, up, mixed, packed, token, start, WIDTH: tl.constexpr, COUNT: tl.constexpr,
                SCALE: tl.constexpr, TILE: tl.constexpr, WARPS: tl.constexpr):
    layout: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [WARPS, 1], [1, 0])
    groups: tl.constexpr = gpu.SlicedEncoding(1, layout)
    lanes: tl.constexpr = gpu.SlicedEncoding(0, layout)
    group = start // 32 + gpu.set_layout(tl.arange(0, TILE // 32), groups)
    lane = gpu.set_layout(tl.arange(0, 32), lanes)
    col = group[:, None] * 32 + lane[None, :]
    accum = gpu.set_layout(tl.full((TILE // 32, 32), 0.0, tl.float32), layout)
    for stream in tl.static_range(COUNT):
        offset = (token * COUNT + stream) * WIDTH + col
        value = tl.load(norm + offset)
        logit = tl.load(up + offset)
        accum += value * (1.0 / (1.0 + tl.exp(-logit)))
    value = accum * SCALE
    tl.store(mixed + token * WIDTH + col, value)
    codes, scales = q8_1_quantize(value, TILE, False)
    row = packed + token * (WIDTH // 32 * 36)
    tl.store(row + col, codes.to(tl.int8).to(tl.uint8))
    tl.store((row + WIDTH).to(tl.pointer_type(tl.float32)) + group, scales)
