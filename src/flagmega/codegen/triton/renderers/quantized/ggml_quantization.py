# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Operand arithmetic for packed GGML matrix-vector products."""

import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def q8_1_quantize(value, width: tl.constexpr, FP32: tl.constexpr):
    lanes = tl.reshape(value, (width // 32, 32))
    maximum = tl.max(tl.abs(lanes), 1)
    if FP32:
        inverse = tl.div_rn(127.0, tl.where(maximum > 0.0, maximum, 1.0))
        scale = tl.where(maximum > 0.0, tl.div_rn(1.0, inverse), 0.0)
        normalized = lanes * inverse[:, None]
    else:
        scale = maximum * (1.0 / 127.0)
        normalized = lanes / tl.where(scale > 0.0, scale, 1.0)[:, None]
        scale = scale.to(tl.float16).to(tl.float32)
    return libdevice.round(normalized), scale


@triton.jit
def q8_1_dequantize(value, width: tl.constexpr, FP32: tl.constexpr = False):
    codes, scale = q8_1_quantize(value, width, FP32)
    return tl.reshape(codes * scale[:, None], (width,))


@triton.jit
def q8_1_dequantize_1d_128(value, group, FP32: tl.constexpr = False):
    """Dequantize four Q8_1 groups while preserving the input slice layout."""
    absolute = tl.abs(value)
    m0 = tl.max(tl.where(group == 0, absolute, 0.0), axis=0)
    m1 = tl.max(tl.where(group == 1, absolute, 0.0), axis=0)
    m2 = tl.max(tl.where(group == 2, absolute, 0.0), axis=0)
    m3 = tl.max(tl.where(group == 3, absolute, 0.0), axis=0)
    maximum = tl.where(group == 0, m0, tl.where(group == 1, m1, tl.where(group == 2, m2, m3)))
    if FP32:
        inverse = tl.div_rn(127.0, tl.where(maximum > 0.0, maximum, 1.0))
        scale = tl.where(maximum > 0.0, tl.div_rn(1.0, inverse), 0.0)
        normalized = value * inverse
    else:
        scale = maximum * (1.0 / 127.0)
        normalized = value / tl.where(scale > 0.0, scale, 1.0)
        scale = scale.to(tl.float16).to(tl.float32)
    return libdevice.round(normalized) * scale
