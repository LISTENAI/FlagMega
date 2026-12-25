# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Two-tap causal grouped convolution and standard RMS normalization."""

import triton as tr
import triton.language as tl
from triton.experimental.tle.language import gpu


@tr.jit
def rmsnorm_bf16(X, W, Y, H: tl.constexpr, EPS: tl.constexpr = 1e-6):
    t = tl.program_id(0)
    c = tl.arange(0, H)
    x = tl.load(X + t * H + c).to(tl.float32)
    w = tl.load(W + c).to(tl.float32)
    y = x * tl.rsqrt(tl.sum(x * x, 0) / H + EPS) * w
    tl.store(Y + t * H + c, y)


@tr.jit
def _convolve(X, Dynamic, Base, t, c, H: tl.constexpr, GROUP: tl.constexpr, SIDE: tl.constexpr):
    groups: tl.constexpr = H // GROUP
    offset = t * 4 * groups + SIDE * 2 * groups + c // GROUP
    base = Base + SIDE * 2 * H + c
    a = tl.load(base).to(tl.float32) + tl.load(Dynamic + offset)
    b = tl.load(base + H).to(tl.float32) + tl.load(Dynamic + offset + groups)
    x = tl.load(X + t * H + c).to(tl.float32)
    past = tl.load(X + (t - 1) * H + c, t > 0, 0).to(tl.float32)
    return a * x + b * past


@tr.jit
def dyn_conv2_bf16(X, Dynamic, Base, Out, H: tl.constexpr, GROUP: tl.constexpr, BLOCK: tl.constexpr):
    t = tl.program_id(0)
    lane = gpu.set_layout(tl.arange(0, BLOCK), gpu.BlockEncoding([2], [32], [4], [0]))
    c = tl.program_id(1) * BLOCK + lane
    tl.store(Out + t * H + c, _convolve(X, Dynamic, Base, t, c, H, GROUP, 0))


@tr.jit
def dyn_conv2_add(X, Dynamic, Base, Residual, H: tl.constexpr, GROUP: tl.constexpr, BLOCK: tl.constexpr):
    t = tl.program_id(0)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    ptr = Residual + t * H + c
    delta = _convolve(X, Dynamic, Base, t, c, H, GROUP, 1)
    tl.store(ptr, tl.load(ptr) + delta)


@tr.jit
def dyn_conv2_add_norm(X, Dynamic, Base, Residual, W, Out, Planes, Scales,
                        H: tl.constexpr, GROUP: tl.constexpr, SKIP_ANCHOR: tl.constexpr = False):
    t = tl.program_id(0)
    c = tl.arange(0, H)
    ptr = Residual + t * H + c
    updated = tl.load(ptr) + _convolve(X, Dynamic, Base, t, c, H, GROUP, 1)
    tl.store(ptr, updated)
    scale = tl.rsqrt(tl.sum(updated * updated, 0) / H + 1e-6)
    w = tl.load(W + c).to(tl.float32)
    norm = updated * scale * w
    if SKIP_ANCHOR:
        if t > 0:
            row = t - 1
            tl.store(Out + row * H + c, norm)
            magnitude = tl.max(tl.abs(norm), 0)
            exponent = (magnitude.to(tl.uint32, bitcast=True) & 0x7f800000).to(tl.float32, bitcast=True)
            step = tl.where(exponent > 0.0, exponent * (1.0 / 1024.0), 1.0)
            scaled = norm / step
            hi = scaled.to(tl.float16)
            lo = (scaled - hi.to(tl.float32)).to(tl.float16)
            tl.store(Planes + row * H + c, hi)
            tl.store(Planes + (row + 8) * H + c, lo)
            tl.store(Scales + row, step)
    else:
        tl.store(Out + t * H + c, norm)


@tr.jit
def embed_block(Table, Mask, Anchor, Out, NormW, Norm, H: tl.constexpr, GATHERED: tl.constexpr):
    row = tl.program_id(0)
    c = tl.arange(0, H)
    if row == 0:
        token = 0 if GATHERED else tl.load(Anchor)
        x = tl.load(Table + token.to(tl.int64) * H + c)
    else:
        x = tl.load(Mask + c)
    x = x.to(tl.float32)
    tl.store(Out + row * H + c, x)
    w = tl.load(NormW + c).to(tl.float32)
    y = x * tl.rsqrt(tl.sum(x * x, 0) / H + 1e-6) * w
    tl.store(Norm + row * H + c, y)
