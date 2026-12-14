# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import triton
import triton.language as tl
import triton.experimental.tle.language as tle


@triton.jit
def _quantize_tile(X, Q, S, tensor_scale, tile_idx, GROUPS: tl.constexpr, BG: tl.constexpr,
                   WARPS: tl.constexpr, STORE_MULTIPLIER: tl.constexpr, EVEN_GROUPS: tl.constexpr):
    group = tile_idx * BG + tl.arange(0, BG)
    pair = tl.arange(0, 8)
    offset = group[:, None] * 8 + pair[None, :]
    mask = None if EVEN_GROUPS else group < GROUPS
    word_ptr = X.to(tl.pointer_type(tl.uint32)) + offset
    words = tl.load(word_ptr, None if EVEN_GROUPS else mask[:, None], None if EVEN_GROUPS else 0)
    lo = words.to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    hi = (words >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    vector_max = tl.max(tl.maximum(tl.abs(lo), tl.abs(hi)), 1)
    if STORE_MULTIPLIER:
        scale = tensor_scale * (vector_max * 0.16666666666666666)
    else:
        scale = tl.div_rn(vector_max, 6.0 * tensor_scale)
    bits = tl.inline_asm_elementwise(
        "{ .reg .b16 s; cvt.rn.satfinite.e4m3x2.f32 s, $1, $1; cvt.u32.u16 $0, s; }",
        constraints="=r,f", args=[scale], dtype=tl.uint32, is_pure=True, pack=1)
    s = bits.to(tl.uint8).to(tl.float8e4nv, bitcast=True)
    layout: tl.constexpr = tle.gpu.BlockEncoding([1, 4], [8, 4], [WARPS, 1], [1, 0])
    scale_layout: tl.constexpr = tle.gpu.SlicedEncoding(1, layout)
    tl.store(tle.gpu.set_layout(S + group, scale_layout), bits.to(tl.uint8), mask)
    s_f32 = s.to(tl.float32)
    if STORE_MULTIPLIER:
        reciprocal = tl.inline_asm_elementwise(
            "rcp.approx.ftz.f32 $0, $1;", constraints="=f,f", args=[s_f32],
            dtype=tl.float32, is_pure=True, pack=1)
        inv = tl.where(s_f32 != 0, tensor_scale * reciprocal, 0.0)
    else:
        denom = s_f32 * tensor_scale
        inv = tl.where(denom > 0, tl.div_rn(1.0, denom), 0.0)
    packed = tl.inline_asm_elementwise(
        "{ .reg .b8 p; cvt.rn.satfinite.e2m1x2.f32 p, $2, $1; mov.b32 $0, {p,p,p,p}; }",
        constraints="=r,f,f", args=[lo * inv[:, None], hi * inv[:, None]],
        dtype=tl.uint32, is_pure=True, pack=1).to(tl.uint8)
    tl.store(Q + offset, packed, None if EVEN_GROUPS else mask[:, None])


@triton.jit
def nvfp4_quantize_activation(X, A, Q, S, G, GROUPS: tl.constexpr, P: tl.constexpr,
                               BG: tl.constexpr, WARPS: tl.constexpr, STORE_MULTIPLIER: tl.constexpr = False,
                               NUM_CTAS: tl.constexpr = 0, TASK=None, CONTIGUOUS: tl.constexpr = False):
    task = (tl.program_id(0) if TASK is None else TASK).to(tl.int32)
    partial = tl.load(A + tl.arange(0, P))
    amax = tl.max(partial, 0)
    if STORE_MULTIPLIER:
        # The reference's PyTorch scalar / tensor performs reciprocal then multiply.
        tensor_scale = 2688.0 * tl.div_rn(1.0, tl.maximum(amax, 1e-12))
    else:
        tensor_scale = tl.maximum(tl.div_rn(amax, 2688.0), 1e-12)
    tl.store(G, tensor_scale, task == 0)

    NUM_TILES: tl.constexpr = (GROUPS + BG - 1) // BG
    EVEN_GROUPS: tl.constexpr = GROUPS % BG == 0
    STEP: tl.constexpr = NUM_CTAS if 0 < NUM_CTAS and NUM_CTAS < NUM_TILES else NUM_TILES
    if STEP == NUM_TILES:
        _quantize_tile(X, Q, S, tensor_scale, task, GROUPS, BG, WARPS, STORE_MULTIPLIER, EVEN_GROUPS)
    elif CONTIGUOUS:
        for tile_idx in tl.range(task * NUM_TILES // STEP, (task + 1) * NUM_TILES // STEP, num_stages=1):
            _quantize_tile(X, Q, S, tensor_scale, tile_idx, GROUPS, BG, WARPS, STORE_MULTIPLIER, EVEN_GROUPS)
    else:
        for tile_idx in tl.range(task, NUM_TILES, STEP, num_stages=1):
            _quantize_tile(X, Q, S, tensor_scale, tile_idx, GROUPS, BG, WARPS, STORE_MULTIPLIER, EVEN_GROUPS)
