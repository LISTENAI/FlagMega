# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Standalone eight-token verify kernels for NVIDIA SM120."""

from typing import TYPE_CHECKING, NamedTuple

import triton as tr
import triton.language as tl
from triton.experimental.tle.language import gpu
from triton.language.extra import libdevice

from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.int8_head import _argmax_pair, _dp4a

from . import pdl

if TYPE_CHECKING:
    import torch


@tr.jit
def _word_codes(codes, GROUPS: tl.constexpr):
    bytes4 = tl.reshape(codes.to(tl.int32) & 255, (GROUPS, 8, 4)).to(tl.uint32)
    shift = tl.arange(0, 4)[None, None, :] * 8
    return tl.sum(bytes4 << shift, 2).to(tl.int32)


@tr.jit
def _load4_i32(ptr, PURE: tl.constexpr = True):
    return tl.inline_asm_elementwise(
        "ld.global.nc.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l", [ptr], dtype=(tl.int32, tl.int32, tl.int32, tl.int32), is_pure=PURE, pack=1,
    )


@tr.jit
def _load4_f32(ptr, PURE: tl.constexpr = True):
    return tl.inline_asm_elementwise(
        "ld.global.nc.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l", [ptr], dtype=(tl.float32, tl.float32, tl.float32, tl.float32), is_pure=PURE, pack=1,
    )


@tr.jit
def _load_quad_codes(codes, chunk, lane, quad=None):
    ptr = codes + chunk * 256 + lane * 4
    if quad is None:
        return _load4_i32(ptr) + _load4_i32(ptr + 128)
    else:
        return _load4_i32(ptr + quad * 128)


@tr.jit
def _scale_half(word, HALF: tl.constexpr):
    return (word.to(tl.uint32) >> (16 * HALF)).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)


@tr.jit
def _load_quad_scales(scales, group, quad=None):
    ptr = scales.to(tl.pointer_type(tl.int32)) + group * 4
    if quad is None:
        words = _load4_i32(ptr)
    else:
        ptr += quad * 2
        words = tl.load(ptr), tl.load(ptr + 1)
    result = ()
    for t in tl.static_range(2 * len(words)):
        result += (_scale_half(words[t // 2], t % 2),)
    return result


@tr.jit
def q6_k_q8_1_prepare_m8(x, codes, scales, K: tl.constexpr, tokens=8, GROUPS: tl.constexpr = 1):
    """Round GGML activations and interleave their words by token quad."""
    chunk = tl.program_id(0)
    token = tl.arange(0, 8)
    col = tl.arange(0, 128)
    base = tl.program_id(1) * 8 if GROUPS > 1 else 0
    if GROUPS > 1 and base >= tokens:
        return
    values = tl.load(x + (base + token[:, None]) * K + chunk * 128 + col[None, :],
                     base + token[:, None] < tokens, 0).to(tl.float32)
    codes += base * (K // 4)
    scales += base * (K // 32)
    groups = values.reshape(32, 32)
    d = tl.max(tl.abs(groups), 1) * (1.0 / 127.0)
    q8 = libdevice.round(groups / tl.where(d > 0.0, d, 1.0)[:, None])
    words = _word_codes(q8, 32).reshape(8, 32)
    index = chunk * 256 + (token[:, None] // 4) * 128 + tl.arange(0, 32)[None, :] * 4 + token[:, None] % 4
    tl.store(codes + index, words)
    group = chunk * 4 + tl.arange(0, 4)
    tl.store(scales + group[None, :] * 8 + token[:, None], d.reshape(8, 4).to(tl.float16))


@tr.jit
def _store_q8_1_m8(c0, c1, c2, c3, codes, scales, token, chunk, WORDS: tl.constexpr):
    # Each group owns eight words. Match the standalone prepare's FP32
    # division and round-away-from-zero before storing the FP16 scale.
    peak = tl.maximum(tl.maximum(tl.abs(c0), tl.abs(c1)), tl.maximum(tl.abs(c2), tl.abs(c3)))
    d = tl.max(peak.reshape(WORDS // 8, 8), 1) * (1.0 / 127.0)
    divisor = tl.broadcast_to(tl.where(d > 0.0, d, 1.0)[:, None], (WORDS // 8, 8)).reshape(WORDS)
    q0 = libdevice.round(c0 / divisor).to(tl.int32) & 255
    q1 = libdevice.round(c1 / divisor).to(tl.int32) & 255
    q2 = libdevice.round(c2 / divisor).to(tl.int32) & 255
    q3 = libdevice.round(c3 / divisor).to(tl.int32) & 255
    word = chunk * WORDS + tl.arange(0, WORDS)
    index = (word // 32) * 256 + (token // 4) * 128 + (word % 32) * 4 + token % 4
    tl.store(codes + index, q0 | (q1 << 8) | (q2 << 16) | (q3 << 24))
    tl.store(scales + (chunk * (WORDS // 8) + tl.arange(0, WORDS // 8)) * 8 + token, d.to(tl.float16))


@tr.jit
def _store_q8_1_rows_m8(values, words, scales, tokens, columns, live, ROWS: tl.constexpr,
                        WIDTH: tl.constexpr, PACKED_WIDTH: tl.constexpr = 0):
    """Publish complete 32-column groups from contiguous FP32 tiles."""
    groups = values.reshape(ROWS * (WIDTH // 32), 32)
    d = tl.max(tl.abs(groups), 1) * (1.0 / 127.0)
    q = libdevice.round(groups / tl.where(d > 0.0, d, 1.0)[:, None])
    packed = _word_codes(q, ROWS * (WIDTH // 32)).reshape(ROWS, WIDTH // 4)
    word = columns // 4 + tl.arange(0, WIDTH // 4)
    if len(word.shape) == 1:
        word = word[None, :]
    if PACKED_WIDTH:
        words += tokens[:, None] // 8 * (2 * PACKED_WIDTH)
        scales += tokens[:, None] // 8 * (PACKED_WIDTH // 4)
        tokens = tokens % 8
    index = (word // 32) * 256 + (tokens[:, None] // 4) * 128 + (word % 32) * 4 + tokens[:, None] % 4
    tl.store(words + index, packed, live[:, None])
    group = columns // 32 + tl.arange(0, WIDTH // 32)
    if len(group.shape) == 1:
        group = group[None, :]
    tl.store(scales + group * 8 + tokens[:, None], d.reshape(ROWS, WIDTH // 32).to(tl.float16), live[:, None])


@tr.jit
def _shuffle(word, lane):
    return tl.inline_asm_elementwise(
        "shfl.sync.idx.b32 $0, $1, $2, 31, -1;",
        "=r,r,r", [word, lane], dtype=tl.uint32, is_pure=False, pack=1,
    )


@tr.jit
def _q6_second_word(left, right, lane):
    # The second superblock starts at byte 210, in lane 20 of the second segment.
    low_src = tl.where(lane < 20, right, left)
    high_src = tl.where(lane == 20, right, low_src)
    lo = _shuffle(low_src, (lane + 20) & 31)
    hi = _shuffle(high_src, (lane + 21) & 31)
    return (lo >> 16) | (hi << 16)


@tr.jit
def _q6_half_words(low_words, header_words, lane, HALF: tl.constexpr):
    low = _shuffle(low_words, 16 * HALF + (lane & 15))
    high = _shuffle(header_words, 8 * HALF + (lane & 7))
    multiplier = _shuffle(header_words, 16 + 2 * HALF + (lane >> 4))
    low = (low >> ((lane >> 4) * 4)) & 0x0f0f0f0f
    high = ((high >> ((lane >> 3) * 2)) & 0x03030303) << 4
    multiplier = (multiplier >> (((lane >> 2) & 3) * 8)).to(tl.int8).to(tl.int32)
    unsigned = (low | high).to(tl.uint32)
    signed = (((unsigned | 0x80808080) - 0x20202020) ^ 0x80808080).to(tl.int32)
    return signed, multiplier


@tr.jit
def _q6_block_m8(w0, w1, lanes, lane, codes, scales, chunk, acc, quad):
    delta = _shuffle(w1, 20).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    lo, s0 = _q6_half_words(w0, w1, lanes, 0)
    hi, s1 = _q6_half_words(w0, w1, lanes, 1)
    x0 = _load_quad_codes(codes, chunk, lane, quad)
    x1 = _load_quad_codes(codes, chunk + 1, lane, quad)
    d0 = _load_quad_scales(scales, chunk * 4 + (lane >> 3), quad)
    d1 = _load_quad_scales(scales, chunk * 4 + 4 + (lane >> 3), quad)
    updated = ()
    for t in tl.static_range(len(acc)):
        v0 = (_dp4a(lo, x0[t][None, :], 0) * s0).to(tl.float32) * d0[t][None, :]
        v1 = (_dp4a(hi, x1[t][None, :], 0) * s1).to(tl.float32) * d1[t][None, :]
        updated += (tl.fma(v0 + v1, delta, acc[t]),)
    return updated


@tr.jit
def _q6_load_pair(weight, offset, active, last, EVICTION: tl.constexpr, CACHE: tl.constexpr):
    # Align to a pair of words even when the 420-byte superblock pair starts
    # on an odd word. The final word may lack a neighbor in its row.
    odd = offset & 1
    vector = tl.load(weight.to(tl.pointer_type(tl.uint64)) + offset // 2,
                     active & ((last == 0) | (odd != 0)), 0, eviction_policy=EVICTION, cache_modifier=CACHE)
    scalar = tl.load(weight + offset, active & last & (odd == 0), 0,
                     eviction_policy=EVICTION, cache_modifier=CACHE)
    return ((vector >> (32 * odd)).to(tl.uint32) | scalar)


@tr.jit
def _q6_dot_m8(codes, scales, weight, row, lane, active, K: tl.constexpr,
                TILE_N: tl.constexpr, LAYOUT: tl.constexpr, quad, UNROLL: tl.constexpr,
                EVICTION: tl.constexpr, CACHE: tl.constexpr, PRELOAD: tl.constexpr, VECTOR: tl.constexpr,
                WAIT: tl.constexpr = False):
    lanes = tl.broadcast_to(lane[None, :], (TILE_N, 32))
    base = row[:, None] * (K // 512 * 105) + lane[None, :]
    zero = gpu.set_layout(tl.zeros((TILE_N, 32), tl.float32), LAYOUT)
    acc = (zero, zero, zero, zero)
    if quad is None:
        acc += (zero, zero, zero, zero)
    if WAIT:
        tl.static_assert(K == 512)
    for pair in tl.range(K // 512, loop_unroll_factor=UNROLL):
        ptr = weight + base + pair * 105
        if VECTOR:
            offset = base + pair * 105
            w0 = _q6_load_pair(weight, offset, active[:, None], False, EVICTION, CACHE)
            w1 = _q6_load_pair(weight, offset + 32, active[:, None], False, EVICTION, CACHE)
        else:
            w0 = tl.load(ptr, active[:, None], 0, eviction_policy=EVICTION, cache_modifier=CACHE)
            w1 = tl.load(ptr + 32, active[:, None], 0, eviction_policy=EVICTION, cache_modifier=CACHE)
        if not PRELOAD and not WAIT:
            acc = _q6_block_m8(w0, w1, lanes, lane, codes, scales, pair * 4, acc, quad)
        tail = active[:, None] & (lane[None, :] < 9)
        if VECTOR:
            w2 = _q6_load_pair(weight, offset + 64, active[:, None], False, EVICTION, CACHE)
            w3 = _q6_load_pair(weight, offset + 96, tail,
                               (pair == K // 512 - 1) & (lane[None, :] == 8), EVICTION, CACHE)
        else:
            w2 = tl.load(ptr + 64, active[:, None], 0, eviction_policy=EVICTION, cache_modifier=CACHE)
            w3 = tl.load(ptr + 96, tail, 0, eviction_policy=EVICTION, cache_modifier=CACHE)
        if WAIT:
            pdl.wait()
        if PRELOAD or WAIT:
            acc = _q6_block_m8(w0, w1, lanes, lane, codes, scales, pair * 4, acc, quad)
        lo = _q6_second_word(w1, w2, lanes)
        hi = _q6_second_word(w2, w3, lanes)
        acc = _q6_block_m8(lo, hi, lanes, lane, codes, scales, pair * 4 + 2, acc, quad)
    output = ()
    for t in tl.static_range(len(acc)):
        output += (tl.sum(acc[t], 1),)
    return output


@tr.jit
def _store_column_slices(value, token, col, outputs, SPLITS: tl.constexpr, live=True):
    for i in tl.static_range(len(SPLITS)):
        start, end = SPLITS[i]
        tl.store(outputs[i] + token * (end - start) + col - start,
                 value, live & (col >= start) & (col < end))


@tr.jit
def q6_k_dp4a_m8(codes, scales, packed, out, K: tl.constexpr, N: tl.constexpr,
                 PAIRED_SWIGLU: tl.constexpr, TILE_N: tl.constexpr,
                 SPLIT_OUTPUTS=(), SPLITS: tl.constexpr = (), Q8_WORDS=None, Q8_SCALES=None,
                 WARPS: tl.constexpr = 4, TOKEN_QUADS: tl.constexpr = False, tokens=8, GROUPS: tl.constexpr = 1,
                 UNROLL: tl.constexpr = None, EVICTION: tl.constexpr = None,
                 CACHE: tl.constexpr = None, PRELOAD: tl.constexpr = False, VECTOR: tl.constexpr = False,
                 PDL: tl.constexpr = False):
    """Share each aligned Q6_K tile across eight activation rows."""
    tl.static_assert(K % 512 == 0)
    if Q8_WORDS is not None:
        tl.static_assert(PAIRED_SWIGLU and TILE_N % 32 == 0 and N % TILE_N == 0)
    layout: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [WARPS, 1], [1, 0])
    task = tl.program_id(0)
    # Split the paired epilogue across two token quads to fill more SMs
    # while keeping each 32-column scale local to its owning CTA.
    base = 0
    if GROUPS > 1:
        tasks: tl.constexpr = tl.cdiv(N, TILE_N) * (2 if TOKEN_QUADS else 1)
        base = task // tasks * 8
        if base >= tokens:
            return
        task = task % tasks
        codes += base * (K // 4)
        scales = scales.to(tl.pointer_type(tl.float16)) + base * (K // 32)
        if Q8_WORDS is not None:
            Q8_WORDS += base * (N // 4)
            Q8_SCALES += base * (N // 32)
    tile = task // 2 if TOKEN_QUADS else task
    quad = task % 2 if TOKEN_QUADS else None
    if TOKEN_QUADS and base + task % 2 * 4 >= tokens:
        return
    row = tile * TILE_N + gpu.set_layout(tl.arange(0, TILE_N), gpu.SlicedEncoding(1, layout))
    lane = gpu.set_layout(tl.arange(0, 32), gpu.SlicedEncoding(0, layout))
    weight = packed.to(tl.pointer_type(tl.uint32))
    active = row < N
    unroll: tl.constexpr = (2 if Q8_WORDS is None or TOKEN_QUADS else 1) if UNROLL is None else UNROLL
    # FlagTree's nested JIT calls materialize string constants in the callee.
    eviction: tl.constexpr = "evict_first" if EVICTION is None else EVICTION
    cache: tl.constexpr = "" if CACHE is None else CACHE
    if PDL and K > 512:
        first_weight = weight + row * (K // 256 * 210 // 4)
        pdl.prefetch_immutable(first_weight, active)
        pdl.prefetch_immutable(first_weight + 32, active)
        pdl.wait()
    if TOKEN_QUADS:
        _q6_project_quad(codes, scales, weight, out, row, lane, active, tile, base, tokens, quad,
                         K, N, PAIRED_SWIGLU, TILE_N, SPLIT_OUTPUTS, SPLITS, Q8_WORDS, Q8_SCALES,
                         layout, unroll, eviction, cache, PRELOAD, VECTOR, PDL)
    elif tokens <= base + 4:
        # A short final tile only owns the first interleaved activation quad.
        _q6_project_quad(codes, scales, weight, out, row, lane, active, tile, base, tokens, 0,
                         K, N, PAIRED_SWIGLU, TILE_N, SPLIT_OUTPUTS, SPLITS, Q8_WORDS, Q8_SCALES,
                         layout, unroll, eviction, cache, PRELOAD, VECTOR, PDL)
    else:
        _q6_project_quad(codes, scales, weight, out, row, lane, active, tile, base, tokens, None,
                         K, N, PAIRED_SWIGLU, TILE_N, SPLIT_OUTPUTS, SPLITS, Q8_WORDS, Q8_SCALES,
                         layout, unroll, eviction, cache, PRELOAD, VECTOR, PDL)


@tr.jit
def _q6_project_quad(codes, scales, weight, out, row, lane, active, tile, base, tokens, quad,
                     K: tl.constexpr, N: tl.constexpr, PAIRED_SWIGLU: tl.constexpr, TILE_N: tl.constexpr,
                     SPLIT_OUTPUTS, SPLITS: tl.constexpr, Q8_WORDS, Q8_SCALES, layout: tl.constexpr,
                     unroll: tl.constexpr, eviction: tl.constexpr, cache: tl.constexpr,
                     PRELOAD: tl.constexpr, VECTOR: tl.constexpr, PDL: tl.constexpr):
    gate = _q6_dot_m8(codes, scales, weight, row, lane, active, K, TILE_N, layout,
                     quad, unroll, eviction, cache, PRELOAD, VECTOR, PDL and K == 512)
    if PAIRED_SWIGLU:
        up = _q6_dot_m8(codes, scales, weight, row + N, lane, active, K, TILE_N, layout,
                       quad, unroll, eviction, cache, PRELOAD, VECTOR)
    if PDL:
        pdl.launch_dependents()
    for t in tl.static_range(len(gate)):
        token = t if quad is None else quad * 4 + t
        value = gate[t]
        if PAIRED_SWIGLU:
            value = (value * tl.sigmoid(value)) * up[t]
        if out is not None:
            tl.store(out + (base + token) * N + row, value, active & (base + token < tokens))
        _store_column_slices(value, base + token, row, SPLIT_OUTPUTS, SPLITS, base + token < tokens)
        if Q8_WORDS is not None:
            _store_q8_1_rows_m8(value[None, :], Q8_WORDS, Q8_SCALES, tl.full((1,), token, tl.int32),
                               tile * TILE_N, tl.full((1,), base + token < tokens, tl.int1), 1, TILE_N)



def launch_q6_k_m8(x, packed, codes, scales, out, paired_swiglu=False, *, check_spills=False):
    """Project a tile with graph-capture-safe, caller-owned scratch."""
    tokens, k = x.shape
    n = out.shape[1]
    groups = tr.cdiv(tokens, 8)
    tile = 8 if n >= 1024 else 4
    prep = q6_k_q8_1_prepare_m8[(k // 128, groups)](x, codes, scales, k, tokens=tokens, GROUPS=groups)
    project = q6_k_dp4a_m8[(groups * tr.cdiv(n, tile),)](
        codes, scales, packed, out, k, n, paired_swiglu, tile, tokens=tokens, GROUPS=groups,
    )
    if check_spills:
        require_spill_free(prep, project)
    return project


@tr.jit
def _hc8_quantize(value):
    scale = tl.maximum(tl.max(tl.abs(value), 1) / 127.0, 1.0e-12)
    quantized = libdevice.rint(value * tl.div_rn(1.0, scale)[:, None])
    return quantized, scale


@tr.jit
def hc8_inject_norm_q8_m8(streams, residual, injection, affine, updated, norm, codes, scales,
                         EPSILON: tl.constexpr = 1.0e-6, WEIGHT_BIAS: tl.constexpr = 0.0,
                         ROUND_RESIDUAL_PRODUCT: tl.constexpr = False, tokens=8):
    """Inject the residual and publish normalized, interleaved activation blocks."""
    stream = tl.program_id(0)
    token = tl.program_id(1)
    if token >= tokens:
        return
    base = token * 8192 + stream * 2048
    col = tl.arange(0, 2048)
    value = tl.load(streams + base + col, token < tokens, 0).to(tl.float32)
    if residual is not None:
        gate = tl.load(injection + token * 4 + stream, token < tokens, 0)
        delta = tl.load(residual + token * 2048 + col, token < tokens, 0).to(tl.float32)
        if ROUND_RESIDUAL_PRODUCT:
            value = libdevice.add_rn(value, libdevice.mul_rn(gate, delta))
        else:
            value = value + gate * delta
        tl.store(updated + base + col, value, token < tokens)
    weight = tl.load(affine + stream * 2048 + col).to(tl.float32)
    inverse = tl.rsqrt(tl.sum(value * value, 0) / 2048.0 + EPSILON)
    value = (value * inverse) * (weight + WEIGHT_BIAS)
    tl.store(norm + base + col, value, token < tokens)
    q, d = _hc8_quantize(value.reshape(64, 32))
    word = tl.arange(0, 512)
    dst = (stream * 16 + word // 32) * 256 + token % 8 // 4 * 128 + word % 32 * 4 + token % 4
    tl.store(codes + token // 8 * 16384 + dst, _word_codes(q, 64).reshape(512))
    # Keep the HC8 scale at its FP32 reference precision.
    tl.store(scales + (token // 8 * 256 + stream * 64 + tl.arange(0, 64)) * 8 + token % 8, d)


@tr.jit
def _hc8_dp4a_chunk(w0, w1, weight_scales, row, lane, chunk, x0, x1, s0, s1, acc, K: tl.constexpr):
    group = row[:, None] * (K // 32) + chunk * 8 + (lane[None, :] >> 3)
    d0 = tl.load(weight_scales + group, eviction_policy="evict_first").to(tl.float32)
    d1 = tl.load(weight_scales + group + 4, eviction_policy="evict_first").to(tl.float32)
    updated = ()
    for t in tl.static_range(len(acc)):
        value = tl.fma(_dp4a(w0, x0[t][None, :], 0).to(tl.float32), d0 * s0[t][None, :], acc[t])
        value = tl.fma(_dp4a(w1, x1[t][None, :], 0).to(tl.float32), d1 * s1[t][None, :], value)
        updated += (value,)
    return updated


@tr.jit
def hc8_down_inject_m8(codes, scales, weight, weight_scales, partials,
                       DIRECT_LOADS: tl.constexpr = False, GROUPS: tl.constexpr = 1, tokens=8,
                       ROW_TILES: tl.constexpr = 0, PDL: tl.constexpr = False):
    """Share the down weights across the token quads and store four split-K partials."""
    warps: tl.constexpr = 2 if DIRECT_LOADS else 4
    unroll: tl.constexpr = 2 if DIRECT_LOADS else 1
    layout: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [warps, 1], [1, 0])
    pid = tl.program_id(0)
    if ROW_TILES:
        row_tile = pid % ROW_TILES
        split = pid // ROW_TILES % 4
        group = pid // (4 * ROW_TILES)
    else:
        row_tile = pid
        split = tl.program_id(1)
        group = tl.program_id(2)
    row = row_tile * 4 + gpu.set_layout(tl.arange(0, 4), gpu.SlicedEncoding(1, layout))
    lane = gpu.set_layout(tl.arange(0, 32), gpu.SlicedEncoding(0, layout))
    pairs = weight.to(tl.pointer_type(tl.uint64))
    if GROUPS > 1:
        if group * 8 >= tokens:
            return
        codes += group * 16384
        scales += group * 2048
        partials += group * 8320
    if PDL:
        pdl.prefetch_immutable(pairs + row * 1024 + split * 256, row < 260)
        pdl.wait()
    # The up projection masks inactive tokens when it publishes its outputs.
    if tokens <= group * 8 + 4:
        _hc8_down_quads(codes, scales, weight, weight_scales, partials, DIRECT_LOADS,
                        split, row, lane, pairs, layout, unroll, True, PDL)
    else:
        _hc8_down_quads(codes, scales, weight, weight_scales, partials, DIRECT_LOADS,
                        split, row, lane, pairs, layout, unroll, False, PDL)


@tr.jit
def _hc8_down_quads(codes, scales, weight, weight_scales, partials, DIRECT_LOADS: tl.constexpr,
                    split, row, lane, pairs, layout: tl.constexpr, unroll: tl.constexpr,
                    QUAD_ONLY: tl.constexpr, PDL: tl.constexpr):
    zero = gpu.set_layout(tl.zeros((4, 32), tl.float32), layout)
    acc = (zero, zero, zero, zero)
    if not QUAD_ONLY:
        acc += (zero, zero, zero, zero)
    for i in tl.range(8, loop_unroll_factor=unroll):
        chunk = split * 8 + i
        quad = 0 if QUAD_ONLY else None
        x0 = _load_quad_codes(codes, chunk * 2, lane, quad)
        x1 = _load_quad_codes(codes, chunk * 2 + 1, lane, quad)
        d = scales + (chunk * 8 + (lane >> 3)) * 8
        s0 = _load4_f32(d)
        s1 = _load4_f32(d + 32)
        if not QUAD_ONLY:
            s0 += _load4_f32(d + 4)
            s1 += _load4_f32(d + 36)
        if DIRECT_LOADS:
            ptr = weight.to(tl.pointer_type(tl.int32)) + row[:, None] * 2048 + chunk * 64 + lane[None, :]
            w0 = tl.load(ptr, row[:, None] < 260, 0, eviction_policy="evict_first")
            w1 = tl.load(ptr + 32, row[:, None] < 260, 0, eviction_policy="evict_first")
        else:
            pair = tl.load(pairs + row[:, None] * 1024 + chunk * 32 + lane[None, :],
                           eviction_policy="evict_first")
            lo = pair.to(tl.int32)
            hi = (pair >> 32).to(tl.int32)
            half_lane = lane[None, :] // 2
            even = (lane[None, :] & 1) == 0
            w0 = tl.where(even, _shuffle(lo, half_lane), _shuffle(hi, half_lane)).to(tl.int32)
            w1 = tl.where(even, _shuffle(lo, half_lane + 16), _shuffle(hi, half_lane + 16)).to(tl.int32)
        acc = _hc8_dp4a_chunk(w0, w1, weight_scales, row, lane, chunk, x0, x1, s0, s1, acc, 8192)
    if PDL:
        pdl.launch_dependents()
    for t in tl.static_range(len(acc)):
        tl.store(partials + (split * 8 + t) * 260 + row, tl.sum(acc[t], 1), row < 260 if DIRECT_LOADS else None)


@tr.jit
def _hc8_sum_partials(partials, token, col):
    ptr = partials + token[:, None] * 260 + col[None, :]
    p0 = tl.load(ptr)
    p1 = tl.load(ptr + 8 * 260)
    p2 = tl.load(ptr + 16 * 260)
    p3 = tl.load(ptr + 24 * 260)
    return ((p0 + p1) + (p2 + p3)) * 0.25


@tr.jit
def _split4(value):
    even, odd = tl.split(value.reshape(32, 2, 2))
    v0, v2 = tl.split(even)
    v1, v3 = tl.split(odd)
    return (v0, v1, v2, v3)


@tr.jit
def _split8(value, LAYOUT: tl.constexpr):
    even, odd = tl.split(value.reshape(32, 4, 2))
    e = _split4(even)
    o = _split4(odd)
    result = ()
    for i in tl.static_range(4):
        result += (gpu.set_layout(e[i], LAYOUT), gpu.set_layout(o[i], LAYOUT))
    return result


@tr.jit
def _hc8_up_vectors(value, LANE_LAYOUT: tl.constexpr, ROWS: tl.constexpr):
    groups: tl.constexpr = ROWS * 8
    q, scale = _hc8_quantize(value.reshape(groups, 32))
    words = _word_codes(q, groups).reshape(ROWS, 2, 32).permute(2, 0, 1)
    lo, hi = tl.split(words)
    scales = tl.broadcast_to(scale.reshape(ROWS, 2, 4, 1), (ROWS, 2, 4, 8)).reshape(ROWS, 2, 32)
    d0, d1 = tl.split(scales.permute(2, 0, 1))
    if ROWS == 2:
        vectors = ()
        for v in tl.static_range(4):
            left, right = tl.split((lo, hi, d0, d1)[v])
            vectors += ((gpu.set_layout(left, LANE_LAYOUT), gpu.set_layout(right, LANE_LAYOUT)),)
        return vectors
    elif ROWS == 4:
        vectors = ()
        for v in tl.static_range(4):
            group = _split4((lo, hi, d0, d1)[v].reshape(32, 2, 2))
            vectors += ((gpu.set_layout(group[0], LANE_LAYOUT), gpu.set_layout(group[1], LANE_LAYOUT),
                         gpu.set_layout(group[2], LANE_LAYOUT), gpu.set_layout(group[3], LANE_LAYOUT)),)
        return vectors
    else:
        return _split8(lo, LANE_LAYOUT), _split8(hi, LANE_LAYOUT), _split8(d0, LANE_LAYOUT), _split8(d1, LANE_LAYOUT)


@tr.jit
def _hc8_reduce_exact(dot, COLS: tl.constexpr, LANES: tl.constexpr):
    # Match the 16-lane reduction tree before reducing within eight lanes.
    if LANES == 8:
        a = dot.reshape(COLS, 2, 2, 8).permute(0, 2, 3, 1)
        p0, p1 = tl.split(a)
        a = (p0 + p1).permute(0, 2, 1)
        p0, p1 = tl.split(a)
        dot = p0 + p1
    return tl.sum(dot, 1)


@tr.jit
def _hc8_up_dot(w, weight_scales, norm, col, lane, token_start, x0, x1, s0, s1,
                TILE_N: tl.constexpr, ROWS: tl.constexpr, LAYOUT: tl.constexpr, LANES: tl.constexpr, tokens=8):
    zero = gpu.set_layout(tl.zeros((TILE_N, 32), tl.float32), LAYOUT)
    empty = ()
    accum = ()
    for _ in tl.static_range(ROWS):
        empty += (zero,)
        accum += ((col * 0).to(tl.float32),)
    unroll: tl.constexpr = 1 if TILE_N == 8 or (ROWS == 2 or ROWS == 4) else 2
    for stream in tl.range(4, loop_unroll_factor=unroll):
        row = col + stream * 2048
        off = row[:, None] * 64 + lane[None, :]
        w0 = tl.load(w + off, eviction_policy="evict_first")
        w1 = tl.load(w + off + 32, eviction_policy="evict_first")
        dot = _hc8_dp4a_chunk(w0, w1, weight_scales, row, lane, 0, x0, x1, s0, s1, empty, 256)
        updated = ()
        for t in tl.static_range(ROWS):
            normalized = tl.load(norm + (token_start + t) * 8192 + row, token_start + t < tokens, 0).to(tl.float32)
            updated += (accum[t] + normalized * tl.sigmoid(_hc8_reduce_exact(dot[t], TILE_N, LANES)),)
        accum = updated
    return accum


@tr.jit
def hc8_up_collapse_m8(partials, weight, weight_scales, norm, head, injection, mixed, taps, tap_idx,
                       NUM_TAPS: tl.constexpr = 5, STREAM_SCALE: tl.constexpr = 0.5,
                       TILE_N: tl.constexpr = 32, q8_codes=None, q8_scales=None, ROWS: tl.constexpr = 8,
                       HALF_WARP: tl.constexpr = False, tokens=8, GROUPS: tl.constexpr = 1, PDL: tl.constexpr = False):
    """Collapse four streams, optionally producing the head from split-K partials."""
    tiles: tl.constexpr = 2048 // TILE_N
    task = tl.program_id(0)
    base = 0
    if GROUPS > 1:
        group = task // (tiles * (8 // ROWS))
        base = group * 8
        task = task % (tiles * (8 // ROWS))
        if partials is not None:
            partials += group * 8320
        if q8_codes is not None:
            q8_codes += group * 4096
            q8_scales += group * 512
    if ROWS == 4:
        pid = task // 2
        token_start = base + task % 2 * ROWS
    else:
        pid = task % tiles
        token_start = base + task // tiles * ROWS
    if token_start >= tokens:
        return
    token = token_start + tl.arange(0, ROWS)
    rank = tl.arange(0, 256)
    head_offsets = token[:, None] * 256 + rank[None, :]
    if PDL:
        columns = pid * TILE_N + tl.arange(0, TILE_N)
        stream0 = weight.to(tl.pointer_type(tl.int32)) + columns * 64
        pdl.prefetch_immutable(stream0)
        pdl.prefetch_immutable(stream0 + 32)
        pdl.wait()
    if partials is None:
        value = tl.load(head + head_offsets, token[:, None] < tokens, 0)
    else:
        down = _hc8_sum_partials(partials, token - base, rank)
        value = down * tl.sigmoid(down)
        if pid == 0:
            tl.store(head + head_offsets, value, token[:, None] < tokens)
            gate = tl.arange(0, 4)
            inject = _hc8_sum_partials(partials, token - base, 256 + gate)
            tl.store(injection + token[:, None] * 4 + gate[None, :], 2.0 * tl.sigmoid(inject),
                     token[:, None] < tokens)
    lanes: tl.constexpr = 8 if ROWS == 4 else (16 if HALF_WARP else 32)
    warps: tl.constexpr = 4 if HALF_WARP else 8
    sub_width: tl.constexpr = 16 if HALF_WARP else 8
    layout: tl.constexpr = gpu.BlockEncoding([1, 1], [32 // lanes, lanes], [warps, 1], [1, 0])
    lane_layout: tl.constexpr = gpu.SlicedEncoding(0, layout)
    col = pid * TILE_N + gpu.set_layout(tl.arange(0, TILE_N), gpu.SlicedEncoding(1, layout))
    lane = gpu.set_layout(tl.arange(0, 32), lane_layout)
    x0, x1, s0, s1 = _hc8_up_vectors(value, lane_layout, ROWS)
    w = weight.to(tl.pointer_type(tl.int32))
    if (ROWS == 4 or ROWS == 8) and TILE_N == 32:
        # Retain complete 32-column Q8_1 groups in shared memory for the epilogue.
        staged = gpu.alloc((ROWS * 32,), tl.float32, nv_mma_shared_layout=False)
        shared = gpu.local_ptr(staged, (0,))
        cols = gpu.set_layout(tl.arange(0, sub_width), gpu.SlicedEncoding(1, layout))
        for sub in tl.range(TILE_N // sub_width, loop_unroll_factor=1 if ROWS == 4 else TILE_N // sub_width):
            subcol = pid * TILE_N + sub * sub_width + cols
            values = _hc8_up_dot(w, weight_scales, norm, subcol, lane, token_start,
                                 x0, x1, s0, s1, sub_width, ROWS, layout, lanes, tokens)
            for t in tl.static_range(ROWS):
                tl.store(shared + t * 32 + sub * sub_width + cols, values[t] * STREAM_SCALE)
        tl.debug_barrier()
    else:
        accum = _hc8_up_dot(w, weight_scales, norm, col, lane, token_start,
                            x0, x1, s0, s1, TILE_N, ROWS, layout, lanes, tokens)
    row_layout: tl.constexpr = gpu.BlockEncoding([1], [32], [warps], [0])
    if PDL:
        pdl.launch_dependents()
    for t in tl.static_range(ROWS):
        output_row = token_start + t
        if (ROWS == 4 or ROWS == 8) and TILE_N == 32:
            result = tl.load(shared + t * 32 + gpu.set_layout(tl.arange(0, 32), row_layout))
        else:
            result = accum[t] * STREAM_SCALE
        if mixed is not None:
            tl.store(mixed + output_row * 2048 + col, result, output_row < tokens)
        if q8_codes is not None:
            tl.static_assert(TILE_N == 32)
            values = gpu.set_layout(result, row_layout).reshape(8, 2, 2)
            even, odd = tl.split(values)
            c0, c2 = tl.split(even)
            c1, c3 = tl.split(odd)
            _store_q8_1_m8(c0, c1, c2, c3, q8_codes, q8_scales, output_row - base, pid, 8)
        if taps is not None:
            tl.store(taps + (output_row * NUM_TAPS + tap_idx) * 2048 + col, result.to(tl.bfloat16),
                     (tap_idx >= 0) & (tap_idx < NUM_TAPS) & (output_row < tokens))


@tr.jit
def hc8_up_tc_m8(partials, weight, weight_scales, norm, head, injection, mixed, taps, tap_idx,
                 NUM_TAPS: tl.constexpr = 5, STREAM_SCALE: tl.constexpr = 0.5,
                 TILE_N: tl.constexpr = 32, q8_codes=None, q8_scales=None,
                 tokens=8, GROUPS: tl.constexpr = 1, PDL: tl.constexpr = False):
    """Collapse four streams with INT8 tensor cores and the usual output epilogues."""
    tiles: tl.constexpr = 2048 // TILE_N
    task = tl.program_id(0)
    group_index = task // tiles if GROUPS > 1 else 0
    pid = task % tiles
    base = group_index * 8
    if base >= tokens:
        return
    col = pid * TILE_N + tl.arange(0, TILE_N)
    position = tl.arange(0, 16)
    token = base + position % 8
    live = (position < 8) & (token < tokens)
    k = tl.arange(0, 32)
    if PDL:
        stream0 = weight.to(tl.pointer_type(tl.int32)) + col * 64
        pdl.prefetch_immutable(stream0)
        pdl.prefetch_immutable(stream0 + 32)
        pdl.wait()
    if partials is not None:
        partials += group_index * 8320
        if pid == 0:
            gate = tl.arange(0, 4)
            inject = _hc8_sum_partials(partials, position % 8, 256 + gate)
            tl.store(injection + token[:, None] * 4 + gate[None, :], 2.0 * tl.sigmoid(inject), live[:, None])
    codes = ()
    scales = ()
    for group in tl.static_range(8):
        rank = group * 32 + k
        offset = token[:, None] * 256 + rank[None, :]
        if partials is None:
            value = tl.load(head + offset, live[:, None], 0.0)
        else:
            down = _hc8_sum_partials(partials, position % 8, rank)
            value = tl.where(live[:, None], down * tl.sigmoid(down), 0.0)
            if pid == 0:
                tl.store(head + offset, value, live[:, None])
        code, scale = _hc8_quantize(value)
        codes += (code.to(tl.int8),)
        scales += (scale,)
    accum = tl.zeros((16, TILE_N), tl.float32)
    for stream in tl.range(4, loop_unroll_factor=1):
        row = col + stream * 2048
        logit = tl.zeros((16, TILE_N), tl.float32)
        for group in tl.static_range(8):
            w = tl.load(weight + row[:, None] * 256 + group * 32 + k[None, :],
                        eviction_policy="evict_first").to(tl.int8, bitcast=True)
            s = tl.load(weight_scales + row * 8 + group).to(tl.float32)
            dot = tl.dot(codes[group], tl.trans(w), out_dtype=tl.int32).to(tl.float32)
            logit = tl.fma(dot, scales[group][:, None] * s[None, :], logit)
        x = tl.load(norm + token[:, None] * 8192 + row[None, :], live[:, None], 0).to(tl.float32)
        accum += x * tl.sigmoid(logit)
    result = accum * STREAM_SCALE
    if PDL:
        pdl.launch_dependents()
    if mixed is not None:
        tl.store(mixed + token[:, None] * 2048 + col[None, :], result, live[:, None])
    if taps is not None:
        tl.store(taps + (token[:, None] * NUM_TAPS + tap_idx) * 2048 + col[None, :], result.to(tl.bfloat16),
                 live[:, None] & (tap_idx >= 0) & (tap_idx < NUM_TAPS))
    if q8_codes is not None:
        _store_q8_1_rows_m8(result, q8_codes + group_index * 4096, q8_scales + group_index * 512,
                            position, pid * TILE_N, position < 8, 16, TILE_N)


def head_plane_views(packed):
    """View the existing dp4a_3_3_2 byte stream as its five word planes."""
    import torch

    if packed.ndim != 2 or packed.dtype != torch.uint8 or packed.shape[1] % 32 or not packed.is_contiguous():
        raise ValueError("expected contiguous UINT8 storage with complete 32-code blocks")
    blocks = packed.numel() // 32
    return packed.view(-1).view(torch.int32).split((2 * blocks, blocks, blocks, 2 * blocks, 2 * blocks))


@tr.jit
def _head_stat_index(block, token):
    return (block // 32) * 256 + (token // 4) * 128 + (block % 32) * 4 + token % 4


@tr.jit
def _head_code_index(block, group, token):
    return ((block // 32) * 8 + group) * 256 + (token // 4) * 128 + (block % 32) * 4 + token % 4


@tr.jit
def prep_x_q8_m8(x, codes, stats, screened_count, K: tl.constexpr, tokens=8):
    """Quantize all eight tokens and compute the four-bit and six-bit bound statistics."""
    token = tl.arange(0, 8)
    block = tl.program_id(0) * 4 + tl.arange(0, 4)
    lane = tl.arange(0, 32)
    pos = token[:, None, None] * K + block[None, :, None] * 32 + lane[None, None, :]
    value = tl.load(x + pos, token[:, None, None] < tokens, 0).to(tl.float32).reshape(32, 32)
    amax = tl.max(tl.abs(value), 1)
    d = amax / 127.0
    inv = tl.div_rn(127.0, tl.where(amax > 0.0, amax, 1.0))
    q = tl.minimum(tl.maximum(libdevice.rint(value * inv[:, None]), -127.0), 127.0)
    l1 = tl.sum(tl.abs(value), 1)
    residual = tl.sum(tl.abs(value - q * d[:, None]), 1)
    pad: tl.constexpr = 512.0 * K * 2.0**-23
    err4 = l1 * (7.5 + pad) + residual * (120.5 + pad)
    err6 = l1 * (1.5 + pad) + residual * (126.5 + pad)
    xsum = tl.sum(q, 1) * d
    group = tl.arange(0, 8)
    index = _head_code_index(block[None, :, None], group[None, None, :], token[:, None, None])
    tl.store(codes + index, _word_codes(q, 32).reshape(8, 4, 8))
    index = _head_stat_index(block[None, :], token[:, None])
    stride: tl.constexpr = 8 * (K // 32)
    tl.store(stats + index, d.reshape(8, 4))
    tl.store(stats + stride + index, (xsum * 7.5).reshape(8, 4))
    tl.store(stats + 2 * stride + index, err4.reshape(8, 4))
    tl.store(stats + 3 * stride + index, xsum.reshape(8, 4))
    tl.store(stats + 4 * stride + index, err6.reshape(8, 4))
    if tl.program_id(0) == 0:
        tl.store(screened_count + token, 0)


@tr.jit
def _head_word4(h2lo, h2hi, b5, b4, G: tl.constexpr):
    h2 = h2lo if G < 4 else h2hi
    high = ((h2 >> ((G % 4) * 2)) & 0x03030303) << 6
    return high | (((b5 >> G) & 0x01010101) << 5) | (((b4 >> G) & 0x01010101) << 4)


@tr.jit
def _head_word6(h2lo, h2hi, b5, b4, m2lo, m2hi, G: tl.constexpr):
    m2 = m2lo if G < 4 else m2hi
    mid = ((m2 >> ((G % 4) * 2)) & 0x03030303) << 2
    return _head_word4(h2lo, h2hi, b5, b4, G) | mid


@tr.jit
def _head_screen_block(codes, stats, scale, words, blk, acc, radius, K: tl.constexpr,
                       TOKEN):
    base = _head_stat_index(blk, TOKEN)
    stride: tl.constexpr = 8 * (K // 32)
    d = tl.load(stats + base)[None, :]
    xsum = tl.load(stats + 3 * stride + base)[None, :]
    error = tl.load(stats + 4 * stride + base)[None, :]
    acc_i = words[0].to(tl.int32) & 0
    for g in tl.static_range(8):
        xq = tl.load(codes + _head_code_index(blk, g, TOKEN))[None, :]
        acc_i = _dp4a(words[g].to(tl.int32), xq, acc_i)
    partial = tl.fma(acc_i.to(tl.float32), d, xsum * 1.5)
    return tl.fma(partial, scale, acc), tl.fma(error, tl.abs(scale), radius)


@tr.jit
def _screen4_half(codes, stats, lo, hi, b5, b4, sc, block, dot, rad, K: tl.constexpr, HALF: tl.constexpr):
    zi = lo.to(tl.int32) & 0
    dots = (zi, zi, zi, zi)
    if len(dot) == 8:
        dots += (zi, zi, zi, zi)
    for g in tl.static_range(8):
        w = _head_word4(lo, hi, b5, b4, g).to(tl.int32)
        ptr = codes + _head_code_index(block, g, 0)
        # Retain one group of activation vectors in registers and reload the rest from cache.
        if HALF == 0 and g < 4:
            x = _load4_i32(ptr)
            if len(dot) == 8:
                x += _load4_i32(ptr + 128)
        else:
            x = _load4_i32(ptr, False)
            if len(dot) == 8:
                x += _load4_i32(ptr + 128, False)
        updated = ()
        for t in tl.static_range(len(dot)):
            updated += (_dp4a(w, x[t][None, :], dots[t]),)
        dots = updated
    ptr = stats + _head_stat_index(block, 0)
    stride: tl.constexpr = 8 * (K // 32)
    d = _load4_f32(ptr, False)
    if len(dot) == 8:
        d += _load4_f32(ptr + 128, False)
    ptr += stride
    bias = _load4_f32(ptr, False)
    if len(dot) == 8:
        bias += _load4_f32(ptr + 128, False)
    ptr += stride
    error = _load4_f32(ptr, False)
    if len(dot) == 8:
        error += _load4_f32(ptr + 128, False)
    updated_dot = ()
    updated_rad = ()
    for t in tl.static_range(len(dot)):
        center = tl.fma(dots[t].to(tl.float32), d[t][None, :], bias[t][None, :])
        updated_dot += (tl.fma(sc, center, dot[t]),)
        updated_rad += (tl.fma(tl.abs(sc), error[t][None, :], rad[t]),)
    return updated_dot, updated_rad


@tr.jit
def _prefetch_head_plane(ptr, active, BYTES: tl.constexpr):
    tl.inline_asm_elementwise(
        "{ .reg .pred p; setp.ne.u32 p, $2, 0; @p cp.async.bulk.prefetch.L2.global [$1], $3; mov.u32 $0, 0; }",
        "=r,l,r,n", [ptr, active.to(tl.int32), BYTES], dtype=tl.int32, is_pure=False, pack=1,
    )


@tr.jit
def screen4_dp4a_m8(codes, stats, hi2, b5, b4, weight_scales, screened_upper, block_best_row,
                    N: tl.constexpr, K: tl.constexpr, CTAS: tl.constexpr, TILE_N: tl.constexpr, PREFETCH: tl.constexpr,
                    WARPS: tl.constexpr = 8, QUAD_ONLY: tl.constexpr = False):
    """Publish conservative upper bounds and seed rows from the four-bit centers."""
    layout: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [WARPS, 1], [1, 0])
    rows = gpu.set_layout(tl.arange(0, TILE_N), gpu.SlicedEncoding(1, layout))
    lane = gpu.set_layout(tl.arange(0, 32), gpu.SlicedEncoding(0, layout))
    zero = gpu.set_layout(tl.zeros((TILE_N, 32), tl.float32), layout)
    best = gpu.set_layout(tl.full((TILE_N,), -float("inf"), tl.float32), gpu.SlicedEncoding(1, layout))
    best_row = gpu.set_layout(tl.full((TILE_N,), N, tl.int32), gpu.SlicedEncoding(1, layout))
    best_dots = (best, best, best, best)
    best_rows = (best_row, best_row, best_row, best_row)
    if not QUAD_ONLY:
        best_dots += (best, best, best, best)
        best_rows += (best_row, best_row, best_row, best_row)
    pid = tl.program_id(0)
    rows_per_cta: tl.constexpr = tl.cdiv(N, CTAS)
    limit = tl.minimum((pid + 1) * rows_per_cta, N)
    for start in tl.range(pid * rows_per_cta, limit, TILE_N, disable_licm=True):
        row = start + rows
        valid = row < limit
        if PREFETCH:
            ahead = row + 4 * TILE_N
            prefetch = (ahead[:, None] < limit) & (lane[None, :] == 0)
            off_ahead = ahead[:, None] * (K // 32) + lane[None, :]
            _prefetch_head_plane(hi2.to(tl.pointer_type(tl.uint64)) + off_ahead, prefetch, K // 4)
            _prefetch_head_plane(b5 + off_ahead, prefetch, K // 8)
            _prefetch_head_plane(b4 + off_ahead, prefetch, K // 8)
            _prefetch_head_plane(weight_scales + off_ahead, prefetch, K // 16)
        dot = (zero, zero, zero, zero)
        if not QUAD_ONLY:
            dot += (zero, zero, zero, zero)
        rad = dot
        for half in tl.static_range(K // 1024):
            blk = half * 32 + lane
            off = row[:, None] * (K // 32) + blk[None, :]
            sc = tl.load(weight_scales + off, valid[:, None], 0.0, eviction_policy="evict_first").to(tl.float32)
            pair = tl.load(hi2.to(tl.pointer_type(tl.uint64)) + off, valid[:, None], 0,
                           eviction_policy="evict_first")
            lo, hi = pair.to(tl.uint32), (pair >> 32).to(tl.uint32)
            word5 = tl.load(b5 + off, valid[:, None], 0, eviction_policy="evict_first")
            word4 = tl.load(b4 + off, valid[:, None], 0, eviction_policy="evict_first")
            dot, rad = _screen4_half(codes, stats, lo, hi, word5, word4, sc, blk, dot, rad, K, half)
        next_dots = ()
        next_rows = ()
        for t in tl.static_range(4 if QUAD_ONLY else 8):
            center = tl.sum(dot[t], 1)
            upper = center + tl.sum(rad[t], 1) + 1.0e-5
            upper = tl.where(tl.abs(upper) < float("inf"), upper, float("inf"))
            if screened_upper.dtype.element_ty == tl.float16:
                # Rounding toward +infinity preserves the bound for either sign.
                upper = tl.inline_asm_elementwise(
                    "cvt.rp.f16.f32 $0, $1;", "=h,f", [upper], dtype=tl.float16, is_pure=True, pack=1,
                )
            tl.store(screened_upper + t * N + row, upper, valid)
            better = valid & (center < float("inf")) & (center > best_dots[t])
            next_dots += (tl.where(better, center, best_dots[t]),)
            next_rows += (tl.where(better, row, best_rows[t]),)
        best_dots = next_dots
        best_rows = next_rows
    for t in tl.static_range(4 if QUAD_ONLY else 8):
        _, row = tl.reduce((best_dots[t], best_rows[t]), 0, _argmax_pair)
        tl.store(block_best_row + t * CTAS + pid, row)


@tr.jit
def compact_screen4_m8(screened_upper, threshold, candidates, count, N: tl.constexpr, BLOCK: tl.constexpr):
    token = tl.program_id(1)
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    cutoff = tl.load(threshold + token)
    upper = tl.load(screened_upper + token * N + row, row < N, -float("inf")).to(tl.float32)
    keep = (row < N) & (upper >= cutoff)
    kept = tl.sum(keep.to(tl.int32), 0)
    if kept > 0:
        slot = tl.atomic_add(count + token, kept, sem="relaxed")
        rank = tl.cumsum(keep.to(tl.int32), 0) - 1
        tl.store(candidates + token * N + slot + rank, row, keep)


@tr.jit
def _head_load6(hi2, b5, b4, mid2, off, valid):
    high = tl.load(hi2.to(tl.pointer_type(tl.uint64)) + off, valid, 0)
    lo, hi = high.to(tl.uint32), (high >> 32).to(tl.uint32)
    b5word = tl.load(b5 + off, valid, 0)
    b4word = tl.load(b4 + off, valid, 0)
    mid = tl.load(mid2.to(tl.pointer_type(tl.uint64)) + off, valid, 0)
    mlo, mhi = mid.to(tl.uint32), (mid >> 32).to(tl.uint32)
    words = ()
    for g in tl.static_range(8):
        words += (_head_word6(lo, hi, b5word, b4word, mlo, mhi, g),)
    return words


@tr.jit
def tighten6_from4_dp4a_m8(codes, stats, hi2, b5, b4, mid2, weight_scales,
                                candidates, count, upper, threshold, N: tl.constexpr, K: tl.constexpr,
                                CTAS: tl.constexpr):
    """Compute 6-bit bounds on the compact list and publish the maximum lower bound."""
    token = tl.program_id(1)
    total = tl.load(count + token)
    layout: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [8, 1], [1, 0])
    lane = gpu.set_layout(tl.arange(0, 32), gpu.SlicedEncoding(0, layout))
    iota = gpu.set_layout(tl.arange(0, 8), gpu.SlicedEncoding(1, layout))
    best_lower = -float("inf")
    for start in range(tl.program_id(0) * 8, total, CTAS * 8):
        pos = start + iota
        valid = pos < total
        row = tl.load(candidates + token * N + pos, valid, 0)
        acc = gpu.set_layout(tl.zeros((8, 32), tl.float32), layout)
        rad = acc
        for half in tl.static_range(K // 1024):
            blk = half * 32 + lane
            off = row[:, None] * (K // 32) + blk[None, :]
            sc = tl.load(weight_scales + off, valid[:, None], 0.0).to(tl.float32)
            words = _head_load6(hi2, b5, b4, mid2, off, valid[:, None])
            acc, rad = _head_screen_block(codes, stats, sc, words, blk, acc, rad, K, token)
        dot = tl.sum(acc, 1)
        err = tl.sum(rad, 1) + 1.0e-5
        bound = dot + err
        tl.store(upper + token * N + pos, bound, valid)
        lower = dot - err
        safe = valid & (tl.abs(lower) < float("inf")) & (tl.abs(bound) < float("inf"))
        best_lower = tl.maximum(best_lower, tl.max(tl.where(safe, lower, -float("inf")), 0))
    tl.atomic_max(threshold + token, best_lower, best_lower > -float("inf"), sem="relaxed")


@tr.jit
def _exact_head_dot(x, hi2, b5, b4, mid2, lo2, weight_scales, row, valid,
                    K: tl.constexpr, LAYOUT: tl.constexpr, X_ALIGNED: tl.constexpr):
    lane = gpu.set_layout(tl.arange(0, 32), gpu.SlicedEncoding(0, LAYOUT))
    acc = gpu.set_layout(tl.zeros((row.shape[0], 32), tl.float32), LAYOUT)
    for half in tl.static_range(K // 1024):
        block = lane + half * 32
        off = row[:, None] * (K // 32) + block[None, :]
        scale = tl.load(weight_scales + off, valid[:, None], 0.0).to(tl.float32)
        words = _head_load6(hi2, b5, b4, mid2, off, valid[:, None])
        low = tl.load(lo2.to(tl.pointer_type(tl.uint64)) + off, valid[:, None], 0)
        low0, low1 = low.to(tl.uint32), (low >> 32).to(tl.uint32)
        dot = gpu.set_layout(tl.zeros((row.shape[0], 32), tl.float32), LAYOUT)
        for g in tl.static_range(8):
            low = low0 if g < 4 else low1
            word = words[g] | ((low >> ((g % 4) * 2)) & 0x03030303)
            if X_ALIGNED:
                values = _load4_f32(x + block * 32 + g * 4)
            else:
                values = ()
                for byte in tl.static_range(4):
                    values += (tl.load(x + block * 32 + g * 4 + byte),)
            for byte in tl.static_range(4):
                w = (word >> (byte * 8)).to(tl.int8).to(tl.float32)
                dot = tl.fma(w, values[byte][None, :], dot)
        acc = tl.fma(scale, dot, acc)
    return tl.sum(acc, 1)


@tr.jit
def preseed_exact_m8(x, hi2, b5, b4, mid2, lo2, weight_scales, block_best_row, seeds,
                     partial_value, partial_row, N: tl.constexpr, K: tl.constexpr,
                     BLOCKS: tl.constexpr, SEEDS: tl.constexpr, CTAS: tl.constexpr,
                     STRIDE: tl.constexpr, X_ALIGNED: tl.constexpr):
    """Evaluate the coarse block winners and any in-range caller seeds."""
    token = tl.program_id(1)
    cta = tl.program_id(0)
    layout: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [8, 1], [1, 0])
    iota = gpu.set_layout(tl.arange(0, 8), gpu.SlicedEncoding(1, layout))
    best_value = -float("inf")
    best_row = N
    for step in range(tl.cdiv(BLOCKS + SEEDS, CTAS * 8)):
        pos = (step * CTAS + cta) * 8 + iota
        row = tl.load(block_best_row + token * BLOCKS + pos, pos < BLOCKS, N)
        if SEEDS > 0:
            seed = tl.load(seeds + token * SEEDS + pos - BLOCKS, (pos >= BLOCKS) & (pos < BLOCKS + SEEDS), N)
            row = tl.where(pos < BLOCKS, row, seed)
        valid = (row >= 0) & (row < N)
        if tl.sum(valid.to(tl.int32), 0) > 0:
            score = _exact_head_dot(
                x + token * K, hi2, b5, b4, mid2, lo2, weight_scales, row, valid, K, layout, X_ALIGNED,
            )
            finite = valid & (tl.abs(score) < float("inf"))
            value, index = tl.reduce(
                (tl.where(finite, score, -float("inf")), tl.where(finite, row, N)), 0, _argmax_pair,
            )
            best_value, best_row = _argmax_pair(best_value, best_row, value, index)
    tl.store(partial_value + token * STRIDE + cta, best_value)
    tl.store(partial_row + token * STRIDE + cta, best_row)


@tr.jit
def reduce_head_seed_m8(partial_value, partial_row, threshold, seed_best_value, seed_best_row,
                        CTAS: tl.constexpr, STRIDE: tl.constexpr):
    token = tl.program_id(0)
    pos = token * STRIDE + tl.arange(0, CTAS)
    value, row = tl.reduce((tl.load(partial_value + pos), tl.load(partial_row + pos)), 0, _argmax_pair)
    tl.store(threshold + token, value)
    tl.store(seed_best_value + token, value)
    tl.store(seed_best_row + token, row)


@tr.jit
def exact_refine_argmax_m8(x, hi2, b5, b4, mid2, lo2, weight_scales,
                          candidates, count, upper, threshold, partial_value, partial_row, partial_count,
                          N: tl.constexpr, K: tl.constexpr, CTAS: tl.constexpr, STRIDE: tl.constexpr,
                          X_ALIGNED: tl.constexpr):
    """Filter and score the surviving rows, sharing large lists across CTAs."""
    token = tl.program_id(1)
    cta = tl.program_id(0)
    layout: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [4, 1], [1, 0])
    iota = gpu.set_layout(tl.arange(0, 4), gpu.SlicedEncoding(1, layout))
    total = tl.load(count + token)
    cutoff = tl.load(threshold + token)
    best_value = -float("inf")
    best_row = N
    survivors = 0
    scan_tile: tl.constexpr = 32
    scan_lane = tl.arange(0, scan_tile)
    for batch in range(cta * scan_tile, total, CTAS * scan_tile):
        scan_pos = batch + scan_lane
        scan_bound = tl.load(upper + token * N + scan_pos, scan_pos < total, -float("inf"))
        scan_keep = (scan_pos < total) & ((scan_bound >= cutoff) | ~(tl.abs(scan_bound) < float("inf")))
        bitmap = tl.sum(tl.where(scan_keep, 1 << scan_lane, 0).to(tl.uint32), 0)
        kept = tl.sum(scan_keep.to(tl.int32), 0)
        survivors += kept
        for start in range(0, kept, 4):
            rank = start + iota
            # The one-based rank selects a set bit from the tile's survivor mask.
            offset = tl.inline_asm_elementwise(
                "fns.b32 $0, $1, 0, $2;", "=r,r,r", [bitmap, rank + 1], dtype=tl.int32, is_pure=True, pack=1,
            )
            active = rank < kept
            row = tl.load(candidates + token * N + batch + offset, active, N)
            score = _exact_head_dot(
                x + token * K, hi2, b5, b4, mid2, lo2, weight_scales, row, active, K, layout, X_ALIGNED,
            )
            value, index = tl.reduce((tl.where(active, score, -float("inf")), row), 0, _argmax_pair)
            best_value, best_row = _argmax_pair(best_value, best_row, value, index)
    pos = token * STRIDE + cta
    tl.store(partial_value + pos, best_value)
    tl.store(partial_row + pos, best_row)
    tl.store(partial_count + token * CTAS + cta, survivors)


@tr.jit
def reduce_head_result_m8(partial_value, partial_row, partial_count, seed_best_value, seed_best_row,
                          final_count, result, CTAS: tl.constexpr, STRIDE: tl.constexpr):
    token = tl.program_id(0)
    pos = token * STRIDE + tl.arange(0, CTAS)
    value, row = tl.reduce((tl.load(partial_value + pos), tl.load(partial_row + pos)), 0, _argmax_pair)
    _, row = _argmax_pair(tl.load(seed_best_value + token), tl.load(seed_best_row + token), value, row)
    tl.store(result + token, row)
    tl.store(final_count + token, tl.sum(tl.load(partial_count + token * CTAS + tl.arange(0, CTAS)), 0))


_HEAD_SCREEN_CTAS = 216
_HEAD_SCREEN_TILE_N = 8
_HEAD_SCREEN_QUAD_TILE_N = 16
_HEAD_SCREEN_WARPS = 4
_HEAD_SCREEN_PREFETCH = False
_HEAD_SEED_CTAS = 16
_HEAD_TIGHTEN_CTAS = 32
_HEAD_REFINE_CTAS = 8


class HeadM8Workspace(NamedTuple):
    codes: "torch.Tensor"
    stats: "torch.Tensor"
    threshold: "torch.Tensor"
    screened_rows: "torch.Tensor"
    screened_count: "torch.Tensor"
    upper: "torch.Tensor"
    final_count: "torch.Tensor"
    result: "torch.Tensor"
    screened_upper: "torch.Tensor"
    block_best_row: "torch.Tensor"
    seed_best_value: "torch.Tensor"
    seed_best_row: "torch.Tensor"
    partial_value: "torch.Tensor"
    partial_row: "torch.Tensor"
    partial_count: "torch.Tensor"


def head_m8_workspace(x, n):
    """Allocate graph-capture-safe scratch, with room for every candidate on ties."""
    import torch

    k = x.shape[1]
    return HeadM8Workspace(
        codes=torch.empty((k // 1024, 8, 2, 32, 4), dtype=torch.int32, device=x.device),
        stats=torch.empty((5, k // 1024, 2, 32, 4), dtype=torch.float32, device=x.device),
        threshold=torch.empty(8, dtype=torch.float32, device=x.device),
        screened_rows=torch.empty((8, n), dtype=torch.int32, device=x.device),
        screened_count=torch.empty(8, dtype=torch.int32, device=x.device),
        upper=torch.empty((8, n), dtype=torch.float32, device=x.device),
        final_count=torch.empty(8, dtype=torch.int32, device=x.device),
        result=torch.empty(8, dtype=torch.int32, device=x.device),
        screened_upper=torch.empty((8, n), dtype=torch.float16, device=x.device),
        block_best_row=torch.empty((8, _HEAD_SCREEN_CTAS), dtype=torch.int32, device=x.device),
        seed_best_value=torch.empty(8, dtype=torch.float32, device=x.device),
        seed_best_row=torch.empty(8, dtype=torch.int32, device=x.device),
        partial_value=torch.empty((8, _HEAD_SEED_CTAS), dtype=torch.float32, device=x.device),
        partial_row=torch.empty((8, _HEAD_SEED_CTAS), dtype=torch.int32, device=x.device),
        partial_count=torch.empty((8, _HEAD_REFINE_CTAS), dtype=torch.int32, device=x.device),
    )


def launch_screened_head_m8(x, planes, weight_scales, seeds, scratch, *, result_out=None, check_spills=False):
    """Run the lossless head with nonnegative packed scales and FP32 activations.

    Exact scores from coarse block winners establish a cutoff for each token.
    The per-token seed list can be empty or padded with -1. All tensors, including
    scratch and the packed weight, must remain live until the stream completes.
    """
    n, groups = weight_scales.shape
    k = groups * 32
    seed_count = 0 if seeds is None else seeds.shape[1]
    tokens = x.shape[0]
    if x.shape != (tokens, k) or not 1 <= tokens <= 8 or k % 1024 or not 0 <= seed_count <= 256:
        raise ValueError("expected x[T, K] for 1–8 tokens and K divisible by 1024, with up to 256 seeds per row")
    if seeds is not None and seeds.shape[0] != tokens:
        raise ValueError("expected one seed list per active token")
    prep = prep_x_q8_m8[(k // 128,)](
        x, scratch.codes, scratch.stats, scratch.screened_count, k, tokens, num_warps=8, enable_fp_fusion=False,
    )
    prefetch = _HEAD_SCREEN_PREFETCH and all(t.data_ptr() % 16 == 0 for t in (*planes[:3], weight_scales))
    x_aligned = x.data_ptr() % 16 == 0
    quad_only = tokens <= 4
    screen_tile = _HEAD_SCREEN_QUAD_TILE_N if quad_only else _HEAD_SCREEN_TILE_N
    screen = screen4_dp4a_m8[(_HEAD_SCREEN_CTAS,)](
        scratch.codes, scratch.stats, *planes[:3], weight_scales, scratch.screened_upper, scratch.block_best_row,
        n, k, _HEAD_SCREEN_CTAS, screen_tile, prefetch,
        WARPS=_HEAD_SCREEN_WARPS, QUAD_ONLY=quad_only, num_warps=_HEAD_SCREEN_WARPS,
    )
    stride = seed_ctas = _HEAD_SEED_CTAS
    seed = preseed_exact_m8[(seed_ctas, tokens)](
        x, *planes, weight_scales, scratch.block_best_row, seeds, scratch.partial_value, scratch.partial_row,
        n, k, _HEAD_SCREEN_CTAS, seed_count, seed_ctas, stride, x_aligned, num_warps=8,
    )
    seed_best = reduce_head_seed_m8[(tokens,)](
        scratch.partial_value, scratch.partial_row, scratch.threshold, scratch.seed_best_value, scratch.seed_best_row,
        seed_ctas, stride, num_warps=1,
    )
    compact = compact_screen4_m8[(tr.cdiv(n, 1024), tokens)](
        scratch.screened_upper, scratch.threshold, scratch.screened_rows, scratch.screened_count, n, 1024,
    )
    tighten = tighten6_from4_dp4a_m8[(_HEAD_TIGHTEN_CTAS, tokens)](
        scratch.codes, scratch.stats, *planes[:4], weight_scales,
        scratch.screened_rows, scratch.screened_count, scratch.upper, scratch.threshold,
        n, k, _HEAD_TIGHTEN_CTAS, num_warps=8,
    )
    refine = exact_refine_argmax_m8[(_HEAD_REFINE_CTAS, tokens)](
        x, *planes, weight_scales, scratch.screened_rows, scratch.screened_count, scratch.upper, scratch.threshold,
        scratch.partial_value, scratch.partial_row, scratch.partial_count, n, k, _HEAD_REFINE_CTAS, stride, x_aligned,
    )
    result = scratch.result if result_out is None else result_out
    finalize = reduce_head_result_m8[(tokens,)](
        scratch.partial_value, scratch.partial_row, scratch.partial_count,
        scratch.seed_best_value, scratch.seed_best_row,
        scratch.final_count, result, _HEAD_REFINE_CTAS, stride, num_warps=1,
    )
    if check_spills:
        require_spill_free(prep, screen, seed, seed_best, compact, tighten, refine, finalize)
    return result


@tr.jit
def _materialize_head_logits(x, hi2, b5, b4, mid2, lo2, scales, out, N: tl.constexpr, K: tl.constexpr):
    layout: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [8, 1], [1, 0])
    row = tl.program_id(0) * 8 + gpu.set_layout(tl.arange(0, 8), gpu.SlicedEncoding(1, layout))
    valid = row < N
    score = _exact_head_dot(x, hi2, b5, b4, mid2, lo2, scales, row, valid, K, layout, True)
    tl.store(out + row, score, valid)


def materialize_verify_logits(x, planes, scales, out):
    """Evaluate one row with the same exact dot product used by the screened head."""
    n, groups = scales.shape
    _materialize_head_logits[(tr.cdiv(n, 8),)](x, *planes, scales, out, n, groups * 32, num_warps=8)


def require_spill_free(*kernels):
    """Check the resources of the loaded CUDA functions."""
    for kernel in kernels:
        if kernel is not None and kernel.n_spills != 0:
            raise RuntimeError(f"{kernel.name} reports {kernel.n_spills} register spills")
