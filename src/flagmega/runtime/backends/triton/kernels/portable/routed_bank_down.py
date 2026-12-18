# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
# Triton JIT parameters and constexpr names follow the generated launch ABI.
"""SM90 half-warp native bank loads and ordered MoE reduction."""

import triton
import triton.language as tl
from triton.experimental.tle.language import gpu
from triton.language.extra import libdevice

from flagmega.runtime.backends.triton.kernels.nvidia.sm120.iq4_xs_q8_1.common import iq4_xs_packets
from flagmega.runtime.backends.triton.kernels.portable.routed_bank_gate_up import _q8_1_reciprocal, _q8_1_round


@triton.jit
def _pack_q8(code):
    return tl.inline_asm_elementwise(
        """{
        .reg .b32 other, pair;
        shfl.sync.bfly.b32 other, $1, 1, 31, -1;
        prmt.b32 pair, $1, other, 0x0040;
        shfl.sync.bfly.b32 other, pair, 2, 31, -1;
        prmt.b32 $0, pair, other, 0x5410;
        }""",
        "=r,r", [code], dtype=tl.uint32, is_pure=True, pack=1,
    )


@triton.jit
def _load_unaligned_word(base, CACHE: tl.constexpr):
    modifier: tl.constexpr = ".cg" if CACHE == 2 else ""
    eviction: tl.constexpr = "evict_first" if CACHE == 1 else ""
    return (tl.load(base, cache_modifier=modifier, eviction_policy=eviction).to(tl.uint32)
            | (tl.load(base + 1, cache_modifier=modifier, eviction_policy=eviction).to(tl.uint32) << 8)
            | (tl.load(base + 2, cache_modifier=modifier, eviction_policy=eviction).to(tl.uint32) << 16)
            | (tl.load(base + 3, cache_modifier=modifier, eviction_policy=eviction).to(tl.uint32) << 24))


@triton.jit
def _xor(value, delta: tl.constexpr):
    return tl.inline_asm_elementwise(
        "shfl.sync.bfly.b32 $0, $1, $2, 31, -1;", "=r,r,n", [value.to(tl.uint32, bitcast=True), delta],
        dtype=tl.uint32, is_pure=True, pack=1,
    ).to(value.dtype, bitcast=True)


@triton.jit
def _idx(value, source_lane: tl.constexpr):
    return tl.inline_asm_elementwise(
        "shfl.sync.idx.b32 $0, $1, $2, 31, -1;", "=r,r,n",
        [value.to(tl.uint32, bitcast=True), source_lane],
        dtype=tl.uint32, is_pure=True, pack=1,
    ).to(value.dtype, bitcast=True)


@triton.jit
def _exact_q8(x):
    maximum = tl.max(tl.abs(x), 1)[:, None]
    inverse = tl.div_rn(127.0, tl.where(maximum > 0.0, maximum, 1.0))
    scale = tl.where(maximum > 0.0, tl.div_rn(1.0, inverse), 0.0)
    return libdevice.round(x * inverse), scale


@triton.jit
def _quantize(x, Q5: tl.constexpr, EXACT_DIV: tl.constexpr):
    if EXACT_DIV:
        rounded, scale = _exact_q8(x)
        code = rounded.to(tl.int32)
    else:
        code, scale = _quantize_approx(x)
    if Q5:
        total = tl.sum(code, 1)[:, None].to(tl.float32)
        metadata = tl.inline_asm_elementwise(
            "cvt.rn.f16x2.f32 $0, $2, $1;", "=r,f,f", [scale, total * scale],
            dtype=tl.uint32, is_pure=True, pack=1,
        )
    else:
        metadata = scale.to(tl.uint32, bitcast=True)
    first = _pack_q8(code)
    return first, _xor(first, 4), metadata


@triton.jit
def _quantize_approx(x):
    return _quantize_approx_group(x, tl.max(tl.abs(x), 1)[:, None])


@triton.jit
def _quantize_approx_group(x, maximum):
    # Refine both reciprocals with FMA. Rescale tiny groups before taking
    # the reciprocal to keep the approximate instruction in its normal range.
    code, scale = tl.inline_asm_elementwise(
        """{
        .reg .f32 a, x, d, inv, neg_a, neg_inv, error, y, bias;
        .reg .b32 bits;
        .reg .pred zero, tiny;
        setp.eq.f32 zero, $3, 0f00000000;
        setp.lt.f32 tiny, $3, 0f30000000;
        mov.f32 a, $3;
        mov.f32 x, $2;
        @tiny mul.rn.f32 a, a, 0f4f800000;
        @tiny mul.rn.f32 x, x, 0f4f800000;
        mul.rn.f32 d, a, 0f3c010204;
        rcp.approx.ftz.f32 inv, d;
        neg.f32 neg_a, a;
        fma.rn.f32 error, neg_a, inv, 0f42fe0000;
        mul.rn.f32 error, error, 0f3c010204;
        fma.rn.f32 inv, inv, error, inv;
        neg.f32 neg_inv, inv;
        fma.rn.f32 error, neg_inv, d, 0f3f800000;
        fma.rn.f32 d, d, error, d;
        mul.rn.f32 y, x, inv;
        mov.b32 bits, y;
        lop3.b32 bits, bits, 0x80000000, 0x3f000000, 0xea;
        mov.b32 bias, bits;
        add.rz.f32 y, y, bias;
        cvt.rzi.s32.f32 $0, y;
        @tiny mul.rn.f32 d, d, 0f2f800000;
        @zero mov.b32 $0, 0;
        @zero mov.f32 d, 0f00000000;
        mov.f32 $1, d;
        }""",
        "=r,=f,f,f", [x, maximum], dtype=(tl.int32, tl.float32), is_pure=True, pack=1,
    )
    return code, scale


@triton.jit
def _store_pair(ptr, first, second, mask):
    tl.inline_asm_elementwise(
        """{ .reg .pred p; setp.ne.u32 p, $4, 0;
        @p st.shared.v2.u32 [$1], {$2, $3}; mov.u32 $0, 0; }""",
        "=r,l,r,r,r", [ptr, first, second, mask.to(tl.int32)], dtype=tl.int32, is_pure=False, pack=1,
    )


@triton.jit
def _load_shared_pair(pointer):
    return tl.inline_asm_elementwise(
        "ld.shared.v2.u32 {$0, $1}, [$2];", "=r,=r,l", [pointer],
        dtype=(tl.uint32, tl.uint32), is_pure=True, pack=1,
    )


@triton.jit
def _store_word(ptr, value, mask):
    tl.inline_asm_elementwise(
        """{ .reg .pred p; setp.ne.u32 p, $3, 0;
        @p st.shared.b32 [$1], $2; mov.u32 $0, 0; }""",
        "=r,l,r,r", [ptr, value.to(tl.uint32, bitcast=True), mask.to(tl.int32)],
        dtype=tl.int32, is_pure=False, pack=1,
    )


@triton.jit
def _pair(bank, offset, ALIGNED: tl.constexpr, CACHE: tl.constexpr):
    if ALIGNED:
        if CACHE == 1:
            return tl.inline_asm_elementwise(
                "ld.global.cs.v2.u32 {$0, $1}, [$2];", "=r,=r,l", [bank + offset],
                dtype=(tl.uint32, tl.uint32), is_pure=True, pack=1,
            )
        modifier: tl.constexpr = ".cg" if CACHE == 2 else ""
        bits = tl.load(bank.to(tl.pointer_type(tl.uint64)) + offset // 8, cache_modifier=modifier)
        return bits.to(tl.uint32), (bits >> 32).to(tl.uint32)
    base = bank + offset
    return _load_unaligned_word(base, CACHE), _load_unaligned_word(base + 4, CACHE)


@triton.jit
def _activation_pair(codes, group, part):
    bits = tl.load(codes + group * 4 + part)
    return bits.to(tl.uint32), (bits >> 32).to(tl.uint32)


@triton.jit
def _dp4a(weight, value, acc):
    return tl.inline_asm_elementwise(
        "dp4a.s32.s32 $0, $1, $2, $3;", "=r,r,r,r", [weight, value, acc],
        dtype=tl.int32, is_pure=True, pack=1,
    )


@triton.jit
def _half(bits):
    return bits.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)


@triton.jit
def _iq4_lane(bank, offset, lane, block, codes, scales, ALIGNED: tl.constexpr, CACHE: tl.constexpr):
    header, scale_bits = _pair(bank, offset, ALIGNED, CACHE)
    first, second = _pair(bank, offset + 8 + lane * 8, ALIGNED, CACHE)
    group = lane // 2
    scale = (((scale_bits >> (group * 4)) & 15)
             | (((header >> (16 + group * 2)) & 3) << 4)).to(tl.int32) - 32
    a0, a1 = _activation_pair(codes, block * 8 + group, lane % 2)
    b0, b1 = _activation_pair(codes, block * 8 + group, lane % 2 + 2)
    x0, y0 = iq4_xs_packets(first)
    x1, y1 = iq4_xs_packets(second)
    dot = _dp4a(y1, b1, _dp4a(x1, a1, _dp4a(y0, b0, _dp4a(x0, a0, 0))))
    dot += _xor(dot, 1)
    dx = tl.load(scales + block * 8 + group).to(tl.float32, bitcast=True)
    score = (dot * scale).to(tl.float32) * dx * _half(header)
    pair = score + _xor(score, 4)
    return pair + _xor(pair, 2)


@triton.jit
def _signed_byte(packet, byte):
    return tl.inline_asm_elementwise(
        "{ .reg .s32 q; bfe.s32 q, $1, $2, 8; cvt.rn.f32.s32 $0, q; }",
        "=f,r,r", [packet, tl.cast(byte * 8, tl.int32)], dtype=tl.float32, is_pure=True, pack=1,
    )


@triton.jit
def _iq4_fp32_lane(bank, offset, lane, block, activation, ALIGNED: tl.constexpr, CACHE: tl.constexpr):
    header, scale_bits = _pair(bank, offset, ALIGNED, CACHE)
    first, second = _pair(bank, offset + 8 + lane * 8, ALIGNED, CACHE)
    group = lane // 2
    scale = (((scale_bits >> (group * 4)) & 15)
             | (((header >> (16 + group * 2)) & 3) << 4)).to(tl.float32) - 32.0
    delta = _half(header) * scale
    x0, y0 = iq4_xs_packets(first)
    x1, y1 = iq4_xs_packets(second)
    source = activation + block * 256 + group * 32 + lane % 2 * 8
    acc = tl.full((8, 32), 0., tl.float32) + 0. * delta
    for packet in tl.static_range(4):
        if packet == 0:
            word, start = x0, 0
        elif packet == 1:
            word, start = x1, 4
        elif packet == 2:
            word, start = y0, 16
        else:
            word, start = y1, 20
        for byte in tl.static_range(4):
            weight = delta * _signed_byte(word, byte)
            acc += weight * tl.load(source + start + byte)
    acc += _xor(acc, 4)
    acc += _xor(acc, 2)
    return acc + _xor(acc, 1)


@triton.jit
def _column_packet(word, lane):
    return tl.inline_asm_elementwise(
        "shfl.sync.idx.b32 $0, $1, $2, 31, -1;", "=r,r,r",
        [word, lane.to(tl.int32)], dtype=word.dtype, is_pure=True, pack=1,
    )


@triton.jit
def _iq4_fp32_exact_lane(bank, offset, lane, block, activation, ALIGNED: tl.constexpr, CACHE: tl.constexpr):
    header, scale_bits = _pair(bank, offset, ALIGNED, CACHE)
    first, second = _pair(bank, offset + 8 + (lane % 16) * 8, ALIGNED, CACHE)
    column = lane % 8
    chunk = lane // 8
    source = activation + (block // 2 * 512 + chunk * 128 + (column ^ (chunk * 8)))
    acc = tl.full((8, 32), 0., tl.float32)
    # Each eight-lane group owns a K128 chunk. Match the SIMT column order:
    # seed with the second rounded product, fuse the first product, then
    # accumulate columns c+16 through c+120 in increasing order.
    for group_in_chunk in tl.static_range(4):
        group = chunk % 2 * 4 + group_in_chunk
        sc = (((scale_bits >> (group * 4)) & 15)
              | (((header >> (16 + group * 2)) & 3) << 4)).to(tl.float32) - 32.0
        delta = _half(header) * sc
        packet_lane = chunk * 8 + group_in_chunk * 2
        # Exchange the four-byte words before applying the codebook.
        word0 = tl.where(column < 4, _column_packet(first, packet_lane),
                         _column_packet(second, packet_lane))
        word1 = tl.where(column < 4, _column_packet(first, packet_lane + 1),
                         _column_packet(second, packet_lane + 1))
        low0, high0 = iq4_xs_packets(word0)
        low1, high1 = iq4_xs_packets(word1)
        # Load each lane's four columns with distinct shared-memory banks
        # across all four chunks. The same permutation is used at store.
        base = source + group_in_chunk * 32
        byte = column % 4
        w0 = delta * _signed_byte(low0, byte)
        w1 = delta * _signed_byte(low1, byte)
        a0 = tl.load(base)
        a1 = tl.load(activation + block // 2 * 512 + chunk * 128 + group_in_chunk * 32 + ((column + 8) ^ (chunk * 8)))
        a2 = tl.load(activation + block // 2 * 512 + chunk * 128 + group_in_chunk * 32 + ((column + 16) ^ (chunk * 8)))
        a3 = tl.load(activation + block // 2 * 512 + chunk * 128 + group_in_chunk * 32 + ((column + 24) ^ (chunk * 8)))
        if group_in_chunk == 0:
            acc = tl.fma(w0, a0, libdevice.mul_rn(w1, a1))
        else:
            acc = tl.fma(w0, a0, acc)
            acc = tl.fma(w1, a1, acc)
        acc = tl.fma(delta * _signed_byte(high0, byte), a2, acc)
        acc = tl.fma(delta * _signed_byte(high1, byte), a3, acc)
    acc += _xor(acc, 1)
    acc += _xor(acc, 4)
    return acc + _xor(acc, 2)


@triton.jit
def _scale_min(first, second, high, group):
    shift = (group % 4) * 8
    scales = first >> shift
    minima = second >> shift
    upper = high >> shift
    scale = tl.where(group < 4, scales & 63, (upper & 15) | ((scales >> 2) & 48))
    minimum = tl.where(group < 4, minima & 63, ((upper >> 4) & 15) | ((minima >> 2) & 48))
    return scale.to(tl.float32), minimum.to(tl.float32)


@triton.jit
def _q5_lane(bank, offset, lane, block, codes, scales, ALIGNED: tl.constexpr, CACHE: tl.constexpr):
    dm, s0 = _pair(bank, offset, ALIGNED, CACHE)
    s1, s2 = _pair(bank, offset + 8, ALIGNED, CACHE)
    hi0, hi1 = _pair(bank, offset + 16 + (lane % 4) * 8, ALIGNED, CACHE)
    lo0, lo1 = _pair(bank, offset + 48 + lane * 8, ALIGNED, CACHE)
    return _q5_accumulate((dm, s0, s1, s2, hi0, hi1, lo0, lo1), lane, block, codes, scales)


@triton.jit
def _q5_accumulate(weights, lane, block, codes, scales):
    dm, s0, s1, s2, hi0, hi1, lo0, lo1 = weights
    even = (lane // 4) * 2
    odd = even + 1
    we0 = (lo0 & 0x0f0f0f0f) | (((hi0 >> even) << 4) & 0x10101010)
    we1 = (lo1 & 0x0f0f0f0f) | (((hi1 >> even) << 4) & 0x10101010)
    wo0 = ((lo0 >> 4) & 0x0f0f0f0f) | (((hi0 >> odd) << 4) & 0x10101010)
    wo1 = ((lo1 >> 4) & 0x0f0f0f0f) | (((hi1 >> odd) << 4) & 0x10101010)
    xe0, xe1 = _activation_pair(codes, block * 8 + even, lane % 4)
    xo0, xo1 = _activation_pair(codes, block * 8 + odd, lane % 4)
    dot_e = _dp4a(we1, xe1, _dp4a(we0, xe0, 0))
    dot_o = _dp4a(wo1, xo1, _dp4a(wo0, xo0, 0))
    dot_e += _xor(dot_e, 2)
    dot_o += _xor(dot_o, 2)
    dot_e += _xor(dot_e, 1)
    dot_o += _xor(dot_o, 1)
    ds_e, ds_o = _load_shared_pair(scales + block * 8 + even)
    sc_e, mn_e = _scale_min(s0, s1, s2, even)
    sc_o, mn_o = _scale_min(s0, s1, s2, odd)
    d, dmin = _half(dm), _half(dm >> 16)
    score_e = (d * sc_e) * (dot_e.to(tl.float32) * _half(ds_e)) - (dmin * mn_e) * _half(ds_e >> 16)
    score_o = (d * sc_o) * (dot_o.to(tl.float32) * _half(ds_o)) - (dmin * mn_o) * _half(ds_o >> 16)
    return (score_e + _xor(score_e, 4)) + (score_o + _xor(score_o, 4))


@triton.jit
def routed_down(value, ids, bank, scores, result, K: tl.constexpr, N: tl.constexpr,
                TILE: tl.constexpr, Q5: tl.constexpr, ALIGNED: tl.constexpr = True,
                EXACT_DIV: tl.constexpr = False, FP32_SIMT: tl.constexpr = False,
                EXACT_REDUCTION: tl.constexpr = False, CACHE: tl.constexpr = 0):
    layout: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [8, 1], [1, 0])
    warp = gpu.set_layout(tl.arange(0, 8), gpu.SlicedEncoding(1, layout))[:, None]
    lane = gpu.set_layout(tl.arange(0, 32), gpu.SlicedEncoding(0, layout))[None, :]
    groups: tl.constexpr = K // 32
    block_bytes: tl.constexpr = 176 if Q5 else 136
    row_bytes: tl.constexpr = K // 256 * block_bytes
    if FP32_SIMT:
        activation_memory = gpu.alloc((8 * K,), tl.float32, nv_mma_shared_layout=False)
        activation = gpu.local_ptr(activation_memory, (0,)) + warp * K
    else:
        code_memory = gpu.alloc((8 * groups * 4,), tl.uint64, nv_mma_shared_layout=False)
        scale_memory = gpu.alloc((8 * groups,), tl.uint32, nv_mma_shared_layout=False)
        codes = gpu.local_ptr(code_memory, (0,)) + warp * groups * 4
        scales = gpu.local_ptr(scale_memory, (0,)) + warp * groups
    output_memory = gpu.alloc((TILE * 8,), tl.float32, nv_mma_shared_layout=False)
    partial = gpu.local_ptr(output_memory, (0,))

    # Each warp writes and reads its own activation packets. A warp fence
    # orders these shared writes without synchronizing independent experts.
    for group in tl.range(groups, loop_unroll_factor=4):
        x = tl.load(value + warp * K + group * 32 + lane)
        if FP32_SIMT:
            rounded, scale = _exact_q8(x)
            column = lane
            if EXACT_REDUCTION:
                column = lane ^ ((group // 4 % 4) * 8)
            _store_word(activation + group * 32 + column, rounded * scale, lane >= 0)
        else:
            first, second, metadata = _quantize(x, Q5, EXACT_DIV)
            _store_pair(codes + group * 4 + lane // 8, first, second, lane % 8 == 0)
            _store_word(scales + group + 0 * lane, metadata, lane == 0)
    tl.inline_asm_elementwise(
        "bar.warp.sync -1; mov.u32 $0, 0;", "=r,r", [lane], dtype=tl.int32, is_pure=False, pack=1,
    )

    expert = tl.load(ids + warp).to(tl.int64)
    score = tl.load(scores + warp).to(tl.float32)
    first_row = tl.program_id(0) * TILE
    for row in tl.static_range(TILE):
        base = (expert * N + first_row + row) * row_bytes
        acc = gpu.set_layout(tl.full((8, 32), 0., tl.float32), layout)
        # The two half warps issue contiguous 64-bit loads for adjacent K256 blocks.
        for pair in tl.static_range(K // 512):
            block = pair * 2 + lane // 16
            offset = base + block * block_bytes
            if Q5:
                half = _q5_lane(bank, offset, lane % 16, block, codes, scales, ALIGNED, CACHE)
            elif EXACT_REDUCTION:
                half = _iq4_fp32_exact_lane(bank, offset, lane, block, activation, ALIGNED, CACHE)
            elif FP32_SIMT:
                half = _iq4_fp32_lane(bank, offset, lane % 16, block, activation, ALIGNED, CACHE)
            else:
                half = _iq4_lane(bank, offset, lane % 16, block, codes, scales, ALIGNED, CACHE)
            # Match the SIMT K128 loop by accumulating the four chunks in order.
            acc += _idx(half, 0)
            acc += _idx(half, 8)
            acc += _idx(half, 16)
            acc += _idx(half, 24)
        weighted = acc * score
        _store_word(partial + row * 8 + warp + 0 * lane, weighted, lane == 0)

    tl.debug_barrier()
    writer = (warp == 0) & (lane < TILE)
    value = tl.load(partial + lane * 8, writer, 0.)
    for route in tl.static_range(1, 8):
        value += tl.load(partial + lane * 8 + route, writer, 0.)
    tl.store(result + first_row + tl.broadcast_to(lane, (8, 32)), value, writer)


@triton.jit
def _shfl_idx_reg(value, src_lane):
    return tl.inline_asm_elementwise(
        "shfl.sync.idx.b32 $0, $1, $2, 31, -1;",
        "=r,r,r", [value.to(tl.uint32, bitcast=True), src_lane],
        dtype=tl.uint32, is_pure=True, pack=1,
    ).to(value.dtype, bitcast=True)


@triton.jit
def _load_activation_stripe(value, stripe, lane, VECTOR_SOURCE: tl.constexpr):
    sublane = lane & 7
    group = stripe * 4 + (lane >> 3)
    ptr = value + group * 32 + sublane * 4
    if VECTOR_SOURCE:
        x0, x1, x2, x3 = tl.inline_asm_elementwise(
            "ld.global.v4.f32 {$0, $1, $2, $3}, [$4];",
            "=f,=f,=f,=f,l", [ptr],
            dtype=(tl.float32, tl.float32, tl.float32, tl.float32), is_pure=True, pack=1,
        )
    else:
        x0 = tl.load(ptr).to(tl.float32)
        x1 = tl.load(ptr + 1).to(tl.float32)
        x2 = tl.load(ptr + 2).to(tl.float32)
        x3 = tl.load(ptr + 3).to(tl.float32)
    maximum = tl.maximum(tl.maximum(tl.abs(x0), tl.abs(x1)), tl.maximum(tl.abs(x2), tl.abs(x3)))
    for step in tl.static_range(3):
        maximum = tl.maximum(maximum, _xor(maximum, 4 >> step))
    return group, sublane, x0, x1, x2, x3, maximum


@triton.jit
def _prepare_x_deq_transposed(value, x_deq, stripe, lane, VECTOR_SOURCE: tl.constexpr):
    group, sublane, x0, x1, x2, x3, maximum = _load_activation_stripe(value, stripe, lane, VECTOR_SOURCE)
    inverse = tl.div_rn(127., tl.where(maximum > 0., maximum, 1.))
    scale = tl.where(maximum > 0., tl.div_rn(1., inverse), 0.)
    d0 = libdevice.round(x0 * inverse) * scale
    d1 = libdevice.round(x1 * inverse) * scale
    d2 = libdevice.round(x2 * inverse) * scale
    d3 = libdevice.round(x3 * inverse) * scale
    s = sublane >> 1
    tk0 = (sublane & 1) * 4
    gmask = group & 7
    base = x_deq + group * 32 + s
    _store_word(base + ((tk0 + 0) ^ gmask) * 4, d0, lane >= 0)
    _store_word(base + ((tk0 + 1) ^ gmask) * 4, d1, lane >= 0)
    _store_word(base + ((tk0 + 2) ^ gmask) * 4, d2, lane >= 0)
    _store_word(base + ((tk0 + 3) ^ gmask) * 4, d3, lane >= 0)


@triton.jit
def _decode_and_fma_one(ws, pa, pb, sel_byte, x0, x1, x2, x3, k128_acc, FIRST: tl.constexpr):
    t0 = tl.full((), 0xbfad9881, tl.uint32)
    t1 = tl.full((), 0xf6eaddcf, tl.uint32)
    t2 = tl.full((), 0x26190d01, tl.uint32)
    t3 = tl.full((), 0x71594535, tl.uint32)
    # Match the reference's first product and subsequent FMA order within K128.
    if FIRST:
        return tl.inline_asm_elementwise(
            """{ .reg .b32 idx, sel, lo, hi, pk; .reg .s32 b; .reg .f32 wv, q;
            prmt.b32 idx, $2, $3, $4;
            and.b32 sel, idx, 0x8888; shr.u32 sel, sel, 1; or.b32 sel, sel, 0x3210;
            and.b32 idx, idx, 0x7777;
            prmt.b32 lo, $5, $6, idx;
            prmt.b32 hi, $7, $8, idx;
            prmt.b32 pk, lo, hi, sel;
            bfe.s32 b, pk, 16, 8; cvt.rn.f32.s32 q, b; mul.rn.f32 wv, $1, q; mul.rn.f32 $0, wv, $10;
            bfe.s32 b, pk,  0, 8; cvt.rn.f32.s32 q, b; mul.rn.f32 wv, $1, q; fma.rn.f32 $0, wv, $9,  $0;
            bfe.s32 b, pk,  8, 8; cvt.rn.f32.s32 q, b; mul.rn.f32 wv, $1, q; fma.rn.f32 $0, wv, $11, $0;
            bfe.s32 b, pk, 24, 8; cvt.rn.f32.s32 q, b; mul.rn.f32 wv, $1, q; fma.rn.f32 $0, wv, $12, $0;
            }""",
            "=f,f,r,r,r,r,r,r,r,f,f,f,f",
            [ws, pa, pb, sel_byte, t0, t1, t2, t3, x0, x1, x2, x3],
            dtype=tl.float32, is_pure=True, pack=1,
        )
    else:
        return tl.inline_asm_elementwise(
            """{ .reg .b32 idx, sel, lo, hi, pk; .reg .s32 b; .reg .f32 wv, q;
            prmt.b32 idx, $2, $3, $4;
            and.b32 sel, idx, 0x8888; shr.u32 sel, sel, 1; or.b32 sel, sel, 0x3210;
            and.b32 idx, idx, 0x7777;
            prmt.b32 lo, $5, $6, idx;
            prmt.b32 hi, $7, $8, idx;
            prmt.b32 pk, lo, hi, sel;
            bfe.s32 b, pk,  0, 8; cvt.rn.f32.s32 q, b; mul.rn.f32 wv, $1, q; fma.rn.f32 $0, wv, $9,  $13;
            bfe.s32 b, pk, 16, 8; cvt.rn.f32.s32 q, b; mul.rn.f32 wv, $1, q; fma.rn.f32 $0, wv, $10, $0;
            bfe.s32 b, pk,  8, 8; cvt.rn.f32.s32 q, b; mul.rn.f32 wv, $1, q; fma.rn.f32 $0, wv, $11, $0;
            bfe.s32 b, pk, 24, 8; cvt.rn.f32.s32 q, b; mul.rn.f32 wv, $1, q; fma.rn.f32 $0, wv, $12, $0;
            }""",
            "=f,f,r,r,r,r,r,r,r,f,f,f,f,f",
            [ws, pa, pb, sel_byte, t0, t1, t2, t3, x0, x1, x2, x3, k128_acc],
            dtype=tl.float32, is_pure=True, pack=1,
        )


@triton.jit
def _pair_step_a_simt(weights, lane):
    header, scales, w0, w1 = weights
    even = (lane & 1) == 0
    recv = _xor(tl.where(even, w1, w0), 1)
    wa = tl.where(even, w0, recv)
    wb = tl.where(even, recv, w1)
    delta = header.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    grp = (lane >> 1) & 7
    code = ((scales >> (4 * grp)) & 15) | (((header >> (16 + 2 * grp)) & 3) << 4)
    ws = delta * (code.to(tl.float32) - 32.)
    return ws, wa, wb


@triton.jit
def _prepare_down_activation(value, codes, scales, stripe, lane, Q5: tl.constexpr,
                             VECTOR_SOURCE: tl.constexpr, EXACT_DIV: tl.constexpr):
    group, sublane, x0, x1, x2, x3, maximum = _load_activation_stripe(value, stripe, lane, VECTOR_SOURCE)
    if EXACT_DIV:
        inverse = tl.div_rn(127., tl.where(maximum > 0., maximum, 1.))
        scale = tl.where(maximum > 0., tl.div_rn(1., inverse), 0.)
        q0 = libdevice.round(x0 * inverse).to(tl.int32)
        q1 = libdevice.round(x1 * inverse).to(tl.int32)
        q2 = libdevice.round(x2 * inverse).to(tl.int32)
        q3 = libdevice.round(x3 * inverse).to(tl.int32)
    else:
        inverse, scale, factor = _q8_1_reciprocal(maximum)
        q0 = _q8_1_round(x0 * factor, inverse)
        q1 = _q8_1_round(x1 * factor, inverse)
        q2 = _q8_1_round(x2 * factor, inverse)
        q3 = _q8_1_round(x3 * factor, inverse)
    packed = tl.inline_asm_elementwise(
        """{ .reg .b32 a, b;
        prmt.b32 a, $1, $2, 0x0040;
        prmt.b32 b, $3, $4, 0x0040;
        prmt.b32 $0, a, b, 0x5410; }""",
        "=r,r,r,r,r", [q0, q1, q2, q3], dtype=tl.uint32, is_pure=True, pack=1,
    )
    if Q5:
        total = q0 + q1 + q2 + q3
        for step in tl.static_range(3):
            total += _xor(total, 4 >> step)
        metadata = tl.inline_asm_elementwise(
            "cvt.rn.f16x2.f32 $0, $2, $1;", "=r,f,f", [scale, total.to(tl.float32) * scale],
            dtype=tl.uint32, is_pure=True, pack=1,
        )
        word = sublane
    else:
        metadata = scale.to(tl.uint32, bitcast=True)
        # Give adjacent eight-lane K128 chunks different banks for each pair.
        word = sublane ^ ((group >> 2) & 3) * 2
    _store_pair(codes + group * 8 + (word & 6), packed, _xor(packed, 1), sublane % 2 == 0)
    _store_word(scales + group, metadata, sublane == 0)


@triton.jit
def _accumulate_iq4_pair(weights, lane, block, codes, scales):
    header, scale_bits, first, second = weights
    group = (lane >> 1) & 7
    index = block * 8 + group
    scale = (((scale_bits >> (group * 4)) & 15)
             | (((header >> (16 + group * 2)) & 3) << 4)).to(tl.int32) - 32
    word = ((lane & 1) ^ ((index >> 2) & 3)) * 2
    a0, a1 = _load_shared_pair(codes + index * 8 + word)
    b0, b1 = _load_shared_pair(codes + index * 8 + (word ^ 4))
    w0, w2 = iq4_xs_packets(first)
    w1, w3 = iq4_xs_packets(second)
    dot = _dp4a(w3, b1, _dp4a(w2, b0, _dp4a(w1, a1, _dp4a(w0, a0, 0))))
    dot += _xor(dot, 1)
    dx = tl.load(scales + index).to(tl.float32, bitcast=True)
    weighted = (dot * scale).to(tl.float32) * dx * _half(header)
    weighted += _xor(weighted, 4)
    return weighted + _xor(weighted, 2)


@triton.jit
def _load_weight_word(bank, offset, ALIGNED: tl.constexpr, CACHE: tl.constexpr, PURE: tl.constexpr):
    if ALIGNED:
        modifier: tl.constexpr = ".cs" if CACHE == 1 else (".cg" if CACHE == 2 else "")
        return tl.inline_asm_elementwise(
            f"ld.global{modifier}.v2.u32 {{$0, $1}}, [$2];", "=r,=r,l", [bank + offset],
            dtype=(tl.uint32, tl.uint32), is_pure=PURE, pack=1,
        )
    return _pair(bank, offset, False, CACHE)


@triton.jit
def _down_pair_weights(bank, offset, lane, Q5: tl.constexpr, ALIGNED: tl.constexpr,
                       CACHE: tl.constexpr, PURE: tl.constexpr):
    a, b = _load_weight_word(bank, offset, ALIGNED, CACHE, PURE)
    if Q5:
        c, d = _load_weight_word(bank, offset + 8, ALIGNED, CACHE, PURE)
        e, f = _load_weight_word(bank, offset + 16 + (lane % 4) * 8, ALIGNED, CACHE, PURE)
        g, h = _load_weight_word(bank, offset + 48 + (lane % 16) * 8, ALIGNED, CACHE, PURE)
        return a, b, c, d, e, f, g, h
    else:
        c, d = _load_weight_word(bank, offset + 8 + (lane % 16) * 8, ALIGNED, CACHE, PURE)
        return a, b, c, d


@triton.jit
def _accumulate_exact_simt_pair(weights, lane, x_deq, group0):
    column = lane & 7
    sel_byte = (0x40 + (column & 3) * 0x11).to(tl.uint32)
    src_off = (lane & 24) + (column >> 2)
    ws, wa, wb = _pair_step_a_simt(weights, lane)
    acc = tl.full((), 0., tl.float32)
    for g in tl.static_range(4):
        group = group0 + g
        x0, x1, x2, x3 = tl.inline_asm_elementwise(
            "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];",
            "=f,=f,=f,=f,l", [x_deq + group * 32 + (column ^ (group & 7)) * 4],
            dtype=(tl.float32, tl.float32, tl.float32, tl.float32), is_pure=True, pack=1,
        )
        src = src_off + 2 * g
        acc = _decode_and_fma_one(_shfl_idx_reg(ws, src), _shfl_idx_reg(wa, src), _shfl_idx_reg(wb, src),
                                  sel_byte, x0, x1, x2, x3, acc, g == 0)
    acc += _xor(acc, 1)
    acc += _xor(acc, 4)
    return acc + _xor(acc, 2)


@triton.jit
def routed_down_v4(value, ids, bank, scores, result, K: tl.constexpr, N: tl.constexpr,
                   TILE: tl.constexpr, Q5: tl.constexpr, WARPS: tl.constexpr, PRE_LOAD: tl.constexpr,
                   ALIGNED: tl.constexpr = True, VECTOR_SOURCE: tl.constexpr = True,
                   EXACT_DIV: tl.constexpr = True, CACHE: tl.constexpr = 0,
                   IQ4_DP4A: tl.constexpr = False, VECTOR_RESULT: tl.constexpr = False):
    ROW_GROUPS: tl.constexpr = WARPS // 8
    ROWS: tl.constexpr = TILE // ROW_GROUPS
    TOTAL_STRIPES: tl.constexpr = 8 * (K // 128)
    BLOCK_BYTES: tl.constexpr = 176 if Q5 else 136
    ROW_BYTES: tl.constexpr = K // 256 * BLOCK_BYTES
    layout: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [WARPS, 1], [1, 0])
    warp = gpu.set_layout(tl.arange(0, WARPS), gpu.SlicedEncoding(1, layout))[:, None]
    lane = gpu.set_layout(tl.arange(0, 32), gpu.SlicedEncoding(0, layout))[None, :]
    route = warp // ROW_GROUPS
    row_group = warp % ROW_GROUPS
    first_row = tl.program_id(0) * TILE
    row = first_row + row_group * ROWS
    expert = tl.load(ids + route).to(tl.int64)
    score = tl.load(scores + route).to(tl.float32)
    base = (expert * N + row) * ROW_BYTES + (lane // 16) * BLOCK_BYTES

    # Pair zero stays in registers across activation preparation.
    preloaded = ()
    if PRE_LOAD and ALIGNED:
        for r in tl.static_range(ROWS):
            preloaded += (_down_pair_weights(bank, base + r * ROW_BYTES, lane, Q5, ALIGNED, CACHE, False),)

    if Q5 or IQ4_DP4A:
        code_memory = gpu.alloc((8 * K // 4,), tl.uint32, nv_mma_shared_layout=False)
        scale_memory = gpu.alloc((8 * K // 32,), tl.uint32, nv_mma_shared_layout=False)
        codes = gpu.local_ptr(code_memory, (0,))
        scales = gpu.local_ptr(scale_memory, (0,))
    else:
        activation_memory = gpu.alloc((8 * K,), tl.float32, nv_mma_shared_layout=False)
        activation = gpu.local_ptr(activation_memory, (0,))
    # Give the epilogue's neighboring lanes consecutive banks within each route.
    PARTIAL_ROW_STRIDE: tl.constexpr = 1 if Q5 or IQ4_DP4A else 8
    PARTIAL_ROUTE_STRIDE: tl.constexpr = TILE if Q5 or IQ4_DP4A else 1
    output_memory = gpu.alloc((TILE * 8,), tl.float32, nv_mma_shared_layout=False)
    partial = gpu.local_ptr(output_memory, (0,))

    for i in tl.static_range(TOTAL_STRIPES // WARPS):
        stripe = i * WARPS + warp
        if Q5 or IQ4_DP4A:
            _prepare_down_activation(value, codes, scales, stripe, lane, Q5, VECTOR_SOURCE, EXACT_DIV)
        else:
            _prepare_x_deq_transposed(value, activation, stripe, lane, VECTOR_SOURCE)

    tl.debug_barrier()
    for r in tl.static_range(ROWS):
        acc = tl.full((), 0., tl.float32)
        for pair in tl.static_range(K // 512):
            if PRE_LOAD and ALIGNED and pair == 0:
                weights = preloaded[r]
            else:
                weights = _down_pair_weights(bank, base + r * ROW_BYTES + pair * 2 * BLOCK_BYTES,
                                             lane, Q5, ALIGNED, CACHE, True)
            if Q5:
                block = route * (K // 256) + pair * 2 + lane // 16
                code_pairs = codes.to(tl.pointer_type(tl.uint64, address_space=3))
                chunks = _q5_accumulate(weights, lane % 16, block, code_pairs, scales)
            elif IQ4_DP4A:
                block = route * (K // 256) + pair * 2 + lane // 16
                chunks = _accumulate_iq4_pair(weights, lane, block, codes, scales)
            else:
                group = route * (K // 32) + pair * 16 + lane // 8 * 4
                chunks = _accumulate_exact_simt_pair(weights, lane, activation, group)
            acc += chunks
            acc += _idx(chunks, 8)
            acc += _idx(chunks, 16)
            acc += _idx(chunks, 24)
        index = (row_group * ROWS + r) * PARTIAL_ROW_STRIDE + route * PARTIAL_ROUTE_STRIDE
        _store_word(partial + index, acc * score, lane == 0)

    tl.debug_barrier()
    writer = (warp == 0) & (lane < TILE)
    row_base = partial + lane * PARTIAL_ROW_STRIDE
    total = tl.load(row_base, writer, 0.)
    for route_id in tl.static_range(1, 8):
        total += tl.load(row_base + route_id * PARTIAL_ROUTE_STRIDE, writer, 0.)
    output = result + first_row + tl.broadcast_to(lane, (WARPS, 32))
    if VECTOR_RESULT and TILE % 4 == 0:
        tl.inline_asm_elementwise(
            """{ .reg .pred p; setp.ne.u32 p, $6, 0;
            @p st.global.v4.f32 [$1], {$2, $3, $4, $5}; mov.u32 $0, 0; }""",
            "=r,l,f,f,f,f,r",
            [output.to(tl.uint64), total, _xor(total, 1), _xor(total, 2), _xor(total, 3),
             (writer & (lane % 4 == 0)).to(tl.int32)],
            dtype=tl.int32, is_pure=False, pack=1,
        )
    else:
        tl.store(output, total, writer)
