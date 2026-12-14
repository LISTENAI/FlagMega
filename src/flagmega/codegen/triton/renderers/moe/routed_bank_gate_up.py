# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Ordinary SM90 row tasks for two IQ4_XS projections of one routed token."""

import triton
import triton.language as tl
from triton.language.extra import libdevice
from triton.experimental.tle.language import gpu

from flagmega.codegen.triton.renderers.quantized.iq4_q8_kernels import iq4_xs_packets


@triton.jit
def _shuffle_xor(value, distance: tl.constexpr):
    return tl.inline_asm_elementwise(
        "shfl.sync.bfly.b32 $0, $1, $2, 31, -1;",
        "=r,r,n", [value.to(tl.uint32, bitcast=True), distance],
        dtype=tl.uint32, is_pure=True, pack=1,
    ).to(value.dtype, bitcast=True)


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
def _quantize_q8_1(x, maximum):
    # Seed the reciprocal with amax / 127, then refine against amax itself.
    # Rescale very small groups to keep the reciprocal seed in the normal range.
    small = maximum < 7.888609052210118e-31
    factor = tl.where(small, 4294967296.0, 1.0)
    code, scale = tl.inline_asm_elementwise(
        """{
        .reg .f32 d, inv, neg_maximum, neg_inv, error, y, bias;
        .reg .b32 bits;
        .reg .pred zero;
        mul.rn.f32 d, $3, 0f3c010204;
        setp.eq.f32 zero, $3, 0f00000000;
        rcp.approx.ftz.f32 inv, d;
        neg.f32 neg_maximum, $3;
        fma.rn.f32 error, neg_maximum, inv, 0f42fe0000;
        mul.rn.f32 error, error, 0f3c010204;
        fma.rn.f32 inv, inv, error, inv;
        neg.f32 neg_inv, inv;
        fma.rn.f32 error, neg_inv, d, 0f3f800000;
        fma.rn.f32 d, d, error, d;
        mul.rn.f32 y, $2, inv;
        mov.b32 bits, y;
        lop3.b32 bits, bits, 0x80000000, 0x3f000000, 0xea;
        mov.b32 bias, bits;
        add.rz.f32 y, y, bias;
        cvt.rzi.s32.f32 $0, y;
        @zero mov.b32 $0, 0;
        @zero mov.f32 d, 0f00000000;
        mov.f32 $1, d;
        }""",
        "=r,=f,f,f", [x * factor, maximum * factor],
        dtype=(tl.int32, tl.float32), is_pure=True, pack=1,
    )
    return code, scale * tl.where(small, 2.3283064365386963e-10, 1.0)


@triton.jit
def _store_q8(codes, scales, group, lane, code, scale):
    lower = _pack_q8(code)
    upper = _shuffle_xor(lower, 4)
    # Inline predicated stores avoid a barrier inside the prologue loop.
    tl.inline_asm_elementwise(
        """{ .reg .pred write;
        setp.eq.u32 write, $4, 0;
        @write st.shared.v2.u32 [$1], {$2, $3};
        mov.u32 $0, 0; }""",
        "=r,l,r,r,r", [codes + group * 4 + (lane >> 3), lower, upper, lane & 7],
        dtype=tl.int32, is_pure=False, pack=1,
    )
    tl.inline_asm_elementwise(
        """{ .reg .pred write;
        setp.eq.u32 write, $3, 0;
        @write st.shared.b32 [$1], $2;
        mov.u32 $0, 0; }""",
        "=r,l,r,r", [scales + group, scale.to(tl.uint32, bitcast=True), lane],
        dtype=tl.int32, is_pure=False, pack=1,
    )


@triton.jit
def _load_u64(bank, offset, ALIGNED: tl.constexpr):
    if ALIGNED:
        bits = tl.load(bank.to(tl.pointer_type(tl.uint64)) + offset)
        return bits.to(tl.uint32), (bits >> 32).to(tl.uint32)
    base = bank + offset * 8
    lo = tl.load(base).to(tl.uint32)
    hi = tl.load(base + 4).to(tl.uint32)
    for byte in tl.static_range(1, 4):
        lo |= tl.load(base + byte).to(tl.uint32) << (8 * byte)
        hi |= tl.load(base + byte + 4).to(tl.uint32) << (8 * byte)
    return lo, hi


@triton.jit
def _load_weights(bank, block, half_lane, ALIGNED: tl.constexpr):
    header, scales = _load_u64(bank, block, ALIGNED)
    low, high = _load_u64(bank, block + 1 + half_lane, ALIGNED)
    return header, scales, low, high


@triton.jit
def _accumulate(weights, group, x_low, x_high, x_scale, acc):
    header, scales, w0, w1 = weights
    code = ((scales >> (4 * group)) & 15) | (((header >> (16 + 2 * group)) & 3) << 4)
    weight_scale = header.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    lo0, hi0 = iq4_xs_packets(w0)
    lo1, hi1 = iq4_xs_packets(w1)
    dot = tl.inline_asm_elementwise(
        """{
        .reg .s32 partial;
        dp4a.s32.s32 partial, $1, $5, 0;
        dp4a.s32.s32 partial, $2, $6, partial;
        dp4a.s32.s32 partial, $3, $7, partial;
        dp4a.s32.s32 $0, $4, $8, partial;
        }""",
        "=r,r,r,r,r,r,r,r,r",
        [lo0, hi0, lo1, hi1, x_low.to(tl.uint32), x_high.to(tl.uint32),
         (x_low >> 32).to(tl.uint32), (x_high >> 32).to(tl.uint32)],
        dtype=tl.int32, is_pure=True, pack=1,
    )
    scaled = (dot * (code.to(tl.int32) - 32)).to(tl.float32) * x_scale
    return tl.fma(scaled, weight_scale, acc)


@triton.jit
def _pair_block(pair, half, BLOCKS: tl.constexpr):
    return tl.minimum(2 * pair + half, BLOCKS - 1)


@triton.jit
def _load_activation(codes, scales, block, group, chunk):
    x_group = block * 8 + group
    x_word = codes + x_group * 4 + chunk
    return tl.load(x_word), tl.load(x_word + 2), tl.load(scales + x_group)


@triton.jit
def routed_gate_up_v2(value, ids, gate, up, result, K: tl.constexpr, N: tl.constexpr,
                      TILE: tl.constexpr, WARPS: tl.constexpr, PAIR_UNROLL: tl.constexpr,
                      GATE_ALIGNED: tl.constexpr = True, UP_ALIGNED: tl.constexpr = True,
                      PREFETCH: tl.constexpr = False):
    """Each warp owns one or more rows and computes two K256 blocks at a time."""
    BLOCKS: tl.constexpr = K // 256
    PAIRS: tl.constexpr = triton.cdiv(BLOCKS, 2)
    ROWS: tl.constexpr = TILE // WARPS
    GROUPS: tl.constexpr = K // 32
    task = tl.program_id(0)
    route = task // (N // TILE)
    row_base = task % (N // TILE) * TILE
    expert = tl.load(ids + route).to(tl.int64)
    layout: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [WARPS, 1], [1, 0])
    warp = gpu.set_layout(tl.arange(0, WARPS), gpu.SlicedEncoding(1, layout))
    lane = gpu.set_layout(tl.arange(0, 32), gpu.SlicedEncoding(0, layout))[None, :]
    code_mem = gpu.alloc((K // 8,), tl.uint64, nv_mma_shared_layout=False, alignment_bytes=16)
    scale_mem = gpu.alloc((GROUPS,), tl.float32, nv_mma_shared_layout=False, alignment_bytes=16)
    codes = gpu.local_ptr(code_mem, (0,))
    scales = gpu.local_ptr(scale_mem, (0,))

    for iteration in tl.range(GROUPS // WARPS, loop_unroll_factor=1):
        group = iteration * WARPS + warp[:, None]
        x = tl.load(value + group * 32 + lane)
        maximum = tl.max(tl.abs(x), 1)[:, None]
        code, scale = _quantize_q8_1(x, maximum)
        _store_q8(codes, scales, group, lane, code, scale)
    tl.debug_barrier()

    half_lane = lane & 15
    half = lane >> 4
    group = half_lane >> 1
    chunk = half_lane & 1
    row_start = row_base + warp
    base = (expert * N + row_start[:, None]) * (BLOCKS * 17)
    gate_acc, up_acc = (), ()
    for row in tl.static_range(ROWS):
        zero = gpu.set_layout(tl.full((WARPS, 32), 0., tl.float32), layout)
        gate_acc += (zero,)
        up_acc += (zero,)

    # Each unroll group can either stream pairs or issue all the weight loads
    # before consuming them. Both schedules share activation packets across rows.
    BATCH: tl.constexpr = min(PAIR_UNROLL, PAIRS) if PREFETCH else 1
    for start in tl.range(0, PAIRS, BATCH, loop_unroll_factor=1 if PREFETCH else PAIR_UNROLL):
        gate_batch, up_batch = (), ()
        for index in tl.static_range(BATCH):
            pair = tl.minimum(start + index, PAIRS - 1)
            block = _pair_block(pair, half, BLOCKS)
            for row in tl.static_range(ROWS):
                offset = base + row * WARPS * BLOCKS * 17 + block * 17
                gate_batch += (_load_weights(gate, offset, half_lane, GATE_ALIGNED),)
                up_batch += (_load_weights(up, offset, half_lane, UP_ALIGNED),)
        for index in tl.static_range(BATCH):
            pair = tl.minimum(start + index, PAIRS - 1)
            block = _pair_block(pair, half, BLOCKS)
            x_low, x_high, x_scale = _load_activation(codes, scales, block, group, chunk)
            if BLOCKS % 2:
                x_scale = tl.where(2 * pair + half < BLOCKS, x_scale, 0.)
            if PAIRS % BATCH:
                x_scale = tl.where(start + index < PAIRS, x_scale, 0.)
            next_gate, next_up = (), ()
            for row in tl.static_range(ROWS):
                next_gate += (_accumulate(gate_batch[index * ROWS + row],
                                          group, x_low, x_high, x_scale, gate_acc[row]),)
                next_up += (_accumulate(up_batch[index * ROWS + row],
                                        group, x_low, x_high, x_scale, up_acc[row]),)
            gate_acc, up_acc = next_gate, next_up

    for row in tl.static_range(ROWS):
        vg, vu = tl.sum(gate_acc[row], 1), tl.sum(up_acc[row], 1)
        tl.store(result + route * N + row_start + row * WARPS, (vg * tl.sigmoid(vg)) * vu)


@triton.jit
def _q8_1_reciprocal(maximum):
    # Keep the reciprocal seed normal for small FP32 groups.
    small = maximum < 7.888609052210118e-31
    factor = tl.where(small, 4294967296.0, 1.0)
    inverse, scale = tl.inline_asm_elementwise(
        """{
        .reg .f32 d, inv, neg_max, neg_inv, error;
        .reg .pred zero;
        mul.rn.f32 d, $2, 0f3c010204;
        setp.eq.f32 zero, $2, 0f00000000;
        rcp.approx.ftz.f32 inv, d;
        neg.f32 neg_max, $2;
        fma.rn.f32 error, neg_max, inv, 0f42fe0000;
        mul.rn.f32 error, error, 0f3c010204;
        fma.rn.f32 inv, inv, error, inv;
        neg.f32 neg_inv, inv;
        fma.rn.f32 error, neg_inv, d, 0f3f800000;
        fma.rn.f32 d, d, error, d;
        @zero mov.f32 inv, 0f00000000;
        @zero mov.f32 d, 0f00000000;
        mov.f32 $0, inv;
        mov.f32 $1, d;
        }""",
        "=f,=f,f", [maximum * factor],
        dtype=(tl.float32, tl.float32), is_pure=True, pack=1,
    )
    return inverse, scale * tl.where(small, 2.3283064365386963e-10, 1.0), factor


@triton.jit
def _q8_1_round(value, inverse):
    return tl.inline_asm_elementwise(
        """{
        .reg .f32 y, bias;
        .reg .b32 bits;
        mul.rn.f32 y, $1, $2;
        mov.b32 bits, y;
        lop3.b32 bits, bits, 0x80000000, 0x3f000000, 0xea;
        mov.b32 bias, bits;
        add.rz.f32 y, y, bias;
        cvt.rzi.s32.f32 $0, y;
        }""",
        "=r,f,f", [value, inverse], dtype=tl.int32, is_pure=True, pack=1,
    )


@triton.jit
def _store_shared_word(pointer, word, active):
    # Keep the producer stores behind a single explicit CTA barrier.
    tl.inline_asm_elementwise(
        """{ .reg .pred p; setp.ne.u32 p, $3, 0;
        @p st.shared.b32 [$1], $2; mov.u32 $0, 0; }""",
        "=r,l,r,r", [pointer, word.to(tl.uint32, bitcast=True), active.to(tl.int32)],
        dtype=tl.int32, is_pure=False, pack=1,
    )


@triton.jit
def _load_x4(ptr, active, VECTOR_SOURCE: tl.constexpr, CACHE: tl.constexpr):
    if VECTOR_SOURCE:
        return tl.inline_asm_elementwise(
            f"""{{ .reg .pred p; setp.ne.u32 p, $5, 0;
            @!p mov.f32 $0, 0f00000000;
            @!p mov.f32 $1, 0f00000000;
            @!p mov.f32 $2, 0f00000000;
            @!p mov.f32 $3, 0f00000000;
            @p ld.global{CACHE}.v4.f32 {{$0, $1, $2, $3}}, [$4]; }}""",
            "=f,=f,=f,=f,l,r", [ptr, active.to(tl.int32)],
            dtype=(tl.float32, tl.float32, tl.float32, tl.float32), is_pure=True, pack=1,
        )
    return (tl.load(ptr, active, 0.).to(tl.float32), tl.load(ptr + 1, active, 0.).to(tl.float32),
            tl.load(ptr + 2, active, 0.).to(tl.float32), tl.load(ptr + 3, active, 0.).to(tl.float32))


@triton.jit
def _q8_parameters(maximum, EXACT_DIV: tl.constexpr):
    if EXACT_DIV:
        inverse = tl.div_rn(127., tl.where(maximum > 0., maximum, 1.))
        scale = tl.where(maximum > 0., tl.div_rn(1., inverse), 0.)
        return inverse, scale, tl.full((), 1., tl.float32)
    else:
        return _q8_1_reciprocal(maximum)


@triton.jit
def _pack_x4(values, inverse, factor, EXACT_DIV: tl.constexpr):
    x0, x1, x2, x3 = values
    if EXACT_DIV:
        q0 = libdevice.round(x0 * inverse).to(tl.int32)
        q1 = libdevice.round(x1 * inverse).to(tl.int32)
        q2 = libdevice.round(x2 * inverse).to(tl.int32)
        q3 = libdevice.round(x3 * inverse).to(tl.int32)
    else:
        q0 = _q8_1_round(x0 * factor, inverse)
        q1 = _q8_1_round(x1 * factor, inverse)
        q2 = _q8_1_round(x2 * factor, inverse)
        q3 = _q8_1_round(x3 * factor, inverse)
    return tl.inline_asm_elementwise(
        """{ .reg .b32 a, b;
        prmt.b32 a, $1, $2, 0x0040;
        prmt.b32 b, $3, $4, 0x0040;
        prmt.b32 $0, a, b, 0x5410; }""",
        "=r,r,r,r,r", [q0, q1, q2, q3], dtype=tl.uint32, is_pure=True, pack=1,
    )


@triton.jit
def _max_abs_x4(values):
    x0, x1, x2, x3 = values
    return tl.maximum(tl.maximum(tl.abs(x0), tl.abs(x1)), tl.maximum(tl.abs(x2), tl.abs(x3)))


@triton.jit
def _prepare_q8_1(value, codes, scales, stripe, lane, active,
                  BLOCKS: tl.constexpr, VECTOR_SOURCE: tl.constexpr, EXACT_DIV: tl.constexpr):
    sublane = lane & 7
    group = stripe * 4 + (lane >> 3)
    values = _load_x4(value + group * 32 + sublane * 4, active, VECTOR_SOURCE, "")
    maximum = _max_abs_x4(values)
    for step in tl.static_range(3):
        maximum = tl.maximum(maximum, _shuffle_xor(maximum, 4 >> step))
    inverse, scale, factor = _q8_parameters(maximum, EXACT_DIV)
    packed = _pack_x4(values, inverse, factor, EXACT_DIV)
    _store_q8_packets(codes, scales, group, sublane, packed, scale, active, BLOCKS)


@triton.jit
def _store_q8_packets(codes, scales, group, sublane, packed, scale, active, BLOCKS: tl.constexpr):
    pair, group_in_pair, high = group >> 4, group & 15, sublane >> 2
    upper_offset = 64
    if BLOCKS % 2:
        upper_offset = tl.where(pair == BLOCKS // 2, 32, 64)
    # Consumer half-warps load contiguous uint64 packets for each K16 half.
    word = pair * 128 + high * upper_offset + (group_in_pair ^ (high * 4)) * 4 + (sublane & 2)
    following = _shuffle_xor(packed, 1)
    tl.inline_asm_elementwise(
        """{ .reg .pred p; setp.ne.u32 p, $4, 0;
        @p st.shared.v2.u32 [$1], {$2, $3}; mov.u32 $0, 0; }""",
        "=r,l,r,r,r", [codes + word, packed, following, (active & ((sublane & 1) == 0)).to(tl.int32)],
        dtype=tl.int32, is_pure=False, pack=1,
    )
    _store_shared_word(scales + group, scale, active & (sublane == 0))


@triton.jit
def _direct_q8_packets(value, group, chunk, VECTOR_SOURCE: tl.constexpr, EXACT_DIV: tl.constexpr):
    # Each lane owns eight values from each K16 half of its K32 group.
    ptr = value + group * 32 + chunk * 8
    active = tl.full((), True, tl.int1)
    x0 = _load_x4(ptr, active, VECTOR_SOURCE, ".nc")
    x1 = _load_x4(ptr + 4, active, VECTOR_SOURCE, ".nc")
    x2 = _load_x4(ptr + 16, active, VECTOR_SOURCE, ".nc")
    x3 = _load_x4(ptr + 20, active, VECTOR_SOURCE, ".nc")
    maximum = tl.maximum(tl.maximum(_max_abs_x4(x0), _max_abs_x4(x1)),
                         tl.maximum(_max_abs_x4(x2), _max_abs_x4(x3)))
    maximum = tl.maximum(maximum, _shuffle_xor(maximum, 1))
    inverse, scale, factor = _q8_parameters(maximum, EXACT_DIV)
    return (_pack_x4(x0, inverse, factor, EXACT_DIV), _pack_x4(x2, inverse, factor, EXACT_DIV),
            _pack_x4(x1, inverse, factor, EXACT_DIV), _pack_x4(x3, inverse, factor, EXACT_DIV), scale)


@triton.jit
def _load_weight_word(pointer, active, OFFSET: tl.constexpr, CACHE: tl.constexpr, PURE: tl.constexpr):
    return tl.inline_asm_elementwise(
        f"""{{ .reg .pred p; setp.ne.u32 p, $3, 0;
        @!p mov.b32 $0, 0;
        @!p mov.b32 $1, 0;
        @p ld.global{CACHE}.v2.u32 {{$0, $1}}, [$2 + {OFFSET}]; }}""",
        "=r,=r,l,r", [pointer, active.to(tl.int32)],
        dtype=(tl.uint32, tl.uint32), is_pure=PURE, pack=1,
    )


@triton.jit
def _load_pair_weights(bases, active, OFFSET: tl.constexpr,
                       ALIGNED: tl.constexpr, CACHE: tl.constexpr, PURE: tl.constexpr):
    header, packets = bases
    if ALIGNED:
        d, sc = _load_weight_word(header, active, OFFSET, CACHE, PURE)
        lo, hi = _load_weight_word(packets, active, OFFSET, CACHE, PURE)
    else:
        # The second block of an odd tail pair does not have packed storage.
        offset = OFFSET - tl.where(active, 0, 136)
        d, sc = _load_u64(header + offset, 0, False)
        lo, hi = _load_u64(packets + offset, 0, False)
    return d, sc, lo, hi


@triton.jit
def _shuffle_from(value, lane: tl.constexpr):
    return tl.inline_asm_elementwise(
        "shfl.sync.idx.b32 $0, $1, $2, 31, -1;",
        "=r,r,n", [value.to(tl.uint32, bitcast=True), lane],
        dtype=tl.uint32, is_pure=True, pack=1,
    ).to(value.dtype, bitcast=True)


@triton.jit
def _iq4_xs_packets_with_tables(word, t0, t1, t2, t3):
    return tl.inline_asm_elementwise(
        """{
        .reg .b32 sel, idx, lo, hi, p0, p1;
        shr.u32 idx, $2, 16;
        and.b32 sel, $2, 0x88888888;
        shr.u32 sel, sel, 1;
        or.b32 sel, sel, 0x32103210;
        and.b32 lo, $2, 0x7777;
        prmt.b32 hi, $5, $6, lo;
        prmt.b32 lo, $3, $4, lo;
        prmt.b32 p0, lo, hi, sel;
        shr.u32 sel, sel, 16;
        and.b32 lo, idx, 0x7777;
        prmt.b32 hi, $5, $6, lo;
        prmt.b32 lo, $3, $4, lo;
        prmt.b32 p1, lo, hi, sel;
        prmt.b32 $0, p0, p1, 0x6420;
        prmt.b32 $1, p0, p1, 0x7531;
        }""",
        "=r,=r,r,r,r,r,r", [word, t0, t1, t2, t3],
        dtype=(tl.int32, tl.int32), is_pure=True, pack=1,
    )


@triton.jit
def _accumulate_pair(weights, group, activation, acc, tables, FULL_PAIR: tl.constexpr):
    header, scales, w0, w1 = weights
    group = group & 7
    code = ((scales >> (4 * group)) & 15) | (((header >> (16 + 2 * group)) & 3) << 4)
    weight_scale = header.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    t0, t1, t2, t3 = tables
    lo0, hi0 = _iq4_xs_packets_with_tables(w0, t0, t1, t2, t3)
    lo1, hi1 = _iq4_xs_packets_with_tables(w1, t0, t1, t2, t3)
    x0, x1, x2, x3, x_scale = activation
    dot16 = tl.inline_asm_elementwise(
        """{
        .reg .s32 partial;
        dp4a.s32.s32 partial, $1, $5, 0;
        dp4a.s32.s32 partial, $2, $6, partial;
        dp4a.s32.s32 partial, $3, $7, partial;
        dp4a.s32.s32 $0, $4, $8, partial;
        }""",
        "=r,r,r,r,r,r,r,r,r",
        [lo0, hi0, lo1, hi1, x0, x1, x2, x3],
        dtype=tl.int32, is_pure=True, pack=1,
    )
    dot_k32 = dot16 + _shuffle_xor(dot16, 1)
    score = (weight_scale * (code.to(tl.float32) - 32.)) * (dot_k32.to(tl.float32) * x_scale)
    return _fold_pair(score, acc, FULL_PAIR)


@triton.jit
def _fold_pair(score, acc, FULL_PAIR: tl.constexpr):
    # Lane zero accumulates the K128 stripes in increasing order.
    across = score + _shuffle_xor(score, 4)
    half = across + _shuffle_xor(across, 2)
    acc = (acc + half) + _shuffle_from(half, 8)
    if FULL_PAIR:
        acc = (acc + _shuffle_from(half, 16)) + _shuffle_from(half, 24)
    return acc


@triton.jit
def _shfl_idx_reg(value, src_lane):
    return tl.inline_asm_elementwise(
        "shfl.sync.idx.b32 $0, $1, $2, 31, -1;",
        "=r,r,r", [value.to(tl.uint32, bitcast=True), src_lane],
        dtype=tl.uint32, is_pure=True, pack=1,
    ).to(value.dtype, bitcast=True)


@triton.jit
def _prepare_x_deq_transposed(value, x_deq, stripe, lane, active, VECTOR_SOURCE: tl.constexpr):
    sublane = lane & 7
    group = stripe * 4 + (lane >> 3)
    ptr = value + group * 32 + sublane * 4
    if VECTOR_SOURCE:
        x0, x1, x2, x3 = tl.inline_asm_elementwise(
            """{ .reg .pred p; setp.ne.u32 p, $5, 0;
            @!p mov.f32 $0, 0f00000000;
            @!p mov.f32 $1, 0f00000000;
            @!p mov.f32 $2, 0f00000000;
            @!p mov.f32 $3, 0f00000000;
            @p ld.global.v4.f32 {$0, $1, $2, $3}, [$4]; }""",
            "=f,=f,=f,=f,l,r", [ptr, active.to(tl.int32)],
            dtype=(tl.float32, tl.float32, tl.float32, tl.float32), is_pure=True, pack=1,
        )
    else:
        x0 = tl.load(ptr, active, 0.).to(tl.float32)
        x1 = tl.load(ptr + 1, active, 0.).to(tl.float32)
        x2 = tl.load(ptr + 2, active, 0.).to(tl.float32)
        x3 = tl.load(ptr + 3, active, 0.).to(tl.float32)
    maximum = tl.maximum(tl.maximum(tl.abs(x0), tl.abs(x1)), tl.maximum(tl.abs(x2), tl.abs(x3)))
    for step in tl.static_range(3):
        maximum = tl.maximum(maximum, _shuffle_xor(maximum, 4 >> step))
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
    _store_shared_word(base + ((tk0 + 0) ^ gmask) * 4, d0, active)
    _store_shared_word(base + ((tk0 + 1) ^ gmask) * 4, d1, active)
    _store_shared_word(base + ((tk0 + 2) ^ gmask) * 4, d2, active)
    _store_shared_word(base + ((tk0 + 3) ^ gmask) * 4, d3, active)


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
    recv = _shuffle_xor(tl.where(even, w1, w0), 1)
    wa = tl.where(even, w0, recv)
    wb = tl.where(even, recv, w1)
    delta = header.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    grp = (lane >> 1) & 7
    code = ((scales >> (4 * grp)) & 15) | (((header >> (16 + 2 * grp)) & 3) << 4)
    ws = delta * (code.to(tl.float32) - 32.)
    return ws, wa, wb


@triton.jit
def _accumulate_exact_simt_pair(g_weights, u_weights, lane, x_deq, x_k128_group0,
                                gate_acc, up_acc, FULL_PAIR: tl.constexpr):
    tk = lane & 7
    base_lane = lane & 24
    sel_byte = (0x40 + (tk & 3) * 0x11).to(tl.uint32)
    src_off = base_lane + (tk >> 2)
    g_ws0, g_wa, g_wb = _pair_step_a_simt(g_weights, lane)
    u_ws0, u_wa, u_wb = _pair_step_a_simt(u_weights, lane)
    g_k128 = tl.full((), 0., tl.float32)
    u_k128 = tl.full((), 0., tl.float32)
    for g in tl.static_range(4):
        xg = x_k128_group0 + g
        x0, x1, x2, x3 = tl.inline_asm_elementwise(
            "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];",
            "=f,=f,=f,=f,l", [x_deq + xg * 32 + (tk ^ (xg & 7)) * 4],
            dtype=(tl.float32, tl.float32, tl.float32, tl.float32), is_pure=True, pack=1,
        )
        src = src_off + 2 * g
        g_ws = _shfl_idx_reg(g_ws0, src)
        g_pa = _shfl_idx_reg(g_wa, src)
        g_pb = _shfl_idx_reg(g_wb, src)
        u_ws = _shfl_idx_reg(u_ws0, src)
        u_pa = _shfl_idx_reg(u_wa, src)
        u_pb = _shfl_idx_reg(u_wb, src)
        g_k128 = _decode_and_fma_one(g_ws, g_pa, g_pb, sel_byte, x0, x1, x2, x3, g_k128, g == 0)
        u_k128 = _decode_and_fma_one(u_ws, u_pa, u_pb, sel_byte, x0, x1, x2, x3, u_k128, g == 0)

    # Match the reference blocked reduction before folding the K128 chunks.
    for step in tl.static_range(3):
        off = 1 if step == 0 else (4 if step == 1 else 2)
        g_k128 = g_k128 + _shuffle_xor(g_k128, off)
        u_k128 = u_k128 + _shuffle_xor(u_k128, off)
    gate_acc = (gate_acc + g_k128) + _shuffle_from(g_k128, 8)
    up_acc = (up_acc + u_k128) + _shuffle_from(u_k128, 8)
    if FULL_PAIR:
        gate_acc = (gate_acc + _shuffle_from(g_k128, 16)) + _shuffle_from(g_k128, 24)
        up_acc = (up_acc + _shuffle_from(u_k128, 16)) + _shuffle_from(u_k128, 24)
    return gate_acc, up_acc


@triton.jit
def _routed_gate_up_simt(value, ids, gate, up, result, K: tl.constexpr, N: tl.constexpr,
                         TILE: tl.constexpr, WARPS: tl.constexpr,
                         GATE_ALIGNED: tl.constexpr, UP_ALIGNED: tl.constexpr,
                         VECTOR_SOURCE: tl.constexpr, CACHE: tl.constexpr,
                         PRE_LOAD: tl.constexpr, PIPELINE: tl.constexpr):
    tl.static_assert(K % 256 == 0 and N % TILE == 0 and TILE % WARPS == 0)
    BLOCKS: tl.constexpr = K // 256
    PAIRS: tl.constexpr = triton.cdiv(BLOCKS, 2)
    ROWS: tl.constexpr = TILE // WARPS
    task = tl.program_id(0)
    route = task // (N // TILE)
    row_start = task % (N // TILE) * TILE
    expert = tl.load(ids + route).to(tl.int64)
    layout: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [WARPS, 1], [1, 0])
    warp = gpu.set_layout(tl.arange(0, WARPS), gpu.SlicedEncoding(1, layout))[:, None]
    lane = gpu.set_layout(tl.arange(0, 32), gpu.SlicedEncoding(0, layout))[None, :]
    warp = tl.broadcast_to(warp, (WARPS, 32))
    lane = tl.broadcast_to(lane, (WARPS, 32))
    block = lane >> 4
    row = row_start + warp * ROWS
    weight_offset = ((expert * N + row) * BLOCKS + block) * 136
    packet_offset = 8 + (lane & 15) * 8
    gate_base = (gate + weight_offset, gate + weight_offset + packet_offset)
    up_base = (up + weight_offset, up + weight_offset + packet_offset)
    gate_weights, up_weights = (), ()
    if PRE_LOAD:
        for r in tl.static_range(ROWS):
            gate_weights += (_load_pair_weights(gate_base, block < BLOCKS, r * BLOCKS * 136,
                                               GATE_ALIGNED, CACHE, False),)
            up_weights += (_load_pair_weights(up_base, block < BLOCKS, r * BLOCKS * 136,
                                             UP_ALIGNED, CACHE, False),)

    deq_mem = gpu.alloc((triton.next_power_of_2(K),), tl.float32,
                        nv_mma_shared_layout=False, alignment_bytes=16)
    x_deq = gpu.local_ptr(deq_mem, (0,))
    for step in tl.static_range(triton.cdiv(K // 128, WARPS)):
        stripe = step * WARPS + warp
        _prepare_x_deq_transposed(value, x_deq, stripe, lane, stripe < K // 128, VECTOR_SOURCE)
    tl.debug_barrier()

    gate_acc, up_acc = (), ()
    for r in tl.static_range(ROWS):
        zero = gpu.set_layout(tl.full((WARPS, 32), 0., tl.float32), layout)
        gate_acc += (zero,)
        up_acc += (zero,)
    k128_chunk = lane >> 3
    for pair in tl.static_range(PAIRS):
        full_pair = pair * 2 + 1 < BLOCKS
        active = (pair * 2 + block) < BLOCKS
        x_k128_group0 = (pair * 4 + (k128_chunk if full_pair else (k128_chunk & 1))) * 4
        gate_next, up_next, gate_sum, up_sum = (), (), (), ()
        for r in tl.static_range(ROWS):
            if (pair == 0 and PRE_LOAD) or (pair > 0 and PIPELINE):
                g, u = gate_weights[r], up_weights[r]
            else:
                g = _load_pair_weights(gate_base, active, (r * BLOCKS + 2 * pair) * 136,
                                       GATE_ALIGNED, CACHE, True)
                u = _load_pair_weights(up_base, active, (r * BLOCKS + 2 * pair) * 136,
                                       UP_ALIGNED, CACHE, True)
            if PIPELINE and pair + 1 < PAIRS:
                following = (2 * (pair + 1) + block) < BLOCKS
                gate_next += (_load_pair_weights(gate_base, following, (r * BLOCKS + 2 * (pair + 1)) * 136,
                                                GATE_ALIGNED, CACHE, False),)
                up_next += (_load_pair_weights(up_base, following, (r * BLOCKS + 2 * (pair + 1)) * 136,
                                              UP_ALIGNED, CACHE, False),)
            gs, us = _accumulate_exact_simt_pair(g, u, lane, x_deq, x_k128_group0,
                                                 gate_acc[r], up_acc[r], full_pair)
            gate_sum += (gs,)
            up_sum += (us,)
        gate_weights, up_weights = gate_next, up_next
        gate_acc, up_acc = gate_sum, up_sum

    for r in tl.static_range(ROWS):
        g = gate_acc[r]
        tl.store(result + route * N + row + r, (g * tl.sigmoid(g)) * up_acc[r], lane == 0)


@triton.jit
def _routed_gate_up_pairs(value, ids, gate, up, result, K: tl.constexpr, N: tl.constexpr,
                          TILE: tl.constexpr, WARPS: tl.constexpr,
                          GATE_ALIGNED: tl.constexpr, UP_ALIGNED: tl.constexpr,
                          VECTOR_SOURCE: tl.constexpr, CACHE: tl.constexpr,
                          PRE_LOAD: tl.constexpr, PIPELINE: tl.constexpr,
                          EXACT_DIV: tl.constexpr, NO_SMEM: tl.constexpr):
    """Compute IQ4_XS gate/up with one pending pair per pipelined row."""
    tl.static_assert(K % 256 == 0 and TILE % WARPS == 0)
    BLOCKS: tl.constexpr = K // 256
    PAIRS: tl.constexpr = triton.cdiv(BLOCKS, 2)
    FULL_PAIRS: tl.constexpr = K % 512 == 0
    SMEM_K: tl.constexpr = triton.next_power_of_2(K)
    ROWS: tl.constexpr = TILE // WARPS
    ROW_BATCH: tl.constexpr = 1 if PIPELINE else ROWS
    TILES: tl.constexpr = triton.cdiv(N, TILE)
    tl.static_assert(not NO_SMEM or ROWS == 1)
    task = tl.program_id(0)
    route = task // TILES
    row_start = task % TILES * TILE
    expert = tl.load(ids + route).to(tl.int64)
    layout: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [WARPS, 1], [1, 0])
    warp = gpu.set_layout(tl.arange(0, WARPS), gpu.SlicedEncoding(1, layout))[:, None]
    lane = gpu.set_layout(tl.arange(0, 32), gpu.SlicedEncoding(0, layout))[None, :]
    warp = tl.broadcast_to(warp, (WARPS, 32))
    lane = tl.broadcast_to(lane, (WARPS, 32))
    group, chunk, block = lane >> 1, lane & 1, lane >> 4
    row = row_start + warp * ROWS
    packet_offset = 8 + (lane & 15) * 8

    if not NO_SMEM:
        code_mem = gpu.alloc((SMEM_K // 8,), tl.uint64, nv_mma_shared_layout=False, alignment_bytes=16)
        scale_mem = gpu.alloc((SMEM_K // 32,), tl.float32, nv_mma_shared_layout=False, alignment_bytes=16)
        codes = gpu.local_ptr(code_mem, (0,))
        scales = gpu.local_ptr(scale_mem, (0,))
        words = codes.to(tl.pointer_type(tl.uint32, 3))

    tables = (tl.full((), 0xbfad9881, tl.uint32), tl.full((), 0xf6eaddcf, tl.uint32),
              tl.full((), 0x26190d01, tl.uint32), tl.full((), 0x71594535, tl.uint32))
    for r in tl.static_range(ROWS // ROW_BATCH):
        gate_bases, up_bases = (), ()
        gate_weights, up_weights = (), ()
        gate_acc, up_acc = (), ()
        for j in tl.static_range(ROW_BATCH):
            output_row = row + r * ROW_BATCH + j
            weight_row = tl.minimum(output_row, N - 1) if N % TILE else output_row
            offset = ((expert * N + weight_row) * BLOCKS + block) * 136
            g_base = (gate + offset, gate + offset + packet_offset)
            u_base = (up + offset, up + offset + packet_offset)
            gate_bases += (g_base,)
            up_bases += (u_base,)
            if PRE_LOAD:
                first = tl.full((), True, tl.int1) if BLOCKS >= 2 else block == 0
                gate_weights += (_load_pair_weights(g_base, first, 0, GATE_ALIGNED, CACHE, False),)
                up_weights += (_load_pair_weights(u_base, first, 0, UP_ALIGNED, CACHE, False),)
            zero = gpu.set_layout(tl.full((WARPS, 32), 0., tl.float32), layout)
            gate_acc += (zero,)
            up_acc += (zero,)

        if r == 0 and not NO_SMEM:
            for step in tl.static_range(triton.cdiv(K // 128, WARPS)):
                stripe = step * WARPS + warp
                _prepare_q8_1(value, words, scales, stripe, lane, stripe < K // 128,
                              BLOCKS, VECTOR_SOURCE, EXACT_DIV)
            tl.debug_barrier()

        for pair in tl.static_range(PAIRS):
            full_pair = pair * 2 + 1 < BLOCKS
            input_group = group if full_pair else group & 7
            if NO_SMEM:
                activation = _direct_q8_packets(value, pair * 16 + input_group, chunk,
                                                VECTOR_SOURCE, EXACT_DIV)
            else:
                x_low = tl.load(codes + pair * 64 + input_group * 2 + chunk)
                x_high = tl.load(codes + pair * 64 + (32 if full_pair else 16) + (input_group ^ 4) * 2 + chunk)
                x_scale = tl.load(scales + pair * 16 + input_group)
                activation = (x_low.to(tl.uint32), x_high.to(tl.uint32),
                              (x_low >> 32).to(tl.uint32), (x_high >> 32).to(tl.uint32), x_scale)
            gate_next, up_next, gate_sum, up_sum = (), (), (), ()
            for j in tl.static_range(ROW_BATCH):
                if (pair == 0 and PRE_LOAD) or (pair > 0 and PIPELINE):
                    g, u = gate_weights[j], up_weights[j]
                else:
                    if FULL_PAIRS:
                        active = tl.full((), True, tl.int1)
                    else:
                        active = pair * 2 + block < BLOCKS
                    g = _load_pair_weights(gate_bases[j], active, pair * 272, GATE_ALIGNED, CACHE, True)
                    u = _load_pair_weights(up_bases[j], active, pair * 272, UP_ALIGNED, CACHE, True)
                if PIPELINE and pair + 1 < PAIRS:
                    if FULL_PAIRS:
                        following = tl.full((), True, tl.int1)
                    else:
                        following = (pair + 1) * 2 + block < BLOCKS
                    gate_next += (_load_pair_weights(gate_bases[j], following, (pair + 1) * 272,
                                                     GATE_ALIGNED, CACHE, False),)
                    up_next += (_load_pair_weights(up_bases[j], following, (pair + 1) * 272,
                                                   UP_ALIGNED, CACHE, False),)
                gate_sum += (_accumulate_pair(g, group, activation, gate_acc[j], tables, full_pair),)
                up_sum += (_accumulate_pair(u, group, activation, up_acc[j], tables, full_pair),)
            gate_weights, up_weights = gate_next, up_next
            gate_acc, up_acc = gate_sum, up_sum

        for j in tl.static_range(ROW_BATCH):
            g = gate_acc[j]
            if EXACT_DIV:
                sigmoid = tl.div_rn(1., 1. + tl.exp(-g))
            else:
                sigmoid = tl.sigmoid(g)
            output_row = row + r * ROW_BATCH + j
            tl.store(result + route * N + output_row, (g * sigmoid) * up_acc[j],
                     (lane == 0) & (output_row < N))


@triton.jit
def routed_gate_up_v3(value, ids, gate, up, result, K: tl.constexpr, N: tl.constexpr,
                      TILE: tl.constexpr, WARPS: tl.constexpr,
                      GATE_ALIGNED: tl.constexpr = True, UP_ALIGNED: tl.constexpr = True,
                      VECTOR_SOURCE: tl.constexpr = True, CACHE: tl.constexpr = "",
                      PRE_LOAD: tl.constexpr = True, PIPELINE: tl.constexpr = True):
    _routed_gate_up_pairs(value, ids, gate, up, result, K, N, TILE, WARPS, GATE_ALIGNED,
                          UP_ALIGNED, VECTOR_SOURCE, CACHE, PRE_LOAD, PIPELINE, False, False)


@triton.jit
def routed_gate_up_v4(value, ids, gate, up, result, K: tl.constexpr, N: tl.constexpr,
                      TILE: tl.constexpr, WARPS: tl.constexpr,
                      GATE_ALIGNED: tl.constexpr = True, UP_ALIGNED: tl.constexpr = True,
                      VECTOR_SOURCE: tl.constexpr = True, CACHE: tl.constexpr = "",
                      PRE_LOAD: tl.constexpr = True, PIPELINE: tl.constexpr = True,
                      FP32_SIMT: tl.constexpr = False, NO_SMEM: tl.constexpr = False,
                      EXACT_DIV: tl.constexpr = True):
    """Select FP32 SIMT or register-pipelined IQ4_XS DP4A arithmetic."""
    if FP32_SIMT:
        _routed_gate_up_simt(value, ids, gate, up, result, K, N, TILE, WARPS,
                             GATE_ALIGNED, UP_ALIGNED, VECTOR_SOURCE, CACHE, PRE_LOAD, PIPELINE)
    else:
        _routed_gate_up_pairs(value, ids, gate, up, result, K, N, TILE, WARPS, GATE_ALIGNED,
                              UP_ALIGNED, VECTOR_SOURCE, CACHE, PRE_LOAD, PIPELINE, EXACT_DIV, NO_SMEM)
