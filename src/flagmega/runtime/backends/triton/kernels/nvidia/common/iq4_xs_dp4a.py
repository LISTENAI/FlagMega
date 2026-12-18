# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
# Triton JIT parameters and constexpr names follow the generated launch ABI.
"""SM90 IQ4_XS row tasks with one cooperative Q8_1 preparation per CTA."""

import triton
import triton.experimental.tle.language as tle
import triton.language as tl
from triton.language.extra import libdevice

from flagmega.runtime.backends.triton.kernels.nvidia.common.dp4a import dp4a as _iq4_dp4a


@triton.jit
def _iq4_xor(value, delta: tl.constexpr):
    return tl.inline_asm_elementwise(
        "shfl.sync.bfly.b32 $0, $1, $2, 31, -1;", "=r,r,r",
        [value, delta], dtype=value.dtype, is_pure=True, pack=1,
    )


@triton.jit
def _iq4_broadcast(value, lane: tl.constexpr):
    return tl.inline_asm_elementwise(
        "shfl.sync.idx.b32 $0, $1, $2, 31, -1;", "=r,r,r",
        [value, lane], dtype=value.dtype, is_pure=True, pack=1,
    )


@triton.jit
def _iq4_quantize_word(source, group, lane, K: tl.constexpr, WIDE_SOURCE: tl.constexpr,
                       active, EXACT_DIV: tl.constexpr = True):
    address = source + group * 32 + lane * 4
    if WIDE_SOURCE:
        address = source + tl.where(active, group, 0) * 32 + lane * 4
        a, b, c, d = tl.inline_asm_elementwise(
            "ld.global.v4.f32 {$0, $1, $2, $3}, [$4];", "=f,=f,=f,=f,l",
            [address], dtype=(tl.float32, tl.float32, tl.float32, tl.float32), is_pure=True, pack=1,
        )
    else:
        a = tl.load(address, active, 0)
        b = tl.load(address + 1, active, 0)
        c = tl.load(address + 2, active, 0)
        d = tl.load(address + 3, active, 0)
    maximum = tl.maximum(tl.maximum(tl.abs(a), tl.abs(b)), tl.maximum(tl.abs(c), tl.abs(d)))
    for shift in tl.static_range(3):
        maximum = tl.maximum(maximum, _iq4_xor(maximum, 4 >> shift))
    if EXACT_DIV:
        safe_max = tl.where(maximum > 0.0, maximum, 1.0)
        inverse = tl.div_rn(127.0, safe_max)
        scale = tl.where(maximum > 0.0, tl.div_rn(1.0, inverse), 0.0)
    else:
        # Refine the inverse against 127 directly. Correct the rounded scale
        # against the resulting inverse to preserve the FP32 Q8_1 scale.
        inverse, scale = tl.inline_asm_elementwise(
            """{
            .reg .f32 m, d, inv, neg, error;
            .reg .pred z;
            setp.eq.f32 z, $2, 0f00000000;
            selp.f32 m, 0f3f800000, $2, z;
            mul.rn.f32 d, m, 0f3c010204;
            rcp.approx.ftz.f32 inv, d;
            neg.f32 neg, m;
            fma.rn.f32 error, neg, inv, 0f42fe0000;
            mul.rn.f32 error, error, 0f3c010204;
            fma.rn.f32 inv, inv, error, inv;
            neg.f32 neg, inv;
            fma.rn.f32 error, neg, d, 0f3f800000;
            fma.rn.f32 d, d, error, d;
            selp.f32 $1, 0f00000000, d, z;
            mov.f32 $0, inv;
            }""",
            "=f,=f,f", [maximum], dtype=(tl.float32, tl.float32), is_pure=True, pack=1,
        )
    word = tl.inline_asm_elementwise(
        """{
        .reg .f32 x<4>, bias;
        .reg .b32 bits, q<4>;
        mul.rn.f32 x0, $1, $5;
        mul.rn.f32 x1, $2, $5;
        mul.rn.f32 x2, $3, $5;
        mul.rn.f32 x3, $4, $5;
        mov.b32 bits, x0; lop3.b32 bits, bits, 0x80000000, 0x3f000000, 0xea;
        mov.b32 bias, bits; add.rz.f32 x0, x0, bias; cvt.rzi.s32.f32 q0, x0;
        mov.b32 bits, x1; lop3.b32 bits, bits, 0x80000000, 0x3f000000, 0xea;
        mov.b32 bias, bits; add.rz.f32 x1, x1, bias; cvt.rzi.s32.f32 q1, x1;
        mov.b32 bits, x2; lop3.b32 bits, bits, 0x80000000, 0x3f000000, 0xea;
        mov.b32 bias, bits; add.rz.f32 x2, x2, bias; cvt.rzi.s32.f32 q2, x2;
        mov.b32 bits, x3; lop3.b32 bits, bits, 0x80000000, 0x3f000000, 0xea;
        mov.b32 bias, bits; add.rz.f32 x3, x3, bias; cvt.rzi.s32.f32 q3, x3;
        prmt.b32 q0, q0, q1, 0x0040;
        prmt.b32 q2, q2, q3, 0x0040;
        prmt.b32 $0, q0, q2, 0x5410;
        }""",
        "=r,f,f,f,f,f", [a, b, c, d, inverse], dtype=tl.uint32, is_pure=True, pack=1,
    )
    # Place the corresponding low and high IQ4 nibbles' activation words
    # together, so each consumer lane reads four consecutive words.
    slot = ((lane & 2) << 1) | ((lane & 4) >> 1) | (lane & 1)
    return word, scale, slot


@triton.jit
def _iq4_quantize(source, packed, scales, first, GROUPS: tl.constexpr, WARPS: tl.constexpr,
                  K: tl.constexpr, WIDE_SOURCE: tl.constexpr, EXACT_DIV: tl.constexpr = True):
    layout: tl.constexpr = tle.gpu.BlockEncoding([1, 1], [4, 8], [WARPS, 1], [1, 0])
    slots: tl.constexpr = max(GROUPS, 4 * WARPS)
    group_local = tle.gpu.set_layout(tl.arange(0, slots), tle.gpu.SlicedEncoding(1, layout))[:, None]
    group = first + group_local
    valid = (group_local < GROUPS) & (group < K // 32)
    lane = tle.gpu.set_layout(tl.arange(0, 8), tle.gpu.SlicedEncoding(0, layout))[None, :]
    word, scale, slot = _iq4_quantize_word(source, group, lane, K, WIDE_SOURCE, valid, EXACT_DIV)
    other = _iq4_xor(word, 1)
    tl.inline_asm_elementwise(
        """{ .reg .pred p; setp.ne.u32 p, $4, 0;
        @p st.shared.v2.u32 [$1], {$2, $3}; mov.u32 $0, 0; }""",
        "=r,l,r,r,r", [packed + group * 8 + slot, word, other, (valid & ((lane & 1) == 0)).to(tl.int32)],
        dtype=tl.int32, is_pure=False, pack=1,
    )
    tl.store(scales + group + lane * 0, scale, valid & (lane == 0))


@triton.jit
def _iq4_load_pair(weight, offset, active, ALIGNMENT: tl.constexpr):
    if ALIGNMENT >= 8:
        word = tl.load(weight.to(tl.pointer_type(tl.uint64)) + offset // 8, active, 0)
        return word.to(tl.uint32), (word >> 32).to(tl.uint32)
    if ALIGNMENT >= 4:
        word = weight.to(tl.pointer_type(tl.uint32)) + offset // 4
        return tl.load(word, active, 0), tl.load(word + 1, active, 0)
    ptr = weight + offset
    lo = tl.full((), 0, tl.uint32)
    hi = tl.full((), 0, tl.uint32)
    for j in tl.static_range(4):
        lo |= tl.load(ptr + j, active, 0).to(tl.uint32) << (8 * j)
        hi |= tl.load(ptr + 4 + j, active, 0).to(tl.uint32) << (8 * j)
    return lo, hi


@triton.jit
def _iq4_packets(word, t0, t1, t2, t3):
    return tl.inline_asm_elementwise(
        """{
        .reg .b32 sel, idx, lo, hi, a, b;
        shr.u32 idx, $2, 16;
        and.b32 sel, $2, 0x88888888; shr.u32 sel, sel, 1; or.b32 sel, sel, 0x32103210;
        and.b32 lo, $2, 0x7777; prmt.b32 lo, $3, $4, lo;
        and.b32 hi, $2, 0x7777; prmt.b32 hi, $5, $6, hi;
        prmt.b32 a, lo, hi, sel;
        shr.u32 sel, sel, 16;
        and.b32 lo, idx, 0x7777; prmt.b32 lo, $3, $4, lo;
        and.b32 hi, idx, 0x7777; prmt.b32 hi, $5, $6, hi;
        prmt.b32 b, lo, hi, sel;
        prmt.b32 $0, a, b, 0x6420; prmt.b32 $1, a, b, 0x7531;
        }""",
        "=r,=r,r,r,r,r,r", [word, t0, t1, t2, t3], dtype=(tl.int32, tl.int32), is_pure=True, pack=1,
    )


@triton.jit
def _iq4_step(weight, offset, part, active, x0, x1, x2, x3, tables, ALIGNMENT: tl.constexpr):
    s0, s1 = _iq4_load_pair(weight, offset, active, ALIGNMENT)
    w0, w1 = _iq4_load_pair(weight, offset + 8 + part * 8, active, ALIGNMENT)
    return _iq4_dot_half(s0, s1, w0, w1, part >> 1, x0, x1, x2, x3, tables)


@triton.jit
def _iq4_dot_half(s0, s1, w0, w1, group, x0, x1, x2, x3, tables):
    delta = s0.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    low = (s1 >> (group * 4)) & 15
    high = (s0 >> (16 + group * 2)) & 3
    scale = (low | (high << 4)).to(tl.int32) - 32
    q0, q2 = _iq4_packets(w0, tables[0], tables[1], tables[2], tables[3])
    q1, q3 = _iq4_packets(w1, tables[0], tables[1], tables[2], tables[3])
    dot = _iq4_dp4a(q0, x0, 0)
    dot = _iq4_dp4a(q1, x1, dot)
    dot = _iq4_dp4a(q2, x2, dot)
    dot = _iq4_dp4a(q3, x3, dot)
    return dot, delta * scale.to(tl.float32)


@triton.jit
def iq4_xs_dp4a_rows(
    source, weight, destination, K: tl.constexpr, TILE: tl.constexpr,
    WARPS: tl.constexpr, ALIGNMENT: tl.constexpr, WIDE_SOURCE: tl.constexpr,
    SIMT_K128_ORDER: tl.constexpr = False, EXACT_DIV: tl.constexpr = True,
    SCHEDULE: tl.constexpr = "v3",
    inject_result=None, output_row=0, UP_RANK: tl.constexpr = 0,
    DOWN_SCALE: tl.constexpr = 1., INJECT_IN_SCALE: tl.constexpr = 1.,
    INJECT_OUT_SCALE: tl.constexpr = 1.,
):
    """Project a consecutive tile of native rows into contiguous FP32 output."""
    tl.static_assert(K > 0 and K % 256 == 0)
    split_k: tl.constexpr = max(1, WARPS // TILE)
    rows: tl.constexpr = max(1, TILE // WARPS)
    tl.static_assert(WARPS * rows == TILE * split_k)
    tl.static_assert(split_k == 1 or (K % (512 * split_k) == 0))
    layout: tl.constexpr = tle.gpu.BlockEncoding([1, 1], [1, 32], [WARPS, 1], [1, 0])
    warp = tle.gpu.set_layout(tl.arange(0, WARPS), tle.gpu.SlicedEncoding(1, layout))[:, None]
    lane = tle.gpu.set_layout(tl.arange(0, 32), tle.gpu.SlicedEncoding(0, layout))[None, :]
    if SCHEDULE == "fp32_simt":
        tl.static_assert(EXACT_DIV)
        if K == 256:
            _iq4_k256_fp32_rows(source, weight, destination, warp, lane, rows,
                                ALIGNMENT, WIDE_SOURCE, inject_result, output_row,
                                UP_RANK, DOWN_SCALE, INJECT_IN_SCALE, INJECT_OUT_SCALE)
        else:
            _iq4_pipelined_fp32_rows(source, weight, destination, warp, lane, K, rows, WARPS,
                                     split_k, ALIGNMENT, WIDE_SOURCE, inject_result, output_row,
                                     UP_RANK, DOWN_SCALE, INJECT_IN_SCALE, INJECT_OUT_SCALE)
    else:
        _iq4_dp4a_rows(source, weight, destination, warp, lane, layout, K, TILE, WARPS, rows, split_k,
                       ALIGNMENT, WIDE_SOURCE, SIMT_K128_ORDER, EXACT_DIV, SCHEDULE)


@triton.jit
def _iq4_dp4a_rows(source, weight, destination, warp, lane, layout: tl.constexpr, K: tl.constexpr,
                   TILE: tl.constexpr, WARPS: tl.constexpr, rows: tl.constexpr, split_k: tl.constexpr,
                   ALIGNMENT: tl.constexpr, WIDE_SOURCE: tl.constexpr, SIMT_K128_ORDER: tl.constexpr,
                   EXACT_DIV: tl.constexpr, SCHEDULE: tl.constexpr):
    groups: tl.constexpr = K // 32
    quant_groups: tl.constexpr = min(64, triton.next_power_of_2(groups))
    padded_groups: tl.constexpr = triton.next_power_of_2(groups)
    codes = tle.gpu.alloc((padded_groups * 8,), tl.uint32, nv_mma_shared_layout=False)
    ds = tle.gpu.alloc((padded_groups,), tl.float32, nv_mma_shared_layout=False)
    packed = tle.gpu.local_ptr(codes, (0,))
    scales = tle.gpu.local_ptr(ds, (0,))
    tables = (0xbfad9881, 0xf6eaddcf, 0x26190d01, 0x71594535)
    tl.static_assert(
        SCHEDULE == "v3" or SCHEDULE == "coalesced128" or (SCHEDULE == "pipelined_cs" or SCHEDULE == "pipelined_nc")
    )
    if SCHEDULE == "coalesced128":
        tl.static_assert(K == 2048 and split_k == 1 and SIMT_K128_ORDER)
    if (SCHEDULE == "pipelined_cs" or SCHEDULE == "pipelined_nc"):
        tl.static_assert((K == 256 or K % 512 == 0) and SIMT_K128_ORDER)
    row_base = (warp // split_k) * rows
    first_pair = (warp % split_k) * (triton.cdiv(K, 512) // split_k)
    k256_pairs: tl.constexpr = K == 256 and TILE >= 2 * WARPS and SIMT_K128_ORDER
    STREAMING: tl.constexpr = SCHEDULE != "pipelined_nc"
    prefetched = ()
    if SCHEDULE == "coalesced128":
        prefetched = _iq4_fetch_row(weight + row_base * 1088, lane, ALIGNMENT)
    elif k256_pairs:
        prefetched = _iq4_fetch_pair(weight, warp * (2 * (TILE // (2 * WARPS))) + (lane >> 4),
                                    lane, 0, 1, ALIGNMENT, STREAMING)
    elif (SCHEDULE == "pipelined_cs" or SCHEDULE == "pipelined_nc") and K != 256:
        prefetched = _iq4_fetch_pair(weight, row_base, lane, first_pair, K // 256, ALIGNMENT, STREAMING)
    for first in tl.range(0, groups, quant_groups, loop_unroll_factor=1):
        _iq4_quantize(source, packed, scales, first, quant_groups, WARPS, K, WIDE_SOURCE, EXACT_DIV)
    tl.debug_barrier()

    target = destination
    if split_k > 1:
        partials = tle.gpu.alloc((TILE * split_k,), tl.float32, nv_mma_shared_layout=False)
        target = tle.gpu.local_ptr(partials, (0,))
    if SCHEDULE == "coalesced128":
        _iq4_coalesced_rows(weight, destination, packed, scales, warp, lane, prefetched,
                            rows, WARPS, ALIGNMENT, tables)
    elif k256_pairs:
        _iq4_k256_rows(weight, destination, packed, scales, warp, lane, prefetched,
                       TILE // (2 * WARPS), ALIGNMENT, tables)
    elif (SCHEDULE == "pipelined_cs" or SCHEDULE == "pipelined_nc") and K != 256:
        _iq4_pipelined_rows(weight, target, packed, scales, warp, lane, prefetched, row_base,
                            first_pair, K, rows, split_k, ALIGNMENT, STREAMING, tables)
    else:
        _iq4_v3_rows(weight, target, packed, scales, warp, lane, layout, row_base, first_pair,
                     K, rows, WARPS, split_k, ALIGNMENT, SIMT_K128_ORDER, tables)
    if split_k > 1:
        tl.debug_barrier()
        writer = (warp == 0) & (lane < TILE)
        # The per-warp sums stay FP32 in shared memory. Widen the short
        # ordered merge so intermediate rounding does not compound across warps.
        result = tl.full((WARPS, 32), 0., tl.float64)
        result = tle.gpu.set_layout(result, layout)
        for part in tl.static_range(split_k):
            result += tl.load(target + lane * split_k + part + warp * 0, writer, 0.).to(tl.float64)
        tl.store(destination + lane + warp * 0, result.to(tl.float32), writer)


@triton.jit
def _iq4_accumulate(accum, compensation, term, COMPENSATE: tl.constexpr):
    if COMPENSATE:
        corrected = term - compensation
        updated = accum + corrected
        compensation = (updated - accum) - corrected
        accum = updated
    else:
        accum += term
    return accum, compensation


@triton.jit
def _iq4_v3_rows(weight, destination, packed, scales, warp, lane, layout: tl.constexpr, row_base, first_pair,
                 K: tl.constexpr, rows: tl.constexpr, WARPS: tl.constexpr, SPLIT_K: tl.constexpr,
                 ALIGNMENT: tl.constexpr, SIMT_K128_ORDER: tl.constexpr, tables):
    part = lane & 15
    for row in tl.static_range(rows):
        row_id = row_base + row
        accum = tle.gpu.set_layout(tl.full((WARPS, 32), 0, tl.float32), layout)
        compensation = accum
        for pair in tl.range(triton.cdiv(K, 512) // SPLIT_K, loop_unroll_factor=4 if K == 2048 else 1):
            block = 2 * (first_pair + pair) + (lane >> 4)
            active = block < K // 256
            group = tl.minimum(block, K // 256 - 1) * 8 + (part >> 1)
            x0, x1, x2, x3 = _iq4_activation_half(packed, group, part & 1)
            act_scale = tl.load(scales + group)
            offset = (row_id * (K // 256) + block) * 136
            dot, weight_scale = _iq4_step(weight, offset, part, active, x0, x1, x2, x3, tables, ALIGNMENT)
            if SIMT_K128_ORDER:
                # Adjacent lanes hold the two integer K16 halves of one K32 group.
                dot += _iq4_xor(dot, 1)
                partial = weight_scale * (dot.to(tl.float32) * act_scale)
                # Each eight-lane segment holds four groups in K order.
                k128 = partial + _iq4_xor(partial, 4)
                k128 += _iq4_xor(k128, 2)
                for first_lane in tl.static_range(0, 32, 8):
                    accum, compensation = _iq4_accumulate(
                        accum, compensation, _iq4_broadcast(k128, first_lane), K // 128 >= 32,
                    )
            else:
                accum += weight_scale * (dot.to(tl.float32) * act_scale)
        if not SIMT_K128_ORDER:
            for shift in tl.static_range(5):
                accum += _iq4_xor(accum, 16 >> shift)
        tl.store(destination + row_id * SPLIT_K + warp % SPLIT_K + lane * 0, accum, lane == 0)


@triton.jit
def _iq4_activation_half(packed, group, half):
    return tl.inline_asm_elementwise(
        "ld.shared.v4.u32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l",
        [packed + group * 8 + half * 4],
        dtype=(tl.uint32, tl.uint32, tl.uint32, tl.uint32), is_pure=True, pack=1,
    )


@triton.jit
def _iq4_global_cs64(address, active):
    return tl.inline_asm_elementwise(
        """{ .reg .pred p; setp.ne.u32 p, $3, 0;
        @p ld.global.cs.v2.u32 {$0, $1}, [$2];
        @!p mov.u32 $0, 0; @!p mov.u32 $1, 0; }""",
        "=r,=r,l,r", [address, active.to(tl.uint32)],
        dtype=(tl.uint32, tl.uint32), is_pure=False, pack=1,
    )


@triton.jit
def _iq4_fetch_row(address, lane, ALIGNMENT: tl.constexpr):
    width: tl.constexpr = max(4, ALIGNMENT)
    packets = ()
    for chunk in tl.static_range(triton.cdiv(1088, 32 * width)):
        offset = (chunk * 32 + lane) * width
        active = offset < 1088
        if ALIGNMENT == 16:
            packet = tl.inline_asm_elementwise(
                """{ .reg .pred p; setp.ne.u32 p, $5, 0;
                @p ld.global.cs.v4.u32 {$0, $1, $2, $3}, [$4];
                @!p mov.u32 $0, 0; @!p mov.u32 $1, 0;
                @!p mov.u32 $2, 0; @!p mov.u32 $3, 0; }""",
                "=r,=r,=r,=r,l,r", [address + offset, active.to(tl.uint32)],
                dtype=(tl.uint32, tl.uint32, tl.uint32, tl.uint32), is_pure=False, pack=1,
            )
        elif ALIGNMENT == 8:
            packet = _iq4_global_cs64(address + offset, active)
        else:
            if ALIGNMENT == 4:
                word = tl.load((address + offset).to(tl.pointer_type(tl.uint32)), active, 0)
            else:
                word = tl.full((), 0, tl.uint32)
                for byte in tl.static_range(4):
                    word |= tl.load(address + offset + byte, active, 0).to(tl.uint32) << (8 * byte)
            packet = (word,)
        packets += (packet,)
    return packets


@triton.jit
def _iq4_stage_row(shared, tail, lane, packets, ALIGNMENT: tl.constexpr):
    width: tl.constexpr = max(4, ALIGNMENT)
    for chunk in tl.static_range(triton.cdiv(1088, 32 * width)):
        offset = (chunk * 32 + lane) * width
        address = shared + offset if chunk * 32 * width < 1024 else tail + (offset - 1024)
        active = (offset < 1088).to(tl.uint32)
        words = packets[chunk]
        if ALIGNMENT == 16:
            tl.inline_asm_elementwise(
                """{ .reg .pred p; setp.ne.u32 p, $6, 0;
                @p st.shared.v4.u32 [$1], {$2, $3, $4, $5}; mov.u32 $0, 0; }""",
                "=r,l,r,r,r,r,r", [address, words[0], words[1], words[2], words[3], active],
                dtype=tl.int32, is_pure=False, pack=1,
            )
        elif ALIGNMENT == 8:
            tl.inline_asm_elementwise(
                """{ .reg .pred p; setp.ne.u32 p, $4, 0;
                @p st.shared.v2.u32 [$1], {$2, $3}; mov.u32 $0, 0; }""",
                "=r,l,r,r,r", [address, words[0], words[1], active],
                dtype=tl.int32, is_pure=False, pack=1,
            )
        else:
            tl.store(address.to(tl.pointer_type(tl.uint32, 3)), words[0], active != 0)


@triton.jit
def _iq4_warp_barrier():
    tl.inline_asm_elementwise("bar.warp.sync -1; mov.u32 $0, 0;", "=r", [],
                              dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _iq4_shared64(address):
    return tl.inline_asm_elementwise(
        "ld.shared.v2.u32 {$0, $1}, [$2];", "=r,=r,l", [address],
        dtype=(tl.uint32, tl.uint32), is_pure=False, pack=1,
    )


@triton.jit
def _iq4_dot_group(s0, s1, address, packed, scales, block, sub, half: tl.constexpr, tables):
    # Each IQ4 group is 16 bytes but starts at an 8-byte-aligned address.
    a0, a1 = _iq4_shared64(address)
    b0, b1 = _iq4_shared64(address + 8)
    group = block * 8 + sub + half * 4
    x0, x1, x2, x3 = _iq4_activation_half(packed, group, 0)
    y0, y1, y2, y3 = _iq4_activation_half(packed, group, 1)
    lo, weight_scale = _iq4_dot_half(s0, s1, a0, a1, sub + half * 4, x0, x1, x2, x3, tables)
    hi, _ = _iq4_dot_half(s0, s1, b0, b1, sub + half * 4, y0, y1, y2, y3, tables)
    partial = weight_scale * ((lo + hi).to(tl.float32) * tl.load(scales + group))
    k64 = partial + _iq4_xor(partial, 2)
    return k64 + _iq4_xor(k64, 1)


@triton.jit
def _iq4_coalesced_rows(weight, destination, packed, scales, warp, lane, first_row,
                        ROWS: tl.constexpr, WARPS: tl.constexpr, ALIGNMENT: tl.constexpr, tables):
    # FlagTree shared allocations require power-of-two shapes. The last
    # block's high K128 starts at byte 1024, exactly at the segment boundary.
    body = tle.gpu.alloc((WARPS * 256,), tl.uint32, nv_mma_shared_layout=False)
    end = tle.gpu.alloc((WARPS * 16,), tl.uint32, nv_mma_shared_layout=False)
    shared = tle.gpu.local_ptr(body, (0,)).to(tl.pointer_type(tl.uint8, 3)) + warp * 1024
    tail = tle.gpu.local_ptr(end, (0,)).to(tl.pointer_type(tl.uint8, 3)) + warp * 64
    block = lane >> 2
    sub = lane & 3
    header = shared + block * 136
    bytes_lo = header + 8 + sub * 16
    bytes_hi = tl.where(block == 7, tail + sub * 16, bytes_lo + 64)
    pending = first_row
    for row in tl.static_range(ROWS):
        current = pending
        if row + 1 < ROWS:
            pending = _iq4_fetch_row(weight + (warp * ROWS + row + 1) * 1088, lane, ALIGNMENT)
        _iq4_stage_row(shared, tail, lane, current, ALIGNMENT)
        _iq4_warp_barrier()
        s0, s1 = _iq4_shared64(header)
        lo = _iq4_dot_group(s0, s1, bytes_lo, packed, scales, block, sub, 0, tables)
        hi = _iq4_dot_group(s0, s1, bytes_hi, packed, scales, block, sub, 1, tables)
        if row + 1 < ROWS:
            _iq4_warp_barrier()
        accum = 0.0
        for block_lane in tl.static_range(0, 32, 4):
            # Preserve the two consecutive additions of the original K128 fold.
            accum += _iq4_broadcast(lo, block_lane)
            accum += _iq4_broadcast(hi, block_lane)
        tl.store(destination + warp * ROWS + row + lane * 0, accum, lane == 0)


@triton.jit
def _iq4_fetch_pair(weight, row, lane, pair, BLOCKS: tl.constexpr, ALIGNMENT: tl.constexpr,
                    STREAMING: tl.constexpr = True, active=True):
    block = 0 if BLOCKS == 1 else pair * 2 + (lane >> 4)
    offset = row * (BLOCKS * 136) + block * 136
    part = lane & 15
    active = active & (block < BLOCKS) & (lane < 32)
    if ALIGNMENT >= 8 and STREAMING:
        s0, s1 = _iq4_global_cs64(weight + offset, active)
        w0, w1 = _iq4_global_cs64(weight + offset + 8 + part * 8, active)
    else:
        s0, s1 = _iq4_load_pair(weight, offset, active, ALIGNMENT)
        w0, w1 = _iq4_load_pair(weight, offset + 8 + part * 8, active, ALIGNMENT)
    return s0, s1, w0, w1


@triton.jit
def _iq4_fold_k128(dot, scale):
    dot += _iq4_xor(dot, 1)
    partial = scale[0] * (dot.to(tl.float32) * scale[1])
    k128 = partial + _iq4_xor(partial, 4)
    return k128 + _iq4_xor(k128, 2)


@triton.jit
def _iq4_k256_rows(weight, destination, packed, scales, warp, lane, first_pair,
                    ROW_PAIRS: tl.constexpr, ALIGNMENT: tl.constexpr, tables):
    lane_row = lane >> 4
    part = lane & 15
    group = part >> 1
    x0, x1, x2, x3 = _iq4_activation_half(packed, group, part & 1)
    act_scale = tl.load(scales + group)
    first_row = warp * (2 * ROW_PAIRS) + lane_row
    pending = first_pair
    for row_pair in tl.static_range(ROW_PAIRS):
        s0, s1, w0, w1 = pending
        row = first_row + 2 * row_pair
        if row_pair + 1 < ROW_PAIRS:
            pending = _iq4_fetch_pair(weight, row + 2, lane, 0, 1, ALIGNMENT)
        dot, weight_scale = _iq4_dot_half(s0, s1, w0, w1, group, x0, x1, x2, x3, tables)
        subtotal = _iq4_fold_k128(dot, (weight_scale, act_scale))
        # The XOR stays inside each 16-lane row's two K128 halves.
        result = subtotal + _iq4_xor(subtotal, 8)
        tl.store(destination + row, result, part == 0)


@triton.jit
def _iq4_pipelined_rows(weight, destination, packed, scales, warp, lane, first_weight, row_base, first_pair,
                        K: tl.constexpr, ROWS: tl.constexpr, SPLIT_K: tl.constexpr,
                        ALIGNMENT: tl.constexpr, STREAMING: tl.constexpr, tables):
    part = lane & 15
    pending = first_weight
    blocks: tl.constexpr = K // 256
    local_pairs: tl.constexpr = (K // 512) // SPLIT_K
    for row in tl.static_range(ROWS):
        row_id = row_base + row
        accum = (warp + lane).to(tl.float32) * 0.0
        compensation = accum
        for pair in tl.static_range(local_pairs):
            s0, s1, w0, w1 = pending
            pair_id = first_pair + pair
            if pair + 1 < local_pairs:
                pending = _iq4_fetch_pair(weight, row_id, lane, pair_id + 1, blocks, ALIGNMENT, STREAMING)
            elif row + 1 < ROWS:
                pending = _iq4_fetch_pair(weight, row_id + 1, lane, first_pair, blocks, ALIGNMENT, STREAMING)
            group = (pair_id * 2 + (lane >> 4)) * 8 + (part >> 1)
            x0, x1, x2, x3 = _iq4_activation_half(packed, group, part & 1)
            dot, weight_scale = _iq4_dot_half(s0, s1, w0, w1, part >> 1, x0, x1, x2, x3, tables)
            k128 = _iq4_fold_k128(dot, (weight_scale, tl.load(scales + group)))
            for first_lane in tl.static_range(0, 32, 8):
                accum, compensation = _iq4_accumulate(
                    accum, compensation, _iq4_broadcast(k128, first_lane), K // 128 >= 32,
                )
        tl.store(destination + row_id * SPLIT_K + warp % SPLIT_K + lane * 0, accum, lane == 0)


@triton.jit
def _iq4_fp32_load4(address, WIDE_SOURCE: tl.constexpr, SHARED: tl.constexpr):
    if SHARED or WIDE_SOURCE:
        space: tl.constexpr = "shared" if SHARED else "global.nc"
        return tl.inline_asm_elementwise(
            "ld." + space + ".v4.f32 {$0, $1, $2, $3}, [$4];", "=f,=f,=f,=f,l",
            [address], dtype=(tl.float32, tl.float32, tl.float32, tl.float32), is_pure=True, pack=1,
        )
    return tl.load(address), tl.load(address + 1), tl.load(address + 2), tl.load(address + 3)


@triton.jit
def _iq4_fp32_max4(values):
    return tl.maximum(tl.maximum(tl.abs(values[0]), tl.abs(values[1])),
                      tl.maximum(tl.abs(values[2]), tl.abs(values[3])))


@triton.jit
def _iq4_fp32_params(maximum):
    inverse = tl.div_rn(127.0, tl.where(maximum > 0.0, maximum, 1.0))
    scale = tl.where(maximum > 0.0, tl.div_rn(1.0, inverse), 0.0)
    return inverse, scale


@triton.jit
def _iq4_fp32_dequantize(values, inverse, scale):
    return (libdevice.round(values[0] * inverse) * scale,
            libdevice.round(values[1] * inverse) * scale,
            libdevice.round(values[2] * inverse) * scale,
            libdevice.round(values[3] * inverse) * scale)


@triton.jit
def _iq4_fp32_quantize4_contig(source, group_base, lane, WIDE_SOURCE: tl.constexpr,
                               SHARE_HALVES: tl.constexpr = False):
    # K256 projects two rows from the same activation stripe. The half-warps
    # load disjoint groups and exchange the dequantized registers.
    count: tl.constexpr = 2 if SHARE_HALVES else 4
    offset = (lane >> 4) * 2 if SHARE_HALVES else 0
    column = lane & 7
    values = ()
    packed_max = tl.full((), 0.0, tl.float32)
    for group in tl.static_range(count):
        x = _iq4_fp32_load4(source + (group_base + offset + group) * 32 + column * 4,
                            WIDE_SOURCE, False)
        maximum = _iq4_fp32_max4(x)
        for step in tl.static_range(3):
            maximum = tl.maximum(maximum, _iq4_xor(maximum, 1 << step))
        values += (x,)
        packed_max = tl.where((lane & (count - 1)) == group, maximum, packed_max)
    inverse, scale = _iq4_fp32_params(packed_max)
    dequantized = ()
    for group in tl.static_range(count):
        leader = (lane & 24) + group
        dequantized += (_iq4_fp32_dequantize(values[group], _iq4_broadcast(inverse, leader),
                                             _iq4_broadcast(scale, leader)),)
    if SHARE_HALVES:
        result = ()
        for group in tl.static_range(4):
            owner = (lane & 15) + (group // 2) * 16
            x = dequantized[group % 2]
            result += ((_iq4_broadcast(x[0], owner), _iq4_broadcast(x[1], owner),
                        _iq4_broadcast(x[2], owner), _iq4_broadcast(x[3], owner)),)
    else:
        result = dequantized
    return result


@triton.jit
def _iq4_fp32_exchange_columns(lo, hi, lane, BIT: tl.constexpr):
    upper = (lane & BIT) != 0
    other = _iq4_xor(tl.where(upper, lo, hi), BIT)
    return tl.where(upper, other, lo), tl.where(upper, hi, other)


@triton.jit
def _iq4_fp32_simt_columns(x, lane):
    # Move contiguous columns into the reference's K8 columns in registers.
    # The two exchanges leave logical column bits [lane0, lane2, lane1].
    x0, x2 = _iq4_fp32_exchange_columns(x[0], x[2], lane, 4)
    x1, x3 = _iq4_fp32_exchange_columns(x[1], x[3], lane, 4)
    x0, x1 = _iq4_fp32_exchange_columns(x0, x1, lane, 2)
    x2, x3 = _iq4_fp32_exchange_columns(x2, x3, lane, 2)
    return x0, x1, x2, x3


@triton.jit
def _iq4_fp32_group_contig(weights, lane, local_group, group_lane, x, acc,
                           FIRST: tl.constexpr):
    column = ((lane & 1) << 2) | ((lane & 6) >> 1)
    return _iq4_fp32_group(weights, lane, local_group, group_lane, x, acc, FIRST, column)


@triton.jit
def _iq4_fp32_weight_scale(header, scales, group):
    delta = header.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    code = ((scales >> (group * 4)) & 15) | (((header >> (16 + group * 2)) & 3) << 4)
    return delta * ((code | 0x4b400000).to(tl.float32, bitcast=True) - 12582944.0)


@triton.jit
def _iq4_fp32_lookup(word):
    return _iq4_packets(word, 0x3f2d1801, 0x766a5d4f, 0xa6998d81, 0xf1d9c5b5)


@triton.jit
def _iq4_fp32_fma4(lo, hi, x, scale, acc, FIRST: tl.constexpr):
    # Decode the biased signed bytes as FP32 and scale the weights before
    # accumulating, just as in the SIMT Q8_1_FP32 path.
    w0, w1, w2, w3 = tl.inline_asm_elementwise(
        """{
        .reg .b32 b<4>;
        prmt.b32 b0, $4, 0x4b400000, 0x7650;
        prmt.b32 b1, $4, 0x4b400000, 0x7651;
        prmt.b32 b2, $5, 0x4b400000, 0x7650;
        prmt.b32 b3, $5, 0x4b400000, 0x7651;
        sub.f32 $0, b0, 0f4b400080;
        sub.f32 $1, b1, 0f4b400080;
        sub.f32 $2, b2, 0f4b400080;
        sub.f32 $3, b3, 0f4b400080;
        }""",
        "=f,=f,=f,=f,r,r", [lo, hi], dtype=(tl.float32, tl.float32, tl.float32, tl.float32),
        is_pure=True, pack=1,
    )
    if FIRST:
        acc = tl.fma(w0 * scale, x[0], (w1 * scale) * x[1])
    else:
        acc = tl.fma(w0 * scale, x[0], acc)
        acc = tl.fma(w1 * scale, x[1], acc)
    acc = tl.fma(w2 * scale, x[2], acc)
    return tl.fma(w3 * scale, x[3], acc)


@triton.jit
def _iq4_fp32_group(weights, lane, local_group, group_lane, x, acc, FIRST: tl.constexpr, column):
    header, scales, w0, w1 = weights
    even = (lane & 1) == 0
    other = _iq4_xor(tl.where(even, w1, w0), 1)
    low = _iq4_broadcast(tl.where(even, w0, other), group_lane + (column >> 2))
    high = _iq4_broadcast(tl.where(even, other, w1), group_lane + (column >> 2))
    indices = tl.inline_asm_elementwise(
        "prmt.b32 $0, $1, $2, $3;", "=r,r,r,r", [low, high, 0x40 + (column & 3) * 0x11],
        dtype=tl.uint32, is_pure=True, pack=1,
    )
    lo, hi = _iq4_fp32_lookup(indices)
    return _iq4_fp32_fma4(lo, hi, x, _iq4_fp32_weight_scale(header, scales, local_group),
                          acc, FIRST)


@triton.jit
def _iq4_fp32_contiguous_dot(weights, lane, group, group_lane, x, acc, FIRST: tl.constexpr):
    header, scales, w0, w1 = weights
    # Each weight lane loads eight packed bytes, shared by the two
    # contiguous four-element packets and both low/high nibble halves.
    word = _iq4_broadcast(w0, group_lane + ((lane >> 1) & 1))
    # Select the word after the shuffle so odd and even activation
    # lanes can share the same eight-byte weight load.
    other = _iq4_broadcast(w1, group_lane + ((lane >> 1) & 1))
    word = tl.where((lane & 1) == 0, word, other)
    lo, hi = _iq4_fp32_lookup(word)
    packet = tl.where((lane & 4) == 0, lo, hi)
    return _iq4_fp32_fma4(packet, packet >> 16, x, _iq4_fp32_weight_scale(header, scales, group),
                          acc, FIRST)


@triton.jit
def _iq4_fp32_fold(acc, CONTIG: tl.constexpr = False):
    acc += _iq4_xor(acc, 2 if CONTIG else 1)
    acc += _iq4_xor(acc, 1 if CONTIG else 4)
    return acc + _iq4_xor(acc, 4 if CONTIG else 2)


@triton.jit
def _iq4_k256_fp32_rows(source, weight, destination, warp, lane, ROWS: tl.constexpr,
                        ALIGNMENT: tl.constexpr, WIDE_SOURCE: tl.constexpr, inject_result, output_row,
                        UP_RANK: tl.constexpr, DOWN_SCALE: tl.constexpr, INJECT_IN_SCALE: tl.constexpr,
                        INJECT_OUT_SCALE: tl.constexpr):
    tl.static_assert(ROWS >= 2 and ROWS % 2 == 0)
    stripe = (lane >> 3) & 1
    x = _iq4_fp32_quantize4_contig(source, stripe * 4, lane, WIDE_SOURCE, True)
    columns = ()
    for group in tl.static_range(4):
        columns += (_iq4_fp32_simt_columns(x[group], lane),)
    row = warp * ROWS + (lane >> 4) * (ROWS > 1)
    pending = _iq4_fetch_pair(weight, row, lane, 0, 1, ALIGNMENT)
    for row_pair in tl.static_range(triton.cdiv(ROWS, 2)):
        weights = pending
        if row_pair + 1 < triton.cdiv(ROWS, 2):
            pending = _iq4_fetch_pair(weight, row + 2 * (row_pair + 1), lane, 0, 1, ALIGNMENT)
        acc = tl.full((), 0.0, tl.float32)
        for group in tl.static_range(4):
            acc = _iq4_fp32_group_contig(weights, lane, stripe * 4 + group, (lane & 24) + 2 * group,
                                        columns[group], acc, group == 0)
        subtotal = _iq4_fp32_fold(acc, True)
        writer = ((lane & 15) == 0) & ((ROWS > 1) | (lane < 16))
        _hc_down_gate_store(destination, inject_result, output_row + row + 2 * row_pair,
                            subtotal + _iq4_xor(subtotal, 8), writer, UP_RANK, DOWN_SCALE,
                            INJECT_IN_SCALE, INJECT_OUT_SCALE)


@triton.jit
def _iq4_stage_fp32(source, shared, warp, lane, K: tl.constexpr, WARPS: tl.constexpr,
                   WIDE_SOURCE: tl.constexpr):
    sublane = lane & 7
    for stripe in tl.range(0, K // 128, WARPS, loop_unroll_factor=1):
        active = stripe + warp < K // 128
        group = tl.where(active, stripe + warp, 0) * 4 + (lane >> 3)
        values = _iq4_fp32_load4(source + group * 32 + sublane * 4, WIDE_SOURCE, False)
        maximum = _iq4_fp32_max4(values)
        for step in tl.static_range(3):
            maximum = tl.maximum(maximum, _iq4_xor(maximum, 1 << step))
        inverse, scale = _iq4_fp32_params(maximum)
        x = _iq4_fp32_dequantize(values, inverse, scale)
        # Transpose to K8 columns and swizzle across banks by group.
        for i in tl.static_range(4):
            column = ((sublane & 1) * 4 + i) ^ (group & 7)
            tl.store(shared + group * 32 + column * 4 + (sublane >> 1), x[i], active)


@triton.jit
def _hc_down_gate_store(destination, inject_result, row, value, writer, UP_RANK: tl.constexpr,
                        DOWN_SCALE: tl.constexpr, INJECT_IN_SCALE: tl.constexpr,
                        INJECT_OUT_SCALE: tl.constexpr):
    if UP_RANK:
        head = value * DOWN_SCALE
        tl.store(destination + row, head * tl.sigmoid(head), writer & (row < UP_RANK))
        if inject_result is not None:
            gate = tl.sigmoid(value * INJECT_IN_SCALE) * INJECT_OUT_SCALE
            tl.store(inject_result + (row - UP_RANK), gate, writer & (row >= UP_RANK))
    else:
        tl.store(destination + row, value, writer)


@triton.jit
def _iq4_fused_down_fp32_rows(source, weight, destination, inject_result, output_row, warp, lane,
                             K: tl.constexpr, WARPS: tl.constexpr, SPLIT_K: tl.constexpr,
                             ALIGNMENT: tl.constexpr, WIDE_SOURCE: tl.constexpr, UP_RANK: tl.constexpr,
                             DOWN_SCALE: tl.constexpr, INJECT_IN_SCALE: tl.constexpr,
                             INJECT_OUT_SCALE: tl.constexpr):
    pairs: tl.constexpr = K // (512 * SPLIT_K)
    row = warp // SPLIT_K
    split = warp % SPLIT_K
    first = split * pairs
    pending = _iq4_fetch_pair(weight, row, lane, first, K // 256, ALIGNMENT)
    half = (lane >> 3) & 1
    acc = (warp + lane).to(tl.float32) * 0.
    for pair in tl.range(pairs, loop_unroll_factor=1):
        weights = pending
        pair_id = first + pair
        pending = _iq4_fetch_pair(weight, row, lane, pair_id + 1, K // 256, ALIGNMENT,
                                  active=pair + 1 < pairs)
        x = _iq4_fp32_quantize4_contig(source, pair_id * 16 + (lane >> 3) * 4, lane, WIDE_SOURCE)
        subtotal = tl.full((), 0.0, tl.float32)
        for group in tl.static_range(4):
            subtotal = _iq4_fp32_contiguous_dot(weights, lane, half * 4 + group, (lane & 24) + 2 * group,
                                                x[group], subtotal, group == 0)
        k128 = _iq4_fp32_fold(subtotal, True)
        for first_lane in tl.static_range(0, 32, 8):
            acc += _iq4_broadcast(k128, first_lane)

    if SPLIT_K > 1:
        allocation = tle.gpu.alloc((WARPS,), tl.float32, nv_mma_shared_layout=False)
        partials = tle.gpu.local_ptr(allocation, (0,))
        tl.store(partials + row * SPLIT_K + split + lane * 0, acc, lane == 0)
        tl.debug_barrier()
        acc = tl.load(partials + row * SPLIT_K + lane, (split == 0) & (lane < SPLIT_K), 0.)
        for delta in tl.static_range(1, SPLIT_K):
            if delta & (delta - 1) == 0:
                acc += _iq4_xor(acc, delta)
    _hc_down_gate_store(destination, inject_result, output_row + row + lane * 0, acc, (split == 0) & (lane == 0),
                        UP_RANK, DOWN_SCALE, INJECT_IN_SCALE, INJECT_OUT_SCALE)


@triton.jit
def _iq4_direct_fp32_rows(source, weight, destination, warp, lane, K: tl.constexpr,
                         WARPS: tl.constexpr, SPLIT_K: tl.constexpr, ALIGNMENT: tl.constexpr,
                         WIDE_SOURCE: tl.constexpr):
    tile: tl.constexpr = WARPS // SPLIT_K
    # The first split keeps its running sum in registers. Store each later
    # K128 subtotal so the writer can add them in the reference's K order.
    # Cap the number of splits when the ordered tail would exceed 512 bytes.
    active_splits: tl.constexpr = (2 if SPLIT_K > 2 and
                                   tile * (K // 128) * (SPLIT_K - 1) // SPLIT_K > 128 else SPLIT_K)
    pairs: tl.constexpr = K // (512 * active_splits)
    tail: tl.constexpr = 4 * pairs * (active_splits - 1)
    warp_split = warp % SPLIT_K
    split = warp_split % active_splits
    first_pair = split * pairs
    row = warp // SPLIT_K
    pending = _iq4_fetch_pair(weight, row, lane, first_pair, K // 256, ALIGNMENT)
    half = (lane >> 3) & 1
    acc = (warp + lane).to(tl.float32) * 0.0
    if active_splits > 1:
        partials = tle.gpu.alloc((triton.next_power_of_2(tile * tail),), tl.float32,
                                  nv_mma_shared_layout=False)
        shared = tle.gpu.local_ptr(partials, (0,))
    for pair in tl.range(pairs):
        weights = pending
        pair_id = first_pair + pair
        pending = _iq4_fetch_pair(weight, row, lane, pair_id + 1, K // 256, ALIGNMENT,
                                  active=pair + 1 < pairs)
        x = _iq4_fp32_quantize4_contig(source, pair_id * 16 + (lane >> 3) * 4, lane, WIDE_SOURCE)
        subtotal = tl.full((), 0.0, tl.float32)
        for group in tl.static_range(4):
            columns = _iq4_fp32_simt_columns(x[group], lane)
            subtotal = _iq4_fp32_group_contig(weights, lane, half * 4 + group, (lane & 24) + 2 * group,
                                             columns, subtotal, group == 0)
        k128 = _iq4_fp32_fold(subtotal, True)
        if active_splits > 1:
            slot = row * tail + (pair_id - pairs) * 4 + (lane >> 3)
            writer = (warp_split < active_splits) & (split != 0) & ((lane & 7) == 0)
            # Every loop iteration writes disjoint slots. Keep the compiler
            # from inserting a barrier on the loop back edge.
            tl.inline_asm_elementwise(
                "{ .reg .pred p; setp.ne.u32 p, $3, 0; "
                "@p st.shared.b32 [$1], $2; mov.u32 $0, 0; }",
                "=r,l,r,r", [shared + slot, k128.to(tl.uint32, bitcast=True), writer.to(tl.int32)],
                dtype=tl.int32, is_pure=False, pack=1,
            )
        for first_lane in tl.static_range(0, 32, 8):
            acc += _iq4_broadcast(k128, first_lane)

    if active_splits > 1:
        tl.debug_barrier()
        for stripe in tl.range(0, tail, 4, loop_unroll_factor=2):
            ptr = shared + row * tail + stripe + lane * 0
            k0, k1, k2, k3 = _iq4_fp32_load4(ptr, True, True)
            acc += k0
            acc += k1
            acc += k2
            acc += k3
    tl.store(destination + row + lane * 0, acc, (warp_split == 0) & (lane == 0))


@triton.jit
def _iq4_pipelined_fp32_rows(source, weight, destination, warp, lane, K: tl.constexpr,
                             ROWS: tl.constexpr, WARPS: tl.constexpr, SPLIT_K: tl.constexpr,
                             ALIGNMENT: tl.constexpr, WIDE_SOURCE: tl.constexpr,
                             inject_result, output_row, UP_RANK: tl.constexpr, DOWN_SCALE: tl.constexpr,
                             INJECT_IN_SCALE: tl.constexpr, INJECT_OUT_SCALE: tl.constexpr):
    tl.static_assert(K >= 512 and K <= 8192 and K % (512 * SPLIT_K) == 0)
    if ROWS == 1 and UP_RANK:
        _iq4_fused_down_fp32_rows(source, weight, destination, inject_result, output_row, warp, lane,
                                  K, WARPS, SPLIT_K, ALIGNMENT, WIDE_SOURCE, UP_RANK, DOWN_SCALE,
                                  INJECT_IN_SCALE, INJECT_OUT_SCALE)
    elif ROWS == 1:
        _iq4_direct_fp32_rows(source, weight, destination, warp, lane, K, WARPS, SPLIT_K,
                              ALIGNMENT, WIDE_SOURCE)
    else:
        _iq4_shared_fp32_rows(source, weight, destination, warp, lane, K, ROWS, WARPS,
                              ALIGNMENT, WIDE_SOURCE, inject_result, output_row, UP_RANK,
                              DOWN_SCALE, INJECT_IN_SCALE, INJECT_OUT_SCALE)


@triton.jit
def _iq4_shared_fp32_rows(source, weight, destination, warp, lane, K: tl.constexpr,
                         ROWS: tl.constexpr, WARPS: tl.constexpr, ALIGNMENT: tl.constexpr,
                         WIDE_SOURCE: tl.constexpr, inject_result, output_row, UP_RANK: tl.constexpr,
                         DOWN_SCALE: tl.constexpr, INJECT_IN_SCALE: tl.constexpr,
                         INJECT_OUT_SCALE: tl.constexpr):
    pairs: tl.constexpr = K // 512
    row_base = warp * ROWS
    pending = _iq4_fetch_pair(weight, row_base, lane, 0, K // 256, ALIGNMENT)
    storage = tle.gpu.alloc((triton.next_power_of_2(K),), tl.float32, nv_mma_shared_layout=False)
    shared = tle.gpu.local_ptr(storage, (0,))
    _iq4_stage_fp32(source, shared, warp, lane, K, WARPS, WIDE_SOURCE)
    tl.debug_barrier()
    column = lane & 7
    half = (lane >> 3) & 1
    for row in tl.static_range(ROWS):
        row_id = row_base + row
        acc = (warp + lane).to(tl.float32) * 0.0
        for pair in tl.static_range(pairs):
            weights = pending
            if pair + 1 < pairs:
                pending = _iq4_fetch_pair(weight, row_id, lane, pair + 1, K // 256, ALIGNMENT)
            elif row + 1 < ROWS:
                pending = _iq4_fetch_pair(weight, row_id + 1, lane, 0, K // 256, ALIGNMENT)
            group_base = pair * 16 + (lane >> 3) * 4
            subtotal = tl.full((), 0.0, tl.float32)
            for g in tl.static_range(4):
                group = group_base + g
                x = _iq4_fp32_load4(shared + group * 32 + (column ^ (group & 7)) * 4, True, True)
                subtotal = _iq4_fp32_group(weights, lane, half * 4 + g, (lane & 24) + 2 * g,
                                          x, subtotal, g == 0, column)
            k128 = _iq4_fp32_fold(subtotal)
            for first_lane in tl.static_range(0, 32, 8):
                acc += _iq4_broadcast(k128, first_lane)
        _hc_down_gate_store(destination, inject_result, output_row + row_id + lane * 0, acc, lane == 0,
                            UP_RANK, DOWN_SCALE, INJECT_IN_SCALE, INJECT_OUT_SCALE)


@triton.jit
def _flagmega_iq4_k256_collapse_fp32(
    source, weight, norm, destination, start, WIDTH: tl.constexpr, HC_COUNT: tl.constexpr,
    TILE_C: tl.constexpr, WARPS: tl.constexpr, ALIGNMENT: tl.constexpr, WIDE_SOURCE: tl.constexpr,
    STREAM_SCALE: tl.constexpr,
):
    layout: tl.constexpr = tle.gpu.BlockEncoding([1, 1], [1, 32], [WARPS, 1], [1, 0])
    warp = tle.gpu.set_layout(tl.arange(0, WARPS), tle.gpu.SlicedEncoding(1, layout))[:, None]
    lane = tle.gpu.set_layout(tl.arange(0, 32), tle.gpu.SlicedEncoding(0, layout))[None, :]
    stripe = (lane >> 3) & 1
    x = _iq4_fp32_quantize4_contig(source, stripe * 4, lane, WIDE_SOURCE, True)
    columns = ()
    for group in tl.static_range(4):
        columns += (_iq4_fp32_simt_columns(x[group], lane),)
    # Each half warp computes a column. Both K128 halves fit in its
    # registers, and those activations are reused for every stream.
    for tile in tl.static_range(triton.cdiv(TILE_C, WARPS * 2)):
        local_col = tile * WARPS * 2 + warp * 2 + (lane >> 4)
        col = start + tl.where(local_col < TILE_C, local_col, 0)
        accum = tl.full((), 0., tl.float32)
        writer = ((lane & 15) == 0) & (local_col < TILE_C)
        for stream in tl.static_range(HC_COUNT):
            row = stream * WIDTH + col
            weights = _iq4_fetch_pair(weight, row, lane, 0, 1, ALIGNMENT)
            value = tl.full((), 0., tl.float32)
            for group in tl.static_range(4):
                value = _iq4_fp32_group_contig(weights, lane, stripe * 4 + group,
                                               (lane & 24) + 2 * group, columns[group], value, group == 0)
            subtotal = _iq4_fp32_fold(value, True)
            logit = subtotal + _iq4_xor(subtotal, 8)
            stream_value = tl.load(norm + row, writer, 0.)
            accum += stream_value * tl.sigmoid(logit)
        tl.store(destination + col, accum * STREAM_SCALE, writer)
