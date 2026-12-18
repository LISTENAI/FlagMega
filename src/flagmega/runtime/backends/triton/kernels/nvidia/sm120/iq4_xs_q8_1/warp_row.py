# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
# Triton JIT parameters and constexpr names follow the generated launch ABI.
"""Ordinary multi-CTA IQ4_XS × Q8_1 projections with warp-local reductions."""
import triton
import triton.language as tl
from triton.experimental.tle.language import gpu


@triton.jit
def _threads(NUM_WARPS: tl.constexpr):
    E: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [NUM_WARPS, 1], [1, 0])
    return gpu.set_layout(tl.arange(0, NUM_WARPS * 32).reshape(NUM_WARPS, 32), E)


@triton.jit
def _warp_sum(x, INTEGER: tl.constexpr):
    if INTEGER:
        opcode: tl.constexpr = "add.s32"
        constraint: tl.constexpr = "r"
    else:
        opcode: tl.constexpr = "add.rn.f32"
        constraint: tl.constexpr = "f"
    return tl.inline_asm_elementwise(
        """{
        .reg .b32 v, peer;
        mov.b32 v, $1;
        shfl.sync.bfly.b32 peer,v,16,31,-1; """ + opcode + """ v,v,peer;
        shfl.sync.bfly.b32 peer,v,8,31,-1; """ + opcode + """ v,v,peer;
        shfl.sync.bfly.b32 peer,v,4,31,-1; """ + opcode + """ v,v,peer;
        shfl.sync.bfly.b32 peer,v,2,31,-1; """ + opcode + """ v,v,peer;
        shfl.sync.bfly.b32 peer,v,1,31,-1; """ + opcode + """ $0,v,peer;
        }""",
        constraints="=" + constraint + "," + constraint, args=[x],
        dtype=x.dtype, is_pure=False, pack=1)


@triton.jit
def q8_prepare_warp_row(X, Q, K: tl.constexpr, NUM_WARPS: tl.constexpr = 8,
                        ROWS: tl.constexpr = 1):
    tl.static_assert(K % 32 == 0)
    thread = _threads(NUM_WARPS)
    group = tl.program_id(0) * NUM_WARPS + thread // 32
    lane = thread % 32
    for row in tl.static_range(ROWS):
        x = tl.load(X + row * K + group * 32 + lane, group < K // 32, 0).to(tl.float32)
        d, q = tl.inline_asm_elementwise(
            """{
            .reg .f32 a, p, d, inv, v;
            .reg .b32 signed_half;
            .reg .s32 q;
            .reg .pred nonzero;
            abs.ftz.f32 a,$2;
            shfl.sync.bfly.b32 p,a,16,31,-1; max.ftz.f32 a,a,p;
            shfl.sync.bfly.b32 p,a,8,31,-1; max.ftz.f32 a,a,p;
            shfl.sync.bfly.b32 p,a,4,31,-1; max.ftz.f32 a,a,p;
            shfl.sync.bfly.b32 p,a,2,31,-1; max.ftz.f32 a,a,p;
            shfl.sync.bfly.b32 p,a,1,31,-1; max.ftz.f32 a,a,p;
            mul.rn.ftz.f32 d,a,0f3c010204;
            setp.ne.f32 nonzero,a,0f00000000;
            mov.s32 q,0;
            @nonzero rcp.approx.ftz.f32 inv,d;
            @nonzero mul.rn.ftz.f32 v,$2,inv;
            @nonzero and.b32 signed_half,v,0x80000000;
            @nonzero or.b32 signed_half,signed_half,0x3f000000;
            @nonzero add.rz.ftz.f32 v,v,signed_half;
            @nonzero cvt.rzi.ftz.s32.f32 q,v;
            max.s32 q,q,-127; min.s32 q,q,127;
            mov.f32 $0,d; mov.s32 $1,q;
            }""", constraints="=f,=r,f", args=[x], dtype=(tl.float32, tl.int32),
            is_pure=False, pack=1)
        sum_q = _warp_sum(q, True)
        header = tl.inline_asm_elementwise(
            "{ .reg .f32 s; cvt.rn.f32.s32 s,$2; mul.rn.ftz.f32 s,$1,s;"
            " cvt.rn.f16x2.f32 $0,s,$1; }",
            constraints="=r,f,r", args=[d, sum_q], dtype=tl.uint32, is_pure=True, pack=1)
        record = row * (K // 32) + group
        tl.store(Q + record * 36 + 4 + lane, q.to(tl.uint8), group < K // 32)
        tl.store(Q.to(tl.pointer_type(tl.uint32)) + record * 9, header,
                 (group < K // 32) & (lane == 0))


@triton.jit
def _load_weight(pointer, active, CACHE_MODE: tl.constexpr):
    if CACHE_MODE == 4 and active is None:
        return tl.inline_asm_elementwise(
            "ld.global.nc.L1::no_allocate.u64 $0,[$1];", "=l,l", [pointer], tl.uint64, True, 1)
    if CACHE_MODE == 1 or CACHE_MODE == 4:
        return tl.load(pointer, active, None if active is None else 0, eviction_policy="evict_first")
    if CACHE_MODE == 2:
        return tl.load(pointer, active, None if active is None else 0, cache_modifier=".cg")
    return tl.load(pointer, active, None if active is None else 0)



@triton.jit
def _weights(w, base, group, active, ROWS_PER_WARP: tl.constexpr,
             STRIDE: tl.constexpr, CACHE_MODE: tl.constexpr):
    h0 = _load_weight(w + base, active, CACHE_MODE)
    p00 = _load_weight(w + base + 1 + 2 * group, active, CACHE_MODE)
    p01 = _load_weight(w + base + 2 + 2 * group, active, CACHE_MODE)
    if ROWS_PER_WARP == 2:
        base1 = base + STRIDE
        h1 = _load_weight(w + base1, active, CACHE_MODE)
        p10 = _load_weight(w + base1 + 1 + 2 * group, active, CACHE_MODE)
        p11 = _load_weight(w + base1 + 2 + 2 * group, active, CACHE_MODE)
        return (h0, p00, p01), (h1, p10, p11)
    else:
        return (h0, p00, p01), ()


@triton.jit
def _dot_word(word, qlo, qhi, acc, t0, t1, t2, t3):
    # A 32-bit packet has eight codes. PRMT selects the nonlinear byte
    # values and separates the low/high nibble streams before the two dots.
    return tl.inline_asm_elementwise(
        """{
        .reg .b32 sel,idx,m0,m1,lo,hi,a,b;
        .reg .s32 dot;
        shr.u32 idx,$1,16;
        and.b32 sel,$1,0x88888888; shr.u32 sel,sel,1; or.b32 sel,sel,0x32103210;
        and.b32 m0,$1,0x7777;
        prmt.b32 lo,$5,$6,m0; prmt.b32 hi,$7,$8,m0;
        prmt.b32 a,lo,hi,sel;
        shr.u32 sel,sel,16;
        and.b32 m1,idx,0x7777;
        prmt.b32 lo,$5,$6,m1; prmt.b32 hi,$7,$8,m1;
        prmt.b32 b,lo,hi,sel;
        prmt.b32 lo,a,b,0x6420; prmt.b32 hi,a,b,0x7531;
        dp4a.s32.s32 dot,lo,$2,$4;
        dp4a.s32.s32 $0,hi,$3,dot;
        }""", constraints="=r,r,r,r,r,r,r,r,r",
        args=[word, qlo, qhi, acc, t0, t1, t2, t3],
        dtype=tl.int32, is_pure=True, pack=1)


@triton.jit
def _accumulate(acc, weights, dq, qlo, qhi, group, t0, t1, t2, t3):
    header, p0, p1 = weights
    words = (p0.to(tl.uint32), (p0 >> 32).to(tl.uint32),
             p1.to(tl.uint32), (p1 >> 32).to(tl.uint32))
    dot = tl.full(acc.shape, 0, tl.int32)
    for j in tl.static_range(4):
        dot = _dot_word(words[j], qlo[j], qhi[j], dot, t0, t1, t2, t3)
    return tl.inline_asm_elementwise(
        """{
        .reg .b32 h, s, low, high;
        .reg .b16 dw, dx;
        .reg .f32 wf, xf, z;
        .reg .s32 dot;
        mov.b64 {h,s},$1;
        bfe.u32 low,s,$2,4; bfe.u32 high,h,$3,2;
        shl.b32 high,high,4; or.b32 low,low,high;
        sub.s32 low,low,32; mul.lo.s32 dot,low,$4;
        cvt.u16.u32 dw,h; cvt.u16.u32 dx,$5;
        cvt.f32.f16 wf,dw; cvt.f32.f16 xf,dx;
        mul.rn.f32 wf,wf,xf;
        cvt.rn.f32.s32 z,dot;
        fma.rn.f32 $0,z,wf,$6;
        }""", constraints="=f,l,r,r,r,r,f",
        args=[header, group * 4, 16 + group * 2, dot, dq, acc],
        dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def iq4_q8_gemv_warp_row(Q, W, Y, Z, N: tl.constexpr, K: tl.constexpr,
                        MODE: tl.constexpr, OUT_FP32: tl.constexpr,
                        NUM_WARPS: tl.constexpr, ROWS_PER_WARP: tl.constexpr,
                        CACHE_MODE: tl.constexpr, PIPELINED: tl.constexpr, HEAD_DIM: tl.constexpr = 256):
    tl.static_assert(K % 1024 == 0 and N > 0)
    tl.static_assert(MODE == 0 or (MODE == 2 and N % (2 * HEAD_DIM) == 0 and not OUT_FP32))
    tl.static_assert(ROWS_PER_WARP == 1 or (ROWS_PER_WARP == 2 and N % 2 == 0))
    STRIDE: tl.constexpr = K // 256 * 17
    thread = _threads(NUM_WARPS)
    lane = thread % 32
    group = lane % 8
    row = (tl.program_id(0) * NUM_WARPS + thread // 32) * ROWS_PER_WARP
    active = row < N if N % (NUM_WARPS * ROWS_PER_WARP) else tl.full(row.shape, True, tl.int1)
    weight_mask = None if CACHE_MODE == 4 and N % (NUM_WARPS * ROWS_PER_WARP) == 0 else active
    w = W.to(tl.pointer_type(tl.uint64))
    q = Q.to(tl.pointer_type(tl.uint32))
    base = row.to(tl.int64) * STRIDE + lane // 8 * 17
    qb = lane * 9
    t0, t1, t2, t3 = 0xbfad9881, 0xf6eaddcf, 0x26190d01, 0x71594535
    acc0 = tl.full(row.shape, 0., tl.float32)
    acc1 = tl.full(row.shape, 0., tl.float32)
    if PIPELINED:
        weights0, weights1 = _weights(w, base, group, weight_mask, ROWS_PER_WARP, STRIDE, CACHE_MODE)
    for step in tl.static_range(K // 1024):
        if PIPELINED:
            current0, current1 = weights0, weights1
            if step + 1 < K // 1024:
                weights0, weights1 = _weights(w, base + 68, group, weight_mask, ROWS_PER_WARP, STRIDE, CACHE_MODE)
        else:
            current0, current1 = _weights(w, base, group, weight_mask, ROWS_PER_WARP, STRIDE, CACHE_MODE)
        dq = tl.load(q + qb)
        qlo = (tl.load(q + qb + 1), tl.load(q + qb + 2), tl.load(q + qb + 3), tl.load(q + qb + 4))
        qhi = (tl.load(q + qb + 5), tl.load(q + qb + 6), tl.load(q + qb + 7), tl.load(q + qb + 8))
        acc0 = _accumulate(acc0, current0, dq, qlo, qhi, group, t0, t1, t2, t3)
        if ROWS_PER_WARP == 2:
            acc1 = _accumulate(acc1, current1, dq, qlo, qhi, group, t0, t1, t2, t3)
        base += 68
        qb += 288
    acc0 = _warp_sum(acc0, False)
    if ROWS_PER_WARP == 2:
        acc1 = _warp_sum(acc1, False)
    if MODE == 2:
        dest = tl.where(row % (2 * HEAD_DIM) < HEAD_DIM, Y, Z)
        index = row // (2 * HEAD_DIM) * HEAD_DIM + row % HEAD_DIM
    else:
        dest, index = Y, row
    store = active & (lane == 0)
    if ROWS_PER_WARP == 2 and not OUT_FP32:
        packed = tl.inline_asm_elementwise(
            "cvt.rn.bf16x2.f32 $0,$2,$1;", constraints="=r,f,f", args=[acc0, acc1],
            dtype=tl.uint32, is_pure=True, pack=1)
        tl.store(dest.to(tl.pointer_type(tl.uint32)) + index // 2, packed, store)
    else:
        tl.store(dest + index, acc0, store)
        if ROWS_PER_WARP == 2:
            tl.store(dest + index + 1, acc1, store)


from flagmega.runtime.backends.triton.kernels.nvidia.sm120.iq4_xs_q8_1.glu_wpr import (
    _decode_weight_m,
    _half_scale,
    _load_weight_pair,
    _q8_lanes,
    _reduce_glu,
    _warp_lanes,
)
from flagmega.runtime.backends.triton.kernels.nvidia.sm120.iq4_xs_q8_1.mlp_down import (
    _load_iq4_word,
    _mma_subblock,
    _quad_words,
)


@triton.jit
def q8_prepare_warp_row_m(X, Q, K: tl.constexpr, NUM_WARPS: tl.constexpr,
                         ROWS: tl.constexpr, PACKED_STORE: tl.constexpr = True):
    tl.static_assert(K % 32 == 0)
    E: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [NUM_WARPS, 1], [1, 0])
    warp, lane = _warp_lanes(NUM_WARPS, E)
    record = tl.program_id(0) * NUM_WARPS + warp
    active = record < ROWS * (K // 32)
    x = tl.load(X + record * 32 + lane, active, 0).to(tl.float32)
    q, header = _q8_lanes(x)
    ptr = Q.to(tl.pointer_type(tl.uint32)) + record * 9
    if PACKED_STORE:
        packed = tl.inline_asm_elementwise(
            """{
            .reg .b32 b,c,e;
            shfl.sync.bfly.b32 b,$1,1,31,0xffffffff;
            prmt.b32 c,$1,b,0x0040;
            shfl.sync.bfly.b32 e,c,2,31,0xffffffff;
            prmt.b32 $0,c,e,0x5410;
            }""", "=r,r", [q], tl.uint32, False, 1)
        tl.store(ptr + 1 + lane // 4, packed, active & (lane % 4 == 0))
    else:
        tl.store(Q + record * 36 + 4 + lane, q.to(tl.uint8), active)
    tl.store(ptr, header, active & (lane == 0))


@triton.jit
def _load_streaming_weight(pointer, active, CACHE_MODE: tl.constexpr):
    CACHE: tl.constexpr = ".cg" if CACHE_MODE == 2 else ""
    EVICTION: tl.constexpr = "evict_first" if CACHE_MODE == 1 else ""
    return tl.load(pointer, active, None if active is None else 0,
                   cache_modifier=CACHE, eviction_policy=EVICTION)


@triton.jit
def _load_weight64(pointer, active, CACHE_MODE: tl.constexpr):
    if CACHE_MODE == 3:
        return _load_weight_pair(pointer, 0, active, "", True)
    elif CACHE_MODE == 4 and active is None:
        return tl.inline_asm_elementwise(
            "ld.global.nc.L1::no_allocate.v2.u32 {$0,$1},[$2];", "=r,=r,l", [pointer],
            (tl.uint32, tl.uint32), True, 1)
    else:
        raw = _load_streaming_weight(pointer, active, 1 if CACHE_MODE == 4 else CACHE_MODE)
        return raw.to(tl.uint32), (raw >> 32).to(tl.uint32)


@triton.jit
def _load_warp_weights(w, base, group, active, STRIDE: tl.constexpr,
                       ROWS_PER_WARP: tl.constexpr, CACHE_MODE: tl.constexpr):
    weights = ()
    for r in tl.static_range(ROWS_PER_WARP):
        b = base + r * STRIDE
        p = b + 1 + group * 2
        weights += ((_load_weight64(w + b, active, CACHE_MODE),
                     _load_weight64(w + p, active, CACHE_MODE),
                     _load_weight64(w + p + 1, active, CACHE_MODE)),)
    return weights


@triton.jit
def _load_q8_row(q, EVICTION: tl.constexpr):
    dx = _half_scale(tl.load(q, eviction_policy=EVICTION))
    packets = ()
    for j in tl.static_range(4):
        packets += ((tl.load(q + 1 + j, eviction_policy=EVICTION),
                     tl.load(q + 5 + j, eviction_policy=EVICTION)),)
    return dx, packets


@triton.jit
def _projection_destination(Y, Z, row, N: tl.constexpr, MODE: tl.constexpr, HEAD_DIM: tl.constexpr):
    if MODE == 2:
        return (
            tl.where(row % (2 * HEAD_DIM) < HEAD_DIM, Y, Z),
            row // (2 * HEAD_DIM) * HEAD_DIM + row % HEAD_DIM,
            N // 2,
        )
    else:
        return Y, row, N


@triton.jit
def _dot_pair_m(a, b, q0, q1, dot):
    return tl.inline_asm_elementwise(
        """{
        .reg .s32 temp;
        dp4a.s32.s32 temp,$1,$3,$5;
        dp4a.s32.s32 $0,$2,$4,temp;
        }""", "=r,r,r,r,r,r", [a, b, q0, q1, dot], tl.int32, True, 1)


@triton.jit
def _warp_row_step(w, q, base, group, lane, active, step, sums, loaded,
                   K: tl.constexpr, ROWS: tl.constexpr, STRIDE: tl.constexpr,
                   ROWS_PER_WARP: tl.constexpr, CACHE_MODE: tl.constexpr,
                   EVICTION: tl.constexpr, PIPELINED: tl.constexpr, PREFETCH: tl.constexpr):
    if PIPELINED:
        current = loaded
    else:
        current = _load_warp_weights(w, base + step * 68, group, active,
                                     STRIDE, ROWS_PER_WARP, CACHE_MODE)
    decoded = ()
    for r in tl.static_range(ROWS_PER_WARP):
        decoded += (_decode_weight_m(current[r], group * 4, 16 + group * 2,
                                     0xbfad9881, 0xf6eaddcf, 0x26190d01, 0x71594535),)
    if PREFETCH:
        loaded = _load_warp_weights(w, base + (step + 1) * 68, group, active,
                                    STRIDE, ROWS_PER_WARP, CACHE_MODE)
    updated = ()
    for m in tl.static_range(ROWS):
        dx, packets = _load_q8_row(q + (m * (K // 32) + step * 32 + lane) * 9, EVICTION)
        for r in tl.static_range(ROWS_PER_WARP):
            dw, scale, weights = decoded[r]
            dot = tl.full((), 0, tl.int32)
            for j in tl.static_range(4):
                dot = _dot_pair_m(weights[j][0], weights[j][1], packets[j][0], packets[j][1], dot)
            updated += (tl.fma(dw * dx, (dot * scale).to(tl.float32), sums[m * ROWS_PER_WARP + r]),)
    return updated, loaded


@triton.jit
def _store_warp_row(ptr, value, active, STREAM_STORE: tl.constexpr):
    tl.store(ptr, value, active, cache_modifier=".cs" if STREAM_STORE else "")


@triton.jit
def _pack_bf16(a, b):
    return tl.inline_asm_elementwise(
        "cvt.rn.bf16x2.f32 $0,$2,$1;", "=r,f,f", [a, b], tl.uint32, True, 1)


@triton.jit
def iq4_q8_gemm_warp_row(Q, W, Y, Z, N: tl.constexpr, K: tl.constexpr,
                        ROWS: tl.constexpr, MODE: tl.constexpr, OUT_FP32: tl.constexpr,
                        NUM_WARPS: tl.constexpr, ROWS_PER_WARP: tl.constexpr,
                        CACHE_MODE: tl.constexpr, PIPELINED: tl.constexpr,
                        Q_EVICT_LAST: tl.constexpr, UNROLL: tl.constexpr = 0,
                        STREAM_STORE: tl.constexpr = False, HEAD_DIM: tl.constexpr = 256):
    tl.static_assert(K % 1024 == 0 and ROWS >= 1 and ROWS <= 6)
    tl.static_assert(MODE == 0 or (MODE == 2 and N % (2 * HEAD_DIM) == 0 and not OUT_FP32))
    tl.static_assert(ROWS_PER_WARP == 1 or ROWS_PER_WARP == 2 or ROWS_PER_WARP == 4)
    tl.static_assert(N % ROWS_PER_WARP == 0)
    tl.static_assert(UNROLL == 0 or UNROLL == 1)
    E: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [NUM_WARPS, 1], [1, 0])
    TILE: tl.constexpr = NUM_WARPS * ROWS_PER_WARP
    STRIDE: tl.constexpr = K // 256 * 17
    EVICTION: tl.constexpr = "evict_last" if Q_EVICT_LAST else ""
    EFFECTIVE_CACHE: tl.constexpr = 1 if CACHE_MODE == 3 and N % TILE else CACHE_MODE

    warp, lane = _warp_lanes(NUM_WARPS, E)
    row = (tl.program_id(0) * NUM_WARPS + warp) * ROWS_PER_WARP
    active = None if N % TILE == 0 else row < N
    block, group = lane >> 3, lane & 7
    w, q = W.to(tl.pointer_type(tl.uint64)), Q.to(tl.pointer_type(tl.uint32))
    base = row.to(tl.int64) * STRIDE + block * 17
    zero = gpu.set_layout(tl.full((NUM_WARPS, 32), 0., tl.float32), E)
    sums = (zero,) * (ROWS * ROWS_PER_WARP)

    STEPS: tl.constexpr = K // 1024
    loaded = ()
    if PIPELINED:
        loaded = _load_warp_weights(w, base, group, active, STRIDE, ROWS_PER_WARP, EFFECTIVE_CACHE)
    if UNROLL:
        for step in tl.static_range(STEPS):
            sums, loaded = _warp_row_step(
                w, q, base, group, lane, active, step, sums, loaded, K, ROWS, STRIDE,
                ROWS_PER_WARP, EFFECTIVE_CACHE, EVICTION, PIPELINED, PIPELINED and step + 1 < STEPS)
    else:
        for step in tl.range(STEPS - (1 if PIPELINED else 0), loop_unroll_factor=1):
            sums, loaded = _warp_row_step(
                w, q, base, group, lane, active, step, sums, loaded, K, ROWS, STRIDE,
                ROWS_PER_WARP, EFFECTIVE_CACHE, EVICTION, PIPELINED, PIPELINED)
        if PIPELINED:
            sums, _ = _warp_row_step(
                w, q, base, group, lane, active, STEPS - 1, sums, loaded, K, ROWS, STRIDE,
                ROWS_PER_WARP, EFFECTIVE_CACHE, EVICTION, True, False)

    dest, index, stride = _projection_destination(Y, Z, row, N, MODE, HEAD_DIM)
    valid = lane >= 0 if active is None else active
    for m in tl.static_range(ROWS):
        offset = m * stride + index
        if ROWS_PER_WARP == 1:
            _store_warp_row(dest + offset, _warp_sum(sums[m], False), valid & (lane == 0), STREAM_STORE)
        else:
            reduced = ()
            for r in tl.static_range(0, ROWS_PER_WARP, 2):
                a, b = _reduce_glu(sums[m * ROWS_PER_WARP + r], sums[m * ROWS_PER_WARP + r + 1])
                reduced += (a, b)
            if OUT_FP32:
                value = reduced[0]
                for r in tl.static_range(1, ROWS_PER_WARP):
                    value = tl.where(lane == r, reduced[r], value)
                _store_warp_row(dest + offset + lane, value, valid & (lane < ROWS_PER_WARP), STREAM_STORE)
            else:
                packed = _pack_bf16(reduced[0], reduced[1])
                if ROWS_PER_WARP == 4:
                    packed = tl.where(lane == 1, _pack_bf16(reduced[2], reduced[3]), packed)
                ptr = dest.to(tl.pointer_type(tl.uint32)) + offset // 2 + lane
                _store_warp_row(ptr, packed, valid & (lane < ROWS_PER_WARP // 2), STREAM_STORE)


@triton.jit
def _mma_word(ptr, CACHE_MODE: tl.constexpr):
    if CACHE_MODE == 3:
        return _load_iq4_word(ptr)
    elif CACHE_MODE == 4:
        return tl.inline_asm_elementwise(
            "ld.global.nc.L1::no_allocate.u32 $0,[$1];", "=r,l", [ptr], tl.uint32, True, 1)
    else:
        return _load_streaming_weight(ptr, None, CACHE_MODE)


@triton.jit
def _reduce_mma_splits(acc, tile, split, lane, E: tl.constexpr,
                       NUM_WARPS: tl.constexpr, K_SPLIT: tl.constexpr):
    # Each warp's vector transaction uses every bank once per 128-byte sector.
    S = gpu.alloc((NUM_WARPS // K_SPLIT * (K_SPLIT - 1) * 128,), tl.float32,
                  layout=None, nv_mma_shared_layout=False, alignment_bytes=16)
    base = tile * ((K_SPLIT - 1) * 128) + lane * 4
    index = base + (tl.maximum(split, 1) - 1) * 128
    ptr = gpu.set_layout(gpu.local_ptr(S, (index,), shape=(NUM_WARPS, 32)), E)
    tl.inline_asm_elementwise(
        """{
        .reg .u64 addr;
        .reg .pred writer;
        setp.ne.u32 writer,$2,0;
        cvta.to.shared.u64 addr,$1;
        @writer st.shared.v4.f32 [addr],{$3,$4,$5,$6};
        mov.u32 $0,0;
        }""", "=r,l,r,f,f,f,f", [ptr.to(tl.uint64), split, acc[0], acc[1], acc[2], acc[3]], tl.int32, False, 1)
    tl.debug_barrier()
    a, b, c, d = acc
    for peer in tl.static_range(K_SPLIT - 1):
        index = base + peer * 128
        ptr = gpu.set_layout(gpu.local_ptr(S, (index,), shape=(NUM_WARPS, 32)), E)
        p0, p1, p2, p3 = tl.inline_asm_elementwise(
            """{
            .reg .u64 addr;
            .reg .pred reader;
            setp.eq.u32 reader,$5,0;
            cvta.to.shared.u64 addr,$4;
            mov.b32 $0,0; mov.b32 $1,0; mov.b32 $2,0; mov.b32 $3,0;
            @reader ld.shared.v4.f32 {$0,$1,$2,$3},[addr];
            }""", "=f,=f,=f,=f,l,r", [ptr.to(tl.uint64), split],
            (tl.float32, tl.float32, tl.float32, tl.float32), False, 1)
        a, b, c, d = a + p0, b + p1, c + p2, d + p3
    return a, b, c, d


@triton.jit
def iq4_q8_gemm_mma(Q, W, Y, Z, N: tl.constexpr, K: tl.constexpr,
                   ROWS: tl.constexpr, MODE: tl.constexpr, OUT_FP32: tl.constexpr,
                   NUM_WARPS: tl.constexpr, K_SPLIT: tl.constexpr, LOAD_MODE: tl.constexpr,
                   CACHE_MODE: tl.constexpr, K_ORDER: tl.constexpr = 0,
                   HEAD_DIM: tl.constexpr = 256):
    tl.static_assert(K % (256 * K_SPLIT) == 0 and ROWS >= 1 and ROWS <= 6)
    tl.static_assert(NUM_WARPS % K_SPLIT == 0 and N % (16 * (NUM_WARPS // K_SPLIT)) == 0)
    tl.static_assert(MODE == 0 or (MODE == 2 and N % (2 * HEAD_DIM) == 0 and not OUT_FP32))
    E: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [NUM_WARPS, 1], [1, 0])
    N_WARPS: tl.constexpr = NUM_WARPS // K_SPLIT
    STEPS: tl.constexpr = K // (256 * K_SPLIT)
    STRIDE: tl.constexpr = K // 256 * 17
    warp, lane = _warp_lanes(NUM_WARPS, E)
    tile, split = warp // K_SPLIT, warp % K_SPLIT
    g, t = lane >> 2, lane & 3
    row0 = (tl.program_id(0) * N_WARPS + tile) * 16
    w, q = W.to(tl.pointer_type(tl.uint64)), Q.to(tl.pointer_type(tl.uint32))
    zero = gpu.set_layout(tl.full((NUM_WARPS, 32), 0., tl.float32), E)
    acc0, acc1, acc2, acc3 = zero, zero, zero, zero
    for step in tl.range(STEPS, loop_unroll_factor=1):
        block = split + step * K_SPLIT if K_ORDER == 0 else split * STEPS + step
        w0 = w + (row0.to(tl.int64) + g) * STRIDE + block * 17
        w1 = w0 + 8 * STRIDE
        h0, s0 = _load_weight64(w0, None, CACHE_MODE)
        h1, s1 = _load_weight64(w1, None, CACHE_MODE)
        sums = (zero, zero, zero, zero)
        if LOAD_MODE == 0:
            for sub in tl.static_range(8):
                offset = 2 + sub * 4 + t
                a0 = _mma_word(w0.to(tl.pointer_type(tl.uint32)) + offset, CACHE_MODE)
                a1 = _mma_word(w1.to(tl.pointer_type(tl.uint32)) + offset, CACHE_MODE)
                sums = _mma_subblock(q, a0, a1, block, sub, g, t, h0, s0, h1, s1, sums, K, ROWS)
        else:
            for pair in tl.static_range(4):
                lo0, hi0 = _load_weight64(w0 + 1 + 4 * pair + t, None, CACHE_MODE)
                lo1, hi1 = _load_weight64(w1 + 1 + 4 * pair + t, None, CACHE_MODE)
                even0, odd0 = _quad_words(lo0, hi0, lane, t)
                even1, odd1 = _quad_words(lo1, hi1, lane, t)
                sums = _mma_subblock(q, even0, even1, block, 2 * pair,
                                     g, t, h0, s0, h1, s1, sums, K, ROWS)
                sums = _mma_subblock(q, odd0, odd1, block, 2 * pair + 1,
                                     g, t, h0, s0, h1, s1, sums, K, ROWS)
        dw0, dw1 = _half_scale(h0), _half_scale(h1)
        acc0 = tl.fma(sums[0], dw0, acc0)
        acc1 = tl.fma(sums[1], dw0, acc1)
        acc2 = tl.fma(sums[2], dw1, acc2)
        acc3 = tl.fma(sums[3], dw1, acc3)

    if K_SPLIT > 1:
        acc0, acc1, acc2, acc3 = _reduce_mma_splits(
            (acc0, acc1, acc2, acc3), tile, split, lane, E, NUM_WARPS, K_SPLIT)
    dest, index, stride = _projection_destination(Y, Z, row0, N, MODE, HEAD_DIM)
    index += g + 2 * t * stride
    even = (split == 0) & (2 * t < ROWS)
    odd = (split == 0) & (2 * t + 1 < ROWS)
    tl.store(dest + index, acc0, even)
    tl.store(dest + index + stride, acc1, odd)
    tl.store(dest + index + 8, acc2, even)
    tl.store(dest + index + stride + 8, acc3, odd)
