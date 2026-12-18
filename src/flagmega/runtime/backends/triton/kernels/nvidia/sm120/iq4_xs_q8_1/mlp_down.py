# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
# Triton JIT parameters and constexpr names follow the generated launch ABI.
"""SM120 batch-one IQ4_XS/Q8_1 down projection."""
import triton
import triton.language as tl
from triton.experimental.tle.language import gpu

# Updated by the standalone geometry sweep.
PREP_WARPS = 4
PREP_GROUPS = 1
DOWN_CONFIG = (8, 1, 1, False, 56)


@triton.jit
def _lanes(WARPS: tl.constexpr, E: tl.constexpr):
    w = gpu.set_layout(tl.broadcast_to(tl.arange(0, WARPS)[:, None], (WARPS, 32)), E)
    lane_index = gpu.set_layout(tl.broadcast_to(tl.arange(0, 32)[None, :], (WARPS, 32)), E)
    return w, lane_index


@triton.jit
def q8_prepare_mlp_down(X, Q, K: tl.constexpr, WARPS_PER_CTA: tl.constexpr,
                        GROUPS_PER_WARP: tl.constexpr, ROWS: tl.constexpr = 1,
                        PACKED_STORE: tl.constexpr = True):
    E: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [WARPS_PER_CTA, 1], [1, 0])
    w, lane_index = _lanes(WARPS_PER_CTA, E)
    for i in tl.static_range(GROUPS_PER_WARP):
        group = tl.program_id(0) * WARPS_PER_CTA * GROUPS_PER_WARP + w + i * WARPS_PER_CTA
        active = group < ROWS * (K // 32)
        x = tl.load(X + group * 32 + lane_index, active, 0).to(tl.float32)
        a = tl.abs(x)
        if ROWS > 1:
            a = tl.inline_asm_elementwise("""{
                    .reg .b32 b;
                    .reg .f32 value;
                    mov.b32 value,$1;
                    shfl.sync.bfly.b32 b,value,16,31,0xffffffff;
                    max.ftz.f32 value,value,b;
                    shfl.sync.bfly.b32 b,value,8,31,0xffffffff;
                    max.ftz.f32 value,value,b;
                    shfl.sync.bfly.b32 b,value,4,31,0xffffffff;
                    max.ftz.f32 value,value,b;
                    shfl.sync.bfly.b32 b,value,2,31,0xffffffff;
                    max.ftz.f32 value,value,b;
                    shfl.sync.bfly.b32 b,value,1,31,0xffffffff;
                    max.ftz.f32 $0,value,b;
                }""", "=f,f", [a], tl.float32, False, 1)
        else:
            for j in tl.static_range(5):
                a = tl.inline_asm_elementwise("""{
                    .reg .b32 b;
                    shfl.sync.bfly.b32 b,$1,$2,31,0xffffffff;
                    max.ftz.f32 $0,$1,b;
                }""", "=f,f,r", [a, 16 >> j], tl.float32, False, 1)
        if ROWS > 1:
            # Use exact division only for lanes where reciprocal rounding can
            # change the byte. Skip the division sequence for the whole warp
            # when every lane is clear of the half-integer boundary.
            q, d = tl.inline_asm_elementwise("""{
                .reg .f32 d, inv, v, dist;
                .reg .s32 q;
                .reg .pred near_tie, any_tie, zero;
                mul.rn.f32 d,$3,0f3c010204;
                rcp.approx.ftz.f32 inv,d;
                mul.rn.f32 v,$2,inv;
                cvt.rmi.f32.f32 dist,v;
                sub.rn.f32 dist,v,dist;
                sub.rn.f32 dist,dist,0f3f000000;
                abs.f32 dist,dist;
                setp.ltu.f32 near_tie,dist,0f38000000;
                vote.sync.any.pred any_tie,near_tie,0xffffffff;
                @!any_tie bra.uni SKIP_DIV_${:uid};
                @near_tie div.rn.f32 v,$2,d;
                SKIP_DIV_${:uid}:
                cvt.rni.s32.f32 q,v;
                max.s32 q,q,-127;
                min.s32 q,q,127;
                setp.eq.f32 zero,d,0f00000000;
                selp.s32 $0,0,q,zero;
                mov.f32 $1,d;
            }""", "=r,=f,f,f", [x, a], (tl.int32, tl.float32), False, 1)
        else:
            d = a * (1.0 / 127.0)
            inv = tl.inline_asm_elementwise("rcp.approx.ftz.f32 $0,$1;", "=f,f", [d], tl.float32, True, 1)
            v = x * inv
            # Approximate reciprocal can cross an RN-even half-integer boundary.
            # Correct these rare cases using the FP32 division reference.
            near_tie = tl.abs(v - tl.floor(v) - 0.5) < 0.00003125
            v = tl.where(near_tie, tl.div_rn(x, d), v)
            v = tl.where(a == 0, 0., v)
            q = tl.inline_asm_elementwise("cvt.rni.s32.f32 $0,$1;", "=r,f", [v], tl.int32, True, 1)
            q = tl.maximum(-127, tl.minimum(127, q))
        total = q
        if ROWS > 1:
            total = tl.inline_asm_elementwise("""{
                    .reg .b32 b;
                    .reg .s32 value;
                    mov.b32 value,$1;
                    shfl.sync.bfly.b32 b,value,16,31,0xffffffff;
                    add.s32 value,value,b;
                    shfl.sync.bfly.b32 b,value,8,31,0xffffffff;
                    add.s32 value,value,b;
                    shfl.sync.bfly.b32 b,value,4,31,0xffffffff;
                    add.s32 value,value,b;
                    shfl.sync.bfly.b32 b,value,2,31,0xffffffff;
                    add.s32 value,value,b;
                    shfl.sync.bfly.b32 b,value,1,31,0xffffffff;
                    add.s32 $0,value,b;
                }""", "=r,r", [total], tl.int32, False, 1)
        else:
            for j in tl.static_range(5):
                total = tl.inline_asm_elementwise("""{
                    .reg .b32 b;
                    shfl.sync.bfly.b32 b,$1,$2,31,0xffffffff;
                    add.s32 $0,$1,b;
                }""", "=r,r,r", [total, 16 >> j], tl.int32, False, 1)
        header = tl.inline_asm_elementwise("cvt.rn.f16x2.f32 $0,$1,$2;", "=r,f,f",
                                           [d * total.to(tl.float32), d], tl.uint32, True, 1)
        if ROWS > 1 and not PACKED_STORE:
            qp = Q.to(tl.pointer_type(tl.uint32)) + 9 * group
            tl.store(qp, header, active & (lane_index == 0))
            tl.store(Q + group * 36 + 4 + lane_index, q.to(tl.uint8), active)
        else:
            packet = tl.inline_asm_elementwise("""{
            .reg .b32 b,c,e;
            shfl.sync.bfly.b32 b,$1,1,31,0xffffffff;
            prmt.b32 c,$1,b,0x0040;
            shfl.sync.bfly.b32 e,c,2,31,0xffffffff;
            prmt.b32 $0,c,e,0x5410;
        }""", "=r,r", [q], tl.uint32, False, 1)
            qp = Q.to(tl.pointer_type(tl.uint32)) + 9 * group
            tl.store(qp, header, active & (lane_index == 0))
            tl.store(qp + 1 + lane_index // 4, packet, active & (lane_index % 4 == 0))


@triton.jit
def _load_pair(ptr, active, PTX: tl.constexpr, MASK: tl.constexpr):
    if PTX and not MASK:
        lo, hi = tl.inline_asm_elementwise(
            "ld.global.nc.L1::evict_first.L2::256B.v2.u32 {$0,$1},[$2];",
            "=r,=r,l", [ptr], (tl.uint32, tl.uint32), True, 1)
    else:
        if MASK:
            word = tl.load(ptr, active, 0, eviction_policy="evict_first")
        else:
            word = tl.load(ptr, eviction_policy="evict_first")
        lo, hi = word.to(tl.uint32), (word >> 32).to(tl.uint32)
    return lo, hi


@triton.jit
def _dot_word(word, q0, q1, acc, c0, c1, c2, c3):
    return tl.inline_asm_elementwise("""{
        .reg .b32 m0,m1,sel,lo,hi,t0,t1,a,b;
        and.b32 m0,$1,0x77777777;
        shr.u32 m1,m0,16;
        and.b32 sel,$1,0x88888888;
        shr.u32 sel,sel,1;
        or.b32 sel,sel,0x32103210;
        prmt.b32 lo,$5,$6,m0;
        prmt.b32 hi,$7,$8,m0;
        prmt.b32 t0,lo,hi,sel;
        shr.u32 sel,sel,16;
        prmt.b32 lo,$5,$6,m1;
        prmt.b32 hi,$7,$8,m1;
        prmt.b32 t1,lo,hi,sel;
        prmt.b32 a,t0,t1,0x6420;
        prmt.b32 b,t0,t1,0x7531;
        dp4a.s32.s32 a,a,$2,$4;
        dp4a.s32.s32 $0,b,$3,a;
    }""", "=r,r,r,r,r,r,r,r,r", [word,q0,q1,acc,c0,c1,c2,c3],
        tl.int32, True, 1)


@triton.jit
def _half_low(h):
    return h.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)


@triton.jit
def _group(W, Q, row, blk, g, acc, active, K: tl.constexpr,
           PTX: tl.constexpr, MASK: tl.constexpr, ROWS: tl.constexpr):
    qptr = Q.to(tl.pointer_type(tl.uint32)) + (blk * 8 + g) * 9
    if MASK:
        dx = _half_low(tl.load(qptr, active, 0, eviction_policy="evict_last"))
    else:
        dx = _half_low(tl.load(qptr, eviction_policy="evict_last"))
    q0, q1 = (), ()
    for j in tl.static_range(4):
        if MASK:
            q0 += (tl.load(qptr+1+j, active, 0, eviction_policy="evict_last"),)
            q1 += (tl.load(qptr+5+j, active, 0, eviction_policy="evict_last"),)
        else:
            q0 += (tl.load(qptr+1+j, eviction_policy="evict_last"),)
            q1 += (tl.load(qptr+5+j, eviction_policy="evict_last"),)
    result = ()
    for r in tl.static_range(ROWS):
        wp = W.to(tl.pointer_type(tl.uint64)) + (row.to(tl.int64) + r) * (K // 256 * 17) + blk * 17
        h, s = _load_pair(wp, active, PTX, MASK)
        a, b = _load_pair(wp+1+2*g, active, PTX, MASK)
        c, d = _load_pair(wp+2+2*g, active, PTX, MASK)
        scale = (((s >> (4*g)) & 15) | (((h >> (16+2*g)) & 3) << 4)).to(tl.int32)-32
        dw = _half_low(h)
        words = (a,b,c,d)
        dot = tl.full((), 0, tl.int32)
        for j in tl.static_range(4):
            dot = _dot_word(words[j], q0[j], q1[j], dot,
                            0xbfad9881, 0xf6eaddcf, 0x26190d01, 0x71594535)
        result += (tl.fma((dot*scale).to(tl.float32), dw*dx, acc[r]),)
    return result


@triton.jit
def _warp_sum(p):
    for j in tl.static_range(5):
        p = tl.inline_asm_elementwise("""{
            .reg .b32 b;
            shfl.sync.bfly.b32 b,$1,$2,31,0xffffffff;
            add.rn.f32 $0,$1,b;
        }""", "=f,f,r", [p,16>>j], tl.float32, False, 1)
    return p


@triton.jit
def iq4_xs_q8_mlp_down(Q, W, R, Y, N: tl.constexpr, K: tl.constexpr,
                       HAS_RESIDUAL: tl.constexpr, WARPS_PER_CTA: tl.constexpr,
                       ROWS_PER_WARP: tl.constexpr, UNROLL: tl.constexpr,
                       USE_PTX_LD256: tl.constexpr):
    E: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [WARPS_PER_CTA, 1], [1, 0])
    tl.static_assert(K % 1024 == 0 and N % (WARPS_PER_CTA * ROWS_PER_WARP) == 0)
    w,lane_index = _lanes(WARPS_PER_CTA, E)
    row = (tl.program_id(0)*WARPS_PER_CTA + w)*ROWS_PER_WARP
    acc = ()
    for _r in tl.static_range(ROWS_PER_WARP):
        acc += (gpu.set_layout(tl.full((WARPS_PER_CTA,32),0.,tl.float32), E),)
    for i in tl.range(0,K//1024,loop_unroll_factor=UNROLL):
        acc = _group(W,Q,row,lane_index//8+4*i,lane_index%8,acc,True,K,USE_PTX_LD256,False,ROWS_PER_WARP)
    for r in tl.static_range(ROWS_PER_WARP):
        p = _warp_sum(acc[r])
        if HAS_RESIDUAL:
            p += tl.load(R+row+r,lane_index==0,0).to(tl.float32)
        tl.store(Y+row+r,p,lane_index==0)


@triton.jit
def iq4_xs_q8_mlp_down_4w(Q,W,R,Y,N:tl.constexpr,K:tl.constexpr,
                          HAS_RESIDUAL:tl.constexpr, WARPS_PER_CTA:tl.constexpr,
                          ROWS_PER_WARP:tl.constexpr, UNROLL:tl.constexpr,
                          USE_PTX_LD256:tl.constexpr):
    E: tl.constexpr = gpu.BlockEncoding([1,1],[1,32],[4,1],[1,0])
    w,lane_index = _lanes(4,E)
    row = tl.program_id(0)
    acc = (gpu.set_layout(tl.full((4,32),0.,tl.float32),E),)
    for i in tl.range(0,K//4096,loop_unroll_factor=UNROLL):
        acc = _group(W,Q,row,w*4+lane_index//8+i*16,lane_index%8,acc,True,K,USE_PTX_LD256,False,1)
    blk = w*4+lane_index//8+(K//4096)*16
    acc = _group(W,Q,row,blk,lane_index%8,acc,blk<K//256,K,False,True,1)
    p = tl.sum(tl.sum(acc[0],1),0)
    if HAS_RESIDUAL:
        p += tl.load(R+row).to(tl.float32)
    tl.store(Y+row,p)


@triton.jit
def _iq4_packets(word, c0, c1, c2, c3):
    return tl.inline_asm_elementwise("""{
        .reg .b32 idx,sel,lo,hi,first,second;
        and.b32 idx,$2,0x7777;
        and.b32 sel,$2,0x88888888;
        shr.u32 sel,sel,1;
        or.b32 sel,sel,0x32103210;
        prmt.b32 lo,$3,$4,idx;
        prmt.b32 hi,$5,$6,idx;
        prmt.b32 first,lo,hi,sel;
        shr.u32 idx,$2,16;
        and.b32 idx,idx,0x7777;
        shr.u32 sel,sel,16;
        prmt.b32 lo,$3,$4,idx;
        prmt.b32 hi,$5,$6,idx;
        prmt.b32 second,lo,hi,sel;
        prmt.b32 $0,first,second,0x6420;
        prmt.b32 $1,first,second,0x7531;
    }""", "=r,=r,r,r,r,r,r", [word, c0, c1, c2, c3],
        (tl.int32, tl.int32), True, 1)


@triton.jit
def _iq4_scale(header, scales, group):
    return (((scales >> (4 * group)) & 15) |
            (((header >> (16 + 2 * group)) & 3) << 4)).to(tl.int32) - 32


@triton.jit
def _load_iq4_word(ptr):
    return tl.inline_asm_elementwise(
        "ld.global.nc.L1::evict_first.L2::256B.u32 $0,[$1];",
        "=r,l", [ptr], tl.uint32, True, 1)


@triton.jit
def _quad_words(lo, hi, lane, t):
    # Each quad loads two IQ4 sub-blocks as four adjacent 8-byte packets.
    # Select byte words from the even/odd lanes of each pair independently.
    src = (lane & 28) | (t >> 1)
    return tl.inline_asm_elementwise("""{
        .reg .pred odd;
        .reg .b32 even_lo,even_hi,odd_lo,odd_hi,next;
        setp.ne.u32 odd,$5,0;
        or.b32 next,$4,2;
        shfl.sync.idx.b32 even_lo,$2,$4,31,0xffffffff;
        shfl.sync.idx.b32 even_hi,$3,$4,31,0xffffffff;
        shfl.sync.idx.b32 odd_lo,$2,next,31,0xffffffff;
        shfl.sync.idx.b32 odd_hi,$3,next,31,0xffffffff;
        selp.b32 $0,even_hi,even_lo,odd;
        selp.b32 $1,odd_hi,odd_lo,odd;
    }""", "=r,=r,r,r,r,r", [lo, hi, src, t & 1], (tl.uint32, tl.uint32), False, 1)


@triton.jit
def _mma_subblock(Q, w0, w1, blk, group, g, t, h0, s0, h1, s1, sums,
                  K: tl.constexpr, ROWS: tl.constexpr):
    c0, c1, c2, c3 = 0xbfad9881, 0xf6eaddcf, 0x26190d01, 0x71594535
    a0, a2 = _iq4_packets(w0, c0, c1, c2, c3)
    a1, a3 = _iq4_packets(w1, c0, c1, c2, c3)
    qp = Q + (g * (K // 32) + blk * 8 + group) * 9
    b0 = tl.load(qp + 1 + t, g < ROWS, 0, eviction_policy="evict_last")
    b1 = tl.load(qp + 5 + t, g < ROWS, 0, eviction_policy="evict_last")
    dx = _half_low(tl.load(qp, (g < ROWS) & (t == 0), 0, eviction_policy="evict_last"))
    dx0, dx1 = tl.inline_asm_elementwise("""{
        .reg .b32 first,second;
        shfl.sync.idx.b32 first,$2,$3,31,0xffffffff;
        shfl.sync.idx.b32 second,$2,$4,31,0xffffffff;
        mov.b32 $0,first;
        mov.b32 $1,second;
    }""", "=f,=f,f,r,r", [dx, 8 * t, 8 * t + 4], (tl.float32, tl.float32), False, 1)
    d0, d1, d2, d3 = tl.inline_asm_elementwise("""{
        .reg .b32 z;
        mov.b32 z,0;
        mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32
            {$0,$1,$2,$3}, {$4,$5,$6,$7}, {$8,$9}, {z,z,z,z};
    }""", "=r,=r,=r,=r,r,r,r,r,r,r", [a0, a1, a2, a3, b0, b1],
        (tl.int32, tl.int32, tl.int32, tl.int32), False, 1)
    ls0 = _iq4_scale(h0, s0, group)
    ls1 = _iq4_scale(h1, s1, group)
    return (tl.fma((d0 * ls0).to(tl.float32), dx0, sums[0]),
            tl.fma((d1 * ls0).to(tl.float32), dx1, sums[1]),
            tl.fma((d2 * ls1).to(tl.float32), dx0, sums[2]),
            tl.fma((d3 * ls1).to(tl.float32), dx1, sums[3]))


@triton.jit
def _mma_direct_subblock(Q, wp0, wp1, blk, group, g, t, h0, s0, h1, s1, sums,
                         K: tl.constexpr, ROWS: tl.constexpr):
    offset = 2 + 4 * group + t
    word0 = _load_iq4_word(wp0.to(tl.pointer_type(tl.uint32)) + offset)
    word1 = _load_iq4_word(wp1.to(tl.pointer_type(tl.uint32)) + offset)
    return _mma_subblock(Q, word0, word1, blk, group, g, t, h0, s0, h1, s1, sums, K, ROWS)


@triton.jit
def _mma_reduce(ptr, kw, tile, a0, a1, a2, a3, K_SPLIT: tl.constexpr):
    # A v4 transaction per lane uses all 32 banks exactly once per 128 B.
    stride: tl.constexpr = 128 * 4
    return tl.inline_asm_elementwise("""{
        .reg .pred writer;
        .reg .u64 addr64;
        .reg .u32 addr,slot;
        .reg .f32 r0,r1,r2,r3,v0,v1,v2,v3;
        cvta.to.shared.u64 addr64,$4;
        cvt.u32.u64 addr,addr64;
        setp.ne.u32 writer,$5,0;
        mad.lo.u32 slot,$5,$11,addr;
        sub.u32 slot,slot,$11;
        @writer st.shared.v4.f32 [slot],{$7,$8,$9,$10};
        bar.sync $6,$12;
        mov.f32 r0,$7;
        mov.f32 r1,$8;
        mov.f32 r2,$9;
        mov.f32 r3,$10;
        @writer bra DONE;
        .reg .u32 count;
        mov.u32 count,1;
        REDUCE:
        ld.shared.v4.f32 {v0,v1,v2,v3},[addr];
        add.rn.f32 r0,r0,v0;
        add.rn.f32 r1,r1,v1;
        add.rn.f32 r2,r2,v2;
        add.rn.f32 r3,r3,v3;
        add.u32 addr,addr,$11;
        add.u32 count,count,1;
        setp.lt.u32 writer,count,$13;
        @writer bra REDUCE;
        DONE:
        mov.f32 $0,r0;
        mov.f32 $1,r1;
        mov.f32 $2,r2;
        mov.f32 $3,r3;
    }""", "=f,=f,=f,=f,l,r,r,f,f,f,f,n,n,n",
        [ptr.to(tl.uint64), kw, tile, a0, a1, a2, a3, stride, K_SPLIT * 32, K_SPLIT],
        (tl.float32, tl.float32, tl.float32, tl.float32), False, 1)


@triton.jit
def _down_store(R, Y, idx, value, active, HAS_RESIDUAL: tl.constexpr):
    if HAS_RESIDUAL:
        value += tl.load(R + idx, active, 0).to(tl.float32)
    tl.store(Y + idx, value, active)


@triton.jit
def iq4_xs_q8_mlp_down_mma(Q, W, R, Y, N: tl.constexpr, K: tl.constexpr,
                           ROWS: tl.constexpr, HAS_RESIDUAL: tl.constexpr,
                           K_SPLIT: tl.constexpr, N_TILES_PER_CTA: tl.constexpr,
                           LOAD_MODE: tl.constexpr, K_ORDER: tl.constexpr,
                           UNROLL: tl.constexpr, SUBBLOCK_UNROLL: tl.constexpr = 0):
    WARPS: tl.constexpr = K_SPLIT * N_TILES_PER_CTA
    E: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [WARPS, 1], [1, 0])
    tl.static_assert(K % (256 * K_SPLIT) == 0 and N % (16 * N_TILES_PER_CTA) == 0)
    tl.static_assert((K // 256) % K_SPLIT == 0 and ROWS >= 1 and ROWS <= 6)
    w, lane = _lanes(WARPS, E)
    tile, kw = w // K_SPLIT, w % K_SPLIT
    g, t = lane // 4, lane % 4
    row = (tl.program_id(0) * N_TILES_PER_CTA + tile) * 16 + g
    W = W.to(tl.pointer_type(tl.uint64))
    Q = Q.to(tl.pointer_type(tl.uint32))
    ITERS: tl.constexpr = K // 256 // K_SPLIT
    STRIDE: tl.constexpr = K // 256 * 17
    zero = gpu.set_layout(tl.full((WARPS, 32), 0., tl.float32), E)
    acc0, acc1, acc2, acc3 = zero, zero, zero, zero
    for i in tl.range(0, ITERS, loop_unroll_factor=UNROLL):
        blk = kw + K_SPLIT * i if K_ORDER == 0 else kw * ITERS + i
        wp0 = W + row.to(tl.int64) * STRIDE + blk * 17
        wp1 = wp0 + 8 * STRIDE
        h0, s0 = _load_pair(wp0, True, True, False)
        h1, s1 = _load_pair(wp1, True, True, False)
        sums = (zero, zero, zero, zero)
        if LOAD_MODE == 0:
            if SUBBLOCK_UNROLL:
                for group in tl.range(0, 8, loop_unroll_factor=SUBBLOCK_UNROLL):
                    sums = _mma_direct_subblock(Q, wp0, wp1, blk, group, g, t, h0, s0, h1, s1, sums, K, ROWS)
            else:
                for group in tl.static_range(8):
                    sums = _mma_direct_subblock(Q, wp0, wp1, blk, group, g, t, h0, s0, h1, s1, sums, K, ROWS)
        else:
            if LOAD_MODE == 2:
                lo0, hi0 = _load_pair(wp0 + 1 + t, True, True, False)
                lo1, hi1 = _load_pair(wp1 + 1 + t, True, True, False)
            for pair in tl.static_range(4):
                if LOAD_MODE == 1:
                    lo0, hi0 = _load_pair(wp0 + 1 + 4 * pair + t, True, True, False)
                    lo1, hi1 = _load_pair(wp1 + 1 + 4 * pair + t, True, True, False)
                even0, odd0 = _quad_words(lo0, hi0, lane, t)
                even1, odd1 = _quad_words(lo1, hi1, lane, t)
                if LOAD_MODE == 2 and pair < 3:
                    lo0, hi0 = _load_pair(wp0 + 5 + 4 * pair + t, True, True, False)
                    lo1, hi1 = _load_pair(wp1 + 5 + 4 * pair + t, True, True, False)
                sums = _mma_subblock(Q, even0, even1, blk, 2 * pair, g, t, h0, s0, h1, s1, sums, K, ROWS)
                sums = _mma_subblock(Q, odd0, odd1, blk, 2 * pair + 1, g, t, h0, s0, h1, s1, sums, K, ROWS)
        dw0, dw1 = _half_low(h0), _half_low(h1)
        acc0 = tl.fma(sums[0], dw0, acc0)
        acc1 = tl.fma(sums[1], dw0, acc1)
        acc2 = tl.fma(sums[2], dw1, acc2)
        acc3 = tl.fma(sums[3], dw1, acc3)

    if K_SPLIT > 1:
        S = gpu.alloc((N_TILES_PER_CTA * (K_SPLIT - 1) * 128,), tl.float32,
                      layout=None, nv_mma_shared_layout=False, alignment_bytes=16)
        index = tile * ((K_SPLIT - 1) * 128) + lane * 4
        ptr = gpu.set_layout(gpu.local_ptr(S, (index,), shape=(WARPS, 32)), E)
        acc0, acc1, acc2, acc3 = _mma_reduce(ptr, kw, tile, acc0, acc1, acc2, acc3, K_SPLIT)

    col = 2 * t
    even = (kw == 0) & (col < ROWS)
    odd = (kw == 0) & (col + 1 < ROWS)
    idx = col * N + row
    _down_store(R, Y, idx, acc0, even, HAS_RESIDUAL)
    _down_store(R, Y, idx + N, acc1, odd, HAS_RESIDUAL)
    _down_store(R, Y, idx + 8, acc2, even, HAS_RESIDUAL)
    _down_store(R, Y, idx + N + 8, acc3, odd, HAS_RESIDUAL)


@triton.jit
def _dp4a_pair(a, b, q0, q1, acc):
    return tl.inline_asm_elementwise("""{
        .reg .s32 dot;
        dp4a.s32.s32 dot,$1,$2,$5;
        dp4a.s32.s32 $0,$3,$4,dot;
    }""", "=r,r,r,r,r,r", [a, q0, b, q1, acc], tl.int32, True, 1)


@triton.jit
def iq4_xs_q8_mlp_down_dp4a_smem(Q, W, R, Y, N: tl.constexpr, K: tl.constexpr,
                                 ROWS: tl.constexpr, HAS_RESIDUAL: tl.constexpr,
                                 WARPS: tl.constexpr, ROWS_PER_WARP: tl.constexpr):
    E: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [WARPS, 1], [1, 0])
    TILE: tl.constexpr = WARPS * ROWS_PER_WARP
    WORDS: tl.constexpr = 32 * 9
    tl.static_assert(K % 1024 == 0 and N % TILE == 0 and ROWS >= 1 and ROWS <= 6)
    w, lane = _lanes(WARPS, E)
    row = (tl.program_id(0) * WARPS + w) * ROWS_PER_WARP
    tid = w * 32 + lane
    Q = Q.to(tl.pointer_type(tl.uint32))
    W = W.to(tl.pointer_type(tl.uint64))
    S = gpu.alloc((ROWS * WORDS,), tl.uint32, layout=None,
                  nv_mma_shared_layout=False, alignment_bytes=16)
    zero = gpu.set_layout(tl.full((WARPS, 32), 0., tl.float32), E)
    accumulators = ()
    for _r in tl.static_range(ROWS_PER_WARP * ROWS):
        accumulators += (zero,)
    c0, c1, c2, c3 = 0xbfad9881, 0xf6eaddcf, 0x26190d01, 0x71594535
    for i in range(K // 1024):
        for m in tl.static_range(ROWS):
            for chunk in tl.static_range((WORDS + WARPS * 32 - 1) // (WARPS * 32)):
                index = chunk * WARPS * 32 + tid
                word = tl.load(Q + m * (K // 32 * 9) + i * WORDS + index, index < WORDS, 0)
                ptr = gpu.set_layout(gpu.local_ptr(S, (m * WORDS + index,), shape=(WARPS, 32)), E)
                tl.store(ptr, word, index < WORDS)
        tl.debug_barrier()
        blk, group = i * 4 + lane // 8, lane % 8
        next_acc = ()
        for r in tl.static_range(ROWS_PER_WARP):
            wp = W + (row.to(tl.int64) + r) * (K // 256 * 17) + blk * 17
            h, scales = _load_pair(wp, True, True, False)
            a, b = _load_pair(wp + 1 + 2 * group, True, True, False)
            c, d = _load_pair(wp + 2 + 2 * group, True, True, False)
            packets = ()
            words = (a, b, c, d)
            for j in tl.static_range(4):
                packets += (_iq4_packets(words[j], c0, c1, c2, c3),)
            dw, scale = _half_low(h), _iq4_scale(h, scales, group)
            for m in tl.static_range(ROWS):
                ptr = gpu.set_layout(gpu.local_ptr(S, (m * WORDS + lane * 9,), shape=(WARPS, 32)), E)
                dx = _half_low(tl.load(ptr))
                dot = tl.full((), 0, tl.int32)
                for j in tl.static_range(4):
                    q0, q1 = tl.load(ptr + 1 + j), tl.load(ptr + 5 + j)
                    dot = _dp4a_pair(packets[j][0], packets[j][1], q0, q1, dot)
                prev = accumulators[r * ROWS + m]
                next_acc += (tl.fma((dot * scale).to(tl.float32), dw * dx, prev),)
        accumulators = next_acc
        tl.debug_barrier()
    for r in tl.static_range(ROWS_PER_WARP):
        for m in tl.static_range(ROWS):
            value = _warp_sum(accumulators[r * ROWS + m])
            _down_store(R, Y, m * N + row + r, value, lane == 0, HAS_RESIDUAL)


@triton.jit
def _load_wpr_pair(ptr, CACHE_MODE: tl.constexpr):
    if CACHE_MODE >= 3:
        if CACHE_MODE == 4:
            LOAD: tl.constexpr = "ld.global.nc.L1::no_allocate.v2.u32"
        elif CACHE_MODE == 5:
            LOAD: tl.constexpr = "ld.global.nc.L1::no_allocate.L2::128B.v2.u32"
        else:
            LOAD: tl.constexpr = "ld.global.nc.L1::evict_first.L2::256B.v2.u32"
        return tl.inline_asm_elementwise(
            LOAD + " {$0,$1},[$2];", "=r,=r,l", [ptr], (tl.uint32, tl.uint32), True, 1)
    raw = tl.load(ptr, cache_modifier=".cg" if CACHE_MODE == 2 else "",
                  eviction_policy="evict_first" if CACHE_MODE == 1 else "")
    return raw.to(tl.uint32), (raw >> 32).to(tl.uint32)


@triton.jit
def _wpr_reduce_pair(a, b):
    return tl.inline_asm_elementwise("""{
        .reg .f32 x,y,px,py;
        mov.f32 x,$2;
        mov.f32 y,$3;
        shfl.sync.bfly.b32 px,x,16,31,0xffffffff;
        shfl.sync.bfly.b32 py,y,16,31,0xffffffff;
        add.rn.f32 x,x,px;
        add.rn.f32 y,y,py;
        shfl.sync.bfly.b32 px,x,8,31,0xffffffff;
        shfl.sync.bfly.b32 py,y,8,31,0xffffffff;
        add.rn.f32 x,x,px;
        add.rn.f32 y,y,py;
        shfl.sync.bfly.b32 px,x,4,31,0xffffffff;
        shfl.sync.bfly.b32 py,y,4,31,0xffffffff;
        add.rn.f32 x,x,px;
        add.rn.f32 y,y,py;
        shfl.sync.bfly.b32 px,x,2,31,0xffffffff;
        shfl.sync.bfly.b32 py,y,2,31,0xffffffff;
        add.rn.f32 x,x,px;
        add.rn.f32 y,y,py;
        shfl.sync.bfly.b32 px,x,1,31,0xffffffff;
        shfl.sync.bfly.b32 py,y,1,31,0xffffffff;
        add.rn.f32 $0,x,px;
        add.rn.f32 $1,y,py;
    }""", "=f,=f,f,f", [a, b], (tl.float32, tl.float32), False, 1)


@triton.jit
def _load_wpr_weights(W, base, group, STRIDE: tl.constexpr,
                      ROWS_PER_WARP: tl.constexpr, CACHE_MODE: tl.constexpr):
    loaded = ()
    for r in tl.static_range(ROWS_PER_WARP):
        wp = W + base + r * STRIDE
        codes = wp + 1 + 2 * group
        loaded += ((_load_wpr_pair(wp, CACHE_MODE),
                    _load_wpr_pair(codes, CACHE_MODE),
                    _load_wpr_pair(codes + 1, CACHE_MODE)),)
    return loaded


@triton.jit
def _wpr_down_step(W, Q, base, group, lane, step, acc, loaded,
                   K: tl.constexpr, ROWS: tl.constexpr, STRIDE: tl.constexpr,
                   ROWS_PER_WARP: tl.constexpr, CACHE_MODE: tl.constexpr,
                   EVICTION: tl.constexpr, PIPELINED: tl.constexpr, PREFETCH: tl.constexpr):
    if not PIPELINED:
        loaded = _load_wpr_weights(W, base + step * 68, group, STRIDE, ROWS_PER_WARP, CACHE_MODE)

    decoded = ()
    for r in tl.static_range(ROWS_PER_WARP):
        h, scales = loaded[r][0]
        a, b = loaded[r][1]
        c, d = loaded[r][2]
        words = (a, b, c, d)
        packets = ()
        for j in tl.static_range(4):
            packets += (_iq4_packets(words[j], 0xbfad9881, 0xf6eaddcf, 0x26190d01, 0x71594535),)
        decoded += ((_half_low(h), _iq4_scale(h, scales, group), packets),)

    loaded = _load_wpr_weights(W, base + (step + 1) * 68, group, STRIDE, ROWS_PER_WARP, CACHE_MODE) if PREFETCH else ()

    updated = ()
    for m in tl.static_range(ROWS):
        qp = Q + (m * (K // 32) + step * 32 + lane) * 9
        dx = _half_low(tl.load(qp, eviction_policy=EVICTION))
        q = ()
        for j in tl.static_range(4):
            q += ((tl.load(qp + 1 + j, eviction_policy=EVICTION),
                   tl.load(qp + 5 + j, eviction_policy=EVICTION)),)
        for r in tl.static_range(ROWS_PER_WARP):
            dw, scale, packets = decoded[r]
            dot = tl.full((), 0, tl.int32)
            for j in tl.static_range(4):
                dot = _dp4a_pair(packets[j][0], packets[j][1], q[j][0], q[j][1], dot)
            updated += (tl.fma(dw * dx, (dot * scale).to(tl.float32), acc[m * ROWS_PER_WARP + r]),)
    return updated, loaded


@triton.jit
def iq4_xs_q8_mlp_down_wpr_dp4a(Q, W, R, Y, N: tl.constexpr, K: tl.constexpr,
                                ROWS: tl.constexpr, HAS_RESIDUAL: tl.constexpr,
                                NUM_WARPS: tl.constexpr, ROWS_PER_WARP: tl.constexpr,
                                CACHE_MODE: tl.constexpr, UNROLL: tl.constexpr,
                                PIPELINED: tl.constexpr, Q_EVICT_LAST: tl.constexpr):
    tl.static_assert(K % 1024 == 0 and ROWS >= 1 and ROWS <= 6)
    tl.static_assert(ROWS_PER_WARP == 1 or ROWS_PER_WARP == 2 or ROWS_PER_WARP == 4)
    tl.static_assert(N % (NUM_WARPS * ROWS_PER_WARP) == 0)
    tl.static_assert(UNROLL == 0 or UNROLL == 1 or UNROLL == 2)
    E: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [NUM_WARPS, 1], [1, 0])
    STRIDE: tl.constexpr = K // 256 * 17
    STEPS: tl.constexpr = K // 1024
    EVICTION: tl.constexpr = "evict_last" if Q_EVICT_LAST else ""
    w, lane = _lanes(NUM_WARPS, E)
    block, group = lane >> 3, lane & 7
    row = (tl.program_id(0) * NUM_WARPS + w) * ROWS_PER_WARP
    base = row.to(tl.int64) * STRIDE + block * 17
    W = W.to(tl.pointer_type(tl.uint64))
    Q = Q.to(tl.pointer_type(tl.uint32))
    zero = gpu.set_layout(tl.full((NUM_WARPS, 32), 0., tl.float32), E)
    acc = (zero,) * (ROWS * ROWS_PER_WARP)

    loaded = ()
    if PIPELINED:
        loaded = _load_wpr_weights(W, base, group, STRIDE, ROWS_PER_WARP, CACHE_MODE)
    if UNROLL == 0:
        for step in tl.static_range(STEPS):
            acc, loaded = _wpr_down_step(
                W, Q, base, group, lane, step, acc, loaded, K, ROWS,
                STRIDE, ROWS_PER_WARP, CACHE_MODE, EVICTION, PIPELINED,
                PIPELINED and step + 1 < STEPS)
    else:
        for step in tl.range(STEPS - (1 if PIPELINED else 0), loop_unroll_factor=UNROLL):
            acc, loaded = _wpr_down_step(
                W, Q, base, group, lane, step, acc, loaded, K, ROWS,
                STRIDE, ROWS_PER_WARP, CACHE_MODE, EVICTION, PIPELINED, PIPELINED)
        if PIPELINED:
            acc, _ = _wpr_down_step(
                W, Q, base, group, lane, STEPS - 1, acc, loaded, K, ROWS,
                STRIDE, ROWS_PER_WARP, CACHE_MODE, EVICTION, True, False)

    for m in tl.static_range(ROWS):
        if ROWS_PER_WARP == 1:
            value = _warp_sum(acc[m])
        else:
            reduced = ()
            for r in tl.static_range(0, ROWS_PER_WARP, 2):
                a, b = _wpr_reduce_pair(acc[m * ROWS_PER_WARP + r],
                                        acc[m * ROWS_PER_WARP + r + 1])
                reduced += (a, b)
            value = reduced[0]
            for r in tl.static_range(1, ROWS_PER_WARP):
                value = tl.where(lane == r, reduced[r], value)
        _down_store(R, Y, m * N + row + lane, value, lane < ROWS_PER_WARP, HAS_RESIDUAL)
