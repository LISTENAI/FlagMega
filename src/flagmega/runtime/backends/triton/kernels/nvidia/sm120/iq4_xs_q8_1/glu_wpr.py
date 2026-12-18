# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
# Triton JIT parameters and constexpr names follow the generated launch ABI.
"""SM120 warp-per-output-row IQ4_XS SwiGLU and eight-warp Q8_1 prepare."""
import triton
import triton.experimental.tle.language.gpu as gpu
import triton.language as tl

from flagmega.runtime.backends.triton.kernels.portable.q8_packets import _q8_lanes, _warp_lanes


@triton.jit
def q8_prepare_w8(X, Q, K: tl.constexpr, ROWS: tl.constexpr = 1):
    E: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [8, 1], [1, 0])
    tl.static_assert(K % 32 == 0)
    warp, lane = _warp_lanes(8, E)
    record = tl.program_id(0) * 8 + warp
    active = record < ROWS * (K // 32)
    x = tl.load(X + record * 32 + lane, active, 0).to(tl.float32)
    q, header = _q8_lanes(x)
    tl.store(Q + record * 36 + 4 + lane, q.to(tl.uint8), active)
    tl.store(Q.to(tl.pointer_type(tl.uint32)) + record * 9, header, active & (lane == 0))


@triton.jit
def _packets(word):
    # A 16-bit half contains four nibble selectors. Clear the sign-extension
    # bit in each selector before addressing either half of the IQ4_NL table.
    return tl.inline_asm_elementwise("""
{
.reg .b32 sel, idx, lo, hi, t0, t1;
and.b32 sel,$2,0x88888888;
shr.u32 sel,sel,1;
or.b32 sel,sel,0x32103210;
and.b32 idx,$2,0x7777;
prmt.b32 lo,0xbfad9881,0xf6eaddcf,idx;
prmt.b32 hi,0x26190d01,0x71594535,idx;
prmt.b32 t0,lo,hi,sel;
shr.u32 sel,sel,16;
shr.u32 idx,$2,16;
and.b32 idx,idx,0x7777;
prmt.b32 lo,0xbfad9881,0xf6eaddcf,idx;
prmt.b32 hi,0x26190d01,0x71594535,idx;
prmt.b32 t1,lo,hi,sel;
prmt.b32 $0,t0,t1,0x6420;
prmt.b32 $1,t0,t1,0x7531;
}""", constraints="=r,=r,r", args=[word], dtype=(tl.int32, tl.int32),
        is_pure=True, pack=1)


@triton.jit
def _load_weights(W, U, row, block, group, N: tl.constexpr, K: tl.constexpr,
                  WARPS: tl.constexpr, ROWS_PER_WARP: tl.constexpr, EVICT: tl.constexpr):
    weights = ()
    for r in tl.static_range(ROWS_PER_WARP):
        base = (row + r) * (K // 256 * 17) + block * 17
        active = None if N % (WARPS * ROWS_PER_WARP) == 0 else row + r < N
        other = None if N % (WARPS * ROWS_PER_WARP) == 0 else 0
        packet = base + 1 + 2 * group
        gate = (tl.load(W + base, active, other, eviction_policy=EVICT),
                tl.load(W + packet, active, other, eviction_policy=EVICT),
                tl.load(W + packet + 1, active, other, eviction_policy=EVICT))
        up = (tl.load(U + base, active, other, eviction_policy=EVICT),
              tl.load(U + packet, active, other, eviction_policy=EVICT),
              tl.load(U + packet + 1, active, other, eviction_policy=EVICT))
        weights += ((gate, up),)
    return weights


@triton.jit
def _half_scale(word):
    return word.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)


@triton.jit
def _load_q8(Q, block, group):
    base = Q + (8 * block + group) * 9
    dx = _half_scale(tl.load(base, eviction_policy="evict_last"))
    packets = ()
    for j in tl.static_range(4):
        q0 = tl.load(base + 1 + j, eviction_policy="evict_last").to(tl.int32, bitcast=True)
        q1 = tl.load(base + 5 + j, eviction_policy="evict_last").to(tl.int32, bitcast=True)
        packets += ((q0, q1),)
    return dx, packets


@triton.jit
def _dp4a(a, b, acc):
    return tl.inline_asm_elementwise(
        "dp4a.s32.s32 $0,$1,$2,$3;", constraints="=r,r,r,r",
        args=[a, b, acc], dtype=tl.int32, is_pure=True, pack=1)


@triton.jit
def _accumulate(weight, q, dx, sh_s, sh_h, acc):
    header, lo, hi = weight
    scale_lo = ((header >> 32).to(tl.uint32) >> sh_s) & 15
    scale_hi = (header.to(tl.uint32) >> sh_h) & 3
    scale = (scale_lo | (scale_hi << 4)).to(tl.int32) - 32
    words = (lo.to(tl.uint32), (lo >> 32).to(tl.uint32),
             hi.to(tl.uint32), (hi >> 32).to(tl.uint32))
    a, b = _packets(words[0])
    integer = _dp4a(a, q[0][0], 0)
    integer = _dp4a(b, q[0][1], integer)
    for j in tl.static_range(1, 4):
        a, b = _packets(words[j])
        integer = _dp4a(a, q[j][0], integer)
        integer = _dp4a(b, q[j][1], integer)
    return tl.inline_asm_elementwise(
        "{ .reg .f32 d; mul.rn.f32 d,$1,$2; fma.rn.f32 $0,d,$3,$4; }",
        constraints="=f,f,f,f,f",
        args=[_half_scale(header), dx, (integer * scale).to(tl.float32), acc],
        dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _reduce_glu(gate, up):
    return tl.inline_asm_elementwise("""
{
.reg .f32 pg, pu, vg, vu;
mov.f32 pg,$2;
mov.f32 pu,$3;
shfl.sync.bfly.b32 vg,pg,16,0x1f,0xffffffff;
shfl.sync.bfly.b32 vu,pu,16,0x1f,0xffffffff;
add.rn.f32 pg,pg,vg;
add.rn.f32 pu,pu,vu;
shfl.sync.bfly.b32 vg,pg,8,0x1f,0xffffffff;
shfl.sync.bfly.b32 vu,pu,8,0x1f,0xffffffff;
add.rn.f32 pg,pg,vg;
add.rn.f32 pu,pu,vu;
shfl.sync.bfly.b32 vg,pg,4,0x1f,0xffffffff;
shfl.sync.bfly.b32 vu,pu,4,0x1f,0xffffffff;
add.rn.f32 pg,pg,vg;
add.rn.f32 pu,pu,vu;
shfl.sync.bfly.b32 vg,pg,2,0x1f,0xffffffff;
shfl.sync.bfly.b32 vu,pu,2,0x1f,0xffffffff;
add.rn.f32 pg,pg,vg;
add.rn.f32 pu,pu,vu;
shfl.sync.bfly.b32 vg,pg,1,0x1f,0xffffffff;
shfl.sync.bfly.b32 vu,pu,1,0x1f,0xffffffff;
add.rn.f32 pg,pg,vg;
add.rn.f32 pu,pu,vu;
mov.f32 $0,pg;
mov.f32 $1,pu;
}""", constraints="=f,=f,f,f", args=[gate, up], dtype=(tl.float32, tl.float32),
        is_pure=False, pack=1)


@triton.jit
def iq4_q8_glu_wpr(Q, W, U, Y, N: tl.constexpr, K: tl.constexpr, WARPS: tl.constexpr = 4,
                   PIPELINE: tl.constexpr = True, ROWS_PER_WARP: tl.constexpr = 1,
                   WEIGHT_EVICT_FIRST: tl.constexpr = True):
    tl.static_assert(K > 0 and K % 1024 == 0)
    tl.static_assert(N * (K // 256 * 17) < 2147483648)
    E: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [WARPS, 1], [1, 0])
    EVICT: tl.constexpr = "evict_first" if WEIGHT_EVICT_FIRST else ""
    warp, lane = _warp_lanes(WARPS, E)
    row = (tl.program_id(0) * WARPS + warp) * ROWS_PER_WARP
    block = lane >> 3
    group = lane & 7
    sh_s = group << 2
    sh_h = 16 + (group << 1)
    W = W.to(tl.pointer_type(tl.uint64))
    U = U.to(tl.pointer_type(tl.uint64))
    Q = Q.to(tl.pointer_type(tl.uint32))
    zero = gpu.set_layout(tl.full((WARPS, 32), 0., tl.float32), E)
    sums = ()
    for _r in tl.static_range(ROWS_PER_WARP):
        sums += ((zero, zero),)
    if PIPELINE:
        weights = _load_weights(W, U, row, block, group, N, K, WARPS, ROWS_PER_WARP, EVICT)
    for i in tl.static_range(K // 1024):
        current = block + i * 4
        if PIPELINE:
            loaded = weights
            if i + 1 < K // 1024:
                weights = _load_weights(W, U, row, current + 4, group, N, K, WARPS, ROWS_PER_WARP, EVICT)
        else:
            loaded = _load_weights(W, U, row, current, group, N, K, WARPS, ROWS_PER_WARP, EVICT)
        dx, q = _load_q8(Q, current, group)
        next_sums = ()
        for r in tl.static_range(ROWS_PER_WARP):
            gate, up = loaded[r]
            pg, pu = sums[r]
            next_sums += ((_accumulate(gate, q, dx, sh_s, sh_h, pg),
                           _accumulate(up, q, dx, sh_s, sh_h, pu)),)
        sums = next_sums
    for r in tl.static_range(ROWS_PER_WARP):
        gate, up = _reduce_glu(sums[r][0], sums[r][1])
        value = (gate / (1.0 + tl.exp(-gate))) * up
        writer = lane == 0 if N % (WARPS * ROWS_PER_WARP) == 0 else (lane == 0) & (row + r < N)
        tl.store(Y + row + r, value, writer)


@triton.jit
def _packets_m(word, t0, t1, t2, t3):
    # A 16-bit half contains four nibble selectors. Clear the sign-extension
    # bit in each selector before addressing either half of the IQ4_NL table.
    return tl.inline_asm_elementwise("""
{
.reg .b32 sel, idx, lo, hi, even, odd;
and.b32 sel,$2,0x88888888;
shr.u32 sel,sel,1;
or.b32 sel,sel,0x32103210;
and.b32 idx,$2,0x7777;
prmt.b32 lo,$3,$4,idx;
prmt.b32 hi,$5,$6,idx;
prmt.b32 even,lo,hi,sel;
shr.u32 sel,sel,16;
shr.u32 idx,$2,16;
and.b32 idx,idx,0x7777;
prmt.b32 lo,$3,$4,idx;
prmt.b32 hi,$5,$6,idx;
prmt.b32 odd,lo,hi,sel;
prmt.b32 $0,even,odd,0x6420;
prmt.b32 $1,even,odd,0x7531;
}""", constraints="=r,=r,r,r,r,r,r", args=[word, t0, t1, t2, t3], dtype=(tl.int32, tl.int32),
        is_pure=True, pack=1)



@triton.jit
def _load_weight_pair(P, offset, active, EVICT: tl.constexpr, LD256: tl.constexpr):
    if LD256:
        return tl.inline_asm_elementwise(
            "ld.global.nc.L1::evict_first.L2::256B.v2.u32 {$0,$1},[$2];",
            constraints="=r,=r,l", args=[P + offset],
            dtype=(tl.uint32, tl.uint32), is_pure=True, pack=1)
    word = tl.load(P + offset, active, 0 if active is not None else None, eviction_policy=EVICT)
    return word.to(tl.uint32), (word >> 32).to(tl.uint32)


@triton.jit
def _load_weights_m(W, U, row, block, group, N: tl.constexpr, K: tl.constexpr,
                    TILE: tl.constexpr, RPW: tl.constexpr, EVICT: tl.constexpr, LD256: tl.constexpr):
    weights = ()
    for r in tl.static_range(RPW):
        base = (row + r) * (K // 256 * 17) + block * 17
        packet = base + 1 + 2 * group
        active = None if N % TILE == 0 else row + r < N
        gate = (_load_weight_pair(W, base, active, EVICT, LD256),
                _load_weight_pair(W, packet, active, EVICT, LD256),
                _load_weight_pair(W, packet + 1, active, EVICT, LD256))
        up = (_load_weight_pair(U, base, active, EVICT, LD256),
              _load_weight_pair(U, packet, active, EVICT, LD256),
              _load_weight_pair(U, packet + 1, active, EVICT, LD256))
        weights += ((gate, up),)
    return weights


@triton.jit
def _decode_weight_m(weight, sh_s, sh_h, t0, t1, t2, t3):
    headers, lo, hi = weight
    header, scales = headers
    scale_lo = (scales >> sh_s) & 15
    scale_hi = (header >> sh_h) & 3
    scale = (scale_lo | (scale_hi << 4)).to(tl.int32) - 32
    packets = ()
    for word in tl.static_range(4):
        raw = lo[word] if word < 2 else hi[word - 2]
        packets += (_packets_m(raw, t0, t1, t2, t3),)
    return _half_scale(header), scale, packets


@triton.jit
def _accumulate_m(weight, q, dx, acc):
    dw, scale, packets = weight
    integer = tl.full((), 0, tl.int32)
    for j in tl.static_range(4):
        integer = _dp4a(packets[j][0], q[j][0], integer)
        integer = _dp4a(packets[j][1], q[j][1], integer)
    return tl.inline_asm_elementwise(
        "{ .reg .f32 d; mul.rn.f32 d,$1,$2; fma.rn.f32 $0,d,$3,$4; }",
        constraints="=f,f,f,f,f", args=[dw, dx, (integer * scale).to(tl.float32), acc],
        dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _stage_q_m(S, Q, tid, start, slot, K: tl.constexpr, ROWS: tl.constexpr,
               WARPS: tl.constexpr, WORDS: tl.constexpr, E: tl.constexpr):
    for m in tl.static_range(ROWS):
        for chunk in range(tl.cdiv(WORDS, WARPS * 32)):
            index = chunk * WARPS * 32 + tid
            word = tl.load(Q + m * (K // 32 * 9) + start + index, index < WORDS, 0)
            ptr = gpu.set_layout(gpu.local_ptr(S, (slot + m * WORDS + index,), shape=(WARPS, 32)), E)
            tl.store(ptr, word, index < WORDS)
    tl.debug_barrier()


@triton.jit
def _load_shared_q_m(S, index, WARPS: tl.constexpr, E: tl.constexpr):
    ptr = gpu.set_layout(gpu.local_ptr(S, (index,), shape=(WARPS, 32)), E)
    dx = _half_scale(tl.load(ptr))
    packets = ()
    for j in tl.static_range(4):
        q0 = tl.load(ptr + 1 + j).to(tl.int32, bitcast=True)
        q1 = tl.load(ptr + 5 + j).to(tl.int32, bitcast=True)
        packets += ((q0, q1),)
    return dx, packets


@triton.jit
def iq4_q8_glu_wpr_m(Q, W, U, Y, N: tl.constexpr, K: tl.constexpr, ROWS: tl.constexpr,
                     WARPS: tl.constexpr, PIPELINE: tl.constexpr, ROWS_PER_WARP: tl.constexpr,
                     WEIGHT_EVICT_FIRST: tl.constexpr, USE_PTX_LD256: tl.constexpr,
                     STAGE_Q_SMEM: tl.constexpr):
    tl.static_assert(K > 0 and K % 1024 == 0)
    tl.static_assert(ROWS >= 1 and ROWS <= 6)
    tl.static_assert(N * (K // 256 * 17) < 2147483648)
    E: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [WARPS, 1], [1, 0])
    EVICT: tl.constexpr = "evict_first" if WEIGHT_EVICT_FIRST else ""
    TILE: tl.constexpr = WARPS * ROWS_PER_WARP
    LD256: tl.constexpr = USE_PTX_LD256 and N % TILE == 0
    warp, lane = _warp_lanes(WARPS, E)
    row = (tl.program_id(0) * WARPS + warp) * ROWS_PER_WARP
    block = lane >> 3
    group = lane & 7
    sh_s = group << 2
    sh_h = 16 + (group << 1)
    W = W.to(tl.pointer_type(tl.uint64))
    U = U.to(tl.pointer_type(tl.uint64))
    Q = Q.to(tl.pointer_type(tl.uint32))
    t0, t1, t2, t3 = 0xbfad9881, 0xf6eaddcf, 0x26190d01, 0x71594535
    zero = gpu.set_layout(tl.full((WARPS, 32), 0., tl.float32), E)
    sums = ()
    for _m in tl.static_range(ROWS):
        for _r in tl.static_range(ROWS_PER_WARP):
            sums += ((zero, zero),)

    if STAGE_Q_SMEM:
        tid = warp * 32 + lane
        WORDS: tl.constexpr = K // 32 * 9 if STAGE_Q_SMEM == 3 else 288
        COPIES: tl.constexpr = 2 if STAGE_Q_SMEM == 2 else 1
        S = gpu.alloc((ROWS * WORDS * COPIES,), tl.uint32, layout=None,
                      nv_mma_shared_layout=False, alignment_bytes=16)
        if STAGE_Q_SMEM == 3:
            _stage_q_m(S, Q, tid, 0, 0, K, ROWS, WARPS, WORDS, E)

    if PIPELINE:
        weights = _load_weights_m(W, U, row, block, group, N, K, TILE, ROWS_PER_WARP, EVICT, LD256)
    for i in tl.static_range(K // 1024):
        current = block + i * 4
        if PIPELINE:
            loaded = weights
            if i + 1 < K // 1024:
                weights = _load_weights_m(W, U, row, current + 4, group, N, K, TILE, ROWS_PER_WARP, EVICT, LD256)
        else:
            loaded = _load_weights_m(W, U, row, current, group, N, K, TILE, ROWS_PER_WARP, EVICT, LD256)
        if STAGE_Q_SMEM == 1 or STAGE_Q_SMEM == 2:
            slot = (i % COPIES) * ROWS * WORDS
            if STAGE_Q_SMEM == 1 and i > 0:
                tl.debug_barrier()
            _stage_q_m(S, Q, tid, i * 288, slot, K, ROWS, WARPS, WORDS, E)
        decoded = ()
        for r in tl.static_range(ROWS_PER_WARP):
            gate, up = loaded[r]
            decoded += ((_decode_weight_m(gate, sh_s, sh_h, t0, t1, t2, t3),
                         _decode_weight_m(up, sh_s, sh_h, t0, t1, t2, t3)),)
        next_sums = ()
        for m in tl.static_range(ROWS):
            if STAGE_Q_SMEM == 3:
                dx, q = _load_shared_q_m(S, m * WORDS + (i * 32 + lane) * 9, WARPS, E)
            elif STAGE_Q_SMEM:
                dx, q = _load_shared_q_m(S, slot + m * WORDS + lane * 9, WARPS, E)
            else:
                dx, q = _load_q8(Q + m * (K // 32 * 9), current, group)
            for r in tl.static_range(ROWS_PER_WARP):
                gate, up = decoded[r]
                pg, pu = sums[m * ROWS_PER_WARP + r]
                next_sums += ((_accumulate_m(gate, q, dx, pg), _accumulate_m(up, q, dx, pu)),)
        sums = next_sums

    for m in tl.static_range(ROWS):
        for r in tl.static_range(ROWS_PER_WARP):
            gate, up = _reduce_glu(sums[m * ROWS_PER_WARP + r][0], sums[m * ROWS_PER_WARP + r][1])
            value = (gate / (1.0 + tl.exp(-gate))) * up
            writer = lane == 0 if N % TILE == 0 else (lane == 0) & (row + r < N)
            tl.store(Y + m * N + row + r, value, writer)
