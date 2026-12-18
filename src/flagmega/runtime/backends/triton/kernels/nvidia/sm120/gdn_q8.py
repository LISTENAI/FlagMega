# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
# Triton JIT parameters and constexpr names follow the generated launch ABI.
"""Ordinary SM120 CTAs for batch-one GDN (16 Q/K heads, 48 V heads)."""

import triton
import triton.language as tl
from triton.experimental.tle.language import gpu
from triton.language.extra.cuda import libdevice

from flagmega.runtime.backends.triton.kernels.nvidia.sm120.iq4_xs_q8_1.glu_wpr import (
    _packets,
    _q8_lanes,
    _reduce_glu,
    _warp_lanes,
)


@triton.jit
def _unit_l2(value, ADD_EPS: tl.constexpr, EPS: tl.constexpr):
    ss = tl.sum(value * value, 0)
    if ADD_EPS:
        return value * tl.rsqrt(ss + EPS)
    return value / tl.maximum(tl.sqrt(ss), EPS)


@triton.jit
def _conv_weights(weight, channel, DTYPE: tl.constexpr, VECTOR_WEIGHTS: tl.constexpr):
    taps = weight + channel * 4
    if VECTOR_WEIGHTS and weight.dtype.element_ty == tl.float32:
        w0, w1, w2, w3 = tl.inline_asm_elementwise(
            "ld.global.nc.L1::no_allocate.v4.f32 {$0,$1,$2,$3}, [$4];",
            "=f,=f,=f,=f,l", [taps], (tl.float32, tl.float32, tl.float32, tl.float32), True, 1)
    else:
        w0, w1, w2, w3 = tl.load(taps), tl.load(taps + 1), tl.load(taps + 2), tl.load(taps + 3)
    w0, w1 = w0.to(DTYPE).to(tl.float32), w1.to(DTYPE).to(tl.float32)
    w2, w3 = w2.to(DTYPE).to(tl.float32), w3.to(DTYPE).to(tl.float32)
    return w0, w1, w2, w3


@triton.jit
def _history_offsets(channel, HIST_LAYOUT: tl.constexpr):
    if HIST_LAYOUT == 1:
        hist = channel // 8 * 24 + channel % 8
        step: tl.constexpr = 8
    else:
        hist = 3 * channel
        step: tl.constexpr = 1
    return hist, step


@triton.jit
def _conv_sample(h0, h1, h2, x, w0, w1, w2, w3, DTYPE: tl.constexpr,
                 ROUND_PRODUCTS: tl.constexpr, ROUND_BEFORE_ACTIVATION: tl.constexpr,
                 CURRENT_FIRST: tl.constexpr):
    if ROUND_PRODUCTS:
        p0 = (h0 * w0).to(DTYPE).to(tl.float32)
        p1 = (h1 * w1).to(DTYPE).to(tl.float32)
        p2 = (h2 * w2).to(DTYPE).to(tl.float32)
        p3 = (x * w3).to(DTYPE).to(tl.float32)
        value = p3 + p0 + p1 + p2 if CURRENT_FIRST else p0 + p1 + p2 + p3
    else:
        if CURRENT_FIRST:
            value = tl.fma(h2, w2, tl.fma(h1, w1, tl.fma(h0, w0, x * w3)))
        else:
            value = tl.fma(x, w3, tl.fma(h2, w2, tl.fma(h1, w1, h0 * w0)))
    if ROUND_BEFORE_ACTIVATION:
        value = value.to(DTYPE).to(tl.float32)
    value = (value * tl.sigmoid(value)).to(DTYPE).to(tl.float32)
    return value


@triton.jit
def _conv(history, current, weight, out, head, NW: tl.constexpr,
          HIST_LAYOUT: tl.constexpr, ROUND_PRODUCTS: tl.constexpr,
          ROUND_BEFORE_ACTIVATION: tl.constexpr, CURRENT_FIRST: tl.constexpr,
          NORMALIZE: tl.constexpr, QK_NORM_ADD: tl.constexpr,
          QK_NORM_EPS: tl.constexpr, PRESCALE_Q: tl.constexpr, ROWS: tl.constexpr = 1,
          history_out=None, VECTOR_WEIGHTS: tl.constexpr = False):
    layout: tl.constexpr = gpu.BlockEncoding([1], [32], [NW], [0])
    channel = head * 128 + gpu.set_layout(tl.arange(0, 128), layout)
    dtype: tl.constexpr = current.dtype.element_ty
    w0, w1, w2, w3 = _conv_weights(weight, channel, dtype, VECTOR_WEIGHTS)
    hist, step = _history_offsets(channel, HIST_LAYOUT)
    h0 = tl.load(history + hist).to(tl.float32)
    h1 = tl.load(history + hist + step).to(tl.float32)
    h2 = tl.load(history + hist + 2 * step).to(tl.float32)
    for m in tl.static_range(ROWS):
        x = tl.load(current + m * 10240 + channel).to(tl.float32)
        value = _conv_sample(h0, h1, h2, x, w0, w1, w2, w3, dtype,
                             ROUND_PRODUCTS, ROUND_BEFORE_ACTIVATION, CURRENT_FIRST)
        if NORMALIZE and head < 32:
            value = _unit_l2(value, QK_NORM_ADD, QK_NORM_EPS)
            if PRESCALE_Q:
                value = tl.where(head < 16, value * 0.08838834764831845, value)
        tl.store(out + m * 10240 + channel, value, eviction_policy="evict_last")
        h0, h1, h2 = h1, h2, x
    if history_out is None:
        history_out = history
    tl.store(history_out + hist, h0)
    tl.store(history_out + hist + step, h1)
    tl.store(history_out + hist + 2 * step, h2)


@triton.jit
def _conv_four_heads(history, current, weight, out, first_head,
                     HIST_LAYOUT: tl.constexpr, ROUND_PRODUCTS: tl.constexpr,
                     ROUND_BEFORE_ACTIVATION: tl.constexpr, CURRENT_FIRST: tl.constexpr,
                     QK_NORM_ADD: tl.constexpr, QK_NORM_EPS: tl.constexpr,
                     PRESCALE_Q: tl.constexpr, ROWS: tl.constexpr, history_out=None):
    layout: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [4, 1], [1, 0])
    warp, lane = _warp_lanes(4, layout)
    channel = (first_head + warp) * 128 + lane
    dtype: tl.constexpr = current.dtype.element_ty
    weights, histories = (), ()
    for chunk in tl.static_range(4):
        weights += (_conv_weights(weight, channel + chunk * 32, dtype, True),)
        hist, step = _history_offsets(channel + chunk * 32, HIST_LAYOUT)
        histories += ((tl.load(history + hist).to(tl.float32),
                       tl.load(history + hist + step).to(tl.float32),
                       tl.load(history + hist + 2 * step).to(tl.float32)),)
    for m in tl.static_range(ROWS):
        values, shifted = (), ()
        for chunk in tl.static_range(4):
            h0, h1, h2 = histories[chunk]
            w0, w1, w2, w3 = weights[chunk]
            x = tl.load(current + m * 10240 + channel + chunk * 32).to(tl.float32)
            values += (_conv_sample(h0, h1, h2, x, w0, w1, w2, w3, dtype,
                                    ROUND_PRODUCTS, ROUND_BEFORE_ACTIVATION, CURRENT_FIRST),)
            shifted += ((h1, h2, x),)
        histories = shifted
        if first_head < 32:
            # Match the XOR-16..1 lane reduction and the XOR-2 then XOR-1
            # reduction across the original four 32-channel chunks.
            s0, s2 = _reduce_glu(values[0] * values[0], values[2] * values[2])
            s1, s3 = _reduce_glu(values[1] * values[1], values[3] * values[3])
            squares = (s0 + s2) + (s1 + s3)
            for chunk in tl.static_range(4):
                if QK_NORM_ADD:
                    value = values[chunk] * tl.rsqrt(squares + QK_NORM_EPS)
                else:
                    value = values[chunk] / tl.maximum(tl.sqrt(squares), QK_NORM_EPS)
                if PRESCALE_Q:
                    value = tl.where(first_head < 16, value * 0.08838834764831845, value)
                tl.store(out + m * 10240 + channel + chunk * 32, value, eviction_policy="evict_last")
        else:
            for chunk in tl.static_range(4):
                tl.store(out + m * 10240 + channel + chunk * 32, values[chunk],
                         eviction_policy="evict_last")
    if history_out is None:
        history_out = history
    for chunk in tl.static_range(4):
        hist, step = _history_offsets(channel + chunk * 32, HIST_LAYOUT)
        h0, h1, h2 = histories[chunk]
        tl.store(history_out + hist, h0)
        tl.store(history_out + hist + step, h1)
        tl.store(history_out + hist + 2 * step, h2)


@triton.jit
def _unpack_bytes(word):
    return ((word << 24) >> 24).to(tl.float32), ((word << 16) >> 24).to(tl.float32), (
        (word << 8) >> 24).to(tl.float32), (word >> 24).to(tl.float32)


@triton.jit
def _batched_byte_dot(f, x):
    return tl.fma(f[3], x[3], tl.fma(f[2], x[2], tl.fma(f[1], x[1], f[0] * x[0])))


@triton.jit
def _load_gate_input(x, i, VECTOR: tl.constexpr):
    ptr = x + i
    if VECTOR and x.dtype.element_ty == tl.bfloat16:
        lo, hi = tl.inline_asm_elementwise(
            "ld.global.nc.L1::evict_last.v2.u32 {$0,$1}, [$2];", "=r,=r,l",
            [ptr], (tl.uint32, tl.uint32), True, 1)
        return ((lo << 16).to(tl.float32, bitcast=True),
                (lo & 0xffff0000).to(tl.float32, bitcast=True),
                (hi << 16).to(tl.float32, bitcast=True),
                (hi & 0xffff0000).to(tl.float32, bitcast=True))
    elif VECTOR and x.dtype.element_ty == tl.float32:
        return tl.inline_asm_elementwise(
            "ld.global.nc.L1::evict_last.v4.f32 {$0,$1,$2,$3}, [$4];",
            "=f,=f,=f,=f,l", [ptr], (tl.float32, tl.float32, tl.float32, tl.float32), True, 1)
    else:
        return (tl.load(ptr, eviction_policy="evict_last").to(tl.float32),
                tl.load(ptr + 1, eviction_policy="evict_last").to(tl.float32),
                tl.load(ptr + 2, eviction_policy="evict_last").to(tl.float32),
                tl.load(ptr + 3, eviction_policy="evict_last").to(tl.float32))


@triton.jit
def _dp4a(a, b, acc):
    return tl.inline_asm_elementwise(
        "dp4a.s32.s32 $0, $1, $2, $3;", "=r,r,r,r", [a, b, acc], tl.int32, True, 1)


@triton.jit
def _q8_byte(x, scale):
    q = libdevice.round(tl.div_rn(x, scale))
    return tl.clamp(q, -127., 127.).to(tl.int32) & 255


@triton.jit
def _q8_pack(x0, x1, x2, x3, scale):
    return (_q8_byte(x0, scale) | (_q8_byte(x1, scale) << 8)
            | (_q8_byte(x2, scale) << 16) | (_q8_byte(x3, scale) << 24))


@triton.jit
def _iq4_packet(weight, block, lane, VECTOR: tl.constexpr):
    ptr = weight.to(tl.pointer_type(tl.uint32)) + block
    if VECTOR:
        lo, hi = tl.inline_asm_elementwise(
            "ld.global.nc.L1::no_allocate.v2.u32 {$0,$1}, [$2];",
            "=r,=r,l", [ptr], (tl.uint32, tl.uint32), True, 1)
        word = tl.inline_asm_elementwise(
            "ld.global.nc.L1::no_allocate.u32 $0, [$1];",
            "=r,l", [ptr + 2 + lane], tl.uint32, True, 1)
    else:
        lo = tl.load(ptr, eviction_policy="evict_first")
        hi = tl.load(ptr + 1, eviction_policy="evict_first")
        word = tl.load(ptr + 2 + lane, eviction_policy="evict_first")
    group = lane // 4
    scale = (((hi >> (4 * group)) & 15) | (((lo >> (16 + 2 * group)) & 3) << 4))
    d = (lo & 65535).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    a, b = _packets(word)
    return a, b, d * (scale.to(tl.int32) - 32).to(tl.float32)


@triton.jit
def _gate_values(a, b, dt, factor, DTYPE: tl.constexpr, A_IS_LOG: tl.constexpr,
                 ROUND_PROJECTIONS: tl.constexpr, ROUND_BETA: tl.constexpr):
    if ROUND_PROJECTIONS:
        a = a.to(DTYPE).to(tl.float32)
        b = b.to(DTYPE).to(tl.float32)
    rate = tl.sigmoid(b)
    if ROUND_BETA:
        rate = rate.to(DTYPE).to(tl.float32)
    v = a + dt
    if A_IS_LOG:
        sp = tl.where(v > 20., v, libdevice.log1p(libdevice.exp(v)))
        gate_value = libdevice.exp(sp * factor)
    else:
        sp = tl.where(v > 20., v, libdevice.log1p(tl.exp(v)))
        gate_value = tl.exp(sp * factor)
    return rate, gate_value


@triton.jit
def _ab_exchange(a_sums, b_sums, warp, lane, ROWS: tl.constexpr, LAYOUT: tl.constexpr):
    # The exchange addresses only live rows. The shared layout requires a
    # power-of-two allocation even for non-power-of-two decode chunks.
    shared = gpu.alloc((triton.next_power_of_2(ROWS * 8),), tl.float32,
                       layout=None, nv_mma_shared_layout=False, alignment_bytes=16)
    # Interleave logical warps 0, 2, 1, 3 to match the original XOR-2 then XOR-1 tree.
    slot = ((warp & 1) * 2 + warp // 2) * 2
    for m in tl.static_range(ROWS):
        a, b = _reduce_glu(a_sums[m], b_sums[m])
        ptr = gpu.set_layout(gpu.local_ptr(shared, (m * 8 + slot,), shape=(4, 32)), LAYOUT)
        tl.inline_asm_elementwise(
            """{
            .reg .u64 addr; .reg .pred write;
            cvta.to.shared.u64 addr, $1;
            setp.eq.u32 write, $2, 0;
            @write st.shared.v2.f32 [addr], {$3,$4};
            mov.u32 $0, 0;
            }""", "=r,l,r,f,f", [ptr.to(tl.uint64), lane, a, b], tl.int32, False, 1)
    tl.debug_barrier()
    return shared


@triton.jit
def _read_ab_exchange(shared, lane, ROWS: tl.constexpr, NW: tl.constexpr):
    layout: tl.constexpr = gpu.BlockEncoding([1], [32], [NW], [0])
    ptr = gpu.set_layout(gpu.local_ptr(shared, (tl.minimum(lane, ROWS - 1) * 8,), shape=(32,)), layout)
    a0, b0, a1, b1, a2, b2, a3, b3 = tl.inline_asm_elementwise(
        """{
        .reg .u64 addr; .reg .pred read;
        cvta.to.shared.u64 addr, $8;
        setp.ne.u32 read, $9, 0;
        mov.b32 $0,0; mov.b32 $1,0; mov.b32 $2,0; mov.b32 $3,0;
        mov.b32 $4,0; mov.b32 $5,0; mov.b32 $6,0; mov.b32 $7,0;
        @read ld.shared.v4.f32 {$0,$1,$2,$3}, [addr];
        @read ld.shared.v4.f32 {$4,$5,$6,$7}, [addr+16];
        }""", "=f,=f,=f,=f,=f,=f,=f,=f,l,r", [ptr.to(tl.uint64), (lane < ROWS).to(tl.int32)],
        (tl.float32, tl.float32, tl.float32, tl.float32,
         tl.float32, tl.float32, tl.float32, tl.float32), False, 1)
    a = (a0 + a1) + (a2 + a3)
    b = (b0 + b1) + (b2 + b3)
    return a, b


@triton.jit
def _ab_gates(x, wa, wb, dt, decay, beta, gate, head, USE_Q8_1: tl.constexpr,
              A_IS_LOG: tl.constexpr, ROUND_PROJECTIONS: tl.constexpr,
              ROUND_BETA: tl.constexpr, ROWS: tl.constexpr = 1,
              NW: tl.constexpr = 4, OPTIMIZED: tl.constexpr = False,
              HIDDEN_K: tl.constexpr = 5120, NUM_VALUE_HEADS: tl.constexpr = 48):
    layout: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [NW, 1], [1, 0])
    vector: tl.constexpr = OPTIMIZED and not USE_Q8_1 and ROWS <= 32
    warp, lane = _warp_lanes(4, layout)
    zero = gpu.set_layout(tl.full((4, 32), 0., tl.float32), layout)
    a_sums = ()
    b_sums = ()
    for _ in tl.static_range(ROWS):
        a_sums += (zero,)
        b_sums += (zero,)
    BLOCKS: tl.constexpr = HIDDEN_K // 256
    for batch in range((BLOCKS + 3) // 4):
        block = 4 * batch + warp
        if BLOCKS % 4:
            block = tl.minimum(block, BLOCKS - 1)
        i = block * 256 + (lane // 4) * 32 + (lane % 4) * 4
        offset = (head * BLOCKS + block) * 34
        a0, a1, da = _iq4_packet(wa, offset, lane, vector)
        b0, b1, db = _iq4_packet(wb, offset, lane, vector)
        if not USE_Q8_1:
            fa0, fa1 = _unpack_bytes(a0), _unpack_bytes(a1)
            fb0, fb1 = _unpack_bytes(b0), _unpack_bytes(b1)
        for m in tl.static_range(ROWS):
            x_m = x + m * HIDDEN_K
            x_low = _load_gate_input(x_m, i, vector)
            x_high = _load_gate_input(x_m, i + 16, vector)
            if USE_Q8_1:
                x0, x1, x2, x3 = x_low
                x4, x5, x6, x7 = x_high
                m0 = tl.maximum(tl.maximum(tl.abs(x0), tl.abs(x1)), tl.maximum(tl.abs(x2), tl.abs(x3)))
                m1 = tl.maximum(tl.maximum(tl.abs(x4), tl.abs(x5)), tl.maximum(tl.abs(x6), tl.abs(x7)))
                amax = tl.maximum(m0, m1)
                for off in tl.static_range(2):
                    amax = tl.inline_asm_elementwise(
                        "{ .reg .b32 p; shfl.sync.bfly.b32 p, $1, $2, 31, -1; max.f32 $0, $1, p; }",
                        "=f,f,r", [amax, 2 >> off], tl.float32, False, 1)
                d = tl.minimum(amax * (1. / 127.), 65504.)
                scale = tl.where(d == 0., 1., d)
                q0 = _q8_pack(x0, x1, x2, x3, scale)
                q1 = _q8_pack(x4, x5, x6, x7, scale)
                dx = d.to(tl.float16).to(tl.float32)
                a_dot = _dp4a(a1, q1, _dp4a(a0, q0, 0)).to(tl.float32) * dx
                b_dot = _dp4a(b1, q1, _dp4a(b0, q0, 0)).to(tl.float32) * dx
            else:
                a_dot = _batched_byte_dot(fa0, x_low) + _batched_byte_dot(fa1, x_high)
                b_dot = _batched_byte_dot(fb0, x_low) + _batched_byte_dot(fb1, x_high)
            if BLOCKS % 4:
                valid = 4 * batch + warp < BLOCKS
                a_dot = tl.where(valid, a_dot, 0.0)
                b_dot = tl.where(valid, b_dot, 0.0)
            a_sums = a_sums[:m] + (tl.fma(a_dot, da, a_sums[m]),) + a_sums[m + 1:]
            b_sums = b_sums[:m] + (tl.fma(b_dot, db, b_sums[m]),) + b_sums[m + 1:]
    if vector:
        shared = _ab_exchange(a_sums, b_sums, warp, lane, ROWS, layout)
        # Only the first physical warp consumes the shared rows.
        tid = tl.inline_asm_elementwise("mov.u32 $0, %tid.x;", "=r", [], tl.uint32, False, 1)
        if tid < 32:
            row_layout: tl.constexpr = gpu.BlockEncoding([1], [32], [NW], [0])
            row = gpu.set_layout(tl.arange(0, 32), row_layout)
            active = row < ROWS
            a, b = _read_ab_exchange(shared, row, ROWS, NW)
            dt_h = tl.load(dt + head).to(tl.float32)
            factor = tl.load(decay + head).to(tl.float32)
            if A_IS_LOG:
                factor = -libdevice.exp(factor)
            rate, gate_value = _gate_values(a, b, dt_h, factor, x.dtype.element_ty, A_IS_LOG,
                                            ROUND_PROJECTIONS, ROUND_BETA)
            tl.store(beta + row * NUM_VALUE_HEADS + head, rate, active, eviction_policy="evict_last")
            tl.store(gate + row * NUM_VALUE_HEADS + head, gate_value, active, eviction_policy="evict_last")
    else:
        dt_h = tl.load(dt + head).to(tl.float32)
        factor = tl.load(decay + head).to(tl.float32)
        if A_IS_LOG:
            factor = -libdevice.exp(factor)
        for m in tl.static_range(ROWS):
            a = tl.sum(tl.sum(a_sums[m], 1), 0)
            b = tl.sum(tl.sum(b_sums[m], 1), 0)
            rate, gate_value = _gate_values(a, b, dt_h, factor, x.dtype.element_ty, A_IS_LOG,
                                            ROUND_PROJECTIONS, ROUND_BETA)
            tl.store(beta + m * NUM_VALUE_HEADS + head, rate, eviction_policy="evict_last")
            tl.store(gate + m * NUM_VALUE_HEADS + head, gate_value, eviction_policy="evict_last")


@triton.jit
def _gdn_prep_fused_kernel(
    history, current, weight, out, x, wa, wb, dt, decay, beta, gate,
    HIST_LAYOUT: tl.constexpr, ROUND_PRODUCTS: tl.constexpr,
    ROUND_BEFORE_ACTIVATION: tl.constexpr, CURRENT_FIRST: tl.constexpr,
    QK_NORM_ADD: tl.constexpr, QK_NORM_EPS: tl.constexpr, PRESCALE_Q: tl.constexpr,
    USE_Q8_1: tl.constexpr, A_IS_LOG: tl.constexpr, ROUND_PROJECTIONS: tl.constexpr,
    ROUND_BETA: tl.constexpr, ROWS: tl.constexpr = 1,
):
    pid = tl.program_id(0)
    if pid < 80:
        _conv(history, current, weight, out, pid, 4, HIST_LAYOUT, ROUND_PRODUCTS,
              ROUND_BEFORE_ACTIVATION, CURRENT_FIRST, True, QK_NORM_ADD, QK_NORM_EPS, PRESCALE_Q, ROWS)
    else:
        _ab_gates(x, wa, wb, dt, decay, beta, gate, pid - 80, USE_Q8_1,
                  A_IS_LOG, ROUND_PROJECTIONS, ROUND_BETA, ROWS)


@triton.jit
def _gdn_conv_l2_kernel(history, current, weight, out, HIST_LAYOUT: tl.constexpr,
                        ROUND_PRODUCTS: tl.constexpr, ROUND_BEFORE_ACTIVATION: tl.constexpr,
                        CURRENT_FIRST: tl.constexpr, QK_NORM_ADD: tl.constexpr,
                        QK_NORM_EPS: tl.constexpr, PRESCALE_Q: tl.constexpr,
                        NUM_WARPS: tl.constexpr = 4, NORMALIZE: tl.constexpr = True):
    _conv(history, current, weight, out, tl.program_id(0), NUM_WARPS, HIST_LAYOUT,
          ROUND_PRODUCTS, ROUND_BEFORE_ACTIVATION, CURRENT_FIRST, NORMALIZE,
          QK_NORM_ADD, QK_NORM_EPS, PRESCALE_Q)


@triton.jit
def _gdn_ab_gates_kernel(x, wa, wb, dt, decay, beta, gate, USE_Q8_1: tl.constexpr,
                         A_IS_LOG: tl.constexpr, ROUND_PROJECTIONS: tl.constexpr,
                         ROUND_BETA: tl.constexpr):
    _ab_gates(x, wa, wb, dt, decay, beta, gate, tl.program_id(0), USE_Q8_1,
              A_IS_LOG, ROUND_PROJECTIONS, ROUND_BETA)


@triton.jit
def _normalize_qk(qkv, normalized, head, QK_NORM_ADD: tl.constexpr,
                  QK_NORM_EPS: tl.constexpr, ROUND_QK: tl.constexpr):
    i = head * 128 + tl.arange(0, 128)
    value = tl.load(qkv + i).to(tl.float32)
    if head < 32:
        value = _unit_l2(value, QK_NORM_ADD, QK_NORM_EPS)
        if ROUND_QK:
            value = value.to(qkv.dtype.element_ty).to(tl.float32)
    tl.store(normalized + i, value, eviction_policy="evict_last")


@triton.jit
def _rms_silu(scratch, z, gamma, out, head, EPS: tl.constexpr,
              NW: tl.constexpr, SIGMOID_ONLY: tl.constexpr):
    layout: tl.constexpr = gpu.BlockEncoding([4], [32], [NW], [0])
    i = gpu.set_layout(tl.arange(0, 128), layout)
    offset = head * 128 + i
    # cg bypasses stale per-SM L1 data in the last-arrival epilogue.
    core = tl.load(scratch + offset, cache_modifier=".cg")
    value = tl.load(z + offset).to(tl.float32)
    scale = tl.load(gamma + i).to(tl.float32)
    inv = tl.rsqrt(tl.sum(core * core, 0) * (1. / 128.) + EPS)
    gate = tl.sigmoid(value)
    if not SIGMOID_ONLY:
        gate *= value
    tl.store(out + offset, core * inv * scale * gate)


@triton.jit
def _recurrent_delta_step(old, key, value, gate, beta):
    # Reduce before applying decay, as in the single-row recurrent update.
    recall = tl.sum(old * key[None, :], 1)
    delta = (value - gate * recall) * beta
    return tl.fma(gate, old, delta[:, None] * key[None, :])


@triton.jit
def _state_update(conv, beta, gate, state, head, TILE_V: tl.constexpr,
                  NUM_WARPS: tl.constexpr, PRESCALE_Q: tl.constexpr, TILED_HEADS: tl.constexpr, state_out=None,
                  NUM_KEY_HEADS: tl.constexpr = 16, NUM_VALUE_HEADS: tl.constexpr = 48,
                       KEY_DIM: tl.constexpr = 128, VALUE_DIM: tl.constexpr = 128):
    start = tl.program_id(1) * TILE_V
    q_head = head % NUM_KEY_HEADS if TILED_HEADS else head // (NUM_VALUE_HEADS // NUM_KEY_HEADS)
    layout: tl.constexpr = gpu.BlockEncoding([1, 4], [1, 32], [NUM_WARPS, 1], [1, 0])
    k = gpu.set_layout(tl.arange(0, KEY_DIM), gpu.SlicedEncoding(0, layout))
    row = gpu.set_layout(start + tl.arange(0, TILE_V), gpu.SlicedEncoding(1, layout))
    qv = tl.load(conv + q_head * KEY_DIM + k, eviction_policy="evict_last").to(tl.float32)
    kv = tl.load(conv + (q_head + NUM_KEY_HEADS) * KEY_DIM + k, eviction_policy="evict_last").to(tl.float32)
    if not PRESCALE_Q:
        qv *= (KEY_DIM ** -0.5)
    g = tl.load(gate + head)
    b = tl.load(beta + head)
    offset = (head * VALUE_DIM + row[:, None]) * KEY_DIM + k[None, :]
    old = tl.load(state + offset, eviction_policy="evict_first")
    # The reduction axis belongs to one warp. Triton lowers both sums to
    # lane-local adds and warp shuffles under this layout.
    value = tl.load(conv + 2 * NUM_KEY_HEADS * KEY_DIM + head * VALUE_DIM + row).to(tl.float32)
    new = _recurrent_delta_step(old, kv, value, g, b)
    state_out = state if state_out is None else state_out
    tl.store(state_out + offset, new, eviction_policy="evict_first")
    core = tl.sum(new * qv[None, :], 1)
    return row, core


@triton.jit
def _state_head_tile(TILE_V: tl.constexpr, HEAD_CONTIGUOUS: tl.constexpr,
                     NUM_VALUE_HEADS: tl.constexpr = 48, VALUE_DIM: tl.constexpr = 128):
    if HEAD_CONTIGUOUS:
        tiles: tl.constexpr = VALUE_DIM // TILE_V
        linear = tl.program_id(1) * NUM_VALUE_HEADS + tl.program_id(0)
        return linear // tiles, linear % tiles
    return tl.program_id(0), tl.program_id(1)


@triton.jit
def _state_prefix_step(conv, beta, gate, s, head, q_head, k, row, m,
                       NUM_KEY_HEADS: tl.constexpr = 16, NUM_VALUE_HEADS: tl.constexpr = 48,
                       KEY_DIM: tl.constexpr = 128, VALUE_DIM: tl.constexpr = 128, CONV_CHANNELS: tl.constexpr = 10240):
    conv_m = conv + m * CONV_CHANNELS
    kv = tl.load(conv_m + (q_head + NUM_KEY_HEADS) * KEY_DIM + k, eviction_policy="evict_last").to(tl.float32)
    g = tl.load(gate + m * NUM_VALUE_HEADS + head)
    b = tl.load(beta + m * NUM_VALUE_HEADS + head)
    value = tl.load(conv_m + 2 * NUM_KEY_HEADS * KEY_DIM + head * VALUE_DIM + row).to(tl.float32)
    return _recurrent_delta_step(s, kv, value, g, b)


@triton.jit
def _state_step(conv, beta, gate, scratch, s, head, q_head, k, row, m,
                dtype: tl.constexpr, PRESCALE_Q: tl.constexpr, ROUND_CORE: tl.constexpr,
                NUM_KEY_HEADS: tl.constexpr = 16, NUM_VALUE_HEADS: tl.constexpr = 48,
                       KEY_DIM: tl.constexpr = 128, VALUE_DIM: tl.constexpr = 128, CONV_CHANNELS: tl.constexpr = 10240):
    qv = tl.load(conv + m * CONV_CHANNELS + q_head * KEY_DIM + k, eviction_policy="evict_last").to(tl.float32)
    if not PRESCALE_Q:
        qv *= (KEY_DIM ** -0.5)
    s = _state_prefix_step(
        conv, beta, gate, s, head, q_head, k, row, m, NUM_KEY_HEADS, NUM_VALUE_HEADS, KEY_DIM, VALUE_DIM, CONV_CHANNELS
    )
    core = tl.sum(s * qv[None, :], 1)
    if ROUND_CORE:
        core = core.to(dtype).to(tl.float32)
    tl.store(scratch + (m * NUM_VALUE_HEADS + head) * VALUE_DIM + row, core, cache_modifier=".cg")
    return s


@triton.jit
def _state_update_rows(conv, beta, gate, state, scratch, head, v_tile, dtype: tl.constexpr,
                       TILE_V: tl.constexpr, NUM_WARPS: tl.constexpr, PRESCALE_Q: tl.constexpr,
                       TILED_HEADS: tl.constexpr, ROUND_CORE: tl.constexpr, ROWS: tl.constexpr,
                       UNROLL_M: tl.constexpr, state_out=None,
                       NUM_KEY_HEADS: tl.constexpr = 16, NUM_VALUE_HEADS: tl.constexpr = 48,
                       KEY_DIM: tl.constexpr = 128, VALUE_DIM: tl.constexpr = 128, CONV_CHANNELS: tl.constexpr = 10240):
    q_head = head % NUM_KEY_HEADS if TILED_HEADS else head // (NUM_VALUE_HEADS // NUM_KEY_HEADS)
    layout: tl.constexpr = gpu.BlockEncoding([1, 4], [1, 32], [NUM_WARPS, 1], [1, 0])
    k = gpu.set_layout(tl.arange(0, KEY_DIM), gpu.SlicedEncoding(0, layout))
    row = gpu.set_layout(v_tile * TILE_V + tl.arange(0, TILE_V), gpu.SlicedEncoding(1, layout))
    offset = (head * VALUE_DIM + row[:, None]) * KEY_DIM + k[None, :]
    s = tl.load(state + offset, eviction_policy="evict_first")
    if UNROLL_M:
        for m in tl.static_range(ROWS):
            s = _state_step(
                conv,
                beta,
                gate,
                scratch,
                s,
                head,
                q_head,
                k,
                row,
                m,
                dtype,
                PRESCALE_Q,
                ROUND_CORE,
                NUM_KEY_HEADS,
                NUM_VALUE_HEADS,
                KEY_DIM,
                VALUE_DIM,
                CONV_CHANNELS,
            )
    else:
        for m in tl.range(ROWS, loop_unroll_factor=1):
            s = _state_step(
                conv,
                beta,
                gate,
                scratch,
                s,
                head,
                q_head,
                k,
                row,
                m,
                dtype,
                PRESCALE_Q,
                ROUND_CORE,
                NUM_KEY_HEADS,
                NUM_VALUE_HEADS,
                KEY_DIM,
                VALUE_DIM,
                CONV_CHANNELS,
            )
    state_out = state if state_out is None else state_out
    tl.store(state_out + offset, s, eviction_policy="evict_first")


@triton.jit
def _commit_q_history(history, history_out, qkv, head, COUNT: tl.constexpr):
    channel = head * 128 + tl.arange(0, 128)
    hist, step = _history_offsets(channel, 1)
    for tap in tl.static_range(3):
        if COUNT + tap < 3:
            value = tl.load(history + hist + (COUNT + tap) * step)
        else:
            value = tl.load(qkv + (COUNT + tap - 3) * 10240 + channel)
        tl.store(history_out + hist + tap * step, value)


@triton.jit
def _gdn_commit_prefix_prep_kernel(
    history, history_out, traces, rdata, weight_offsets, normalized, beta, gate,
    ROWS: tl.constexpr, COUNT: tl.constexpr,
    CONV_DTYPE: tl.constexpr, DT_DTYPE: tl.constexpr, A_DTYPE: tl.constexpr,
    ROUND_PRODUCTS: tl.constexpr, ROUND_BEFORE_ACTIVATION: tl.constexpr, CURRENT_FIRST: tl.constexpr,
    QK_NORM_ADD: tl.constexpr, QK_NORM_EPS: tl.constexpr, ROUND_BETA: tl.constexpr,
):
    pid, layer = tl.program_id(0), tl.program_id(1)
    offsets = weight_offsets + layer * 5
    trace_offset = layer * ROWS * 10240
    if pid < 48:
        wa = rdata + tl.load(offsets + 1)
        wb = rdata + tl.load(offsets + 2)
        dt = (rdata + tl.load(offsets + 3)).to(tl.pointer_type(DT_DTYPE))
        decay = (rdata + tl.load(offsets + 4)).to(tl.pointer_type(A_DTYPE))
        projection_input = tl.load(traces + layer * 2 + 1).to(tl.pointer_type(tl.bfloat16))
        gate_offset = layer * ROWS * 48
        _ab_gates(projection_input, wa, wb, dt, decay,
                  beta + gate_offset, gate + gate_offset, pid, False, True, True, ROUND_BETA,
                  COUNT, OPTIMIZED=True)
    else:
        qkv = tl.load(traces + layer * 2).to(tl.pointer_type(tl.bfloat16))
        # Each layer occupies 1280 * 3 * 8 scalar BF16 elements.
        source = history + layer * 30720
        destination = history_out + layer * 30720
        head = pid - 48
        if head < 16:
            _commit_q_history(source, destination, qkv, head, COUNT)
        else:
            weight = (rdata + tl.load(offsets)).to(tl.pointer_type(CONV_DTYPE))
            _conv(source, qkv, weight, normalized + trace_offset,
                  head, 4, 1, ROUND_PRODUCTS, ROUND_BEFORE_ACTIVATION, CURRENT_FIRST, True,
                  QK_NORM_ADD, QK_NORM_EPS, True, COUNT, destination, VECTOR_WEIGHTS=True)


@triton.jit
def _gdn_commit_prefix_kernel(
    normalized, beta, gate, backup, state, ROWS: tl.constexpr, COUNT: tl.constexpr,
    TILED_HEADS: tl.constexpr, TILE_V: tl.constexpr = 16, NUM_WARPS: tl.constexpr = 4,
    CTA_ORDER: tl.constexpr = 0, BACKUP_CACHE: tl.constexpr = 0,
):
    layer = tl.program_id(2)
    if CTA_ORDER == 1:
        tile, head = tl.program_id(0), tl.program_id(1)
    elif CTA_ORDER == 2:
        index = tl.program_id(0)
        q_group, v_group = index // 3, index % 3
        head = v_group * 16 + q_group if TILED_HEADS else index
        tile = tl.program_id(1)
    else:
        head, tile = tl.program_id(0), tl.program_id(1)
    layout: tl.constexpr = gpu.BlockEncoding([1, 4], [1, 32], [NUM_WARPS, 1], [1, 0])
    k = gpu.set_layout(tl.arange(0, 128), gpu.SlicedEncoding(0, layout))
    row = gpu.set_layout(tile * TILE_V + tl.arange(0, TILE_V), gpu.SlicedEncoding(1, layout))
    offset = ((layer * 48 + head) * 128 + row[:, None]) * 128 + k[None, :]
    q_head = head % 16 if TILED_HEADS else head // 3
    conv = normalized + layer * ROWS * 10240
    if BACKUP_CACHE:
        if BACKUP_CACHE == 1:
            load: tl.constexpr = "ld.global.cs.v4.f32"
        else:
            load: tl.constexpr = "ld.global.nc.L1::no_allocate.v4.f32"
        s = tl.inline_asm_elementwise(
            load + " {$0,$1,$2,$3}, [$4];",
            "=f,=f,=f,=f,l,l,l,l", [backup + offset], tl.float32, True, 4)
    else:
        s = tl.load(backup + offset, eviction_policy="evict_first")
    for m in tl.static_range(COUNT):
        s = _state_prefix_step(conv, beta + layer * ROWS * 48, gate + layer * ROWS * 48,
                               s, head, q_head, k, row, m)
    if BACKUP_CACHE:
        tl.store(state + offset, s, cache_modifier=".cs")
    else:
        tl.store(state + offset, s, eviction_policy="evict_first")


@triton.jit
def _gdn_state_core_kernel(
    conv, beta, gate, state, scratch, done, z, gamma, out,
    TILE_V: tl.constexpr, NUM_WARPS: tl.constexpr, FUSE_EPILOGUE: tl.constexpr,
    PRESCALE_Q: tl.constexpr, EPS: tl.constexpr, TILED_HEADS: tl.constexpr = True,
    ROUND_CORE: tl.constexpr = False, SIGMOID_ONLY: tl.constexpr = False,
    ROWS: tl.constexpr = 1, UNROLL_M: tl.constexpr = False, HEAD_CONTIGUOUS: tl.constexpr = False,
):
    head, v_tile = _state_head_tile(TILE_V, HEAD_CONTIGUOUS)
    if ROWS == 1 and not HEAD_CONTIGUOUS:
        row, core = _state_update(conv, beta, gate, state, head, TILE_V, NUM_WARPS, PRESCALE_Q, TILED_HEADS)
        if ROUND_CORE:
            core = core.to(out.dtype.element_ty).to(tl.float32)
        tl.store(scratch + head * 128 + row, core, cache_modifier=".cg")
    else:
        _state_update_rows(conv, beta, gate, state, scratch, head, v_tile, out.dtype.element_ty,
                           TILE_V, NUM_WARPS, PRESCALE_Q, TILED_HEADS, ROUND_CORE, ROWS, UNROLL_M)
    if FUSE_EPILOGUE:
        # Publish all row stores before this CTA joins the per-head release
        # sequence. The last arrival acquires each earlier CTA's stores.
        tl.debug_barrier()
        old_count = tl.atomic_add(done + head, 1, sem="acq_rel", scope="gpu")
        if old_count == 128 // TILE_V - 1:
            tl.store(done + head, 0)
            if ROWS == 1:
                _rms_silu(scratch, z, gamma, out, head, EPS, NUM_WARPS, SIGMOID_ONLY)
            else:
                _rms_silu_rows(scratch, z, gamma, out, head, EPS, NUM_WARPS, SIGMOID_ONLY, ROWS, False)


@triton.jit
def _gdn_rms_silu_out_kernel(scratch, z, gamma, out, EPS: tl.constexpr,
                            SIGMOID_ONLY: tl.constexpr = False):
    _rms_silu(scratch, z, gamma, out, tl.program_id(0), EPS, 1, SIGMOID_ONLY)


@triton.jit
def _conv_general(history, current, weight, out, head, history_out,
                  CONV_CHANNELS: tl.constexpr, KEY_DIM: tl.constexpr, NUM_KEY_HEADS: tl.constexpr,
                  TAPS: tl.constexpr, ROWS: tl.constexpr, ROUND_PRODUCTS: tl.constexpr,
                  ROUND_BEFORE_ACTIVATION: tl.constexpr, CURRENT_FIRST: tl.constexpr,
                  QK_NORM_ADD: tl.constexpr, QK_NORM_EPS: tl.constexpr, PRESCALE_Q: tl.constexpr):
    channel = head * KEY_DIM + tl.arange(0, KEY_DIM)
    active = channel < CONV_CHANNELS
    dtype: tl.constexpr = current.dtype.element_ty
    hist = channel // 8 * (TAPS * 8) + channel % 8
    samples = ()
    weights = ()
    for tap in tl.static_range(TAPS):
        samples += (tl.load(history + hist + tap * 8, active, 0).to(tl.float32),)
    for tap in tl.static_range(TAPS + 1):
        weights += (tl.load(weight + channel * (TAPS + 1) + tap, active, 0).to(dtype).to(tl.float32),)
    first: tl.constexpr = TAPS if CURRENT_FIRST else 0
    for m in tl.static_range(ROWS):
        x = tl.load(current + m * CONV_CHANNELS + channel, active, 0).to(tl.float32)
        window = samples + (x,)
        value = window[first] * weights[first]
        if ROUND_PRODUCTS:
            value = value.to(dtype).to(tl.float32)
        for i in tl.static_range(TAPS):
            if CURRENT_FIRST:
                sample, factor = window[i], weights[i]
            else:
                sample, factor = window[i + 1], weights[i + 1]
            if ROUND_PRODUCTS:
                value += (sample * factor).to(dtype).to(tl.float32)
            else:
                value = tl.fma(sample, factor, value)
        if ROUND_BEFORE_ACTIVATION:
            value = value.to(dtype).to(tl.float32)
        value = (value * tl.sigmoid(value)).to(dtype).to(tl.float32)
        if head < 2 * NUM_KEY_HEADS:
            value = _unit_l2(value, QK_NORM_ADD, QK_NORM_EPS)
            if PRESCALE_Q:
                value = tl.where(head < NUM_KEY_HEADS, value * KEY_DIM ** -0.5, value)
        tl.store(out + m * CONV_CHANNELS + channel, value, active, eviction_policy="evict_last")
        samples = window[1:]
    history_out = history if history_out is None else history_out
    for tap in tl.static_range(TAPS):
        tl.store(history_out + hist + tap * 8, samples[tap], active)


@triton.jit
def _gdn_prep_fused_q8_kernel(
    history, current, weight, out, x, wa, wb, dt, decay, beta, gate, done,
    HIST_LAYOUT: tl.constexpr, ROUND_PRODUCTS: tl.constexpr,
    ROUND_BEFORE_ACTIVATION: tl.constexpr, CURRENT_FIRST: tl.constexpr,
    QK_NORM_ADD: tl.constexpr, QK_NORM_EPS: tl.constexpr, PRESCALE_Q: tl.constexpr,
    USE_Q8_1: tl.constexpr, A_IS_LOG: tl.constexpr, ROUND_PROJECTIONS: tl.constexpr,
    ROUND_BETA: tl.constexpr, ROWS: tl.constexpr = 1, history_out=None,
    PREP_NUM_WARPS: tl.constexpr = 4, CONV_HEADS_PER_CTA: tl.constexpr = 1,
    CONV_CHANNELS: tl.constexpr = 10240, HIDDEN_K: tl.constexpr = 5120,
    NUM_KEY_HEADS: tl.constexpr = 16, NUM_VALUE_HEADS: tl.constexpr = 48, KEY_DIM: tl.constexpr = 128,
    CONV_KERNEL_SIZE: tl.constexpr = 4,
):
    pid = tl.program_id(0)
    if pid < NUM_VALUE_HEADS:
        tl.store(done + pid, 0)
        _ab_gates(x, wa, wb, dt, decay, beta, gate, pid, USE_Q8_1,
                  A_IS_LOG, ROUND_PROJECTIONS, ROUND_BETA, ROWS, PREP_NUM_WARPS, True, HIDDEN_K, NUM_VALUE_HEADS)
    else:
        if CONV_CHANNELS != 10240 or KEY_DIM != 128 or NUM_KEY_HEADS != 16 or CONV_KERNEL_SIZE != 4:
            _conv_general(history, current, weight, out, pid - NUM_VALUE_HEADS, history_out,
                          CONV_CHANNELS, KEY_DIM, NUM_KEY_HEADS, CONV_KERNEL_SIZE - 1, ROWS,
                          ROUND_PRODUCTS, ROUND_BEFORE_ACTIVATION, CURRENT_FIRST,
                          QK_NORM_ADD, QK_NORM_EPS, PRESCALE_Q)
        elif CONV_HEADS_PER_CTA == 4:
            tl.static_assert(PREP_NUM_WARPS == 4)
            _conv_four_heads(history, current, weight, out, (pid - NUM_VALUE_HEADS) * 4, HIST_LAYOUT, ROUND_PRODUCTS,
                             ROUND_BEFORE_ACTIVATION, CURRENT_FIRST, QK_NORM_ADD, QK_NORM_EPS,
                             PRESCALE_Q, ROWS, history_out)
        else:
            _conv(history, current, weight, out, pid - NUM_VALUE_HEADS, PREP_NUM_WARPS, HIST_LAYOUT, ROUND_PRODUCTS,
                  ROUND_BEFORE_ACTIVATION, CURRENT_FIRST, True, QK_NORM_ADD, QK_NORM_EPS, PRESCALE_Q,
                  ROWS, history_out=history_out, VECTOR_WEIGHTS=True)


@triton.jit
def _rms_silu_rows(scratch, z, gamma, out, head, EPS: tl.constexpr,
                   NW: tl.constexpr, SIGMOID_ONLY: tl.constexpr, ROWS: tl.constexpr,
                   Q8: tl.constexpr, NUM_VALUE_HEADS: tl.constexpr = 48, VALUE_DIM: tl.constexpr = 128):
    GROUPS: tl.constexpr = VALUE_DIM // 32
    ITERATIONS: tl.constexpr = (GROUPS + NW - 1) // NW
    layout: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [NW, 1], [1, 0])
    warp, lane = _warp_lanes(NW, layout)
    scales = ()
    for i in tl.static_range(ITERATIONS):
        col = (i * NW + warp) * 32 + lane
        scales += (tl.load(gamma + col, col < VALUE_DIM, 0).to(tl.float32),)
    for m in tl.static_range(ROWS):
        row = m * NUM_VALUE_HEADS + head
        cores = ()
        squares = gpu.set_layout(tl.full((NW, 32), 0., tl.float32), layout)
        for i in tl.static_range(ITERATIONS):
            col = (i * NW + warp) * 32 + lane
            core = tl.load(scratch + row * VALUE_DIM + col, col < VALUE_DIM, 0, cache_modifier=".cg")
            cores += (core,)
            squares = tl.fma(core, core, squares)
        inv = tl.rsqrt(tl.sum(tl.sum(squares, 1), 0) * (1. / VALUE_DIM) + EPS)
        for i in tl.static_range(ITERATIONS):
            group = i * NW + warp
            col = group * 32 + lane
            value = tl.load(z + row * VALUE_DIM + col, col < VALUE_DIM, 0).to(tl.float32)
            gate = tl.sigmoid(value)
            if not SIGMOID_ONLY:
                gate *= value
            y = cores[i] * inv * scales[i] * gate
            if Q8:
                q, header = _q8_lanes(y.to(z.dtype.element_ty).to(tl.float32))
                record = row * GROUPS + group
                q8_u32 = out.to(tl.pointer_type(tl.uint32))
                tl.store(out + record * 36 + 4 + lane, q.to(tl.uint8), col < VALUE_DIM, eviction_policy="evict_last")
                tl.store(q8_u32 + record * 9, header, (lane == 0) & (group < GROUPS), eviction_policy="evict_last")
            else:
                tl.store(out + row * VALUE_DIM + col, y, col < VALUE_DIM)


@triton.jit
def _gdn_state_core_q8_kernel(
    conv, beta, gate, state, scratch, done, z, gamma, q8_out,
    TILE_V: tl.constexpr, NUM_WARPS: tl.constexpr, PRESCALE_Q: tl.constexpr, EPS: tl.constexpr,
    TILED_HEADS: tl.constexpr = True, ROUND_CORE: tl.constexpr = False, SIGMOID_ONLY: tl.constexpr = False,
    ROWS: tl.constexpr = 1, UNROLL_M: tl.constexpr = False, HEAD_CONTIGUOUS: tl.constexpr = False,
    state_out=None,
    NUM_KEY_HEADS: tl.constexpr = 16, NUM_VALUE_HEADS: tl.constexpr = 48,
    KEY_DIM: tl.constexpr = 128, VALUE_DIM: tl.constexpr = 128, CONV_CHANNELS: tl.constexpr = 10240,
):
    head, v_tile = _state_head_tile(TILE_V, HEAD_CONTIGUOUS, NUM_VALUE_HEADS, VALUE_DIM)
    if ROWS == 1 and not HEAD_CONTIGUOUS:
        row, core = _state_update(conv, beta, gate, state, head, TILE_V, NUM_WARPS, PRESCALE_Q, TILED_HEADS,
                                  state_out, NUM_KEY_HEADS, NUM_VALUE_HEADS, KEY_DIM, VALUE_DIM)
        if ROUND_CORE:
            core = core.to(z.dtype.element_ty).to(tl.float32)
        tl.store(scratch + head * VALUE_DIM + row, core, cache_modifier=".cg")
    else:
        _state_update_rows(conv, beta, gate, state, scratch, head, v_tile, z.dtype.element_ty,
                           TILE_V, NUM_WARPS, PRESCALE_Q, TILED_HEADS, ROUND_CORE, ROWS, UNROLL_M,
                           state_out, NUM_KEY_HEADS, NUM_VALUE_HEADS, KEY_DIM, VALUE_DIM, CONV_CHANNELS)
    # Publish all rows before the last CTA acquires the release sequence.
    tl.debug_barrier()
    old_count = tl.atomic_add(done + head, 1, sem="acq_rel", scope="gpu")
    if old_count == VALUE_DIM // TILE_V - 1:
        tl.store(done + head, 0)
        _rms_silu_rows(
            scratch, z, gamma, q8_out, head, EPS, NUM_WARPS, SIGMOID_ONLY, ROWS, True, NUM_VALUE_HEADS, VALUE_DIM
        )
