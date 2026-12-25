# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Batch-one transactional state kernels for SM120.

Order verify, commit, and the next transaction on one stream or with events.
The cache block tables must already cover all eight candidate positions.
Cache bytes beyond the published length are scratch and can retain rejected rows.
During verify, attention uses the original query position and a speculative end
position derived from the verify row. The live lengths are published by commit.
"""

import torch
import triton
import triton.language as tl
from triton.experimental.tle.language import gpu
from triton.language.extra.cuda import libdevice

from flagmega.ir.schemas.states.speculative_verify import VERIFY_TRACE_LAYOUT
from flagmega.runtime.backends.triton.kernels.nvidia.sm90.gdn_whole_head_phased import (
    _sm90_load4,
    _sm90_sigmoid_v5,
    normalized_qk_v5,
)
from flagmega.runtime.backends.triton.verify_state_runtime import VerifyTraceArena as VerifyTraceArena

_GDN_LAYERS = tl.constexpr(VERIFY_TRACE_LAYOUT["gdn_trace_decay"][0][0])


@triton.jit
def _conv_history(channel, PACK: tl.constexpr, ROW_STRIDE: tl.constexpr):
    return channel if ROW_STRIDE == 8192 else channel // PACK * 3 * PACK + channel % PACK


@triton.jit
def _verify_conv(
    history, raw, weight, out, trace, FIRST_LAYER: tl.constexpr, SRC: tl.constexpr, DST: tl.constexpr,
    PACK: tl.constexpr, ROW_STRIDE: tl.constexpr, CURRENT_FIRST: tl.constexpr,
    ROUND_PRODUCTS: tl.constexpr, ROUND_ACTIVATION: tl.constexpr,
    tokens=8, TRACE_TOKENS: tl.constexpr = 8,
):
    local = tl.program_id(1)
    layer = local + FIRST_LAYER
    channel = tl.program_id(0) * 64 + tl.arange(0, 64)
    token = tl.arange(0, TRACE_TOKENS)
    live = token[:, None] < tokens
    src = raw + local * SRC[0] + channel[None, :]
    current = tl.load(src + token[:, None] * SRC[1], live, 0).to(tl.float32)
    tl.store(trace + (layer * TRACE_TOKENS + token[:, None]) * 8192 + channel[None, :], current, live)
    hist = history + layer * 24576 + _conv_history(channel, PACK, ROW_STRIDE)
    weight = weight + local * 32768 + channel * 4
    w_current = tl.load(weight + 3).to(tl.float32)
    accumulator = tl.full((TRACE_TOKENS, 64), 0.0, tl.float32)
    if CURRENT_FIRST:
        accumulator = current * w_current[None, :]
        if ROUND_PRODUCTS:
            accumulator = accumulator.to(tl.bfloat16).to(tl.float32)
    for tap in tl.static_range(3):
        previous = token + tap - 3
        sample = tl.load(src + previous[:, None] * SRC[1], (previous[:, None] >= 0) & live, 0).to(tl.float32)
        initial = tl.load(hist[None, :] + (previous[:, None] + 3) * ROW_STRIDE,
                          previous[:, None] < 0, 0).to(tl.float32)
        sample = tl.where(previous[:, None] < 0, initial, sample)
        w = tl.load(weight + tap).to(tl.float32)
        if ROUND_PRODUCTS:
            accumulator += (sample * w[None, :]).to(tl.bfloat16).to(tl.float32)
        else:
            accumulator = tl.fma(sample, w[None, :], accumulator)
    if not CURRENT_FIRST:
        if ROUND_PRODUCTS:
            accumulator += (current * w_current[None, :]).to(tl.bfloat16).to(tl.float32)
        else:
            accumulator = tl.fma(current, w_current[None, :], accumulator)
    if ROUND_ACTIVATION:
        accumulator = accumulator.to(tl.bfloat16).to(tl.float32)
    offset = local * DST[0] + token[:, None] * DST[1] + channel[None, :]
    tl.store(out + offset, accumulator * tl.sigmoid(accumulator), live)


@triton.jit
def _load_scan4(ptr):
    if ptr.dtype.element_ty == tl.float32:
        return _sm90_load4(ptr, ".cg")
    return (tl.load(ptr).to(tl.float32), tl.load(ptr + 1).to(tl.float32),
            tl.load(ptr + 2).to(tl.float32), tl.load(ptr + 3).to(tl.float32))


@triton.jit
def _replay_rank_one(s0, s1, s2, s3, trace_k, trace_delta, trace_decay, row, col, first, keep):
    for t in range(keep):
        record = first + t * 32
        decay = tl.load(trace_decay + record)
        delta = tl.load(trace_delta + record * 128 + row)[:, None]
        k0, k1, k2, k3 = _sm90_load4(trace_k + record * 128 + col, ".cg")
        s0 = libdevice.mul_rn(s0, decay) + libdevice.mul_rn(delta, k0[None, :])
        s1 = libdevice.mul_rn(s1, decay) + libdevice.mul_rn(delta, k1[None, :])
        s2 = libdevice.mul_rn(s2, decay) + libdevice.mul_rn(delta, k2[None, :])
        s3 = libdevice.mul_rn(s3, decay) + libdevice.mul_rn(delta, k3[None, :])
    return s0, s1, s2, s3


@triton.jit
def _store_committed_state(ptr, s0, s1, s2, s3):
    tl.inline_asm_elementwise(
        "st.global.cs.v4.f32 [$1], {$2, $3, $4, $5}; mov.u32 $0, 0;",
        "=r,l,f,f,f,f", [ptr.to(tl.uint64), s0, s1, s2, s3], dtype=tl.uint32, is_pure=False, pack=1,
    )


@triton.jit
def _pending_gdn_marker(trace_decay, layer, head, TRACE_TOKENS: tl.constexpr):
    return trace_decay + (_GDN_LAYERS + layer) * TRACE_TOKENS * 32 + head


@triton.jit
def _verify_scan(
    state, qkv, z, beta, decay_gate, a_log, dt_bias, norm, out, trace_k, trace_delta, trace_decay,
    FIRST_LAYER: tl.constexpr, STRIDES: tl.constexpr, WARPS: tl.constexpr,
    TILED_HEADS: tl.constexpr, QK_EPS: tl.constexpr, EPS: tl.constexpr,
    q8_codes=None, q8_scales=None, STORE_Q8: tl.constexpr = None, tokens=8, TRACE_TOKENS: tl.constexpr = 8,
    LAZY_GDN: tl.constexpr = False,
):
    head = tl.program_id(0)
    local = tl.program_id(1)
    layer = local + FIRST_LAYER
    key_head = head % 16 if TILED_HEADS else head // 2
    rows_per_thread: tl.constexpr = 4 if q8_codes is not None else 2
    layout: tl.constexpr = gpu.BlockEncoding([rows_per_thread, 1], [1, 32], [WARPS, 1], [1, 0])
    lane = gpu.set_layout(tl.arange(0, 32), gpu.SlicedEncoding(0, layout))
    row = gpu.set_layout(tl.arange(0, 128), gpu.SlicedEncoding(1, layout))
    state_ptr = state + ((layer * 32 + head) * 128 + row[:, None]) * 128 + lane[None, :] * 4
    s0, s1, s2, s3 = _sm90_load4(state_ptr, ".cg")
    if LAZY_GDN:
        first = layer * TRACE_TOKENS * 32 + head
        marker = _pending_gdn_marker(trace_decay, layer, head, TRACE_TOKENS)
        keep = -tl.load(marker).to(tl.int32)
        if keep > 0:
            s0, s1, s2, s3 = _replay_rank_one(
                s0, s1, s2, s3, trace_k, trace_delta, trace_decay, row, lane * 4, first, keep,
            )
            _store_committed_state(state_ptr, s0, s1, s2, s3)
            tl.debug_barrier()
            tl.store(marker, 0.0)
    decay_factor = -libdevice.exp(tl.load(a_log + local * 32 + head).to(tl.float32))
    time_bias = tl.load(dt_bias + local * 32 + head).to(tl.float32)
    if q8_codes is None:
        scratch = gpu.alloc((128,), tl.float32, nv_mma_shared_layout=False)
        scratch_ptr = gpu.local_ptr(scratch, (0,))
    norm_layout: tl.constexpr = gpu.BlockEncoding([1], [32], [WARPS], [0])
    base = gpu.set_layout(tl.arange(0, 32), norm_layout) * 4
    w0, w1, w2, w3 = _load_scan4(norm + local * 128 + base)
    for t in range(tokens):
        source = qkv + local * STRIDES[0][0] + t * STRIDES[0][1]
        q_ptr = source + key_head * 128 + lane * 4
        q0, q1, q2, q3 = _load_scan4(q_ptr)
        k0, k1, k2, k3 = _load_scan4(q_ptr + 2048)
        q0, q1, q2, q3 = normalized_qk_v5(q0, q1, q2, q3, lane, QK_EPS)
        k0, k1, k2, k3 = normalized_qk_v5(k0, k1, k2, k3, lane, QK_EPS)
        b = tl.sigmoid(tl.load(beta + local * STRIDES[2][0] + t * STRIDES[2][1] + head).to(tl.float32))
        exponent = tl.load(decay_gate + local * STRIDES[3][0] + t * STRIDES[3][1] + head) + time_bias
        softplus = tl.where(exponent > 20.0, exponent, libdevice.log1p(libdevice.exp(exponent)))
        decay = libdevice.exp(decay_factor * softplus)
        value = tl.load(source + 4096 + head * 128 + row)
        d0 = libdevice.mul_rn(s0, decay)
        d1 = libdevice.mul_rn(s1, decay)
        d2 = libdevice.mul_rn(s2, decay)
        d3 = libdevice.mul_rn(s3, decay)
        p0 = libdevice.mul_rn(d0, k0[None, :])
        p1 = libdevice.mul_rn(d1, k1[None, :])
        p2 = libdevice.mul_rn(d2, k2[None, :])
        p3 = libdevice.mul_rn(d3, k3[None, :])
        pred = tl.sum(((p0 + p1) + p2) + p3, 1)
        delta = ((value - pred) * b)[:, None]
        s0 = d0 + libdevice.mul_rn(delta, k0[None, :])
        s1 = d1 + libdevice.mul_rn(delta, k1[None, :])
        s2 = d2 + libdevice.mul_rn(delta, k2[None, :])
        s3 = d3 + libdevice.mul_rn(delta, k3[None, :])
        record = (layer * TRACE_TOKENS + t) * 32 + head
        k_ptr = trace_k + record * 128 + lane * 4
        tl.store(k_ptr, k0)
        tl.store(k_ptr + 1, k1)
        tl.store(k_ptr + 2, k2)
        tl.store(k_ptr + 3, k3)
        tl.store(trace_delta + record * 128 + row, tl.reshape(delta, (128,)))
        tl.store(trace_decay + record, decay)
        scale: tl.constexpr = 128 ** -0.5
        c0 = libdevice.mul_rn(s0, q0[None, :] * scale)
        c1 = libdevice.mul_rn(s1, q1[None, :] * scale)
        c2 = libdevice.mul_rn(s2, q2[None, :] * scale)
        c3 = libdevice.mul_rn(s3, q3[None, :] * scale)
        core = tl.sum(((c0 + c1) + c2) + c3, 1)
        if q8_codes is None:
            tl.store(scratch_ptr + row, core)
            tl.debug_barrier()
            c0 = tl.load(scratch_ptr + base)
            c1 = tl.load(scratch_ptr + base + 1)
            c2 = tl.load(scratch_ptr + base + 2)
            c3 = tl.load(scratch_ptr + base + 3)
        else:
            # Give each lane its four adjacent output channels for the Q8 store.
            core_layout: tl.constexpr = gpu.BlockEncoding([1, 4], [32, 1], [WARPS, 1], [1, 0])
            pair = gpu.set_layout(core.reshape((32, 4)), core_layout).reshape((32, 2, 2))
            even, odd = tl.split(pair)
            c0, c2 = tl.split(even)
            c1, c3 = tl.split(odd)
        rms = tl.rsqrt(tl.sum(((c0 * c0 + c1 * c1) + c2 * c2) + c3 * c3, 0) * (1.0 / 128.0) + EPS)
        z_ptr = z + local * STRIDES[1][0] + t * STRIDES[1][1] + head * 128 + base
        z0, z1, z2, z3 = _load_scan4(z_ptr)
        v0 = c0 * rms * w0 * _sm90_sigmoid_v5(z0)
        v1 = c1 * rms * w1 * _sm90_sigmoid_v5(z1)
        v2 = c2 * rms * w2 * _sm90_sigmoid_v5(z2)
        v3 = c3 * rms * w3 * _sm90_sigmoid_v5(z3)
        if out is not None:
            dst = out + local * STRIDES[4][0] + t * STRIDES[4][1] + head * 128 + base
            tl.store(dst, v0)
            tl.store(dst + 1, v1)
            tl.store(dst + 2, v2)
            tl.store(dst + 3, v3)
        if q8_codes is not None:
            group = t // 8 if TRACE_TOKENS > 8 else 0
            offset = local * (TRACE_TOKENS // 8) + group
            STORE_Q8(v0, v1, v2, v3, q8_codes + offset * 8192, q8_scales + offset * 1024, t % 8, head, 32)
        if q8_codes is None:
            tl.debug_barrier()


@triton.jit
def _kv_row(src, plane, token, head: tl.constexpr):
    d = tl.arange(0, 256)
    sc_idx = tl.arange(0, 4)
    x = tl.load(src + head * 256 + d).to(tl.float32).reshape(4, 64)
    amax = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-12)
    scale = (amax / 127.0).to(tl.float16)
    q = tl.inline_asm_elementwise(
        "cvt.rni.sat.s8.f32 $0, $1;", "=r,f", [x / scale.to(tl.float32)[:, None]],
        dtype=tl.int32, is_pure=True, pack=1,
    ).to(tl.int8).to(tl.uint8, bitcast=True).reshape(256)
    tl.store(plane + token * 512 + head * 256 + d, q)
    scales = (plane + 256 * 512).to(tl.pointer_type(tl.float16))
    tl.store(scales + (token * 2 + head) * 4 + sc_idx, scale)


@triton.constexpr_function
def _rotary_frequencies(rotary_half, theta):
    return tuple(theta ** (-d / rotary_half) for d in range(rotary_half))


_INDEX_FREQS = {}


def _index_inv_freq(rotary_half, theta, device):
    key = (rotary_half, theta, device)
    cached = _INDEX_FREQS.get(key)
    if cached is not None:
        return cached
    if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
        return None
    table = torch.tensor(_rotary_frequencies(rotary_half, theta), dtype=torch.float32).to(device)
    # Captured kernels can retain this address for the lifetime of the process.
    return _INDEX_FREQS.setdefault(key, table)


@triton.jit
def _index_frequency(d, ROTARY_HALF: tl.constexpr, THETA: tl.constexpr, inv_freq):
    if inv_freq is not None:
        value = tl.load(inv_freq + d)
    else:
        # Frozen artifact programs omit the pointer. Their theta and rotary size
        # are constexpr, so specialize the same table into the existing ABI.
        values: tl.constexpr = _rotary_frequencies(ROTARY_HALF, THETA)
        value = tl.full(d.shape, values[0], tl.float32)
        for i in tl.static_range(1, ROTARY_HALF):
            value = tl.where(d == i, tl.full(d.shape, values[i], tl.float32), value)
    return value


@triton.jit
def _index_pool(
    cache, table, norm, raw, saved, layer, base, keep, RAW_STRIDE: tl.constexpr,
    ROTARY_HALF: tl.constexpr, THETA: tl.constexpr, EPS: tl.constexpr,
    NORM_LAYER_STRIDE: tl.constexpr = 128, UPDATE_TAIL: tl.constexpr = True, GROUP=None, inv_freq=None,
):
    first = base // 4
    total = base + keep
    end = total // 4
    d = tl.arange(0, 128)
    if GROUP is not None:
        first += GROUP
        end = tl.minimum(first + 1, end)
    if first < end:
        roped = d < ROTARY_HALF * 2
        partner = tl.where(roped, (d + ROTARY_HALF) % (ROTARY_HALF * 2), d)
        scale = 1.0 + tl.load(norm + layer * NORM_LAYER_STRIDE + d).to(tl.float32)
        partner_scale = 1.0 + tl.load(norm + layer * NORM_LAYER_STRIDE + partner).to(tl.float32)
        frequency = _index_frequency(d % ROTARY_HALF, ROTARY_HALF, THETA, inv_freq)
        for group in range(first, end):
            pool = tl.zeros((128,), tl.float32)
            pair_pool = tl.zeros((128,), tl.float32)
            for sub in tl.static_range(4):
                pos = group * 4 + sub
                if pos < base:
                    value = tl.load(saved + sub * 128 + d).to(tl.float32)
                    pair = tl.load(saved + sub * 128 + partner).to(tl.float32)
                else:
                    # Rows carried across a transaction use BF16 tail storage.
                    value = tl.load(raw + (pos - base) * RAW_STRIDE + d).to(tl.bfloat16).to(tl.float32)
                    pair = tl.load(raw + (pos - base) * RAW_STRIDE + partner).to(tl.bfloat16).to(tl.float32)
                pool += value
                pair_pool += pair
            pool = (pool * 0.25).to(tl.bfloat16).to(tl.float32)
            pair_pool = (pair_pool * 0.25).to(tl.bfloat16).to(tl.float32)
            rms = tl.rsqrt(tl.sum(pool * pool, axis=0) / 128 + EPS)
            key = (pool * rms * scale).to(tl.bfloat16).to(tl.float32)
            paired = (pair_pool * rms * partner_scale).to(tl.bfloat16).to(tl.float32)
            angle = (group * 4).to(tl.float32) * frequency
            signed_pair = tl.where(d < ROTARY_HALF, -paired, paired)
            rotated = tl.inline_asm_elementwise(
                "{ .reg .f32 c, s; mul.rn.f32 c, $1, $2; mul.rn.f32 s, $3, $4; add.rn.f32 $0, c, s; }",
                "=f,f,f,f,f", [key, libdevice.cos(angle), signed_pair, libdevice.sin(angle)],
                dtype=tl.float32, is_pure=True, pack=1,
            )
            key = tl.where(roped, rotated, key).to(tl.bfloat16).to(tl.float32)
            ksc = tl.maximum(tl.max(tl.abs(key), axis=0) / 127.0, 1e-12)
            ki = libdevice.rint(key / ksc).to(tl.int8)
            page = tl.load(table + group // 64).to(tl.int64)
            page_bytes = (cache + (page * 10 + layer) * 68 * 128).to(tl.pointer_type(tl.int8))
            tl.store(page_bytes + group % 64 * 128 + d, ki)
            scales = (page_bytes + 67 * 128 * 2).to(tl.pointer_type(tl.float32))
            tl.store(scales + group % 64, ksc)

    if UPDATE_TAIL:
        _restore_index_tail(cache, table, raw, saved, layer, base, keep, RAW_STRIDE)


@triton.jit
def _restore_index_tail(cache, table, raw, saved, layer, base, keep, RAW_STRIDE: tl.constexpr):
    total = base + keep
    end = total // 4
    d = tl.arange(0, 128)
    page0 = tl.load(table).to(tl.int64)
    tail = cache + ((page0 * 10 + layer) * 68 + 64) * 128
    for sub in tl.static_range(3):
        pos = end * 4 + sub
        if sub < total % 4 and pos >= base:
            value = tl.load(raw + (pos - base) * RAW_STRIDE + d).to(tl.bfloat16)
        else:
            value = tl.load(saved + sub * 128 + d)
        tl.store(tail + sub * 128 + d, value)


@triton.jit
def _snapshot_index_tail(cache, table, raw, trace_raw, trace_tail, trace_base, layer, base,
                         ROW_STRIDE: tl.constexpr, tokens=8, TRACE_TOKENS: tl.constexpr = 8):
    tl.store(trace_base + layer, base.to(tl.int32))
    page0 = tl.load(table).to(tl.int64)
    tail = cache + ((page0 * 10 + layer) * 68 + 64) * 128
    d = tl.arange(0, 128)
    r = tl.arange(0, 4)
    old = tl.load(tail + r[:, None] * 128 + d[None, :], r[:, None] < 3, 0)
    tl.store(trace_tail + (layer * 3 + r[:, None]) * 128 + d[None, :], old, r[:, None] < 3)
    t = tl.arange(0, TRACE_TOKENS)
    live = t[:, None] < tokens
    keys = tl.load(raw + t[:, None] * ROW_STRIDE + d[None, :], live, 0)
    tl.store(trace_raw + (layer * TRACE_TOKENS + t[:, None]) * 128 + d[None, :], keys, live)


@triton.jit
def _verify_kv(
    paged_cache, paged_lengths, paged_table, index_cache, index_lengths, index_table,
    key, value, index_raw, norm, trace_raw, trace_tail, trace_base,
    FIRST_LAYER: tl.constexpr, STRIDES: tl.constexpr, ROTARY_HALF: tl.constexpr,
    THETA: tl.constexpr, EPS: tl.constexpr, tokens=8, TRACE_TOKENS: tl.constexpr = 8, inv_freq=None,
):
    local = tl.program_id(1)
    layer = local + FIRST_LAYER
    row = tl.program_id(0)
    if row < tokens:
        pos = tl.load(paged_lengths).to(tl.int64) + row
        page = tl.load(paged_table + pos // 256).to(tl.int64)
        plane = paged_cache + (page * 10 + layer) * 2 * 264 * 512
        for head in tl.static_range(2):
            _kv_row(key + local * STRIDES[0][0] + row * STRIDES[0][1], plane, pos % 256, head)
            _kv_row(value + local * STRIDES[1][0] + row * STRIDES[1][1], plane + 264 * 512, pos % 256, head)
    elif row == tokens:
        base = tl.load(index_lengths).to(tl.int64)
        raw = index_raw + local * STRIDES[2][0]
        saved = trace_tail + layer * 3 * 128
        _snapshot_index_tail(index_cache, index_table, raw, trace_raw, trace_tail, trace_base,
                             layer, base, STRIDES[2][1], tokens, TRACE_TOKENS)
        tl.debug_barrier()
        _index_pool(index_cache, index_table, norm, raw, saved, layer, base, tokens, STRIDES[2][1],
                    ROTARY_HALF, THETA, EPS, inv_freq=inv_freq)


@triton.jit
def _verify_ple(
    history, normalized, weight, out, trace, residual0, residual1,
    HAS_RESIDUAL0: tl.constexpr, HAS_RESIDUAL1: tl.constexpr, TAP_MAJOR: tl.constexpr, tokens=8,
    RING_ROWS: tl.constexpr = 0,
):
    task = tl.program_id(0)
    row = task // 32
    if row >= tokens:
        return
    channel = (task % 32) * 256 + tl.arange(0, 256)
    total = tl.zeros((256,), tl.float32)
    for tap in tl.static_range(4):
        source = row + tap * 3
        old = tl.load(history + source * 8192 + channel, source < 9, 0.0)
        current = tl.load(normalized + (source - 9) * 8192 + channel, source >= 9, 0.0)
        sample = tl.where(source < 9, old, current).to(tl.float32)
        offset = tap * 8192 + channel if TAP_MAJOR else channel * 4 + tap
        coeff = tl.load(weight + offset).to(tl.float32)
        total = tl.fma(sample, coeff, total)
    rounded = total.to(normalized.dtype.element_ty).to(tl.float32)
    activated = rounded / (1.0 + libdevice.exp(-rounded))
    offset = row * 8192 + channel
    if HAS_RESIDUAL0:
        activated = tl.load(residual0 + offset).to(tl.float32) + activated.to(out.dtype.element_ty).to(tl.float32)
    if HAS_RESIDUAL1:
        activated = tl.load(residual1 + offset).to(tl.float32) + activated.to(out.dtype.element_ty).to(tl.float32)
    tl.store(out + offset, activated)
    if RING_ROWS:
        # Host verification commits a prefix of at most eight rows, while
        # prefill commits the whole chunk. Only the final history window can
        # survive a full commit. Avoid competing stores to the same ring slot.
        if row + RING_ROWS >= tokens:
            tl.store(trace + (row % RING_ROWS) * 8192 + channel, tl.load(normalized + offset))
    else:
        tl.store(trace + offset, tl.load(normalized + offset))


@triton.jit
def _commit_scan(state, trace_k, trace_delta, trace_decay, pid, keep, TRACE_TOKENS: tl.constexpr):
    layout: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [8, 1], [1, 0])
    row = gpu.set_layout(tl.arange(0, 128), gpu.SlicedEncoding(1, layout))
    col = gpu.set_layout(tl.arange(0, 32), gpu.SlicedEncoding(0, layout)) * 4
    ptr = state + pid * 16384 + row[:, None] * 128 + col[None, :]
    s0, s1, s2, s3 = _sm90_load4(ptr, ".cg")
    first = pid // 32 * TRACE_TOKENS * 32 + pid % 32
    s0, s1, s2, s3 = _replay_rank_one(
        s0, s1, s2, s3, trace_k, trace_delta, trace_decay, row, col, first, keep,
    )
    _store_committed_state(ptr, s0, s1, s2, s3)


@triton.jit
def _flush_pending_gdn(state, trace_k, trace_delta, trace_decay, keep, TRACE_TOKENS: tl.constexpr):
    pid = tl.program_id(0)
    _commit_scan(state, trace_k, trace_delta, trace_decay, pid, keep, TRACE_TOKENS)
    tl.store(_pending_gdn_marker(trace_decay, pid // 32, pid % 32, TRACE_TOKENS), 0.0)


@triton.jit
def _commit_history(
    history, trace, channel, keep, ROWS: tl.constexpr, PACK: tl.constexpr, ROW_STRIDE: tl.constexpr,
    RING: tl.constexpr = False,
):
    hist_channel = _conv_history(channel, PACK, ROW_STRIDE) if ROWS == 3 else channel
    # Shift toward lower addresses. Every lane exclusively owns its channel.
    for dst in tl.static_range(ROWS):
        src = dst + keep
        old = tl.load(history + src * ROW_STRIDE + hist_channel, src < ROWS, 0.0)
        trace_row = (src - ROWS) % ROWS if RING else src - ROWS
        current = tl.load(trace + trace_row * 8192 + channel, src >= ROWS, 0.0)
        tl.store(history + dst * ROW_STRIDE + hist_channel, tl.where(src < ROWS, old, current))


@triton.jit
def _commit(
    state, conv, ple, paged_lengths, index_cache, index_lengths, index_table, index_norm,
    conv_trace, trace_k, trace_delta, trace_decay, ple_trace, trace_raw, trace_tail, trace_base,
    keep_arg, DEVICE_KEEP: tl.constexpr, PACK: tl.constexpr, ROW_STRIDE: tl.constexpr,
    ROTARY_HALF: tl.constexpr, THETA: tl.constexpr, EPS: tl.constexpr,
    POOL_READY: tl.constexpr = False, TRACE_TOKENS: tl.constexpr = 8, PLE_RING: tl.constexpr = False,
    inv_freq=None, LAZY_GDN: tl.constexpr = False,
):
    keep = tl.load(keep_arg) if DEVICE_KEEP else keep_arg
    if keep < 1 or keep > TRACE_TOKENS:
        return
    pid = tl.program_id(0)
    if LAZY_GDN:
        if pid < 30:
            for start in tl.range(0, 8192, 2048, loop_unroll_factor=1):
                channel = start + tl.arange(0, 2048)
                _commit_history(conv + pid * 24576, conv_trace + pid * TRACE_TOKENS * 8192, channel,
                                keep, 3, PACK, ROW_STRIDE)
            head = tl.arange(0, 32)
            tl.store(_pending_gdn_marker(trace_decay, pid, head, TRACE_TOKENS), -keep.to(tl.float32))
    else:
        layer = pid // 32
        head = pid % 32
        _commit_scan(state, trace_k, trace_delta, trace_decay, pid, keep, TRACE_TOKENS)
        channel = head * 256 + tl.arange(0, 256)
        _commit_history(conv + layer * 24576, conv_trace + layer * TRACE_TOKENS * 8192, channel,
                        keep, 3, PACK, ROW_STRIDE)
    if pid < 10:
        base = tl.load(trace_base + pid).to(tl.int64)
        raw = trace_raw + pid * TRACE_TOKENS * 128
        saved = trace_tail + pid * 384
        if POOL_READY:
            _restore_index_tail(index_cache, index_table, raw, saved, pid, base, keep, 128)
        else:
            _index_pool(index_cache, index_table, index_norm, raw, saved, pid, base, keep,
                        128, ROTARY_HALF, THETA, EPS, inv_freq=inv_freq)
    if pid >= 10 and pid < 42:
        ple_channel = (pid - 10) * 256 + tl.arange(0, 256)
        _commit_history(ple, ple_trace, ple_channel, keep, 9, 1, 8192, PLE_RING)
    if pid == 0:
        tl.store(paged_lengths, tl.load(paged_lengths) + keep)
        tl.store(index_lengths, tl.load(trace_base) + keep)


def _history_layout(history):
    if history.shape == (30, 3, 8192) and history.is_contiguous():
        return 1, 8192
    if history.shape == (30, 8192, 3) and history.is_contiguous():
        return 1, 1
    if history.shape == (30, 1024, 3, 8) and history.is_contiguous():
        return 8, 8
    raise ValueError("unsupported GDN convolution history layout")


def _row_strides(tensor):
    if tensor.stride(-1) != 1:
        raise ValueError("verify input channels must be contiguous")
    return tensor.stride()[:2]


def _layers(tensor, first_layer, maximum):
    count = tensor.shape[0]
    if not 0 <= first_layer < first_layer + count <= maximum:
        raise ValueError("verify layer range exceeds arena")
    return count


def gdn_verify_conv_m8(history, raw, weight, out, trace, *, first_layer=0,
                       current_first=True, round_products=False, round_before_activation=False):
    """Verify one or more layers from packed raw QKV rows and save their raw histories."""
    count = _layers(raw, first_layer, 30)
    pack, row_stride = _history_layout(history)
    _verify_conv[(128, count)](
        history, raw, weight, out, trace.gdn_conv_qkv, first_layer, _row_strides(raw),
        _row_strides(out), pack, row_stride, current_first, round_products, round_before_activation,
        raw.shape[1], trace.tokens, num_warps=4,
    )


def gdn_verify_scan_m8(state, qkv, z, beta, decay_gate, a_log, dt_bias, norm, out, trace, *,
                       first_layer=0, tiled_value_heads=False, qk_epsilon=1e-6, epsilon=1e-6, lazy_gdn=False):
    """Emit recurrent outputs and FP32 replay operands for eight tokens per layer."""
    count = _layers(qkv, first_layer, 30)
    strides = tuple(_row_strides(x) for x in (qkv, z, beta, decay_gate, out))
    return _verify_scan[(32, count)](
        state, qkv, z, beta, decay_gate, a_log, dt_bias, norm, out, trace.gdn_trace_k, trace.gdn_trace_delta,
        trace.gdn_trace_decay, first_layer, strides, 8, tiled_value_heads, qk_epsilon, epsilon,
        tokens=qkv.shape[1], TRACE_TOKENS=trace.tokens, LAZY_GDN=lazy_gdn, num_warps=8, num_stages=1,
    )


def qsa_verify_kv_update_m8(paged_cache, paged_lengths, paged_table, index_cache, index_lengths, index_table,
                            key, value, index_raw, norm, trace, *, first_layer=0,
                            rotary_half=32, theta=10_000_000.0, epsilon=1e-6):
    """Fill speculative rows in the contiguous SM120 int8_g64 and pooled caches.

    The inputs have shapes [layers, 8, 2, 256] for both KV projections and
    [layers, 8, 128] for raw keys. The index norm is the full [10, 128] table.
    """
    count = _layers(index_raw, first_layer, 10)
    strides = tuple(_row_strides(x) for x in (key, value, index_raw))
    tokens = index_raw.shape[1]
    inv_freq = _index_inv_freq(rotary_half, theta, index_raw.device)
    _verify_kv[(tokens + 1, count)](
        paged_cache, paged_lengths, paged_table, index_cache, index_lengths, index_table,
        key, value, index_raw, norm, trace.index_raw, trace.index_tail, trace.index_base,
        first_layer, strides, rotary_half, theta, epsilon, tokens, trace.tokens, inv_freq, num_warps=4,
    )


def ple_verify_conv_m8(history, normalized, weight, out, trace, *, residual0=None, residual1=None, tap_major=False):
    """Compute the eight PLE outputs and save the normalized FP32 inputs."""
    _verify_ple[(normalized.shape[0] * 32,)](
        history, normalized, weight, out, trace.ple_trace, residual0, residual1,
        residual0 is not None, residual1 is not None, tap_major, normalized.shape[0], num_warps=4,
    )


def verify_commit_fused_960cta(
    state, conv, ple, paged_lengths, index_cache, index_lengths, index_table, index_norm, trace, *,
    n_keep=None, n_keep_ptr=None, rotary_half=32, theta=10_000_000.0, epsilon=1e-6, pooled_ready=False,
    lazy_gdn=False,
):
    """Publish the accepted prefix with one CTA per GDN layer and head.

    Order the write of an optional device scalar before this launch, and
    keep the scalar and trace alive until the caller's stream has finished.
    An out-of-range device scalar leaves all state untouched.
    """
    if n_keep_ptr is None:
        if type(n_keep) is not int or not 1 <= n_keep <= trace.tokens:
            raise ValueError(f"n_keep must be an integer in 1..{trace.tokens}")
    elif (n_keep is not None or n_keep_ptr.numel() != 1 or n_keep_ptr.dtype != torch.int32
          or n_keep_ptr.device != state.device):
        raise ValueError("n_keep_ptr must be a single int32 value on the state device")
    if lazy_gdn and n_keep_ptr is not None:
        raise ValueError("Lazy GDN commit requires a host accepted-prefix length")
    pack, row_stride = _history_layout(conv)
    inv_freq = None if pooled_ready else _index_inv_freq(rotary_half, theta, state.device)
    return _commit[(42 if lazy_gdn else 960,)](
        state, conv, ple, paged_lengths, index_cache, index_lengths, index_table, index_norm,
        trace.gdn_conv_qkv, trace.gdn_trace_k, trace.gdn_trace_delta, trace.gdn_trace_decay,
        trace.ple_trace, trace.index_raw, trace.index_tail, trace.index_base,
        n_keep if n_keep_ptr is None else n_keep_ptr, n_keep_ptr is not None, pack, row_stride,
        rotary_half, theta, epsilon, pooled_ready, trace.tokens, trace.ple_ring, inv_freq,
        **({"LAZY_GDN": True} if lazy_gdn else {}), num_warps=8,
    )


def flush_pending_gdn(state, trace, keep):
    """Publish a deferred recurrent prefix before switching execution paths."""
    return _flush_pending_gdn[(state.shape[0] * 32,)](
        state, trace.gdn_trace_k, trace.gdn_trace_delta, trace.gdn_trace_decay, keep, trace.tokens, num_warps=8,
    )
