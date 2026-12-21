# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
# Triton JIT parameters and constexpr names follow the generated launch ABI.
"""Hopper GDN preparation, state update, and normalization for IQ4_XS decode."""

import triton
import triton.experimental.tle.language as tle
import triton.language as tl
from triton.language.extra import libdevice

from flagmega.runtime.backends.triton.kernels.nvidia.common.iq4_xs_dp4a import (
    _iq4_activation_half,
    _iq4_broadcast,
    _iq4_dot_half,
    _iq4_fold_k128,
    _iq4_xor,
)
from flagmega.runtime.backends.triton.kernels.nvidia.sm90.gdn_whole_head_direct import _normalize_qk_exact


@triton.jit
def _projection_partials(weight, head, chunks, lanes, activation, PROJ_K: tl.constexpr):
    row = weight.to(tl.pointer_type(tl.uint32)) + head * (PROJ_K // 256 * 34)
    active = chunks < (PROJ_K // 128)
    block = row + chunks // 2 * 34
    header = tl.load(block, active, 0)
    scales = tl.load(block + 1, active, 0)
    d = header.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    group = (chunks % 2 * 4)[:, None] + lanes[None, :] // 32
    multiplier = (((scales[:, None] >> (group * 4)) & 15)
                  | (((header[:, None] >> (16 + group * 2)) & 3) << 4)).to(tl.int32) - 32

    # Each warp loads the sixteen consecutive words of its 128-element
    # chunk. A shuffle distributes those words to the original FP32 lanes.
    lane = lanes % 32
    packed = tl.load(block[:, None] + (2 + chunks % 2 * 16)[:, None] + lane[None, :],
                     (lane[None, :] < 16) & active[:, None], other=0)
    source = lanes[None, :] // 32 * 4 + lane[None, :] % 16 // 4
    shift = (lane[None, :] % 4) * 8 + lane[None, :] // 16 * 4
    code_value = tl.inline_asm_elementwise(
        """{
        .reg .b32 word, code, table, low, high;
        .reg .s32 signed_value;
        .reg .pred upper;
        shfl.sync.idx.b32 word, $1, $2, 31, -1;
        bfe.u32 code, word, $3, 4;
        and.b32 table, code, 7;
        or.b32 table, table, 0x8880;
        prmt.b32 low, 0xbfad9881, 0xf6eaddcf, table;
        prmt.b32 high, 0x26190d01, 0x71594535, table;
        setp.ge.u32 upper, code, 8;
        selp.b32 word, high, low, upper;
        bfe.s32 signed_value, word, 0, 8;
        cvt.rn.f32.s32 $0, signed_value;
        }""",
        constraints="=f,r,r,r", args=[packed, source, shift],
        dtype=tl.float32, is_pure=True, pack=1,
    )
    decoded = d[:, None] * multiplier.to(tl.float32) * code_value
    return tl.sum(decoded * activation, 1)


@triton.jit
def _ordered_sum(partials, chunks, WARPS: tl.constexpr, CHUNKS: tl.constexpr):
    if WARPS == 1:
        total = 0.0
        for i in tl.static_range(CHUNKS):
            total += tl.sum(tl.where(chunks == i, partials, 0.0), 0)
    else:
        shared = tle.gpu.alloc((triton.next_power_of_2(CHUNKS),), tl.float32)
        tl.store(tle.gpu.local_ptr(shared, (chunks,)), partials)
        tl.debug_barrier()
        total = 0.0
        for i in tl.static_range(CHUNKS):
            total += tl.load(tle.gpu.local_ptr(shared, (i,)))
    return total


@triton.jit
def _prepare_gates(projection_input, b_weight, a_weight, a_log, dt_bias, gate_scratch,
                   head, WARPS: tl.constexpr, BETA: tl.constexpr, DECAY: tl.constexpr,
                   PROJ_K: tl.constexpr, VALUE_HEADS: tl.constexpr):
    CHUNKS: tl.constexpr = PROJ_K // 128
    CHUNK_TILE: tl.constexpr = triton.next_power_of_2(CHUNKS)
    layout: tl.constexpr = tle.gpu.BlockEncoding([1, 1], [1, 32], [WARPS, 1], [1, 0])
    chunks = tle.gpu.set_layout(tl.arange(0, CHUNK_TILE), tle.gpu.SlicedEncoding(1, layout))
    lanes = tle.gpu.set_layout(tl.arange(0, 128), tle.gpu.SlicedEncoding(0, layout))
    active = chunks[:, None] < CHUNKS
    values = tl.load(projection_input + chunks[:, None] * 128 + lanes[None, :], active, 0).reshape(CHUNK_TILE, 4, 32)

    scale = tl.max(tl.abs(values), 2) * (1.0 / 127.0)
    inverse = tl.where(scale > 0.0, tl.div_rn(1.0, scale), 0.0)
    quantized = libdevice.round(values * inverse[:, :, None])
    activation = (quantized * scale.to(tl.float16).to(tl.float32)[:, :, None]).reshape(CHUNK_TILE, 128)
    activation = tle.gpu.set_layout(activation, layout)
    if BETA:
        beta = _ordered_sum(
            _projection_partials(b_weight, head, chunks, lanes, activation, PROJ_K), chunks, WARPS, CHUNKS
        )
        tl.store(gate_scratch + head, tl.sigmoid(beta))
    if DECAY:
        a = _ordered_sum(_projection_partials(a_weight, head, chunks, lanes, activation, PROJ_K), chunks, WARPS, CHUNKS)
        exponent = a + tl.load(dt_bias + head)
        softplus = tl.where(exponent > 20.0, exponent, libdevice.log1p(libdevice.exp(exponent)))
        decay = libdevice.exp(-libdevice.exp(tl.load(a_log + head)) * softplus)
        tl.store(gate_scratch + VALUE_HEADS + head, decay)


@triton.jit
def _prepare_qk(
    qkv, qk_norm_scratch, head, EPS: tl.constexpr, WARPS: tl.constexpr, KEY_HEADS: tl.constexpr, KEY_DIM: tl.constexpr
):
    lane_layout: tl.constexpr = tle.gpu.SlicedEncoding(0, tle.gpu.BlockEncoding(
        [1, 1], [1, 32], [WARPS, 1], [1, 0]))
    lanes = tle.gpu.set_layout(tl.arange(0, KEY_DIM), lane_layout)
    idx = head * KEY_DIM + lanes
    values = _normalize_qk_exact(tl.load(qkv + idx), EPS)
    values *= tl.where(head < KEY_HEADS, KEY_DIM ** -0.5, 1.0)
    tl.store(qk_norm_scratch + idx, values)


@triton.jit
def whole_head_sm90_prep_v4(qkv, projection_input, b_weight, a_weight, a_log, dt_bias,
                           qk_norm_scratch, gate_scratch, task, QK_EPS: tl.constexpr,
                           GRID: tl.constexpr, WARPS: tl.constexpr,
                              KEY_HEADS: tl.constexpr = 16, VALUE_HEADS: tl.constexpr = 32,
                              KEY_DIM: tl.constexpr = 128, VALUE_DIM: tl.constexpr = 128,
                              PROJ_K: tl.constexpr = 2048):
    if GRID == VALUE_HEADS and 2 * KEY_HEADS == VALUE_HEADS:
        _prepare_qk(qkv, qk_norm_scratch, task, QK_EPS, WARPS, KEY_HEADS, KEY_DIM)
        _prepare_gates(projection_input, b_weight, a_weight, a_log, dt_bias, gate_scratch,
                       task, WARPS, True, True, PROJ_K, VALUE_HEADS)
    elif GRID == VALUE_HEADS + 2 * KEY_HEADS:
        if task < VALUE_HEADS:
            _prepare_gates(projection_input, b_weight, a_weight, a_log, dt_bias, gate_scratch,
                           task, WARPS, True, True, PROJ_K, VALUE_HEADS)
        else:
            _prepare_qk(qkv, qk_norm_scratch, task - VALUE_HEADS, QK_EPS, WARPS, KEY_HEADS, KEY_DIM)
    else:
        tl.static_assert(GRID == 2 * VALUE_HEADS + 2 * KEY_HEADS)
        if task < VALUE_HEADS:
            _prepare_gates(projection_input, b_weight, a_weight, a_log, dt_bias, gate_scratch,
                           task, WARPS, True, False, PROJ_K, VALUE_HEADS)
        elif task < 2 * VALUE_HEADS:
            _prepare_gates(projection_input, b_weight, a_weight, a_log, dt_bias, gate_scratch,
                           task - VALUE_HEADS, WARPS, False, True, PROJ_K, VALUE_HEADS)
        else:
            _prepare_qk(qkv, qk_norm_scratch, task - 2 * VALUE_HEADS, QK_EPS, WARPS, KEY_HEADS, KEY_DIM)


@triton.jit
def whole_head_sm90_core_v4(qkv, qk_norm_scratch, gate_scratch, state, core_scratch, task,
                           GRID: tl.constexpr, WARPS: tl.constexpr, EVICTION: tl.constexpr = "",
                              KEY_HEADS: tl.constexpr = 16, VALUE_HEADS: tl.constexpr = 32,
                              KEY_DIM: tl.constexpr = 128, VALUE_DIM: tl.constexpr = 128,
                              PROJ_K: tl.constexpr = 2048):
    ROWS: tl.constexpr = (VALUE_HEADS * VALUE_DIM) // GRID
    state_layout: tl.constexpr = tle.gpu.BlockEncoding([ROWS // WARPS, 4], [1, 32], [WARPS, 1], [1, 0])
    rows = task * ROWS + tle.gpu.set_layout(tl.arange(0, ROWS), tle.gpu.SlicedEncoding(1, state_layout))
    keys = tle.gpu.set_layout(tl.arange(0, KEY_DIM), tle.gpu.SlicedEncoding(0, state_layout))
    head = task // (GRID // VALUE_HEADS)
    state_ptr = state + rows[:, None] * KEY_DIM + keys[None, :]
    previous = tl.load(state_ptr, eviction_policy=EVICTION)
    query_ptr = qk_norm_scratch + (head % KEY_HEADS) * KEY_DIM + keys
    query = tl.load(query_ptr)
    key = tl.load(query_ptr + KEY_HEADS * KEY_DIM)
    beta = tl.load(gate_scratch + head)
    decay = tl.load(gate_scratch + VALUE_HEADS + head)
    value = tl.load(qkv + 2 * KEY_HEADS * KEY_DIM + rows)

    decayed = previous * decay
    delta = (value - tl.sum(decayed * key[None, :], 1)) * beta
    updated = decayed + delta[:, None] * key[None, :]
    tl.store(state_ptr, updated)
    tl.store(core_scratch + rows, tl.sum(updated * query[None, :], 1))


@triton.jit
def whole_head_sm90_norm_v4(core_scratch, z, norm_weight, result, task, EPS: tl.constexpr,
                           GRID: tl.constexpr, WARPS: tl.constexpr,
                              KEY_HEADS: tl.constexpr = 16, VALUE_HEADS: tl.constexpr = 32,
                              KEY_DIM: tl.constexpr = 128, VALUE_DIM: tl.constexpr = 128,
                              PROJ_K: tl.constexpr = 2048):
    tl.static_assert(GRID == VALUE_HEADS and WARPS == 1)
    layout: tl.constexpr = tle.gpu.BlockEncoding([4], [32], [1], [0])
    lane = tle.gpu.set_layout(tl.arange(0, VALUE_DIM), layout)
    idx = task * VALUE_DIM + lane
    core = tl.load(core_scratch + idx)
    rms = tl.rsqrt(tl.sum(core * core, 0) * (1.0 / VALUE_DIM) + EPS)
    weight = tl.load(norm_weight + lane)
    gate = tl.sigmoid(tl.load(z + idx))
    tl.store(result + idx, core * rms * weight * gate)


@triton.jit
def prep_v4(qkv, projection_input, b_weight, a_weight, a_log, dt_bias, qk_norm_scratch,
            gate_scratch, QK_EPS: tl.constexpr, GRID: tl.constexpr, WARPS: tl.constexpr):
    whole_head_sm90_prep_v4(qkv, projection_input, b_weight, a_weight, a_log, dt_bias,
                           qk_norm_scratch, gate_scratch, tl.program_id(0), QK_EPS, GRID, WARPS)


@triton.jit
def core_v4(qkv, qk_norm_scratch, gate_scratch, state, core_scratch, GRID: tl.constexpr,
            WARPS: tl.constexpr, EVICTION: tl.constexpr = ""):
    whole_head_sm90_core_v4(qkv, qk_norm_scratch, gate_scratch, state, core_scratch,
                           tl.program_id(0), GRID, WARPS, EVICTION)


@triton.jit
def norm_v4(core_scratch, z, norm_weight, result, EPS: tl.constexpr, GRID: tl.constexpr, WARPS: tl.constexpr):
    whole_head_sm90_norm_v4(core_scratch, z, norm_weight, result, tl.program_id(0), EPS, GRID, WARPS)


@triton.jit
def _sm90_load4(ptr, MODIFIER: tl.constexpr):
    return tl.inline_asm_elementwise(
        "ld.global" + MODIFIER + ".v4.f32 {$0, $1, $2, $3}, [$4];",
        constraints="=f,=f,=f,=f,l", args=[ptr],
        dtype=(tl.float32, tl.float32, tl.float32, tl.float32),
        is_pure=MODIFIER == ".nc", pack=1,
    )


@triton.jit
def _sm90_load_nc(ptr):
    return tl.inline_asm_elementwise(
        "ld.global.nc.f32 $0, [$1];", constraints="=f,l",
        args=[ptr], dtype=tl.float32, is_pure=True, pack=1,
    )


@triton.jit
def _prep_load4(ptr, aligned):
    if aligned:
        values = _sm90_load4(ptr, ".nc")
    else:
        values = _sm90_load_nc(ptr), _sm90_load_nc(ptr + 1), _sm90_load_nc(ptr + 2), _sm90_load_nc(ptr + 3)
    return values


@triton.jit
def _qk_shuffle(value, source):
    return tl.inline_asm_elementwise(
        "shfl.sync.idx.b32 $0, $1, $2, 31, -1;", "=r,r,r",
        [value, source], dtype=tl.float32, is_pure=True, pack=1,
    )


@triton.jit
def _qk_exchange(a, b, lane, BIT: tl.constexpr):
    first = (lane & BIT) == 0
    exchanged = _qk_shuffle(tl.where(first, b, a), lane ^ BIT)
    return tl.where(first, a, exchanged), tl.where(first, exchanged, b)


@triton.jit
def normalized_qk_v5(a, b, c, d, lane, EPS: tl.constexpr):
    # Transpose the squared values inside the warp to match v4's
    # strided lane ownership and FP32 addition order.
    aa, bb = _qk_exchange(a * a, b * b, lane, 8)
    cc, dd = _qk_exchange(c * c, d * d, lane, 8)
    aa, cc = _qk_exchange(aa, cc, lane, 16)
    bb, dd = _qk_exchange(bb, dd, lane, 16)
    ss = _qk_shuffle(((aa + bb) + cc) + dd, (lane & 3) * 8 + (lane >> 2))
    for shift in tl.static_range(5):
        ss += _iq4_xor(ss, 16 >> shift)
    length = tl.sqrt(ss + EPS)
    return tl.div_rn(a, length), tl.div_rn(b, length), tl.div_rn(c, length), tl.div_rn(d, length)


@triton.jit
def _prepare_qk_v5(qkv, scratch, head, EPS: tl.constexpr, WARPS: tl.constexpr):
    layout: tl.constexpr = tle.gpu.BlockEncoding([1], [32], [WARPS], [0])
    lane = tle.gpu.set_layout(tl.arange(0, 32), layout)
    thread = tl.inline_asm_elementwise("mov.u32 $0, %tid.x;", "=r", [], tl.int32, True, 1)
    if thread < 32:
        idx = head * 128 + lane * 4
        a, b, c, d = _prep_load4(qkv + idx, (qkv.to(tl.uint64) & 15) == 0)
        a, b, c, d = normalized_qk_v5(a, b, c, d, lane, EPS)
        factor = tl.where(head < 16, 128.0 ** -0.5, 1.0)
        tl.inline_asm_elementwise(
            "st.global.v4.f32 [$1], {$2, $3, $4, $5}; mov.u32 $0, 0;",
            "=r,l,f,f,f,f",
            [(scratch + idx).to(tl.uint64), a * factor, b * factor, c * factor, d * factor],
            dtype=tl.int32, is_pure=False, pack=1,
        )


@triton.jit
def _quantize_prep_v5(source, codes, scales, WARPS: tl.constexpr):
    layout: tl.constexpr = tle.gpu.BlockEncoding([1, 1], [4, 8], [WARPS, 1], [1, 0])
    batch: tl.constexpr = 16 * WARPS if WARPS < 4 else 64
    group_id = tle.gpu.set_layout(tl.arange(0, batch), tle.gpu.SlicedEncoding(1, layout))[:, None]
    lane = tle.gpu.set_layout(tl.arange(0, 8), tle.gpu.SlicedEncoding(0, layout))[None, :]
    slot = ((lane & 2) << 1) | ((lane & 4) >> 1) | (lane & 1)
    for first in tl.range(0, 64, batch, loop_unroll_factor=1):
        group = group_id + first
        a, b, c, d = _prep_load4(source + group * 32 + lane * 4, (source.to(tl.uint64) & 15) == 0)
        maximum = tl.maximum(tl.maximum(tl.abs(a), tl.abs(b)), tl.maximum(tl.abs(c), tl.abs(d)))
        for shift in tl.static_range(3):
            maximum = tl.maximum(maximum, _iq4_xor(maximum, 4 >> shift))
        scale = maximum * (1.0 / 127.0)
        inverse = tl.where(scale > 0.0, tl.div_rn(1.0, scale), 0.0)
        q0 = libdevice.round(a * inverse).to(tl.int32)
        q1 = libdevice.round(b * inverse).to(tl.int32)
        q2 = libdevice.round(c * inverse).to(tl.int32)
        q3 = libdevice.round(d * inverse).to(tl.int32)
        word = tl.inline_asm_elementwise(
            """{
            .reg .b32 lo, hi;
            prmt.b32 lo, $1, $2, 0x0040;
            prmt.b32 hi, $3, $4, 0x0040;
            prmt.b32 $0, lo, hi, 0x5410;
            }""",
            "=r,r,r,r,r", [q0, q1, q2, q3], dtype=tl.uint32, is_pure=True, pack=1,
        )
        other = _iq4_xor(word, 1)
        tl.inline_asm_elementwise(
            """{
            .reg .pred words, scale;
            setp.eq.u32 words, $6, 0;
            setp.eq.u32 scale, $7, 0;
            @words st.shared.v2.u32 [$1], {$3, $4};
            @scale st.shared.b32 [$2], $5;
            mov.u32 $0, 0;
            }""",
            "=r,l,l,r,r,f,r,r",
            [(codes + group * 8 + slot).to(tl.uint64), (scales + group).to(tl.uint64),
             word, other, scale.to(tl.float16).to(tl.float32), lane & 1, lane],
            dtype=tl.int32, is_pure=False, pack=1,
        )


@triton.jit
def _prep_weight_pair(ptr):
    # IQ4_XS rows and blocks are only guaranteed to be four-byte aligned.
    return tl.inline_asm_elementwise(
        """{
        .reg .b64 next;
        add.u64 next, $2, 4;
        ld.global.nc.u32 $0, [$2];
        ld.global.nc.u32 $1, [next];
        }""",
        "=r,=r,l", [ptr], dtype=(tl.uint32, tl.uint32), is_pure=True, pack=1,
    )


@triton.jit
def _prep_weight_pair_aligned(ptr):
    return tl.inline_asm_elementwise(
        "ld.global.nc.v2.u32 {$0, $1}, [$2];",
        "=r,=r,l", [ptr], dtype=(tl.uint32, tl.uint32), is_pure=False, pack=1,
    )


@triton.jit
def _prep_fetch_k128(row, block, part, aligned8):
    address = row + block * 136
    payload = address + 8 + part * 8
    if aligned8:
        s0, s1 = _prep_weight_pair_aligned(address)
        w0, w1 = _prep_weight_pair_aligned(payload)
    else:
        s0, s1 = _prep_weight_pair(address)
        w0, w1 = _prep_weight_pair(payload)
    return s0, s1, w0, w1


@triton.jit
def _prep_dot_k128(weights, block, part, codes, scales):
    s0, s1, w0, w1 = weights
    group = block * 8 + (part >> 1)
    x0, x1, x2, x3 = _iq4_activation_half(codes, group, part & 1)
    tables = (0xbfad9881, 0xf6eaddcf, 0x26190d01, 0x71594535)
    dot, weight_scale = _iq4_dot_half(s0, s1, w0, w1, part >> 1, x0, x1, x2, x3, tables)
    return _iq4_fold_k128(dot, (weight_scale, tl.load(scales + group)))


@triton.jit
def _prep_fold_pair(total, pair):
    for lane in tl.static_range(0, 32, 8):
        total += _iq4_broadcast(pair, lane)
    return total


@triton.jit
def _prep_write_gate(total, a_log, dt_bias, gate_scratch, head, gate):
    if gate == 0:
        output = tl.sigmoid(total)
    else:
        exponent = total + tl.load(dt_bias + head)
        softplus = tl.where(exponent > 20.0, exponent, libdevice.log1p(libdevice.exp(exponent)))
        output = libdevice.exp(-libdevice.exp(tl.load(a_log + head)) * softplus)
    # The caller selects the writer lane. A scalar tl.store would additionally
    # restrict the write to the first thread of the CTA.
    tl.inline_asm_elementwise(
        "st.global.f32 [$1], $2; mov.u32 $0, 0;",
        "=r,l,f", [(gate_scratch + gate * 32 + head).to(tl.uint64), output],
        dtype=tl.int32, is_pure=False, pack=1,
    )


@triton.jit
def _prepare_gates_v5(projection, b_weight, a_weight, a_log, dt_bias, gate_scratch,
                      head, only_gate, WARPS: tl.constexpr, GATES: tl.constexpr):
    WARPS_PER_GATE: tl.constexpr = WARPS // GATES
    PAIRS: tl.constexpr = 4 // WARPS_PER_GATE
    layout: tl.constexpr = tle.gpu.BlockEncoding([1, 1], [1, 32], [WARPS, 1], [1, 0])
    warp = tle.gpu.set_layout(tl.arange(0, WARPS), tle.gpu.SlicedEncoding(1, layout))[:, None]
    lane = tle.gpu.set_layout(tl.arange(0, 32), tle.gpu.SlicedEncoding(0, layout))[None, :]
    thread = tl.inline_asm_elementwise("mov.u32 $0, %tid.x;", "=r", [], tl.int32, True, 1)
    gate = warp // WARPS_PER_GATE if GATES == 2 else only_gate
    thread_gate = thread // (32 * WARPS_PER_GATE) if GATES == 2 else only_gate
    warp_in_gate = warp % WARPS_PER_GATE
    thread_in_gate = thread % (32 * WARPS_PER_GATE)

    b_row = b_weight + head * 1088
    a_row = a_weight + head * 1088
    row = tl.where(gate == 0, b_row, a_row)
    # Each block and packed payload starts at an eight-byte offset from its row.
    # For a two-gate CTA both rows must support the vector load.
    alignment = b_row.to(tl.uint64) | a_row.to(tl.uint64) if GATES == 2 else row.to(tl.uint64)
    aligned8 = (alignment & 7) == 0
    block = warp_in_gate * (2 * PAIRS) + (lane >> 4)
    part = lane & 15
    pending = _prep_fetch_k128(row, block, part, aligned8)

    code_mem = tle.gpu.alloc((512,), tl.uint32, nv_mma_shared_layout=False)
    scale_mem = tle.gpu.alloc((64,), tl.float32, nv_mma_shared_layout=False)
    codes = tle.gpu.local_ptr(code_mem, (0,))
    scales = tle.gpu.local_ptr(scale_mem, (0,))
    _quantize_prep_v5(projection, codes, scales, WARPS)
    tl.debug_barrier()

    if WARPS_PER_GATE == 1:
        total = tle.gpu.set_layout(tl.full((WARPS, 32), 0.0, tl.float32), layout)
        for pair in tl.static_range(PAIRS):
            weights = pending
            if pair + 1 < PAIRS:
                pending = _prep_fetch_k128(row, block + 2 * (pair + 1), part, aligned8)
            partial = _prep_dot_k128(weights, block + 2 * pair, part, codes, scales)
            total = _prep_fold_pair(total, partial)
        totals_mem = tle.gpu.alloc((2,), tl.float32, nv_mma_shared_layout=False)
        tl.store(tle.gpu.local_ptr(totals_mem, (gate + lane * 0,)), total, lane == 0)
        if thread_in_gate == 0:
            _prep_write_gate(tl.load(tle.gpu.local_ptr(totals_mem, (thread_gate,))),
                             a_log, dt_bias, gate_scratch, head, thread_gate)
    elif WARPS_PER_GATE == 2:
        following = _prep_fetch_k128(row, block + 2, part, aligned8)
        first_pair = _prep_dot_k128(pending, block, part, codes, scales)
        second_pair = _prep_dot_k128(following, block + 2, part, codes, scales)
        merge_mem = tle.gpu.alloc((2,), tl.float32, nv_mma_shared_layout=False)
        merge = tle.gpu.local_ptr(merge_mem, (0,)) + gate
        if thread_in_gate < 32:
            total = _prep_fold_pair(_prep_fold_pair(0.0, first_pair), second_pair)
            tl.store(merge + lane * 0, total, (warp_in_gate == 0) & (lane == 0))
        tl.debug_barrier()
        if thread_in_gate >= 32:
            total = _prep_fold_pair(_prep_fold_pair(tl.load(merge) + lane * 0.0, first_pair), second_pair)
            tl.store(merge + lane * 0, total, (warp_in_gate == 1) & (lane == 0))
        if thread_in_gate == 32:
            _prep_write_gate(tl.load(tle.gpu.local_ptr(merge_mem, (thread_gate,))),
                             a_log, dt_bias, gate_scratch, head, thread_gate)
    else:
        # Four warps own four successive K128 chunks each. The writer folds
        # the individual partials in ascending order across all four warps.
        partial = _prep_dot_k128(pending, block, part, codes, scales)
        partial_mem = tle.gpu.alloc((32,), tl.float32, nv_mma_shared_layout=False)
        chunks = gate * 16 + block * 2 + ((lane & 15) >> 3)
        tl.store(tle.gpu.local_ptr(partial_mem, (chunks,)), partial, (lane & 7) == 0)
        tl.debug_barrier()
        if thread_in_gate == 0:
            total = 0.0
            for chunk in tl.static_range(16):
                total += tl.load(tle.gpu.local_ptr(partial_mem, (thread_gate * 16 + chunk,)))
            _prep_write_gate(total, a_log, dt_bias, gate_scratch, head, thread_gate)


@triton.jit
def whole_head_sm90_prep_v5(qkv, projection_input, b_weight, a_weight, a_log, dt_bias,
                           qk_norm_scratch, gate_scratch, task, QK_EPS: tl.constexpr,
                           GRID: tl.constexpr, WARPS: tl.constexpr,
                              KEY_HEADS: tl.constexpr = 16, VALUE_HEADS: tl.constexpr = 32,
                              KEY_DIM: tl.constexpr = 128, VALUE_DIM: tl.constexpr = 128,
                              PROJ_K: tl.constexpr = 2048, PREPROJECTED: tl.constexpr = False):
    if PREPROJECTED:
        if task < VALUE_HEADS:
            beta = tl.sigmoid(tl.load(b_weight + task))
            exponent = tl.load(a_weight + task) + tl.load(dt_bias + task)
            softplus = tl.where(exponent > 20.0, exponent, libdevice.log1p(libdevice.exp(exponent)))
            decay = libdevice.exp(-libdevice.exp(tl.load(a_log + task)) * softplus)
            tl.store(gate_scratch + task, beta)
            tl.store(gate_scratch + VALUE_HEADS + task, decay)
        elif task < VALUE_HEADS + 2 * KEY_HEADS:
            _prepare_qk_v5(qkv, qk_norm_scratch, task - VALUE_HEADS, QK_EPS, WARPS)
    elif KEY_HEADS != 16 or VALUE_HEADS != 32 or KEY_DIM != 128 or PROJ_K != 2048:
        whole_head_sm90_prep_v4(qkv, projection_input, b_weight, a_weight, a_log, dt_bias,
                               qk_norm_scratch, gate_scratch, task, QK_EPS, GRID, WARPS,
                               KEY_HEADS, VALUE_HEADS, KEY_DIM, VALUE_DIM, PROJ_K)
    else:
        tl.static_assert(GRID == 32 or GRID == 64 or GRID == 96)
        tl.static_assert(WARPS == 4 or (WARPS == 2 and GRID != 96) or (WARPS == 8 and GRID == 64))
        if GRID == 32:
            _prepare_qk_v5(qkv, qk_norm_scratch, task, QK_EPS, WARPS)
            _prepare_gates_v5(projection_input, b_weight, a_weight, a_log, dt_bias, gate_scratch, task, 0, WARPS, 2)
        elif GRID == 64:
            if task < 32:
                _prepare_gates_v5(projection_input, b_weight, a_weight, a_log, dt_bias, gate_scratch, task, 0, WARPS, 2)
            else:
                _prepare_qk_v5(qkv, qk_norm_scratch, task - 32, QK_EPS, WARPS)
        else:
            if task < 64:
                _prepare_gates_v5(projection_input, b_weight, a_weight, a_log, dt_bias, gate_scratch,
                                  task % 32, task // 32, WARPS, 1)
            else:
                _prepare_qk_v5(qkv, qk_norm_scratch, task - 64, QK_EPS, WARPS)


@triton.jit
def prep_v5(qkv, projection_input, b_weight, a_weight, a_log, dt_bias, qk_norm_scratch,
            gate_scratch, QK_EPS: tl.constexpr, GRID: tl.constexpr, WARPS: tl.constexpr):
    whole_head_sm90_prep_v5(qkv, projection_input, b_weight, a_weight, a_log, dt_bias,
                           qk_norm_scratch, gate_scratch, tl.program_id(0), QK_EPS, GRID, WARPS)


@triton.jit
def _sm90_row_layout(task, GRID: tl.constexpr, WARPS: tl.constexpr, VALUE_HEADS: tl.constexpr, VALUE_DIM: tl.constexpr):
    ROWS: tl.constexpr = (VALUE_HEADS * VALUE_DIM) // GRID
    ROWS_PER_WARP: tl.constexpr = ROWS // WARPS
    tl.static_assert(ROWS % WARPS == 0)
    tl.static_assert(ROWS_PER_WARP == 1 or ROWS_PER_WARP == 2 or ROWS_PER_WARP == 4)
    layout: tl.constexpr = tle.gpu.BlockEncoding([ROWS_PER_WARP, 1], [1, 32], [WARPS, 1], [1, 0])
    rows = task.to(tl.int32) * ROWS + tle.gpu.set_layout(
        tl.arange(0, ROWS), tle.gpu.SlicedEncoding(1, layout))
    lane = tle.gpu.set_layout(tl.arange(0, 32), tle.gpu.SlicedEncoding(0, layout))
    return rows, lane


@triton.jit
def whole_head_sm90_state_load_v5(state, task, GRID: tl.constexpr, WARPS: tl.constexpr,
                                 LOAD_MODIFIER: tl.constexpr, KEY_DIM: tl.constexpr = 128,
                                 VALUE_HEADS: tl.constexpr = 32, VALUE_DIM: tl.constexpr = 128):
    if KEY_DIM != 128:
        return state, ()

    rows, lane = _sm90_row_layout(task, GRID, WARPS, VALUE_HEADS, VALUE_DIM)
    # The ABI validates full-state slabs and the lane owns four contiguous keys.
    state_ptr = state + rows[:, None] * 128 + lane[None, :] * 4
    return state_ptr, _sm90_load4(state_ptr, LOAD_MODIFIER)


@triton.jit
def whole_head_sm90_core_v5(qkv, qk_norm_scratch, gate_scratch, core_scratch, state_ptr,
                           previous, task, GRID: tl.constexpr, WARPS: tl.constexpr,
                           STORE_MODIFIER: tl.constexpr,
                              KEY_HEADS: tl.constexpr = 16, VALUE_HEADS: tl.constexpr = 32,
                              KEY_DIM: tl.constexpr = 128, VALUE_DIM: tl.constexpr = 128,
                              PROJ_K: tl.constexpr = 2048, GROUPED: tl.constexpr = False):
    if KEY_DIM != 128:
        whole_head_sm90_core_v4(qkv, qk_norm_scratch, gate_scratch, state_ptr,
                                core_scratch, task, GRID, WARPS, "",
                                KEY_HEADS, VALUE_HEADS, KEY_DIM, VALUE_DIM, PROJ_K)
    else:
        rows, lane = _sm90_row_layout(task, GRID, WARPS, VALUE_HEADS, VALUE_DIM)
        head = task.to(tl.int32) // (GRID // VALUE_HEADS)
        key_head = head // (VALUE_HEADS // KEY_HEADS) if GROUPED else head % KEY_HEADS
        query_ptr = qk_norm_scratch + key_head * KEY_DIM + lane * 4
        q0, q1, q2, q3 = _sm90_load4(query_ptr, ".nc")
        k0, k1, k2, k3 = _sm90_load4(query_ptr + KEY_HEADS * KEY_DIM, ".nc")
        beta = _sm90_load_nc(gate_scratch + head)
        decay = _sm90_load_nc(gate_scratch + VALUE_HEADS + head)
        value = _sm90_load_nc(qkv + 2 * KEY_HEADS * KEY_DIM + rows)
        p0, p1, p2, p3 = previous
        s0, s1, s2, s3 = p0 * decay, p1 * decay, p2 * decay, p3 * decay
        k0, k1, k2, k3 = k0[None, :], k1[None, :], k2[None, :], k3[None, :]
        # Preserve v4's left-to-right register sum before the warp reduction.
        prediction = tl.sum(((s0 * k0 + s1 * k1) + s2 * k2) + s3 * k3, 1)
        delta = ((value - prediction) * beta)[:, None]
        u0, u1, u2, u3 = s0 + delta * k0, s1 + delta * k1, s2 + delta * k2, s3 + delta * k3
        tl.inline_asm_elementwise(
            "st.global" + STORE_MODIFIER + ".v4.f32 [$1], {$2, $3, $4, $5};",
            constraints="=r,l,f,f,f,f", args=[state_ptr.to(tl.uint64), u0, u1, u2, u3],
            dtype=tl.int32, is_pure=False, pack=1,
        )
        output = tl.sum(((u0 * q0[None, :] + u1 * q1[None, :]) + u2 * q2[None, :])
                        + u3 * q3[None, :], 1)
        tl.store(core_scratch + rows, output)


@triton.jit(do_not_specialize=["layer", "record"])
def core_v5(state, layer, workspace, offsets, record, GRID: tl.constexpr, WARPS: tl.constexpr,
            LOAD_MODIFIER: tl.constexpr, STORE_MODIFIER: tl.constexpr,
            QKV_OFFSET: tl.constexpr = 0, QK_OFFSET: tl.constexpr = 8192,
            GATE_OFFSET: tl.constexpr = 12288, CORE_OFFSET: tl.constexpr = 12352):
    task = tl.program_id(0)
    ptr, previous = whole_head_sm90_state_load_v5(
        state + layer.to(tl.int64) * 524288, task, GRID, WARPS, LOAD_MODIFIER)
    byte_offset = tl.load(offsets + record)
    base = (workspace.to(tl.pointer_type(tl.uint8)) + byte_offset).to(tl.pointer_type(tl.float32))
    whole_head_sm90_core_v5(base + QKV_OFFSET, base + QK_OFFSET,
                            base + GATE_OFFSET, base + CORE_OFFSET,
                            ptr, previous, task, GRID, WARPS, STORE_MODIFIER)


@triton.jit
def _sm90_sigmoid_v5(value):
    return tl.inline_asm_elementwise(
        """{
        .reg .f32 t, e, d;
        mul.rn.f32 t, $1, -1.4426950408889634;
        ex2.approx.ftz.f32 e, t;
        add.rn.f32 d, e, 1.0;
        div.full.f32 $0, 1.0, d;
        }""",
        "=f,f", [value], dtype=tl.float32, is_pure=True, pack=1,
    )


@triton.jit
def _store_norm_q8(result, task, lane, r0, r1, r2, r3, WIDTH: tl.constexpr):
    maximum = tl.maximum(tl.maximum(tl.abs(r0), tl.abs(r1)), tl.maximum(tl.abs(r2), tl.abs(r3)))
    # Eight lanes hold the 32 consecutive values of one quantization group.
    for offset in tl.static_range(3):
        peer = tl.inline_asm_elementwise(
            "shfl.sync.bfly.b32 $0, $1, $2, 31, -1;",
            "=f,f,r", [maximum, 1 << offset], tl.float32, is_pure=True, pack=1,
        )
        maximum = tl.maximum(maximum, peer)
    scale = maximum * (1.0 / 127.0)
    divisor = tl.where(scale > 0.0, scale, 1.0)
    q0 = libdevice.round(r0 / divisor).to(tl.int8).to(tl.uint8).to(tl.uint32)
    q1 = libdevice.round(r1 / divisor).to(tl.int8).to(tl.uint8).to(tl.uint32)
    q2 = libdevice.round(r2 / divisor).to(tl.int8).to(tl.uint8).to(tl.uint32)
    q3 = libdevice.round(r3 / divisor).to(tl.int8).to(tl.uint8).to(tl.uint32)
    codes = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24)
    tl.store(result.to(tl.pointer_type(tl.uint32)) + task * 32 + lane // 4, codes)
    scales = (result + WIDTH).to(tl.pointer_type(tl.float32))
    tl.store(scales + task * 4 + lane // 32, scale.to(tl.float16).to(tl.float32), lane % 32 == 0)


@triton.jit
def whole_head_sm90_norm_v5(core_scratch, z, norm_weight, result, task, EPS: tl.constexpr,
                           GRID: tl.constexpr, WARPS: tl.constexpr,
                           CORE_MODIFIER: tl.constexpr = "", Z_MODIFIER: tl.constexpr = "",
                              KEY_HEADS: tl.constexpr = 16, VALUE_HEADS: tl.constexpr = 32,
                              KEY_DIM: tl.constexpr = 128, VALUE_DIM: tl.constexpr = 128,
                              PROJ_K: tl.constexpr = 2048, Q8_1: tl.constexpr = False):
    if VALUE_DIM != 128:
        tl.static_assert(not Q8_1)
        whole_head_sm90_norm_v4(core_scratch, z, norm_weight, result, task, EPS, GRID, WARPS,
                                KEY_HEADS, VALUE_HEADS, KEY_DIM, VALUE_DIM, PROJ_K)
    else:
        tl.static_assert(GRID == VALUE_HEADS and WARPS == 1)
        layout: tl.constexpr = tle.gpu.BlockEncoding([1], [32], [1], [0])
        lane = tle.gpu.set_layout(tl.arange(0, 32), layout) * 4
        idx = task * 128 + lane
        c0, c1, c2, c3 = _sm90_load4(core_scratch + idx, CORE_MODIFIER)
        w0, w1, w2, w3 = _sm90_load4(norm_weight + lane, ".nc")
        z0, z1, z2, z3 = _sm90_load4(z + idx, Z_MODIFIER)
        rms = tl.rsqrt(tl.sum(((c0 * c0 + c1 * c1) + c2 * c2) + c3 * c3, 0) * (1.0 / 128.0) + EPS)
        r0 = c0 * rms * w0 * _sm90_sigmoid_v5(z0)
        r1 = c1 * rms * w1 * _sm90_sigmoid_v5(z1)
        r2 = c2 * rms * w2 * _sm90_sigmoid_v5(z2)
        r3 = c3 * rms * w3 * _sm90_sigmoid_v5(z3)
        if Q8_1:
            _store_norm_q8(result, task, lane, r0, r1, r2, r3, VALUE_HEADS * VALUE_DIM)
        else:
            tl.inline_asm_elementwise(
                "st.global.v4.f32 [$1], {$2, $3, $4, $5}; mov.u32 $0, 0;",
                "=r,l,f,f,f,f", [(result + idx).to(tl.uint64), r0, r1, r2, r3],
                dtype=tl.int32, is_pure=False, pack=1,
            )


@triton.jit
def norm_v5(core_scratch, z, norm_weight, result, EPS: tl.constexpr, GRID: tl.constexpr, WARPS: tl.constexpr,
            CORE_MODIFIER: tl.constexpr = "", Z_MODIFIER: tl.constexpr = ""):
    whole_head_sm90_norm_v5(core_scratch, z, norm_weight, result, tl.program_id(0), EPS, GRID, WARPS,
                            CORE_MODIFIER, Z_MODIFIER)
