# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
# Triton JIT parameters and constexpr names follow the generated launch ABI.
"""SM120 kernels for the routed Q8_1 and expert-bank ABI."""

import triton as tr
import triton.language as tl
from triton.experimental.tle.language import gpu

from flagmega.ir.bufferization.memory_pool import STAGE_SLOT_BYTES as DEFAULT_STAGE_SLOT_BYTES
from flagmega.runtime.backends.triton.kernels.nvidia.common.dp4a import dp4a
from flagmega.runtime.backends.triton.kernels.nvidia.sm120.iq4_xs_q8_1.common import E as WARP_ROWS
from flagmega.runtime.backends.triton.kernels.nvidia.sm120.iq4_xs_q8_1.common import packets as iq4_codes
from flagmega.runtime.memory import expert_cache

CACHE_HEADER = tl.constexpr(expert_cache.CACHE_HEADER)
COPY_MASK = tl.constexpr(expert_cache.COPY_MASK)
FIRST_SLOT = tl.constexpr(expert_cache.FIRST_SLOT)
HAND = tl.constexpr(expert_cache.HAND)
HITS = tl.constexpr(expert_cache.HITS)
MAX_SLOTS = tl.constexpr(expert_cache.MAX_SLOTS)
MISSES = tl.constexpr(expert_cache.MISSES)
REFERENCES = tl.constexpr(expert_cache.REFERENCES)
REFERENCE_WORDS = tl.constexpr(expert_cache.REFERENCE_WORDS)
SLOT_COUNT = tl.constexpr(expert_cache.SLOT_COUNT)
_COPY_LAYOUT = tl.constexpr(gpu.BlockEncoding([4], [32], [4], [0]))
_PERSISTENT_COPY_LAYOUT = tl.constexpr(gpu.BlockEncoding([4], [32], [8], [0]))
_NVFP4_WORD_K256 = tl.constexpr(gpu.BlockEncoding([1, 1], [1, 32], [4, 1], [1, 0]))
_NVFP4_VALUE_K256 = tl.constexpr(gpu.BlockEncoding([1, 8], [1, 32], [4, 1], [1, 0]))
_NVFP4_WORD_K512 = tl.constexpr(gpu.BlockEncoding([1, 2], [1, 32], [4, 1], [1, 0]))
_NVFP4_SCALE_K512 = tl.constexpr(gpu.BlockEncoding([1, 1], [1, 32], [4, 1], [1, 0]))
_NVFP4_VALUE_K512 = tl.constexpr(gpu.BlockEncoding([1, 16], [1, 32], [4, 1], [1, 0]))
_NVFP4_GATE_SUM = tl.constexpr(gpu.BlockEncoding([1, 1], [1, 32], [1, 4], [1, 0]))
_NVFP4_DOWN_SUM = tl.constexpr(gpu.BlockEncoding([1, 1], [4, 8], [1, 4], [0, 1]))


@tr.jit
def warp_coords():
    row = tl.broadcast_to(tl.arange(0, 4)[:, None], (4, 32))
    lane = tl.broadcast_to(tl.arange(0, 32)[None, :], (4, 32))
    return gpu.set_layout(row, WARP_ROWS), gpu.set_layout(lane, WARP_ROWS)


@tr.jit
def warp_add(value, delta, FTZ: tl.constexpr):
    if FTZ:
        mode: tl.constexpr = "add.rn.ftz.f32"
    else:
        mode: tl.constexpr = "add.rn.f32"
    return tl.inline_asm_elementwise(
        "{ .reg .b32 peer; shfl.sync.bfly.b32 peer,$1,$2,31,-1; " + mode + " $0,$1,peer; }",
        constraints="=f,f,r", args=[value, delta], dtype=tl.float32, is_pure=False, pack=1,
    )


@tr.jit
def store_q8_1_cuda_v1(x, Q, packet_index, lane):
    maximum = tl.abs(x)
    sum_x = x
    for i in tl.static_range(5):
        delta = 16 >> i
        maximum = tl.inline_asm_elementwise(
            "{ .reg .b32 peer; shfl.sync.bfly.b32 peer,$1,$2,31,-1; max.ftz.f32 $0,$1,peer; }",
            constraints="=f,f,r", args=[maximum, delta], dtype=tl.float32, is_pure=False, pack=1,
        )
        sum_x = warp_add(sum_x, delta, True)

    # Inputs are qualified for finite FP32 and finite FP16 contract headers.
    d, q = tl.inline_asm_elementwise(
        """{
        .reg .pred zero; .reg .f32 d,r,y,t;
        .reg .b32 bits,half; .reg .s32 q;
        setp.eq.ftz.f32 zero,$2,0f00000000;
        mov.b32 d,0; mov.s32 q,0;
        @zero bra DONE;
        mul.rn.ftz.f32 d,$2,0f3c010204;
        rcp.approx.ftz.f32 r,d;
        mul.rn.ftz.f32 y,r,$3;
        mov.b32 bits,y;
        and.b32 half,bits,0x80000000;
        or.b32 half,half,0x3f000000;
        add.rz.ftz.f32 t,y,half;
        cvt.rzi.ftz.s32.f32 q,t;
        DONE: mov.b32 $0,d; mov.s32 $1,q;
        }""",
        constraints="=f,=r,f,f", args=[maximum, x], dtype=(tl.float32, tl.int32),
        is_pure=True, pack=1,
    )
    offset = 36 * packet_index.to(tl.int64)
    header = tl.inline_asm_elementwise(
        "cvt.rn.f16x2.f32 $0,$2,$1;", constraints="=r,f,f", args=[d, sum_x],
        dtype=tl.uint32, is_pure=True, pack=1,
    )
    tl.store(Q.to(tl.pointer_type(tl.uint32)) + offset // 4, header, lane == 0)
    tl.store(Q + offset + 4 + lane, q.to(tl.uint8))


@tr.jit
def hidden_q8_cuda_v1(X, Q):
    warp, lane = warp_coords()
    group = 4 * tl.program_id(0).to(tl.int64) + warp
    x = gpu.set_layout(tl.load(X + 32 * group + lane), WARP_ROWS)
    store_q8_1_cuda_v1(x, Q, group, lane)


@tr.jit
def swiglu_cuda_fast(gate, up):
    # NVCC --use_fast_math lowers expf(-g) to EX2 with a scaled argument,
    # then uses a fast divide for g / (1 + expf(-g)).
    return tl.inline_asm_elementwise(
        """{
        .reg .f32 arg,e,den,s;
        mul.rn.ftz.f32 arg,$1,0fBFB8AA3B;
        ex2.approx.ftz.f32 e,arg;
        add.rn.ftz.f32 den,e,0f3F800000;
        div.approx.ftz.f32 s,$1,den;
        mul.rn.ftz.f32 $0,s,$2;
        }""",
        constraints="=f,f,f", args=[gate, up], dtype=tl.float32, is_pure=True, pack=1,
    )


@tr.jit
def swiglu_q8_cuda_v1(GateUp, Q, TOP_K: tl.constexpr = 8, INTERMEDIATE_DIM: tl.constexpr = 512):
    warp, lane = warp_coords()
    route = tl.program_id(1).to(tl.int64)
    group = 4 * tl.program_id(0).to(tl.int64) + warp
    pos = route * INTERMEDIATE_DIM + group * 32 + lane
    gate = gpu.set_layout(tl.load(GateUp + pos), WARP_ROWS)
    up = gpu.set_layout(tl.load(GateUp + TOP_K * INTERMEDIATE_DIM + pos), WARP_ROWS)
    store_q8_1_cuda_v1(swiglu_cuda_fast(gate, up), Q, route * (INTERMEDIATE_DIM // 32) + group, lane)


@tr.jit
def half_scale(ptr, active):
    bits = tl.load(ptr.to(tl.pointer_type(tl.uint16)), active, 0)
    return bits.to(tl.float16, bitcast=True).to(tl.float32)


@tr.jit
def u32(ptr, active):
    return tl.load(ptr.to(tl.pointer_type(tl.uint32)), active, 0)


@tr.jit
def b2_word(ptr, active):
    """A word at a naturally aligned halfword address, wholly in one block."""
    first = tl.load(ptr.to(tl.pointer_type(tl.uint16)), active, 0).to(tl.uint32)
    second = tl.load((ptr + 2).to(tl.pointer_type(tl.uint16)), active, 0).to(tl.uint32)
    return first | (second << 16)


@tr.jit
def iq3_signed(mag, sign):
    # Space four sign bits seven extra bits apart, then replicate their MSBs.
    sign_bytes = (sign & 15) * 0x10204080
    mask = tl.inline_asm_elementwise(
        "prmt.b32 $0,$1,0,0xba98;", constraints="=r,r", args=[sign_bytes],
        dtype=tl.uint32, is_pure=True, pack=1,
    )
    # No carry between bytes because all magnitudes are nonzero.
    return (mag ^ mask) + (mask & 0x01010101)


@tr.jit
def group_integer(W, X, g, LUT, active, FORMAT: tl.constexpr):
    g64 = g.to(tl.int64)
    integer = gpu.set_layout(tl.full((4, 32), 0, tl.int32), WARP_ROWS)
    if FORMAT == 21:
        qlo = W + 2 + 8 * g64
        qhi = tl.load(W + 66 + g64, active, 0).to(tl.uint32)
        signs = b2_word(W + 74 + 4 * g64, active)
        for pair in tl.static_range(0, 2):
            indices = b2_word(qlo + 4 * pair, active)
            for i in tl.static_range(4):
                quad = pair * 4 + i
                index = ((indices >> (8 * i)) & 255) | (((qhi >> quad) & 1) << 8)
                mag = tl.load(LUT + index, active, 0)
                w = iq3_signed(mag, signs >> (4 * quad))
                integer = dp4a(w, u32(X + 4 * quad, active), integer)
        scale_byte = tl.load(W + 106 + g64 // 2, active, 0).to(tl.int32)
        scale = 1 + 2 * ((scale_byte >> (4 * (g % 2))) & 15)
        return integer * scale
    elif FORMAT == 23:
        for j in tl.static_range(4):
            packed = u32(W + 8 + 16 * g64 + 4 * j, active)
            lo, hi = iq4_codes(packed)
            integer = dp4a(lo, u32(X + 4 * j, active), integer)
            integer = dp4a(hi, u32(X + 16 + 4 * j, active), integer)
        scales_l = u32(W + 4, active)
        scales_h = u32(W, active) >> 16
        scale = (((scales_l >> (4 * g)) & 15) | (((scales_h >> (2 * g)) & 3) << 4)).to(tl.int32) - 32
        return integer * scale
    else:
        tl.static_assert(FORMAT == 14)
        out = integer
        for half in tl.static_range(2):
            acc = integer
            for j in tl.static_range(4):
                start = 16 * half + 4 * j
                lo = b2_word(W + 64 * (g64 // 4) + 32 * (g64 % 2) + start, active)
                hi = b2_word(W + 128 + 32 * (g64 // 4) + start, active)
                lo = (lo >> (4 * ((g % 4) // 2))) & 0x0F0F0F0F
                hi = ((hi >> (2 * (g % 4))) & 0x03030303) << 4
                signed = (((lo | hi) | 0x80808080) - 0x20202020) ^ 0x80808080
                acc = dp4a(signed, u32(X + start, active), acc)
            sptr = (W + 192 + 2 * g64 + half).to(tl.pointer_type(tl.int8))
            scale = tl.load(sptr, active, 0).to(tl.int32)
            out += acc * scale
        return out


@tr.jit
def packet_group(W, Q, idx, LUT, active, FORMAT: tl.constexpr):
    if FORMAT == 21:
        block_bytes: tl.constexpr = 110
    elif FORMAT == 23:
        block_bytes: tl.constexpr = 136
    else:
        tl.static_assert(FORMAT == 14)
        block_bytes: tl.constexpr = 210
    block = W + (idx // 8).to(tl.int64) * block_bytes
    packet = Q + idx.to(tl.int64) * 36
    return (
        group_integer(block, packet + 4, idx % 8, LUT, active, FORMAT),
        half_scale(block + (208 if FORMAT == 14 else 0), active),
        half_scale(packet, active),
    )


@tr.jit
def group_product(W, Q, idx, LUT, active, FORMAT: tl.constexpr):
    integer, dw, dx = packet_group(W, Q, idx, LUT, active, FORMAT)
    return mul_rn(mul_rn(dw, dx), integer.to(tl.float32))


@tr.jit
def mul_rn(a, b):
    return tl.inline_asm_elementwise(
        "mul.rn.f32 $0,$1,$2;", constraints="=f,f,f", args=[a, b],
        dtype=tl.float32, is_pure=True, pack=1,
    )


@tr.jit
def add_rn(a, b):
    return tl.inline_asm_elementwise(
        "add.rn.f32 $0,$1,$2;", constraints="=f,f,f", args=[a, b],
        dtype=tl.float32, is_pure=True, pack=1,
    )


@tr.jit
def routed_project(Resident, Stage, Layers, Offsets, Ids, Q, LUT, Y,
                   LAYER: tl.constexpr, GATE_UP: tl.constexpr, FORMAT: tl.constexpr,
                   TOP_K: tl.constexpr = 8, HIDDEN_DIM: tl.constexpr = 2048,
                   INTERMEDIATE_DIM: tl.constexpr = 512, NUM_EXPERTS: tl.constexpr = 256,
                   STAGE_SLOT_BYTES: tl.constexpr = DEFAULT_STAGE_SLOT_BYTES):
    warp, lane = warp_coords()
    route = tl.program_id(1).to(tl.int64)
    expert = tl.load(Ids + route).to(tl.int64)
    if (expert >= 0) & (expert < NUM_EXPERTS):
        layer = Layers + 18 * LAYER
        pair = Offsets + 2 * (NUM_EXPERTS * LAYER + expert)
        resident_offset = tl.load(pair)
        cold_offset = tl.load(pair + 1)
        if resident_offset >= 0:
            bank = Resident + tl.load(layer + 2) + resident_offset
        else:
            bank = Stage + route * STAGE_SLOT_BYTES
        if (resident_offset >= 0) | (cold_offset >= 0):
            if GATE_UP:
                plane = tl.program_id(2).to(tl.int64)
                packets = Q
                out = Y + (plane * TOP_K + route) * INTERMEDIATE_DIM
                groups: tl.constexpr = HIDDEN_DIM // 32
            else:
                plane = 2
                groups: tl.constexpr = INTERMEDIATE_DIM // 32
                packets = Q + route * groups * 36
                out = Y + route * HIDDEN_DIM
            row = 4 * tl.program_id(0).to(tl.int64) + warp
            component = layer + 6 + 4 * plane
            address = bank + tl.load(component) + row * tl.load(component + 2)
            value = group_product(address, packets, lane, LUT, lane < groups, FORMAT)
            value = tl.where(lane < groups, value, 0.0)
            for start in tl.static_range(32, groups, 32):
                index = lane + start
                partial = group_product(address, packets, index, LUT, index < groups, FORMAT)
                value = tl.where(index < groups, add_rn(value, partial), value)
            for i in tl.static_range(5):
                value = warp_add(gpu.set_layout(value, WARP_ROWS), 16 >> i, False)
            tl.store(out + row, value, lane == 0)


@tr.jit
def _bit_or(a, b):
    return a | b


@tr.jit
def _flagmega_plan_static_experts(Offsets, experts, ranks, LAYER: tl.constexpr, NUM_EXPERTS: tl.constexpr,
                                 NUM_LAYERS: tl.constexpr, TOP_K: tl.constexpr):
    table = Offsets + 2 * (NUM_EXPERTS * NUM_LAYERS)
    cache = table + 1 + LAYER * (CACHE_HEADER + MAX_SLOTS + TOP_K)
    valid = (ranks < TOP_K) & (experts >= 0) & (experts < NUM_EXPERTS)
    offsets = Offsets + 2 * NUM_EXPERTS * LAYER
    resident = tl.load(offsets + 2 * experts, valid, -1) >= 0
    miss = valid & ~resident
    mask = tl.sum(tl.where(miss, tl.full((), 1, tl.uint32) << ranks, 0), 0).to(tl.uint64)
    tl.store(cache + HITS, tl.load(cache + HITS) + tl.sum((valid & resident).to(tl.int32), 0))
    if mask != 0:
        tl.store(cache + CACHE_HEADER + MAX_SLOTS + ranks, -2, miss)
        tl.store(cache + MISSES, tl.load(cache + MISSES) + tl.sum(miss.to(tl.int32), 0))
    tl.store(cache + COPY_MASK, (mask << 32) | mask)


@tr.jit
def _protected_expert_slots(victim, experts, valid, TOP_K: tl.constexpr):
    matches = (victim[:, None] == experts[None, :]) & valid[None, :] & (experts[None, :] >= 0)
    return tl.reduce(matches.to(tl.int32), 1, _bit_or) != 0


@tr.jit
def _flagmega_plan_dynamic_experts(Offsets, experts, ranks, LAYER: tl.constexpr, NUM_EXPERTS: tl.constexpr,
                                  NUM_LAYERS: tl.constexpr, TOP_K: tl.constexpr, STAGE_SLOT_BYTES: tl.constexpr,
                                  SLOT_TILE: tl.constexpr, RANKED_VICTIMS: tl.constexpr):
    table = Offsets + 2 * (NUM_EXPERTS * NUM_LAYERS)
    cache = table + 1 + LAYER * (CACHE_HEADER + MAX_SLOTS + TOP_K)
    slots = cache + CACHE_HEADER
    destinations = slots + MAX_SLOTS
    offsets = Offsets + 2 * NUM_EXPERTS * LAYER
    valid = (ranks < TOP_K) & (experts >= 0) & (experts < NUM_EXPERTS)
    resident_offset = tl.load(offsets + 2 * experts, valid, -1)
    resident = resident_offset >= 0
    miss = valid & ~resident
    one = tl.full((), 1, tl.uint32)
    copy_mask = tl.sum(tl.where(miss, one << ranks, 0).to(tl.uint32), 0)
    miss_mask = copy_mask
    misses = tl.sum(miss.to(tl.int32), 0)
    tl.store(cache + HITS, tl.load(cache + HITS) + tl.sum((valid & resident).to(tl.int32), 0))
    if misses > 0:
        tl.store(destinations + ranks, -2, miss)
        tl.store(cache + MISSES, tl.load(cache + MISSES) + misses)
    count = tl.load(cache + SLOT_COUNT).to(tl.int32)
    if count > 0:
        if RANKED_VICTIMS:
            slot = tl.arange(0, SLOT_TILE)
            slot_bit = tl.full((), 1, tl.uint64) << (slot & 63)
            victim = tl.load(slots + slot, slot < count, -1).to(tl.int32)
            protected = _protected_expert_slots(victim, experts, valid, TOP_K)
            hit_slot = slot
            hit = protected
            hit_bit = slot_bit
        else:
            first = tl.load(cache + FIRST_SLOT)
            hit_slot = (resident_offset - first).to(tl.int32) // STAGE_SLOT_BYTES
            hit = valid & (resident_offset >= first) & (hit_slot < count)
            hit_bit = tl.full((), 1, tl.uint64) << (hit_slot & 63)
        if misses > 0:
            hand = tl.load(cache + HAND).to(tl.int32)
            if not RANKED_VICTIMS:
                slot = tl.arange(0, SLOT_TILE)
                slot_bit = tl.full((), 1, tl.uint64) << (slot & 63)
                victim = tl.load(slots + slot, slot < count, -1).to(tl.int32)
                protected = _protected_expert_slots(victim, experts, valid, TOP_K)
            # Ranked hits are already marked lane by lane in the slot vector.
            referenced = protected if RANKED_VICTIMS else tl.full((SLOT_TILE,), False, tl.int1)
            for word in tl.static_range((SLOT_TILE + 63) // 64):
                reference = tl.load(cache + REFERENCES + word).to(tl.uint64)
                if not RANKED_VICTIMS:
                    reference |= tl.reduce(tl.where(hit & (hit_slot // 64 == word), hit_bit, 0), 0, _bit_or)
                referenced |= (slot // 64 == word) & ((reference & slot_bit) != 0)
            available = (slot < count) & ~protected
            for rank in tl.range(0, TOP_K, loop_unroll_factor=1):
                if ((miss_mask >> rank) & 1) != 0:
                    expert = tl.sum(tl.where(ranks == rank, experts, 0), 0)
                    # A duplicate route shares the earlier promotion and does
                    # not schedule a second copy into that destination.
                    duplicate = tl.sum(((ranks < rank) & (experts == expert)).to(tl.int32), 0) > 0
                    if duplicate:
                        copy_mask = copy_mask & ~(one << rank)
                    else:
                        distance = tl.where(slot >= hand, slot - hand, slot + count - hand)
                        clock_distance = distance + tl.where(referenced, count, 0)
                        next_slot = tl.argmin(tl.where(available, clock_distance, 2 * MAX_SLOTS), 0)
                        passed = tl.min(tl.where(slot == next_slot, clock_distance, 2 * MAX_SLOTS), 0)
                        referenced = (referenced & ~(available & (distance <= passed))) | (slot == next_slot)
                        old = tl.sum(tl.where(slot == next_slot, victim, 0), 0)
                        if RANKED_VICTIMS:
                            destination = tl.load(offsets + 2 * old)
                        else:
                            destination = first + next_slot.to(tl.int64) * STAGE_SLOT_BYTES
                        tl.store(offsets + 2 * old, -1)
                        tl.store(offsets + 2 * expert, destination)
                        tl.store(slots + next_slot, expert)
                        tl.store(destinations + rank, destination)
                        available = available & (slot != next_slot)
                        hand = tl.where(next_slot + 1 == count, 0, next_slot + 1)
            tl.store(cache + HAND, hand)
            for word in tl.static_range((SLOT_TILE + 63) // 64):
                live = (slot // 64 == word) & referenced
                reference = tl.reduce(tl.where(live, slot_bit, 0), 0, _bit_or)
                tl.store(cache + REFERENCES + word, reference.to(tl.int64))
        else:
            for word in tl.static_range((SLOT_TILE + 63) // 64):
                added = tl.reduce(tl.where(hit & (hit_slot // 64 == word), hit_bit, 0), 0, _bit_or)
                if added != 0:
                    reference = tl.load(cache + REFERENCES + word).to(tl.uint64)
                    updated = reference | added
                    if updated != reference:
                        tl.store(cache + REFERENCES + word, updated.to(tl.int64))
    # Copy only the first promotion of a duplicate expert, but defer all
    # routes whose weights were absent when this step began.
    tl.store(cache + COPY_MASK, (miss_mask.to(tl.uint64) << 32) | copy_mask.to(tl.uint64))


@tr.jit
def plan_expert_cache(ColdMapped, Layers, Offsets, Ids, Stage, LAYER: tl.constexpr,
                      NUM_EXPERTS: tl.constexpr, NUM_LAYERS: tl.constexpr,
                      TOP_K: tl.constexpr, STAGE_SLOT_BYTES: tl.constexpr,
                      SLOT_TILE: tl.constexpr = MAX_SLOTS, RANKED_VICTIMS: tl.constexpr = False):
    ranks = tl.arange(0, tr.next_power_of_2(TOP_K))
    experts = tl.load(Ids + ranks, ranks < TOP_K, -1)
    if SLOT_TILE == 0:
        _flagmega_plan_static_experts(Offsets, experts, ranks, LAYER, NUM_EXPERTS, NUM_LAYERS, TOP_K)
    else:
        _flagmega_plan_dynamic_experts(Offsets, experts, ranks, LAYER, NUM_EXPERTS, NUM_LAYERS, TOP_K,
                                      STAGE_SLOT_BYTES, SLOT_TILE, RANKED_VICTIMS)


@tr.jit
def _copy_expert_tile(source, destination, size, tile, COPY_TILE_BYTES: tl.constexpr,
                      LAYOUT: tl.constexpr = _COPY_LAYOUT):
    # The loader proves aligned bases and whole words within each expert.
    word = gpu.set_layout(tl.arange(0, COPY_TILE_BYTES // 4), LAYOUT)
    # AxisInfo tracks pointer divisibility in bytes.
    src = tl.multiple_of((source + tile).to(tl.pointer_type(tl.uint32)), 16)
    dst = tl.multiple_of((destination + tile).to(tl.pointer_type(tl.uint32)), 16)
    if tile + COPY_TILE_BYTES <= size:
        tl.store(dst + word, tl.load(src + word, cache_modifier=".cg"), cache_modifier=".cs")
    else:
        active = tile + 4 * word < size
        tl.store(dst + word, tl.load(src + word, active, 0, cache_modifier=".cg"), active, cache_modifier=".cs")


@tr.jit
def gather_mapped_experts(ColdMapped, Layers, Offsets, Ids, Stage, LAYER: tl.constexpr,
                          NUM_EXPERTS: tl.constexpr = 256,
                          STAGE_SLOT_BYTES: tl.constexpr = DEFAULT_STAGE_SLOT_BYTES,
                          COPY_TILE_BYTES: tl.constexpr = 4096,
                          NUM_LAYERS: tl.constexpr = 0, TOP_K: tl.constexpr = 0,
                          COPY_CTAS: tl.constexpr = 0):
    layer = Layers + 18 * LAYER
    tile_bytes: tl.constexpr = COPY_TILE_BYTES
    tile = tl.program_id(0).to(tl.int64) * tile_bytes
    if NUM_LAYERS:
        table = Offsets + 2 * (NUM_EXPERTS * NUM_LAYERS)
        cache = table + 1 + LAYER * (CACHE_HEADER + MAX_SLOTS + TOP_K)
        mask = tl.load(cache + COPY_MASK).to(tl.uint32)
        if mask != 0:
            size = tl.load(layer + 1)
            if (tile < size) & (size <= STAGE_SLOT_BYTES):
                cold = ColdMapped + tl.load(layer + 4)
                resident = tl.load(table).to(tl.pointer_type(tl.uint8)) + tl.load(layer + 2)
                while mask != 0:
                    route = tl.inline_asm_elementwise("bfind.u32 $0, $1;", "=r,r", [mask],
                                                     tl.int32, is_pure=True, pack=1)
                    mask = mask ^ (tl.full((), 1, tl.uint32) << route)
                    expert = tl.load(Ids + route)
                    cold_offset = tl.load(Offsets + 2 * (NUM_EXPERTS * LAYER + expert) + 1)
                    offset = tl.load(cache + CACHE_HEADER + MAX_SLOTS + route)
                    destination = resident + offset if offset >= 0 else Stage + route.to(tl.int64) * STAGE_SLOT_BYTES
                    if COPY_CTAS:
                        if COPY_TILE_BYTES >= 8192:
                            layout: tl.constexpr = _PERSISTENT_COPY_LAYOUT
                        else:
                            layout: tl.constexpr = _COPY_LAYOUT
                        for chunk in tl.range(tile, size, COPY_CTAS * tile_bytes, loop_unroll_factor=2):
                            _copy_expert_tile(cold + cold_offset, destination, size, chunk, tile_bytes, layout)
                    else:
                        _copy_expert_tile(cold + cold_offset, destination, size, tile, COPY_TILE_BYTES)
    else:
        route = tl.program_id(1).to(tl.int64)
        expert = tl.load(Ids + route).to(tl.int64)
        if (expert >= 0) & (expert < NUM_EXPERTS):
            cold_offset = tl.load(Offsets + 2 * (NUM_EXPERTS * LAYER + expert) + 1)
            if cold_offset >= 0:
                size = tl.load(layer + 1)
                if (tile < size) & (size <= STAGE_SLOT_BYTES):
                    source = ColdMapped + tl.load(layer + 4) + cold_offset
                    destination = Stage + route * STAGE_SLOT_BYTES
                    _copy_expert_tile(source, destination, size, tile, COPY_TILE_BYTES)


@tr.jit
def routed_combine(Parts, Scores, Y, TOP_K: tl.constexpr, HIDDEN_DIM: tl.constexpr):
    tiles: tl.constexpr = tl.cdiv(HIDDEN_DIM, 128)
    task = tl.program_id(0).to(tl.int64)
    row = task // tiles
    col = 128 * (task % tiles) + tl.arange(0, 128)
    Parts += row * TOP_K * HIDDEN_DIM
    Scores += row * TOP_K
    Y += row * HIDDEN_DIM
    active = col < HIDDEN_DIM
    value = mul_rn(tl.load(Parts + col, active, 0).to(tl.float32), tl.load(Scores))
    if Parts.dtype.element_ty == tl.bfloat16:
        value = add_rn(0.0, value)
    for rank in tl.static_range(1, TOP_K):
        part = tl.load(Parts + rank * HIDDEN_DIM + col, active, 0).to(tl.float32)
        value = add_rn(value, mul_rn(part, tl.load(Scores + rank)))
    tl.store(Y + col, value, active)


@tr.jit
def decode_e2m1(code):
    # Nibble lookup of twice the magnitude: 0, 1, 2, 3, 4, 6, 8, 12.
    magnitude = (0xC8643210 >> (4 * (code.to(tl.uint32) & 7))) & 15
    decoded = 0.5 * magnitude
    return tl.where((code & 8) != 0, -decoded, decoded)


@tr.jit
def nvfp4_activations(X, col, WIDTH: tl.constexpr, GATE_UP: tl.constexpr, TOP_K: tl.constexpr, route):
    if GATE_UP:
        return tl.load(X + col, col < WIDTH, 0)
    gate = tl.load(X + route * WIDTH + col, col < WIDTH, 0)
    up = tl.load(X + (TOP_K + route) * WIDTH + col, col < WIDTH, 0)
    return (gate / (1.0 + tl.exp(-gate))) * up


@tr.jit
def _nvfp4_unpack_words(packed, TILE_ROWS: tl.constexpr, BLOCK_K: tl.constexpr):
    pairs = tl.reshape(tl.broadcast_to(packed[:, :, None], (TILE_ROWS, BLOCK_K // 8, 4)),
                       (TILE_ROWS, BLOCK_K // 2))
    shift = 8 * (tl.arange(0, BLOCK_K // 2)[None, :] % 4)
    pairs = (pairs >> shift).to(tl.uint8)
    halves = tl.inline_asm_elementwise(
        "{ .reg .b8 pair; .reg .f16x2 values; cvt.u8.u32 pair, $1; "
        "cvt.rn.f16x2.e2m1x2 values, pair; mov.b32 $0, values; }",
        "=r,r", [pairs], tl.uint32, is_pure=True, pack=1,
    )
    low = halves.to(tl.uint16).to(tl.float16, bitcast=True)
    high = (halves >> 16).to(tl.uint16).to(tl.float16, bitcast=True)
    return tl.interleave(low, high).to(tl.float32)


@tr.jit
def _nvfp4_weight_tile(words, scales, row, start, ROWS: tl.constexpr, WIDTH: tl.constexpr,
                       TILE_ROWS: tl.constexpr, BLOCK_K: tl.constexpr, WORD_LAYOUT: tl.constexpr,
                       NATIVE_UNPACK: tl.constexpr):
    word_col = start // 8 + tl.arange(0, BLOCK_K // 8)
    group_col = start // 16 + tl.arange(0, BLOCK_K // 16)
    row_mask = row < ROWS
    address = gpu.set_layout(row[:, None] * (WIDTH // 8) + word_col[None, :], WORD_LAYOUT)
    active = gpu.set_layout(row_mask[:, None] & (word_col[None, :] < WIDTH // 8), WORD_LAYOUT)
    packed = tl.load(words + address, active, 0, eviction_policy="evict_first")
    if NATIVE_UNPACK:
        decoded = _nvfp4_unpack_words(packed, TILE_ROWS, BLOCK_K)
    else:
        lane = tl.arange(0, BLOCK_K)
        nibbles = tl.reshape(tl.broadcast_to(packed[:, :, None], (TILE_ROWS, BLOCK_K // 8, 8)),
                             (TILE_ROWS, BLOCK_K))
        decoded = decode_e2m1(nibbles >> (4 * (lane[None, :] % 8)))
    scale = tl.load(scales + row[:, None] * (WIDTH // 16) + group_col[None, :],
                    row_mask[:, None] & (group_col[None, :] < WIDTH // 16), 0, eviction_policy="evict_first")
    scale = scale.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    scale = tl.reshape(tl.broadcast_to(scale[:, :, None], (TILE_ROWS, BLOCK_K // 16, 16)),
                       (TILE_ROWS, BLOCK_K))
    return decoded * scale


@tr.jit
def _nvfp4_tile_k512_dot(words, scales, x_tile, row, start, ROWS: tl.constexpr, WIDTH: tl.constexpr,
                         TILE_ROWS: tl.constexpr):
    word_col = start // 8 + tl.arange(0, 64)
    group_col = start // 16 + tl.arange(0, 32)
    row_mask = row < ROWS
    waddr = gpu.set_layout(row[:, None] * (WIDTH // 8) + word_col[None, :], _NVFP4_WORD_K512)
    wact = gpu.set_layout(row_mask[:, None] & (word_col[None, :] < WIDTH // 8), _NVFP4_WORD_K512)
    packed = tl.load(words + waddr, wact, 0, eviction_policy="evict_first")
    decoded = _nvfp4_unpack_words(packed, TILE_ROWS, 512)
    saddr = gpu.set_layout(row[:, None] * (WIDTH // 16) + group_col[None, :], _NVFP4_SCALE_K512)
    sact = gpu.set_layout(row_mask[:, None] & (group_col[None, :] < WIDTH // 16), _NVFP4_SCALE_K512)
    scale = tl.load(
        scales + saddr, sact, 0, eviction_policy="evict_first",
    ).to(tl.float8e4nv, bitcast=True).to(tl.float32)
    scale_b = tl.reshape(tl.broadcast_to(scale[:, :, None], (TILE_ROWS, 32, 16)), (TILE_ROWS, 512))
    return gpu.set_layout((decoded * scale_b) * x_tile[None, :], _NVFP4_VALUE_K512)


@tr.jit
def _nvfp4_gate_up_paired_tiled(gate_weights, gate_scales, up_weights, up_scales, X, row,
                                ROWS: tl.constexpr, WIDTH: tl.constexpr, TILE_ROWS: tl.constexpr,
                                BLOCK_K: tl.constexpr, NATIVE_UNPACK: tl.constexpr):
    gate_words = tl.multiple_of(gate_weights.to(tl.pointer_type(tl.uint32)), 16)
    up_words = tl.multiple_of(up_weights.to(tl.pointer_type(tl.uint32)), 16)
    lane = tl.arange(0, BLOCK_K)
    if BLOCK_K == 512 and NATIVE_UNPACK and WIDTH % 512 == 0 and TILE_ROWS % 4 == 0:
        gate_acc = gpu.set_layout(tl.zeros((TILE_ROWS, 512), tl.float32), _NVFP4_VALUE_K512)
        up_acc = gpu.set_layout(tl.zeros((TILE_ROWS, 512), tl.float32), _NVFP4_VALUE_K512)
        for start in tl.range(0, WIDTH, 512, loop_unroll_factor=2):
            x = tl.load(X + start + lane)
            gate_acc += _nvfp4_tile_k512_dot(gate_words, gate_scales, x, row, start, ROWS, WIDTH, TILE_ROWS)
            up_acc += _nvfp4_tile_k512_dot(up_words, up_scales, x, row, start, ROWS, WIDTH, TILE_ROWS)
        return tl.sum(gate_acc, 1), tl.sum(up_acc, 1)
    gate_acc = gpu.set_layout(tl.zeros((TILE_ROWS, BLOCK_K), tl.float32), _NVFP4_VALUE_K256)
    up_acc = gpu.set_layout(tl.zeros((TILE_ROWS, BLOCK_K), tl.float32), _NVFP4_VALUE_K256)
    for start in tl.range(0, WIDTH, BLOCK_K):
        x = tl.load(X + start + lane, start + lane < WIDTH, 0)
        gate = _nvfp4_weight_tile(gate_words, gate_scales, row, start, ROWS, WIDTH, TILE_ROWS,
                                  BLOCK_K, _NVFP4_WORD_K256, NATIVE_UNPACK)
        gate_acc += gpu.set_layout(gate * x[None, :], _NVFP4_VALUE_K256)
        up = _nvfp4_weight_tile(up_words, up_scales, row, start, ROWS, WIDTH, TILE_ROWS,
                                BLOCK_K, _NVFP4_WORD_K256, NATIVE_UNPACK)
        up_acc += gpu.set_layout(up * x[None, :], _NVFP4_VALUE_K256)
    return tl.sum(gate_acc, 1), tl.sum(up_acc, 1)


@tr.jit
def _nvfp4_project_tiled(weights, scales, X, row, route,
                         ROWS: tl.constexpr, WIDTH: tl.constexpr, TILE_ROWS: tl.constexpr,
                         BLOCK_K: tl.constexpr, GATE_UP: tl.constexpr, TOP_K: tl.constexpr,
                         NATIVE_UNPACK: tl.constexpr, PREACTIVATED: tl.constexpr = False):
    if (BLOCK_K == 512 and NATIVE_UNPACK and (GATE_UP or PREACTIVATED)
            and WIDTH % 512 == 0 and TILE_ROWS % 4 == 0):
        words = tl.multiple_of(weights.to(tl.pointer_type(tl.uint32)), 16)
        lane = tl.arange(0, 512)
        acc = gpu.set_layout(tl.zeros((TILE_ROWS, 512), tl.float32), _NVFP4_VALUE_K512)
        for start in tl.range(0, WIDTH, 512):
            x = tl.load(X + start + lane) if GATE_UP else tl.load(X + route * WIDTH + start + lane)
            acc += _nvfp4_tile_k512_dot(words, scales, x, row, start, ROWS, WIDTH, TILE_ROWS)
        return tl.sum(acc, 1)
    if GATE_UP or PREACTIVATED and BLOCK_K == 256:
        word_layout: tl.constexpr = _NVFP4_WORD_K256
        value_layout: tl.constexpr = _NVFP4_VALUE_K256
    elif BLOCK_K == 512:
        word_layout: tl.constexpr = gpu.BlockEncoding([1, 2], [1, 32], [4, 1], [1, 0])
        value_layout: tl.constexpr = gpu.BlockEncoding([1, 16], [1, 32], [4, 1], [1, 0])
    else:
        word_layout: tl.constexpr = gpu.BlockEncoding([1, 1], [2, 16], [4, 1], [1, 0])
        value_layout: tl.constexpr = gpu.BlockEncoding([1, 8], [2, 16], [4, 1], [1, 0])
    words = weights.to(tl.pointer_type(tl.uint32))
    if PREACTIVATED:
        words = tl.multiple_of(words, 16)
    lane = tl.arange(0, BLOCK_K)
    acc = gpu.set_layout(tl.zeros((TILE_ROWS, BLOCK_K), tl.float32), value_layout)
    for start in tl.range(0, WIDTH, BLOCK_K):
        weights_tile = _nvfp4_weight_tile(words, scales, row, start, ROWS, WIDTH, TILE_ROWS,
                                         BLOCK_K, word_layout, NATIVE_UNPACK)
        if PREACTIVATED and not GATE_UP:
            x = tl.load(X + route * WIDTH + start + lane, start + lane < WIDTH, 0)
        else:
            x = nvfp4_activations(X, start + lane, WIDTH, GATE_UP, TOP_K, route)
        acc += gpu.set_layout(weights_tile * x[None, :], value_layout)
    return tl.sum(acc, 1)


@tr.jit
def routed_project_nvfp4(Resident, Stage, Layers, Offsets, Ids, X, Y, LAYER: tl.constexpr,
                         NUM_EXPERTS: tl.constexpr, GATE_UP: tl.constexpr, TOP_K: tl.constexpr,
                         ROWS: tl.constexpr, WIDTH: tl.constexpr, TILE_ROWS: tl.constexpr,
                         TILE_WIDTH: tl.constexpr, STAGE_SLOT_BYTES: tl.constexpr,
                         VECTORIZED: tl.constexpr = False, BLOCK_K: tl.constexpr = 0,
                         NATIVE_UNPACK: tl.constexpr = False, PREACTIVATED: tl.constexpr = False,
                         CACHE_LAYERS: tl.constexpr = 0, CACHE_PHASE: tl.constexpr = 0):
    """One tile of E2M1 GEMV with checkpoint-native E4M3FN block scales."""
    if CACHE_PHASE:
        table = Offsets + 2 * (NUM_EXPERTS * CACHE_LAYERS)
        cache = table + 1 + LAYER * (CACHE_HEADER + MAX_SLOTS + TOP_K)
        mask = (tl.load(cache + COPY_MASK).to(tl.uint64) >> 32).to(tl.uint32)
    if CACHE_PHASE == 2:
        while mask != 0:
            route = tl.inline_asm_elementwise("bfind.u32 $0, $1;", "=r,r", [mask],
                                              tl.int32, is_pure=True, pack=1)
            mask ^= tl.full((), 1, tl.uint32) << route
            _routed_project_nvfp4_route(Resident, Stage, Layers, Offsets, Ids, X, Y, route, LAYER,
                                        NUM_EXPERTS, GATE_UP, TOP_K, ROWS, WIDTH, TILE_ROWS, TILE_WIDTH,
                                        STAGE_SLOT_BYTES, VECTORIZED, BLOCK_K, NATIVE_UNPACK, PREACTIVATED, CACHE_PHASE)
    else:
        route = tl.program_id(1)
        active = mask >> route & 1 == 0 if CACHE_PHASE == 1 else True
        _routed_project_nvfp4_route(Resident, Stage, Layers, Offsets, Ids, X, Y, route, LAYER,
                                    NUM_EXPERTS, GATE_UP, TOP_K, ROWS, WIDTH, TILE_ROWS, TILE_WIDTH,
                                    STAGE_SLOT_BYTES, VECTORIZED, BLOCK_K, NATIVE_UNPACK, PREACTIVATED, CACHE_PHASE,
                                    active)


@tr.jit
def _routed_project_nvfp4_route(Resident, Stage, Layers, Offsets, Ids, X, Y, route, LAYER: tl.constexpr,
                                NUM_EXPERTS: tl.constexpr, GATE_UP: tl.constexpr, TOP_K: tl.constexpr,
                                ROWS: tl.constexpr, WIDTH: tl.constexpr, TILE_ROWS: tl.constexpr,
                                TILE_WIDTH: tl.constexpr, STAGE_SLOT_BYTES: tl.constexpr,
                                VECTORIZED: tl.constexpr, BLOCK_K: tl.constexpr, NATIVE_UNPACK: tl.constexpr,
                                PREACTIVATED: tl.constexpr, CACHE_PHASE: tl.constexpr, route_active=True):
    expert = tl.load(Ids + route, route_active, -1).to(tl.int64)
    if (expert >= 0) & (expert < NUM_EXPERTS):
        layer = Layers + LAYER * 18
        resident_offset = tl.load(Offsets + 2 * (LAYER * NUM_EXPERTS + expert))
        plane = (0 if PREACTIVATED else tl.program_id(2)) if GATE_UP else 2
        component = tl.load(layer + 6 + 4 * plane)
        if CACHE_PHASE == 1:
            # The cache planner protects every selected expert from eviction.
            # A hit never reads the staging allocation used by the copy stream.
            bank = Resident + tl.load(layer + 2) + resident_offset
        else:
            if resident_offset >= 0:
                bank = Resident + tl.load(layer + 2) + resident_offset
            else:
                bank = Stage + route.to(tl.int64) * STAGE_SLOT_BYTES

        weights = bank + component
        row = tl.program_id(0) * TILE_ROWS + tl.arange(0, TILE_ROWS)
        scales = weights + ROWS * (WIDTH // 2)
        global_scale = tl.load((scales + ROWS * (WIDTH // 16)).to(tl.pointer_type(tl.float32)))
        if PREACTIVATED and GATE_UP:
            up_weights = bank + tl.load(layer + 10)
            up_scales = up_weights + ROWS * (WIDTH // 2)
            up_multiplier = tl.load((up_scales + ROWS * (WIDTH // 16)).to(tl.pointer_type(tl.float32)))
            if TILE_ROWS >= 8 or (TILE_ROWS == 4 and BLOCK_K == 512):
                gate, up = _nvfp4_gate_up_paired_tiled(weights, scales, up_weights, up_scales, X, row,
                                                     ROWS, WIDTH, TILE_ROWS, BLOCK_K, NATIVE_UNPACK)
            else:
                gate = _nvfp4_project_tiled(weights, scales, X, row, route, ROWS, WIDTH, TILE_ROWS,
                                           BLOCK_K, True, TOP_K, NATIVE_UNPACK)
                up = _nvfp4_project_tiled(up_weights, up_scales, X, row, route, ROWS, WIDTH, TILE_ROWS,
                                         BLOCK_K, True, TOP_K, NATIVE_UNPACK)
            gate *= global_scale
            up *= up_multiplier
            result = (gate / (1.0 + tl.exp(-gate))) * up
        elif BLOCK_K:
            result = _nvfp4_project_tiled(weights, scales, X, row, route, ROWS, WIDTH, TILE_ROWS,
                                         BLOCK_K, GATE_UP, TOP_K, NATIVE_UNPACK, PREACTIVATED) * global_scale
        elif VECTORIZED:
            # Keep the original FP32 multiply and reduction order. Moving the
            # multiplier after the sum changes greedy tokens on long prompts.
            group = tl.arange(0, TILE_WIDTH // 16)
            pair = tl.arange(0, TILE_WIDTH // 2)
            col = tl.arange(0, TILE_WIDTH)
            x = nvfp4_activations(X, col, WIDTH, GATE_UP, TOP_K, route)
            active = (row[:, None] < ROWS) & (group[None, :] < WIDTH // 16)
            packed = tl.load(weights + row[:, None] * (WIDTH // 2) + pair[None, :],
                             (row[:, None] < ROWS) & (pair[None, :] < WIDTH // 2), 0)
            packed = tl.reshape(tl.broadcast_to(packed[:, :, None], (TILE_ROWS, TILE_WIDTH // 2, 2)),
                                (TILE_ROWS, TILE_WIDTH))
            code = packed >> (4 * (col[None, :] % 2))
            scale = tl.load(scales + row[:, None] * (WIDTH // 16) + group[None, :], active, 0)
            scale = scale.to(tl.float8e4nv, bitcast=True).to(tl.float32)
            scale = tl.reshape(tl.broadcast_to(scale[:, :, None], (TILE_ROWS, TILE_WIDTH // 16, 16)),
                               (TILE_ROWS, TILE_WIDTH))
            values = ((decode_e2m1(code) * scale) * global_scale) * x[None, :]
            values = gpu.set_layout(values, _NVFP4_GATE_SUM) if GATE_UP else gpu.set_layout(values, _NVFP4_DOWN_SUM)
            result = tl.sum(values, 1)
        else:
            # Older artifacts use the original specialization.
            col = tl.arange(0, TILE_WIDTH)
            x = nvfp4_activations(X, col, WIDTH, GATE_UP, TOP_K, route)
            active = (row[:, None] < ROWS) & (col[None, :] < WIDTH)
            packed = tl.load(weights + row[:, None] * (WIDTH // 2) + col[None, :] // 2, active, 0)
            code = (packed >> (4 * (col[None, :] % 2))) & 15
            scale = tl.load(scales + row[:, None] * (WIDTH // 16) + col[None, :] // 16, active, 0)
            scale = scale.to(tl.float8e4nv, bitcast=True).to(tl.float32)
            result = tl.sum(((decode_e2m1(code) * scale) * global_scale) * x[None, :], 1)
        tl.store(Y + (plane * TOP_K + route if GATE_UP else route) * ROWS + row, result, row < ROWS)
