# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""System-scope handoff for the runtime's compact SM120 host expert ring."""

import triton
import triton.language as tl
import triton.language.extra.cuda.libdevice as libdevice
from triton.experimental.tle.language import gpu

from flagmega.runtime.memory.expert_cache import (
    CACHE_HEADER,
    COPY_MASK,
    HAND,
    HITS,
    MAX_SLOTS,
    MISSES,
    REFERENCES,
    SLOT_COUNT,
)

_CACHE_HEADER = tl.constexpr(CACHE_HEADER)
_MAX_SLOTS = tl.constexpr(MAX_SLOTS)
_SLOT_COUNT = tl.constexpr(SLOT_COUNT)
_HITS = tl.constexpr(HITS)
_MISSES = tl.constexpr(MISSES)
_COPY_MASK = tl.constexpr(COPY_MASK)
_REFERENCES = tl.constexpr(REFERENCES)
_HAND = tl.constexpr(HAND)


@triton.jit
def _route_max(left, right):
    return tl.maximum(left, right)


@triton.jit(do_not_specialize=["active_tokens"])
def plan_cpu_routes_m8(
    Ids, Layers, ExpertOffsets, Offsets, Tokens, Routes, Experts, Groups, Counts, ColdRows,
    ColdPairMask, PromoCount, PromoSources, PromoTargets, Layer, active_tokens,
    NUM_LAYERS: tl.constexpr, NUM_EXPERTS: tl.constexpr, TOP_K: tl.constexpr, ROUTES: tl.constexpr,
    ROUTE_TILE: tl.constexpr, PROMOTE_CAP: tl.constexpr,
):
    """Classify routes against the old slots, then admit the most-used cold experts."""
    lane = tl.arange(0, ROUTE_TILE)
    route_count = active_tokens * TOP_K
    live = lane < route_count
    ids = tl.load(Ids + lane, live, NUM_EXPERTS).to(tl.int32)
    key = tl.sort(ids * ROUTE_TILE + lane, descending=False)
    expert = key // ROUTE_TILE
    pair = key % ROUTE_TILE
    head = live & ((lane == 0) | (expert != tl.gather(expert, tl.maximum(lane - 1, 0), 0)))
    group = tl.cumsum(head.to(tl.int32)) - 1
    tl.store(Offsets + group, lane, head)
    tl.store(Offsets + tl.sum(head.to(tl.int32), 0), route_count)
    tl.store(Tokens + lane, pair // TOP_K, live)
    tl.store(Routes + lane, pair % TOP_K, live)

    offsets = ExpertOffsets + 2 * Layer * NUM_EXPERTS
    table = ExpertOffsets + 2 * NUM_LAYERS * NUM_EXPERTS
    cache = table + 1 + Layer * (_CACHE_HEADER + _MAX_SLOTS + TOP_K)
    slots = cache + _CACHE_HEADER
    miss = tl.load(offsets + 2 * expert, live, 0) < 0
    tl.store(ColdRows + lane, miss.to(tl.int32), live)
    tl.store(ColdPairMask + pair, miss.to(tl.int32), live)
    cold_head = head & miss
    res_head = head & ~miss
    cold_rank = tl.cumsum(cold_head.to(tl.int32)) - 1
    res_rank = tl.cumsum(res_head.to(tl.int32)) - 1
    cold_count = tl.sum(cold_head.to(tl.int32), 0)
    tl.store(Counts, tl.sum(res_head.to(tl.int32), 0))
    tl.store(Counts + 1, cold_count)
    tl.store(Experts + res_rank, expert, res_head)
    tl.store(Groups + res_rank, group, res_head)
    tl.store(Groups + ROUTES + cold_rank, group, cold_head)

    # Split repeated routes into 16-row tiles while keeping the cache plan deduplicated.
    group_start = tl.associative_scan(tl.where(head, lane, 0), 0, _route_max)
    tile_head = (lane - group_start) % 16 == 0
    for tier in tl.static_range(2):
        enabled = live & tile_head & (miss == (tier == 1))
        index = tl.cumsum(enabled.to(tl.int32)) - 1
        expert_rank = cold_rank if tier == 1 else res_rank
        tl.store(Groups + (2 + tier) * ROUTES + index, expert_rank * ROUTE_TILE + lane, enabled)
        tl.store(Groups + 4 * ROUTES + tier, tl.sum(enabled.to(tl.int32), 0))

    misses = tl.sum((live & miss).to(tl.int32), 0)
    tl.store(cache + _HITS, tl.load(cache + _HITS) + route_count - misses)
    if misses > 0:
        tl.store(cache + _MISSES, tl.load(cache + _MISSES) + misses)

    promotions = tl.full((), 0, tl.int32)
    count = tl.load(cache + _SLOT_COUNT).to(tl.int32)
    if count > 0:
        slot = tl.arange(0, 128)
        bit = tl.full((), 1, tl.uint64) << (slot % 64)
        victim = tl.load(slots + slot, slot < count, -1).to(tl.int32)
        membership = tl.histogram(ids, NUM_EXPERTS, mask=live)
        protected = (slot < count) & (tl.gather(membership, tl.maximum(victim, 0), 0) != 0)
        available = (slot < count) & ~protected
        ref_lo = tl.load(cache + _REFERENCES).to(tl.uint64)
        ref_hi = tl.load(cache + _REFERENCES + 1).to(tl.uint64)
        referenced = protected | ((tl.where(slot < 64, ref_lo, ref_hi) & bit) != 0)
        promotions = tl.minimum(tl.minimum(cold_count, PROMOTE_CAP), tl.sum(available.to(tl.int32), 0))
        if PROMOTE_CAP > 0 and promotions > 0:
            # The head's rank is stable even when gather uses a different admission order.
            last = live & ((lane + 1 == route_count)
                           | (expert != tl.gather(expert, tl.minimum(lane + 1, ROUTE_TILE - 1), 0)))
            end = tl.associative_scan(tl.where(last, -lane - 1, -ROUTE_TILE - 1), 0, _route_max, reverse=True)
            end = -end
            priority = tl.where(cold_head, (end - lane) * ROUTE_TILE + ROUTE_TILE - 1 - lane, -1)
            hand = tl.load(cache + _HAND).to(tl.int32)
            resident_base = tl.load(table) + tl.load(Layers + Layer * 18 + 2)
            for rank in tl.range(promotions, loop_unroll_factor=1):
                _, picked = tl.max(priority, 0, return_indices=True)
                entrant_key = tl.sum(tl.where(lane == picked, key, 0), 0)
                entrant = entrant_key // ROUTE_TILE
                distance = tl.where(slot >= hand, slot - hand, slot + count - hand)
                clock_distance = distance + tl.where(referenced, count, 0)
                passed, chosen = tl.min(tl.where(available, clock_distance, 256), 0, return_indices=True)
                old = tl.sum(tl.where(slot == chosen, victim, 0), 0)
                offset = tl.load(offsets + 2 * old)
                tl.store(offsets + 2 * old, -1)
                tl.store(offsets + 2 * entrant, offset)
                tl.store(slots + chosen, entrant)
                source = tl.load(Layers + Layer * 18 + 4) + tl.load(offsets + 2 * entrant + 1)
                tl.store(PromoSources + rank, source)
                tl.store(PromoTargets + rank, resident_base + offset)
                priority = tl.where(lane == picked, -1, priority)
                referenced = (referenced & ~(available & (distance <= passed))) | (slot == chosen)
                available &= slot != chosen
                hand = tl.where(chosen + 1 == count, 0, chosen + 1)
            tl.store(cache + _HAND, hand)
        ref_lo = tl.sum(tl.where(referenced & (slot < 64), bit, 0), 0)
        ref_hi = tl.sum(tl.where(referenced & (slot >= 64), bit, 0), 0)
        tl.store(cache + _REFERENCES, ref_lo.to(tl.int64))
        tl.store(cache + _REFERENCES + 1, ref_hi.to(tl.int64))
    tl.store(Counts + 2, promotions)
    if PROMOTE_CAP > 0:
        tl.store(PromoCount, promotions)

    # The compatibility fields record the first token's original miss classification.
    bit = tl.full((), 1, tl.uint64) << (pair % TOP_K)
    first_token = live & (pair < TOP_K)
    missed = tl.sum(tl.where(first_token & miss, bit, 0), 0)
    copied = tl.sum(tl.where(first_token & cold_head, bit, 0), 0)
    tl.store(cache + _COPY_MASK, ((missed << 32) | copied).to(tl.int64))
    tl.store(slots + _MAX_SLOTS + pair, -2, first_token & miss)


@triton.jit
def gather_cpu_promotions(ColdMapped, PromoCount, PromoSources, PromoTargets, SLOT_BYTES: tl.constexpr,
                          WARPS: tl.constexpr, TILE_BYTES: tl.constexpr):
    """Copy promotions using addresses that survive subsequent layers' planning."""
    count = tl.load(PromoCount)
    layout: tl.constexpr = gpu.BlockEncoding([4], [32], [WARPS], [0])
    word = gpu.set_layout(tl.arange(0, TILE_BYTES // 4), layout)
    for rank in range(count):
        src = (ColdMapped + tl.load(PromoSources + rank)).to(tl.pointer_type(tl.uint32))
        dst = tl.load(PromoTargets + rank).to(tl.pointer_type(tl.uint32))
        for tile in tl.range(tl.program_id(0), triton.cdiv(SLOT_BYTES, TILE_BYTES),
                             tl.num_programs(0), loop_unroll_factor=2):
            start = tile * (TILE_BYTES // 4)
            source = tl.multiple_of(src + start, 16) + word
            target = tl.multiple_of(dst + start, 16) + word
            if SLOT_BYTES % TILE_BYTES == 0 or start + TILE_BYTES // 4 <= SLOT_BYTES // 4:
                tl.store(target, tl.load(source, cache_modifier=".cg"), cache_modifier=".cs")
            else:
                valid = start + word < SLOT_BYTES // 4
                tl.store(target, tl.load(source, valid, 0, cache_modifier=".cg"), valid, cache_modifier=".cs")


@triton.jit(do_not_specialize=["active_tokens"])
def publish_quantize_m8(X, Ids, Scores, Layers, Table, Offsets, Tokens, Routes, Groups, Counts, ColdRows,
                     Q, Qs, Qg, Hid, Plan, Bell, Abort, Epoch, Arrived, Layer, active_tokens,
                     NLAYERS: tl.constexpr, NEXPERTS: tl.constexpr,
                     TOP_K: tl.constexpr, WIDTH: tl.constexpr,
                     R: tl.constexpr, P: tl.constexpr):
    row = tl.program_id(0)
    if row >= active_tokens:
        return
    cold = tl.load(Counts + 1)
    can_publish = False
    if cold > 0:
        can_publish = tl.inline_asm_elementwise("ld.acquire.sys.global.u32 $0, [$1];", "=r,l", [Abort],
                                                dtype=tl.uint32, is_pure=False, pack=1) == 0
    if can_publish:
        col = tl.arange(0, triton.next_power_of_2(WIDTH))
        x = tl.load(X + row * WIDTH + col, col < WIDTH, 0).to(tl.float32)
        tl.store(Hid + row * WIDTH + col, x, col < WIDTH, cache_modifier=".wt")
        if row == 0:
            r = tl.arange(0, P)
            g = tl.load(Groups + R + r, r < cold, 0)
            ends = tl.load(Offsets + g + 1, r < cold, 0)
            start = tl.load(Offsets + g, r < cold, 0)
            first_token = tl.load(Tokens + start, r < cold, 0)
            first_route = tl.load(Routes + start, r < cold, 0)
            e = tl.load(Ids + first_token * TOP_K + first_route, r < cold, 0)
            offset = tl.load(Table + 2 * (Layer * NEXPERTS + e) + 1, r < cold, 0)
            offset += tl.load(Layers + Layer * 18 + 4)
            offsets64 = (Plan + 2).to(tl.pointer_type(tl.int64))
            tl.store(offsets64 + r, offset, r < cold, cache_modifier=".wt")
            tl.store(Plan + 2 + 2 * R, 0, cache_modifier=".wt")
            packed_end = tl.cumsum(ends - start)
            tl.store(Plan + 3 + 2 * R + r, packed_end, r < cold, cache_modifier=".wt")
            miss = tl.load(ColdRows + r, r < active_tokens * TOP_K, 0) != 0
            dst = tl.cumsum(miss.to(tl.int32)) - 1
            t = tl.load(Tokens + r, miss, 0)
            p = tl.load(Routes + r, miss, 0)
            pair = t * TOP_K + p
            score = tl.load(Scores + pair, miss, 0.0)
            tl.store(Plan + 3 + 5 * R + dst, pair, miss, cache_modifier=".wt")
            tl.store(Plan + 3 + 3 * R + dst, t, miss, cache_modifier=".wt")
            tl.store(Plan + 3 + 4 * R + dst, score.to(tl.int32, bitcast=True), miss, cache_modifier=".wt")
            tl.store(Plan, cold, cache_modifier=".wt")
            tl.store(Plan + 1, tl.sum(miss.to(tl.int32), 0), cache_modifier=".wt")
        # All issuing lanes finish their mapped stores before this CTA arrives.
        tl.inline_asm_elementwise("membar.sys; mov.b32 $0, $1;", "=r,r,~{memory}", [x.to(tl.int32, bitcast=True)],
                                          dtype=tl.int32, is_pure=False, pack=1)
        tl.debug_barrier()
        arrived = tl.atomic_add(Arrived, 1, sem="acq_rel", scope="sys")
        if arrived == active_tokens - 1:
            tl.store(Arrived, 0)
            epoch = tl.inline_asm_elementwise("ld.acquire.sys.global.u32 $0, [$1];", "=r,l", [Epoch],
                                             dtype=tl.uint32, is_pure=False, pack=1)
            active = tl.inline_asm_elementwise("ld.acquire.sys.global.u32 $0, [$1];", "=r,l", [Abort],
                                              dtype=tl.uint32, is_pure=False, pack=1)
            if active == 0:
                token = epoch * NLAYERS + Layer + 1
                tl.inline_asm_elementwise("membar.sys; st.release.sys.global.u32 [$1], $2; mov.u32 $0, 0;",
                                          "=r,l,r,~{memory}", [Bell + Layer * 16, token],
                                          dtype=tl.uint32, is_pure=False, pack=1)
    # Encode a single FP4 activation plane with the grouped GPU path's scales.
    rows = row + tl.arange(0, 1)
    PADDED: tl.constexpr = triton.next_power_of_2(WIDTH)
    col = tl.arange(0, PADDED)
    x = tl.load(X + rows[:, None] * WIDTH + col[None, :], col[None, :] < WIDTH, 0).to(tl.float32)
    global_scale = tl.maximum(tl.div_rn(tl.max(tl.abs(x), 1), 2688.0), 1e-12)
    tl.store(Qg + rows, global_scale)
    maximum = tl.max(tl.reshape(tl.abs(x), (1, PADDED // 16, 16)), 2)
    scale = tl.div_rn(maximum, 6.0 * global_scale[:, None]).to(tl.float8e4nv)
    denom = scale.to(tl.float32) * global_scale[:, None]
    inv = tl.where(denom > 0, tl.div_rn(1.0, denom), 0.0)
    pairs = (x.reshape(1, PADDED // 16, 16) * inv[:, :, None]).reshape(1, PADDED // 2, 2)
    lo, hi = tl.split(pairs)
    packed = tl.inline_asm_elementwise(
        "{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, $2, $1; mov.b32 $0, {q,q,q,q}; }",
        "=r,f,f", [lo, hi], dtype=tl.uint32, is_pure=True, pack=1,
    ).to(tl.uint8)
    codes = tl.arange(0, PADDED // 2)[None, :]
    groups = tl.arange(0, PADDED // 16)[None, :]
    tl.store(Q + rows[:, None] * (WIDTH // 2) + codes, packed, codes < WIDTH // 2)
    tl.store(Qs + rows[:, None] * (WIDTH // 16) + groups,
             scale.to(tl.uint8, bitcast=True), groups < WIDTH // 16)


@triton.jit
def _wait_cpu_done(Epoch, Done, Abort, Layer, NLAYERS: tl.constexpr):
    epoch = tl.inline_asm_elementwise("ld.acquire.sys.global.u32 $0, [$1];", "=r,l", [Epoch],
                                     dtype=tl.uint32, is_pure=False, pack=1)
    token = epoch * NLAYERS + Layer + 1
    tl.inline_asm_elementwise(
        """{
            .reg .u32 current, abort;
            .reg .pred ready, stop, leader;
            mov.u32 current, %tid.x;
            setp.eq.u32 leader, current, 0;
            @!leader bra END;
            WAIT:
            ld.acquire.sys.global.u32 abort, [$2];
            setp.ne.u32 stop, abort, 0;
            @stop bra END;
            ld.acquire.sys.global.u32 current, [$1];
            setp.eq.u32 ready, current, $3;
            @ready bra END;
            nanosleep.u32 100;
            bra WAIT;
            END:
            mov.u32 $0, 0;
        }""",
        "=r,l,l,r,~{memory}", [Done + Layer * 16, Abort, token],
        dtype=tl.uint32, is_pure=False, pack=1,
    )


@triton.jit(do_not_specialize=["active_tokens"])
def combine_cpu_m8(Parts, CpuOut, Output, ColdPairMask, Counts, Epoch, Done, Abort, Layer, active_tokens,
                   NLAYERS: tl.constexpr, WIDTH: tl.constexpr, TOP_K: tl.constexpr, BLOCK: tl.constexpr,
                   RETURN_PARTS: tl.constexpr):
    """Join the host ring, then publish preweighted parts or fold all routes in order."""
    token = tl.program_id(0)
    if token >= active_tokens:
        return
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    live = col < WIDTH
    have_cold = tl.load(Counts + 1) > 0
    if RETURN_PARTS and not have_cold:
        return
    if have_cold:
        _wait_cpu_done(Epoch, Done, Abort, Layer, NLAYERS)
        tl.debug_barrier()
    base = Parts + token * TOP_K * WIDTH + col
    result = tl.full((BLOCK,), 0, tl.float32)
    for p in tl.static_range(TOP_K):
        pair = token * TOP_K + p
        cold = have_cold & (tl.load(ColdPairMask + pair) != 0)
        if cold:
            part = tl.load(CpuOut + pair * WIDTH + col, live, 0.0, cache_modifier=".cv")
            if RETURN_PARTS:
                tl.store(base + p * WIDTH, part, live)
        elif not RETURN_PARTS:
            part = tl.load(base + p * WIDTH, live, 0.0)
        if not RETURN_PARTS:
            result = part if p == 0 else libdevice.add_rn(result, part)
    if not RETURN_PARTS:
        tl.store(Output + token * WIDTH + col, result, live)
