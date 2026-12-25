# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compact eight-token NVFP4 expert verification for SM120."""

import triton
import triton.experimental.tle.language as tle
import triton.language as tl

from flagmega.abi.programs.routed_experts import (
    COMPACT_GATE_CONFIG,
    COMPACT_GATE_PHASES,
    COMPACT_GATHER_CTAS,
    COMPACT_GROUPED_GRIDS,
    COMPACT_REGISTER_LIMITS,
    COMPACT_STAGE_SLOTS,
    compact_gather_warps,
)

from . import pdl
from .prefill_nvfp4_moe import _quantize_rows, _route_max, quantize_rows

# The cache suffix has a fixed stride independent of the active CLOCK slots.
_CACHE_HEADER = tl.constexpr(10)
_MAX_SLOTS = tl.constexpr(256)
_SLOT_COUNT = tl.constexpr(0)
_HAND = tl.constexpr(2)
_HITS = tl.constexpr(3)
_MISSES = tl.constexpr(4)
_COPY_MASK = tl.constexpr(5)
_REFERENCES = tl.constexpr(6)
DEFAULT_CONFIG = COMPACT_GATE_CONFIG


@triton.jit
def route_compact_plan_m8(
    Ids, Layers, ExpertOffsets, Stage, Offsets, Tokens, Routes, Experts, Groups, Counts, ColdRows, ColdDest,
    Layer, ColdMapped, active_tokens=8, NUM_LAYERS: tl.constexpr = 0,
    SLOT_BYTES: tl.constexpr = 0, STAGE_SLOTS: tl.constexpr = 0,
    PROJECT_TILES: tl.constexpr = False, ROUTE_CAP: tl.constexpr = 64, HISTOGRAM_VICTIMS: tl.constexpr = False,
):
    """Sort all route pairs and plan CLOCK admissions in the same CTA."""
    route_count = active_tokens * 8
    bits: tl.constexpr = 6 if ROUTE_CAP == 64 else 7
    mask: tl.constexpr = ROUTE_CAP - 1
    lane = tl.arange(0, ROUTE_CAP)
    live = lane < route_count
    ids = tl.load(Ids + lane, live, 256).to(tl.int32)
    key = tl.sort((ids << bits) | lane, descending=False)
    expert = key >> bits
    pair = key & mask
    head = live & ((lane == 0) | (expert != tl.gather(expert, tl.maximum(lane - 1, 0), 0)))
    group = tl.cumsum(head.to(tl.int32)) - 1
    tl.store(Offsets + group, lane, head)
    tl.store(Offsets + tl.sum(head.to(tl.int32), 0), route_count)
    tl.store(Tokens + lane, pair // 8, live)
    tl.store(Routes + lane, pair % 8, live)

    offsets = ExpertOffsets + 2 * Layer * 256
    table = ExpertOffsets + 2 * NUM_LAYERS * 256
    cache = table + 1 + Layer * (_CACHE_HEADER + _MAX_SLOTS + 8)
    slots = cache + _CACHE_HEADER
    miss = tl.load(offsets + 2 * expert, live, 0) < 0
    tl.store(ColdRows + lane, miss.to(tl.int32), live)
    cold_head = head & miss
    res_head = head & ~miss
    cold_rank = tl.cumsum(cold_head.to(tl.int32)) - 1
    res_rank = tl.cumsum(res_head.to(tl.int32)) - 1
    cold_count = tl.sum(cold_head.to(tl.int32), 0)
    tl.store(Counts, tl.sum(res_head.to(tl.int32), 0))
    tl.store(Counts + 1, cold_count)
    tl.store(Experts + res_rank, expert, res_head)
    tl.store(Experts + ROUTE_CAP + cold_rank, expert, cold_head)
    tl.store(Groups + res_rank, group, res_head)
    tl.store(Groups + ROUTE_CAP + cold_rank, group, cold_head)

    if PROJECT_TILES:
        # Split repeated routes into 16-row tiles while keeping the cache plan deduplicated.
        group_start = tl.associative_scan(tl.where(head, lane, 0), 0, _route_max)
        tile_head = (lane - group_start) % 16 == 0
        for tier in tl.static_range(2):
            enabled = live & tile_head & (miss == (tier == 1))
            index = tl.cumsum(enabled.to(tl.int32)) - 1
            expert_rank = cold_rank if tier == 1 else res_rank
            tl.store(Groups + (2 + tier) * ROUTE_CAP + index, (expert_rank << bits) | lane, enabled)
            tl.store(Groups + 4 * ROUTE_CAP + tier, tl.sum(enabled.to(tl.int32), 0))

    misses = tl.sum(miss.to(tl.int32), 0)
    tl.store(cache + _HITS, tl.load(cache + _HITS) + route_count - misses)
    if misses > 0:
        tl.store(cache + _MISSES, tl.load(cache + _MISSES) + misses)
    promotions = tl.full((), 0, tl.int32)
    count = tl.load(cache + _SLOT_COUNT).to(tl.int32)
    if count > 0:
        slot = tl.arange(0, 128)
        bit = tl.full((), 1, tl.uint64) << (slot % 64)
        victim = tl.load(slots + slot, slot < count, -1).to(tl.int32)
        if HISTOGRAM_VICTIMS:
            membership = tl.histogram(ids, 256, mask=live)
            protected = (slot < count) & (tl.gather(membership, tl.maximum(victim, 0), 0) != 0)
        else:
            protected = tl.sum((victim[:, None] == expert[None, :]).to(tl.int32), 1) != 0
        available = (slot < count) & ~protected
        ref_lo = tl.load(cache + _REFERENCES).to(tl.uint64)
        ref_hi = tl.load(cache + _REFERENCES + 1).to(tl.uint64)
        referenced = protected | ((tl.where(slot < 64, ref_lo, ref_hi) & bit) != 0)
        promotions = tl.minimum(cold_count, tl.sum(available.to(tl.int32), 0))
        if promotions > 0:
            hand = tl.load(cache + _HAND).to(tl.int32)
            resident_base = tl.load(table) + tl.load(Layers + 18 * Layer + 2)
            for rank in tl.range(promotions, loop_unroll_factor=1):
                selected = cold_head & (cold_rank == rank)
                entrant_key = tl.sum(tl.where(selected, key, 0), 0)
                entrant = entrant_key >> bits
                first_pair = entrant_key & mask
                distance = tl.where(slot >= hand, slot - hand, slot + count - hand)
                clock_distance = distance + tl.where(referenced, count, 0)
                passed, chosen = tl.min(tl.where(available, clock_distance, 256), 0, return_indices=True)
                old = tl.sum(tl.where(slot == chosen, victim, 0), 0)
                offset = tl.load(offsets + 2 * old)
                tl.store(offsets + 2 * old, -1)
                tl.store(offsets + 2 * entrant, offset)
                tl.store(slots + chosen, entrant)
                tl.store(ColdDest + rank, resident_base + offset)
                tl.store(slots + _MAX_SLOTS + first_pair, offset, first_pair < 8)
                referenced = (referenced & ~(available & (distance <= passed))) | (slot == chosen)
                available &= slot != chosen
                hand = tl.where(chosen + 1 == count, 0, chosen + 1)
            tl.store(cache + _HAND, hand)
        ref_lo = tl.sum(tl.where(referenced & (slot < 64), bit, 0), 0)
        ref_hi = tl.sum(tl.where(referenced & (slot >= 64), bit, 0), 0)
        tl.store(cache + _REFERENCES, ref_lo.to(tl.int64))
        tl.store(cache + _REFERENCES + 1, ref_hi.to(tl.int64))

    copy_count = tl.minimum(cold_count, promotions + STAGE_SLOTS)
    tl.store(Counts + 2, copy_count)
    if cold_count > promotions:
        overflow = Stage.to(tl.int64) + (cold_rank - promotions).to(tl.int64) * SLOT_BYTES
        direct = cold_head & (cold_rank >= copy_count)
        mapped = ColdMapped.to(tl.int64) + tl.load(Layers + 18 * Layer + 4)
        mapped += tl.load(offsets + 2 * expert + 1, direct, 0)
        destination = tl.where(cold_rank < copy_count, overflow, mapped)
        tl.store(ColdDest + cold_rank, destination, cold_head & (cold_rank >= promotions))

    # Keep the legacy decode metadata in its eight-route format.
    bit = tl.full((), 1, tl.uint64) << (pair & 7)
    first_token = pair < 8
    missed = tl.sum(tl.where(first_token & miss, bit, 0), 0)
    copied = tl.sum(tl.where(first_token & cold_head, bit, 0), 0)
    tl.store(cache + _COPY_MASK, ((missed << 32) | copied).to(tl.int64))
    promoted = cold_head & (cold_rank < promotions)
    tl.store(slots + _MAX_SLOTS + pair, -2, first_token & miss & ~promoted)


@triton.jit
def _copy_compact_tile(src, dst, tile, word, SLOT_BYTES: tl.constexpr, TILE_BYTES: tl.constexpr):
    start = tile * (TILE_BYTES // 4)
    source = tl.multiple_of(src + start, 16) + word
    target = tl.multiple_of(dst + start, 16) + word
    if SLOT_BYTES % TILE_BYTES == 0 or start + TILE_BYTES // 4 <= SLOT_BYTES // 4:
        tl.store(target, tl.load(source, cache_modifier=".cg"), cache_modifier=".cs")
    else:
        valid = start + word < SLOT_BYTES // 4
        tl.store(target, tl.load(source, valid, 0, cache_modifier=".cg"), valid, cache_modifier=".cs")


@triton.jit
def gather_cold_compact_m8(
    ColdMapped, Layers, ExpertOffsets, Experts, Counts, ColdDest, Layer, SLOT_BYTES: tl.constexpr,
    COPY_TILE_BYTES: tl.constexpr = 8192, COPY_WARPS: tl.constexpr = 4, ROUTE_CAP: tl.constexpr = 64,
    FLAT_COPY: tl.constexpr = False,
):
    """Copy cold banks from mapped host memory into their planned slots."""
    count = tl.load(Counts + 2)
    if count > 0:
        cold = ColdMapped + tl.load(Layers + 18 * Layer + 4)
        offsets = ExpertOffsets + 2 * Layer * 256
        copy_layout: tl.constexpr = tle.gpu.BlockEncoding([4], [32], [COPY_WARPS], [0])
        word = tle.gpu.set_layout(tl.arange(0, COPY_TILE_BYTES // 4), copy_layout)
        tiles_per_expert: tl.constexpr = triton.cdiv(SLOT_BYTES, COPY_TILE_BYTES)
        if FLAT_COPY:
            for work in tl.range(tl.program_id(0), count * tiles_per_expert,
                                 tl.num_programs(0), loop_unroll_factor=4):
                rank = work // tiles_per_expert
                expert = tl.load(Experts + ROUTE_CAP + rank)
                src = (cold + tl.load(offsets + 2 * expert + 1)).to(tl.pointer_type(tl.uint32))
                dst = tl.load(ColdDest + rank).to(tl.pointer_type(tl.uint32))
                _copy_compact_tile(src, dst, work % tiles_per_expert, word, SLOT_BYTES, COPY_TILE_BYTES)
        else:
            for rank in range(count):
                expert = tl.load(Experts + ROUTE_CAP + rank)
                src = (cold + tl.load(offsets + 2 * expert + 1)).to(tl.pointer_type(tl.uint32))
                dst = tl.load(ColdDest + rank).to(tl.pointer_type(tl.uint32))
                for tile in tl.range(tl.program_id(0), tiles_per_expert, tl.num_programs(0), loop_unroll_factor=2):
                    _copy_compact_tile(src, dst, tile, word, SLOT_BYTES, COPY_TILE_BYTES)


@triton.jit
def quantize_activated_m8(Activation, Codes, Scales, Globals, ColdRows, Counts,
                          active_tokens=8, COLD: tl.constexpr = False, PDL: tl.constexpr = False):
    if PDL:
        pdl.wait()
        pdl.launch_dependents()
    routes = active_tokens * 8
    if 4 * tl.program_id(0) >= routes:
        return
    if tl.load(Counts + (1 if COLD else 0)) > 0:
        row = 4 * tl.program_id(0) + tl.arange(0, 4)
        rows = tl.where((tl.load(ColdRows + row, row < routes, 0) != 0) == COLD, row, routes)
        _quantize_rows(Activation, Codes, Scales, Globals, rows, routes, 512, 1, 4)


@triton.jit
def _compact_dot_chunk(Weight, Codes, Scales, source, live, n, k, acc,
                       N: tl.constexpr, K: tl.constexpr, BK: tl.constexpr):
    a, sa, kk, gg = _compact_load_activation(Codes, Scales, source, live, k, K, BK)
    return _compact_dot_weight(Weight, a, sa, n, kk, gg, acc, N, K)


@triton.jit
def _compact_load_activation(Codes, Scales, source, live, k, K: tl.constexpr, BK: tl.constexpr):
    kk = k * (BK // 2) + tl.arange(0, BK // 2)
    gg = k * (BK // 16) + tl.arange(0, BK // 16)
    a = tl.load(Codes + source[:, None] * (K // 2) + kk[None, :], live[:, None], 0)
    sa = tl.load(Scales + source[:, None] * (K // 16) + gg[None, :], live[:, None], 0)
    return a, sa.to(tl.float8e4nv, bitcast=True), kk, gg


@triton.jit
def _compact_dot_weight(Weight, a, sa, n, kk, gg, acc, N: tl.constexpr, K: tl.constexpr):
    w = tl.load(Weight + n[:, None] * (K // 2) + kk[None, :], eviction_policy="evict_first")
    sw = tl.load(
        Weight + N * (K // 2) + n[:, None] * (K // 16) + gg[None, :], eviction_policy="evict_first",
    )
    return tl.dot_scaled(
        a, sa, "e2m1",
        tl.trans(w), sw.to(tl.float8e4nv, bitcast=True), "e2m1", acc,
    )


@triton.jit
def _compact_dot(Weight, Codes, Scales, source, live, n,
                 N: tl.constexpr, K: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, STAGES: tl.constexpr):
    acc = tl.zeros((16, BN), tl.float32)
    if BK == K:
        acc = _compact_dot_chunk(Weight, Codes, Scales, source, live, n, 0, acc, N, K, BK)
    else:
        for k in tl.range(0, K // BK, num_stages=STAGES):
            acc = _compact_dot_chunk(Weight, Codes, Scales, source, live, n, k, acc, N, K, BK)
    return acc


@triton.jit
def _compact_gate_up(Gate, Up, Codes, Scales, source, live, n,
                     N: tl.constexpr, K: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, STAGES: tl.constexpr):
    gate = tl.zeros((16, BN), tl.float32)
    up = tl.zeros((16, BN), tl.float32)
    for k in tl.range(K // BK, num_stages=STAGES):
        a, sa, kk, gg = _compact_load_activation(Codes, Scales, source, live, k, K, BK)
        gate = _compact_dot_weight(Gate, a, sa, n, kk, gg, gate, N, K)
        up = _compact_dot_weight(Up, a, sa, n, kk, gg, up, N, K)
    return gate, up


@triton.jit
def _compact_global_scale(Weight, N: tl.constexpr, K: tl.constexpr):
    return tl.load(
        (Weight + N * (K // 2 + K // 16)).to(tl.pointer_type(tl.float32)), eviction_policy="evict_first",
    )


@triton.jit
def _compact_swiglu(gate, up, amax, wscale, uscale):
    gate *= (amax * wscale)[:, None]
    activated = gate / (1.0 + tl.exp(-gate))
    up *= (amax * uscale)[:, None]
    return activated * up


@triton.jit
def grouped_project_compact_m8(
    Resident, Layers, ExpertOffsets, Offsets, Tokens, Routes, Experts, Groups, Counts, ColdDest,
    Codes, Scales, Globals, Output, Scores, Layer, COLD: tl.constexpr, GATE_UP: tl.constexpr,
    BN: tl.constexpr, BK: tl.constexpr, WARPS_N: tl.constexpr, STAGES: tl.constexpr = 1,
    FUSED_GATE: tl.constexpr = False, PAIRED_GATE: tl.constexpr = False, ROUTE_CAP: tl.constexpr = 64,
    OUTER_STAGES: tl.constexpr = None, PDL: tl.constexpr = False, EARLY_DOWN: tl.constexpr = False,
):
    """Project compact route tiles and combine weighted down outputs."""
    N: tl.constexpr = 512 if GATE_UP else 2048
    K: tl.constexpr = 2048 if GATE_UP else 512
    NT: tl.constexpr = N // BN
    TIER: tl.constexpr = 1 if COLD else 0
    bits: tl.constexpr = 6 if ROUTE_CAP == 64 else 7
    layer = Layers + 18 * Layer
    if PDL and not EARLY_DOWN:
        # Route and cache-slot selection is mutable. Only the layer table is
        # available before the previous grid completes.
        pdl.prefetch_immutable(layer)
        pdl.wait()
    if tl.load(Counts + TIER) > 0:
        num_tiles = tl.load(Groups + 4 * ROUTE_CAP + TIER)
        if EARLY_DOWN:
            tl.static_assert(PDL and not COLD and not GATE_UP)
            tile = tl.program_id(0)
            valid = tile < num_tiles * NT
            packed = tl.load(Groups + 2 * ROUTE_CAP + tile // NT, valid, 0)
            expert = tl.load(Experts + (packed >> bits), valid, 0)
            offset = tl.load(ExpertOffsets + 2 * (Layer * 256 + expert), valid, 0)
            weight = Resident + tl.load(layer + 2) + offset + tl.load(layer + 14)
            columns = (tile % NT) * BN + tl.arange(0, BN)
            pdl.prefetch_immutable(weight + columns * (K // 2), valid)
            pdl.prefetch_immutable(weight + N * (K // 2) + columns * (K // 16), valid)
            pdl.wait()
        for tile in tl.range(tl.program_id(0), num_tiles * NT, tl.num_programs(0), num_stages=OUTER_STAGES):
            final_tile = tile + tl.num_programs(0) >= num_tiles * NT
            packed = tl.load(Groups + (2 + TIER) * ROUTE_CAP + tile // NT)
            rank = packed >> bits
            group = tl.load(Groups + ROUTE_CAP * TIER + rank)
            end = tl.load(Offsets + group + 1)
            row = (packed & (ROUTE_CAP - 1)) + tl.arange(0, 16)
            live = row < end
            token = tl.load(Tokens + row, live, 0)
            source = token if GATE_UP else row
            if COLD:
                bank = tl.load(ColdDest + rank).to(tl.pointer_type(tl.uint8))
            else:
                expert = tl.load(Experts + rank)
                offset = tl.load(ExpertOffsets + 2 * (Layer * 256 + expert))
                bank = Resident + tl.load(layer + 2) + offset
            bank = tl.multiple_of(bank, 128)
            n = (tile % NT) * BN + tl.arange(0, BN)
            weight = bank + tl.multiple_of(tl.load(layer + (6 if GATE_UP else 14)), 128)
            wscale = _compact_global_scale(weight, N, K)
            amax = tl.load(Globals + source, live, 0)
            if GATE_UP:
                up = bank + tl.multiple_of(tl.load(layer + 10), 128)
                uscale = _compact_global_scale(up, N, K)
                if PAIRED_GATE:
                    # Give gate and up adjacent columns of one native FP4 MMA.
                    col = tl.arange(0, 2 * BN)
                    combined_n = (tile % NT) * BN + col % BN
                    combined_weight = tl.where(col < BN, weight, up)
                    acc = tl.zeros((16, 2 * BN), tl.float32)
                    for k in tl.range(K // BK, num_stages=STAGES):
                        a, sa, kk, gg = _compact_load_activation(Codes, Scales, source, live, k, K, BK)
                        w = tl.load(combined_weight[:, None] + combined_n[:, None] * (K // 2) + kk[None, :],
                                    eviction_policy="evict_first")
                        sw = tl.load(combined_weight[:, None] + N * (K // 2) +
                                     combined_n[:, None] * (K // 16) + gg[None, :],
                                     eviction_policy="evict_first")
                        acc = tl.dot_scaled(a, sa, "e2m1", tl.trans(w),
                                            sw.to(tl.float8e4nv, bitcast=True), "e2m1", acc)
                    gate_result, up_result = tl.split(acc.reshape(16, 2, BN).permute(0, 2, 1))
                    result = _compact_swiglu(gate_result, up_result, amax, wscale, uscale)
                    if PDL and final_tile:
                        pdl.launch_dependents()
                    tl.store(Output + row[:, None] * N + n[None, :], result, live[:, None])
                elif FUSED_GATE:
                    # Keep the 64-column route tile on one CTA while bounding
                    # the live weight fragments to 32 columns per projection.
                    for sub in tl.range(2, loop_unroll_factor=1):
                        sub_n = (tile % NT) * BN + sub * (BN // 2) + tl.arange(0, BN // 2)
                        gate_result, up_result = _compact_gate_up(
                            weight, up, Codes, Scales, source, live, sub_n, N, K, BN // 2, BK, STAGES,
                        )
                        result = _compact_swiglu(gate_result, up_result, amax, wscale, uscale)
                        if PDL and final_tile and sub == 1:
                            pdl.launch_dependents()
                        tl.store(Output + row[:, None] * N + sub_n[None, :], result, live[:, None])
                else:
                    gate_result = _compact_dot(weight, Codes, Scales, source, live, n, N, K, BN, BK, STAGES)
                    up_result = _compact_dot(up, Codes, Scales, source, live, n, N, K, BN, BK, STAGES)
                    result = _compact_swiglu(gate_result, up_result, amax, wscale, uscale)
                    layout: tl.constexpr = tle.gpu.MmaEncoding([2, 0], [1, WARPS_N], [16, 8])
                    out = tle.gpu.set_layout(Output + row[:, None] * N + n[None, :], layout)
                    if PDL and final_tile:
                        pdl.launch_dependents()
                    tl.store(out, result, live[:, None])
            else:
                result = _compact_dot(weight, Codes, Scales, source, live, n, N, K, BN, BK, STAGES)
                route = tl.load(Routes + row, live, 0)
                score = tl.load(Scores + token * 8 + route, live, 0.0)
                result *= (amax * wscale * score)[:, None]
                if PDL and final_tile:
                    pdl.launch_dependents()
                tl.store(Output + (token * 8 + route)[:, None] * N + n[None, :], result, live[:, None])


@triton.jit
def combine_compact_m8(Parts, Output):
    token = tl.program_id(0) // 8
    col = (tl.program_id(0) % 8) * 256 + tl.arange(0, 256)
    base = Parts + token * 8 * 2048 + col
    acc = tl.load(base)
    for route in tl.static_range(1, 8):
        acc = acc + tl.load(base + route * 2048)
    tl.store(Output + token * 2048 + col, acc)


def make_workspace(device, slot_bytes, tokens=8):
    """Allocate reusable graph inputs and scratch before capture."""
    import torch

    from flagmega.abi.programs.routed_experts import compact_grouped_workspace_shapes

    shapes = compact_grouped_workspace_shapes(slot_bytes, tokens)
    scratch = {name: torch.empty(shape, dtype=getattr(torch, dtype), device=device)
               for name, (dtype, shape) in shapes.items()}
    route = tuple(scratch[name] for name in (
        "offsets", "sorted_tokens", "sorted_routes", "experts", "groups", "counts", "cold_rows", "cold_dest",
    ))
    hidden_q = tuple(scratch["hidden_" + name] for name in ("codes", "scales", "globals"))
    inner_q = tuple(scratch["route_" + name] for name in ("codes", "scales", "globals"))
    output = torch.empty((tokens, 2048), dtype=torch.float32, device=device)
    return route, scratch["compact_stage"], hidden_q, inner_q, scratch["activated"], scratch["parts"], output


def launch_compact_m8(
    hidden, ids, scores, roots, layer, num_layers, slot_bytes, workspace, gather_stream,
    *, shared_expert=None, config=DEFAULT_CONFIG, audit=None,
):
    """Enqueue one step using device counts and a preallocated workspace.

    The bank must carry the runtime offset suffix with at most 24 live slots
    per layer. Warm the launches before capture and serialize workspace reuse
    on the caller stream. The gather stream joins before cold projection.
    """
    import torch

    route, stage, hidden_q, inner_q, activation, parts, output = workspace
    offsets, tokens, routes, experts, groups, counts, cold_rows, cold_dest = route
    active = hidden.shape[0]
    route_cap = output.shape[0] * 8
    if not 1 <= active <= output.shape[0] or route_cap not in (64, 128):
        raise ValueError("compact workspace must cover 1–8 or 1–16 active tokens")
    resident = roots["resident_base"]
    cold = roots["cold_mapped_base"]
    layers = roots["layer_desc"]
    expert_offsets = roots["expert_offsets"]
    compute = torch.cuda.current_stream(hidden.device)
    planner = route_compact_plan_m8[(1, 1, 1)](
        ids, layers, expert_offsets, stage, *route, layer, cold, active,
        NUM_LAYERS=num_layers, SLOT_BYTES=slot_bytes, STAGE_SLOTS=COMPACT_STAGE_SLOTS,
        PROJECT_TILES=True, ROUTE_CAP=route_cap, num_warps=4,
    )
    copy_warps = compact_gather_warps({"compact_gather_ctas": COMPACT_GATHER_CTAS})
    gather_stream.wait_stream(compute)
    with torch.cuda.stream(gather_stream):
        gather = gather_cold_compact_m8[(COMPACT_GATHER_CTAS, 1, 1)](
            cold, layers, expert_offsets, experts, counts, cold_dest, layer,
            SLOT_BYTES=slot_bytes, COPY_WARPS=copy_warps, ROUTE_CAP=route_cap, num_warps=copy_warps,
        )

    if shared_expert is not None:
        shared_expert()
    quantize = quantize_rows[(active, 1, 1)](
        hidden, *hidden_q, WIDTH=2048, PLANES=1, num_warps=4, enable_fp_fusion=False,
    )
    if audit is not None:
        audit.extend((planner, gather, quantize))
    args = (resident, layers, expert_offsets, offsets, tokens, routes, experts, groups, counts, cold_dest)
    grid, gate_bn, gate_bk, gate_warps, stages = config
    for is_cold in (False, True):
        if is_cold:
            compute.wait_stream(gather_stream)
        gate_ctas = 36 if is_cold else grid
        down_ctas = 36 if is_cold else COMPACT_GROUPED_GRIDS[5]
        fused_gate = gate_bn == 64
        gate_maxnreg = COMPACT_REGISTER_LIMITS[COMPACT_GATE_PHASES[is_cold]] if fused_gate else None
        gate = grouped_project_compact_m8[(gate_ctas, 1, 1)](
            *args, *hidden_q, activation, scores, layer, COLD=is_cold, GATE_UP=True,
            BN=gate_bn, BK=gate_bk, WARPS_N=gate_warps, STAGES=stages, FUSED_GATE=fused_gate, ROUTE_CAP=route_cap,
            num_warps=gate_warps, num_stages=stages, maxnreg=gate_maxnreg, enable_fp_fusion=False,
        )
        quantize_inner = quantize_activated_m8[(2 * active, 1, 1)](
            activation, *inner_q, cold_rows, counts, active, COLD=is_cold, num_warps=4, enable_fp_fusion=False,
        )
        down = grouped_project_compact_m8[(down_ctas, 1, 1)](
            *args, *inner_q, parts, scores, layer, COLD=is_cold, GATE_UP=False,
            BN=64, BK=512, WARPS_N=4, STAGES=1, ROUTE_CAP=route_cap, num_warps=4, num_stages=1,
            maxnreg=None if is_cold else COMPACT_REGISTER_LIMITS[5], enable_fp_fusion=False,
        )
        if audit is not None:
            audit.extend((gate, quantize_inner, down))
    combine = combine_compact_m8[(active * 8, 1, 1)](parts, output, num_warps=4, enable_fp_fusion=False)
    if audit is not None:
        audit.append(combine)
    return output if active == output.shape[0] else output[:active]
