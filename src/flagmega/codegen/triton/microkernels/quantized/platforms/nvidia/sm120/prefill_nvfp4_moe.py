# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120 grouped NVFP4 kernels over the ModelOpt expert-bank ABI."""

import triton
import triton.experimental.tle.language as tle
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def count_routes(Ids, Counts, T, TOP_K: tl.constexpr, EXPERTS: tl.constexpr,
                 EXPERT_TILE: tl.constexpr, BLOCK: tl.constexpr, BLOCKS: tl.constexpr):
    block = tl.program_id(0)
    i = block * BLOCK + tl.arange(0, BLOCK)
    active = i < T * TOP_K
    expert = tl.load(Ids + i, active, 0)
    counts = tl.histogram(expert, EXPERT_TILE, mask=active)
    e = tl.arange(0, EXPERT_TILE)
    tl.store(Counts + e * BLOCKS + block, counts, e < EXPERTS)


@triton.jit
def prefix_routes(Counts, Offsets, BlockOffsets, T, TOP_K: tl.constexpr, EXPERTS: tl.constexpr,
                  EXPERT_TILE: tl.constexpr, BLOCK: tl.constexpr, BLOCKS: tl.constexpr,
                  SCAN_BLOCKS: tl.constexpr, Snapshot=None, ExpertOffsets=None, Layer=0,
                  FLAT_GATE: tl.constexpr = 0, FLAT_STRIPE: tl.constexpr = 32768,
                  FLAT_STRIPES: tl.constexpr = 4):
    experts = tl.arange(0, EXPERT_TILE)
    active_blocks = tl.cdiv(T * TOP_K, BLOCK)
    b_tile: tl.constexpr = 32 if SCAN_BLOCKS > 32 else SCAN_BLOCKS
    b_off = tl.arange(0, b_tile)
    totals = tl.zeros((EXPERT_TILE,), tl.int32)
    for b_start in range(0, SCAN_BLOCKS, b_tile):
        blocks = b_start + b_off
        valid = (experts[:, None] < EXPERTS) & (blocks[None, :] < active_blocks)
        c = tl.load(Counts + experts[:, None] * BLOCKS + blocks[None, :], valid, 0)
        totals += tl.sum(c, 1)
    ends = tl.cumsum(totals)
    starts = ends - totals
    total_routes = tl.sum(totals, 0)
    tl.store(Offsets + experts, starts, experts < EXPERTS)
    tl.store(Offsets + EXPERTS, total_routes)
    if Snapshot is not None:
        resident = tl.load(ExpertOffsets + 2 * (Layer * EXPERTS + experts), experts < EXPERTS, 0)
        tl.store(Snapshot + experts, tl.where(resident < 0, ~starts, starts), experts < EXPERTS)
        tl.store(Snapshot + EXPERTS, total_routes)
    running = starts
    for b_start in range(0, SCAN_BLOCKS, b_tile):
        blocks = b_start + b_off
        valid = (experts[:, None] < EXPERTS) & (blocks[None, :] < active_blocks)
        pos = experts[:, None] * BLOCKS + blocks[None, :]
        c = tl.load(Counts + pos, valid, 0)
        tl.store(BlockOffsets + pos, running[:, None] + tl.cumsum(c, 1) - c, valid)
        running += tl.sum(c, 1)

    if FLAT_GATE:
        # Counts dies in the prefix pass. Recycle its first rows for the
        # stripe-local block offsets used by the resident gate projection.
        tl.static_assert(EXPERTS * BLOCKS >= FLAT_STRIPES * (EXPERTS + 1) + 1)
        tl.debug_barrier()
        ranges = tl.arange(0, FLAT_STRIPES) * (EXPERTS // FLAT_STRIPES)
        low = tl.load(Offsets + ranges)
        high = tl.load(Offsets + ranges + (EXPERTS // FLAT_STRIPES))
        by_expert = (total_routes > FLAT_STRIPE) & (tl.max(high - low, 0) <= FLAT_STRIPE)
        for stripe in tl.static_range(FLAT_STRIPES):
            first = tl.maximum(starts, stripe * FLAT_STRIPE)
            last = tl.minimum(ends, (stripe + 1) * FLAT_STRIPE)
            clipped = tl.maximum(last - first, 0)
            matching = experts // (EXPERTS // FLAT_STRIPES) == stripe
            rows = tl.where(by_expert, tl.where(matching, totals, 0), clipped)
            counts = tl.cdiv(rows, FLAT_GATE)
            out = Counts + stripe * (EXPERTS + 1)
            tl.store(out + experts, tl.cumsum(counts) - counts, experts < EXPERTS)
            tl.store(out + EXPERTS, tl.sum(counts, 0))
        tl.store(Counts + FLAT_STRIPES * (EXPERTS + 1), by_expert.to(tl.int32))


@triton.jit
def _route_max(left, right):
    return tl.maximum(left, right)


@triton.jit
def scatter_routes(Ids, BlockOffsets, SortedTokens, SortedRoutes, T,
                   TOP_K: tl.constexpr, BLOCK: tl.constexpr, BLOCKS: tl.constexpr):
    block = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    base = block * BLOCK
    if base < T * TOP_K:
        expert = tl.load(Ids + base + lane, base + lane < T * TOP_K, 0).to(tl.uint32)
        # Sorting by (expert, lane) preserves increasing token/route order.
        key = tl.sort(expert * BLOCK + lane.to(tl.uint32), descending=False)
        expert = key // BLOCK
        previous = tl.gather(expert, tl.maximum(lane - 1, 0), axis=0)
        begin = tl.associative_scan(tl.where(expert != previous, lane, 0), 0, _route_max)
        pair = base + (key % BLOCK).to(tl.int32)
        valid = pair < T * TOP_K
        cell = expert * BLOCKS + block
        destination = tl.load(BlockOffsets + cell, valid, 0) + lane - begin
        tl.store(SortedTokens + destination, pair // TOP_K, valid)
        tl.store(SortedRoutes + destination, pair % TOP_K, valid)


@triton.jit
def quantize_rows(X, Codes, Scales, Globals, ZeroOut=None, WIDTH: tl.constexpr = 0, PLANES: tl.constexpr = 1,
                  STRIPE_START: tl.constexpr = 0, STRIPE_ROWS: tl.constexpr = 0):
    """Encode the activation and its residuals as additive NVFP4 planes."""
    row = STRIPE_START + tl.program_id(0) + tl.arange(0, 1)
    _quantize_rows(X, Codes, Scales, Globals, row, row + 1, WIDTH, PLANES, 1, STRIPE_START)
    if ZeroOut is not None:
        col = tl.arange(0, WIDTH)
        tl.store(ZeroOut + row[:, None] * WIDTH + col[None, :], 0.0)


@triton.jit
def _quantize_rows(X, Codes, Scales, Globals, row, end,
                   WIDTH: tl.constexpr, PLANES: tl.constexpr, ROWS: tl.constexpr, ROW_BASE: tl.constexpr = 0):
    col = tl.arange(0, WIDTH)
    active = row < end
    x = tl.load(X + (row[:, None] - ROW_BASE) * WIDTH + col[None, :], active[:, None], 0.0).to(tl.float32)
    _quantize_activation(x, Codes, Scales, Globals, row, active, WIDTH, PLANES, ROWS)


@triton.jit
def _quantize_activation(x, Codes, Scales, Globals, row, active,
                         WIDTH: tl.constexpr, PLANES: tl.constexpr, ROWS: tl.constexpr):
    # A shared row scale lets all planes accumulate into the same MMA tile.
    global_scale = tl.maximum(tl.div_rn(tl.max(tl.abs(x), 1), 2688.0), 1e-12)
    tl.store(Globals + row, global_scale, active)
    for plane in tl.static_range(PLANES):
        maximum = tl.max(tl.reshape(tl.abs(x), (ROWS, WIDTH // 16, 16)), 2)
        scale = tl.div_rn(maximum, 6.0 * global_scale[:, None]).to(tl.float8e4nv)
        denom = scale.to(tl.float32) * global_scale[:, None]
        inv = tl.where(denom > 0, tl.div_rn(1.0, denom), 0.0)
        pairs = (x.reshape(ROWS, WIDTH // 16, 16) * inv[:, :, None]).reshape(ROWS, WIDTH // 2, 2)
        lo, hi = tl.split(pairs)
        packed = tl.inline_asm_elementwise(
            "{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, $2, $1; mov.b32 $0, {q,q,q,q}; }",
            "=r,f,f", [lo, hi], dtype=tl.uint32, is_pure=True, pack=1,
        ).to(tl.uint8)
        slot = row * PLANES + plane
        tl.store(Codes + slot[:, None] * (WIDTH // 2) + tl.arange(0, WIDTH // 2)[None, :],
                 packed, active[:, None])
        tl.store(Scales + slot[:, None] * (WIDTH // 16) + tl.arange(0, WIDTH // 16)[None, :],
                 scale.to(tl.uint8, bitcast=True), active[:, None])
        if plane + 1 < PLANES:
            code = tl.reshape(tl.join(packed & 15, packed >> 4), (ROWS, WIDTH // 16, 16))
            magnitude = code & 7
            decoded = tl.where(magnitude < 4, magnitude.to(tl.float32) * 0.5,
                               tl.where(magnitude < 7, magnitude.to(tl.float32) - 2.0, 6.0))
            decoded = tl.where((code & 8) != 0, -decoded, decoded)
            residual = decoded * denom[:, :, None]
            x -= residual.reshape(ROWS, WIDTH)


@triton.jit
def _activation_stripe(start, end, STRIPE_START: tl.constexpr, STRIPE_ROWS: tl.constexpr):
    if STRIPE_ROWS:
        start = tl.maximum(start, STRIPE_START)
        end = tl.minimum(end, STRIPE_START + STRIPE_ROWS)
    return start, end


@triton.jit
def _staged_activation_rows(Offsets, ColdStageSlots, MODE: tl.constexpr, EXPERTS: tl.constexpr,
                            STRIPE_START: tl.constexpr, STRIPE_ROWS: tl.constexpr, EXPERT_RANGE: tl.constexpr):
    slot = tl.program_id(1)
    expert = tl.load(ColdStageSlots + EXPERTS + slot) if MODE == 2 else slot
    base = STRIPE_START
    enabled = True
    start = tl.load(Offsets + expert)
    end = tl.load(Offsets + expert + 1)
    if EXPERT_RANGE and MODE == 2:
        bank_slots = tl.arange(0, 64)
        if tl.num_programs(1) <= 64:
            bank_experts = tl.load(ColdStageSlots + EXPERTS + bank_slots,
                                   bank_slots < tl.num_programs(1), 0)
            first = tl.load(Offsets + bank_experts)
            last = tl.load(Offsets + bank_experts + 1)
            counts = tl.where(bank_slots < tl.num_programs(1), last - first, 0)
            if tl.sum(counts, 0) <= STRIPE_ROWS:
                enabled = STRIPE_START == 0
                base = start - tl.sum(tl.where(bank_slots < slot, counts, 0), 0)
            else:
                start, end = _activation_stripe(start, end, STRIPE_START, STRIPE_ROWS)
        else:
            start, end = _activation_stripe(start, end, STRIPE_START, STRIPE_ROWS)
    elif EXPERT_RANGE and MODE == 1:
        # Use each weight once when all four expert ranges fit. Skewed routing
        # uses the capacity-bounded route stripes instead.
        ranges = tl.arange(0, 4) * 64
        first = tl.load(Offsets + ranges)
        last = tl.load(Offsets + ranges + 64)
        if tl.load(Offsets + EXPERTS) > STRIPE_ROWS and tl.max(last - first, 0) <= STRIPE_ROWS:
            range_start: tl.constexpr = STRIPE_START // STRIPE_ROWS * 64
            enabled = (expert >= range_start) & (expert < range_start + 64)
            base = tl.load(Offsets + range_start)
        else:
            start, end = _activation_stripe(start, end, STRIPE_START, STRIPE_ROWS)
    else:
        start, end = _activation_stripe(start, end, STRIPE_START, STRIPE_ROWS)
    return expert, start, end, base, enabled


@triton.jit
def quantize_expert_rows(X, Codes, Scales, Globals, Offsets, ExpertOffsets, Layer, ColdStageSlots,
                         WIDTH: tl.constexpr, PLANES: tl.constexpr, EXPERTS: tl.constexpr,
                         MODE: tl.constexpr, ROWS: tl.constexpr = 1, STRIPE_START: tl.constexpr = 0,
                         STRIPE_ROWS: tl.constexpr = 0, EXPERT_RANGE: tl.constexpr = False):
    expert, start, end, base, enabled = _staged_activation_rows(
        Offsets, ColdStageSlots, MODE, EXPERTS, STRIPE_START, STRIPE_ROWS, EXPERT_RANGE,
    )
    if MODE != 2:
        enabled &= tl.load(ExpertOffsets + 2 * (Layer * EXPERTS + expert)) >= 0
    if enabled:
        for begin in range(start + tl.program_id(0) * ROWS, end, tl.num_programs(0) * ROWS):
            _quantize_rows(X, Codes, Scales, Globals, begin + tl.arange(0, ROWS), end,
                           WIDTH, PLANES, ROWS, base)


@triton.jit
def _weight_tile(Bank, n, kk, gg, valid_n, N: tl.constexpr, K: tl.constexpr, EVICTION: tl.constexpr = None):
    packed = tl.load(Bank + n[:, None] * (K // 2) + kk[None, :], valid_n[:, None], 0, eviction_policy=EVICTION)
    scales = tl.load(Bank + N * (K // 2) + n[:, None] * (K // 16) + gg[None, :],
                     valid_n[:, None], 0, eviction_policy=EVICTION)
    return tl.trans(packed), scales.to(tl.float8e4nv, bitcast=True)


@triton.jit
def _store_grouped_down(result, amax, wscale, token, route, n, live, valid_n, Output, Scores,
                        TOP_K: tl.constexpr, N: tl.constexpr, WARPS_M: tl.constexpr,
                        WARPS_N: tl.constexpr, FIXED_POINT_SCALE: tl.constexpr):
    result *= amax[:, None] * wscale
    destination = token * TOP_K + route
    mask = live[:, None] & valid_n[None, :]
    layout: tl.constexpr = tle.gpu.MmaEncoding([2, 0], [WARPS_M, WARPS_N], [16, 8])
    if FIXED_POINT_SCALE:
        tl.static_assert(TOP_K <= 8)
        tl.static_assert(Output.dtype.element_ty == tl.int32)
        score = tl.load(Scores + destination, live, 0.0)
        # Preserve the BF16 part rounding and limit the magnitude of every
        # contribution to the largest FP32 integer below INT32_MAX / 8.
        weighted = result.to(tl.bfloat16).to(tl.float32) * score[:, None]
        contribution = libdevice.rint(tl.clamp(weighted * FIXED_POINT_SCALE, -268435440., 268435440.))
        output = tle.gpu.set_layout(Output + token[:, None] * N + n[None, :], layout)
        tl.atomic_add(output, contribution.to(tl.int32), mask=mask, sem="relaxed")
    else:
        output = tle.gpu.set_layout(Output + destination[:, None] * N + n[None, :], layout)
        tl.store(output, result, mask)


@triton.jit
def _grouped_down_k512(weight, wscale, n, valid_n, first_begin, end,
                       SortedTokens, SortedRoutes, Codes, Scales, Globals, Output, Scores,
                       TOP_K: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                       BM: tl.constexpr, BN: tl.constexpr, SPLIT_M: tl.constexpr,
                       WARPS_M: tl.constexpr, WARPS_N: tl.constexpr, FIXED_POINT_SCALE: tl.constexpr):
    kk0 = tl.arange(0, 128)
    gg0 = tl.arange(0, 16)
    w0, sw0 = _weight_tile(weight, n, kk0, gg0, valid_n, N, K)
    kk1 = 128 + tl.arange(0, 128)
    gg1 = 16 + tl.arange(0, 16)
    w1, sw1 = _weight_tile(weight, n, kk1, gg1, valid_n, N, K)
    for begin in range(first_begin, end, SPLIT_M * BM):
        m = begin + tl.arange(0, BM)
        m_ok = m < end
        a0 = tl.load(Codes + m[:, None] * (K // 2) + kk0[None, :], m_ok[:, None], 0)
        sa0 = tl.load(Scales + m[:, None] * (K // 16) + gg0[None, :], m_ok[:, None], 0).to(
            tl.float8e4nv, bitcast=True)
        result = tl.dot_scaled(a0, sa0, "e2m1", w0, sw0, "e2m1", tl.zeros((BM, BN), tl.float32))
        a1 = tl.load(Codes + m[:, None] * (K // 2) + kk1[None, :], m_ok[:, None], 0)
        sa1 = tl.load(Scales + m[:, None] * (K // 16) + gg1[None, :], m_ok[:, None], 0).to(
            tl.float8e4nv, bitcast=True)
        result = tl.dot_scaled(a1, sa1, "e2m1", w1, sw1, "e2m1", result)
        amax = tl.load(Globals + m, m_ok, 0)
        token = tl.load(SortedTokens + m, m_ok, 0)
        route = tl.load(SortedRoutes + m, m_ok, 0)
        _store_grouped_down(result, amax, wscale, token, route, n, m_ok, valid_n, Output, Scores,
                            TOP_K, N, WARPS_M, WARPS_N, FIXED_POINT_SCALE)


@triton.jit
def _grouped_gate_pair(weight, up, Codes, Scales, source, live,
                       N: tl.constexpr, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                       BK: tl.constexpr, STAGES: tl.constexpr, EVICT_LAST: tl.constexpr):
    col = tl.arange(0, 2 * BN)
    n = tl.program_id(0) * BN + col % BN
    bank = tl.where(col < BN, weight, up)
    acc = tl.zeros((BM, 2 * BN), tl.float32)
    for k in tl.range(K // BK, num_stages=STAGES):
        kk = k * (BK // 2) + tl.arange(0, BK // 2)
        gg = k * (BK // 16) + tl.arange(0, BK // 16)
        policy: tl.constexpr = "evict_last" if EVICT_LAST else "evict_first"
        packed, scales = _weight_tile(bank[:, None], n, kk, gg, n < N, N, K, policy)
        a = tl.load(Codes + source[:, None] * (K // 2) + kk[None, :], live[:, None], 0)
        sa = tl.load(Scales + source[:, None] * (K // 16) + gg[None, :], live[:, None], 0)
        acc = tl.dot_scaled(a, sa.to(tl.float8e4nv, bitcast=True), "e2m1", packed, scales, "e2m1", acc)
    return tl.split(acc.reshape(BM, 2, BN).permute(0, 2, 1))


@triton.jit
def _expert_for_block(offsets, block, EXPERTS: tl.constexpr):
    lo = 0
    hi = EXPERTS
    for _ in tl.static_range(8):
        mid = (lo + hi) // 2
        starts_before = tl.load(offsets + mid) <= block
        lo = tl.where(starts_before, mid, lo)
        hi = tl.where(starts_before, hi, mid)
    return lo


@triton.jit
def _resident_gate_rows(Offsets, BlockTasks, block, EXPERTS: tl.constexpr,
                        STRIPE_START: tl.constexpr, STRIPE_ROWS: tl.constexpr, TASK_ROWS: tl.constexpr):
    expert = _expert_for_block(BlockTasks, block, EXPERTS)
    start = tl.load(Offsets + expert)
    end = tl.load(Offsets + expert + 1)
    activation_base = STRIPE_START
    stripe: tl.constexpr = STRIPE_START // STRIPE_ROWS
    if tl.load(BlockTasks + (4 - stripe) * (EXPERTS + 1)):
        activation_base = tl.load(Offsets + stripe * 64)
    else:
        start, end = _activation_stripe(start, end, STRIPE_START, STRIPE_ROWS)
    begin = start + (block - tl.load(BlockTasks + expert)) * TASK_ROWS
    return expert, begin, tl.minimum(end, begin + TASK_ROWS), activation_base


@triton.jit
def grouped_project(Resident, Cold, Layers, ExpertOffsets, Offsets, SortedTokens, SortedRoutes,
                    Codes, Scales, Globals, Output, Layer, Scores=None,
                    EXPERTS: tl.constexpr = 0, TOP_K: tl.constexpr = 0, N: tl.constexpr = 0, K: tl.constexpr = 0,
                    GATE_UP: tl.constexpr = False, BM: tl.constexpr = 32,
                    BN: tl.constexpr = 128, BK: tl.constexpr = 128,
                    PLANES: tl.constexpr = 1, STAGES: tl.constexpr = 2,
                    WARPS_M: tl.constexpr = 1, WARPS_N: tl.constexpr = 4,
                    SPLIT_M: tl.constexpr = 1,
                    MODE: tl.constexpr = 0, ColdStaging=None, ColdStageSlots=None,
                    SLOT_BYTES: tl.constexpr = 0, PAIRED_GATE: tl.constexpr = False,
                    FUSED_ACTIVATION: tl.constexpr = False, RouteScales=None, RouteGlobals=None,
                    STRIPE_START: tl.constexpr = 0, STRIPE_ROWS: tl.constexpr = 0,
                    FIXED_POINT_SCALE: tl.constexpr = 0, EXPERT_RANGE: tl.constexpr = False,
                    BlockTasks=None, TASK_ROWS: tl.constexpr = 0, EVICT_LAST: tl.constexpr = False):
    tl.static_assert(MODE >= 0 and MODE <= 2)
    if TASK_ROWS:
        tl.static_assert(EXPERTS == 256 and GATE_UP and MODE == 1)
        block = tl.program_id(1)
        if block >= tl.load(BlockTasks + EXPERTS):
            return
        expert, first_begin, end, activation_base = _resident_gate_rows(
            Offsets, BlockTasks, block, EXPERTS, STRIPE_START, STRIPE_ROWS, TASK_ROWS,
        )
        in_range = True
    else:
        expert, start, end, activation_base, in_range = _staged_activation_rows(
            Offsets, ColdStageSlots, MODE, EXPERTS, STRIPE_START, STRIPE_ROWS, EXPERT_RANGE,
        )
        first_begin = start + tl.program_id(2) * BM
    index = ExpertOffsets + 2 * (Layer * EXPERTS + expert)
    resident = tl.load(index)
    if MODE == 1:
        enabled = resident >= 0
    elif MODE == 2:
        stage_slot = tl.load(ColdStageSlots + expert)
        enabled = (resident < 0) & (stage_slot >= 0)
    else:
        enabled = True
    if (first_begin < end) & enabled & in_range:
        layer = Layers + Layer * 18
        # The bank verifier checks page-aligned slots and 128-byte component alignment.
        if MODE == 1:
            base = Resident
            offset = tl.load(layer + 2) + resident
        elif MODE == 2:
            base = ColdStaging
            offset = stage_slot.to(tl.int64) * SLOT_BYTES
        else:
            base = tl.where(resident >= 0, Resident, Cold)
            offset = tl.where(resident >= 0, tl.load(layer + 2) + resident,
                              tl.load(layer + 4) + tl.load(index + 1))
        bank = base + tl.multiple_of(offset, 128)
        weight = bank + tl.multiple_of(tl.load(layer + (6 if GATE_UP else 14)), 128)
        wscale = tl.load((weight + N * (K // 2 + K // 16)).to(tl.pointer_type(tl.float32)))
        if GATE_UP:
            up = bank + tl.multiple_of(tl.load(layer + 10), 128)
            uscale = tl.load((up + N * (K // 2 + K // 16)).to(tl.pointer_type(tl.float32)))

        n = tl.program_id(0) * BN + tl.arange(0, BN)
        # Striped launches cover only full column tiles.
        valid_n = (n < N) | tl.full((BN,), STRIPE_ROWS > 0 and N % BN == 0, tl.int1)
        # Keeping both weight tiles live spills for the wider eight-warp down tile.
        cold_atomic: tl.constexpr = MODE == 2 and FIXED_POINT_SCALE > 0
        if (not GATE_UP) and (K == 512) and (BK == 256) and (PLANES == 1) and (BM < 128) and not cold_atomic:
            _grouped_down_k512(
                weight, wscale, n, valid_n, first_begin, end,
                SortedTokens, SortedRoutes, Codes, Scales, Globals, Output, Scores,
                TOP_K, N, K, BM, BN, SPLIT_M, WARPS_M, WARPS_N, FIXED_POINT_SCALE,
            )
        else:
            for begin in range(first_begin, end, SPLIT_M * BM):
                m = begin + tl.arange(0, BM)
                source = tl.load(SortedTokens + m, m < end, 0) if GATE_UP else m
                if GATE_UP and PAIRED_GATE:
                    tl.static_assert(PLANES == 1)
                    result, up_result = _grouped_gate_pair(
                        weight, up, Codes, Scales, source, m < end, N, K, BM, BN, BK, STAGES, EVICT_LAST,
                    )
                else:
                    result = tl.zeros((BM, BN), tl.float32)
                    if GATE_UP:
                        up_result = tl.zeros((BM, BN), tl.float32)
                    for k in tl.range(0, K // BK, num_stages=1 if cold_atomic else STAGES):
                        kk = k * (BK // 2) + tl.arange(0, BK // 2)
                        gg = k * (BK // 16) + tl.arange(0, BK // 16)
                        evict: tl.constexpr = ("evict_last" if EVICT_LAST else
                                               "evict_first" if BN == 128 and BK == 256 else "") if GATE_UP else ""
                        w, sw = _weight_tile(weight, n, kk, gg, valid_n, N, K, evict)
                        for plane in tl.static_range(PLANES):
                            slot = source * PLANES + plane
                            a = tl.load(Codes + slot[:, None] * (K // 2) + kk[None, :], m[:, None] < end, 0)
                            sa = tl.load(Scales + slot[:, None] * (K // 16) + gg[None, :], m[:, None] < end, 0)
                            sa = sa.to(tl.float8e4nv, bitcast=True)
                            result = tl.dot_scaled(a, sa, "e2m1", w, sw, "e2m1", result)
                            if GATE_UP:
                                u, su = _weight_tile(up, n, kk, gg, valid_n, N, K, evict)
                                up_result = tl.dot_scaled(a, sa, "e2m1", u, su, "e2m1", up_result)
                amax = tl.load(Globals + source, m < end, 0)
                if GATE_UP:
                    result *= amax[:, None] * wscale
                    up_result *= amax[:, None] * uscale
                    destination = m - activation_base
                    result = (result / (1.0 + tl.exp(-result))) * up_result
                    if FUSED_ACTIVATION:
                        tl.static_assert(BN == N and PLANES == 1)
                        # Preserve the original activation workspace's rounding.
                        _quantize_activation(
                            result.to(tl.bfloat16).to(tl.float32), Output, RouteScales, RouteGlobals,
                            m, m < end, N, PLANES, BM,
                        )
                    else:
                        layout: tl.constexpr = tle.gpu.MmaEncoding([2, 0], [WARPS_M, WARPS_N], [16, 8])
                        output = tle.gpu.set_layout(Output + destination[:, None] * N + n[None, :], layout)
                        tl.store(output, result, (m[:, None] < end) & valid_n[None, :])
                else:
                    token = tl.load(SortedTokens + m, m < end, 0)
                    route = tl.load(SortedRoutes + m, m < end, 0)
                    _store_grouped_down(result, amax, wscale, token, route, n, m < end, valid_n, Output, Scores,
                                        TOP_K, N, WARPS_M, WARPS_N, FIXED_POINT_SCALE)


@triton.jit
def combine_routes(Parts, Scores, Output, TOP_K: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    token = tl.program_id(1)
    col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    result = tl.full((BLOCK,), 0, tl.float32)
    for route in tl.static_range(TOP_K):
        pair = token * TOP_K + route
        result = result + tl.load(Scores + pair) * tl.load(Parts + pair * WIDTH + col, col < WIDTH, 0).to(tl.float32)
    tl.store(Output + token * WIDTH + col, result, col < WIDTH)
