# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120 grouped NVFP4 kernels over the ModelOpt expert-bank ABI."""

import triton
import triton.experimental.tle.language as tle
import triton.language as tl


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
                  SCAN_BLOCKS: tl.constexpr, Snapshot=None, ExpertOffsets=None, Layer=0):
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
def quantize_rows(X, Codes, Scales, Globals, ZeroOut=None, WIDTH: tl.constexpr = 0, PLANES: tl.constexpr = 1):
    """Encode the activation and its residuals as additive NVFP4 planes."""
    row = tl.program_id(0) + tl.arange(0, 1)
    _quantize_rows(X, Codes, Scales, Globals, row, row + 1, WIDTH, PLANES, 1)
    if ZeroOut is not None:
        col = tl.arange(0, WIDTH)
        tl.store(ZeroOut + row[:, None] * WIDTH + col[None, :], 0.0)


@triton.jit
def _quantize_rows(X, Codes, Scales, Globals, row, end,
                   WIDTH: tl.constexpr, PLANES: tl.constexpr, ROWS: tl.constexpr):
    col = tl.arange(0, WIDTH)
    active = row < end
    x = tl.load(X + row[:, None] * WIDTH + col[None, :], active[:, None], 0.0).to(tl.float32)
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
def quantize_expert_rows(X, Codes, Scales, Globals, Offsets, ExpertOffsets, Layer, ColdStageSlots,
                         WIDTH: tl.constexpr, PLANES: tl.constexpr, EXPERTS: tl.constexpr,
                         MODE: tl.constexpr, ROWS: tl.constexpr = 1):
    expert = tl.program_id(1)
    if MODE == 2:
        expert = tl.load(ColdStageSlots + EXPERTS + expert)
        enabled = True
    else:
        enabled = tl.load(ExpertOffsets + 2 * (Layer * EXPERTS + expert)) >= 0
    if enabled:
        start = tl.load(Offsets + expert)
        end = tl.load(Offsets + expert + 1)
        for begin in range(start + tl.program_id(0) * ROWS, end, tl.num_programs(0) * ROWS):
            _quantize_rows(X, Codes, Scales, Globals, begin + tl.arange(0, ROWS), end, WIDTH, PLANES, ROWS)


@triton.jit
def _weight_tile(Bank, n, kk, gg, valid_n, N: tl.constexpr, K: tl.constexpr):
    packed = tl.load(Bank + n[:, None] * (K // 2) + kk[None, :], valid_n[:, None], 0)
    scales = tl.load(Bank + N * (K // 2) + n[:, None] * (K // 16) + gg[None, :], valid_n[:, None], 0)
    return tl.trans(packed), scales.to(tl.float8e4nv, bitcast=True)


@triton.jit
def _grouped_down_k512(weight, wscale, n, valid_n, first_begin, end,
                       SortedTokens, SortedRoutes, Codes, Scales, Globals, Output, Scores,
                       TOP_K: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                       BM: tl.constexpr, BN: tl.constexpr, SPLIT_M: tl.constexpr,
                       WARPS_M: tl.constexpr, WARPS_N: tl.constexpr):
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
        if Scores is not None:
            sc = tl.load(Scores + token * TOP_K + route, m_ok, 0.0)
            result *= (amax * wscale * sc)[:, None]
            tl.atomic_add(Output + token[:, None] * N + n[None, :], result,
                          mask=m_ok[:, None] & valid_n[None, :])
        else:
            result *= amax[:, None] * wscale
            destination = token * TOP_K + route
            layout: tl.constexpr = tle.gpu.MmaEncoding([2, 0], [WARPS_M, WARPS_N], [16, 8])
            output = tle.gpu.set_layout(Output + destination[:, None] * N + n[None, :], layout)
            tl.store(output, result, m_ok[:, None] & valid_n[None, :])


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
                    SLOT_BYTES: tl.constexpr = 0):
    tl.static_assert(MODE >= 0 and MODE <= 2)
    expert = tl.program_id(1)
    if MODE == 2:
        expert = tl.load(ColdStageSlots + EXPERTS + expert)
    start = tl.load(Offsets + expert)
    end = tl.load(Offsets + expert + 1)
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
    if (first_begin < end) & enabled:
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
        valid_n = n < N
        if (not GATE_UP) and (K == 512) and (BK == 256) and (PLANES == 1):
            _grouped_down_k512(
                weight, wscale, n, valid_n, first_begin, end,
                SortedTokens, SortedRoutes, Codes, Scales, Globals, Output, Scores,
                TOP_K, N, K, BM, BN, SPLIT_M, WARPS_M, WARPS_N,
            )
        else:
            for begin in range(first_begin, end, SPLIT_M * BM):
                m = begin + tl.arange(0, BM)
                source = tl.load(SortedTokens + m, m < end, 0) if GATE_UP else m
                result = tl.zeros((BM, BN), tl.float32)
                if GATE_UP:
                    up_result = tl.zeros((BM, BN), tl.float32)
                for k in tl.range(0, K // BK, num_stages=STAGES):
                    kk = k * (BK // 2) + tl.arange(0, BK // 2)
                    gg = k * (BK // 16) + tl.arange(0, BK // 16)
                    w, sw = _weight_tile(weight, n, kk, gg, valid_n, N, K)
                    if GATE_UP:
                        u, su = _weight_tile(up, n, kk, gg, valid_n, N, K)
                    for plane in tl.static_range(PLANES):
                        slot = source * PLANES + plane
                        a = tl.load(Codes + slot[:, None] * (K // 2) + kk[None, :], m[:, None] < end, 0)
                        sa = tl.load(Scales + slot[:, None] * (K // 16) + gg[None, :], m[:, None] < end, 0)
                        sa = sa.to(tl.float8e4nv, bitcast=True)
                        result = tl.dot_scaled(a, sa, "e2m1", w, sw, "e2m1", result)
                        if GATE_UP:
                            up_result = tl.dot_scaled(a, sa, "e2m1", u, su, "e2m1", up_result)
                amax = tl.load(Globals + source, m < end, 0)
                if GATE_UP:
                    result *= amax[:, None] * wscale
                    up_result *= amax[:, None] * uscale
                    destination = m
                    result = (result / (1.0 + tl.exp(-result))) * up_result
                    layout: tl.constexpr = tle.gpu.MmaEncoding([2, 0], [WARPS_M, WARPS_N], [16, 8])
                    output = tle.gpu.set_layout(Output + destination[:, None] * N + n[None, :], layout)
                    tl.store(output, result, (m[:, None] < end) & valid_n[None, :])
                else:
                    token = tl.load(SortedTokens + m, m < end, 0)
                    route = tl.load(SortedRoutes + m, m < end, 0)
                    if Scores is not None:
                        sc = tl.load(Scores + token * TOP_K + route, m < end, 0.0)
                        result *= (amax * wscale * sc)[:, None]
                        tl.atomic_add(Output + token[:, None] * N + n[None, :], result,
                                      mask=(m[:, None] < end) & valid_n[None, :])
                    else:
                        result *= amax[:, None] * wscale
                        destination = token * TOP_K + route
                        layout: tl.constexpr = tle.gpu.MmaEncoding([2, 0], [WARPS_M, WARPS_N], [16, 8])
                        output = tle.gpu.set_layout(Output + destination[:, None] * N + n[None, :], layout)
                        tl.store(output, result, (m[:, None] < end) & valid_n[None, :])


@triton.jit
def combine_routes(Parts, Scores, Output, TOP_K: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    token = tl.program_id(1)
    col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    result = tl.full((BLOCK,), 0, tl.float32)
    for route in tl.static_range(TOP_K):
        pair = token * TOP_K + route
        result = result + tl.load(Scores + pair) * tl.load(Parts + pair * WIDTH + col, col < WIDTH, 0).to(tl.float32)
    tl.store(Output + token * WIDTH + col, result, col < WIDTH)
