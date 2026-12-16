# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Ascend vector kernels for native and planar Q4_0 expert banks."""

import triton
import triton.language as tl
from flagmega.codegen.triton.layout.ascend_extensions import extract_slice

from flagmega.codegen.triton.renderers.quantized.ascend_small_block_proj import planar_q4_source


@triton.jit
def _load_activations(value, start, K_BLOCKS: tl.constexpr, BLOCKS: tl.constexpr):
    k = start * 32 + tl.arange(0, BLOCKS * 32)
    return tl.load(value + k, k < K_BLOCKS * 32, other=0.0).reshape((BLOCKS, 32))


@triton.jit
def _block_products(bank, row_start, start, x, N: tl.constexpr, K_BLOCKS: tl.constexpr,
                    TILE_N: tl.constexpr, BLOCKS: tl.constexpr, ALIGNED: tl.constexpr):
    rows = row_start + tl.arange(0, TILE_N)
    blocks = start + tl.arange(0, BLOCKS)
    block_offsets = rows[:, None] * (K_BLOCKS * 18) + blocks[None, :] * 18
    payload = bank + block_offsets[:, :, None] + 2 + tl.arange(0, 16)[None, None, :]
    if N % TILE_N == 0 and K_BLOCKS % BLOCKS == 0:
        active = None
    else:
        active = (rows[:, None] < N) & (blocks[None, :] < K_BLOCKS)
    if active is None:
        packed = tl.load(payload)
    else:
        packed = tl.load(payload, active[:, :, None], other=0)
    if ALIGNED:
        scale_ptr = bank.to(tl.pointer_type(tl.float16)) + block_offsets // 2
        if active is None:
            scale = tl.load(scale_ptr)
        else:
            scale = tl.load(scale_ptr, active, other=0.0)
    else:
        header_ptr = bank + block_offsets[:, :, None] + tl.arange(0, 2)[None, None, :]
        if active is None:
            header = tl.load(header_ptr).to(tl.int32)
        else:
            header = tl.load(header_ptr, active[:, :, None], other=0).to(tl.int32)
        shift = tl.arange(0, 2)[None, None, :] * 8
        scale = tl.sum(header << shift, axis=2).to(tl.int16).to(tl.float16, bitcast=True)
    low_x = extract_slice(x, (0, 0), (BLOCKS, 16), (1, 1))
    high_x = extract_slice(x, (0, 16), (BLOCKS, 16), (1, 1))
    packed = packed.to(tl.int16)
    low = ((packed & 15) - 8).to(tl.float32)
    high = (((packed >> 4) & 15) - 8).to(tl.float32)
    products = low * low_x[None, :, :] + high * high_x[None, :, :]
    return (products * scale[:, :, None].to(tl.float32)).reshape((TILE_N, BLOCKS * 16))


@triton.jit
def q4_0_gate_up(value, ids, gate, up, result, N: tl.constexpr, K: tl.constexpr, ROUTES: tl.constexpr,
                 TILE_N: tl.constexpr, BLK_BLOCKS: tl.constexpr, ALIGNED: tl.constexpr, HOIST_X: tl.constexpr,
                 STAGES: tl.constexpr = 1):
    K_BLOCKS: tl.constexpr = K // 32
    TILES: tl.constexpr = triton.cdiv(N, TILE_N)
    TOTAL_TASKS: tl.constexpr = ROUTES * TILES
    ACC_SIZE: tl.constexpr = BLK_BLOCKS * 16
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    if HOIST_X:
        PADDED_BLOCKS: tl.constexpr = triton.cdiv(K_BLOCKS, BLK_BLOCKS) * BLK_BLOCKS
        hoisted = _load_activations(value, 0, K_BLOCKS, PADDED_BLOCKS)
    for task_id in tl.range(pid, TOTAL_TASKS, num_progs):
        route = task_id // TILES
        row_start = (task_id - route * TILES) * TILE_N
        expert_id = tl.load(ids + route).to(tl.int64)
        offset = expert_id * (N * K_BLOCKS * 18)
        gate_part = tl.zeros((TILE_N, ACC_SIZE), tl.float32)
        up_part = tl.zeros((TILE_N, ACC_SIZE), tl.float32)
        for start in tl.range(0, K_BLOCKS, BLK_BLOCKS, num_stages=STAGES):
            if HOIST_X:
                x = extract_slice(hoisted, (start, 0), (BLK_BLOCKS, 32), (1, 1))
            else:
                x = _load_activations(value, start, K_BLOCKS, BLK_BLOCKS)
            gate_part += _block_products(gate + offset, row_start, start, x, N, K_BLOCKS, TILE_N, BLK_BLOCKS,
                                         ALIGNED)
            up_part += _block_products(up + offset, row_start, start, x, N, K_BLOCKS, TILE_N, BLK_BLOCKS,
                                       ALIGNED)
        g = tl.sum(gate_part, axis=1)
        u = tl.sum(up_part, axis=1)
        rows = row_start + tl.arange(0, TILE_N)
        tl.store(result + route * N + rows, (g / (1.0 + tl.exp(-g))) * u, rows < N)


@triton.jit
def q4_0_down(value, ids, bank, scores, result, N: tl.constexpr, K: tl.constexpr, ROUTES: tl.constexpr,
              TILE_N: tl.constexpr, BLK_BLOCKS: tl.constexpr, ALIGNED: tl.constexpr,
              STAGES: tl.constexpr = 1):
    K_BLOCKS: tl.constexpr = K // 32
    TOTAL_TASKS: tl.constexpr = triton.cdiv(N, TILE_N)
    ACC_SIZE: tl.constexpr = BLK_BLOCKS * 16
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for task_id in tl.range(pid, TOTAL_TASKS, num_progs):
        row_start = task_id * TILE_N
        output = tl.zeros((TILE_N,), tl.float32)
        for route in tl.range(0, ROUTES):
            expert_id = tl.load(ids + route).to(tl.int64)
            score = tl.load(scores + route)
            expert = bank + expert_id * (N * K_BLOCKS * 18)
            partial = tl.zeros((TILE_N, ACC_SIZE), tl.float32)
            for start in tl.range(0, K_BLOCKS, BLK_BLOCKS, num_stages=STAGES):
                x = _load_activations(value + route * K, start, K_BLOCKS, BLK_BLOCKS)
                partial += _block_products(expert, row_start, start, x, N, K_BLOCKS, TILE_N, BLK_BLOCKS,
                                           ALIGNED)
            output += tl.sum(partial, axis=1) * score
        rows = row_start + tl.arange(0, TILE_N)
        tl.store(result + rows, output, rows < N)


@triton.jit
def _planar_weights(bank, expert, rows, cols, blocks, N: tl.constexpr, K: tl.constexpr,
                    TILE_N: tl.constexpr, TILE_K: tl.constexpr, FP32_SCALES: tl.constexpr = False):
    bank += expert * (N * (K // 32) * 18)
    code_ptr = bank + rows[:, None] * (K // 2) + cols[None, :]
    scales = (bank + N * (K // 2)).to(tl.pointer_type(tl.float16))
    scale_ptr = scales + rows[:, None] * (K // 32) + blocks[None, :]
    if FP32_SCALES and N % TILE_N == 0 and K % TILE_K == 0:
        codes = tl.load(code_ptr)
        scales = tl.load(scale_ptr)
    else:
        codes = tl.load(code_ptr, (rows[:, None] < N) & (cols[None, :] < K // 2), 0)
        scales = tl.load(scale_ptr, (rows[:, None] < N) & (blocks[None, :] < K // 32), 0)
    if FP32_SCALES:
        scales = scales.to(tl.float32)
    scales = tl.broadcast_to(scales[:, :, None], (TILE_N, TILE_K // 32, 16)).reshape(
        (TILE_N, TILE_K // 2))
    return codes.to(tl.int16), scales


@triton.jit
def _vector_products(lo_x, hi_x, bank, expert, rows, cols, blocks, N: tl.constexpr, K: tl.constexpr,
                     TILE_N: tl.constexpr, TILE_K: tl.constexpr):
    codes, scales = _planar_weights(bank, expert, rows, cols, blocks, N, K, TILE_N, TILE_K)
    lo = ((codes & 15) - 8).to(tl.float32)
    hi = ((codes >> 4) - 8).to(tl.float32)
    return (lo * lo_x[None, :] + hi * hi_x[None, :]) * scales.to(tl.float32)


@triton.jit
def _planar_projection(value, bank, expert, rows, N: tl.constexpr, K: tl.constexpr,
                 TILE_N: tl.constexpr, TILE_K: tl.constexpr):
    accum = tl.zeros((TILE_N, TILE_K // 2), tl.float32)
    for t in range(triton.cdiv(K, TILE_K)):
        cols = t * (TILE_K // 2) + tl.arange(0, TILE_K // 2)
        blocks = t * (TILE_K // 32) + tl.arange(0, TILE_K // 32)
        k = t * TILE_K + tl.arange(0, TILE_K)
        x = tl.load(value + k, k < K, 0).reshape((TILE_K // 32, 32))
        x_lo = extract_slice(x, (0, 0), (TILE_K // 32, 16), (1, 1)).reshape((TILE_K // 2,))
        x_hi = extract_slice(x, (0, 16), (TILE_K // 32, 16), (1, 1)).reshape((TILE_K // 2,))
        accum += _vector_products(x_lo, x_hi, bank, expert, rows, cols, blocks, N, K, TILE_N, TILE_K)
    return tl.sum(accum, 1)


@triton.jit
def _prepare_planar_activation(value, K: tl.constexpr):
    lo, hi = planar_q4_source(value, K)
    # Packed code p is lo_code + 16 * hi_code. Factor the two centered
    # nibble products into p * lo + hi_code * delta + bias.
    return lo, hi - 16.0 * lo, -8.0 * (lo + hi)


@triton.jit
def _prepared_activation_tile(lo, delta, bias, start, TILE_K: tl.constexpr):
    GROUPS: tl.constexpr = TILE_K // 32
    start_group = start // 32
    lo = extract_slice(lo, (start_group, 0), (GROUPS, 16), (1, 1))
    delta = extract_slice(delta, (start_group, 0), (GROUPS, 16), (1, 1))
    bias = extract_slice(bias, (start_group, 0), (GROUPS, 16), (1, 1))
    return lo.reshape((TILE_K // 2,)), delta.reshape((TILE_K // 2,)), bias.reshape((TILE_K // 2,))


@triton.jit
def _accumulate_planar_tile(acc, lo, delta, bias, bank, expert, rows, start, N: tl.constexpr, K: tl.constexpr,
                            TILE_N: tl.constexpr, TILE_K: tl.constexpr):
    cols = start // 2 + tl.arange(0, TILE_K // 2)
    groups = start // 32 + tl.arange(0, TILE_K // 32)
    codes, scales = _planar_weights(bank, expert, rows, cols, groups, N, K, TILE_N, TILE_K, True)
    products = tl.fma((codes >> 4).to(tl.float32), delta[None, :], codes.to(tl.float32) * lo[None, :])
    return tl.fma(products + bias[None, :], scales.to(tl.float32), acc)


@triton.jit
def _prepared_gate_up_tile(lo, delta, bias, gate, up, expert, rows, N: tl.constexpr, K: tl.constexpr,
                           TILE_N: tl.constexpr, TILE_K: tl.constexpr, STAGES: tl.constexpr):
    g_acc = tl.zeros((TILE_N, TILE_K // 2), tl.float32)
    u_acc = tl.zeros((TILE_N, TILE_K // 2), tl.float32)
    for start in tl.range(0, K, TILE_K, num_stages=STAGES):
        xlo, xdelta, xbias = _prepared_activation_tile(lo, delta, bias, start, TILE_K)
        g_acc = _accumulate_planar_tile(g_acc, xlo, xdelta, xbias, gate, expert, rows, start,
                                        N, K, TILE_N, TILE_K)
        u_acc = _accumulate_planar_tile(u_acc, xlo, xdelta, xbias, up, expert, rows, start,
                                        N, K, TILE_N, TILE_K)
    g = tl.sum(g_acc, 1)
    u = tl.sum(u_acc, 1)
    return (g / (1.0 + tl.exp(-g))) * u


@triton.jit
def q4_0_planar_gate_up(value, ids, gate, up, result, N: tl.constexpr, K: tl.constexpr,
                        ROUTES: tl.constexpr, TILE_N: tl.constexpr, TILE_K: tl.constexpr,
                        PREPARE_X: tl.constexpr = False, STAGES: tl.constexpr = 1):
    TILES: tl.constexpr = triton.cdiv(N, TILE_N)
    pid = tl.program_id(0)
    grid = tl.num_programs(0)
    if PREPARE_X and K <= 8192:
        lo, delta, bias = _prepare_planar_activation(value, K)
        # Assign each program to one expert when the launch has at least as
        # many programs as routes, so its ID and bank bases stay loop invariant.
        if grid >= ROUTES:
            route = pid % ROUTES
            expert = tl.load(ids + route).to(tl.int64)
            first = route * TILES + pid // ROUTES
            last = (route + 1) * TILES
            step = grid // ROUTES + (route < grid % ROUTES)
            for task in tl.range(first, last, step):
                rows = task % TILES * TILE_N + tl.arange(0, TILE_N)
                y = _prepared_gate_up_tile(lo, delta, bias, gate, up, expert, rows, N, K, TILE_N, TILE_K, STAGES)
                tl.store(result + route * N + rows, y, rows < N)
        else:
            for task in tl.range(pid, ROUTES * TILES, grid):
                route = task // TILES
                rows = task % TILES * TILE_N + tl.arange(0, TILE_N)
                expert = tl.load(ids + route).to(tl.int64)
                y = _prepared_gate_up_tile(lo, delta, bias, gate, up, expert, rows, N, K, TILE_N, TILE_K, STAGES)
                tl.store(result + route * N + rows, y, rows < N)
    else:
        for task in tl.range(pid, ROUTES * TILES, grid):
            route = task // TILES
            rows = task % TILES * TILE_N + tl.arange(0, TILE_N)
            expert = tl.load(ids + route).to(tl.int64)
            g = _planar_projection(value, gate, expert, rows, N, K, TILE_N, TILE_K)
            u = _planar_projection(value, up, expert, rows, N, K, TILE_N, TILE_K)
            tl.store(result + route * N + rows, (g / (1.0 + tl.exp(-g))) * u, rows < N)


@triton.jit
def _weighted_planar_down_tile(value, ids, bank, scores, rows, N: tl.constexpr, K: tl.constexpr,
                               ROUTES: tl.constexpr, TILE_N: tl.constexpr, TILE_K: tl.constexpr,
                               STAGES: tl.constexpr):
    # Router weighting is linear. Accumulating across routes before the
    # horizontal reduction uses one lane reduction for the entire output tile.
    acc = tl.zeros((TILE_N, TILE_K // 2), tl.float32)
    for route in tl.range(ROUTES):
        expert = tl.load(ids + route).to(tl.int64)
        score = tl.load(scores + route).to(tl.float32)
        lo, delta, bias = _prepare_planar_activation(value + route * K, K)
        lo, delta, bias = lo * score, delta * score, bias * score
        for start in tl.range(0, K, TILE_K, num_stages=STAGES):
            xlo, xdelta, xbias = _prepared_activation_tile(lo, delta, bias, start, TILE_K)
            acc = _accumulate_planar_tile(acc, xlo, xdelta, xbias, bank, expert, rows, start,
                                          N, K, TILE_N, TILE_K)
    return tl.sum(acc, 1)

@triton.jit
def q4_0_planar_down(value, ids, bank, scores, result, N: tl.constexpr, K: tl.constexpr,
                       ROUTES: tl.constexpr, TILE_N: tl.constexpr, TILE_K: tl.constexpr,
                       PREPARE_X: tl.constexpr = False, STAGES: tl.constexpr = 1,
                       WEIGHTED_ACC: tl.constexpr = False):
    pid = tl.program_id(0)
    for task in tl.range(pid, triton.cdiv(N, TILE_N), tl.num_programs(0)):
        rows = task * TILE_N + tl.arange(0, TILE_N)
        if WEIGHTED_ACC:
            out = _weighted_planar_down_tile(value, ids, bank, scores, rows, N, K, ROUTES,
                                             TILE_N, TILE_K, STAGES)
        else:
            out = tl.zeros((TILE_N,), tl.float32)
            for route in range(ROUTES):
                expert = tl.load(ids + route).to(tl.int64)
                score = tl.load(scores + route)
                if PREPARE_X and K <= 8192:
                    lo, delta, bias = _prepare_planar_activation(value + route * K, K)
                    acc = tl.zeros((TILE_N, TILE_K // 2), tl.float32)
                    for start in tl.range(0, K, TILE_K, num_stages=STAGES):
                        xlo, xdelta, xbias = _prepared_activation_tile(lo, delta, bias, start, TILE_K)
                        acc = _accumulate_planar_tile(acc, xlo, xdelta, xbias, bank, expert, rows, start,
                                                      N, K, TILE_N, TILE_K)
                    projected = tl.sum(acc, 1)
                else:
                    projected = _planar_projection(value + route * K, bank, expert, rows, N, K, TILE_N, TILE_K)
                out += projected * score
        tl.store(result + rows, out, rows < N)


@triton.jit
def _kmajor_activation_tile(lo, delta, bias, start, GROUPS: tl.constexpr):
    x_lo = extract_slice(lo, (start, 0), (GROUPS, 16), (1, 1))
    x_delta = extract_slice(delta, (start, 0), (GROUPS, 16), (1, 1))
    group_bias = extract_slice(bias, (start,), (GROUPS,), (1,))
    return x_lo, x_delta, group_bias


@triton.jit
def _kmajor_accumulate(acc, lo, delta, bias, bank, tile, start, score,
                      N: tl.constexpr, K: tl.constexpr, TILE_N: tl.constexpr, GROUPS: tl.constexpr):
    block = tile * (K // 32) + start
    rows = tl.arange(0, TILE_N)
    codes = tl.load(bank + block * (16 * TILE_N)
                    + tl.arange(0, GROUPS * 16)[:, None] * TILE_N + rows[None, :])
    scales = (bank + N * (K // 2)).to(tl.pointer_type(tl.float16))
    scale = tl.load(scales + block * TILE_N + tl.arange(0, GROUPS)[:, None] * TILE_N + rows[None, :])
    high = (codes.to(tl.int16) >> 4).reshape((GROUPS, 16, TILE_N))
    packed = codes.reshape((GROUPS, 16, TILE_N))
    products = tl.fma(packed.to(tl.float32), lo[:, :, None], high.to(tl.float32) * delta[:, :, None])
    return tl.fma(tl.sum(products, axis=1) + bias[:, None], scale.to(tl.float32) * score, acc)


@triton.jit
def _kmajor_gate_up_tile(lo, delta, bias, gate, up, tile, N: tl.constexpr, K: tl.constexpr,
                         TILE_N: tl.constexpr, GROUPS: tl.constexpr, STAGES: tl.constexpr):
    gate_acc = tl.zeros((GROUPS, TILE_N), tl.float32)
    up_acc = tl.zeros((GROUPS, TILE_N), tl.float32)
    for start in tl.range(0, K // 32, GROUPS, num_stages=STAGES):
        x_lo, x_delta, group_bias = _kmajor_activation_tile(lo, delta, bias, start, GROUPS)
        gate_acc = _kmajor_accumulate(gate_acc, x_lo, x_delta, group_bias, gate, tile, start, 1.0,
                                     N, K, TILE_N, GROUPS)
        up_acc = _kmajor_accumulate(up_acc, x_lo, x_delta, group_bias, up, tile, start, 1.0,
                                   N, K, TILE_N, GROUPS)
    g = tl.sum(gate_acc, axis=0)
    u = tl.sum(up_acc, axis=0)
    return (g / (1.0 + tl.exp(-g))) * u


@triton.jit
def q4_0_kmajor_gate_up(value, ids, gate, up, result, N: tl.constexpr, K: tl.constexpr,
                        ROUTES: tl.constexpr, TILE_N: tl.constexpr, TILE_K: tl.constexpr,
                        STAGES: tl.constexpr = 1):
    TILES: tl.constexpr = N // TILE_N
    GROUPS: tl.constexpr = TILE_K // 32
    pid = tl.program_id(0)
    grid = tl.num_programs(0)
    x_lo, x_hi = planar_q4_source(value, K)
    delta = x_hi - 16.0 * x_lo
    bias = -8.0 * tl.sum(x_lo + x_hi, axis=1)
    if grid >= ROUTES:
        route = pid % ROUTES
        expert = tl.load(ids + route).to(tl.int64)
        offset = expert * (N * (K // 32) * 18)
        step = grid // ROUTES + (route < grid % ROUTES)
        for tile in tl.range(pid // ROUTES, TILES, step):
            y = _kmajor_gate_up_tile(x_lo, delta, bias, gate + offset, up + offset, tile,
                                     N, K, TILE_N, GROUPS, STAGES)
            tl.store(result + route * N + tile * TILE_N + tl.arange(0, TILE_N), y)
    else:
        for task in tl.range(pid, ROUTES * TILES, grid):
            route = task // TILES
            tile = task % TILES
            expert = tl.load(ids + route).to(tl.int64)
            offset = expert * (N * (K // 32) * 18)
            y = _kmajor_gate_up_tile(x_lo, delta, bias, gate + offset, up + offset, tile,
                                     N, K, TILE_N, GROUPS, STAGES)
            tl.store(result + route * N + tile * TILE_N + tl.arange(0, TILE_N), y)


@triton.jit
def _kmajor_down_accumulate(acc, lo, delta, bias, bank, tile, score,
                             N: tl.constexpr, K: tl.constexpr, TILE_N: tl.constexpr,
                             GROUPS: tl.constexpr, STAGES: tl.constexpr):
    if GROUPS == K // 32:
        return _kmajor_accumulate(acc, lo, delta, bias, bank, tile, 0, score, N, K, TILE_N, GROUPS)
    for start in tl.range(0, K // 32, GROUPS, num_stages=STAGES):
        x_lo, x_delta, group_bias = _kmajor_activation_tile(lo, delta, bias, start, GROUPS)
        acc = _kmajor_accumulate(acc, x_lo, x_delta, group_bias, bank, tile, start, score, N, K, TILE_N, GROUPS)
    return acc


@triton.jit
def q4_0_kmajor_down(value, ids, bank, scores, result, N: tl.constexpr, K: tl.constexpr,
                     ROUTES: tl.constexpr, TILE_N: tl.constexpr, TILE_K: tl.constexpr,
                     STAGES: tl.constexpr = 1, ROUTE_GROUPS: tl.constexpr = 1):
    TILES: tl.constexpr = N // TILE_N
    GROUPS: tl.constexpr = TILE_K // 32
    ROUTE_CHUNK: tl.constexpr = triton.cdiv(ROUTES, ROUTE_GROUPS)
    PADDED_ROUTES: tl.constexpr = triton.next_power_of_2(ROUTE_CHUNK)
    K_BLOCKS: tl.constexpr = K // 32
    PADDED_BLOCKS: tl.constexpr = triton.next_power_of_2(K_BLOCKS)
    pid = tl.program_id(0)
    grid = tl.num_programs(0)
    # Each program retains its activation coefficients across its output tiles.
    # Bound the hoist for large or unusually wide banks to avoid exhausting UB.
    HOIST_ROUTES: tl.constexpr = PADDED_ROUTES * PADDED_BLOCKS * 32 <= 8192
    route_group = pid % ROUTE_GROUPS
    first_route = route_group * ROUTE_CHUNK
    if HOIST_ROUTES:
        route_offsets = first_route + tl.arange(0, PADDED_ROUTES)
        col = tl.arange(0, PADDED_BLOCKS * 32)
        x = tl.load(value + route_offsets[:, None] * K + col[None, :],
                    (route_offsets[:, None] < ROUTES) & (col[None, :] < K), 0.0).to(tl.float32)
        x = x.reshape((PADDED_ROUTES, PADDED_BLOCKS, 32))
        lo = extract_slice(x, (0, 0, 0), (PADDED_ROUTES, PADDED_BLOCKS, 16), (1, 1, 1))
        hi = extract_slice(x, (0, 0, 16), (PADDED_ROUTES, PADDED_BLOCKS, 16), (1, 1, 1))
        delta = hi - 16.0 * lo
        bias = -8.0 * tl.sum(lo + hi, axis=2)
    step = grid // ROUTE_GROUPS + (route_group < grid % ROUTE_GROUPS)
    for tile in tl.range(pid // ROUTE_GROUPS, TILES, step):
        acc = tl.zeros((GROUPS, TILE_N), tl.float32)
        for slot in tl.range(tl.minimum(ROUTES - first_route, ROUTE_CHUNK)):
            route = first_route + slot
            expert = tl.load(ids + route).to(tl.int64)
            score = tl.load(scores + route).to(tl.float32)
            if HOIST_ROUTES:
                x_lo = extract_slice(lo, (slot, 0, 0), (1, PADDED_BLOCKS, 16), (1, 1, 1)).reshape(
                    (PADDED_BLOCKS, 16))
                x_delta = extract_slice(delta, (slot, 0, 0), (1, PADDED_BLOCKS, 16), (1, 1, 1)).reshape(
                    (PADDED_BLOCKS, 16))
                group_bias = extract_slice(bias, (slot, 0), (1, PADDED_BLOCKS), (1, 1)).reshape((PADDED_BLOCKS,))
            else:
                x_lo, x_hi = planar_q4_source(value + route * K, K)
                x_delta = x_hi - 16.0 * x_lo
                group_bias = -8.0 * tl.sum(x_lo + x_hi, axis=1)
            expert_bank = bank + expert * (N * K_BLOCKS * 18)
            acc = _kmajor_down_accumulate(acc, x_lo, x_delta, group_bias, expert_bank, tile, score,
                                          N, K, TILE_N, GROUPS, STAGES)
        tl.store(result + route_group * N + tile * TILE_N + tl.arange(0, TILE_N), tl.sum(acc, axis=0))


@triton.jit
def q4_0_reduce_down_routes(partials, result, N: tl.constexpr, ROUTE_GROUPS: tl.constexpr,
                            TILE: tl.constexpr):
    cols = tl.program_id(0) * TILE + tl.arange(0, TILE)
    groups = tl.arange(0, triton.next_power_of_2(ROUTE_GROUPS))
    values = tl.load(partials + groups[:, None] * N + cols[None, :],
                     (groups[:, None] < ROUTE_GROUPS) & (cols[None, :] < N), 0.0)
    tl.store(result + cols, tl.sum(values, axis=0), cols < N)


@triton.jit
def _scheduled_activation(value, K: tl.constexpr, FP16_CODES: tl.constexpr):
    lo, hi = planar_q4_source(value, K)
    bias = -8.0 * tl.sum(lo + hi, axis=1)
    if FP16_CODES:
        delta = hi * 0.0625 - lo
        bias -= 16.0 * tl.sum(hi, axis=1)
    else:
        delta = hi - 16.0 * lo
    return lo, delta, bias


@triton.jit
def _scheduled_accumulate(acc, lo, delta, bias, bank, tile, start, score,
                          N: tl.constexpr, K: tl.constexpr, TILE_N: tl.constexpr,
                          GROUPS: tl.constexpr, FP16_CODES: tl.constexpr, FAST_U8: tl.constexpr):
    if not FP16_CODES and not FAST_U8:
        return _kmajor_accumulate(acc, lo, delta, bias, bank, tile, start, score, N, K, TILE_N, GROUPS)

    block = tile * (K // 32) + start
    rows = tl.arange(0, TILE_N)
    lanes = tl.arange(0, GROUPS * 16)
    offsets = block * (16 * TILE_N) + lanes[:, None] * TILE_N + rows[None, :]
    if FP16_CODES:
        code_ptr = bank.to(tl.pointer_type(tl.float16))
        scales = code_ptr + N * (K // 2)
        packed = tl.load(code_ptr + offsets)
        high = (packed.to(tl.uint16, bitcast=True) & 0xffc0).to(tl.float16, bitcast=True)
    else:
        scales = (bank + N * (K // 2)).to(tl.pointer_type(tl.float16))
        codes = tl.load(bank + offsets)
        packed = codes.to(tl.float16)
        high = (codes.to(tl.int16) >> 4).to(tl.float16)
    scale = tl.load(scales + block * TILE_N + tl.arange(0, GROUPS)[:, None] * TILE_N + rows[None, :])
    packed = packed.to(tl.float32).reshape((GROUPS, 16, TILE_N))
    high = high.to(tl.float32).reshape((GROUPS, 16, TILE_N))
    products = tl.fma(packed, lo[:, :, None], high * delta[:, :, None])
    return tl.fma(tl.sum(products, axis=1) + bias[:, None], scale.to(tl.float32) * score, acc)


@triton.jit
def q4_0_scheduled_gate_up(value, ids, gate, up, result, N: tl.constexpr, K: tl.constexpr,
                           ROUTES: tl.constexpr, TILE_N: tl.constexpr, TILE_K: tl.constexpr,
                           STAGES: tl.constexpr, K_SPLITS: tl.constexpr, FP16_CODES: tl.constexpr,
                           FAST_U8: tl.constexpr):
    TILES: tl.constexpr = N // TILE_N
    GROUPS: tl.constexpr = TILE_K // 32
    STEPS: tl.constexpr = K // TILE_K
    BANK_BYTES: tl.constexpr = N * (K // 32) * (34 if FP16_CODES else 18)
    lo, delta, bias = _scheduled_activation(value, K, FP16_CODES)
    for task in tl.range(tl.program_id(0), ROUTES * TILES * K_SPLITS, tl.num_programs(0)):
        tile = task // ROUTES % TILES
        route = task % ROUTES
        split = task // (ROUTES * TILES)
        expert = tl.load(ids + route).to(tl.int64)
        gate_bank = gate + expert * BANK_BYTES
        up_bank = up + expert * BANK_BYTES
        g_acc = tl.zeros((GROUPS, TILE_N), tl.float32)
        u_acc = tl.zeros((GROUPS, TILE_N), tl.float32)
        for step in tl.range(split * STEPS // K_SPLITS, (split + 1) * STEPS // K_SPLITS, num_stages=STAGES):
            start = step * GROUPS
            x_lo, x_delta, group_bias = _kmajor_activation_tile(lo, delta, bias, start, GROUPS)
            g_acc = _scheduled_accumulate(g_acc, x_lo, x_delta, group_bias, gate_bank, tile, start, 1.0,
                                         N, K, TILE_N, GROUPS, FP16_CODES, FAST_U8)
            u_acc = _scheduled_accumulate(u_acc, x_lo, x_delta, group_bias, up_bank, tile, start, 1.0,
                                         N, K, TILE_N, GROUPS, FP16_CODES, FAST_U8)
        g = tl.sum(g_acc, axis=0)
        u = tl.sum(u_acc, axis=0)
        rows = tile * TILE_N + tl.arange(0, TILE_N)
        if K_SPLITS == 1:
            tl.store(result + route * N + rows, (g / (1.0 + tl.exp(-g))) * u)
        else:
            partial = result + (split * ROUTES + route) * N + rows
            tl.store(partial, g)
            tl.store(partial + K_SPLITS * ROUTES * N, u)


@triton.jit
def q4_0_gate_up_reduce_silu(partials, result, ELEMENTS: tl.constexpr, K_SPLITS: tl.constexpr, TILE: tl.constexpr):
    offsets = tl.program_id(0) * TILE + tl.arange(0, TILE)
    splits = tl.arange(0, triton.next_power_of_2(K_SPLITS))
    lanes = splits[:, None] * ELEMENTS + offsets[None, :]
    mask = (splits[:, None] < K_SPLITS) & (offsets[None, :] < ELEMENTS)
    gate = tl.sum(tl.load(partials + lanes, mask, 0.0), axis=0)
    up = tl.sum(tl.load(partials + K_SPLITS * ELEMENTS + lanes, mask, 0.0), axis=0)
    tl.store(result + offsets, (gate / (1.0 + tl.exp(-gate))) * up, offsets < ELEMENTS)


@triton.jit
def _scheduled_down_lane_accumulate(acc, value, bank, tile, start, score, N: tl.constexpr,
                                    K: tl.constexpr, TILE_N: tl.constexpr, GROUPS: tl.constexpr,
                                    FP16_CODES: tl.constexpr):
    rows = tl.arange(0, TILE_N)
    lane = tl.arange(0, GROUPS * 16)
    block = tile * (K // 32) + start
    offsets = block * (16 * TILE_N) + lane[:, None] * TILE_N + rows[None, :]
    if FP16_CODES:
        code_ptr = bank.to(tl.pointer_type(tl.float16))
        packed = tl.load(code_ptr + offsets)
        high = (packed.to(tl.uint16, bitcast=True) & 0xffc0).to(tl.float16, bitcast=True)
        low = (packed - high).to(tl.float32) - 8.0
        high = high.to(tl.float32) * 0.0625 - 24.0
        scales = code_ptr + N * (K // 2)
    else:
        packed = tl.load(bank + offsets).to(tl.int16)
        low = ((packed & 15).to(tl.float16) - 8.0).to(tl.float32)
        high = ((packed >> 4).to(tl.float16) - 8.0).to(tl.float32)
        scales = (bank + N * (K // 2)).to(tl.pointer_type(tl.float16))
    k = (start + lane // 16) * 32 + lane % 16
    x_lo = tl.load(value + k).to(tl.float32)
    x_hi = tl.load(value + k + 16).to(tl.float32)
    scale = tl.load(scales + block * TILE_N + tl.arange(0, GROUPS)[:, None] * TILE_N + rows[None, :])
    products = tl.fma(low, x_lo[:, None], high * x_hi[:, None]).reshape((GROUPS, 16, TILE_N))
    return tl.fma(products, (scale.to(tl.float32) * score)[:, None, :],
                  acc.reshape((GROUPS, 16, TILE_N))).reshape((GROUPS * 16, TILE_N))


@triton.jit
def q4_0_scheduled_down(value, ids, bank, scores, result, N: tl.constexpr, K: tl.constexpr,
                        ROUTES: tl.constexpr, TILE_N: tl.constexpr, TILE_K: tl.constexpr,
                        STAGES: tl.constexpr, K_SPLITS: tl.constexpr, ROUTE_GROUPS: tl.constexpr,
                        FP16_CODES: tl.constexpr, FAST_U8: tl.constexpr,
                        DEFER_LANE_SUM: tl.constexpr = False):
    TILES: tl.constexpr = N // TILE_N
    GROUPS: tl.constexpr = TILE_K // 32
    STEPS: tl.constexpr = K // TILE_K
    BANK_BYTES: tl.constexpr = N * (K // 32) * (34 if FP16_CODES else 18)
    ACC_ROWS: tl.constexpr = GROUPS * (16 if DEFER_LANE_SUM else 1)
    for task in tl.range(tl.program_id(0), TILES * K_SPLITS * ROUTE_GROUPS, tl.num_programs(0)):
        tile = task // ROUTE_GROUPS % TILES
        route_group = task % ROUTE_GROUPS
        split = task // (TILES * ROUTE_GROUPS)
        if K_SPLITS == 1 and ROUTES % ROUTE_GROUPS != 0:
            first = route_group * ROUTES * STEPS // ROUTE_GROUPS
            end = (route_group + 1) * ROUTES * STEPS // ROUTE_GROUPS
            first_route = first // STEPS
            last_route = (end + STEPS - 1) // STEPS
        else:
            first_route = route_group * (ROUTES // ROUTE_GROUPS)
            last_route = first_route + ROUTES // ROUTE_GROUPS
        acc = tl.zeros((ACC_ROWS, TILE_N), tl.float32)
        for route in tl.range(first_route, last_route):
            expert = tl.load(ids + route).to(tl.int64)
            score = tl.load(scores + route).to(tl.float32)
            if not DEFER_LANE_SUM:
                lo, delta, bias = _scheduled_activation(value + route * K, K, FP16_CODES)
            expert_bank = bank + expert * BANK_BYTES
            if K_SPLITS == 1 and ROUTES % ROUTE_GROUPS != 0:
                begin_step = tl.maximum(0, first - route * STEPS)
                end_step = tl.minimum(STEPS, end - route * STEPS)
            else:
                begin_step = split * STEPS // K_SPLITS
                end_step = (split + 1) * STEPS // K_SPLITS
            for step in tl.range(begin_step, end_step, num_stages=STAGES):
                start = step * GROUPS
                if DEFER_LANE_SUM:
                    acc = _scheduled_down_lane_accumulate(acc, value + route * K, expert_bank, tile, start,
                                                           score, N, K, TILE_N, GROUPS, FP16_CODES)
                else:
                    x_lo, x_delta, group_bias = _kmajor_activation_tile(lo, delta, bias, start, GROUPS)
                    acc = _scheduled_accumulate(acc, x_lo, x_delta, group_bias, expert_bank, tile, start,
                                               score, N, K, TILE_N, GROUPS, FP16_CODES, FAST_U8)
        rows = tile * TILE_N + tl.arange(0, TILE_N)
        partial = split * ROUTE_GROUPS + route_group
        tl.store(result + partial * N + rows, tl.sum(acc, axis=0))


@triton.jit
def q4_0_down_route_partials(value, ids, bank, scores, partials, N: tl.constexpr, K: tl.constexpr,
                             ROUTES: tl.constexpr, TILE_N: tl.constexpr, TILE_K: tl.constexpr,
                             STAGES: tl.constexpr, FP16_CODES: tl.constexpr, CORES: tl.constexpr,
                             TILED_PARTIALS: tl.constexpr = False):
    GROUPS: tl.constexpr = TILE_K // 32
    TILES: tl.constexpr = N // TILE_N
    BANK_BYTES: tl.constexpr = N * (K // 32) * (34 if FP16_CODES else 18)
    pid = tl.program_id(0)
    route = pid % ROUTES
    expert = tl.load(ids + route).to(tl.int64)
    score = tl.load(scores + route).to(tl.float32)
    bank += expert * BANK_BYTES
    value += route * K
    step = CORES // ROUTES + (route < CORES % ROUTES)
    for tile in tl.range(pid // ROUTES, TILES, step):
        acc = tl.zeros((GROUPS * 16, TILE_N), tl.float32)
        for start in tl.range(0, K // 32, GROUPS, num_stages=STAGES):
            acc = _scheduled_down_lane_accumulate(acc, value, bank, tile, start, 1.0,
                                                   N, K, TILE_N, GROUPS, FP16_CODES)
        if TILED_PARTIALS:
            offset = (tile * ROUTES + route) * TILE_N
        else:
            offset = route * N + tile * TILE_N
        tl.store(partials + offset + tl.arange(0, TILE_N), tl.sum(acc, axis=0) * score)


@triton.jit
def q4_0_reduce_down_tiles(partials, result, N: tl.constexpr, ROUTES: tl.constexpr, TILE_N: tl.constexpr):
    tile = tl.program_id(0)
    routes = tl.arange(0, triton.next_power_of_2(ROUTES))
    columns = tl.arange(0, TILE_N)
    values = tl.load(partials + (tile * ROUTES + routes[:, None]) * TILE_N + columns[None, :],
                     routes[:, None] < ROUTES, 0.0)
    tl.store(result + tile * TILE_N + columns, tl.sum(values, axis=0))
