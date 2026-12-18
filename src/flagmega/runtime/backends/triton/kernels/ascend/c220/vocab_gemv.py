# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
# Triton JIT parameters and constexpr names follow the generated launch ABI.
"""Persistent vector GEMV over native GGUF small blocks on Ascend."""

import triton
import triton.language as tl

from flagmega.runtime.backends.triton.kernels.ascend.c220.extensions import extract_slice


@triton.jit
def inline_f16_q4_0_dot(source, weight, tile, split, K: tl.constexpr, N: tl.constexpr,
                        TILE: tl.constexpr, SPLITS: tl.constexpr, GROUP_TILE: tl.constexpr):
    groups: tl.constexpr = K // 32
    tiles_per_split: tl.constexpr = triton.cdiv(groups // GROUP_TILE, SPLITS)
    groups_per_split: tl.constexpr = tiles_per_split * GROUP_TILE
    activation_groups: tl.constexpr = triton.next_power_of_2(groups_per_split)
    start = split * groups_per_split
    count = tl.minimum(groups_per_split, groups - start)
    offsets = (start + tl.arange(0, activation_groups)[:, None]) * 32 + tl.arange(0, 16)[None, :]
    if groups == activation_groups * SPLITS:
        xlo = tl.load(source + offsets).to(tl.float32)
        xhi = tl.load(source + offsets + 16).to(tl.float32)
    else:
        active = tl.arange(0, activation_groups)[:, None] < count
        xlo = tl.load(source + offsets, active, 0).to(tl.float32)
        xhi = tl.load(source + offsets + 16, active, 0).to(tl.float32)
    return f16_q4_0_accumulate(xlo, xhi, weight, tile, start, count, K, N, TILE, GROUP_TILE)


@triton.jit
def f16_q4_0_accumulate(xlo, xhi, weight, tile, start, count, K: tl.constexpr,
                        N: tl.constexpr, TILE: tl.constexpr, GROUP_TILE: tl.constexpr):
    groups: tl.constexpr = K // 32
    # Each FP16 code stores 256 + byte. Its upper mantissa bits encode 256
    # plus the high nibble shifted by four, so the bias removes both offsets.
    delta = xhi * 0.0625 - xlo
    correction = -8.0 * tl.sum(xlo + xhi, axis=1) - 256.0 * tl.sum(xlo + delta, axis=1)

    weights = weight.to(tl.pointer_type(tl.float16))
    scales = weights + N * (K // 2)
    cols = tl.arange(0, TILE)
    code_lanes = tl.arange(0, GROUP_TILE * 16)
    group_lanes = tl.arange(0, GROUP_TILE)
    if N * (groups * 17) > 2**31:
        tile = tile.to(tl.int64)
    acc = tl.zeros((GROUP_TILE, TILE), tl.float32)
    for step in tl.range(0, count, GROUP_TILE):
        block = tile * groups + start + step
        packed = tl.load(weights + (block * 16 + code_lanes[:, None]) * TILE + cols[None, :])
        packed = packed.reshape((GROUP_TILE, 16, TILE))
        scale = tl.load(scales + (block + group_lanes[:, None]) * TILE + cols[None, :]).to(tl.float32)
        a = extract_slice(xlo, (step, 0), (GROUP_TILE, 16), (1, 1))
        b = extract_slice(delta, (step, 0), (GROUP_TILE, 16), (1, 1))
        bias = extract_slice(correction, (step,), (GROUP_TILE,), (1,))
        high_bits = packed.to(tl.uint16, bitcast=True) & 0xffc0
        high = high_bits.to(tl.float16, bitcast=True).to(tl.float32)
        products = tl.fma(packed.to(tl.float32), a[:, :, None], high * b[:, :, None])
        acc = tl.fma(tl.sum(products, axis=1) + bias[:, None], scale, acc)
    if GROUP_TILE == 1:
        return acc.reshape((TILE,))
    return tl.sum(acc, axis=0)


@triton.jit
def inline_f16_q4_0_gemv(source, weight, destination, task, K: tl.constexpr,
                         N: tl.constexpr, TILE: tl.constexpr, SPLITS: tl.constexpr,
                         GROUP_TILE: tl.constexpr = 1):
    result = inline_f16_q4_0_dot(source, weight, task // SPLITS, task % SPLITS,
                                 K, N, TILE, SPLITS, GROUP_TILE)
    tl.store(destination + task * TILE + tl.arange(0, TILE), result)


@triton.jit
def reduce_inline_f16_q4_0_gemv(partials, destination, TILE: tl.constexpr, SPLITS: tl.constexpr):
    tile = tl.program_id(0)
    cols = tl.arange(0, TILE)
    split = tl.arange(0, triton.next_power_of_2(SPLITS))
    values = tl.load(partials + (tile * SPLITS + split[:, None]) * TILE + cols[None, :],
                     split[:, None] < SPLITS, 0)
    tl.store(destination + tile * TILE + cols, tl.sum(values, axis=0))


@triton.jit
def prepare_planar_q4_0_gemv(source, scratch, K: tl.constexpr):
    groups: tl.constexpr = K // 32
    group = tl.arange(0, groups)
    lanes = tl.arange(0, 16)
    offsets = group[:, None] * 32 + lanes[None, :]
    lo = tl.load(source + offsets).to(tl.float32)
    hi = tl.load(source + offsets + 16).to(tl.float32)
    # Both code operands include a bias of 256. The high operand holds the
    # high digit in bits 4–7, so its activation coefficient also absorbs /16.
    delta = hi * 0.0625 - lo
    correction = -8.0 * tl.sum(lo + hi, axis=1) - 256.0 * tl.sum(lo + delta, axis=1)
    tl.store(scratch + offsets, lo)
    tl.store(scratch + offsets + 16, delta)
    tl.store(scratch + K + group, correction)


@triton.jit
def _split_k_planar_q4_0_tile(xlo, xhi, bias, weight, scales, tile, split, rotation,
                             N: tl.constexpr, K: tl.constexpr, TILE: tl.constexpr,
                             SPLITS: tl.constexpr):
    groups: tl.constexpr = K // 32
    groups_per_split: tl.constexpr = groups // SPLITS
    if N * (groups * 17) > 2**31:
        tile = tile.to(tl.int64)
    lanes = tl.arange(0, 16)
    cols = tl.arange(0, TILE)
    acc = tl.zeros((1, TILE), tl.float32)
    for step in tl.range(0, groups_per_split):
        group = ((step + rotation) & (groups_per_split - 1)) + split * groups_per_split
        block = tile * groups + group
        packed = tl.load(weight + block * (16 * TILE) + lanes[:, None] * TILE + cols[None, :])
        scale = tl.load(scales + block * TILE + cols[None, :]).to(tl.float32)
        a = extract_slice(xlo, (group, 0), (1, 16), (1, 1)).reshape((16, 1))
        b = extract_slice(xhi, (group, 0), (1, 16), (1, 1)).reshape((16, 1))
        correction = extract_slice(bias, (group,), (1,), (1,))
        # FP16 values 256 through 511 share an exponent. Each exact unit
        # increment occupies four mantissa codes, so bits 0–5 hold the low nibble.
        high_bits = packed.to(tl.uint16, bitcast=True) & 0xffc0
        high = high_bits.to(tl.float16, bitcast=True).to(tl.float32)
        products = tl.fma(packed.to(tl.float32), a, high * b)
        sums = tl.sum(products, axis=0).reshape((1, TILE))
        acc = tl.fma(sums + correction.reshape((1, 1)), scale, acc)
    return acc.reshape((TILE,))


@triton.jit
def split_k_planar_q4_0_gemv(scratch, weight, destination, partials,
                            K: tl.constexpr, N: tl.constexpr, TILE: tl.constexpr,
                            CORES: tl.constexpr, FULL: tl.constexpr, SPLITS: tl.constexpr):
    pid = tl.program_id(0)
    weight = weight.to(tl.pointer_type(tl.float16))
    scales = weight + N * (K // 2)
    groups: tl.constexpr = K // 32
    coefficients = tl.load(scratch + tl.arange(0, K)).reshape((groups, 32))
    xlo = extract_slice(coefficients, (0, 0), (groups, 16), (1, 1))
    xhi = extract_slice(coefficients, (0, 16), (groups, 16), (1, 1))
    bias = tl.load(scratch + K + tl.arange(0, groups))
    cols = tl.arange(0, TILE)
    for tile in tl.range(pid, FULL, CORES):
        logits = _split_k_planar_q4_0_tile(xlo, xhi, bias, weight, scales, tile, 0, pid * 4,
                                          N, K, TILE, 1)
        if N > 2**31:
            tile = tile.to(tl.int64)
        tl.store(destination + tile * TILE + cols, logits)
    tail: tl.constexpr = N // TILE - FULL
    if tail:
        for task in tl.range(pid, tail * SPLITS, CORES):
            logits = _split_k_planar_q4_0_tile(xlo, xhi, bias, weight, scales, FULL + task // SPLITS,
                                              task % SPLITS, 0, N, K, TILE, SPLITS)
            tl.store(partials + task * TILE + cols, logits)


@triton.jit
def reduce_planar_q4_0_tail(partials, destination, FULL: tl.constexpr,
                            SPLITS: tl.constexpr, TILE: tl.constexpr):
    tile = tl.program_id(0)
    cols = tl.arange(0, TILE)
    values = tl.load(partials + (tile * SPLITS + tl.arange(0, SPLITS)[:, None]) * TILE + cols[None, :])
    tl.store(destination + (FULL + tile) * TILE + cols, tl.sum(values, axis=0))


@triton.jit
def _tiled_planar_q4_0_tile(weight, x_lo, x_hi_delta, bias, tile, col_start,
                           K: tl.constexpr, N: tl.constexpr, TILE_N: tl.constexpr,
                           TILE_K: tl.constexpr, WIDTH: tl.constexpr):
    blocks: tl.constexpr = K // 32
    groups: tl.constexpr = TILE_K // 32
    if N * (blocks * 18) > 2**31:
        tile = tile.to(tl.int64)
    block_base = tile * blocks
    scales = (weight + N * (K // 2)).to(tl.pointer_type(tl.float16))
    cols = col_start + tl.arange(0, WIDTH)
    if groups == 1:
        acc = tl.zeros((WIDTH,), tl.float32)
        for group in tl.range(0, blocks):
            code_ptr = tl.make_block_ptr(
                weight + block_base * (16 * TILE_N), (K // 2, TILE_N), (TILE_N, 1),
                (group * 16, col_start), (16, WIDTH), (1, 0),
            )
            packed = tl.load(code_ptr)
            scale = tl.load(scales + (block_base + group) * TILE_N + cols)
            lo = extract_slice(x_lo, (group, 0), (1, 16), (1, 1)).reshape((16, 1))
            hi = extract_slice(x_hi_delta, (group, 0), (1, 16), (1, 1)).reshape((16, 1))
            correction = extract_slice(bias, (group,), (1,), (1,))
            high_code = (packed.to(tl.int16) >> 4).to(tl.float32)
            products = tl.fma(packed.to(tl.float32), lo, high_code * hi)
            acc = tl.fma(tl.sum(products, axis=0) + correction, scale.to(tl.float32), acc)
        return acc
    acc = tl.zeros((groups, WIDTH), tl.float32)
    for group in tl.range(0, blocks, groups):
        block = block_base + group
        packed = tl.load(weight + block * (16 * TILE_N)
                         + tl.arange(0, groups * 16)[:, None] * TILE_N + cols[None, :])
        scale = tl.load(scales + block * TILE_N
                        + tl.arange(0, groups)[:, None] * TILE_N + cols[None, :])
        high_code = (packed.to(tl.int16) >> 4).reshape((groups, 16, WIDTH))
        packed = packed.reshape((groups, 16, WIDTH))
        lo = extract_slice(x_lo, (group, 0), (groups, 16), (1, 1))
        hi = extract_slice(x_hi_delta, (group, 0), (groups, 16), (1, 1))
        correction = extract_slice(bias, (group,), (groups,), (1,))
        products = tl.fma(packed.to(tl.float32), lo[:, :, None],
                          high_code.to(tl.float32) * hi[:, :, None])
        acc = tl.fma(tl.sum(products, axis=1) + correction[:, None], scale.to(tl.float32), acc)
    return tl.sum(acc, axis=0)


@triton.jit
def tiled_planar_q4_0_gemv(source, weight, destination, row_start, row_step,
                          K: tl.constexpr, N: tl.constexpr, TILE_N: tl.constexpr,
                          TILE_K: tl.constexpr, TAIL_N: tl.constexpr = 0):
    padded_k: tl.constexpr = triton.next_power_of_2(K)
    lanes = tl.arange(0, padded_k)
    x = tl.load(source + lanes) if padded_k == K else tl.load(source + lanes, lanes < K, other=0)
    x = x.to(tl.float32).reshape((padded_k // 32, 32))
    x_lo = extract_slice(x, (0, 0), (padded_k // 32, 16), (1, 1))
    x_hi = extract_slice(x, (0, 16), (padded_k // 32, 16), (1, 1))
    # For a packed byte p = lo + 16 * hi, the signed dot is
    # p * x_lo + hi * (x_hi - 16 * x_lo) - 8 * (x_lo + x_hi).
    # Evaluate the coefficient and the group correction once per program.
    x_hi_delta = x_hi - 16.0 * x_lo
    bias = -8.0 * tl.sum(x_lo + x_hi, axis=1)
    tiles: tl.constexpr = N // TILE_N
    full_tiles = tiles // row_step * row_step if TAIL_N else tiles
    cols = tl.arange(0, TILE_N)
    for tile in tl.range(row_start, full_tiles, row_step):
        if N > 2**31:
            tile = tile.to(tl.int64)
        logits = _tiled_planar_q4_0_tile(weight, x_lo, x_hi_delta, bias, tile, 0,
                                         K, N, TILE_N, TILE_K, TILE_N)
        tl.store(destination + tile * TILE_N + cols, logits)
    if TAIL_N:
        slices: tl.constexpr = TILE_N // TAIL_N
        tail_tasks = (tiles - full_tiles) * slices
        for task in tl.range(row_start, tail_tasks, row_step):
            tile = full_tiles + task // slices
            col_start = (task % slices) * TAIL_N
            if N > 2**31:
                tile = tile.to(tl.int64)
            logits = _tiled_planar_q4_0_tile(weight, x_lo, x_hi_delta, bias, tile, col_start,
                                             K, N, TILE_N, TILE_K, TAIL_N)
            tl.store(destination + tile * TILE_N + col_start + tl.arange(0, TAIL_N), logits)


@triton.jit
def planar_q4_0_gemv(source, weight, destination, row_start, row_step,
                    K: tl.constexpr, N: tl.constexpr, TILE_N: tl.constexpr,
                    TILE_K: tl.constexpr, MATRIX_PLANAR: tl.constexpr):
    # Use a complete group tile even when K is not a multiple of the target maximum.
    block_k: tl.constexpr = min(TILE_K, K & -K)
    code_stride: tl.constexpr = K // 2 if MATRIX_PLANAR else K // 32 * 18
    scale_stride: tl.constexpr = K // 32 if MATRIX_PLANAR else code_stride // 2
    scale_offset: tl.constexpr = N * (K // 2) if MATRIX_PLANAR else K // 2
    scale_base = (weight + scale_offset).to(tl.pointer_type(tl.float16))
    groups = tl.arange(0, block_k // 32)
    lanes = tl.arange(0, 16)
    for start in tl.range(row_start * TILE_N, N, row_step * TILE_N):
        rows = start + tl.arange(0, TILE_N)
        if N * (K // 32 * 18) > 2**31:
            rows = rows.to(tl.int64)
        acc = tl.zeros((TILE_N, block_k // 32, 16), tl.float32)
        for k in tl.range(0, K, block_k):
            code_ptr = tl.make_block_ptr(
                weight, (N, K // 2), (code_stride, 1),
                (start, k // 2), (TILE_N, block_k // 2), (1, 0),
            )
            scale_ptr = scale_base + rows[:, None] * scale_stride + k // 32 + groups[None, :]
            if N % TILE_N:
                code = tl.load(code_ptr, boundary_check=(0,), padding_option="zero")
                scale = tl.load(scale_ptr, rows[:, None] < N, other=0)
            else:
                code = tl.load(code_ptr)
                scale = tl.load(scale_ptr)
            packed = tl.reshape(code.to(tl.int16), (TILE_N, block_k // 32, 16))
            x = k + groups[:, None] * 32 + lanes[None, :]
            x_lo = tl.load(source + x).to(tl.float32)
            x_hi = tl.load(source + x + 16).to(tl.float32)
            lo = ((packed & 15) - 8).to(tl.float32)
            hi = ((packed >> 4) - 8).to(tl.float32)
            products = lo * x_lo[None, :, :] + hi * x_hi[None, :, :]
            acc += products * scale[:, :, None].to(tl.float32)
        logits = tl.sum(tl.reshape(acc, (TILE_N, block_k // 2)), axis=1)
        tl.store(destination + rows, logits, rows < N if N % TILE_N else None)


@triton.jit
def vocab_gemv(source, weight, destination, row_start, row_step,
               K: tl.constexpr, N: tl.constexpr, TILE_N: tl.constexpr,
               BLK: tl.constexpr, Q4: tl.constexpr):
    block_bytes: tl.constexpr = 18 if Q4 else 34
    width: tl.constexpr = 16 if Q4 else 32
    blocks: tl.constexpr = K // 32
    padded_blocks: tl.constexpr = triton.next_power_of_2(blocks)
    block_tile: tl.constexpr = min(BLK, padded_blocks)
    row_bytes: tl.constexpr = blocks * block_bytes
    lanes = tl.arange(0, width)
    source_k = tl.arange(0, padded_blocks)[:, None] * 32 + lanes[None, :]
    # Hoist the activation loads above the persistent output loop.
    if blocks == padded_blocks:
        value = tl.load(source + source_k).to(tl.float32)
        if Q4:
            value_hi = tl.load(source + source_k + 16).to(tl.float32)
    else:
        source_mask = source_k < K
        value = tl.load(source + source_k, mask=source_mask, other=0).to(tl.float32)
        if Q4:
            value_hi = tl.load(source + source_k + 16, mask=source_mask, other=0).to(tl.float32)
    for start in tl.range(row_start * TILE_N, N, row_step * TILE_N):
        rows = start + tl.arange(0, TILE_N)
        if N * row_bytes > 2**31:
            rows = rows.to(tl.int64)
        acc = tl.zeros((TILE_N, block_tile), tl.float32)
        for block_start in tl.static_range(0, blocks, block_tile):
            group = block_start + tl.arange(0, block_tile)
            offsets = rows[:, None] * row_bytes + group[None, :] * block_bytes
            active = (rows[:, None] < N) & (group[None, :] < blocks)
            if N % TILE_N == 0 and blocks % block_tile == 0:
                active = None
            scale_ptr = weight.to(tl.pointer_type(tl.float16)) + offsets // 2
            code_ptr = weight + offsets[:, :, None] + 2 + lanes[None, None, :]
            if active is None:
                scale = tl.load(scale_ptr).to(tl.float32)
                codes = tl.load(code_ptr)
            else:
                scale = tl.load(scale_ptr, mask=active, other=0).to(tl.float32)
                codes = tl.load(code_ptr, mask=active[:, :, None], other=0)
            if block_tile == padded_blocks:
                x = value
                if Q4:
                    x_hi = value_hi
            else:
                indices = tl.arange(0, block_tile) + block_start
                x = tl.gather(value, tl.broadcast_to(indices[:, None], (block_tile, width)), 0)
                if Q4:
                    x_hi = tl.gather(value_hi, tl.broadcast_to(indices[:, None], (block_tile, width)), 0)
            if Q4:
                packed = codes.to(tl.int16)
                lo = ((packed & 15) - 8).to(tl.float32)
                hi = (((packed >> 4) & 15) - 8).to(tl.float32)
                products = lo * x[None, :, :] + hi * x_hi[None, :, :]
            else:
                products = codes.to(tl.int8, bitcast=True).to(tl.float32) * x[None, :, :]
            acc += scale * tl.sum(products, axis=2)
        tl.store(destination + rows, tl.sum(acc, axis=1), mask=rows < N if N % TILE_N else None)
