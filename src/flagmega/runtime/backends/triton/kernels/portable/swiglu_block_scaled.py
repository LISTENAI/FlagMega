# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
# Triton JIT parameters and constexpr names follow the generated launch ABI.
"""SM90 SwiGLU row tasks over separate native IQ4_XS projection weights."""

import triton
import triton.experimental.tle.language as tle
import triton.language as tl

from flagmega.runtime.backends.triton.kernels.nvidia.common.iq4_xs_dp4a import (
    _iq4_activation_half,
    _iq4_broadcast,
    _iq4_dot_half,
    _iq4_fetch_pair,
    _iq4_quantize,
    _iq4_xor,
)
from flagmega.runtime.backends.triton.kernels.portable.arithmetic import mul_rn


@triton.jit
def _swiglu_k128(pair, part, activation, scale, tables):
    s0, s1, w0, w1 = pair
    x0, x1, x2, x3 = activation
    dot, weight_scale = _iq4_dot_half(s0, s1, w0, w1, part >> 1, x0, x1, x2, x3, tables)
    dot += _iq4_xor(dot, 1)
    partial = weight_scale * (dot.to(tl.float32) * scale)
    k64 = partial + _iq4_xor(partial, 4)
    return k64 + _iq4_xor(k64, 2)


@triton.jit
def iq4_swiglu_rows(
    source, gate_weight, up_weight, destination, K: tl.constexpr, TILE: tl.constexpr,
    WARPS: tl.constexpr, GATE_ALIGNMENT: tl.constexpr, UP_ALIGNMENT: tl.constexpr,
    WIDE_SOURCE: tl.constexpr, EXACT_DIV: tl.constexpr,
):
    groups: tl.constexpr = K // 32
    quant_groups: tl.constexpr = min(triton.next_power_of_2(groups), max(16, WARPS * 4))
    storage_groups: tl.constexpr = triton.next_power_of_2(groups)
    codes = tle.gpu.alloc((storage_groups * 8,), tl.uint32, nv_mma_shared_layout=False)
    ds = tle.gpu.alloc((storage_groups,), tl.float32, nv_mma_shared_layout=False)
    packed = tle.gpu.local_ptr(codes, (0,))
    scales = tle.gpu.local_ptr(ds, (0,))
    layout: tl.constexpr = tle.gpu.BlockEncoding([1, 1], [1, 32], [WARPS, 1], [1, 0])
    warp = tle.gpu.set_layout(tl.arange(0, WARPS), tle.gpu.SlicedEncoding(1, layout))[:, None]
    lane = tle.gpu.set_layout(tl.arange(0, 32), tle.gpu.SlicedEncoding(0, layout))[None, :]
    rows: tl.constexpr = max(1, TILE // WARPS)
    active = warp * rows < TILE
    blocks: tl.constexpr = K // 256
    gate_pending = _iq4_fetch_pair(gate_weight, warp * rows, lane, 0, blocks, GATE_ALIGNMENT, True, active)
    up_pending = _iq4_fetch_pair(up_weight, warp * rows, lane, 0, blocks, UP_ALIGNMENT, True, active)
    for first in tl.range(0, groups, quant_groups, loop_unroll_factor=1):
        _iq4_quantize(source, packed, scales, first, quant_groups, WARPS, K, WIDE_SOURCE, EXACT_DIV)
    tl.debug_barrier()

    pairs: tl.constexpr = triton.cdiv(K, 512)
    part = lane & 15
    tables = (0xbfad9881, 0xf6eaddcf, 0x26190d01, 0x71594535)
    for row in tl.static_range(rows):
        row_id = warp * rows + row
        gate = 0.0
        up = 0.0
        for pair in tl.static_range(pairs):
            gate_pair, up_pair = gate_pending, up_pending
            if pair + 1 < pairs or row + 1 < rows:
                next_row = row_id + (1 if pair + 1 == pairs else 0)
                gate_pending = _iq4_fetch_pair(gate_weight, next_row, lane, (pair + 1) % pairs, blocks,
                                               GATE_ALIGNMENT, True, active)
                up_pending = _iq4_fetch_pair(up_weight, next_row, lane, (pair + 1) % pairs, blocks,
                                             UP_ALIGNMENT, True, active)
            block = 2 * pair + (lane >> 4)
            group = tl.minimum(block, K // 256 - 1) * 8 + (part >> 1)
            activation = _iq4_activation_half(packed, group, part & 1)
            scale = tl.load(scales + group)
            gate_k128 = _swiglu_k128(gate_pair, part, activation, scale, tables)
            up_k128 = _swiglu_k128(up_pair, part, activation, scale, tables)
            for first_lane in tl.static_range(0, 16 if K % 512 and pair + 1 == pairs else 32, 8):
                gate += _iq4_broadcast(gate_k128, first_lane)
                up += _iq4_broadcast(up_k128, first_lane)
        activated = mul_rn(gate, tl.sigmoid(gate))
        result = mul_rn(activated, up)
        tl.store(destination + row_id + lane * 0, result, active & (lane == 0))
