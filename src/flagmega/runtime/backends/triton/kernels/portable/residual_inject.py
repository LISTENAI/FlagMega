# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
# Triton JIT parameters and constexpr names follow the generated launch ABI.

import triton
import triton.experimental.tle.language as tle
import triton.language as tl

from flagmega.runtime.backends.triton.kernels.portable.arithmetic import mul_rn


@triton.jit
def _add_rn(lhs, rhs):
    return tl.inline_asm_elementwise(
        "add.rn.f32 $0, $1, $2;", "=f,f,f", [lhs, rhs], tl.float32, is_pure=True, pack=1,
    )


@triton.jit
def gated_residual_inject(
    streams, activation, gate_weight, shared_down, routed_out, inject_gate, result,
    K: tl.constexpr, D: tl.constexpr, FULL: tl.constexpr, CHUNK: tl.constexpr,
    WARPS: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_D: tl.constexpr, OFFSET: tl.constexpr,
    APPLY_SCALE: tl.constexpr, PRE_SCALE: tl.constexpr, POST_SCALE: tl.constexpr,
    VECTOR_DOT: tl.constexpr = False, VECTOR_OUTPUT: tl.constexpr = False,
    ROUND_OUTPUT_BF16: tl.constexpr = False,
    route_scores=None, ROUTES: tl.constexpr = 0,
):
    DOT_WIDTH: tl.constexpr = 4 if VECTOR_DOT else 1
    OUTPUT_WIDTH: tl.constexpr = 4 if VECTOR_OUTPUT else 1
    output_layout: tl.constexpr = tle.gpu.BlockEncoding([OUTPUT_WIDTH], [32], [WARPS], [0])
    dot_layout: tl.constexpr = tle.gpu.BlockEncoding([DOT_WIDTH], [32], [WARPS], [0])
    reduction = tle.gpu.set_layout(tl.arange(0, BLOCK_K), dot_layout)
    acc = tle.gpu.set_layout(tl.zeros((BLOCK_K,), tl.float32), dot_layout)
    if K % BLOCK_K == 0:
        for start in tl.range(0, K, BLOCK_K, loop_unroll_factor=4):
            k = start + reduction
            act = tl.load(activation + k)
            weight = tl.load(gate_weight + k).to(tl.float32)
            acc += mul_rn(act, weight)
    else:
        for start in tl.range(0, K, BLOCK_K):
            k = start + reduction
            act = tl.load(activation + k, k < K, 0.0)
            weight = tl.load(gate_weight + k, k < K, 0.0).to(tl.float32)
            acc += mul_rn(act, weight)
    shared_scale = tl.sigmoid(tl.sum(acc, 0))

    lanes = tle.gpu.set_layout(tl.arange(0, BLOCK_D), output_layout)
    for start in tl.range(0, CHUNK, BLOCK_D):
        local = start + lanes
        index = tl.program_id(0) * CHUNK + local
        active = (local < CHUNK) & (index < FULL)
        d = index % D
        if VECTOR_OUTPUT:
            d = tl.max_contiguous(tl.multiple_of(d, 4), 4)
        down = tl.load(shared_down + d, active, 0.0)
        routed = tl.load(routed_out + d, active, 0.0)
        if ROUTES:
            routed = mul_rn(routed, tl.load(route_scores))
            for rank in tl.static_range(1, ROUTES):
                part = tl.load(routed_out + rank * D + d, active, 0.0)
                routed = _add_rn(routed, mul_rn(part, tl.load(route_scores + rank)))
        gate = tl.load(inject_gate + OFFSET + index // D, active, 0.0)
        if APPLY_SCALE:
            gate = mul_rn(tl.sigmoid(mul_rn(gate, PRE_SCALE)), POST_SCALE)
        stream = tl.load(streams + index, active, 0.0)
        merged = _add_rn(routed, mul_rn(down, shared_scale))
        out = _add_rn(stream, mul_rn(merged, gate))
        if ROUND_OUTPUT_BF16:
            out = out.to(tl.bfloat16).to(tl.float32)
        tl.store(result + index, out, active)



@triton.jit
def combine_cpu_gated_delta(
    parts, scores, logit, down, cold_delta, output, WIDTH: tl.constexpr, ROUTES: tl.constexpr, TILE: tl.constexpr,
):
    tiles: tl.constexpr = triton.cdiv(WIDTH, TILE)
    task = tl.program_id(0)
    token = task // tiles
    col = task % tiles * TILE + tl.arange(0, TILE)
    live = col < WIDTH
    routed = tl.full((TILE,), 0.0, tl.float32)
    part = parts + token * ROUTES * WIDTH + col
    if parts.dtype.element_ty == tl.float32:
        routed = mul_rn(tl.load(part, live, 0), tl.load(scores + token * ROUTES))
    start: tl.constexpr = 1 if parts.dtype.element_ty == tl.float32 else 0
    for route in range(start, ROUTES):
        value = tl.load(part + route * WIDTH, live, 0).to(tl.float32)
        routed = _add_rn(routed, mul_rn(value, tl.load(scores + token * ROUTES + route)))
    offset = token * WIDTH + col
    routed = _add_rn(routed, tl.load(cold_delta + offset, live, 0))
    shared = mul_rn(tl.sigmoid(tl.load(logit + token)), tl.load(down + offset, live, 0))
    tl.store(output + offset, _add_rn(shared, routed), live)
