# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import triton
import triton.language as tl
import triton.experimental.tle.language as tle

from flagmega.codegen.triton.renderers.elementwise.rounded_arithmetic import mul_rn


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
):
    DOT_WIDTH: tl.constexpr = 4 if VECTOR_DOT else 1
    OUTPUT_WIDTH: tl.constexpr = 4 if VECTOR_OUTPUT else 1
    dot_layout: tl.constexpr = tle.gpu.BlockEncoding([DOT_WIDTH], [32], [WARPS], [0])
    output_layout: tl.constexpr = tle.gpu.BlockEncoding([OUTPUT_WIDTH], [32], [WARPS], [0])
    reduction = tle.gpu.set_layout(tl.arange(0, BLOCK_K), dot_layout)
    logit = 0.0
    for start in tl.range(0, K, BLOCK_K):
        k = start + reduction
        act = tl.load(activation + k, k < K, 0.0)
        weight = tl.load(gate_weight + k, k < K, 0.0)
        logit += tl.sum(mul_rn(act, weight), 0)
    shared_scale = tl.sigmoid(logit)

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
        gate = tl.load(inject_gate + OFFSET + index // D, active, 0.0)
        if APPLY_SCALE:
            gate = mul_rn(tl.sigmoid(mul_rn(gate, PRE_SCALE)), POST_SCALE)
        stream = tl.load(streams + index, active, 0.0)
        merged = _add_rn(routed, mul_rn(down, shared_scale))
        tl.store(result + index, _add_rn(stream, mul_rn(merged, gate)), active)
