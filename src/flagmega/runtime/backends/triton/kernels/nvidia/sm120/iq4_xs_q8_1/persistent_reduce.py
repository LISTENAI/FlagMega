# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
# Triton JIT parameters and constexpr names follow the generated launch ABI.
import triton as tr
import triton.experimental.tle.language.gpu as gpu
import triton.language as tl

from flagmega.runtime.backends.triton.kernels.nvidia.sm120.iq4_xs_q8_1.common import (
    E,
    partial_read,
    partial_store,
    warp0_sum,
)

CONSUMER_BARRIER_ABI='H003ConsumerPartial-f32-3x32/bar3-count128/v4-compact-padding'
@tr.jit
def persistent_typed_reduce(p, u, w, lane_index, GLU: tl.constexpr):
    B = gpu.alloc_barrier(arrive_count=128)
    S = gpu.alloc((192 if GLU else 96,), tl.float32, layout=None, nv_mma_shared_layout=False, alignment_bytes=16)
    partial_store(p, S, w, lane_index, 0)
    if GLU:
        partial_store(u, S, w, lane_index, 1)
    gpu.barrier_wait(B)
    p = partial_read(p, S, w, lane_index, 0)
    if GLU:
        u = partial_read(u, S, w, lane_index, 1)
    p = warp0_sum(p, w, lane_index)
    if GLU:
        u = warp0_sum(u, w, lane_index)
    gpu.barrier_wait(B)
    return (p, gpu.set_layout(tl.where((w == 0) & (lane_index == 0), u, 0.0), E))
