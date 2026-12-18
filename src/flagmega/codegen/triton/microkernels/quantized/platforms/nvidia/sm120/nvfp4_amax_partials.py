# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import triton
import triton.language as tl


@triton.jit
def nvfp4_amax_partials(X, A, SIZE: tl.constexpr, P: tl.constexpr, TILE: tl.constexpr,
                        TASK=None):
    task = tl.program_id(0) if TASK is None else TASK
    offset = task * TILE + tl.arange(0, TILE)
    value = tl.full((TILE,), 0, tl.float32)
    EVEN_SIZE: tl.constexpr = SIZE % (P * TILE) == 0
    for start in tl.range(0, SIZE, P * TILE, num_stages=1):
        mask = None if EVEN_SIZE else start + offset < SIZE
        x = tl.load(X + start + offset, mask, None if EVEN_SIZE else 0).to(tl.float32)
        value = tl.maximum(value, tl.abs(x))
    tl.store(A + task, tl.max(value, 0))
