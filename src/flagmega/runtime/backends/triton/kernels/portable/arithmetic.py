# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Explicitly rounded arithmetic for native kernels."""

import triton
import triton.language as tl


@triton.jit
def mul_rn(lhs, rhs):
    return tl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, $2;", "=f,f,f", [lhs, rhs], tl.float32, is_pure=True, pack=1,
    )
