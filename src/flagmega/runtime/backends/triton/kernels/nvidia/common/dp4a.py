# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Signed byte dot product for native quantized kernels."""

import triton as tr
import triton.language as tl


@tr.jit
def dp4a(w, x, acc):
    return tl.inline_asm_elementwise(
        "dp4a.s32.s32 $0,$1,$2,$3;", constraints="=r,r,r,r", args=[w, x, acc],
        dtype=tl.int32, is_pure=True, pack=1,
    )
