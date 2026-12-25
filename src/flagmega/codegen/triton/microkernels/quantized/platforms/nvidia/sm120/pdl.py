# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Programmatic launch boundaries for the SM120 verify microkernels."""

import triton
import triton.language as tl


@triton.jit
def prefetch_immutable(pointer, active=True):
    predicate = (active & tl.full((), True, tl.int1)).to(tl.int32)
    tl.inline_asm_elementwise(
        "{ .reg .pred p; setp.ne.u32 p, $2, 0; @p prefetch.global.L2 [$1]; mov.u32 $0, 0; }",
        constraints="=r,l,r", args=[pointer, predicate], dtype=tl.int32, is_pure=False, pack=1,
    )


@triton.jit
def wait():
    tl.inline_asm_elementwise("griddepcontrol.wait; mov.u32 $0, 0;", constraints="=r,~{memory}",
                              args=[], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def launch_dependents():
    tl.inline_asm_elementwise("griddepcontrol.launch_dependents; mov.u32 $0, 0;", constraints="=r,~{memory}",
                              args=[], dtype=tl.int32, is_pure=False, pack=1)
