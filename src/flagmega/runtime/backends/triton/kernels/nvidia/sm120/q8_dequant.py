# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Unpack streamed Q8_0 rows with one FP32 multiply and BF16 rounding."""

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["size"])
def _unpack_q8_rows(Packed, Output, size, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    base = Packed + (i // 32) * 34
    low = tl.load(base, i < size, 0).to(tl.uint16)
    high = tl.load(base + 1, i < size, 0).to(tl.uint16)
    scale = (low | (high << 8)).to(tl.uint16).to(tl.float16, bitcast=True)
    code = tl.load(base + 2 + i % 32, i < size, 0).to(tl.int8, bitcast=True)
    value = code.to(tl.float32) * scale.to(tl.float32)
    rounded = value.to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.uint16, bitcast=True)
    magnitude = value.to(tl.uint32, bitcast=True) & 0x7fffffff
    bits = tl.where(magnitude > 0x7f800000, 0x7fc0, rounded).to(tl.uint16)
    tl.store(Output + i, bits, i < size)


def q8_0_rows_to_bf16(packed, output):
    """Decode contiguous uint8 row bytes into an existing BF16 tensor."""
    import torch

    if output.device.type == "cpu":
        import numpy as np

        blocks = packed.numpy().reshape(-1, 34)
        scales = blocks[:, :2].copy().view("<f2").astype(np.float32)
        with np.errstate(invalid="ignore"):
            values = blocks[:, 2:].view(np.int8).astype(np.float32) * scales
        bits = values.view(np.uint32)
        rounded = (bits + 0x7fff + ((bits >> 16) & 1)) >> 16
        output.view(torch.uint16).numpy().reshape(-1, 32)[:] = np.where(np.isnan(values), 0x7fc0, rounded)
    else:
        block = 256
        _unpack_q8_rows[(triton.cdiv(output.numel(), block),)](
            packed, output.view(torch.uint16), output.numel(), block,
            enable_fp_fusion=False,
        )
