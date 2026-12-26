# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton-free runtime helper for unpacking streamed Q8_0 rows to BF16."""

from __future__ import annotations

from flagmega.runtime.backends.triton.precompiled_cubins import launch_helper_kernel


def _load_unpack_q8_rows():
    from flagmega.runtime.backends.triton.kernels.nvidia.sm120.q8_dequant import _unpack_q8_rows

    return _unpack_q8_rows


def q8_0_rows_to_bf16(packed, output):
    """Decode contiguous uint8 row bytes into an existing BF16 tensor without importing Triton."""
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
        numel = output.numel()
        launch_helper_kernel(
            "q8_dequant._unpack_q8_rows",
            _load_unpack_q8_rows,
            ((numel + block - 1) // block,),
            (packed, output.view(torch.uint16), numel, block),
            {"enable_fp_fusion": False},
            device=output.device,
        )


__all__ = ["q8_0_rows_to_bf16"]
