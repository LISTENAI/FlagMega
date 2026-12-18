# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Shared-memory transport phase and progress-slot contracts."""

from math import gcd

from flagmega.abi.programs.prefetch import PREFETCH_PROGRESS_SLOTS as PREFETCH_PROGRESS_SLOTS
from flagmega.abi.programs.prefetch import PrefetchSlot as PrefetchSlot


def phase_alignment(row_stride_bytes: int) -> dict[str, int]:
    if row_stride_bytes <= 0:
        raise ValueError("Row stride must be positive")
    step = gcd(row_stride_bytes, 128)
    count = 128 // step
    return dict(phase_step_bytes=step, phase_count=count, arena_phase_pad_bytes=(count - 1) * step)
