"""Shared-memory transport phase and progress-slot contracts."""

from enum import IntEnum
from math import gcd


class PrefetchSlot(IntEnum):
    NEXT_ROW = 0
    ISSUED_ROW = 1
    AVAILABLE_ROWS = 2
    RELEASED_ROW = 3
    RESERVED = 4
    OBSERVED_ROW = 5
    COMPLETED_ROWS = 6
    WORKSPACE_ADDRESS = 8
    CROSS_LAYER = 10
    LOOKAHEAD_ROWS = 11
    STREAM_ROW = 12
    STREAM_EPOCH = 13


PREFETCH_PROGRESS_SLOTS = {slot.name.lower(): int(slot) for slot in PrefetchSlot}


def phase_alignment(row_stride_bytes: int) -> dict[str, int]:
    if row_stride_bytes <= 0:
        raise ValueError("Row stride must be positive")
    step = gcd(row_stride_bytes, 128)
    count = 128 // step
    return dict(phase_step_bytes=step, phase_count=count, arena_phase_pad_bytes=(count - 1) * step)
