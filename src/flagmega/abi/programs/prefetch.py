# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Progress slots shared by transport source generators."""

from enum import IntEnum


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
