# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Shared launch geometry for SM120 GQA decode."""

from dataclasses import dataclass


@dataclass(frozen=True)
class MultiRowDecodeConfig:
    heads_per_cta: int
    rows_per_cta: int
    num_warps: int
    kv_unroll: int
    num_stages: int = 1
    issue_v_with_k: bool = False
    q_in_bf16: bool = True
    maxnreg: int | None = None
    clamped_tiles: bool = False

    @property
    def block_n(self):
        return self.num_warps * self.kv_unroll


# Fastest qualified configurations on an RTX 5060 Ti, with a 96-token prefix.
MULTIROW_CONFIGS = {
    2: MultiRowDecodeConfig(2, 1, 4, 4),
    3: MultiRowDecodeConfig(2, 1, 4, 4),
    4: MultiRowDecodeConfig(3, 1, 4, 4),
    5: MultiRowDecodeConfig(2, 1, 4, 4, issue_v_with_k=True),
    6: MultiRowDecodeConfig(2, 1, 4, 4, q_in_bf16=False, clamped_tiles=True),
}


def multirow_config(rows, query_heads, kv_heads, head_dim, block_size):
    if (query_heads, kv_heads, head_dim, block_size) == (24, 4, 256, 256) and rows in MULTIROW_CONFIGS:
        return MULTIROW_CONFIGS[rows]
    group_size = query_heads // kv_heads
    heads = next(divisor for divisor in (3, 2, 1) if group_size % divisor == 0)
    return MultiRowDecodeConfig(heads, 1, 4, 4)


DEFAULT_DECODE_PARAMETERS = {
    "block_n": 16,
    "num_warps": 4,
    "num_stages": 1,
    "issue_v_with_k": False,
    "maxnreg": None,
    "clamped_tiles": False,
}
