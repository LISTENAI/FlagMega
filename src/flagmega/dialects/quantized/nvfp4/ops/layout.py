# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Physical tile contracts for native NVFP4 projections."""

# Entries are (BM, BN, BK, warps, pipeline stages, GROUP_M).
SM120_PROJECTION_TILES = {
    "nvfp4": (128, 128, 128, 4, 3, 1),
    "nvfp4_wide": (128, 256, 128, 8, 3, 8),
    "nvfp4_long_k": (128, 128, 128, 4, 3, 1),
    "nvfp4_small": (64, 64, 128, 4, 1, 1),
    "dense": (32, 64, 32, 4, 1, 1),
    "dense_small": (16, 64, 32, 4, 1, 1),
    "quantize": {"num_warps": 4, "groups_per_cta": 64, "max_ctas": 0},
    "swizzled_scales": frozenset({"nvfp4", "nvfp4_wide", "nvfp4_long_k", "nvfp4_small"}),
}


def nvfp4_tile_bucket(m, n, k):
    if m <= 128:
        return "nvfp4_small"
    if n > 4096:
        return "nvfp4_wide"
    if k > 4096:
        return "nvfp4_long_k"
    return "nvfp4"

