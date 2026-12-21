# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Task geometry shared by SM120 selection and emission."""




def int8_gemv_task_geometry(rows, width, k=0, owners=1, *, shape_tuning=False, legacy_hc=False,
                            reuse_rows=False, block_k=128):
    if rows != 1:
        return None
    if reuse_rows and owners == 1:
        hc_down = (1, 4) if block_k == 32 else (4, 4)
        tiles = {
            (12352, 2048): (4, 4), (9856, 2048): (8, 2), (2048, 4096): (4, 2),
            (1024, 2048): (4, 4), (512, 2048): (4, 2), (2048, 512): (4, 4),
            (260, 8192): hc_down, (256, 8192): hc_down, (8192, 256): (16, 2),
            (248320, 2048): (8, 2),
        }
        if (width, k) in tiles:
            tile, warps = tiles[width, k]
            return width // tile, warps
    if width >= 32768 and width % 8 == 0:
        return width // 8, 2 if shape_tuning and width >= 65536 else 4
    if shape_tuning:
        if width >= 8 and width % 2 == 0 and k == 8192 and width * owners >= 256:
            return (width // 2, 1) if legacy_hc else (width, 4)
        if width >= 8 and width % 4 == 0 and k % 128 == 0 and width * k * owners >= 1_000_000:
            return width // 4, 1
    if width >= 32 and width % 16 == 0 and width * k * owners >= 1_000_000:
        return width // 16, 4
    return None



def nvfp4_gemv_schedule(k, width):
    """Return output rows, K tile and per-thread packed bytes for one warp."""
    if k <= 512:
        return 4, 512, 16
    if k <= 4096:
        return 1, 512 if k <= 2048 else 1024, 4
    if k == 8192 and width <= 256:
        # Split output rows across more CTAs without changing their K folds.
        return 2, 256, 16
    return 4, 256, 16



def nvfp4_gemv_task_geometry(rows, width, k):
    tile, _, _ = nvfp4_gemv_schedule(k, width)
    if rows == 1 and width > tile and width % tile == 0:
        return width // tile, 1
    return None
