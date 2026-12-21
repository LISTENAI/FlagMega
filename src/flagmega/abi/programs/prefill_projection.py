# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Launch geometry for SM120 prefill, including codegen refresh."""

from flagmega.ir import ceil_div
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe

Q6_K_TILE = (128, 64, 64)
HC8_TILE = (64, 128, 64)
Q6_K_UNPACK_ROWS = 16
Q6_K_CAST_BLOCK = 2048


def q6_k_affine_projection(width, k, paired):
    if paired:
        return (width, k) == (512, 2048)
    return (width, k) in {
        (12352, 2048), (12288, 2048), (9856, 2048), (9216, 2048), (2048, 4096), (2048, 512),
    }


def q6_k_prefill_tile(width, k, paired):
    if q6_k_affine_projection(width, k, paired):
        return (128, 128, 128)
    if (paired and width >= 256) or (width >= 2048 and k <= 512):
        return (64, 128, 64)
    return (64, 64, 64) if width >= 2048 else Q6_K_TILE


def hc8_affine_projection(width, k):
    return width in (256, 260) and k == 8192


def hc8_prefill_tile(width, k):
    if (width, k) == (8192, 256):
        return (64, 128, 64)
    if hc8_affine_projection(width, k):
        return (64, 64, 128)
    return (32, 64, 64) if 128 <= width <= 320 and k >= 4096 else HC8_TILE


def hc8_unpack_tasks(rows, width):
    return rows + width


def prefill_projection_recipe(rows, width, tile, paired=False):
    tile_m, tile_n, _ = tile
    columns = tile_n // (2 if paired else 1)
    return TaskLaunchRecipe(ceil_div(rows, tile_m) * (-(-width // columns)), 1, "ordinary")


def q6_k_unpack_tasks(rows, width, k, paired):
    weights = width * (2 if paired else 1)
    return -(-weights // Q6_K_UNPACK_ROWS) * (k // 256) + -(-(rows * k) // Q6_K_CAST_BLOCK)


def prefill_slice_recipe(raw_recipe):
    if raw_recipe is None:
        return None
    recipe = TaskLaunchRecipe.from_data(raw_recipe)
    if (recipe.program_kind.value != "ordinary" or isinstance(recipe.work_size, int) or recipe.work_size.is_fixed
            or recipe.tile_size >= 1024 or recipe.work_size.maximum < 2**20):
        return None
    return TaskLaunchRecipe(recipe.work_size, 1024, "ordinary")
