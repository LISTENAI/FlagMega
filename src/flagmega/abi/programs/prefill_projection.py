# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Launch geometry for SM120 prefill, including codegen refresh."""

from flagmega.ir import ceil_div
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
from flagmega.ir.schemas.shape_bucket import BINDING_KEY, SPECULATIVE_VERIFY_ROLE

Q6_K_TILE = (128, 64, 64)
HC8_TILE = (64, 128, 64)
HC8_VERIFY_TILE = (16, 16, 64)
HC8_VERIFY_SPLITS = 16
Q6_K_UNPACK_ROWS = 16
Q6_K_CAST_BLOCK = 2048
Q6_K_INT8_TOKEN_BATCH = 4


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


def q6_k_affine_row_bytes(k):
    return k + 4  # INT8 codes and one FP32 scale per active row.


def q6_k_affine_value_bytes(rows, k):
    # The small prefill branch consumes BF16; the wide branch stores INT8 and
    # one FP32 scale per row. Both representations share this byte range.
    return max(rows * (k + 4), min(rows, 255) * k * 2)


def q6_k_m8_tuning(width, k, paired):
    if not paired:
        return {
            (12288, 2048): (1, True, None),
            (9216, 2048): (1, False, None),
            (6144, 2048): (2, False, 128),
            (2048, 4096): (2, True, 128),
        }.get((width, k), (None, False, None))
    return None, False, None


def hc8_affine_projection(width, k):
    return width in (256, 260) and k == 8192


def hc8_collapse_prefill_tile(reconstruct):
    return (32, 64) if reconstruct else (16, 128)


def hc8_verify_split_k(metadata, rows, width, k):
    return (metadata.get(BINDING_KEY, {}).get("role") == SPECULATIVE_VERIFY_ROLE
            and rows.value == 8 and hc8_affine_projection(width, k))


def hc8_prefill_tile(width, k, *, affine=False):
    if (width, k) == (8192, 256):
        return (64, 128, 64)
    if hc8_affine_projection(width, k):
        return (128 if affine else 64, 64, 128)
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


def q6_k_direct_unpack_recipe(rows, width, k, paired):
    weights = width * (2 if paired else 1)
    weights_bf16 = -(-weights // Q6_K_UNPACK_ROWS) * (k // 256)
    row_batch = max(1, (Q6_K_UNPACK_ROWS * 256) // (1 << (k - 1).bit_length()))
    weights_int8 = -(-weights // row_batch)
    return TaskLaunchRecipe(max(weights_bf16, weights_int8) + ceil_div(rows, Q6_K_INT8_TOKEN_BATCH),
                            1, "ordinary")


def prefill_slice_recipe(raw_recipe):
    if raw_recipe is None:
        return None
    recipe = TaskLaunchRecipe.from_data(raw_recipe)
    if (recipe.program_kind.value != "ordinary" or isinstance(recipe.work_size, int) or recipe.work_size.is_fixed
            or recipe.tile_size >= 1024 or recipe.work_size.maximum < 2**20):
        return None
    return TaskLaunchRecipe(recipe.work_size, 1024, "ordinary")


def hc8_pre_mix_phases(down_rows, tile_n=32, token_tile=8, *, packed_schedule=False, groups=1):
    down_warps, collapse_warps = (2, 4) if packed_schedule else (4, 8)
    return (
        ("_hc8_norm", (4, 8 * groups, 1), 8, {"enable_fp_fusion": False}),
        ("_hc8_down", (down_rows // 4, 4, groups), down_warps, None),
        ("", (2048 // tile_n * (8 // token_tile) * groups, 1, 1), collapse_warps, None),
    )


def hc8_pre_mix_recipes(token_rows, down_rows, tile_n, token_tile):
    groups = ceil_div(token_rows, 8)
    return (
        None,
        TaskLaunchRecipe(groups * (down_rows // 4 * 4), 1, "ordinary"),
        TaskLaunchRecipe(groups * (2048 // tile_n * (8 // token_tile)), 1, "ordinary"),
    )


def pooled_prefill_split_score(max_tokens, strip, pages):
    """Launch the eight-warp split-head score tile over the four-page short-context grid."""
    if max_tokens < 16384:
        return None
    return (-(-strip // 32) * -(-pages // 4), 1, 1)


def pooled_verify_rank_geometry(groups, ratio, budget, strip):
    """Fit short-window parallel selection into the unused pooled score rows."""
    from flagmega.ir.schemas.states.speculative_verify import LEGACY_VERIFY_TOKENS

    tile = 2048
    min_groups = max(3 * tile, budget // ratio + 1)
    if groups < min_groups or groups % 4:
        return {}
    parts = (groups + tile - 1) // tile
    # A short verify window can reuse the inactive rows of the score workspace.
    scratch_per_row = parts * (128 + 4) * 4
    max_rows = min(LEGACY_VERIFY_TOKENS, strip * groups // (groups + scratch_per_row))
    if not max_rows or parts > 64:
        return {}
    return {
        "parallel_rank_rows": max_rows,
        "parallel_rank_min_groups": min_groups,
        "parallel_rank_tile": tile,
        "radix_parts": parts,
        "radix_part_tile": 1 << (parts - 1).bit_length(),
    }


def pooled_verify_rank_launches(strip, geometry):
    if not geometry:
        return ()
    partitions = geometry["radix_parts"]
    return (
        ("parallel_histogram", (strip, partitions, 1)),
        ("parallel_threshold", (strip, 1, 1)),
        ("parallel_selection", (strip, partitions, 1)),
    )


def sm120_wy_subchunks(parent, parameters):
    """Enumerate ordered WY launches and the rows each may access."""
    from flagmega.ir.types.dim_expr import Dimension, dim_clamp, dim_max

    chunk_recipe = TaskLaunchRecipe.from_data(parameters["wy_chunk_recipe"])
    update_tasks = 32 * (128 // parameters["tile_state"][1])
    size = parameters.get("wy_subchunk_tokens")
    if size is None:
        yield from (
            ("prepare", f"{parent}_prepare", chunk_recipe, 0),
            ("update", parent, TaskLaunchRecipe(update_tasks, 1, "ordinary"), 0),
            ("finish", f"{parent}_finish", chunk_recipe, 0),
        )
        return
    rows = Dimension.from_data(parameters["wy_rows"])
    prepare_heads = 16 if parameters.get("wy_dedup_prepare") else 32
    for start in range(0, rows.maximum, size):
        active = dim_clamp(rows - start, 0, size)
        chunks = ceil_div(active, 32)
        prepare = TaskLaunchRecipe(dim_max(1, chunks * prepare_heads), 1, "ordinary")
        finish = TaskLaunchRecipe(dim_max(1, chunks * 32), 1, "ordinary")
        # Use a one-CTA empty launch where the active input fits in an earlier segment.
        update = TaskLaunchRecipe(dim_max(1, ceil_div(active, size) * update_tasks), 1, "ordinary")
        entry = parent if start == 0 else f"{parent}_rows_{start}"
        yield ("prepare", f"{entry}_prepare", prepare, start)
        yield ("update", entry, update, start)
        yield ("finish", f"{entry}_finish", finish, start)
