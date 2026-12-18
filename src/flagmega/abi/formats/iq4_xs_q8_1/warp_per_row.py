# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120 warp-per-row launch geometry and compile options."""

from flagmega.errors import CodegenError
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe

VARIANT = "iq4_q8_glu_wpr_v1"
MULTIROW_VARIANT = "iq4_q8_glu_wpr_m_v1"
PREPARE_VARIANT = "q8_prepare_w8_v1"
GLU_CONFIG = (8, True, 1, True, None, "--minnctapersm=2")
GLU_MULTIROW_CONFIG = (4, False, 1, True, 128, 4, False, 0)
PREPARE_WARPS = 8
VARIANTS = {"q8_1_prepare": PREPARE_VARIANT, "iq4_q8_glu": VARIANT}
WPR_VARIANTS = frozenset((*VARIANTS.values(), MULTIROW_VARIANT))
COMPILE_OPTION_KEYS = ("num_warps", "num_ctas", "num_stages", "maxnreg",
                       "enable_fp_fusion", "enable_static_shared", "ptx_options")

def variant_for(family, rows):
    return MULTIROW_VARIANT if family == "iq4_q8_glu" and rows > 1 else VARIANTS[family]

def launch_parameters(family, variant=None, *, rows=1):
    if family not in VARIANTS:
        raise CodegenError(f"No SM120 warp-per-row implementation for {family}.")
    variant = variant or variant_for(family, rows)
    warps, pipeline, rpw, evict, registers, ptx = GLU_CONFIG
    if variant == MULTIROW_VARIANT:
        warps, pipeline, rpw, evict, registers, min_ctas, ld256, stage = GLU_MULTIROW_CONFIG
        ptx = f"--minnctapersm={min_ctas}"
    result = {}
    if family == "q8_1_prepare":
        warps, rpw, registers, ptx = PREPARE_WARPS, 1, 80, "--minnctapersm=1"
        tile = warps
    else:
        tile = warps * rpw
        result.update(pipeline=pipeline, rows_per_warp=rpw, weight_evict_first=evict)
        if variant == MULTIROW_VARIANT:
            result.update(use_ptx_ld256=ld256, stage_q_smem=stage)
    return {**result, "num_warps": warps, "threads": warps * 32, "tile_n": tile,
            "residency_encoding": {"warps_per_cta": (warps, 1)},
            "maxnreg": registers, "num_stages": 1, "num_ctas": 1, "enable_fp_fusion": False, "ptx_options": ptx,
            "enable_static_shared": False, "logical_static_shared_bytes": 0}

def compile_options(family, variant=None, *, rows=1):
    params = launch_parameters(family, variant, rows=rows)
    return {key: params[key] for key in COMPILE_OPTION_KEYS}

def recipe(family, attrs, *, rows=1):
    work = rows * attrs["group_count"] if family == "q8_1_prepare" else attrs["logical_n"]
    return TaskLaunchRecipe(work, launch_parameters(family, rows=rows)["tile_n"], "ordinary")
