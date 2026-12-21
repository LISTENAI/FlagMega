# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Optional SM90 ordered FP8 scale-block cooperation."""

from dataclasses import replace

from flagmega.abi.programs.prefill_projection import HC8_TILE, Q6_K_TILE
from flagmega.codegen.triton.families.block_quant_matmul import block_quant_matmul_family
from flagmega.codegen.triton.formats import get_block_format_trait
from flagmega.codegen.triton.implementation import TritonImplementation


def _block_implementation(*args, **kwargs):
    implementation = TritonImplementation(*args, **kwargs)
    trait = get_block_format_trait(implementation.contract.get("weight_encoding"))
    if trait is None:
        return implementation
    implementation = replace(implementation, requires=(*implementation.requires, "ptx"))
    params = implementation.parameters
    family = implementation.family
    epilogue = "quadrant_gate" if family == "gated_block_fp8" else "identity"
    descriptor = block_quant_matmul_family(
        trait, 2 if family == "interleaved_projection" else 1,
        "hoisted_global" if params.get("prequantize_q8_1") else "inline",
        "direct", epilogue, params.get("dp4a_tile_n", params["tile_n"]),
        params.get("compute_num_warps", 4), implementation.facts.get("default_maxnreg"),
    )
    return descriptor.build(implementation)

from flagmega.codegen.triton.programs.kernel_programs import (
    IQ4_V2_ROW_GEOMETRIES,
    IQ4_V2_SPLIT_K_GEOMETRIES,
    Q5_V4_SPLIT_GEOMETRIES,
)

SM120_HC8_MMA = TritonImplementation(
    "tir.block_fp8.sm120_hc8_mma", "block_fp8", "hc8_mma",
    {"tile_m": HC8_TILE[0], "tile_n": HC8_TILE[1], "tile_k": HC8_TILE[2], "compute_num_warps": 4},
    {"weight_storage": "int8", "architecture": "sm120", "batched_hc8": True},
    facts={"required_codegen_backend": "triton", "internal_grid_barriers": 0},
)


Q6_K_DP4A = _block_implementation(
    "tir.block_fp8.q6_k_dp4a",
    "block_fp8",
    "simt",
    {"tile_n": 16, "q6_k_dp4a": True},
    {"weight_encoding": "Q6_K"},
    facts={"required_codegen_backend": "triton"},
)

Q6_K_Q8_PREPARE = _block_implementation(
    "tir.q6_k_q8_1_prepare.simt", "q6_k_q8_1_prepare", "simt",
    {"num_warps": 4}, {},
    facts={"required_codegen_backend": "triton"},
)

Q6_K_DP4A_Q8 = _block_implementation(
    "tir.block_fp8.q6_k_dp4a_q8", "block_fp8", "simt",
    {"tile_n": 8, "q6_k_dp4a": True, "prequantize_q8_1": True, "compute_num_warps": 2},
    {"weight_encoding": "Q6_K"},
    facts={"required_codegen_backend": "triton",
           "launch_geometry": {"warp_register_pairs": ((4, 48), (4, 56), (4, 64), (2, 64), (2, 56), (8, 48))}},
)

Q6_K_DP4A_Q8_ROW4 = _block_implementation(
    "tir.block_fp8.q6_k_dp4a_q8_row4", "block_fp8", "simt",
    {"tile_n": 4, "q6_k_dp4a": True, "prequantize_q8_1": True, "compute_num_warps": 4},
    {"weight_encoding": "Q6_K"},
    facts={"required_codegen_backend": "triton",
           "launch_geometry": {"warp_register_pairs": ((4, 48), (4, 56), (4, 64), (2, 64), (2, 56))}},
)

SM120_Q6_K_MMA = TritonImplementation(
    "tir.block_fp8.sm120_q6_k_mma", "block_fp8", "prefill_mma",
    {"tile_m": Q6_K_TILE[0], "tile_n": Q6_K_TILE[1], "tile_k": Q6_K_TILE[2],
     "num_warps": 4, "stages": 3, "group_m": 4},
    {"weight_encoding": "Q6_K"},
    facts={"required_codegen_backend": "triton", "use_default_ptxas_occupancy": True,
           "activation_compute_dtype": "bfloat16", "weight_compute_dtype": "bfloat16",
           "accumulation_dtype": "float32"},
)


# Four warps own the eight K256 blocks of a decode projection stripe.
Q5_K_DP4A, Q5_K_DP4A_ROW4 = (
    _block_implementation(
        f"tir.block_fp8.q5_k_dp4a{suffix}", "block_fp8", "simt",
        {"tile_n": 16, "q5_k_dp4a": True, "dp4a_tile_n": tile, "compute_num_warps": 4},
        {"weight_encoding": "Q5_K"},
        facts={"required_codegen_backend": "triton", "launch_geometry": {"maxnreg": (32, 40, 48, 64)}},
    )
    for suffix, tile in (("", 8), ("_row4", 4))
)


Q5_K_DP4A_WARP = tuple(
    _block_implementation(
        f"tir.block_fp8.q5_k_dp4a_warp{suffix}", "block_fp8", "simt",
        {"tile_n": 16, "q5_k_dp4a_v2": True, "dp4a_tile_n": tile,
         "dp4a_warps": warps, "compute_num_warps": warps},
        {"weight_encoding": "Q5_K"},
        facts={"required_codegen_backend": "triton", "launch_geometry": {"maxnreg": (32, 40, 48, 56, 64)}},
    )
    for suffix, tile, warps in (("", 16, 8), ("_t32w8", 32, 8), ("_t16w4", 16, 4), ("_t8w4", 8, 4))
)


Q5_K_DP4A_V3 = tuple(
    _block_implementation(
        f"tir.block_fp8.q5_k_dp4a_v3{suffix}", "block_fp8", "simt",
        {"tile_n": 16, "q5_k_dp4a_v3": True, "dp4a_tile_n": tile,
         "dp4a_warps": warps, "compute_num_warps": warps},
        {"weight_encoding": "Q5_K"},
        facts={"required_codegen_backend": "triton", "launch_geometry": {"maxnreg": (40, 48, 56, 64)}},
    )
    for suffix, tile, warps in (("", 32, 8), ("_t16w4", 16, 4), ("_t16w8", 16, 8), ("_t8w4", 8, 4))
)


# Schedule selected by the SM90 GDN Q5_K geometry and cache sweep.
_Q5_K_DP4A_V4_SCHEDULES = {
    "_t4w4": {"dp4a_cache": ".cs", "dp4a_vector_header": True,
        "dp4a_prefetch": "l1", "dp4a_pipeline": True},
    "_t32w16": {"dp4a_cache": ".cs", "dp4a_vector_header": True,
        "dp4a_prefetch": "l1", "dp4a_pipeline": True},
}


Q5_K_DP4A_V4 = tuple(
    _block_implementation(
        f"tir.block_fp8.q5_k_dp4a_v4{suffix}", "block_fp8", "simt",
        {"tile_n": 16, "q5_k_dp4a_v4": True, "dp4a_tile_n": tile,
         "dp4a_warps": warps, "compute_num_warps": warps, "hc_epilogue_fusion": True,
         **_Q5_K_DP4A_V4_SCHEDULES.get(suffix, {
             "dp4a_cache": ".cs", "dp4a_prefetch": "register", "dp4a_pipeline": True,
         } if warps > tile else {})},
        {"weight_encoding": "Q5_K"},
        facts={"required_codegen_backend": "triton", "launch_geometry": {"maxnreg": (40, 48, 56, 64)}},
    )
    for suffix, tile, warps in (("", 24, 8), ("_t32w16", 32, 16), ("_t16w8", 16, 8),
                                 ("_t32w8", 32, 8), ("_t16w16", 16, 16), ("_t4w4", 4, 4),
                                 ("_t8w4", 8, 4), ("_t16w4", 16, 4)) + tuple(
        (f"_t{tile}w{warps}", tile, warps) for tile, warps in Q5_V4_SPLIT_GEOMETRIES
    )
)


def iq4_xs_dp4a_implementations():
    return tuple(
        _block_implementation(
            f"tir.{family}.iq4_xs_dp4a{suffix or legacy_suffix}", family, "simt",
            {"tile_n": 16, "iq4_xs_dp4a": True, "dp4a_tile_n": tile, "compute_num_warps": 4},
            {"weight_encoding": "IQ4_XS"},
            facts={"required_codegen_backend": "triton", "launch_geometry": {"maxnreg": (32, 40, 48, 64)}},
        )
        for family in ("block_fp8", "gated_block_fp8")
        # The original four-row block ID belongs to the ordered K2048 schedule below.
        for legacy_suffix in (("_legacy" if family == "block_fp8" else ""),)
        for suffix, tile in (("_row2", 2), ("", 4), ("_row1", 1))
    ) + tuple(
        _block_implementation(
            f"tir.{family}.iq4_xs_dp4a_v2{suffix}", family, "simt",
            {"tile_n": 16, "iq4_xs_dp4a": True, "iq4_xs_dp4a_v2": True,
             "dp4a_tile_n": tile, "dp4a_warps": warps, "compute_num_warps": warps,
             **({"iq4_weight_cache": ""} if warps > tile else {})},
            {"weight_encoding": "IQ4_XS"},
            facts={"required_codegen_backend": "triton", "launch_geometry": {"maxnreg": (32, 40, 48, 56, 64)}},
        )
        for family in ("block_fp8", "gated_block_fp8")
        for suffix, tile, warps in IQ4_V2_ROW_GEOMETRIES + (
            IQ4_V2_SPLIT_K_GEOMETRIES if family == "gated_block_fp8" else ())
    ) + tuple(
        _block_implementation(
            f"tir.gated_block_fp8.iq4_xs_magic_t{tile}w{warps}", "gated_block_fp8", "simt",
            {"tile_n": 16, "iq4_xs_dp4a": True, "iq4_xs_dp4a_v2": True,
             "iq4_magic_float": True, "dp4a_tile_n": tile, "dp4a_warps": warps,
             "compute_num_warps": warps},
            {"weight_encoding": "IQ4_XS"},
            facts={"required_codegen_backend": "triton", "launch_geometry": {"maxnreg": (40, 48, 56, 64)}},
        )
        for tile, warps in ((16, 16), (8, 8), (16, 32))
    ) + tuple(
        _block_implementation(
            f"tir.gated_block_fp8.iq4_xs_int8_dp4a{suffix}{rounding}", "gated_block_fp8", "simt",
            {"tile_n": 16, "iq4_xs_dp4a": True, "iq4_xs_dp4a_v2": True, "iq4_int8_dp4a": True,
             "iq4_round_to_even": bool(rounding),
             "dp4a_tile_n": tile, "dp4a_warps": warps, "compute_num_warps": warps},
            {"weight_encoding": "IQ4_XS"},
            facts={"required_codegen_backend": "triton", "launch_geometry": {"maxnreg": (32, 40, 48, 56, 64)}},
        )
        for suffix, tile, warps in IQ4_V2_ROW_GEOMETRIES
        for rounding in ("", "_rni")
    )


IQ4_DP4A_GEOMETRIES = (
    (1, 4), (1, 8), (1, 16), (2, 4), (2, 8), (2, 16),
    (4, 4), (4, 8), (4, 16), (8, 4), (16, 4), (8, 8), (16, 8), (16, 16),
    (32, 4), (32, 8), (32, 16), (64, 4), (64, 8), (64, 16),
)
IQ4_FP32_SIMT_GEOMETRIES = (
    (1, 4), (1, 8), (1, 16), (2, 4), (2, 8), (2, 16),
    (4, 4), (4, 8), (4, 16), (8, 4), (16, 4), (16, 8),
    (32, 4), (32, 8), (64, 4), (64, 8),
)


def iq4_xs_row_task_implementations():
    implementations = []
    for family, default_tile in (("block_fp8", 4), ("interleaved_projection", 8)):
        schedules = ("v3", "coalesced128", "pipelined_cs", "pipelined_nc")
        if family == "block_fp8":
            schedules += ("fp32_simt",)
        for schedule in schedules:
            geometries = IQ4_FP32_SIMT_GEOMETRIES if schedule == "fp32_simt" else IQ4_DP4A_GEOMETRIES
            for tile, warps in geometries:
                if tile == 1 and schedule == "v3":
                    continue
                if (schedule == "coalesced128" and warps > tile
                        or family == "interleaved_projection" and (tile < 4 or tile > 32 or warps > tile)):
                    continue
                for exact_div in ((True,) if schedule == "fp32_simt" else (True, False)):
                    if tile != 2 and (schedule, warps, exact_div) == ("v3", 4, True):
                        suffix = "" if tile == default_tile else f"_row{tile}"
                    else:
                        division = "" if exact_div else "_fast_div"
                        suffix = f"_{schedule}_t{tile}w{warps}{division}"
                    implementations.append(_block_implementation(
                        f"tir.{family}.iq4_xs_dp4a{suffix}", family, "simt",
                        {"tile_n": 16, "iq4_xs_dp4a": True, "dp4a_tile_n": tile, "dp4a_warps": warps,
                         "compute_num_warps": warps, "iq4_schedule": schedule, "iq4_exact_div": exact_div,
                         **({"hc_epilogue_fusion": True} if schedule == "fp32_simt" else {})},
                        {"weight_encoding": "IQ4_XS"},
                        facts={"required_codegen_backend": "triton",
                               "launch_geometry": {"maxnreg": (32, 40, 48, 56, 64)}},
                    ))
    return tuple(implementations)


def block_fp8_cooperative_implementations():
    return (
        _block_implementation(
            "tir.block_fp8.cooperative_wgmma",
            "block_fp8",
            "cooperative_wgmma",
            {"tile_n": 16, "block_k": 128, "compute_num_warps": 8, "scaled_accumulation": "fma"},
            {"requires_chip_projection_blocks": True},
            requires=("mma_v3", "fp8", "cooperative_grid", "grid_sync"),
            facts={"portable_triton": False, "internal_grid_barriers": 1, "source_memory_scope": "chip"},
        ),
    )
