# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Native MoE down-projection schedules for SM90."""

from flagmega.codegen.triton.implementation import TritonImplementation


TILE_SIZES = (4, 8, 16)
V4_TILE_WARPS = ((4, 8), (8, 8), (2, 16), (4, 16), (8, 16), (16, 16), (4, 32), (8, 32), (16, 32))
_CACHE_SUFFIXES = ("", ".cache-cs", ".cache-cg")


def _implementation(variant, encoding, tile, *, exact_div, cache=0):
    suffix = f".tile-n-{tile}" if tile != 4 else ""
    suffix += _CACHE_SUFFIXES[cache]
    maxnregs = (48, 56, 64) if variant == "fp32_simt_iq4_xs" else (32, 40, 48, 64)
    return TritonImplementation(
        f"tir.routed_bank_down.{variant}{suffix}",
        "routed_bank_down",
        variant,
        {
            "tile_n": tile,
            "compute_num_warps": 8,
            "maxnreg": 64,
            "enable_fp_fusion": exact_div,
            "exact_div": exact_div,
            "weight_cache": cache,
        },
        {"architecture": "sm90", "weight_encoding": encoding, "route_count": 8, "k_alignment": 512},
        requires=("ptx",),
        facts={
            **({"activation_requantization": "lossy_q8_1"} if variant.startswith("dp4a_iq4_xs") else {}),
            "required_codegen_backend": "triton",
            "portable_triton": False,
            "source_memory_scope": "chip",
            "result_memory_scope": "chip",
            "launch_geometry": {"maxnreg": maxnregs},
        },
    )


def _implementation_v4(variant, encoding, tile, warps, *, pre_load, exact_div, cache):
    suffix = f".tile-n-{tile}.warps-{warps}"
    if pre_load:
        suffix += ".pre-load"
    if encoding == "Q5_K" and exact_div:
        suffix += ".exact-div"
    if variant == "dp4a_iq4_xs_v4" and not exact_div:
        suffix += ".fast-div"
    suffix += _CACHE_SUFFIXES[cache]
    return TritonImplementation(
        f"tir.routed_bank_down.{variant}{suffix}",
        "routed_bank_down",
        variant,
        {
            "tile_n": tile,
            "compute_num_warps": warps,
            "maxnreg": 64,
            "enable_fp_fusion": True,
            "pre_load": pre_load,
            "exact_div": exact_div,
            "weight_cache": cache,
        },
        {"architecture": "sm90", "weight_encoding": encoding, "route_count": 8, "k_alignment": 512},
        requires=("ptx",),
        facts={
            **({"activation_requantization": "lossy_q8_1"} if variant.startswith("dp4a_iq4_xs") else {}),
            "required_codegen_backend": "triton",
            "portable_triton": False,
            "source_memory_scope": "chip",
            "result_memory_scope": "chip",
            "launch_geometry": {"maxnreg": (32, 40, 48, 56, 64)},
        },
    )


ROUTED_BANK_DOWN = (
    *(_implementation("dp4a_iq4_xs", "IQ4_XS", tile, exact_div=False) for tile in TILE_SIZES),
    *(_implementation(variant, encoding, tile, exact_div=True, cache=cache)
      for variant, encoding in (("dp4a_q5_k", "Q5_K"), ("fp32_simt_iq4_xs", "IQ4_XS"))
      for cache in (0, 1, 2) for tile in TILE_SIZES),
    *(_implementation_v4(variant, encoding, tile, warps, pre_load=pre_load, exact_div=exact_div, cache=cache)
      for variant, encoding, division in (("simt_iq4_xs_v4", "IQ4_XS", (True,)),
                                          ("dp4a_iq4_xs_v4", "IQ4_XS", (True, False)),
                                          ("dp4a_q5_k_v4", "Q5_K", (False, True)))
      for tile, warps in V4_TILE_WARPS for pre_load in (True, False) for exact_div in division for cache in (0, 1, 2)),
)
