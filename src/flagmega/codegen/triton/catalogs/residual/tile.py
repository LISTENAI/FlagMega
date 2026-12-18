# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Residual implementation descriptors for the portable catalog."""

from flagmega.codegen.triton.catalogs.specification import _implementation


def tile_implementations():
    return (
        *(
            _implementation(f"tir.{family}.local", family, "local", {"elements_per_program": 512},
                            facts={"portable_triton": True, "internal_grid_barriers": 0,
                                   "launch_geometry": {"num_warps": (4, 8)}})
            for family in ("hc_pre_norm", "hc_pre_down_gate", "hc_pre_collapse")
        ),
        _implementation(
            "tir.hc_pre_collapse.local_t256", "hc_pre_collapse", "local", {"elements_per_program": 256},
            facts={"portable_triton": True, "internal_grid_barriers": 0, "launch_geometry": {"num_warps": (2, 4)}},
        ),
        _implementation(
            "tir.hc_pre_collapse.local_t1024", "hc_pre_collapse", "local", {"elements_per_program": 1024},
            facts={"portable_triton": True, "internal_grid_barriers": 0, "launch_geometry": {"num_warps": (4, 8)}},
        ),
        _implementation(
            "tir.hyper_inject.local", "hyper_inject", "local", {"elements_per_program": 256},
            facts={"portable_triton": True},
        ),
    )
