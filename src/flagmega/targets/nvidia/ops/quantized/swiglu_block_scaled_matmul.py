# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from flagmega.codegen.triton.implementation import TritonImplementation


_FACTS = {"required_codegen_backend": "triton", "portable_triton": False,
          "source_memory_scope": "chip", "result_memory_scope": "chip"}


SWIGLU_IMPLEMENTATIONS = tuple(
    TritonImplementation(
        f"tir.swiglu_block_scaled_matmul.dp4a_iq4_xs_t{tile}w{warps}" + ("" if exact else "_fast_div"),
        "swiglu_block_scaled_matmul", "dp4a_iq4_xs",
        {"tile_n": tile, "compute_num_warps": warps, "iq4_exact_div": exact},
        requires=("ptx",),
        facts={**_FACTS, "default_maxnreg": 64, "launch_geometry": {"maxnreg": (40, 48, 56, 64)}},
    )
    for tile, warps in ((4, 4), (4, 8), (2, 4), (2, 2))
    for exact in (True, False)
)
