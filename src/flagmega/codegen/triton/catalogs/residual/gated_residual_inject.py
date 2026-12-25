# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from flagmega.codegen.triton.implementation import TritonImplementation

_FACTS = {"required_codegen_backend": "triton", "portable_triton": False,
          "source_memory_scope": "chip", "result_memory_scope": "chip"}


INJECT_IMPLEMENTATIONS = tuple(
    TritonImplementation(
        f"tir.gated_residual_inject.local_c{ctas}w{warps}", "gated_residual_inject", "local",
        {"inject_ctas": ctas, "compute_num_warps": warps}, facts=_FACTS,
    )
    for ctas in (8, 1, 4, 16, 32)
    for warps in (4, 8, 16)
)


PRECOMPUTED_IMPLEMENTATION = TritonImplementation(
    "tir.gated_residual_inject.precomputed", "gated_residual_inject", "local",
    {"block_w": 256, "compute_num_warps": 4, "num_warps": 4}, {"precomputed": True}, facts=_FACTS,
)
