# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Shared NVIDIA Triton decode catalog."""

from dataclasses import replace
from functools import lru_cache

from flagmega.codegen.triton.catalogs.core import portable_triton_implementation_model


def _ordinary_decode_implementations():
    from flagmega.codegen.triton.catalogs.matmul.split_n_gemv import split_n_lowp_gemv_implementations
    from flagmega.codegen.triton.implementation import TritonImplementation

    return (
        *split_n_lowp_gemv_implementations(),
        TritonImplementation("tir.greedy_sample.local_argmax", "greedy_sample", "distributed_argmax",
                            {"vocab_tile": 1024, "single_owner": True},
                            {"tie_break": "lowest_index", "single_owner": True}),
        TritonImplementation("tir.dense_matmul.warp_gemv", "dense_matmul", "warp_gemv",
                            {"tile_n": 4, "compute_num_warps": 4},
                            facts={"internal_grid_barriers": 0, "required_codegen_backend": "triton"}),
        TritonImplementation("tir.update_paged_attention_kv_cache.decode_local",
                            "update_paged_attention_kv_cache", "decode_local", {"elements_per_program": 128},
                            {"mode": "decode", "single_owner_ordinary": True}, facts={"internal_grid_barriers": 0}),
        TritonImplementation("tir.update_paged_attention_kv_cache_pair.decode_local",
                            "update_paged_attention_kv_cache_pair", "decode_local", {"elements_per_program": 128},
                            {"mode": "decode", "single_owner_ordinary": True}, facts={"internal_grid_barriers": 0}),
        *(TritonImplementation(f"tir.{family}.decode_local", family, "decode_local",
                               {"elements_per_program": 128}, {"mode": "decode", "single_owner_ordinary": True},
                               facts={"internal_grid_barriers": 0})
          for family in ("qkv_rope_with_cache", "gather_reduce_qkv_rope_with_cache")),
        TritonImplementation("tir.qsa_indexer.decode_phased", "qsa_indexer", "decode_phased",
                            {"groups_per_tile": 2, "score_tasks": 64, "compute_num_warps": 8},
                            {"mode": "decode", "single_owner_ordinary": True},
                            requires=("ptx",), facts={"internal_grid_barriers": 0, "phased_qsa": True}),
    )


@lru_cache(maxsize=1)
def _ordinary_portable_model():
    base = portable_triton_implementation_model()
    return replace(base, implementations=(*base.implementations, *_ordinary_decode_implementations()),
                   use_cost_model=True)
