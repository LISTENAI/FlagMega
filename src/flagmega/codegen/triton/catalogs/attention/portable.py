# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Portable attention implementations and preferences."""

from __future__ import annotations

from collections.abc import Mapping

from flagmega.codegen.triton.implementation import TritonImplementation


def portable_attention_implementations() -> tuple[TritonImplementation, ...]:
    """Return decode implementations for the decomposed attention primitives."""

    portable = {"portable_triton": True}
    return (
        TritonImplementation(
            "tir.rotary_embedding.decode",
            "rotary_embedding",
            "decode",
            {"elements_per_program": 128},
            {"mode": "decode"},
            facts=portable,
        ),
        TritonImplementation(
            "tir.rope.decode",
            "rope",
            "decode",
            {"elements_per_program": 128},
            {"mode": "decode"},
            facts=portable,
        ),
        TritonImplementation(
            "tir.update_paged_attention_kv_cache.decode",
            "update_paged_attention_kv_cache",
            "decode",
            {"elements_per_program": 128},
            {"mode": "decode"},
            requires=("cooperative_grid", "grid_sync"),
            facts={**portable, "internal_grid_barriers": 1},
        ),
        TritonImplementation(
            "tir.update_paged_attention_kv_cache_pair.decode",
            "update_paged_attention_kv_cache_pair",
            "decode",
            {"elements_per_program": 128},
            {"mode": "decode"},
            requires=("cooperative_grid", "grid_sync"),
            facts={**portable, "internal_grid_barriers": 1},
        ),
        TritonImplementation("tir.qsa_indexer.decode", "qsa_indexer", "decode", {"groups_per_tile": 2},
                             {"mode": "decode"}, requires=("cooperative_grid", "grid_sync"),
                             facts={**portable, "internal_grid_barriers": 2}),
        TritonImplementation("tir.ple_short_conv.decode", "ple_short_conv", "decode", {},
                             {"mode": "decode"}, facts=portable),
        TritonImplementation(
            "tir.ple_short_conv.decode_sharded", "ple_short_conv", "decode",
            {"channel_tile": 128, "compute_num_warps": 4, "channel_sharded": True},
            {"mode": "decode"}, facts={**portable, "independent_ple_tasks": True},
        ),
        *(TritonImplementation(
            f"tir.{family}.decode", family, "decode",
            {"tile_d": 2048, "compute_num_warps": 8},
            {"mode": "decode"}, facts={**portable, "independent_ple_tasks": True},
        ) for family in ("ple_grouped_gate", "ple_gated_norm")),
        TritonImplementation("tir.ple_gate.decode", "ple_gate", "decode", {},
                             {"mode": "decode"}, facts=portable),
        TritonImplementation(
            "tir.dsa_indexer.decode",
            "dsa_indexer",
            "decode",
            {"elements_per_program": 128},
            {"mode": "decode"},
            requires=("cooperative_grid", "grid_sync"),
            facts={**portable, "internal_grid_barriers": 2},
        ),
        TritonImplementation(
            "tir.dsa_paged_attention.decode",
            "dsa_paged_attention",
            "decode",
            {"token_tile": 2048},
            {"mode": "decode"},
            facts=portable,
        ),
        TritonImplementation(
            "tir.paged_attention_partial.decode_t16",
            "paged_attention_partial",
            "decode_t16",
            {"token_tile": 16},
            {"mode": "decode"},
            facts=portable,
        ),
        TritonImplementation(
            "tir.paged_attention_partial.decode_t32",
            "paged_attention_partial",
            "decode_t32",
            {"token_tile": 32},
            {"mode": "decode"},
            facts=portable,
        ),
        TritonImplementation(
            "tir.paged_attention_partial.decode_t64", "paged_attention_partial", "decode_t64",
            {"token_tile": 64}, {"mode": "decode"}, facts=portable,
        ),
        # Warp-layout variants of the same token tiles: these choose how a
        # token row's 128-wide reduction maps onto warps rather than how many
        # tokens a program covers, so they are independent of `token_tile`.
        TritonImplementation(
            "tir.paged_attention_partial.decode_layout4",
            "paged_attention_partial",
            "decode_layout4",
            {"token_tile": 16},
            {"mode": "decode"},
            facts=portable,
        ),
        TritonImplementation(
            "tir.paged_attention_partial.decode_layout32",
            "paged_attention_partial",
            "decode_layout32",
            {"token_tile": 32},
            {"mode": "decode"},
            facts=portable,
        ),
        # Larger token tiles. These templates
        # (kernels/attention/paged_attention_partial/decode_t128.py.jinja,
        # decode_t256.py.jinja, decode_layout4/32 above and
        # decode_t128_layout32 below) were in the tree but had no registration
        # entry, so they were unselectable. ITERATION.md's t128 measurement
        # records 13.276/13.289/14.374/16.330 ms/token at contexts
        # 1/128/1024/2048 against decode_t16's 12.128/13.119/20.623/29.114 --
        # t16 wins at short context and collapses at long, t128 is flat.
        TritonImplementation(
            "tir.paged_attention_partial.decode_t128",
            "paged_attention_partial",
            "decode_t128",
            {"token_tile": 128},
            {"mode": "decode"},
            facts=portable,
        ),
        TritonImplementation(
            "tir.paged_attention_partial.decode_t256",
            "paged_attention_partial",
            "decode_t256",
            {"token_tile": 256},
            {"mode": "decode"},
            facts=portable,
        ),
        TritonImplementation(
            "tir.paged_attention_partial.decode_t128_layout32",
            "paged_attention_partial",
            "decode_t128_layout32",
            {"token_tile": 128},
            {"mode": "decode"},
            facts=portable,
        ),
        TritonImplementation(
            "tir.paged_attention_combine.decode",
            "paged_attention_combine",
            "decode",
            {"elements_per_program": 128},
            {"mode": "decode"},
            requires=("cooperative_grid", "grid_sync"),
            facts=portable,
        ),
        TritonImplementation(
            "tir.gather_reduce_qkv_rope_with_cache.decode",
            "gather_reduce_qkv_rope_with_cache",
            "decode",
            {"elements_per_program": 128},
            {"mode": "decode"},
            requires=("cooperative_grid", "grid_sync"),
            facts={**portable, "internal_grid_barriers": 1},
        ),
        TritonImplementation(
            "tir.qkv_rope_with_cache.decode",
            "qkv_rope_with_cache",
            "decode",
            {"elements_per_program": 128},
            {"mode": "decode"},
            requires=("cooperative_grid", "grid_sync"),
            facts={**portable, "internal_grid_barriers": 1},
        ),
        TritonImplementation(
            "tir.paged_attention_gated_combine.decode",
            "paged_attention_gated_combine",
            "decode",
            {"elements_per_program": 128},
            {"mode": "decode"},
            requires=("cooperative_grid", "grid_sync"),
            facts=portable,
        ),
        *(TritonImplementation(
            f"tir.paged_attention_gated_combine.decode_t{tile}",
            "paged_attention_gated_combine", "decode",
            {"elements_per_program": tile}, {"mode": "decode"},
            requires=("cooperative_grid", "grid_sync"), facts=portable,
        ) for tile in (32, 64)),
    )


def portable_attention_preferences() -> Mapping[str, tuple[str, ...]]:
    """Return deterministic fallbacks for the portable attention families."""

    return {
        "rotary_embedding": ("tir.rotary_embedding.decode",),
        "rope": ("tir.rope.decode",),
        "update_paged_attention_kv_cache": (
            "tir.update_paged_attention_kv_cache.decode",
        ),
        # decode_t16 stays first: it is the measured best at short context,
        # which is what batch-one decode serves. The rest are ordered so a
        # target that filters out earlier entries still lands on a legal tile.
        "update_paged_attention_kv_cache_pair": ("tir.update_paged_attention_kv_cache_pair.decode",),
        "qsa_indexer": ("tir.qsa_indexer.decode",),
        "ple_gate": ("tir.ple_gate.decode",),
        "ple_short_conv": ("tir.ple_short_conv.decode_sharded", "tir.ple_short_conv.decode"),
        "ple_grouped_gate": ("tir.ple_grouped_gate.decode",),
        "ple_gated_norm": ("tir.ple_gated_norm.decode",),
        "dsa_indexer": ("tir.dsa_indexer.decode",),
        "dsa_paged_attention": ("tir.dsa_paged_attention.decode",),
        "paged_attention_partial": (
            "tir.paged_attention_partial.decode_t16",
            "tir.paged_attention_partial.decode_layout4",
            "tir.paged_attention_partial.decode_layout32",
            "tir.paged_attention_partial.decode_t32",
            "tir.paged_attention_partial.decode_t256",
            "tir.paged_attention_partial.decode_t128",
            "tir.paged_attention_partial.decode_t128_layout32",
            "tir.paged_attention_partial.decode_t64",
        ),
        "paged_attention_combine": ("tir.paged_attention_combine.decode",),
        "paged_attention_gated_combine": (
            "tir.paged_attention_gated_combine.decode",
            "tir.paged_attention_gated_combine.decode_t64",
            "tir.paged_attention_gated_combine.decode_t32",
        ),
        "qkv_rope_with_cache": ("tir.qkv_rope_with_cache.decode",),
        "gather_reduce_qkv_rope_with_cache": ("tir.gather_reduce_qkv_rope_with_cache.decode",),
    }
