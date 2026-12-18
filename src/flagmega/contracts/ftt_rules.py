# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""FTT rule services supplied by the compiler host."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache


@dataclass(frozen=True)
class FttRuleServices:
    block_scaled_matmul_producer_rule: Callable
    decompose_paged_attention_rule: Callable
    embedding_producer_rule: Callable
    fold_materialized_packed_qkv_parallel_linear_combine_rule: Callable
    fuse_gather_reduce_add_norm_apply_rule: Callable
    fuse_gather_reduce_norm_apply_rule: Callable
    fuse_gather_reduce_qkv_rope_with_cache_rule: Callable
    fuse_packed_qkv_cache_front_rule: Callable
    interleaved_projection_producer_rule: Callable
    kda_input_projection_input_rule: Callable
    kda_input_projection_producer_rule: Callable
    kda_recurrent_producer_rule: Callable
    lower_add_norm_stats_rule: Callable
    lower_packed_qkv_parallel_linear_combine_rule: Callable
    mhc_pre_producer_rule: Callable
    paged_attention_split_plan: Callable
    paged_attention_work: Callable
    reduce_sum_producer_rule: Callable
    rotary_embedding_producer_rule: Callable


_loader: Callable[[], FttRuleServices] | None = None


def register_ftt_rule_loader(loader: Callable[[], FttRuleServices]) -> None:
    global _loader
    _loader = loader


@cache
def builtin_ftt_rules() -> FttRuleServices:
    if _loader is None:
        raise RuntimeError("FTT rule services have not been registered.")
    return _loader()
