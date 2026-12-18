# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compiler integration for the built-in FTT dialect."""

from flagmega.contracts.ftt_rules import FttRuleServices
from flagmega.dialects.ftt.rules import (
    fold_materialized_packed_qkv_parallel_linear_combine_rule,
    lower_packed_qkv_parallel_linear_combine_rule,
)
from flagmega.dialects.ftt.rules.decompose_paged_attention import (
    decompose_paged_attention_rule,
    paged_attention_split_plan,
    paged_attention_work,
)
from flagmega.dialects.ftt.rules.fuse_gather_reduce_add_norm_apply import fuse_gather_reduce_add_norm_apply_rule
from flagmega.dialects.ftt.rules.fuse_gather_reduce_norm_apply import fuse_gather_reduce_norm_apply_rule
from flagmega.dialects.ftt.rules.fuse_gather_reduce_qkv_rope_with_cache import (
    fuse_gather_reduce_qkv_rope_with_cache_rule,
)
from flagmega.dialects.ftt.rules.fuse_packed_qkv_cache_front import fuse_packed_qkv_cache_front_rule
from flagmega.dialects.ftt.rules.lower_add_norm_stats import lower_add_norm_stats_rule
from flagmega.dialects.ftt.rules.vectorize.propagation.block_scaled_matmul import block_scaled_matmul_producer_rule
from flagmega.dialects.ftt.rules.vectorize.propagation.embedding import embedding_producer_rule
from flagmega.dialects.ftt.rules.vectorize.propagation.interleaved_projection import (
    interleaved_projection_producer_rule,
)
from flagmega.dialects.ftt.rules.vectorize.propagation.kda import kda_recurrent_producer_rule
from flagmega.dialects.ftt.rules.vectorize.propagation.kda_input_projection import (
    kda_input_projection_input_rule,
    kda_input_projection_producer_rule,
)
from flagmega.dialects.ftt.rules.vectorize.propagation.mhc_pre import mhc_pre_producer_rule
from flagmega.dialects.ftt.rules.vectorize.propagation.reduce_sum import reduce_sum_producer_rule
from flagmega.dialects.ftt.rules.vectorize.propagation.rotary_embedding import rotary_embedding_producer_rule


def create_ftt_rule_services() -> FttRuleServices:
    return FttRuleServices(
        block_scaled_matmul_producer_rule=block_scaled_matmul_producer_rule,
        decompose_paged_attention_rule=decompose_paged_attention_rule,
        embedding_producer_rule=embedding_producer_rule,
        fold_materialized_packed_qkv_parallel_linear_combine_rule=fold_materialized_packed_qkv_parallel_linear_combine_rule,
        fuse_gather_reduce_add_norm_apply_rule=fuse_gather_reduce_add_norm_apply_rule,
        fuse_gather_reduce_norm_apply_rule=fuse_gather_reduce_norm_apply_rule,
        fuse_gather_reduce_qkv_rope_with_cache_rule=fuse_gather_reduce_qkv_rope_with_cache_rule,
        fuse_packed_qkv_cache_front_rule=fuse_packed_qkv_cache_front_rule,
        interleaved_projection_producer_rule=interleaved_projection_producer_rule,
        kda_input_projection_input_rule=kda_input_projection_input_rule,
        kda_input_projection_producer_rule=kda_input_projection_producer_rule,
        kda_recurrent_producer_rule=kda_recurrent_producer_rule,
        lower_add_norm_stats_rule=lower_add_norm_stats_rule,
        lower_packed_qkv_parallel_linear_combine_rule=lower_packed_qkv_parallel_linear_combine_rule,
        mhc_pre_producer_rule=mhc_pre_producer_rule,
        paged_attention_split_plan=paged_attention_split_plan,
        paged_attention_work=paged_attention_work,
        reduce_sum_producer_rule=reduce_sum_producer_rule,
        rotary_embedding_producer_rule=rotary_embedding_producer_rule,
    )
