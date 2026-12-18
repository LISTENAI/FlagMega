# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""FTT-oriented high-level rewrite rules."""

from flagmega.dialects.ftt.rules.combine_packed_qkv_parallel_linear import (
    fold_materialized_packed_qkv_parallel_linear_combine_rule,
    lower_packed_qkv_parallel_linear_combine_rule,
)
from flagmega.dialects.ftt.rules.decompose_paged_attention import decompose_paged_attention_rule
from flagmega.dialects.ftt.rules.lower_add_norm_stats import lower_add_norm_stats_rule
from flagmega.dialects.ftt.rules.vectorize import VectorizeRuleRegistry

__all__ = [
    "VectorizeRuleRegistry",
    "decompose_paged_attention_rule",
    "fold_materialized_packed_qkv_parallel_linear_combine_rule",
    "lower_add_norm_stats_rule",
    "lower_packed_qkv_parallel_linear_combine_rule",
]
