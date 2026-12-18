# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""FTT rules for automatic vectorization."""

from flagmega.dialects.ftt.rules.vectorize.base import VectorizeCandidate, VectorizeRule, VectorizeRuleRegistry
from flagmega.dialects.ftt.rules.vectorize.binary import VectorizeBinary
from flagmega.dialects.ftt.rules.vectorize.matmul import VectorizeMatMul
from flagmega.dialects.ftt.rules.vectorize.norm import VectorizeRMSNorm
from flagmega.dialects.ftt.rules.vectorize.norm_apply import VectorizeNormApply
from flagmega.dialects.ftt.rules.vectorize.norm_stats import VectorizeNormStats
from flagmega.dialects.ftt.rules.vectorize.policy import FttVectorizationPolicy
from flagmega.dialects.ftt.rules.vectorize.propagation import propagation_rules
from flagmega.dialects.ftt.rules.vectorize.qkv_rope_with_cache import VectorizeQKVRoPEWithCache
from flagmega.dialects.ftt.rules.vectorize.unary import VectorizeUnary

__all__ = [
    "FttVectorizationPolicy",
    "VectorizeBinary",
    "VectorizeCandidate",
    "VectorizeMatMul",
    "VectorizeNormApply",
    "VectorizeNormStats",
    "VectorizeQKVRoPEWithCache",
    "VectorizeRule",
    "VectorizeRMSNorm",
    "VectorizeRuleRegistry",
    "VectorizeUnary",
    "propagation_rules",
]
