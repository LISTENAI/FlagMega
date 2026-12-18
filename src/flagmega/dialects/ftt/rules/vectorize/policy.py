# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""FTT AutoVectorize rule registration and orchestration.

The rule set is backend-level policy parameterized by target vector width; it
is intentionally independent of a GPU vendor or architecture generation.
"""

from __future__ import annotations

from flagmega.dialects.ftt.rules.vectorize.base import VectorizeRuleRegistry
from flagmega.dialects.ftt.rules.vectorize.binary import VectorizeBinary
from flagmega.dialects.ftt.rules.vectorize.matmul import VectorizeMatMul
from flagmega.dialects.ftt.rules.vectorize.norm import VectorizeRMSNorm
from flagmega.dialects.ftt.rules.vectorize.norm_apply import VectorizeNormApply
from flagmega.dialects.ftt.rules.vectorize.norm_stats import VectorizeNormStats
from flagmega.dialects.ftt.rules.vectorize.propagation import propagation_rules
from flagmega.dialects.ftt.rules.vectorize.qkv_rope_with_cache import VectorizeQKVRoPEWithCache
from flagmega.dialects.ftt.rules.vectorize.unary import VectorizeUnary


class FttVectorizationPolicy:

    def __init__(
        self,
        *,
        lane_bytes: int,
        max_axes: int = 2,
    ) -> None:
        if lane_bytes <= 0:
            raise ValueError("FTT vector lane width must be positive.")
        if max_axes <= 0:
            raise ValueError("FTT vector max_axes must be positive.")
        self.lane_bytes = lane_bytes
        self.max_axes = max_axes

    @property
    def identity(self) -> str:
        """Readable rule-set identity, deliberately independent of a machine."""

        return ("ftt-auto-vectorize/v3"
                f"(lane_bytes={self.lane_bytes},max_axes={self.max_axes})")

    def register_rules(self, registry: VectorizeRuleRegistry) -> None:
        registry.add(VectorizeMatMul(
            lane_bytes=self.lane_bytes,
            max_axes=self.max_axes,
        ))
        registry.add(VectorizeRMSNorm(lane_bytes=self.lane_bytes))
        registry.add(VectorizeNormStats(lane_bytes=self.lane_bytes))
        registry.add(VectorizeNormApply(lane_bytes=self.lane_bytes))
        registry.add(VectorizeQKVRoPEWithCache())
        registry.add(VectorizeBinary(
            lane_bytes=self.lane_bytes,
            max_axes=self.max_axes,
        ))
        registry.add(VectorizeUnary(
            lane_bytes=self.lane_bytes,
            max_axes=self.max_axes,
        ))

    def register_propagation_rules(self, registry: VectorizeRuleRegistry) -> None:
        for rule in propagation_rules():
            registry.add_propagation(rule)


__all__ = ["FttVectorizationPolicy"]
