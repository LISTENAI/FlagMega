# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Distribution candidates for replicated and binary operations."""

from __future__ import annotations

from dataclasses import replace

from flagmega.passes.distributed.providers.core import TypeInferenceCandidateProvider
from flagmega.passes.distributed.providers.core import _cost_candidate as _cost_candidate
from flagmega.passes.distributed.providers.core import _replicated as _replicated
from flagmega.passes.distributed.search.candidates import (
    DistributedCandidate,
    DistributedCandidateContext,
    DistributedCandidateProviderBase,
)


class BroadcastCandidateProvider(DistributedCandidateProviderBase):
    """Explicit generic inference for ops that are legal only when replicated.

    This is a reviewed provider, not an unknown-op fallback.  The op's normal
    distributed type inference still validates the materialized candidate.
    """

    allows_partial_inputs = False
    is_exhaustive = True

    def __init__(self, op_names: frozenset[str]) -> None:
        if not op_names:
            raise ValueError("BroadcastCandidateProvider requires at least one op name.")
        self.op_names = frozenset(op_names)

    def _enumerate_candidates(
        self,
        context: DistributedCandidateContext,
    ) -> tuple[DistributedCandidate, ...]:
        candidate = replace(_replicated(context, 0), reason="explicit-broadcast-inference")
        return (_cost_candidate(context, candidate, evidence=("registered-broadcast-provider",)),)


class BinaryCandidateProvider(TypeInferenceCandidateProvider):
    op_names = frozenset({
        "math.add",
        "math.mul",
        "math.vectorized_binary",
        "ftt.vectorized_add_norm_stats"})
    def __init__(self):
        super().__init__(self.op_names)
