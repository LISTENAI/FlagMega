# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Native row projection with two producer-owned result fields."""

from flagmega.codegen.triton.candidates.core import TritonCandidateContext, TritonCandidateProposal
from flagmega.codegen.triton.candidates.quantized.block_scaled import _supports_iq4_xs_dp4a


class InterleavedProjectionCandidateProvider:
    op_names = frozenset({"nn.interleaved_projection"})

    def propose(self, node, context: TritonCandidateContext):
        candidates = tuple(
            context.configure_implementation(implementation)
            for implementation in context.implementations("interleaved_projection")
            if not implementation.parameters.get("iq4_xs_dp4a")
            or _supports_iq4_xs_dp4a(node, context, implementation.parameters)
        )
        if not candidates:
            return None
        return TritonCandidateProposal(
            candidates, context.choose_default("interleaved_projection", candidates, node=node)
        )
