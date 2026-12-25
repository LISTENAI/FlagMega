# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from flagmega.codegen.triton.candidates.core import (
    TritonCandidateContext,
    TritonCandidateProposal,
    _proposal,
)
from flagmega.ir import Node


class PleCandidateProvider:
    op_names = frozenset({
        "nn.ple_convolution",
    })

    def propose(self, node: Node, context: TritonCandidateContext) -> TritonCandidateProposal | None:
        candidates = tuple(
            context.configure_implementation(implementation)
            for implementation in context.implementations("ple_convolution")
        )
        if not candidates:
            return None
        return _proposal(candidates, context.choose_default("ple_convolution", candidates, node=node))