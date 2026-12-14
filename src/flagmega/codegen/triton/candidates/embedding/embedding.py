# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations
from flagmega.ir import Node
from flagmega.codegen.triton.candidates.core import TritonCandidateContext, TritonCandidateProposal
from flagmega.codegen.triton.candidates.core import _default_proposal


class EmbeddingCandidateProvider:
    op_names = frozenset({"nn.embedding"})

    def propose(self, node: Node, context: TritonCandidateContext) -> TritonCandidateProposal | None:
        candidates = tuple(
            context.configure_implementation(implementation)
            for implementation in context.implementations("embedding", mode="decode")
        )
        return _default_proposal(context, node, "embedding", candidates)
