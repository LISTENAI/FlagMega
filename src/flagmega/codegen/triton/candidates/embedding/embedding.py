# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations
from flagmega.ir import Node
from flagmega.codegen.triton.candidates.core import TritonCandidateContext, TritonCandidateProposal
from flagmega.codegen.triton.candidates.core import _default_proposal


class EmbeddingCandidateProvider:
    op_names = frozenset({"nn.embedding"})

    def propose(self, node: Node, context: TritonCandidateContext) -> TritonCandidateProposal | None:
        implementations = context.implementations("embedding", mode="decode")
        wide = next((value for value in implementations if value.id == "tir.embedding.decode_sm90_pdl"), None)
        if wide is not None and context.module.metadata.get("sm90_pdl_ordinary_decode") is True:
            implementations = (wide,)
        else:
            implementations = tuple(value for value in implementations if value is not wide)
        candidates = tuple(
            context.configure_implementation(implementation)
            for implementation in implementations
        )
        return _default_proposal(context, node, "embedding", candidates)
