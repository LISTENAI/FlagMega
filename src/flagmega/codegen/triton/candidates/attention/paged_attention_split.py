# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Target-neutral semantic TIR for explicit split paged attention."""

from __future__ import annotations

from flagmega.codegen.triton.candidates.core import TritonCandidateContext, TritonCandidateProposal
from flagmega.ir import Candidate, Node
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, effective_execution_mesh


class PagedAttentionSplitSemanticTIRCandidateProvider:
    """Preserve partial/combine semantics until target implementation choice."""

    op_names = frozenset({
        "ftt.paged_attention_partial",
        "ftt.paged_attention_combine",
        "ftt.paged_attention_gated_combine"})

    def propose(
        self,
        node: Node,
        context: TritonCandidateContext | None,
    ) -> TritonCandidateProposal | None:
        if node.op not in self.op_names:
            return None
        candidate = Candidate(f"semantic.{node.op}", {}, {})
        return TritonCandidateProposal(
            (candidate,), candidate.id, selection_kind="semantic_tir"
        )


class OrdinaryPagedAttentionCandidateProvider:
    op_names = frozenset({"ftt.paged_attention_split"})

    def propose(self, node, context):
        if (context is None or node.metadata.get("kernel_program_kind") != "ordinary"
                or node.attrs.get("probability_rounding") != "none"
                or effective_execution_mesh(context.module, node) != ExecutionMesh.fixed((1,))):
            return None
        impls = context.implementations("paged_attention_split", mode="decode", single_owner_ordinary=True)
        candidates = tuple(context.configure_implementation(impl) for impl in impls)
        if not candidates:
            return None
        default = context.choose_default("paged_attention_split", candidates, node=node,
                                         portable_fallback=candidates[0].id)
        return TritonCandidateProposal(candidates, default)


__all__ = ["PagedAttentionSplitSemanticTIRCandidateProvider"]
