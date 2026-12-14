# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations
from flagmega.ir import Node
from flagmega.codegen.triton.candidates.core import TritonCandidateContext, TritonCandidateProposal
from flagmega.codegen.triton.candidates.core import _proposal


class GreedySampleCandidateProvider:
    op_names = frozenset({"nn.greedy_sample"})

    def propose(self, node: Node, context: TritonCandidateContext) -> TritonCandidateProposal | None:
        from flagmega.codegen.triton.renderers.sampling import greedy_sample_sm120
        from flagmega.ir.execution_mesh import effective_execution_mesh

        mesh = effective_execution_mesh(context.module, node)
        local = mesh is not None and mesh.fixed_size == 1 and mesh.mapping == "row_major"
        implementations = context.implementations("greedy_sample", tie_break="lowest_index")
        single_owner = tuple(impl for impl in implementations if impl.contract.get("single_owner"))
        implementations = single_owner if local and single_owner else tuple(
            impl for impl in implementations if not impl.contract.get("single_owner")
        )
        candidates = tuple(
            context.configure_implementation(
                implementation,
                semantic_parameters={"tie_break": "lowest_index"},
            )
            for implementation in implementations
            if implementation.variant != greedy_sample_sm120.VARIANT or greedy_sample_sm120.applicable(node, context)
        )
        if not candidates:
            return None
        return _proposal(
            candidates, context.choose_default("greedy_sample", candidates, node=node)
        )
