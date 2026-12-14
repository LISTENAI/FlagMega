# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from flagmega.ir.execution_mesh import effective_execution_mesh
from flagmega.codegen.triton.candidates.core import TritonCandidateProposal


class GatedResidualInjectCandidateProvider:
    op_names = frozenset({"nn.gated_residual_inject"})

    def propose(self, node, context):
        mesh = effective_execution_mesh(context.module, node)
        if mesh is None or mesh.fixed_size != 1 or mesh.mapping != "row_major":
            return None
        candidates = tuple(context.configure_implementation(impl)
                           for impl in context.implementations("gated_residual_inject"))
        if not candidates:
            return None
        default = context.choose_default("gated_residual_inject", candidates, node=node, portable_fallback=candidates[0].id)
        return TritonCandidateProposal(candidates, default)
