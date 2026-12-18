# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Scoped SM90 candidates for explicit two-program GU semantics."""
from flagmega.codegen.triton.candidates.core import TritonCandidateProposal
from flagmega.dialects.ftt.ops.split_k_dense_glu import SplitKDenseGluEpilogue, SplitKDenseGluProjection


class SplitKDenseGluCandidateProvider:
    op_names = frozenset((SplitKDenseGluProjection.op_name, SplitKDenseGluEpilogue.op_name))

    def propose(self, node, context):
        if (getattr(context.target, 'codegen_platform', None) != 'nvidia'
                or getattr(context.target, 'codegen_architecture', None) != 'sm90'):
            return None
        family = 'split_k_dense_glu'
        variant = 'projection' if node.op == SplitKDenseGluProjection.op_name else 'epilogue'
        source, *weights = (context.module.node_map[name].type for name in node.inputs)
        variants = tuple(
            context.configure_implementation(value)
            for value in context.implementations(family)
            if value.variant == variant and value.supports_projection_dtypes(source, weights, (node.type,))
        )
        if not variants:
            return None
        return TritonCandidateProposal(variants, context.choose_default(family, variants, node=node))


__all__ = ['SplitKDenseGluCandidateProvider']
