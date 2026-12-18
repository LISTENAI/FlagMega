# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Expose the selected-expert GateUp/Down handoff, as in nncase."""

from flagmega.ir.ops.nn.moe.sparse_experts import SparseExperts
from flagmega.pattern_match import F, wildcard
from flagmega.rules import RewriteResult, RewriteRule
from flagmega.rules.neutral.helpers.utility import decomposition_metadata


def decompose_sparse_experts_rule() -> RewriteRule:
    pattern = F.nn.is_sparse_experts(
        **{
            parameter.name: wildcard(parameter.name, type_pattern=parameter.type_pattern)
            for parameter in SparseExperts.input_parameters
        },
        call_name="call",
    )

    def rewrite(result, module):
        source = result["call"]
        operands = tuple(result[parameter.name] for parameter in SparseExperts.input_parameters)
        dispatch, gate, down, combine = SparseExperts.stage_calls(
            operands,
            source.attrs,
            name=source.id,
            metadata=decomposition_metadata(source, "DecomposeSparseExperts"),
        )
        return RewriteResult(combine, (dispatch, gate, down))

    return RewriteRule("DecomposeSparseExperts", pattern, rewrite)


__all__ = ["decompose_sparse_experts_rule"]
