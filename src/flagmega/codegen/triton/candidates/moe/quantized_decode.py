# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from flagmega.codegen.triton.candidates.core import (
    TritonCandidateContext,
    TritonCandidateProposal,
    _proposal,
)
from flagmega.ir import Node


class QuantizedMoeDecodeCandidateProvider:
    op_names = frozenset({"nn.quantized_moe_decode", "nn.quantized_moe_shared_decode",
                          "nn.quantized_moe_packed_shared_decode"})

    def propose(self, node: Node, context: TritonCandidateContext) -> TritonCandidateProposal | None:
        # The fused expert walk is defined by the FTT quantized dot
        # primitives, so only the C++ backend owns a template for it.
        if context.codegen_backend != "cpp":
            return None
        candidates = tuple(
            context.configure_implementation(implementation)
            for implementation in context.implementations(
                "quantized_moe_decode", mode="decode"
            )
        )
        if not candidates:
            return None
        return _proposal(candidates, context.choose_default("quantized_moe_decode", candidates, node=node))