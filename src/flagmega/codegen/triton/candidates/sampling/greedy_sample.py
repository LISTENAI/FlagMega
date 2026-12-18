# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from flagmega.codegen.triton.candidates.core import TritonCandidateContext, TritonCandidateProposal, _proposal
from flagmega.ir import Node
from flagmega.ir.types.distributed_inference import tensor_of


class GreedySampleCandidateProvider:
    op_names = frozenset({"nn.greedy_sample"})

    def propose(self, node: Node, context: TritonCandidateContext) -> TritonCandidateProposal | None:
        from flagmega.codegen.triton.renderers.sampling.platforms.nvidia.sm120 import (
            greedy_sample as greedy_sample_sm120,
        )
        from flagmega.ir.schemas.execution_mesh import effective_execution_mesh

        mesh = effective_execution_mesh(context.module, node)
        local = mesh is not None and mesh.fixed_size == 1 and mesh.mapping == "row_major"
        implementations = context.implementations("greedy_sample", tie_break="lowest_index")
        single_owner = tuple(impl for impl in implementations if impl.contract.get("single_owner"))
        implementations = single_owner if local and single_owner else tuple(
            impl for impl in implementations if not impl.contract.get("single_owner")
        )
        logits = tensor_of(context.module.node_map[node.inputs[0]].type)
        candidates = []
        for implementation in implementations:
            if implementation.variant == greedy_sample_sm120.VARIANT and not greedy_sample_sm120.applicable(
                node, context
            ):
                continue
            parameters = {"tie_break": "lowest_index"}
            if implementation.contract.get("ascend_two_phase"):
                machine = context.target.machine
                cores = getattr(machine.capability, "vector_core_num", None) or machine.topology.sm_count
                if (not all(dim.is_fixed and dim.fixed_value > 0 for dim in logits.shape)
                        or logits.shape[-1].fixed_value <= implementation.parameters["vocab_tile"]
                        or cores <= 1):
                    continue
                parameters["ascend_greedy_cores"] = cores
            candidates.append(context.configure_implementation(implementation, semantic_parameters=parameters))
        if not candidates:
            return None
        options = tuple(candidates)
        return _proposal(options, context.choose_default("greedy_sample", options, node=node))
