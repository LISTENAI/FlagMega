# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM90 direct-bank down-projection task coverage."""

from flagmega.ir.distributed_inference import tensor_of
from flagmega.ir.execution_mesh import ExecutionMeshKind, effective_execution_mesh
from flagmega.ir.launch_recipe import TaskLaunchRecipe

from flagmega.codegen.triton.candidates.core import TritonCandidateProposal


def supports_routed_bank_down(implementation, encoding, routes, width, rows):
    contract = implementation.contract
    alignment = contract.get("k_alignment", 256)
    return (contract.get("weight_encoding") == encoding and contract.get("route_count", routes) == routes
            and width % alignment == 0 and rows % implementation.parameters["tile_n"] == 0)


class RoutedBankDownCandidateProvider:
    op_names = frozenset({"nn.routed_bank_down"})

    def propose(self, node, context):
        mesh = effective_execution_mesh(context.module, node)
        if (mesh is None or mesh.kind is not ExecutionMeshKind.DYNAMIC
                or context.target.codegen_architecture != "sm90" or "ptx" not in context.target.capability.features):
            return None
        activation = tensor_of(context.module.node_map[node.inputs[0]].type)
        routes, width = (dim.fixed_value for dim in activation.shape)
        rows = tensor_of(node.type).shape[1].fixed_value
        # Both the original and v4 schedules assign one task per output tile.
        # Extra v4 warps divide rows inside the CTA.
        candidates = tuple(
            context.configure_implementation(implementation, semantic_parameters={
                "task_mapping": TaskLaunchRecipe(rows, implementation.parameters["tile_n"], "ordinary").to_data(),
            })
            for implementation in context.implementations("routed_bank_down", weight_encoding=node.attrs["weight_encoding"])
            if supports_routed_bank_down(implementation, node.attrs["weight_encoding"], routes, width, rows)
        )
        if not candidates:
            return None
        default = context.choose_default("routed_bank_down", candidates, node=node, portable_fallback=candidates[0].id)
        return TritonCandidateProposal(candidates, default)
