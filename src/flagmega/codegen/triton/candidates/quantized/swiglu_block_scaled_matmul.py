# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from flagmega.ir.distributed_inference import tensor_of
from flagmega.ir.execution_mesh import ExecutionMesh, effective_execution_mesh
from flagmega.ir.launch_recipe import TaskLaunchRecipe
from flagmega.codegen.triton.candidates.core import TritonCandidateProposal


class SwigluBlockScaledMatMulCandidateProvider:
    op_names = frozenset({"nn.swiglu_block_scaled_matmul"})

    def propose(self, node, context):
        if effective_execution_mesh(context.module, node) != ExecutionMesh.dynamic():
            return None
        family = "swiglu_block_scaled_matmul"
        n = tensor_of(node.type).shape[1].fixed_value
        candidates = tuple(
            context.configure_implementation(impl, semantic_parameters={
                "task_mapping": TaskLaunchRecipe(n, impl.parameters["tile_n"], "ordinary").to_data(),
            })
            for impl in context.implementations(family)
            if n % impl.parameters["tile_n"] == 0
            and set(impl.requires) <= context.target.capability.features
        )
        if not candidates:
            return None
        default = context.choose_default(family, candidates, node=node, portable_fallback=candidates[0].id)
        return TritonCandidateProposal(candidates, default)
