# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from flagmega.codegen.triton.candidates.core import TritonCandidateProposal
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, effective_execution_mesh
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
from flagmega.ir.types.dim_expr import dim_upper_bound
from flagmega.ir.types.distributed_inference import tensor_of


class GatedResidualInjectCandidateProvider:
    op_names = frozenset({"nn.gated_residual_inject"})

    def propose(self, node, context):
        mesh = effective_execution_mesh(context.module, node)
        if node.attrs["gate_reduction"] == "precomputed":
            tokens = tensor_of(node.type).shape[0]
            if mesh not in (ExecutionMesh.fixed((1,)), ExecutionMesh.dynamic()) or dim_upper_bound(tokens) is None:
                return None
            width = tensor_of(context.module.node_map[node.inputs[3]].type).shape[1].fixed_value
            candidates = []
            for impl in context.implementations("gated_residual_inject", precomputed=True):
                tiles = -(-width // impl.parameters["block_w"])
                if mesh.fixed_size == 1:
                    schedule = {"inject_ctas": tiles}
                else:
                    schedule = {"task_mapping": TaskLaunchRecipe(tokens * tiles, 1, "ordinary").to_data()}
                candidates.append(context.configure_implementation(
                    impl, semantic_parameters={**schedule, "precomputed": True},
                ))
            return TritonCandidateProposal(tuple(candidates), candidates[0].id) if candidates else None
        if mesh is None or mesh.fixed_size != 1 or mesh.mapping != "row_major":
            return None
        planar = node.attrs.get("down_activation_quantization") is not None
        candidates = tuple(
            context.configure_implementation(impl)
            for impl in context.implementations("gated_residual_inject")
            if not impl.contract.get("precomputed") and impl.parameters.get("planar_q4_0", False) == planar
        )
        if not candidates:
            return None
        default = context.choose_default(
            "gated_residual_inject", candidates, node=node, portable_fallback=candidates[0].id
        )
        return TritonCandidateProposal(candidates, default)
