# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from flagmega.errors import CodegenError
from flagmega.ir.distributed_inference import tensor_of
from flagmega.ir.execution_mesh import ExecutionMeshKind, effective_execution_mesh
from flagmega.ir.launch_recipe import TaskLaunchRecipe
from flagmega.codegen.triton.candidates.core import TritonCandidateProposal


class StagedRoutingCandidateProvider:
    op_names = frozenset({"nn.staged_routing"})

    def propose(self, node, context):
        if node.attrs.get("arithmetic", "standard") in {"tanh_scaled_reciprocal", "exp_grouped_reciprocal"}:
            capability = getattr(getattr(context.target, "machine", None), "capability", None)
            if (getattr(context.target, "codegen_platform", None) != "nvidia"
                    or getattr(capability, "warp_size", None) != 32):
                raise CodegenError("StagedRouting arithmetic requires the CUDA 32-lane numerical contract.")
        source = context.module.node_map[node.inputs[0]]
        value_type = tensor_of(source.type)
        extent = value_type.shape[-1].fixed_value
        mesh = effective_execution_mesh(context.module, node)
        dynamic = mesh is not None and mesh.kind is ExecutionMeshKind.DYNAMIC
        single_row = all(dim.is_fixed and dim.fixed_value == 1 for dim in value_type.shape[:-1])
        warp = dynamic and single_row and node.attrs.get("arithmetic", "standard") == "standard"
        mapping = {"task_mapping": TaskLaunchRecipe(1, 1, "ordinary").to_data()} if dynamic and single_row else {}
        implementations = context.implementations("staged_routing", indexing="local")
        candidates = []
        for implementation in implementations:
            tile = int(implementation.parameters["elements_per_program"])
            if tile >= extent and (implementation.variant != "warp" or warp):
                candidates.append(context.configure_implementation(implementation, semantic_parameters=mapping))
        if not candidates:
            available = tuple(int(implementation.parameters["elements_per_program"])
                             for implementation in implementations)
            raise CodegenError(
                "StagedRouting has no complete local tile for router extent "
                f"{extent}; available single-tile extents are {available}."
            )
        candidates.sort(key=lambda candidate: int(candidate.parameters["elements_per_program"]))
        return TritonCandidateProposal(
            candidates, context.choose_default("staged_routing", candidates, node=node,
                                               portable_fallback=candidates[0].id))
