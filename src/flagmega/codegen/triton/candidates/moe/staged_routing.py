# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from flagmega.codegen.triton.candidates.core import TritonCandidateProposal
from flagmega.codegen.triton.layout.single_owner import corex_g32_diagnostic, corex_staged_routing_recipe
from flagmega.errors import CodegenError
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, ExecutionMeshKind, effective_execution_mesh
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
from flagmega.ir.schemas.shape_bucket import BINDING_KEY, SPECULATIVE_VERIFY_ROLE
from flagmega.ir.schemas.states.speculative_verify import MAX_SMALL_T
from flagmega.ir.types.dim_expr import is_bounded_rows
from flagmega.ir.types.distributed_inference import tensor_of


class StagedRoutingCandidateProvider:
    op_names = frozenset({"nn.staged_routing", "nn.router_staged_topk"})

    def propose(self, node, context):
        if node.op == "nn.router_staged_topk":
            implementations = context.implementations("staged_routing", indexing="local", fused_projection=True)
            # An explicit opt-in can replay the original single-launch schedule.
            # New router invocations publish logits through the stream boundary.
            replay_legacy = context.module.metadata.get("router_topk_fusion") is True
            vector_cores = getattr(context.target.capability, "vector_core_num", 0)
            weights = tensor_of(context.module.node_map[node.inputs[1]].type)
            width, hidden = (dim.fixed_value for dim in weights.shape)
            candidates = tuple(context.configure_implementation(
                implementation, semantic_parameters=(
                    {"task_mapping": TaskLaunchRecipe(
                        int(implementation.parameters["elements_per_program"]),
                        int(implementation.parameters["router_tile_n"]), "ordinary").to_data()}
                    if replay_legacy else {"router_stream_ordered": True}))
                for implementation in implementations
                if (width, hidden) == (implementation.parameters["elements_per_program"],
                                       implementation.parameters["router_k"])
                and int(implementation.parameters["elements_per_program"])
                // int(implementation.parameters["router_tile_n"]) <= vector_cores)
            if not candidates:
                raise CodegenError("Fused router requires a complete single-wave Ascend vector launch.")
            return TritonCandidateProposal(candidates, candidates[0].id)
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
        verify_rows = (
            value_type.rank == 2 and is_bounded_rows(value_type.shape[0], max_rows=MAX_SMALL_T)
            and getattr(context.target, "codegen_architecture", None) == "sm120"
            and context.module.metadata.get(BINDING_KEY, {}).get("role") == SPECULATIVE_VERIFY_ROLE
        )
        if dynamic and value_type.rank == 2 and (not value_type.shape[0].is_fixed or verify_rows):
            mapping = {"task_mapping": TaskLaunchRecipe(value_type.shape[0], 1, "ordinary").to_data()}
            if verify_rows:
                mapping["verify_row_task"] = True
                if context.module.metadata.get("sm120_decode_tuning"):
                    mapping["reuse_unbiased_score"] = True
        elif (getattr(context.target, "codegen_platform", None) == "amd"
                and dynamic and not single_row and all(dim.is_fixed for dim in value_type.shape[:-1])):
            # A prefill chunk routes its token rows as independent tasks, two per CTA.
            from math import prod
            rows = prod(dim.fixed_value for dim in value_type.shape[:-1])
            mapping = {"task_mapping": TaskLaunchRecipe(rows, 2, "ordinary").to_data()}
        corex_mapping = {}
        if (
            not dynamic
            and corex_g32_diagnostic(context)
            and node.op == "nn.staged_routing"
            and node.metadata.get("kernel_program_kind") in (None, "ordinary")
            and mesh in (None, ExecutionMesh.fixed((1,)))
        ):
            bias_type = context.module.node_map[node.inputs[1]].type
            recipe = corex_staged_routing_recipe(source.type, bias_type, node.type, node.attrs)
            if recipe is not None:
                corex_mapping = {
                    "corex_staged_routing_tiles": True,
                    "task_mapping": recipe.to_data(),
                }
        implementations = context.implementations("staged_routing", indexing="local")
        softmax = single_row and node.attrs["scoring"] == "softmax" and node.attrs["k"] <= 8 and (
            context.module.node_map[node.inputs[1]].op == "builtin.none"
        )
        candidates = []
        for implementation in implementations:
            if implementation.contract.get("fused_projection"):
                continue
            tile = int(implementation.parameters["elements_per_program"])
            if implementation.contract.get("single_row_softmax") and not (softmax and tile == extent):
                continue
            if tile >= extent and (implementation.variant != "warp" or warp):
                semantic_parameters = (
                    corex_mapping if corex_mapping and implementation.variant == "local" else mapping
                )
                candidates.append(
                    context.configure_implementation(implementation, semantic_parameters=semantic_parameters)
                )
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
