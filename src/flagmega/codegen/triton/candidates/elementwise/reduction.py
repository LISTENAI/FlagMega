# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Owner-local reductions with explicit semantic axes and tiled storage access."""

from flagmega.codegen.triton.candidates.core import TritonCandidateProposal, _proposal
from flagmega.codegen.triton.layout.single_owner import corex_g32_diagnostic
from flagmega.codegen.triton.renderers.elementwise.reduce_sum import corex_hc_recipe
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, effective_execution_mesh
from flagmega.ir.schemas.states.speculative_verify import verify_reduction_rows


class ReductionCandidateProvider:
    op_names = frozenset({"nn.softmax", "math.reduce_sum", "tensors.top_k", "nn.l2_normalization"})

    def propose(self, node, context):
        family = node.op.split(".", 1)[1]
        if (
            family == "reduce_sum"
            and corex_g32_diagnostic(context)
            and node.metadata.get("kernel_program_kind") in (None, "ordinary")
            and effective_execution_mesh(context.module, node) in (None, ExecutionMesh.fixed((1,)))
        ):
            source = context.module.node_map[node.inputs[0]].type
            recipe = corex_hc_recipe(source, node.type, node.attrs)
            if recipe is not None:
                impl = context.implementation_model.implementation("tir.reduce_sum.local")
                return _proposal((context.configure_implementation(
                    impl, semantic_parameters={"corex_hc_tiles": True, "task_mapping": recipe.to_data()},
                ),))
        amd_semantic = {}
        from flagmega.ir.schemas.execution_mesh import ExecutionMeshKind
        mesh = effective_execution_mesh(context.module, node)
        if (getattr(context.target, "codegen_platform", None) == "amd"
                and family == "reduce_sum" and mesh is not None and mesh.kind is ExecutionMeshKind.DYNAMIC):
            # A dynamic reduction walks its output rows as independent tiles; a warp reduces a row.
            from math import prod

            from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
            from flagmega.ir.types.distributed_inference import tensor_of
            out_tensor = tensor_of(node.type)
            in_tensor = tensor_of(context.module.node_map[node.inputs[0]].type)
            if all(dim.is_fixed for dim in out_tensor.shape) and all(dim.is_fixed for dim in in_tensor.shape):
                def scalars(value):
                    # The template walks scalars: a packed vector element holds lane_count of them.
                    return prod(dim.fixed_value for dim in value.shape) * getattr(value.dtype, "lane_count", 1)
                rows = scalars(out_tensor)
                extent = scalars(in_tensor) // rows
                amd_semantic = {
                    "task_mapping": TaskLaunchRecipe(rows, 8 if extent >= 256 else 256, "ordinary").to_data(),
                }
        semantic = amd_semantic or (verify_row_task_mapping(node, context) if family == "reduce_sum" else {})
        candidates = tuple(
            context.configure_implementation(implementation, semantic_parameters=semantic)
            for implementation in context.implementations(family, indexing="local")
            if not amd_semantic or implementation.variant == "local")
        if not candidates:
            return None
        return TritonCandidateProposal(
            candidates, context.choose_default(family, candidates, node=node, portable_fallback=f"tir.{family}.local"))


def verify_row_task_mapping(node, context):
    from flagmega.ir.schemas.execution_mesh import ExecutionMesh, effective_execution_mesh
    from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
    from flagmega.ir.schemas.shape_bucket import BINDING_KEY, SPECULATIVE_VERIFY_ROLE

    if (getattr(context.target, "codegen_architecture", None) != "sm120"
            or context.module.metadata.get(BINDING_KEY, {}).get("role") != SPECULATIVE_VERIFY_ROLE
            or effective_execution_mesh(context.module, node) != ExecutionMesh.dynamic()):
        return {}
    rows = verify_reduction_rows(node, context.module.node_map[node.inputs[0]].type)
    if rows is None:
        return {}
    return {"verify_row_tasks": True, "task_mapping": TaskLaunchRecipe(rows, 1, "ordinary").to_data()}
