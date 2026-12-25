# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Owner-local tensor indexing operations, independent of vector scheduling."""

from math import prod

from flagmega.abi.programs.prefill_projection import prefill_slice_recipe
from flagmega.codegen.triton.candidates.core import TritonCandidateProposal, propose_ragged
from flagmega.codegen.triton.families.fixed_tensor_tiles import uses_fixed_tensor_tiles
from flagmega.codegen.triton.layout.single_owner import (
    corex_complete_view,
    corex_g32_diagnostic,
    corex_slice_recipe,
    corex_token_rows,
)
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, ExecutionMeshKind, effective_execution_mesh
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
from flagmega.ir.types.axis import normalize_axis
from flagmega.ir.types.distributed_inference import tensor_of

# Transform families whose C++ body is one strided loop over result elements (tensor_transform).
TASK_LOOP_FAMILIES = frozenset({"slice", "pad", "concat", "broadcast_to"})
TASK_TILE = 4096


class TensorTransformCandidateProvider:
    op_names = frozenset({
        "tensors.pad", "tensors.slice", "tensors.slice_to_shape", "tensors.pack", "tensors.unpack", "tensors.concat",
        "tensors.broadcast_to", "tensors.gather"
    })

    def propose(self, node, context):
        family = "slice" if node.op in {"tensors.slice", "tensors.slice_to_shape"} else node.op.removeprefix("tensors.")
        if family == "gather":
            source, indices = (tensor_of(context.module.node_map[value].type) for value in node.inputs)
            if source.rank > 1 and indices.rank == 1:
                return propose_ragged(node, context, "gather_rows", indices.shape[0])
        implementations = context.implementations(family, indexing="local")
        if family == "concat":
            result_type = tensor_of(context.module.node_map[node.id].type)
            axis = normalize_axis(node.attrs["axis"], result_type.rank)
            extent = result_type.shape[axis].fixed_value
            if extent is not None:
                implementations = tuple(
                    implementation for implementation in implementations
                    if int(implementation.parameters["elements_per_program"]) <= extent
                )
            if not implementations:
                available = context.implementations(family, indexing="local")
                if not available:
                    return None
                implementations = (min(
                    available,
                    key=lambda implementation: int(implementation.parameters["elements_per_program"])), )
        fixed = {"fixed_tensor_tile": 1024} if family == "slice" and uses_fixed_tensor_tiles(node, context) else {}
        result = tensor_of(node.type)
        mesh = effective_execution_mesh(context.module, node)
        rows, *features = result.shape if result.rank else (None,)
        tiled = rows is not None and all(dim.is_fixed for dim in features) and mesh == ExecutionMesh.dynamic()
        scalar_elements = (rows * prod(dim.fixed_value for dim in features) * getattr(result.dtype, "lane_count", 1)
                           if tiled else None)
        ragged_tasks = tiled and not rows.is_fixed and family in {"slice", "concat", "broadcast_to"}
        is_amd = getattr(context.target, "codegen_platform", None) == "amd"
        if (is_amd and not ragged_tasks and mesh is not None and mesh.kind is ExecutionMeshKind.DYNAMIC
                and family in TASK_LOOP_FAMILIES and all(dim.is_fixed for dim in result.shape)):
            # A dynamic call walks its result's elements as independent linear tiles (one CTA each).
            # The template walks scalars: a packed vector element holds lane_count of them.
            elements = prod(dim.fixed_value for dim in result.shape) * getattr(result.dtype, "lane_count", 1)
            fixed = {**fixed, "task_mapping": TaskLaunchRecipe(elements, TASK_TILE, "ordinary").to_data()}
        fixed_tasks = (not is_amd and tiled and rows.is_fixed and scalar_elements.fixed_value >= 2048
                       and family in {"slice", "concat", "broadcast_to", "pad"})
        corex_work = _corex_tensor_work(family, node, context)
        corex_slice = (
            family == "slice"
            and not ragged_tasks
            and not fixed
            and corex_g32_diagnostic(context)
            and node.metadata.get("kernel_program_kind") in (None, "ordinary")
            and mesh in (None, ExecutionMesh.fixed((1,)))
        )
        source_type = context.module.node_map[node.inputs[0]].type if corex_slice and node.inputs else None
        candidates = []
        for implementation in implementations:
            tile = int(implementation.parameters["elements_per_program"])
            if corex_slice:
                recipe = corex_slice_recipe(node.op, source_type, node.type, tile)
                semantic_parameters = (
                    {"corex_tensor_tiles": True, "task_mapping": recipe.to_data()}
                    if recipe is not None
                    else fixed
                )
            elif corex_work is not None:
                semantic_parameters = {
                    "corex_tensor_tiles": True,
                    "task_mapping": TaskLaunchRecipe(corex_work, tile, "ordinary").to_data(),
                }
            elif fixed_tasks or ragged_tasks:
                task_tile = 512 if fixed_tasks else tile
                recipe = TaskLaunchRecipe(scalar_elements, task_tile, "ordinary").to_data()
                if node.op == "tensors.slice" and getattr(context.target, "codegen_architecture", None) == "sm120":
                    tuned = prefill_slice_recipe(recipe)
                    if tuned is not None:
                        recipe = tuned.to_data()
                semantic_parameters = {"task_mapping": recipe}
            else:
                semantic_parameters = fixed
            candidates.append(
                context.configure_implementation(implementation, semantic_parameters=semantic_parameters)
            )
        if not candidates:
            return None
        candidates = tuple(sorted(candidates, key=lambda candidate: int(candidate.parameters["elements_per_program"])))
        return TritonCandidateProposal(
            candidates, context.choose_default(family, candidates, node=node,
                                                 portable_fallback=candidates[0].id
                                                 if family == "concat" else f"tir.{family}.local"))


def _corex_tensor_work(family, node, context):
    if (family not in {"broadcast_to", "concat"} or not corex_g32_diagnostic(context)
            or not corex_complete_view(node.type)):
        return None
    result = tensor_of(node.type)
    if (not result.rank or not corex_token_rows(result.shape[0])
            or not all(dim.is_fixed for dim in result.shape[1:])):
        return None
    rows = result.shape[0]
    lanes = getattr(result.dtype, "lane_count", 1)
    width = prod(dim.fixed_value for dim in result.shape[1:]) * lanes
    if family == "broadcast_to":
        if width == 8192 or (not rows.is_fixed and width in {4, 256, 2048}):
            return rows * width
        return None
    if (result.rank != 2 or width != 8192 or len(node.inputs) != 4
            or normalize_axis(node.attrs["axis"], result.rank) != 1):
        return None
    inputs = tuple(context.module.node_map[value].type for value in node.inputs)
    if all(corex_complete_view(value) and value == inputs[0] for value in inputs):
        # Each program copies the same tile from all four equal-width segments.
        return rows * (width // len(inputs))
    return None
