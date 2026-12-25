# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Owner-local tensor indexing operations, independent of vector scheduling."""

from math import prod

from flagmega.codegen.triton.candidates.core import TritonCandidateProposal, propose_ragged
from flagmega.codegen.triton.families.fixed_tensor_tiles import uses_fixed_tensor_tiles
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
        dynamic = (family in {"slice", "concat", "broadcast_to"} and result.rank
                   and not result.shape[0].is_fixed and all(dim.is_fixed for dim in result.shape[1:])
                   and mesh == ExecutionMesh.dynamic())
        if (getattr(context.target, "codegen_platform", None) == "amd"
                and not dynamic and mesh is not None and mesh.kind is ExecutionMeshKind.DYNAMIC
                and family in TASK_LOOP_FAMILIES and all(dim.is_fixed for dim in result.shape)):
            # A dynamic call walks its result's elements as independent linear tiles (one CTA each).
            # The template walks scalars: a packed vector element holds lane_count of them.
            elements = prod(dim.fixed_value for dim in result.shape) * getattr(result.dtype, "lane_count", 1)
            fixed = {**fixed, "task_mapping": TaskLaunchRecipe(elements, TASK_TILE, "ordinary").to_data()}
        scalar_elements = (result.shape[0] * prod(dim.fixed_value for dim in result.shape[1:])
                           * getattr(result.dtype, "lane_count", 1)) if dynamic else None
        candidates = tuple(context.configure_implementation(
            implementation, semantic_parameters=(
                {"task_mapping": TaskLaunchRecipe(
                    scalar_elements, int(implementation.parameters["elements_per_program"]), "ordinary"
                ).to_data()} if dynamic else fixed
            ),
        ) for implementation in implementations)
        if not candidates:
            return None
        candidates = tuple(sorted(candidates, key=lambda candidate: int(candidate.parameters["elements_per_program"])))
        return TritonCandidateProposal(
            candidates, context.choose_default(family, candidates, node=node,
                                                 portable_fallback=candidates[0].id
                                                 if family == "concat" else f"tir.{family}.local"))
