# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from math import ceil

from flagmega.codegen.triton.candidates.core import TritonCandidateProposal
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, effective_execution_mesh
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
from flagmega.ir.types.dim_expr import dim_upper_bound
from flagmega.ir.types.distributed_inference import tensor_of


class SwigluBlockScaledMatMulCandidateProvider:
    op_names = frozenset({"nn.swiglu_block_scaled_matmul"})

    def propose(self, node, context):
        if effective_execution_mesh(context.module, node) != ExecutionMesh.dynamic():
            return None
        family = "swiglu_block_scaled_matmul"
        tokens, width = tensor_of(node.type).shape
        n = width.fixed_value
        if dim_upper_bound(tokens) is None:
            return None
        candidates = []
        encoding = node.attrs["weight_encoding"]
        for impl in context.implementations(family):
            if (encoding != impl.contract.get("weight_encoding", "IQ4_XS")
                    or not set(impl.requires) <= context.target.capability.features):
                continue
            geometry = {}
            if impl.parameters.get("planar_q4_0"):
                cores = impl.parameters["vector_cores"]
                k = tensor_of(context.module.node_map[node.inputs[0]].type).shape[1].fixed_value
                tile = 64
                sibling_tiles = 2 * (n // tile)
                splits = cores // max(1, sibling_tiles)
                # Each split needs at least one Q4_0 block to fill the planned wave.
                if n % tile == 0 and sibling_tiles and k % 32 == 0 and 1 < splits <= k // 32:
                    geometry = {"planar_q4_0_layout": "tiled_transposed_f16_codes",
                                "planar_q4_0_tile_n": tile, "swiglu_splits": splits}
                    work = n
                else:
                    tasks = min(n, cores)
                    tile = ceil(n / tasks)
                    work = tasks * tile
            else:
                tile = impl.parameters["tile_n"]
                if n % tile:
                    continue
                work = tokens * n
            candidates.append(context.configure_implementation(impl, semantic_parameters={
                **geometry,
                "task_mapping": TaskLaunchRecipe(work, tile, "ordinary").to_data(),
            }))
        if not candidates:
            return None
        candidates = tuple(candidates)
        default = context.choose_default(family, candidates, node=node, portable_fallback=candidates[0].id)
        return TritonCandidateProposal(candidates, default)
