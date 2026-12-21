# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120 candidates for ordered decode and batched router projections."""

from flagmega.codegen.triton.candidates.core import TritonCandidateProposal
from flagmega.codegen.triton.implementation import TritonImplementation
from flagmega.errors import CodegenError
from flagmega.ir.ops.nn.moe.fp32_router_logits import Fp32RouterLogits
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
from flagmega.ir.types.dim_expr import ceil_div
from flagmega.ir.types.distributed_inference import tensor_of

FAMILY = "fp32_router_logits"
SM120_IMPLEMENTATION = TritonImplementation(
    "tir.fp32_router_logits.row_k256_v1",
    FAMILY,
    "row_k256_v1",
    {"tile_n": 1, "num_warps": 4, "enable_fp_fusion": False},
    {"architecture": "sm120"},
    requires=("ptx",),
    facts={"required_codegen_backend": "triton", "internal_grid_barriers": 0},
)


SM120_MMA = TritonImplementation(
    "tir.fp32_router_logits.sm120_mma", FAMILY, "mma",
    {"tile_m": 16, "tile_n": 64, "tile_k": 64, "num_warps": 4},
    {"architecture": "sm120"},
    facts={"required_codegen_backend": "triton", "internal_grid_barriers": 0},
)


class Fp32RouterLogitsCandidateProvider:
    op_names = frozenset({Fp32RouterLogits.op_name})

    def propose(self, node, context):
        matches = context.implementations(FAMILY, architecture="sm120")
        rows, hidden_axis = tensor_of(context.module.node_map[node.inputs[0]].type).shape
        variant = "row_k256_v1" if rows.value == 1 else "mma"
        matches = tuple(implementation for implementation in matches if implementation.variant == variant)
        if len(matches) != 1:
            raise CodegenError("FP32 router logits require one SM120 native implementation.")
        if variant == "mma":
            implementation, = matches
            params = implementation.parameters
            width = tensor_of(node.type).shape[1].fixed_value
            tasks = (rows * width if width < 16 else
                     ceil_div(rows, params["tile_m"]) * ((width + params["tile_n"] - 1) // params["tile_n"]))
            recipe = TaskLaunchRecipe(tasks, 1, "ordinary")
            candidate = context.configure_implementation(
                implementation, semantic_parameters={"task_mapping": recipe.to_data()},
            )
            return TritonCandidateProposal((candidate,), candidate.id)
        hidden = hidden_axis.fixed_value
        if hidden < 2 or hidden % 2:
            return None
        tile = next((tile for tile in (256, 128, 64, 32) if hidden % tile == 0), 32)
        candidate = context.configure_implementation(matches[0], semantic_parameters={"tile_k": tile})
        return TritonCandidateProposal((candidate,), candidate.id)
