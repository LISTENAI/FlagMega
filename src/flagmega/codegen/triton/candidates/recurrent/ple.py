# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent prefill tasks for PLE convolution and gates."""

from flagmega.codegen.triton.candidates.attention.attention_primitives import (
    AttentionPrimitiveSemanticTIRCandidateProvider,
)
from flagmega.codegen.triton.candidates.core import _proposal
from flagmega.codegen.triton.implementation import TritonImplementation
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
from flagmega.ir.types.distributed_inference import tensor_of


def ple_prefill_implementations(architecture):
    return tuple(
        TritonImplementation(
            f"tir.{family}.prefill", family, "prefill", parameters,
            {"mode": "prefill", "architecture": architecture},
            facts={"required_codegen_backend": "triton", "internal_grid_barriers": 0},
        )
        for family, parameters in (
            ("ple_short_conv", {"channel_tile": 256, "compute_num_warps": 4}),
            ("ple_gate", {"elements_per_program": 128, "compute_num_warps": 4}),
            ("ple_grouped_gate", {"tile_d": 32, "compute_num_warps": 4}),
            ("ple_gated_norm", {"tile_d": 32, "compute_num_warps": 4}),
        )
    )


SM120_PLE_PREFILL = ple_prefill_implementations("sm120")


class PlePrefillCandidateProvider(AttentionPrimitiveSemanticTIRCandidateProvider):
    op_names = frozenset(f"nn.{impl.family}" for impl in SM120_PLE_PREFILL)

    def propose(self, node, context):
        family = node.op.removeprefix("nn.")
        rows, width, *_ = tensor_of(context.module.node_map[node.inputs[0]].type).shape
        if rows.minimum is not None and rows.minimum >= 2 and rows.maximum is not None:
            for implementation in context.implementations(family, mode="prefill"):
                if family == "ple_short_conv":
                    history = tensor_of(context.module.node_map[node.inputs[1]].type).shape[0]
                    tile = implementation.parameters["channel_tile"]
                    work = (rows + history) * ((width.fixed_value + tile - 1) // tile)
                else:
                    work = rows * width
                    tile = implementation.parameters.get("elements_per_program", 1)
                recipe = TaskLaunchRecipe(work, tile if family == "ple_gate" else 1, "ordinary")
                return _proposal((context.configure_implementation(
                    implementation, semantic_parameters={"task_mapping": recipe.to_data()},
                ),))
        return super().propose(node, context)
