# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations
from flagmega.ir.distributed_inference import tensor_of
from flagmega.codegen.triton.candidates.core import _default_proposal


class HcPreCandidateProvider:
    op_names = frozenset({"nn.hc_pre_norm", "nn.hc_pre_down_gate", "nn.hc_pre_collapse"})

    def propose(self, node, context):
        from flagmega.ir.execution_mesh import ExecutionMesh, effective_execution_mesh
        from flagmega.ir.launch_recipe import TaskLaunchRecipe

        tokens = None
        if (node.op != "nn.hc_pre_down_gate"
                and effective_execution_mesh(context.module, node) == ExecutionMesh.dynamic()):
            streams = tensor_of(context.module.node_map[node.inputs[0]].type)
            rows, packed = streams.shape
            tokens = rows.fixed_value if rows.is_fixed else context.module.metadata.get("tokens_per_call")
            count = int(node.attrs["hc_count"])
            width = packed.fixed_value // count

        candidates = []
        for impl in context.implementations(node.op.removeprefix("nn.")):
            semantic = {}
            if type(tokens) is int and tokens > 0:
                tile = int(impl.parameters["elements_per_program"])
                tasks_per_token = count if node.op == "nn.hc_pre_norm" else (width + tile - 1) // tile
                recipe = TaskLaunchRecipe(tokens * tasks_per_token, 1, "ordinary")
                semantic["task_mapping"] = recipe.to_data()
            candidates.append(context.configure_implementation(impl, semantic_parameters=semantic))
        return _default_proposal(context, node, node.op.removeprefix("nn."), tuple(candidates))


class HyperInjectCandidateProvider:
    op_names = frozenset({"nn.hyper_inject"})

    def propose(self, node, context):
        candidates = tuple(context.configure_implementation(impl) for impl in context.implementations("hyper_inject"))
        return _default_proposal(context, node, "hyper_inject", candidates)
