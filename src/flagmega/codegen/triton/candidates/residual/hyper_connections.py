# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from flagmega.codegen.triton.candidates.core import _default_proposal, _proposal
from flagmega.codegen.triton.renderers.residual.hyper_inject import ascend_hyper_inject_tiles
from flagmega.ir.types.distributed_inference import tensor_of


class HcPreCandidateProvider:
    _cofused = {
        "nn.hc_norm_down_gate": ("hc_pre_norm", "norm_down_gate"),
        "nn.hc_up_collapse": ("hc_pre_collapse", "up_collapse"),
    }
    op_names = frozenset({"nn.hc_pre_norm", "nn.hc_pre_down_gate", "nn.hc_pre_collapse", *_cofused})

    def propose(self, node, context):
        from flagmega.ir.schemas.execution_mesh import ExecutionMesh, effective_execution_mesh
        from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe

        if node.op in self._cofused:
            family, variant = self._cofused[node.op]
            cores = getattr(context.target.capability, "vector_core_num", 0)
            if cores != 48 or effective_execution_mesh(context.module, node) != ExecutionMesh.dynamic():
                return None
            recipe = TaskLaunchRecipe(cores, 1, "ordinary")
            candidates = tuple(
                context.configure_implementation(impl, semantic_parameters={"task_mapping": recipe.to_data()})
                for impl in context.implementations(family)
                if impl.variant == variant
            )
            return _proposal(candidates) if candidates else None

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
            if impl.variant in ("norm_down_gate", "up_collapse"):
                continue
            semantic = {}
            if type(tokens) is int and tokens > 0:
                tile = int(impl.parameters["elements_per_program"])
                tasks_per_token = count if node.op == "nn.hc_pre_norm" else (width + tile - 1) // tile
                tasks = tokens * tasks_per_token
                if impl.contract.get("cap_vector_tasks"):
                    # AIVs own disjoint hidden tiles and can stride over extra rows.
                    tasks = min(tasks, context.target.capability.vector_core_num)
                recipe = TaskLaunchRecipe(tasks, 1, "ordinary")
                semantic["task_mapping"] = recipe.to_data()
            elif impl.contract.get("cap_vector_tasks"):
                continue
            candidates.append(context.configure_implementation(impl, semantic_parameters=semantic))
        return _default_proposal(context, node, node.op.removeprefix("nn."), tuple(candidates))


class HyperInjectCandidateProvider:
    op_names = frozenset({"nn.hyper_inject"})

    def propose(self, node, context):
        from flagmega.ir.schemas.execution_mesh import effective_execution_mesh

        mesh = effective_execution_mesh(context.module, node)
        operands = tuple(context.module.node_map[name].type for name in node.inputs)
        candidates = tuple(
            context.configure_implementation(impl)
            for impl in context.implementations("hyper_inject")
            if impl.variant != "ascend_tiles" or (
                mesh is not None and mesh.fixed_size == 1 and mesh.mapping == "row_major"
                and ascend_hyper_inject_tiles(operands, impl.parameters["elements_per_program"]) > 1
            )
        )
        return _default_proposal(context, node, "hyper_inject", candidates)
