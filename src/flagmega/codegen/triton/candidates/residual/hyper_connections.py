# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from math import prod

from flagmega.abi.programs.prefill_projection import hc8_collapse_prefill_tile
from flagmega.codegen.triton.candidates.core import _default_proposal, _proposal
from flagmega.codegen.triton.renderers.residual.hyper_inject import ascend_hyper_inject_tiles
from flagmega.ir.types.data_type import DType
from flagmega.ir.types.dim_expr import dim_min
from flagmega.ir.types.distributed_inference import tensor_of


class HcPreCandidateProvider:
    _cofused = {
        "nn.hc_norm_down_gate": ("hc_pre_norm", "norm_down_gate"),
        "nn.hc_up_collapse": ("hc_pre_collapse", "up_collapse"),
    }
    op_names = frozenset({
        "nn.hc_pre_norm", "nn.hc_pre_down_gate", "nn.hc_pre_collapse", "nn.hc8_up_collapse",
        "nn.hc_up_collapse_rows", "nn.hc_inject_norm_rows", "nn.hc8_pre_mix", *_cofused,
    })

    @staticmethod
    def _propose_hc8_up_collapse(node, context):
        from flagmega.ir import ceil_div
        from flagmega.ir.schemas.execution_mesh import ExecutionMesh, effective_execution_mesh
        from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
        from flagmega.ir.schemas.states.speculative_verify import MAX_SMALL_T, is_transactional_verify
        from flagmega.ir.types.dim_expr import is_bounded_rows

        if effective_execution_mesh(context.module, node) != ExecutionMesh.dynamic():
            return None
        if node.op == "nn.hc8_pre_mix":
            if not is_transactional_verify(context.module.metadata):
                return None
            rows = tensor_of(context.module.node_map[node.inputs[4]].type).shape[0].fixed_value
            candidates = tuple(
                context.configure_implementation(impl, semantic_parameters={
                    "hc8_pre_mix_rows": rows,
                    "task_mapping": TaskLaunchRecipe(64, 1, "ordinary").to_data(),
                })
                for impl in context.implementations("hc_pre_collapse") if impl.variant == "sm120_hc8_up_collapse"
            )
            return _proposal(candidates) if candidates else None
        norm = tensor_of(context.module.node_map[node.inputs[0]].type)
        tokens = norm.shape[0]
        width = prod(axis.fixed_value for axis in norm.shape[1:]) // int(node.attrs["hc_count"])
        reconstruct = len(node.inputs) == 6
        head = tensor_of(context.module.node_map[node.inputs[1]].type)
        verify_m8 = is_transactional_verify(context.module.metadata) and (
            width, head.shape[1].value, node.attrs["hc_count"]
        ) == (2048, 256, 4) and is_bounded_rows(tokens, max_rows=MAX_SMALL_T)
        candidates = []
        for impl in context.implementations("hc_pre_collapse"):
            if impl.variant != "sm120_hc8_up_collapse":
                continue
            tile_m, tile_n = int(impl.parameters["tile_m"]), int(impl.parameters["tile_n"])
            wide_prefill = (not verify_m8 and tokens.maximum > 8 and width >= 128
                            and head.shape[1].fixed_value % 64 == 0 and node.attrs["hc_count"] == 4)
            if wide_prefill:
                tile_m, tile_n = hc8_collapse_prefill_tile(reconstruct)
            work = width // 4 if verify_m8 else ceil_div(tokens, tile_m) * ((width + tile_n - 1) // tile_n)
            recipe = TaskLaunchRecipe(work, 1, "ordinary")
            candidates.append(context.configure_implementation(
                impl, semantic_parameters={"task_mapping": recipe.to_data(),
                                           **({"hc8_verify_m8": True} if verify_m8 else {}),
                                           **({"hc8_wide_prefill": True} if wide_prefill else {})},
            ))
        return _proposal(tuple(candidates)) if candidates else None

    def _propose_special_hc(self, node, context):
        from flagmega.ir.schemas.execution_mesh import ExecutionMesh, effective_execution_mesh
        from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe

        if node.op in {"nn.hc8_up_collapse", "nn.hc8_pre_mix"}:
            return self._propose_hc8_up_collapse(node, context)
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
        if node.op == "nn.hc_inject_norm_rows":
            if effective_execution_mesh(context.module, node) != ExecutionMesh.dynamic():
                return None
            rows, count = (dim.fixed_value for dim in tensor_of(node.type.fields[-1]).shape)
            candidates = tuple(
                context.configure_implementation(impl, semantic_parameters={
                    "task_mapping": TaskLaunchRecipe(rows * count, 1, "ordinary").to_data()})
                for impl in context.implementations("hc_pre_norm") if impl.variant == "inject_norm_rows")
            return _proposal(candidates) if candidates else None
        if node.op == "nn.hc_up_collapse_rows":
            if effective_execution_mesh(context.module, node) != ExecutionMesh.dynamic():
                return None
            rows, width = (dim.fixed_value for dim in tensor_of(node.type).shape)
            candidates = tuple(
                context.configure_implementation(impl, semantic_parameters={
                    "task_mapping": TaskLaunchRecipe(
                        -(-rows // impl.parameters["tile_m"]) * (width // impl.parameters["tile_n"]),
                        1,
                        "ordinary",
                    ).to_data(),
                })
                for impl in context.implementations("hc_pre_collapse") if impl.variant == "q4_wmma")
            return _proposal(candidates) if candidates else None
        return False

    def propose(self, node, context):
        from flagmega.ir.schemas.execution_mesh import ExecutionMesh, effective_execution_mesh
        from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe

        special = self._propose_special_hc(node, context)
        if special is not False:
            return special

        tokens = None
        gate_rows = None
        if effective_execution_mesh(context.module, node) == ExecutionMesh.dynamic():
            streams = tensor_of(context.module.node_map[node.inputs[0]].type)
            rows, *features = streams.shape
            if node.op != "nn.hc_pre_down_gate":
                tokens = rows
                count = int(node.attrs["hc_count"])
                width = prod(axis.fixed_value for axis in features) // count
            elif getattr(context.target, "codegen_platform", None) == "amd" and rows.is_fixed:
                gate_rows = rows.fixed_value
            elif rows.minimum is not None and rows.minimum >= 2:
                tokens = rows

        candidates = []
        skip_variants = ("norm_down_gate", "up_collapse", "sm120_hc8_up_collapse", "q4_wmma", "inject_norm_rows")
        for impl in context.implementations(node.op.removeprefix("nn.")):
            if impl.variant in skip_variants:
                continue
            semantic = {}
            if tokens is not None and tokens.maximum is not None:
                tile = int(impl.parameters["elements_per_program"])
                if node.op == "nn.hc_pre_norm":
                    tasks_per_token = count
                    if (getattr(context.target, "codegen_architecture", None) == "sm120"
                            and tokens.maximum >= 256 and streams.dtype == DType.BFLOAT16
                            and (count, width, len(node.inputs)) == (4, 2048, 7)):
                        parts, scores = (tensor_of(context.module.node_map[value].type) for value in node.inputs[-2:])
                        if parts.dtype == DType.BFLOAT16 and scores.shape[-1].value == 8:
                            semantic.update(hc_pre_route_pair=True, compute_num_warps=8, exact_num_warps=8)
                            tasks_per_token = 2
                elif node.op == "nn.hc_pre_collapse":
                    tasks_per_token = (width + tile - 1) // tile
                else:
                    tasks_per_token = 1
                tasks = tokens * tasks_per_token
                if impl.contract.get("cap_vector_tasks"):
                    # AIVs own disjoint hidden tiles and can stride over extra rows.
                    tasks = dim_min(tasks, context.target.capability.vector_core_num)
                recipe = TaskLaunchRecipe(tasks, 1, "ordinary")
                semantic["task_mapping"] = recipe.to_data()
            elif gate_rows is not None:
                semantic["task_mapping"] = TaskLaunchRecipe(gate_rows, 1, "ordinary").to_data()
            elif impl.contract.get("cap_vector_tasks"):
                continue
            candidates.append(context.configure_implementation(impl, semantic_parameters=semantic))
        if (node.op == "nn.hc_pre_collapse" and tokens is not None
                and tokens.minimum is not None and tokens.minimum >= 2
                and getattr(context.target, "codegen_architecture", None) == "sm120"):
            preferred = "tir.hc_pre_collapse.local_t1024"
            if any(candidate.id == preferred for candidate in candidates):
                return _proposal(tuple(candidates), preferred)
        return _default_proposal(context, node, node.op.removeprefix("nn."), tuple(candidates))


class HyperInjectCandidateProvider:
    op_names = frozenset({"nn.hyper_inject", "nn.hc_inject_routed_rows"})

    def propose(self, node, context):
        from flagmega.ir.schemas.execution_mesh import ExecutionMesh, effective_execution_mesh
        from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
        from flagmega.ir.schemas.states.speculative_verify import MAX_SMALL_T, is_transactional_verify
        from flagmega.ir.types.dim_expr import is_bounded_rows

        mesh = effective_execution_mesh(context.module, node)
        operands = tuple(context.module.node_map[name].type for name in node.inputs)
        if node.op == "nn.hc_inject_routed_rows":
            if mesh != ExecutionMesh.dynamic():
                return None
            recipe = TaskLaunchRecipe(tensor_of(operands[0]).shape[0].fixed_value, 1, "ordinary")
            return _default_proposal(context, node, "hyper_inject", tuple(
                context.configure_implementation(impl, semantic_parameters={"task_mapping": recipe.to_data()})
                for impl in context.implementations("hyper_inject") if impl.variant == "routed_rows"))
        rows, width = tensor_of(operands[0]).shape
        if (mesh == ExecutionMesh.dynamic() and rows.is_fixed
                and getattr(context.target, "codegen_platform", None) == "amd"):
            recipe = TaskLaunchRecipe(rows.fixed_value, 1, "ordinary")
            return _default_proposal(context, node, "hyper_inject", tuple(
                context.configure_implementation(impl, semantic_parameters={"task_mapping": recipe.to_data()})
                for impl in context.implementations("hyper_inject") if impl.variant == "local"))
        candidates = []
        verify = is_transactional_verify(context.module.metadata) and is_bounded_rows(rows, max_rows=MAX_SMALL_T)
        batched = (mesh == ExecutionMesh.dynamic() and rows.minimum is not None and (rows.minimum >= 2 or verify)
                   and rows.maximum is not None and width.is_fixed)
        preferred = None
        for impl in context.implementations("hyper_inject"):
            if impl.variant in ("routed_rows", "gate_dot"):
                continue
            if impl.contract.get("batched_streams"):
                if not batched:
                    continue
                preferred = impl.id
            if impl.variant == "local" and batched:
                from math import prod

                stream = tensor_of(operands[0])
                tile = impl.parameters["elements_per_program"]
                lanes = prod(getattr(stream.dtype, "lanes", ()))
                tiles_per_row = (width.fixed_value * lanes + tile - 1) // tile
                recipe = TaskLaunchRecipe(rows * tiles_per_row, 1, "ordinary")
                candidates.append(context.configure_implementation(
                    impl, semantic_parameters={"task_mapping": recipe.to_data()},
                ))
            elif impl.variant != "ascend_tiles" or (
                mesh is not None and mesh.fixed_size == 1 and mesh.mapping == "row_major"
                and ascend_hyper_inject_tiles(operands, impl.parameters["elements_per_program"]) > 1
            ):
                candidates.append(context.configure_implementation(impl))
        if preferred is not None:
            return _proposal(tuple(candidates), preferred)
        return _default_proposal(context, node, "hyper_inject", tuple(candidates))
