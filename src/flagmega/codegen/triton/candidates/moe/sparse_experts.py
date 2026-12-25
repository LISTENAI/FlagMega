# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Explicit local expert stages with preserved per-route numerical boundaries."""

from itertools import product

from flagmega.abi.programs import g32_decode
from flagmega.abi.programs.routed_experts import (
    COMPACT_GATHER_CTAS,
    COMPACT_PAIRED_GATE_MAXNREG,
    COMPACT_PAIRED_GATE_SCHEDULE,
    COMPACT_PIPELINED_DOWN_SCHEDULE,
    GROUPED_FAMILY,
)
from flagmega.codegen.triton.candidates.core import TritonCandidateProposal
from flagmega.codegen.triton.candidates.matmul.dense_matmul import _supports_reduction_order
from flagmega.codegen.triton.layout.single_owner import corex_g32_diagnostic
from flagmega.codegen.triton.renderers.moe.cooperative_geometry import cooperative_gate_geometry
from flagmega.codegen.triton.renderers.moe.mma import supports_block_fp8_wgmma
from flagmega.codegen.triton.renderers.moe.routed import encoding_for
from flagmega.codegen.triton.renderers.moe.sparse_common import (
    COREX_EXPERT_OPS,
    COREX_ROUTE_OPS,
    corex_expert_task_recipe,
    corex_route_task_recipe,
)
from flagmega.errors import CodegenError
from flagmega.ir import DistributedType, DType, VectorType, local_shard_descriptor, local_tensor_type, logical_type
from flagmega.ir.ops.core import get_definition
from flagmega.ir.ops.nn.moe.routed_experts import ROUTED_STAGES
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
from flagmega.ir.schemas.states.speculative_verify import MAX_SMALL_T, is_transactional_verify
from flagmega.ir.types.dim_expr import is_bounded_rows
from flagmega.ir.types.distributed_inference import tensor_of


class SparseExpertsCandidateProvider:
    op_names = frozenset(
        {
            "nn.sparse_experts_gate_up",
            "nn.sparse_experts_down",
            "nn.partitioned_sparse_experts_down",
            "nn.sparse_experts_dispatch",
            "nn.sparse_experts_weighted_sum",
            "ftt.dispatched_experts_gate_up",
            "ftt.sparse_experts_down_combine",
        }
    ) | frozenset(ROUTED_STAGES)

    def propose(self, node, context):
        if node.op in ROUTED_STAGES:
            family = node.op.removeprefix("nn.")
            encoding = encoding_for(family, node.attrs)
            matches = context.implementations(family, node=node, encoding=encoding)
            if len(matches) != 1:
                raise CodegenError(f"{node.op} requires one SM120 native implementation for {encoding!r}.")
            params = {}
            tokens = tensor_of(node.type).shape[0]
            if (family == GROUPED_FAMILY and is_transactional_verify(context.module.metadata)
                    and is_bounded_rows(tokens, max_rows=MAX_SMALL_T)):
                if not tokens.is_fixed:
                    params["compact_tokens"] = tokens.maximum
                params.update(compact_gate_schedule=COMPACT_PAIRED_GATE_SCHEDULE,
                              compact_down_schedule=COMPACT_PIPELINED_DOWN_SCHEDULE,
                              compact_gather_ctas=COMPACT_GATHER_CTAS,
                              compact_paired_gate_maxnreg=COMPACT_PAIRED_GATE_MAXNREG)
                if context.module.metadata.get("sm120_decode_tuning"):
                    params.update(compact_resident_ctas=(432, 144), compact_histogram_victims=True,
                                  compact_match_residency=True, compact_resident_down_prefetch=True)
                    # The mapped CPU expert ring uses the earlier promotion schedule.
                    if context.module.metadata.get("nvfp4_dynamic_slots", 0) > 64:
                        params.update(compact_overlap_cold=True, compact_gather_warps=8, compact_flat_gather=True)
            if family == "routed_experts_combine":
                tokens, width = tensor_of(node.type).shape
                if not tokens.is_fixed:
                    params["task_mapping"] = TaskLaunchRecipe(
                        tokens * (-(-width.fixed_value // 128)), 1, "ordinary",
                    ).to_data()
            candidate = context.configure_implementation(matches[0], semantic_parameters=params)
            return TritonCandidateProposal((candidate,), candidate.id)
        family = {
            "ftt.dispatched_experts_gate_up": "sparse_experts_gate_up",
            "ftt.sparse_experts_down_combine": "sparse_experts_down",
        }.get(node.op, node.op.removeprefix("nn."))
        facts = {}
        if family == "partitioned_sparse_experts_down":
            from flagmega.ir.ops.nn.moe.sparse_experts_common import element_type

            parameters = get_definition(node.op).input_parameters
            weight = next(parameter for parameter in parameters if parameter.name == "down_weight")
            dtype = element_type(logical_type(context.module.node_map[weight.read(node.inputs)].type).dtype)
            if dtype == DType.FLOAT8_E4M3FN or node.attrs.get("activation_quantization", "dynamic_fp8") != "none":
                facts["requires"] = ("fp8",)
        if getattr(context.target, "codegen_platform", None) == "ascend":
            for parameter in get_definition(node.op).input_parameters:
                if parameter.name.endswith(("_weight", "_proj_scale")):
                    tensor = tensor_of(context.module.node_map[parameter.read(node.inputs)].type)
                    if tensor.dtype.value == "float8_e4m3fn" or (
                            parameter.name.endswith("_proj_scale") and tensor.rank > 2):
                        return None
        candidates = tuple(
            context.configure_implementation(
                implementation, facts=facts,
                semantic_parameters=_corex_expert_parameters(implementation, node, context),
            )
            for implementation in context.implementations(family, node=node, indexing="local", rounding="explicit")
            if _supports_local_n(implementation, node.type)
            and _supports_reduction_order(implementation, node.attrs)
            and _supports_bf16(implementation, node, context)
            and _supports_weight_tiles(implementation, node, context)
            and (not implementation.contract.get("requires_chip_scale_blocks", False)
                 or node.op == "nn.sparse_experts_gate_up" and cooperative_gate_geometry({
                     parameter.name: context.module.node_map[node.inputs[index]].type
                     for index, parameter in enumerate(get_definition(node.op).input_parameters)
                 }, node.type) is not None)
            and (not implementation.contract.get("requires_block_fp8_wgmma", False)
                 or supports_block_fp8_wgmma(node.op, {
                     parameter.name: context.module.node_map[node.inputs[index]].type
                     for index, parameter in enumerate(get_definition(node.op).input_parameters)
                 }, node.attrs)))
        if not candidates:
            return None
        return TritonCandidateProposal(
            candidates, context.choose_default(family, candidates, node=node, portable_fallback=f"tir.{family}.simt"))


def _corex_expert_parameters(implementation, node, context):
    if node.op in COREX_ROUTE_OPS:
        if (implementation.variant != "simt" or context.module.metadata.get("model_type") != g32_decode.MODEL_TYPE
                or not corex_g32_diagnostic(context)):
            return None
        source, routing = (context.module.node_map[arg].type for arg in node.inputs)
        recipe = corex_route_task_recipe(node.op, node.attrs, source, routing, node.type)
        return {"task_mapping": recipe.to_data()} if recipe is not None else None
    if (node.op not in COREX_EXPERT_OPS or implementation.variant != "simt"
            or context.module.metadata.get("model_type") != g32_decode.MODEL_TYPE
            or not getattr(context.target, "single_cta_diagnostic", False)):
        return None
    activation, ids = (context.module.node_map[arg].type for arg in node.inputs[:2])
    recipe = corex_expert_task_recipe(node.op, node.attrs, implementation.parameters, activation, ids, node.type)
    return {"task_mapping": recipe.to_data()} if recipe is not None else None


def _supports_bf16(implementation, node, context):
    if not implementation.contract.get("requires_bf16", False):
        return True
    from flagmega.ir import DType
    from flagmega.ir.ops.nn.moe.sparse_experts_common import element_type
    definition = get_definition(node.op)
    parameters = tuple(p for p in definition.input_parameters
                       if p.name in {"q", "dispatched", "activations", "gate_weight", "up_weight", "down_weight"})
    return all(element_type(logical_type(context.module.node_map[p.read(node.inputs)].type).dtype) == DType.BFLOAT16
               for p in parameters)


def _supports_local_n(implementation, result_type):
    minimum = implementation.contract.get("min_local_n", 0)
    if type(minimum) is not int or minimum < 0:
        raise CodegenError("Expert min_local_n must be a non-negative integer.")
    if minimum == 0:
        return True
    tensor = local_tensor_type(result_type) if isinstance(result_type, DistributedType) else result_type
    extent = tensor.shape[-1].maximum
    lanes = tensor.dtype.lane_count if isinstance(tensor.dtype, VectorType) else 1
    return extent is not None and extent * lanes >= minimum


def _supports_weight_tiles(implementation, node, context):
    if not implementation.contract.get("requires_affine_weight_tiles", False):
        return True
    alignment = implementation.contract["weight_alignment_bytes"]
    definition = get_definition(node.op)
    for index, parameter in enumerate(definition.input_parameters):
        if parameter.name not in {"gate_weight", "up_weight", "down_weight"}:
            continue
        value = context.module.node_map[node.inputs[index]].type
        weight = logical_type(value)
        if (weight.dtype.value != implementation.contract["required_weight_dtype"]
                or any(not extent.is_fixed for extent in weight.shape)
                or weight.layout.strides or weight.layout.order):
            return False
        shape = tuple(extent.fixed_value for extent in weight.shape)
        if (max(shape) > implementation.contract["max_weight_axis_extent"]
                or shape[-1] * weight.dtype.itemsize % alignment):
            return False
        if isinstance(value, DistributedType):
            for owner in product(*(range(extent) for extent in value.placement.hierarchy)):
                descriptor = local_shard_descriptor(value, owner)
                if (
                    any(axis.affine_stride is None for axis in descriptor.axes)
                    or descriptor.axes[-1].affine_stride != 1
                ):
                    return False
                # Expert and row strides are already aligned by the dense K extent.
                if descriptor.axes[-1].map_local_to_global(0).fixed_value * weight.dtype.itemsize % alignment:
                    return False
    return True
