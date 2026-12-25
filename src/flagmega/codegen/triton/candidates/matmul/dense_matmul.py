# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Dense MatMul candidates selected from a target-owned implementation catalog."""

from __future__ import annotations

from functools import lru_cache
from itertools import product
from math import prod

from flagmega.abi.package.distribution import dense_matmul_distribution_contract
from flagmega.abi.package.vectorization import (
    configured_vector_schedule,
    consumed_vector_contracts,
    vectorization_contract,
)
from flagmega.abi.programs import g32_decode
from flagmega.codegen.triton.candidates.core import TritonCandidateContext, TritonCandidateProposal
from flagmega.codegen.triton.layout.single_owner import corex_complete_view, corex_g32_diagnostic
from flagmega.codegen.triton.renderers.matmul.dense import corex_packed_projection_tiles, corex_router_recipe
from flagmega.dialects.ftt.ops.matmul_promotion import promoted_projection_type
from flagmega.dialects.ftt.ops.packed_matmul import PackedMatMul
from flagmega.dialects.hardware.nvidia.sm90.ops.dense_projection import (
    _supports_local_rows,
    _supports_reduction_order,
    supports_descriptor_weight_storage,
)
from flagmega.errors import CodegenError
from flagmega.ir import (
    Candidate,
    DistributedType,
    DType,
    Node,
    NoneType,
    TensorType,
    TupleType,
    VectorType,
    logical_type,
)
from flagmega.ir.formats.split_product import split_wmma_shape
from flagmega.ir.fusion.op_fusion import has_ops
from flagmega.ir.fusion.projection_logits_argmax import is_projection_view, scalar_row
from flagmega.ir.ops.math.matmul import MatMul
from flagmega.ir.ops.tensors.k_major import k_major_layout_name
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, ExecutionMeshKind, effective_execution_mesh
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
from flagmega.ir.types.distributed_inference import all_broadcast
from flagmega.ir.types.distributed_type import ReduceOp, SBPBroadCast, SBPSplit, local_shape
from flagmega.ir.types.local_shard import local_shard_descriptor

# Guarded BI-V150 x=1/b decode HC_down (M=1, K=8192, N=264) tile_n=8 toggle.
_COREX_HC_DOWN_DECODE_TN8 = True


def _projection_norm_match(context, node):
    if (
        getattr(context.target, "name", None) == "cpu-aarch64"
        or not context.is_reusable(node)
    ):
        return None
    return context.projection_norm_matches.get(node.id)


class DenseMatmulCandidateProvider:
    op_names = frozenset({
        "math.matmul", "math.packed_dense_matmul", "math.vectorized_matmul",
        'ftt.packed_matmul'})

    def propose(
        self,
        node: Node,
        context: TritonCandidateContext,
    ) -> TritonCandidateProposal | None:
        tiles = [item for item in context.implementations("dense_matmul") if item.variant == "split_wmma"]
        if tiles and (shape := split_wmma_shape(node, context.module)) is not None:
            mesh = effective_execution_mesh(context.module, node)
            if mesh is not None and mesh.kind is ExecutionMeshKind.DYNAMIC:
                tasks = -(-shape[0] // tiles[0].parameters["tile_m"]) * (shape[1] // tiles[0].parameters["tile_n"])
                candidate = _configure_dense_implementation(
                    context, tiles[0], vectorization_contract(node),
                    dense_matmul_distribution_contract(node, context.module),
                    semantic_parameters={"task_mapping": TaskLaunchRecipe(tasks, 1, "ordinary").to_data()})
                return TritonCandidateProposal((candidate,), candidate.id)
        if node.attrs.get("round_product"):
            mesh = effective_execution_mesh(context.module, node)
            is_amd = getattr(context.target, "codegen_architecture", None) == "gfx1151"
            if mesh is not None and mesh.fixed_size == 1:
                out_t = logical_type(node.type)
                in_t = logical_type(context.module.node_map[node.inputs[0]].type)
                out_n = out_t.shape[-1].fixed_value if isinstance(out_t, TensorType) and out_t.shape[-1].is_fixed else 0
                in_k = in_t.shape[-1].fixed_value if isinstance(in_t, TensorType) and in_t.shape[-1].is_fixed else 0
                options = tuple(_configure_dense_implementation(
                                    context, implementation, vectorization_contract(node),
                                    dense_matmul_distribution_contract(node, context.module))
                                for implementation in context.implementations("dense_matmul", node=node)
                                if implementation.variant == "warp_gemv"
                                and (not is_amd or out_n % implementation.parameters["tile_n"] == 0))
                if not options:
                    return None
                preferred = options[0].id
                if is_amd:
                    want_tile = 64 if (out_n >= 4096 and in_k <= 512 and out_n % 64 == 0) else 4
                    for opt in options:
                        if opt.parameters.get("tile_n") == want_tile:
                            preferred = opt.id
                            break
                default = context.choose_default("dense_matmul", options, node=node, portable_fallback=preferred)
                if is_amd:
                    default = preferred
                return TritonCandidateProposal(options, default)
            if not is_amd:
                return None
            out_t = logical_type(node.type)
            if not (isinstance(out_t, TensorType) and _scalar_dtype(out_t) == DType.FLOAT32):
                return None
        output_type = logical_type(node.type)
        if (
            not isinstance(output_type, TensorType)
            or _scalar_dtype(output_type) not in {DType.BFLOAT16, DType.FLOAT16, DType.FLOAT32}
        ):
            return None
        vector_contract = vectorization_contract(node)
        distribution_contract = dense_matmul_distribution_contract(
            node, context.module
        )
        if node.op == "math.vectorized_matmul":
            # Survivors of the offline N-major weight pack lower through the
            # reviewed logical GEMV path; their attrs own the output lanes.
            return self._propose_logical(
                node, context, vector_contract, distribution_contract
            )
        if node.op in {"math.packed_dense_matmul", 'ftt.packed_matmul'}:
            return self._propose_packed(
                node, context, vector_contract, distribution_contract
            )
        return self._propose_logical(
            node, context, vector_contract, distribution_contract
        )

    def _propose_packed(
        self,
        node: Node,
        context: TritonCandidateContext,
        vector_contract,
        distribution_contract,
    ) -> TritonCandidateProposal | None:
        output_type = logical_type(node.type)
        assert isinstance(output_type, TensorType)
        input_type = logical_type(context.module.node_map[node.inputs[0]].type)
        if not isinstance(input_type, TensorType):
            return None
        output_dimension = output_type.shape[-1]
        reduction_dimension = input_type.shape[-1]
        output_extent = (
            output_dimension.fixed_value * _last_axis_lane_count(output_type)
            if output_dimension.is_fixed else None
        )
        reduction_extent = (
            reduction_dimension.fixed_value if reduction_dimension.is_fixed else None
        )
        weight_type = logical_type(context.module.node_map[node.inputs[1]].type)
        if node.op == 'ftt.packed_matmul':
            if (
                not isinstance(weight_type, TensorType)
                or not isinstance(weight_type.dtype, VectorType)
                or len(weight_type.dtype.lanes) != 3
            ):
                return None
            n_vector, k_pack, k_vector = weight_type.dtype.lanes
            packed_layout = k_major_layout_name(
                n_vector, k_pack * k_vector
            )
        else:
            packed_layout = str(node.attrs["packed_layout"])

        def packed_parameters(implementation):
            parameters = {"packed_layout": packed_layout}
            if (
                node.op == "ftt.packed_matmul"
                and implementation.variant == "packed_k_major_gemv"
                and packed_layout == "k_major_n8_k16"
                and context.module.metadata.get("model_type") == g32_decode.MODEL_TYPE
                and getattr(context.target, "single_cta_diagnostic", False)
                and not (node.attrs.get("fused_reduce") or node.attrs.get("post_ops"))
                and all(isinstance(context.module.node_map[arg].type, NoneType) for arg in node.inputs[2:])
            ):
                tiles = corex_packed_projection_tiles(
                    *(context.module.node_map[arg].type for arg in node.inputs[:2]),
                    node.type, implementation.parameters["tile_n"],
                )
                if tiles is not None:
                    parameters["task_mapping"] = tiles[0].to_data()
            return parameters

        def applicable(epilogue: str):
            return tuple(
                implementation
                for implementation in context.implementations(
                    "dense_matmul",
                    node=node,
                    input_kind="packed",
                    epilogue=epilogue,
                    packed_layout=packed_layout,
                    vectorization_kind=vector_contract["kind"],
                    distribution_kind=distribution_contract["kind"],
                )
                if output_extent is not None
                and reduction_extent is not None
                and _supports_reduction_order(implementation, node.attrs)
                and (not (node.attrs.get("post_ops") and node.attrs.get("output_data_type") == "bfloat16")
                     or implementation.contract.get("supports_projection_widening_post_ops", False))
                and implementation.supports_projection_dtypes(input_type, (weight_type,), (output_type,))
                and (not implementation.contract.get("requires_unpartitioned_reduction", False)
                     or not isinstance(context.module.node_map[node.inputs[0]].type, DistributedType)
                     or isinstance(context.module.node_map[node.inputs[0]].type.axis_policies[-1], SBPBroadCast))
                and _supports_local_rows(implementation, context.module.node_map[node.inputs[0]].type)
                and (
                    implementation.parameters.get("descriptor_kind") != "table"
                    or isinstance(context.module.node_map[node.inputs[1]].type, DistributedType)
                )
                and supports_descriptor_weight_storage(
                    implementation, context.module.node_map[node.inputs[1]].type
                )
                and _supports_lhs_staging(
                    implementation, context.module.node_map[node.inputs[0]].type
                )
                and (
                    implementation.contract.get("supports_masked_tiles", False)
                    or (
                        (implementation.contract.get("supports_masked_output_tiles", False)
                         or output_extent % int(implementation.parameters["tile_n"]) == 0)
                        and reduction_extent % int(implementation.parameters["block_k"]) == 0
                    )
                )
                and (
                    not (
                        implementation.contract.get("requires_contiguous_local_tiles", False)
                        or implementation.contract.get("requires_affine_local_tiles", False)
                    )
                    or _supports_packed_descriptor_tiles(
                        node,
                        context.module,
                        block_k=implementation.parameters.get("block_k"),
                        tile_n=implementation.parameters.get("tile_n"),
                        affine_rhs=implementation.contract.get("requires_affine_local_tiles", False),
                        allow_output_tail=implementation.contract.get("supports_masked_output_tiles", False),
                    )
                )
            )

        variants: tuple[Candidate, ...] = tuple(
            _configure_dense_implementation(
                context,
                implementation,
                vector_contract,
                distribution_contract,
                semantic_parameters=packed_parameters(implementation),
            )
            for implementation in applicable("none")
        )
        match = _projection_norm_match(context, node)
        if match is not None:
            fused_vectors = consumed_vector_contracts(
                context.module,
                {
                    "residual_add": (match.residual_add, "axes"),
                    "norm": (match.norm_consumer, "reduction_axis"),
                },
            )
        else:
            fused_vectors = None
        if match is not None and fused_vectors is not None:
            variants += tuple(
                _configure_dense_implementation(
                    context,
                    implementation,
                    vector_contract,
                    distribution_contract,
                    semantic_parameters={
                        "packed_layout": packed_layout,
                        "epilogue": "residual_norm_stats",
                        "residual_add": match.residual_add,
                        "residual_input": match.residual_input,
                        "norm_consumer": match.norm_consumer,
                        "norm_stats_partials": "cta",
                        "projection_adapters": match.adapters,
                        "consumed_vector_contracts": fused_vectors,
                    },
                    facts={
                        "requires_reusable_function": True,
                        "projection_result_single_use": True,
                        "materializes_residual": True,
                    },
                )
                for implementation in applicable("residual_norm_stats")
            )
        logits_match = context.projection_logits_matches.get(node.id)
        fused = ()
        if logits_match is not None and _supports_packed_argmax(node, context, logits_match):
            norm, norm_views = _closed_projection_norm(node, context.module)
            fused = tuple(
                _configure_dense_implementation(
                    context, implementation, vector_contract, distribution_contract,
                    semantic_parameters={
                        "packed_layout": packed_layout,
                        "epilogue": "cast_logits_argmax",
                        "logits_output": logits_match.logits,
                        "sampler": logits_match.sampler,
                        "logits_cast": logits_match.cast,
                        "projection_adapters": logits_match.adapters,
                        "lhs_norm": norm,
                        "lhs_norm_views": norm_views,
                    },
                    facts={"materializes_fp32_logits": True},
                )
                for implementation in applicable("cast_logits_argmax")
                if reduction_extent == implementation.parameters["lhs_stage_extent"]
            )
            variants += fused
        if not variants:
            return None
        has_fused = bool(fused) or (match is not None and fused_vectors is not None)
        default = _corex_hc_down_decode_default(
            node,
            context,
            variants,
            has_fused=has_fused,
            input_type=input_type,
            weight_type=weight_type,
            output_type=output_type,
            packed_layout=packed_layout,
            reduction_extent=reduction_extent,
            output_extent=output_extent,
        )
        return TritonCandidateProposal(
            variants,
            default
            if default is not None
            else context.choose_default("dense_matmul", fused or variants, node=None if fused else node),
        )

    def _propose_logical(
        self,
        node: Node,
        context: TritonCandidateContext,
        vector_contract,
        distribution_contract,
    ) -> TritonCandidateProposal | None:
        input_type = logical_type(context.module.node_map[node.inputs[0]].type)
        reduction_extent = (
            input_type.shape[-1].fixed_value
            if isinstance(input_type, TensorType) and input_type.shape[-1].is_fixed
            else None
        )
        local_output_extent = _local_scalar_last_axis_extent(node.type)
        mesh = effective_execution_mesh(context.module, node)
        dynamic = mesh is not None and mesh.kind is ExecutionMeshKind.DYNAMIC
        rhs_type = logical_type(context.module.node_map[node.inputs[1]].type)
        output_type = logical_type(node.type)

        def applicable(implementation) -> bool:
            task_launch = implementation.contract.get("supports_task_launch_recipe", False)
            if (implementation.contract.get("requires_dynamic_mesh", False) and not dynamic
                    or dynamic and not task_launch):
                return False
            if task_launch and (
                node.op != "math.matmul" or node.attrs.get("transpose_a", False)
                or any(not isinstance(value, TensorType) or value.rank != 2
                       or value.dtype not in (DType.FLOAT32, DType.BFLOAT16, DType.FLOAT16)
                       or not all(dim.is_fixed for dim in value.shape)
                       for value in (input_type, rhs_type, output_type))
                or implementation.contract.get("required_weight_dtype", input_type.dtype.value) != rhs_type.dtype.value
                or output_type.dtype not in (input_type.dtype, DType.FLOAT32)
                or implementation.contract.get("required_input_dtype", input_type.dtype.value) != input_type.dtype.value
                or implementation.contract.get("required_output_dtype", output_type.dtype.value)
                != output_type.dtype.value
                or (
                    implementation.contract.get("min_k") is not None
                    and reduction_extent < implementation.contract["min_k"]
                )
                or (
                    implementation.contract.get("max_k") is not None
                    and reduction_extent > implementation.contract["max_k"]
                )
                or input_type.shape[0].fixed_value != 1
                or reduction_extent < 64
                or local_output_extent is None
                or local_output_extent < implementation.parameters["tile_n"]
                or node.metadata.get("kernel_program_kind", "ordinary") != "ordinary"
            ):
                return False
            if implementation.variant == "mma" and (
                    node.attrs.get("transpose_a")
                    or (_local_leading_rows(context.module.node_map[node.inputs[0]].type) or 1) <= 1
                    or _scalar_dtype(input_type) not in (DType.BFLOAT16, DType.FLOAT16)
                    or _scalar_dtype(input_type) != _scalar_dtype(rhs_type)):
                return False
            if not (
                _supports_reduction_order(implementation, node.attrs)
                and _supports_local_rows(implementation, context.module.node_map[node.inputs[0]].type)
            ):
                return False
            if (
                vector_contract["kind"] != "scalar"
                and int(implementation.parameters["tile_n"]) % int(vector_contract["lane_count"]) != 0
            ):
                return False
            required_transpose_b = implementation.contract.get("transpose_b")
            if (
                required_transpose_b is not None
                and bool(node.attrs.get("transpose_b", False))
                is not bool(required_transpose_b)
            ):
                return False
            maximum_local_output = implementation.contract.get(
                "maximum_local_output_extent"
            )
            if (
                maximum_local_output is not None
                and (
                    local_output_extent is None
                    or local_output_extent > int(maximum_local_output)
                )
            ):
                return False
            if not implementation.contract.get("requires_full_reduction_tiles", False):
                full_reduction_tiles = True
            else:
                block_k = implementation.parameters.get("block_k")
                full_reduction_tiles = (
                    reduction_extent is not None
                    and isinstance(block_k, int)
                    and reduction_extent % block_k == 0
                )
            return full_reduction_tiles and (
                not implementation.contract.get(
                    "requires_contiguous_local_tiles", False
                )
                or _supports_contiguous_descriptor_tiles(
                    node,
                    context.module,
                    block_k=implementation.parameters.get("block_k"),
                    tile_n=implementation.parameters.get("tile_n"),
                )
            )

        def logical_parameters(implementation):
            if implementation.contract.get("supports_task_launch_recipe"):
                recipe = TaskLaunchRecipe(local_output_extent, implementation.parameters["tile_n"], "ordinary")
                return {"task_mapping": recipe.to_data()}
            if (node.op == "math.vectorized_matmul" and implementation.variant == "gemv"
                    and corex_g32_diagnostic(context)):
                recipe = corex_router_recipe(
                    *(context.module.node_map[arg].type for arg in node.inputs),
                    node.type, node.attrs, implementation.parameters,
                )
                if recipe is not None:
                    return {"task_mapping": recipe.to_data()}
            return None

        variants = tuple(
            _configure_dense_implementation(
                context, implementation, vector_contract, distribution_contract,
                semantic_parameters=logical_parameters(implementation),
            )
            for implementation in context.implementations(
                "dense_matmul",
                node=node,
                input_kind="logical",
                epilogue="none",
                vectorization_kind=vector_contract["kind"],
                distribution_kind=distribution_contract["kind"],
            )
            if applicable(implementation)
        )
        match = _projection_norm_match(context, node)
        if match is not None:
            fused_vectors = consumed_vector_contracts(
                context.module,
                {
                    "residual_add": (match.residual_add, "axes"),
                    "norm": (match.norm_consumer, "reduction_axis"),
                },
            )
        else:
            fused_vectors = None
        if match is not None and fused_vectors is not None:
            variants += tuple(
                _configure_dense_implementation(
                    context,
                    implementation,
                    vector_contract,
                    distribution_contract,
                    semantic_parameters={
                        "epilogue": "residual_norm_stats",
                        "residual_add": match.residual_add,
                        "residual_input": match.residual_input,
                        "norm_consumer": match.norm_consumer,
                        "norm_stats_partials": "cta",
                        "projection_adapters": match.adapters,
                        "consumed_vector_contracts": fused_vectors,
                    },
                    facts={
                        "requires_reusable_function": True,
                        "projection_result_single_use": True,
                        "materializes_residual": True,
                    },
                )
                for implementation in context.implementations(
                    "dense_matmul",
                    node=node,
                    input_kind="logical",
                    epilogue="residual_norm_stats",
                    vectorization_kind=vector_contract["kind"],
                    distribution_kind=distribution_contract["kind"],
                )
                if applicable(implementation)
            )
        assert isinstance(output_type, TensorType)
        output_dimension = output_type.shape[-1]
        output_extent = (
            output_dimension.fixed_value if output_dimension.is_fixed else None
        )
        logits_match = context.projection_logits_matches.get(node.id)
        logits_vectors = (
            None
            if logits_match is None
            else consumed_vector_contracts(
                context.module,
                {"logits_cast": (logits_match.logits, "axes")},
            )
        )
        if (
            logits_match is not None
            and logits_vectors is not None
            and output_extent is not None
        ):
            variants += tuple(
                _configure_dense_implementation(
                    context,
                    implementation,
                    vector_contract,
                    distribution_contract,
                    semantic_parameters={
                        "epilogue": "cast_logits_argmax",
                        "logits_output": logits_match.logits,
                        "sampler": logits_match.sampler,
                        "consumed_vector_contracts": logits_vectors,
                    },
                    facts={
                        "projection_result_single_use": True,
                        "materializes_projection": False,
                        "materializes_fp32_logits": True,
                    },
                )
                for implementation in context.implementations(
                    "dense_matmul",
                    node=node,
                    input_kind="logical",
                    epilogue="cast_logits_argmax",
                    vectorization_kind=vector_contract["kind"],
                    distribution_kind=distribution_contract["kind"],
                )
                if applicable(implementation)
                and output_extent % int(implementation.parameters["tile_n"]) == 0
            )
        if not variants:
            return None
        default = context.choose_default("dense_matmul", variants, node=node)
        return TritonCandidateProposal(variants, default)


def _corex_hc_down_decode_default(
    node: Node,
    context: TritonCandidateContext,
    variants: tuple[Candidate, ...],
    *,
    has_fused: bool,
    input_type: TensorType,
    weight_type: object,
    output_type: TensorType,
    packed_layout: str,
    reduction_extent: int | None,
    output_extent: int | None,
) -> str | None:
    if type(_COREX_HC_DOWN_DECODE_TN8) is not bool:
        raise CodegenError("CoreX decode HC_down TN8 control must be a bool.")
    if not _COREX_HC_DOWN_DECODE_TN8 or has_fused:
        return None
    if not corex_g32_diagnostic(context):
        return None
    if (
        node.op != "ftt.packed_matmul"
        or packed_layout != "k_major_n8_k16"
        or node.attrs.get("fused_reduce")
        or node.attrs.get("post_ops")
        or node.attrs.get("pre_ops")
        or any(not isinstance(context.module.node_map[arg].type, NoneType) for arg in node.inputs[2:])
    ):
        return None
    if (
        node.metadata.get("kernel_program_kind") not in (None, "ordinary")
        or context.module.metadata.get("kernel_program_kind") not in (None, "ordinary")
    ):
        return None
    mesh = effective_execution_mesh(context.module, node)
    if mesh is not None and mesh not in (ExecutionMesh.fixed((1,)), ExecutionMesh.dynamic()):
        return None
    if (
        not isinstance(weight_type, TensorType)
        or input_type.rank != 2
        or output_type.rank != 2
        or not input_type.shape[0].is_fixed
        or input_type.shape[0].fixed_value != 1
        or not output_type.shape[0].is_fixed
        or output_type.shape[0].fixed_value != 1
        or (reduction_extent, output_extent) != (8192, 264)
        or input_type.dtype != DType.BFLOAT16
        or weight_type.dtype != VectorType(DType.BFLOAT16, (8, 2, 8))
        or tuple(axis.value for axis in weight_type.shape) != (512, 33)
        or output_type.dtype != VectorType(DType.BFLOAT16, (8,))
        or tuple(axis.value for axis in output_type.shape) != (1, 33)
    ):
        return None
    operands = (
        context.module.node_map[node.inputs[0]].type,
        context.module.node_map[node.inputs[1]].type,
        node.type,
    )
    if not all(corex_complete_view(value) for value in operands):
        return None
    if not any("task_mapping" in candidate.parameters for candidate in variants):
        return None
    expected_mapping = TaskLaunchRecipe(33, 1, "ordinary").to_data()
    candidate_id = "tir.dense_matmul.packed_k_major_gemv_tn8_bk256"
    for candidate in variants:
        if candidate.id != candidate_id:
            continue
        parameters = candidate.parameters
        if (
            parameters.get("variant") == "packed_k_major_gemv"
            and parameters.get("tile_n") == 8
            and parameters.get("block_k") == 256
            and parameters.get("epilogue", "none") == "none"
            and parameters.get("task_mapping") == expected_mapping
            and "compute_num_warps" not in parameters
            and "exact_num_warps" not in parameters
        ):
            return candidate.id
        raise CodegenError(
            "CoreX decode HC_down TN8 candidate ABI does not match the expected 33-CTA ordinary recipe."
        )
    return None


def _local_leading_rows(value_type):
    """Product of the non-reduction leading extents (the GEMM M), or None.

    M==1 is the gemv regime (split-K floods CUs); M>1 is the GEMM regime where
    a tensor-core (WMMA) tl.dot kernel wins, so it drives the tir default.
    """

    shape = (
        local_shape(value_type) if isinstance(value_type, DistributedType)
        else logical_type(value_type).shape
    )
    if not shape or any(not dimension.is_fixed for dimension in shape[:-1]):
        return None
    return prod(dimension.fixed_value for dimension in shape[:-1])




def _supports_contiguous_descriptor_tiles(
    node: Node,
    module,
    *,
    block_k,
    tile_n,
) -> bool:
    """Check the local affine rectangles required by one descriptor load."""

    if (
        node.op != "math.matmul"
        or bool(node.attrs.get("transpose_a", False))
        or not isinstance(block_k, int)
        or isinstance(block_k, bool)
        or not isinstance(tile_n, int)
        or isinstance(tile_n, bool)
        or block_k <= 0
        or tile_n <= 0
    ):
        return False
    lhs = module.node_map[node.inputs[0]].type
    output = node.type
    lhs_type = logical_type(lhs)
    output_type = logical_type(output)
    if not isinstance(lhs_type, TensorType) or not isinstance(output_type, TensorType):
        return False
    lhs_k_axis = lhs_type.rank - 1
    output_n_axis = output_type.rank - 1
    if not _axis_has_contiguous_local_order(lhs, lhs_k_axis):
        return False
    if not _axis_has_contiguous_local_order(output, output_n_axis):
        return False
    lhs_dimensions = local_shape(lhs) if isinstance(lhs, DistributedType) else lhs_type.shape
    output_dimensions = (
        local_shape(output) if isinstance(output, DistributedType) else output_type.shape
    )
    lhs_extent = lhs_dimensions[lhs_k_axis].fixed_value
    output_extent = output_dimensions[output_n_axis].fixed_value
    lhs_extent = (
        None
        if lhs_extent is None
        else lhs_extent * _last_axis_lane_count(lhs_type)
    )
    output_extent = (
        None
        if output_extent is None
        else output_extent * _last_axis_lane_count(output_type)
    )
    return (
        lhs_extent is not None
        and output_extent is not None
        and lhs_extent >= block_k
        and output_extent >= tile_n
        and lhs_extent % block_k == 0
        and output_extent % tile_n == 0
    )


def _supports_packed_argmax(node, context, match):
    module = context.module
    result = node.type
    if (context.codegen_backend == "cpp"
            or node.op != "ftt.packed_matmul" or has_ops(node.attrs) or node.attrs.get("fused_reduce")
            or any(not isinstance(module.node_map[value].type, NoneType) for value in node.inputs[2:])
            or not isinstance(result, DistributedType) or result.partial is not None
            or result.exclusive is not None or set(result.placement.hierarchy_levels) != {"b"}
            or not isinstance(result.axis_policies[0], SBPBroadCast)
            or not isinstance(result.axis_policies[-1], SBPSplit)
            or set(result.axis_policies[-1].hierarchy_axes) != set(range(len(result.placement.hierarchy)))
            or any(module.node_map[value].op == "distributed.boxing" for value in match.adapters)):
        return False
    dtype, shape = scalar_row(result)
    lhs = module.node_map[node.inputs[0]].type
    logits = module.node_map[match.logits].type
    sampler = module.node_map[match.sampler].type
    entry_outputs = module.function_map[module.entry].outputs
    return (
        len(shape) == 2 and shape[0] == 1 and shape[1] < (1 << 31)
        and match.public_logits in entry_outputs and match.sampler in entry_outputs
        and all_broadcast(lhs)
        and isinstance(logits, DistributedType) and logits.placement == result.placement
        and all_broadcast(sampler)
        and (match.cast is None or (
            dtype == DType.BFLOAT16
            and all(module.node_map[value].op == "tensors.bitcast" for value in match.adapters)
        ))
    )


def _closed_projection_norm(node, module):
    """Find a normalization whose value is used exclusively as this GEMV row."""
    public = {value for function in module.functions for value in function.outputs}
    uses = {}
    for consumer in module.nodes:
        for value in consumer.inputs:
            uses[value] = uses.get(value, 0) + 1
    current = module.node_map[node.inputs[0]]
    views = []
    while current.id not in public and uses[current.id] == 1:
        if current.op == "nn.rms_norm":
            raw, scale = current.inputs
            if (current.attrs.get("compute_profile", "default") == "default"
                    and not has_ops(current.attrs)
                    and _complete_norm_rows(module, current, raw, scale)):
                return current.id, tuple(views)
            break
        if current.op == "ftt.gather_reduce_norm_apply":
            stats, raw, scale, bias = current.inputs
            partial = module.node_map[stats].type
            if (not current.attrs["use_mean"] and current.attrs["axis"] in (-1, 1)
                    and not current.attrs.get("input_dtype") and not current.attrs.get("output_dtype")
                    and not has_ops(current.attrs)
                    and _complete_norm_rows(module, current, raw, scale, bias)
                    and isinstance(partial, DistributedType) and partial.partial is not None
                    and partial.placement == current.type.placement
                    and tuple(partial.partial.axes) == tuple(range(len(partial.placement.hierarchy)))
                    and scalar_row(partial) == (DType.FLOAT32, (1, 1, 1))):
                return current.id, tuple(views)
            break
        if len(current.inputs) != 1 or current.op == "distributed.boxing":
            break
        source = module.node_map[current.inputs[0]]
        if not is_projection_view(source, current):
            break
        views.append(current.id)
        current = source
    return None, ()


def _complete_norm_rows(module, norm, raw, *affine):
    row = scalar_row(norm.type)
    if row is None:
        return False
    dtype, shape = row
    if dtype != DType.BFLOAT16 or len(shape) != 2 or shape[0] != 1:
        return False
    raw_type = module.node_map[raw].type
    affine_types = tuple(module.node_map[value].type for value in affine)
    return (
        scalar_row(raw_type) == (DType.BFLOAT16, shape)
        and all(scalar_row(value) == (DType.BFLOAT16, shape[1:]) for value in affine_types)
        and all(isinstance(value, DistributedType) and all_broadcast(value) and value.placement == norm.type.placement
                for value in (norm.type, raw_type, *affine_types))
    )

def _supports_packed_descriptor_tiles(
    node: Node,
    module,
    *,
    block_k,
    tile_n,
    affine_rhs: bool = False,
    allow_output_tail: bool = False,
) -> bool:
    """Prove that each packed descriptor issue names one affine rectangle."""

    if (
        node.op != 'ftt.packed_matmul'
        or not isinstance(block_k, int)
        or isinstance(block_k, bool)
        or not isinstance(tile_n, int)
        or isinstance(tile_n, bool)
        or block_k <= 0
        or tile_n <= 0
    ):
        return False
    lhs = module.node_map[node.inputs[0]].type
    rhs = module.node_map[node.inputs[1]].type
    output = node.type
    lhs_type = logical_type(lhs)
    rhs_type = logical_type(rhs)
    output_type = logical_type(output)
    if (
        not isinstance(lhs_type, TensorType)
        or not isinstance(output_type, TensorType)
        or not isinstance(rhs_type, TensorType)
        or not isinstance(rhs_type.dtype, VectorType)
        or rhs_type.dtype.lanes != (8, 2, 8)
    ):
        return False
    if affine_rhs:
        # An owner table encodes RHS global strides. LHS and result use the
        # ordinary scalar local-shard address mapper, not TMA descriptors.
        if not all(_axis_has_affine_local_order(rhs, axis) for axis in range(rhs_type.rank)):
            return False
    elif not all((
        _axis_has_contiguous_local_order(lhs, lhs_type.rank - 1),
        _axis_has_contiguous_local_order(rhs, rhs_type.rank - 2),
        _axis_has_contiguous_local_order(rhs, rhs_type.rank - 1),
        _axis_has_contiguous_local_order(output, output_type.rank - 1),
    )):
        return False
    local_k = _local_scalar_last_axis_extent(lhs)
    local_n = _local_scalar_last_axis_extent(output)
    return (
        local_k is not None
        and local_n is not None
        and local_k >= block_k
        and local_n >= tile_n
        and local_k % block_k == 0
        and (allow_output_tail or local_n % tile_n == 0)
    )






@lru_cache(maxsize=1024)
def _axis_has_affine_local_order(value, axis: int) -> bool:
    if not isinstance(value, DistributedType):
        return True
    return all(
        local_shard_descriptor(value, owner).axes[axis].affine_stride is not None
        for owner in product(*(range(extent) for extent in value.placement.hierarchy))
    )


def _axis_has_contiguous_local_order(value, axis: int) -> bool:
    if not isinstance(value, DistributedType):
        return True
    policy = value.axis_policies[axis]
    return isinstance(policy, SBPBroadCast) or (
        isinstance(policy, SBPSplit) and policy.is_contiguous
    )


def _local_scalar_last_axis_extent(value) -> int | None:
    logical = logical_type(value)
    if not isinstance(logical, TensorType):
        return None
    shape = local_shape(value) if isinstance(value, DistributedType) else logical.shape
    if not shape or not shape[-1].is_fixed:
        return None
    return shape[-1].fixed_value * _last_axis_lane_count(logical)


class MatMulNormStatsCandidateProvider:
    """Select a direct multi-result projection/residual/statistics kernel."""

    op_names = frozenset({"ftt.matmul_norm_stats"})

    def propose(
        self,
        node: Node,
        context: TritonCandidateContext,
    ) -> TritonCandidateProposal | None:
        result_type = node.type
        output_type = logical_type(result_type)
        if (
            not isinstance(output_type, TupleType)
            or len(output_type.fields) != 2
            or not isinstance(output_type.fields[0], TensorType)
            or _scalar_dtype(output_type.fields[0]) not in {DType.BFLOAT16, DType.FLOAT32}
            or bool(node.attrs["use_mean"])
        ):
            return None
        value_type = output_type.fields[0]
        axis = int(node.attrs["axis"])
        axis = axis + value_type.rank if axis < 0 else axis
        if axis != value_type.rank - 1:
            return None
        lhs = context.module.node_map[node.inputs[0]]
        rhs = context.module.node_map[node.inputs[1]]
        rhs_layout = node.attrs.get("rhs_layout")
        if rhs_layout is None:
            matmul_attrs = {
                "transpose_a": bool(node.attrs["transpose_a"]),
                "transpose_b": bool(node.attrs["transpose_b"]),
                **({"output_data_type": node.attrs["output_data_type"]} if "output_data_type" in node.attrs else {}),
                **({"reduction_order": node.attrs["reduction_order"]} if "reduction_order" in node.attrs else {}),
            }
            matmul_type = MatMul.infer_type((lhs, rhs), matmul_attrs)
            synthetic_op = MatMul.op_name
            input_kind = "logical"
            packed_layout = None
        elif rhs_layout == "k_major":
            none = Node("<none>", "builtin.none", (), NoneType())
            matmul_attrs = {
                "fused_reduce": False,
                "output_data_type": node.attrs.get("output_data_type", DType.BFLOAT16),
                "rhs_layout": "k_major",
                "reduction_order": node.attrs.get("reduction_order", "relaxed"),
            }
            matmul_type = PackedMatMul.infer_type(
                (lhs, rhs, none, none), matmul_attrs
            )
            rhs_type = logical_type(rhs.type)
            if (
                not isinstance(rhs_type, TensorType)
                or not isinstance(rhs_type.dtype, VectorType)
                or len(rhs_type.dtype.lanes) != 3
            ):
                return None
            n_vector, k_pack, k_vector = rhs_type.dtype.lanes
            packed_layout = k_major_layout_name(
                n_vector, k_pack * k_vector
            )
            synthetic_op = PackedMatMul.op_name
            input_kind = "packed"
        else:
            return None
        vector_metadata = {
            **dict(node.metadata),
            **dict(node.metadata.get("matmul_vectorization", {})),
        }
        synthetic = Node(
            node.id,
            synthetic_op,
            node.inputs[:2],
            matmul_type,
            node.effect,
            matmul_attrs,
            vector_metadata,
        )
        vector_contract = vectorization_contract(synthetic)
        distribution_contract = dense_matmul_distribution_contract(
            synthetic, context.module
        )
        residual_add = node.metadata.get("residual_add")
        residual_input = node.metadata.get("residual_input")
        norm_consumer = node.metadata.get("norm_consumer")
        # This explicit two-result op computes projection/add/statistics, not
        # NormApply. The later consumer's vector schedule is not its ABI and
        # cannot veto an otherwise legal local epilogue (or be silently fused).
        fused_vectors = consumed_vector_contracts(
            context.module,
            {
                "residual_add": (residual_add, "axes"),
                "norm": (norm_consumer, "reduction_axis"),
            },
        ) if all(isinstance(value, str) and value in context.module.node_map
                 for value in (residual_add, norm_consumer)) else None
        input_type = logical_type(lhs.type)
        reduction_extent = (
            input_type.shape[-1].fixed_value
            if isinstance(input_type, TensorType) and input_type.shape[-1].is_fixed
            else None
        )

        output_extent = _local_scalar_last_axis_extent(matmul_type)
        owner_count = _output_partition_owner_count(matmul_type)
        if (
            not isinstance(result_type, TupleType)
            or promoted_projection_type(matmul_type, result_type.fields[0]) != result_type.fields[0]
        ):
            return None
        stats_type = result_type.fields[1]
        output_partition_axes = _local_norm_stats_partition_axes(
            matmul_type, stats_type
        )
        if output_partition_axes is None:
            return None
        owner_partial_fast_path = (
            isinstance(matmul_type, DistributedType)
            and owner_count == prod(matmul_type.placement.hierarchy)
            and output_partition_axes
            == tuple(range(matmul_type.placement.rank))
        )

        applicable = _dense_statistics_predicate(
            node, lhs, context, owner_partial_fast_path, reduction_extent, output_extent, input_kind, synthetic
        )

        candidates = tuple(
            _configure_dense_implementation(
                context,
                implementation,
                vector_contract,
                distribution_contract,
                semantic_parameters={
                    "epilogue": "residual_norm_stats",
                    **(
                        {"packed_layout": packed_layout}
                        if packed_layout is not None else {}
                    ),
                    "residual_add": residual_add,
                    "residual_input": residual_input,
                    "norm_consumer": norm_consumer,
                    "projection_adapters": tuple(
                        node.metadata.get("projection_adapters", ())
                    ),
                    "consumed_vector_contracts": fused_vectors or {},
                    "explicit_results": ("value", "norm_stats"),
                    "owner_count": owner_count,
                    "statistics_kind": str(
                        implementation.contract["statistics_kind"]
                    ),
                    "output_partition_axes": output_partition_axes,
                },
                facts={
                    "projection_result_single_use": True,
                    "materializes_residual": True,
                    "explicit_norm_stats_result": True,
                },
            )
            for implementation in context.implementations(
                "dense_matmul",
                node=node,
                input_kind=input_kind,
                epilogue="residual_norm_stats",
                vectorization_kind=vector_contract["kind"],
                distribution_kind=distribution_contract["kind"],
            )
            if applicable(implementation)
        )
        if not candidates:
            return None
        return TritonCandidateProposal(
            candidates,
            context.choose_default("dense_matmul", candidates, node=node),
        )


def _dense_statistics_predicate(
    node, lhs, context, owner_partial_fast_path, reduction_extent, output_extent, input_kind, synthetic
):
    def applicable(implementation) -> bool:
        if (not _supports_reduction_order(implementation, node.attrs)
                or not _supports_local_rows(implementation, lhs.type)):
            return False
        if not _supports_lhs_staging(implementation, lhs.type):
            return False
        if implementation.parameters.get("lhs_copy_kind") == "prefer_async":
            backing = lhs
            while backing.op == "distributed.sharded_view":
                backing = context.module.node_map[backing.inputs[0]]
            if backing.op == "builtin.var":
                return False
        # This op fuses a projection, so it reaches the same
        # `host_tensor_descriptor` implementations the plain dense_matmul
        # provider does and owes the weight the same storage rule: a single
        # canonical map would oblige every chip to hold the whole weight.
        if not supports_descriptor_weight_storage(
            implementation, context.module.node_map[node.inputs[1]].type
        ):
            return False
        statistics_kind = implementation.contract.get("statistics_kind")
        if statistics_kind == "owner_partial":
            if not owner_partial_fast_path:
                return False
        elif statistics_kind != "local_shard":
            return False
        block_k = implementation.parameters.get("block_k")
        tile_n = implementation.parameters.get("tile_n")
        full_tiles = (
            reduction_extent is not None
            and isinstance(block_k, int)
            and reduction_extent % block_k == 0
            and output_extent is not None
            and isinstance(tile_n, int)
            and output_extent % tile_n == 0
        )
        if not implementation.contract.get(
            "requires_full_reduction_tiles", False
        ):
            full_tiles = True
        if not full_tiles:
            return False
        min_reduction_tiles = implementation.contract.get("min_reduction_tiles")
        if min_reduction_tiles is not None and (
            reduction_extent is None or reduction_extent < block_k * min_reduction_tiles
        ):
            return False
        affine_rhs = implementation.contract.get("requires_affine_local_tiles", False)
        if not (implementation.contract.get("requires_contiguous_local_tiles", False) or affine_rhs):
            return True
        descriptor_proof = (
            _supports_packed_descriptor_tiles
            if input_kind == "packed"
            else _supports_contiguous_descriptor_tiles
        )
        return descriptor_proof(
            synthetic,
            context.module,
            block_k=block_k,
            tile_n=tile_n,
            **({"affine_rhs": affine_rhs} if input_kind == "packed" else {}),
        )

    return applicable




def _supports_lhs_staging(implementation, value_type) -> bool:
    """Check a bounded Shared LHS resource against scalar local capacity."""

    capacity = implementation.parameters.get("lhs_stage_extent")
    if capacity is None:
        return True
    pipeline = implementation.transfer_pipeline
    if pipeline is not None and pipeline.consumer_shared_workspace_indices:
        lhs_workspace = implementation.shared_workspaces[pipeline.consumer_shared_workspace_indices[0]]
        if _scalar_dtype(logical_type(value_type)) != lhs_workspace.type.dtype:
            return False
    extent = _local_scalar_last_axis_extent(value_type)
    if implementation.parameters.get("lhs_copy_kind") in {"async", "prefer_async"}:
        from flagmega.codegen.triton.layout.row_transfer import has_full_static_rows

        tile = implementation.parameters.get("lhs_copy_tile")
        if (not isinstance(tile, int) or isinstance(tile, bool) or tile <= 0
                or extent is None or extent % tile or not has_full_static_rows(value_type)):
            return False
    return (
        isinstance(capacity, int)
        and not isinstance(capacity, bool)
        and capacity > 0
        and extent is not None
        and 0 < extent <= capacity
    )


def _output_partition_owner_count(value_type) -> int:
    if not isinstance(value_type, DistributedType):
        return 1
    policy = value_type.axis_policies[-1]
    if not isinstance(policy, SBPSplit):
        return 1
    result = 1
    for axis in policy.hierarchy_axes:
        result *= value_type.placement.hierarchy[axis]
    return result


def _local_norm_stats_partition_axes(value_type, stats_type) -> tuple[int, ...] | None:
    """Validate the local-shard statistics contract of a direct GEMV.

    A normal kernel computes only the local output shard.  Consequently its
    square sum is materialized when N is broadcast, or is Sum-partial over
    exactly the placement axes that partition N.  This is the same generic
    local-buffer contract used by nncase's PackedMatMulNormStats TIR and does
    not depend on a model shape or target architecture.
    """

    if not isinstance(value_type, DistributedType):
        return () if not isinstance(stats_type, DistributedType) else None
    if (
        not isinstance(stats_type, DistributedType)
        or stats_type.placement != value_type.placement
    ):
        return None
    output_policy = value_type.axis_policies[-1]
    if isinstance(output_policy, SBPBroadCast):
        axes: tuple[int, ...] = ()
    elif isinstance(output_policy, SBPSplit):
        axes = tuple(output_policy.hierarchy_axes)
    else:
        return None
    partial = stats_type.partial
    if not axes:
        return () if partial is None else None
    if (
        partial is None
        or partial.reduce_op is not ReduceOp.SUM
        or tuple(partial.axes) != axes
    ):
        return None
    return axes


def _configure_dense_implementation(
    context,
    implementation,
    vector_contract,
    distribution_contract,
    *,
    semantic_parameters=None,
    facts=None,
):
    tile_n = int(implementation.parameters["tile_n"])
    lane_count = int(vector_contract["lane_count"])
    if vector_contract["kind"] != "scalar" and tile_n % lane_count:
        raise ValueError(
            f"Dense implementation {implementation.id!r} tile_n={tile_n} does not "
            f"preserve vector lane group {lane_count}."
        )
    parameters = dict(semantic_parameters or {})
    parameters["distribution_schedule"] = dict(distribution_contract)
    parameters["vector_schedule"] = configured_vector_schedule(
        vector_contract,
        lowering="output_tile",
        tile_n=tile_n,
    )
    return context.configure_implementation(
        implementation,
        semantic_parameters=parameters,
        facts=facts,
    )


def _scalar_dtype(value: TensorType):
    return value.dtype.elem_type if isinstance(value.dtype, VectorType) else value.dtype


def _last_axis_lane_count(value: TensorType) -> int:
    if not isinstance(value.dtype, VectorType):
        return 1
    # PackedMatMul carries its one output-N lane in the last physical axis.
    return value.dtype.lane_count


__all__ = [
    "DenseMatmulCandidateProvider",
    "MatMulNormStatsCandidateProvider",
    "supports_descriptor_weight_storage",
]
