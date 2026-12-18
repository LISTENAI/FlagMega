# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Dense MatMul+GLU candidates from a target-owned implementation catalog."""

from __future__ import annotations

from flagmega.abi.package.vectorization import consumed_vector_contracts
from flagmega.codegen.triton.candidates.core import TritonCandidateContext, TritonCandidateProposal
from flagmega.dialects.hardware.nvidia.sm90.ops.dense_projection import (
    _axis_has_contiguous_local_order as _axis_has_contiguous_local_order,
)
from flagmega.dialects.hardware.nvidia.sm90.ops.dense_projection import (
    _is_k_major_weight as _is_k_major_weight,
)
from flagmega.dialects.hardware.nvidia.sm90.ops.dense_projection import (
    _local_scalar_last_axis_extent,
    dense_glu_implementation_applicable,
)
from flagmega.dialects.hardware.nvidia.sm90.ops.dense_projection import (
    _supports_packed_contiguous_descriptor_tiles as _supports_packed_contiguous_descriptor_tiles,
)
from flagmega.errors import IRSchemaError as IRSchemaError
from flagmega.ir import (
    DistributedType as DistributedType,
)
from flagmega.ir import (
    Node,
    logical_type,
)
from flagmega.ir import (
    TensorType as TensorType,
)
from flagmega.ir import (
    VectorType as VectorType,
)
from flagmega.ir.ops.tensors.k_major import parse_k_major_layout as parse_k_major_layout
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, effective_execution_mesh
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
from flagmega.ir.types.distributed_type import SBPBroadCast as SBPBroadCast
from flagmega.ir.types.distributed_type import SBPSplit as SBPSplit
from flagmega.ir.types.distributed_type import local_shape as local_shape


class DenseMatmulGluCandidateProvider:
    op_names = frozenset({"nn.dense_matmul_glu", "nn.packed_dense_matmul_glu"})

    def propose(
        self,
        node: Node,
        context: TritonCandidateContext,
    ) -> TritonCandidateProposal | None:
        packed = node.op == "nn.packed_dense_matmul_glu"
        packed_layout = str(node.attrs.get("packed_layout", ""))
        contract = {
            "input_kind": "packed" if packed else "logical",
            "fusion": "none",
        }
        if packed:
            contract["packed_layout"] = packed_layout
        dynamic = effective_execution_mesh(context.module, node) == ExecutionMesh.dynamic()
        variants = []
        for impl in context.implementations("dense_matmul_glu", node=node, **contract):
            task_launch = impl.contract.get("supports_task_launch_recipe", False)
            if task_launch != dynamic or not dense_glu_implementation_applicable(node, context.module, impl):
                continue
            semantic = {"packed_layout": packed_layout} if packed else {}
            if task_launch:
                value = logical_type(context.module.node_map[node.inputs[0]].type)
                if not value.shape[0].is_fixed or value.shape[0].fixed_value != 1:
                    continue
                width = _local_scalar_last_axis_extent(node.type)
                semantic["task_mapping"] = TaskLaunchRecipe(width, impl.parameters["tile_n"], "ordinary").to_data()
            variants.append(context.configure_implementation(impl, semantic_parameters=semantic))
        variants = tuple(variants)

        def applicable(implementation) -> bool:
            return dense_glu_implementation_applicable(node, context.module, implementation)

        norm_match = context.norm_consumer_matches.get(node.id)
        norm_vectors = (
            None
            if norm_match is None
            else consumed_vector_contracts(
                context.module,
                {"input_norm": (norm_match.producer, "reduction_axis")},
            )
        )
        if (
            packed
            and norm_match is not None
            and norm_vectors is not None
            and context.is_reusable(node)
        ):
            variants += tuple(
                context.configure_implementation(
                    implementation,
                    semantic_parameters={
                        "packed_layout": packed_layout,
                        "input_norm_fusion": "consumer_local_staging",
                        "input_norm": norm_match.producer,
                        "input_norm_weight": norm_match.weight,
                        "input_norm_epsilon": norm_match.epsilon,
                        "input_norm_weight_bias": norm_match.weight_bias,
                        **(
                            {"input_norm_stats": norm_match.stats}
                            if norm_match.stats is not None else {}
                        ),
                        "consumed_vector_contracts": norm_vectors,
                    },
                    facts={
                        "requires_reusable_function": True,
                        "norm_result_single_use": True,
                        "materializes_input_norm": False,
                    },
                )
                for implementation in context.implementations(
                    "dense_matmul_glu",
                    node=node,
                    input_kind="packed",
                    fusion="input_norm",
                    packed_layout=packed_layout,
                )
                if applicable(implementation)
            )
        if not variants:
            return None
        return TritonCandidateProposal(
            variants,
            context.choose_default("dense_matmul_glu", variants, node=node),
        )


__all__ = ["DenseMatmulGluCandidateProvider"]
