# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from flagmega.abi.package.vectorization import (
    ELEMENTWISE_OP_NAMES,
    NATIVE_ELEMENTWISE_OP_NAMES,
    configured_vector_schedule,
    vectorization_contract,
)
from flagmega.codegen.triton.candidates.core import TritonCandidateContext, TritonCandidateProposal, _default_proposal
from flagmega.codegen.triton.families.fixed_tensor_tiles import uses_fixed_tensor_tiles
from flagmega.codegen.triton.layout.single_owner import corex_elementwise_recipe, corex_g32_diagnostic
from flagmega.ir import Node
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, ExecutionMeshKind, effective_execution_mesh


class ElementwiseCandidateProvider:
    op_names = ELEMENTWISE_OP_NAMES | NATIVE_ELEMENTWISE_OP_NAMES

    def propose(self, node: Node, context: TritonCandidateContext) -> TritonCandidateProposal | None:
        contract = vectorization_contract(node)
        semantic_op = _elementwise_semantic_op(node)
        mesh = effective_execution_mesh(context.module, node)
        dynamic = mesh is not None and mesh.kind is ExecutionMeshKind.DYNAMIC
        fixed = uses_fixed_tensor_tiles(node, context)
        corex_eligible = (
            not dynamic
            and not fixed
            and corex_g32_diagnostic(context)
            and node.metadata.get("kernel_program_kind") in (None, "ordinary")
            and mesh in (None, ExecutionMesh.fixed((1,)))
        )
        input_types = tuple(context.module.node_map[value].type for value in node.inputs) if corex_eligible else ()
        candidates = []
        for implementation in context.implementations(
            "elementwise",
            semantic_op=semantic_op,
            vectorization_kind=contract["kind"],
        ):
            schedule = _elementwise_vector_schedule(contract, implementation.parameters)
            recipe = (
                corex_elementwise_recipe(
                    semantic_op,
                    node.type,
                    input_types,
                    contract,
                    int(schedule["physical"]["elements_per_program"]),
                )
                if corex_eligible
                else None
            )
            candidates.append(
                context.configure_implementation(
                    implementation,
                    semantic_parameters={
                        "vector_schedule": schedule,
                        **({"fixed_tensor_tile": 1024} if fixed else {}),
                        **({'task_mapping': {
                            'schema': 'flagmega.independent-linear-tiles/v1',
                            'program_kind': node.metadata.get('kernel_program_kind', 'ordinary'),
                            'max_ctas': node.metadata.get('kernel_max_ctas'),
                            'ctas_per_sm': node.metadata.get('kernel_ctas_per_sm', 1),
                        }} if dynamic else {}),
                        **(
                            {
                                "corex_elementwise_tiles": True,
                                "task_mapping": recipe.to_data(),
                            }
                            if recipe is not None
                            else {}
                        ),
                    },
                )
            )
        return _default_proposal(context, node, "elementwise", tuple(candidates))


def _elementwise_semantic_op(node: Node) -> str:
    if node.op == "math.vectorized_binary":
        return f"math.{node.attrs['binary_op']}"
    if node.op == "math.vectorized_unary":
        return f"math.{node.attrs['unary_op']}"
    if node.op == 'ftt.vectorized_cast':
        return "tensors.cast"
    return node.op


def _elementwise_vector_schedule(contract, parameters):
    if contract["kind"] == "scalar":
        elements = int(parameters["elements_per_program"])
    else:
        elements = int(contract["lane_count"]) * int(parameters["vector_groups"])
        # Triton tensor ranges require a power-of-two scalar tile. The lane
        # representation itself need not have a power-of-two payload; address
        # each scalar using its full lane coordinate and mask the final tile.
        elements = 1 << (elements - 1).bit_length()
    return configured_vector_schedule(
        contract,
        lowering="packed_axes",
        elements_per_program=elements,
    )
