# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Target-independent semantic TIR proposals for decomposed attention ops."""

from __future__ import annotations

from flagmega.codegen.triton.candidates.core import TritonCandidateContext, TritonCandidateProposal
from flagmega.ir import Candidate, Node
from flagmega.ir.schemas.execution_mesh import (
    ExecutionMesh,
    ExecutionMeshKind,
    effective_execution_mesh,
    node_execution_mesh,
)
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
from flagmega.ir.types.distributed_inference import tensor_of


class AttentionPrimitiveSemanticTIRCandidateProvider:
    """Keep attention decomposition semantic until microkernel selection.

    The graph has already been schema-checked by each operation definition.
    This provider intentionally contributes no physical schedule parameters;
    targets may implement the same semantic operations with different kernel
    families without changing importer, rewrite, or pass behavior.
    """

    op_names = frozenset({
        "nn.rotary_embedding",
        "nn.rope",
        "nn.update_paged_attention_kv_cache",
        "nn.update_paged_attention_kv_cache_pair",
        "nn.qsa_indexer",
        "nn.ple_gate",
        "nn.ple_short_conv",
        "nn.ple_grouped_gate",
        "nn.ple_gated_norm",
        "nn.dsa_indexer",
        "nn.dsa_paged_attention",
        "nn.dsa_paged_attention_gated",
        "nn.rms_norm_rope",
        "ftt.vectorized_rope"})

    def propose(
        self,
        node: Node,
        context: TritonCandidateContext,
    ) -> TritonCandidateProposal | None:
        if node.op not in self.op_names:
            return None
        if node.op in {"nn.ple_short_conv", "nn.ple_grouped_gate", "nn.ple_gated_norm"}:
            mesh = effective_execution_mesh(context.module, node)
            if mesh is not None and mesh.kind is ExecutionMeshKind.DYNAMIC:
                family = node.op.split(".", 1)[1]
                candidates = tuple(
                    context.configure_implementation(impl, semantic_parameters={
                        "task_mapping": ple_task_recipe(
                            family, context.module.node_map[node.inputs[0]].type, impl.parameters,
                        ).to_data(),
                    })
                    for impl in context.implementations(family, mode="decode")
                    if impl.facts.get("independent_ple_tasks")
                )
                if candidates:
                    return TritonCandidateProposal(candidates, context.choose_default(family, candidates, node=node))
        whole_head = node_execution_mesh(node) == ExecutionMesh.fixed((1,), axes=("b",))
        if whole_head and node.op in {"nn.dsa_paged_attention", "nn.dsa_paged_attention_gated", "nn.rms_norm_rope"}:
            family = "rms_norm_rope" if node.op == "nn.rms_norm_rope" else "dsa_paged_attention"
            implementations = context.implementations(family, mode="decode")
            optimized = tuple(impl for impl in implementations if impl.matches_whole_head_domain(node, context.module))
            if optimized:
                allowed = optimized
                if node.op == "nn.dsa_paged_attention":
                    allowed += tuple(impl for impl in implementations if not impl.facts.get("whole_head_cta"))
                candidates = tuple(context.configure_implementation(impl) for impl in allowed)
                return TritonCandidateProposal(candidates, context.choose_default(family, candidates, node=node))
        candidate = Candidate(f"semantic.{node.op}", {}, {})
        return TritonCandidateProposal(
            (candidate,), candidate.id, selection_kind="semantic_tir"
        )


def ple_task_recipe(family, first_input_type, parameters):
    shape = tuple(dim.fixed_value for dim in tensor_of(first_input_type).shape)
    if family == "ple_short_conv":
        return TaskLaunchRecipe(shape[-1], parameters["channel_tile"], "ordinary")
    return TaskLaunchRecipe(shape[0] * shape[1], 1, "ordinary")


__all__ = ["AttentionPrimitiveSemanticTIRCandidateProvider"]
