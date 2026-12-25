# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Candidates of the joined per-token steps of a prefill chunk."""

from flagmega.codegen.triton.candidates.core import _default_proposal
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, effective_execution_mesh
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
from flagmega.ir.types.distributed_inference import tensor_of


class TokenRowsCandidateProvider:
    _implementations = {
        "nn.query_norm_rope_rows": ("rms_norm_rope", "query_norm_rope"),
        "nn.gated_attention_rows": ("paged_attention_gated_combine", "gated_attention"),
        "nn.gate_dot_rows": ("hyper_inject", "gate_dot"),
    }
    op_names = frozenset(_implementations)

    def propose(self, node, context):
        if effective_execution_mesh(context.module, node) != ExecutionMesh.dynamic():
            return None
        tokens = tensor_of(context.module.node_map[node.inputs[0]].type).shape[0].fixed_value
        family, variant = self._implementations[node.op]
        return _default_proposal(context, node, family, tuple(
            context.configure_implementation(impl, semantic_parameters={"task_mapping": TaskLaunchRecipe(
                tokens // impl.parameters["tokens_per_cta"], 1, "ordinary").to_data()})
            for impl in context.implementations(family) if impl.variant == variant))
