# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""One CTA groups a prefill chunk's routes by expert."""

from flagmega.codegen.triton.candidates.core import _default_proposal
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe


class GroupRoutesCandidateProvider:
    op_names = frozenset({"nn.group_routes"})

    def propose(self, node, context):
        return _default_proposal(context, node, "staged_routing", tuple(
            context.configure_implementation(impl, semantic_parameters={
                "task_mapping": TaskLaunchRecipe(1, 1, "ordinary").to_data()})
            for impl in context.implementations("staged_routing") if impl.variant == "group_routes"))
