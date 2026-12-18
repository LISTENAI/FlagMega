# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Select and apply the FTT paged-attention split."""

from dataclasses import replace

from flagmega.contracts.target import Target
from flagmega.dialects.ftt.rules.decompose_paged_attention import (
    decompose_paged_attention_rule,
    paged_attention_split_plan,
    paged_attention_work,
)
from flagmega.ir import IRModule
from flagmega.ir.schemas.execution_mesh import (
    ExecutionMesh,
    effective_execution_mesh,
    placement_for_execution_mesh,
    with_execution_mesh,
)
from flagmega.ir.schemas.paged_attention_layout import ordinary_paged_attention_supported
from flagmega.rules import DataflowRewriter


def decompose_paged_attention(module: IRModule, target: Target) -> IRModule:
    if module.metadata.get("single_gpu_ordinary_decode"):
        # The ordinary variant publishes invocation-local partials between
        # launches, independent of the physical distribution hierarchy.
        def ordinary_split(node):
            if node.op != "nn.paged_attention" or not ordinary_paged_attention_supported(node, module):
                return node
            node = with_execution_mesh(node, ExecutionMesh.fixed((1,)))
            return replace(node, op="ftt.paged_attention_split",
                           attrs={**node.attrs, "probability_rounding": "none"},
                           metadata={**node.metadata, "kernel_program_kind": "ordinary"})

        nodes = tuple(map(ordinary_split, module.nodes))
        metadata = dict(module.metadata)
        if any(node.op == "nn.paged_attention" or (
                node.op.startswith(("math.", "nn.", "ftt.", "tensors."))
                and (
                    node.metadata.get("kernel_program_kind", module.metadata.get("kernel_program_kind")) == "persistent"
                    or (mesh := effective_execution_mesh(module, node)) is not None
                    and mesh.fixed_size is not None
                    and mesh.fixed_size > 1
                )
            )
            for node in nodes
        ):
            metadata.pop("single_gpu_ordinary_decode")
        module = replace(module, nodes=nodes, metadata=metadata)
    # The split count is a property of the attention work (context geometry and
    # the GQA group), not of the mesh shape; the mesh only says which split
    # counts are expressible.
    work = paged_attention_work(module)
    if work is None:
        # No paged attention in this module, so there is no attention work to
        # plan a split for and the rule would match nothing.
        return module
    placements = target.distributed_placements(module)
    def plan(node):
        mesh = effective_execution_mesh(module, node)
        domains = tuple(placement_for_execution_mesh(placement, mesh) for placement in placements)
        unit_block_axes = tuple(index for index in range(domains[0].rank)
                                if all(index < domain.rank and domain.is_physical_block_axis(index)
                                       and domain.physical_level_size("b") == 1 for domain in domains))
        if unit_block_axes:
            # The sole physical owner computes the full causal prefix.
            return unit_block_axes[0], 1
        machine_plan = getattr(getattr(target, "machine", None), "paged_attention_split_plan", None)
        plan = machine_plan(module, domains) if machine_plan is not None else None
        return plan if plan is not None else paged_attention_split_plan(domains, work)

    return DataflowRewriter((decompose_paged_attention_rule(plan_for_node=plan), )).rewrite(module)
