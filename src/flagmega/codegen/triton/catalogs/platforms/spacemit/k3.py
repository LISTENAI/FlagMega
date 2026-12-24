# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Typed call contracts for native K3 CPU calls and buffer planning."""

from dataclasses import replace

from flagmega.abi.package.vectorization import configured_vector_schedule, vectorization_contract
from flagmega.codegen.triton.implementation import TritonImplementation, TritonImplementationModel
from flagmega.ir import Candidate, SelectionPoint

_PLANNED_OPS = frozenset({
    "math.add", "math.block_scaled_matmul", "math.div", "math.matmul", "math.mul",
    "math.reduce_sum", "math.sigmoid", "math.silu", "math.sub", "math.vectorized_binary",
    "math.vectorized_matmul", "math.vectorized_unary",
    "nn.dsa_paged_attention_gated", "nn.embedding", "nn.gdn_convolution",
    "nn.gdn_recurrent_core", "nn.greedy_sample", "nn.norm_apply", "nn.norm_stats",
    "nn.ple_gate", "nn.ple_gated_norm", "nn.ple_grouped_gate", "nn.ple_short_conv",
    "nn.update_paged_attention_kv_cache",
    "nn.qsa_indexer", "nn.rms_norm", "nn.rms_norm_rope", "nn.rotary_embedding",
    "nn.routed_bank_down", "nn.routed_bank_gate_up", "nn.staged_routing",
    "tensors.broadcast_to", "tensors.cast", "tensors.concat", "tensors.pack",
    "tensors.reshape", "tensors.slice", "tensors.unpack",
    "ftt.vectorized_cast",
    "spacemit_k3.packed_block_scaled_matmul",
    "spacemit_k3.packed_gdn_convolution",
    "spacemit_k3.packed_matmul",
    "spacemit_k3.packed_routed_bank_down",
    "spacemit_k3.packed_routed_bank_gate_up",
})


def _implementation_id(op):
    return f"tir.{op}.buffer_plan"


def bootstrap_catalog():
    return TritonImplementationModel(tuple(
        TritonImplementation(_implementation_id(op), "buffer_plan", op.split(".")[-1],
                             facts={"buffer_plan_only": True})
        for op in sorted(_PLANNED_OPS)
    ), name="spacemit-k3-native-abi/v1")


class K3BufferPlanningSelection:
    """Select only explicitly cataloged typed ABI contracts."""

    def propose(self, module, target):
        catalog = target.implementation_catalog()
        existing = {point.id for point in module.selection_points}
        points = []
        planned = set()
        for node in module.nodes:
            point_id = f"tir.{node.id}"
            if node.op not in _PLANNED_OPS or point_id in existing:
                continue
            impl = catalog.implementation(_implementation_id(node.op))
            if impl is None:
                continue
            schedule = configured_vector_schedule(vectorization_contract(node), lowering="buffer_plan")
            candidate = Candidate(impl.id, {"family": impl.family, "variant": impl.variant,
                                            "vector_schedule": schedule}, impl.facts)
            points.append(SelectionPoint(point_id, "tir", (candidate,), candidate.id, owner=node.id))
            planned.add(node.id)
        module = replace(module, nodes=tuple(
            replace(node, metadata={**node.metadata, "kernel_num_warps": 1}) if node.id in planned else node
            for node in module.nodes
        ))
        return target.add_default_selections(module, tuple(points), "Plan typed K3 calls for bufferization.",
                                             policy_version=target.policy_version)
