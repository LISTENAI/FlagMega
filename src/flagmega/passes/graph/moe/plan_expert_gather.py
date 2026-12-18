# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Place route selection before the shared expert so gather can overlap it."""

from dataclasses import replace

from flagmega.errors import IRVerificationError
from flagmega.ir import verify_module


def schedule_expert_gather(module):
    nodes = module.node_map
    indices = {node.id: i for i, node in enumerate(module.nodes)}
    insertions = {}
    moved = set()
    for gather in module.nodes:
        if gather.op != "nn.routed_experts_gather" or gather.attrs.get("gate_weight_encoding") != "NVFP4":
            continue
        gate = f"layer_{gather.attrs['layer_id']}_shared_gate_up"
        if gate not in indices and f"{gate}.packed" in indices:
            gate = f"{gate}.packed"
        if gate not in indices:
            raise IRVerificationError(
                "Concurrent expert gather requires a corresponding shared gate/up.", node_id=gather.id,
            )
        start, end = indices[gate], indices[gather.id]
        if end < start:
            continue
        if any(not node.effect.is_pure for node in module.nodes[start:end + 1]):
            raise IRVerificationError(
                "Concurrent expert gather would cross an observable graph effect.", node_id=gather.id,
            )
        pending = [gather.id]
        before_shared = set()
        while pending:
            value = pending.pop()
            if indices[value] < start or value in before_shared:
                continue
            before_shared.add(value)
            pending.extend(nodes[value].inputs)
        if gate in before_shared or moved & before_shared:
            raise IRVerificationError("Concurrent expert gather has a shared branch dependency.", node_id=gather.id)
        moved.update(before_shared)
        insertions[gate] = tuple(nodes[value] for value in sorted(before_shared, key=indices.__getitem__))
    return verify_module(replace(module, nodes=tuple(
        ordered for node in module.nodes if node.id not in moved
        for ordered in (*insertions.get(node.id, ()), node))))
