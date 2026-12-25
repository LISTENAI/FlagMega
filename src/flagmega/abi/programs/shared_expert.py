# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify the shared-expert fork against the compact MLP and its physical frames."""

from flagmega.abi.programs.dependencies import verify_program_dependencies
from flagmega.abi.programs.routed_experts import COMPACT_GROUPED_FORK, COMPACT_GROUPED_GRIDS
from flagmega.errors import CodegenError
from flagmega.ir.core.graph_walk import function_nodes
from flagmega.ir.schemas.states.speculative_verify import compact_shared_expert_regions


def shared_expert_launch_options(module, launches, runtime_binding):
    if module.metadata.get("compact_shared_expert_overlap") is not True:
        return {}
    regions = {
        router: (routing, shared, routed, inject)
        for function in module.functions
        for router, routing, shared, routed, inject in compact_shared_expert_regions(
            module, function_nodes(module, function)
        )
    }
    if not regions:
        return {}

    options = {}
    proof = []
    previous_join = []
    for index, launch in enumerate(launches):
        calls = tuple(launch.get("calls", ()))
        if len(calls) != 1 or calls[0] not in regions:
            continue
        router, = calls
        routing, shared, routed, inject = regions[router]
        # The residual kernel consumes weighted parts directly, so the last
        # standalone combine is absent.
        phase_count = len(COMPACT_GROUPED_GRIDS) - 1
        expected = (router, routing, *shared, *((routed,) * phase_count), inject)
        entries = launches[index:index + len(expected)]
        path = tuple(launch["call_path"])
        if (tuple(tuple(entry["calls"]) for entry in entries) != tuple((call,) for call in expected)
                or any(tuple(entry["call_path"]) != path or entry["invocation_kind"] != "program"
                       or entry["requires_grid_wide_sync"] for entry in entries)
                or entries[5 + COMPACT_GROUPED_FORK].get("fork_gather") is not True
                or sum(entry.get("join_gather", False) for entry in entries[5:-1]) != 1):
            raise CodegenError("Shared-expert overlap requires an isolated compact MLP invocation.")
        options[index] = {"fork_shared": True}
        for offset in range(2, 5):
            options[index + offset] = {"stream_index": 2}
        options[index + len(entries) - 1] = {"join_shared": True}

        # The existing compact gather proof orders its own stages. Treat all
        # of them as one conservative set of accesses against stream 2.
        compact_entries = (*entries[:5], entries[5], entries[-1])
        router_id, routing_id, logit_id, gate_id, down_id, routed_id, inject_id = (
            entry["symbol"] for entry in compact_entries
        )
        edges = (previous_join, [router_id], previous_join, [logit_id], [gate_id],
                 [routing_id], [routed_id, down_id])
        proof.extend({"symbol": entry["symbol"], "calls": entry["calls"], "call_path": path,
                      "depends_on": parents}
                     for entry, parents in zip(compact_entries, edges, strict=True))
        previous_join = [inject_id]
    if not proof:
        raise CodegenError("Shared-expert overlap has no corresponding launches.")
    _, completion = verify_program_dependencies(module, proof, runtime_binding, with_device_completion=True)
    if any(completion.values()):
        raise CodegenError("Shared-expert overlap cannot cross a device completion boundary.")
    return options
