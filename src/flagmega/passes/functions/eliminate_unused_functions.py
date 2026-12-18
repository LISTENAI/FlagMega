# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Remove graph functions and expressions unreachable from the module entry."""

from __future__ import annotations

from dataclasses import replace

from flagmega.ir import IRModule
from flagmega.ir.core.graph_walk import function_nodes, reachable_functions


def remove_unused_functions(module: IRModule) -> IRModule:
    """Keep exactly the graph program reachable from ``module.entry``.

    This is the flat-IR counterpart of nncase ``RemoveUnusedFunctions``.  A
    FlagMega module has one executable entry; graph functions not referenced
    by that entry and nodes not belonging to a retained function are dead
    program state, not independent compilation roots.

    Prim/execution functions are deliberately left alone.  This pass runs in
    high-level AutoPacking before those function kinds are materialized, and
    silently guessing their later reachability here would mix graph and TIR
    ownership rules.
    """

    functions = reachable_functions(module)
    live_nodes = {
        node.id
        for function in functions
        for node in function_nodes(module, function)
    }
    nodes = tuple(node for node in module.nodes if node.id in live_nodes)
    points = tuple(
        point
        for point in module.selection_points
        if point.owner is None or point.owner in live_nodes
    )
    point_ids = {point.id for point in points}
    selections = tuple(
        record
        for record in module.selections
        if record.point_id in point_ids
    )

    if (
        nodes == module.nodes
        and functions == module.functions
        and points == module.selection_points
        and selections == module.selections
    ):
        return module
    return replace(
        module,
        nodes=nodes,
        functions=functions,
        selection_points=points,
        selections=selections,
    )


__all__ = ["remove_unused_functions"]
