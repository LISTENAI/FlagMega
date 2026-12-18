# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Lifetime proof for template device counters.

A template counter (``TritonTemplateRegistry.counter_slots``) is scratch that
one kernel call claims from and returns to zero before it finishes. Two
executions of the call may reuse the counter only when every claim of the
first has completed before any block starts the second. This module proves
that from the execution IR: the call must be followed, in the same statement
sequence, by a grid-wide barrier that orders it, or run once per launch at the
top level of the entry function. Every later execution of the call -- in the
same function body, a loop iteration, another call of the function or the
next launch -- then starts after every claim of the previous one.
"""

from __future__ import annotations

from flagmega.ir import IRModule
from flagmega.ir.tir.kernels.kernel_invoke import KernelInvoke
from flagmega.ir.tir.nodes.barrier import Barrier, BarrierScope
from flagmega.ir.tir.nodes.sequential import Sequential
from flagmega.ir.tir.serde_verify.visitor import iter_tir_children

_GRID_SCOPES = frozenset({BarrierScope.CHIP, BarrierScope.DEVICE})


def _grid_wide(barrier: Barrier) -> bool:
    return barrier.scope in _GRID_SCOPES and not barrier.axis_group_axes


def _fences(barrier: Barrier, call_id: str) -> bool:
    return _grid_wide(barrier) and call_id in barrier.after


def counter_call_is_grid_fenced(module: IRModule, function_name: str, call_id: str) -> bool:
    """Whether every execution of ``call_id`` completes before its next one starts.

    True when the call is a top-level statement of the entry function (once
    per launch), or a direct statement of a sequence whose later statements
    include a chip- or device-wide barrier over the whole grid (no axis group)
    that names the call in ``after``. A call inside a pipeline stage or
    producer/consumer region, or with no such barrier, is not proven.
    """
    execution = module.execution_function_map.get(function_name)
    if execution is None:
        return False
    if function_name == module.entry and any(
            isinstance(statement, KernelInvoke) and statement.call_id == call_id
            for statement in execution.body.fields):
        # A top-level call of the entry runs once per launch; the end of the
        # launch completes it before the next launch starts.
        return True

    def visit(node) -> bool | None:
        if isinstance(node, Sequential):
            for index, statement in enumerate(node.fields):
                if isinstance(statement, KernelInvoke) and statement.call_id == call_id:
                    return any(isinstance(later, Barrier) and _fences(later, call_id)
                               for later in node.fields[index + 1:])
        for child in iter_tir_children(node):
            found = visit(child)
            if found is not None:
                return found
        return None

    return bool(visit(execution.body))


def call_writes_published_before_next_statement(module: IRModule, function_name: str, call_id: str) -> bool:
    """Whether every write of ``call_id`` is visible grid-wide before any later statement reads.

    A schedule in which blocks write rows other blocks own (the tile queue)
    needs this in addition to a fenced counter. True when, in the call's own
    statement sequence, only barriers separate the call from a chip- or
    device-wide barrier over the whole grid, or when the call is the last
    statement of the entry function (the end of the launch publishes it).
    """
    execution = module.execution_function_map.get(function_name)
    if execution is None:
        return False
    body = execution.body.fields

    def visit(node) -> bool | None:
        if isinstance(node, Sequential):
            for index, statement in enumerate(node.fields):
                if isinstance(statement, KernelInvoke) and statement.call_id == call_id:
                    for later in node.fields[index + 1:]:
                        if not isinstance(later, Barrier):
                            return False
                        if _grid_wide(later):
                            # Every block arrives only after its earlier writes.
                            return True
                    return node is execution.body and function_name == module.entry
        for child in iter_tir_children(node):
            found = visit(child)
            if found is not None:
                return found
        return None

    return bool(body) and bool(visit(execution.body))


__all__ = ["call_writes_published_before_next_statement", "counter_call_is_grid_fenced"]
