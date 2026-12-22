# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Plan synchronization from concrete post-bufferization byte hazards."""

from __future__ import annotations

from dataclasses import dataclass, field

from flagmega.errors import IRVerificationError
from flagmega.ir.bufferization import BufferPlan
from flagmega.ir.bufferization.access_analysis import (
    _Access as _Access,
)
from flagmega.ir.bufferization.access_analysis import (
    _block_axes as _block_axes,
)
from flagmega.ir.bufferization.access_analysis import (
    _conflict_requirement as _conflict_requirement,
)
from flagmega.ir.bufferization.access_analysis import (
    _conflicts as _conflicts,
)
from flagmega.ir.bufferization.access_analysis import (
    _equivalent_split_byte_units as _equivalent_split_byte_units,
)
from flagmega.ir.bufferization.access_analysis import (
    _expanded_output_effects as _expanded_output_effects,
)
from flagmega.ir.bufferization.access_analysis import (
    _hazard_requirement as _hazard_requirement,
)
from flagmega.ir.bufferization.access_analysis import (
    _infer_raw_axis_group as _infer_raw_axis_group,
)
from flagmega.ir.bufferization.access_analysis import (
    _is_prefix_coarsening as _is_prefix_coarsening,
)
from flagmega.ir.bufferization.access_analysis import (
    _merge_access_scope as _merge_access_scope,
)
from flagmega.ir.bufferization.access_analysis import (
    _merge_effects as _merge_effects,
)
from flagmega.ir.bufferization.access_analysis import (
    _mode_name as _mode_name,
)
from flagmega.ir.bufferization.access_analysis import (
    _node_accesses as _node_accesses,
)
from flagmega.ir.bufferization.access_analysis import (
    _partitions_may_alias as _partitions_may_alias,
)
from flagmega.ir.bufferization.access_analysis import (
    _requires_device as _requires_device,
)
from flagmega.ir.bufferization.access_analysis import (
    _resolve_access_partition as _resolve_access_partition,
)
from flagmega.ir.bufferization.access_analysis import (
    _resolved_scope as _resolved_scope,
)
from flagmega.ir.bufferization.access_analysis import (
    _same_fixed_axis_byte_extent as _same_fixed_axis_byte_extent,
)
from flagmega.ir.bufferization.access_analysis import (
    _split_assignments as _split_assignments,
)
from flagmega.ir.bufferization.access_analysis import (
    transfer_source_dependencies as transfer_source_dependencies,
)
from flagmega.ir.bufferization.barrier_coverage import BarrierCoverage
from flagmega.ir.bufferization.call_accesses import CallAccessResolver
from flagmega.ir.bufferization.synchronization import (
    MemoryRange,
    MemorySynchronizationPlan,
    SynchronizationEvent,
)
from flagmega.ir.core.memory_effect import MemoryAccessScope
from flagmega.ir.core.model import IRModule
from flagmega.ir.core.region import is_region
from flagmega.passes.tir.bufferize.analysis.graph import callee_first_functions, function_nodes


@dataclass
class _PendingAccess:
    access: _Access
    coverage: BarrierCoverage = field(default_factory=BarrierCoverage)
    needs_device_coverage: bool = False


@dataclass(frozen=True)
class _FunctionExit:
    accesses: tuple[_PendingAccess, ...]
    completion: BarrierCoverage


def plan_memory_synchronization(
    module: IRModule,
    plan: BufferPlan,
) -> MemorySynchronizationPlan:
    """Plan the weakest sufficient barriers for all concrete byte hazards."""

    return _plan_memory_synchronization(module, plan)


def _plan_memory_synchronization(
    module: IRModule,
    plan: BufferPlan,
    *,
    reuse_preferences=None,
    semantic_dependencies_only=False,
) -> MemorySynchronizationPlan:
    """Insert the weakest sufficient barrier before every unresolved hazard.

    Workspace reuse is compared by concrete byte range rather than logical
    buffer id, so WAW/WAR hazards introduced by SAT placement are covered too.
    Like nncase, a pure RAW may use a block or placement-axis group barrier;
    an unprovable owner relation is conservatively promoted to a full grid
    barrier.  The next region starts with the current kernel's accesses.
    """

    events_by_function = {}
    exits = {}
    entries = {}
    entry_functions = {call.callee for call in plan.call_map.values()}
    call_accesses = CallAccessResolver(module, plan, _node_accesses)
    # Program order is fixed for this module, so index it once instead of
    # rescanning every node to rank each conflicting producer.
    node_ordinals = {node.id: index for index, node in enumerate(module.nodes)}
    repeated = _repeated_graph_functions(module)
    for function in callee_first_functions(module):
        events = []
        events_by_function[function.name] = events
        abi = plan.function_map[function.name]
        bindings = dict(abi.values)
        calls = tuple(
            (node, call_accesses.accesses(function.name, node, bindings))
            for node in function_nodes(module, function)
            if node.op in {"tir.kernel", "tir.call", "control.for"}
        )
        device_ranges = _device_visible_ranges(calls)

        history: list[_PendingAccess] = []
        # Local pruning cannot decide what the caller will later access from a
        # peer. Keep completed local effects with their actual coverage until
        # the caller has substituted and reclassified their concrete ranges.
        exit_accesses: list[_PendingAccess] = []
        completion = BarrierCoverage()
        incoming_completion = BarrierCoverage()
        entry_accesses = []
        if function.name in repeated and calls:
            # A repeated function's own trailing accesses precede its leading
            # ones on the next execution.  Walking it once from an empty
            # history can only see hazards within one execution; seed the
            # history with its accesses so the wrap-around pair is formed
            # too, and the barrier lands before the leading call, where every
            # execution reaches it.  A loop body qualifies, and so does
            # anything the body calls: `decode_layer` is straight-line but
            # runs once per trip.
            for _, accesses in calls:
                history.extend(_pending_access(access, device_ranges) for access in accesses)
        _plan_function_memory_accesses(
            calls,
            plan,
            entries,
            call_accesses,
            function,
            semantic_dependencies_only,
            node_ordinals,
            reuse_preferences,
            events,
            exit_accesses,
            completion,
            incoming_completion,
            entry_functions,
            entry_accesses,
            device_ranges,
            exits,
            history,
        )
        if function.name in entry_functions:
            # Validate the coverage/effect ordering once per callee, before
            # any caller reuses it. Keep the complete effects in the resolver.
            if tuple(access for access, _ in entry_accesses) != call_accesses._summary(function.name):
                raise IRVerificationError("Callee entry coverage differs from its complete may-access summary.")
            entries[function.name] = tuple(entry_accesses)
        exits[function.name] = _FunctionExit(tuple(
            value for value in exit_accesses if not value.coverage.device_synchronized), completion)
    return MemorySynchronizationPlan(tuple(
        event for function in module.functions for event in events_by_function[function.name]))


def _plan_function_memory_accesses(
    calls,
    plan,
    entries,
    call_accesses,
    function,
    semantic_dependencies_only,
    node_ordinals,
    reuse_preferences,
    events,
    exit_accesses,
    completion,
    incoming_completion,
    entry_functions,
    entry_accesses,
    device_ranges,
    exits,
    history,
):
    for node, current in calls:
        call = plan.call_map.get(node.id)
        if call is not None and node.op == "tir.call":
            callee_entries = entries[call.callee]
            # The full may-access tuple has already been instantiated
            # by CallAccessResolver.accesses. Entry coverage follows that
            # same validated order; do not repeat all frame/shape proofs
            # for every invocation and every placement-cost query.
            extras = call_accesses._loop_copy_accesses(function.name, node, call)
            coverages = tuple(coverage for _, coverage in callee_entries) + tuple(
                BarrierCoverage() for _ in extras)
            if len(coverages) != len(current):
                raise IRVerificationError("Callee entry coverage must preserve every instantiated may-access.")
            incoming = tuple(zip(current, coverages, strict=True))
        else:
            # A possibly empty loop cannot promise an internal fence.
            incoming = [(access, BarrierCoverage()) for access in current]
        conflicts = [
            (previous.access, access)
            for previous in history
            for access, coverage in incoming
            if _conflicts(previous.access, access)
            and (not semantic_dependencies_only or (
                plan.buffer_map[previous.access.buffer].mem_span.buffer.id
                == plan.buffer_map[access.buffer].mem_span.buffer.id))
            and not previous.coverage.covers(_hazard_requirement(previous.access, access))
            and not coverage.covers(_hazard_requirement(previous.access, access))
        ]
        if conflicts:
            after = max(
                (previous.node for previous, _ in conflicts),
                key=node_ordinals.__getitem__,
            )
            ranges = []
            hazards = set()
            seen = set()
            for previous, access in conflicts:
                hazards.add(f"{previous.mode.upper()}->{access.mode.upper()}")
                start = max(previous.offset, access.offset)
                end = min(previous.offset + previous.nbytes, access.offset + access.nbytes)
                if end <= start:
                    start = min(previous.offset, access.offset)
                    end = max(previous.offset + previous.nbytes, access.offset + access.nbytes)
                key = (access.storage, access.physical_id, start, end - start, access.mode)
                if key in seen:
                    continue
                seen.add(key)
                ranges.append(MemoryRange(*key))
            scope, axis_group_axes = _conflict_requirement(conflicts)
            if reuse_preferences is not None and not axis_group_axes and scope in {
                "grid",
                "device",
            }:
                from flagmega.passes.tir.bufferize.allocators.reuse_preferences import record_reuse_preferences

                record_reuse_preferences(plan, function.name, conflicts, reuse_preferences)
            events.append(SynchronizationEvent(
                function.name,
                after,
                node.id,
                scope,
                tuple(sorted(hazards)),
                tuple(ranges),
                axis_group_axes,
            ))
            placement = next((
                requirement[2]
                for previous, access in conflicts
                if (requirement := _hazard_requirement(previous, access))[0] == "grid"
            ), None)
            requirement = (scope, axis_group_axes, placement)
            for pending in (*history, *exit_accesses):
                pending.coverage.apply(requirement, pending.access.distributed_type)
            _record_universal_completion(completion, requirement)
            _record_universal_completion(incoming_completion, requirement)
            # Coverage must also suffice for future owner relations. A
            # local writer can feed a later peer read after an intervening
            # chip barrier; that barrier has not published its bytes to
            # the peer. Keep accesses to device-visible ranges until a
            # device rendezvous, including accesses that are local here.
            history = _prune_covered(history)
        # These are barriers between function entry and each access,
        # not barriers after a previous access in this same function.
        # Keep the two directions separate, especially after a newer
        # local write that must still be published to a later peer.
        if function.name in entry_functions:
            entry_accesses.extend(
                (
                    access,
                    BarrierCoverage(
                        block_synchronized=(
                            incoming_completion.full_chip_synchronized or coverage.full_chip_synchronized
                        ),
                        full_chip_synchronized=(
                            incoming_completion.full_chip_synchronized or coverage.full_chip_synchronized
                        ),
                        device_synchronized=(
                            incoming_completion.device_synchronized or coverage.device_synchronized
                        ),
                    ),
                )
                for access, coverage in incoming
            )
        if call is None:
            pending = tuple(_pending_access(access, device_ranges) for access in current)
        else:
            callee_exit = exits[call.callee]
            requirement = _universal_requirement(callee_exit.completion)
            if requirement is not None:
                for previous in (*history, *exit_accesses):
                    previous.coverage.apply(requirement, previous.access.distributed_type)
                _record_universal_completion(completion, requirement)
                if node.op == "tir.call":
                    _record_universal_completion(incoming_completion, requirement)
                history = _prune_covered(history)
            translated = call_accesses.instantiate(
                function.name, node, tuple(value.access for value in callee_exit.accesses))
            pending = []
            for access, previous in zip(translated, callee_exit.accesses, strict=True):
                value = _pending_access(access, device_ranges)
                # Full-chip/device rendezvous cover the whole launched
                # grid. Block and axis-group coverage needs an additional
                # formal/actual owner proof, so do not export it yet.
                value.coverage = BarrierCoverage(
                    block_synchronized=previous.coverage.full_chip_synchronized,
                    full_chip_synchronized=previous.coverage.full_chip_synchronized,
                    device_synchronized=previous.coverage.device_synchronized,
                )
                pending.append(value)
            pending.extend(_pending_access(access, device_ranges) for access in
                           call_accesses._loop_copy_accesses(function.name, node, call))
        history.extend(pending)
        exit_accesses.extend(pending)


def _universal_requirement(coverage):
    if coverage.device_synchronized:
        return "device", (), None
    if coverage.full_chip_synchronized:
        return "grid", (), None
    return None


def _record_universal_completion(coverage, requirement):
    scope, axes, _ = requirement
    if scope == "device" or (scope == "grid" and not axes):
        coverage.apply(requirement, None)


def _prune_covered(history):
    return [pending for pending in history if not (
        (pending.coverage.device_synchronized if pending.needs_device_coverage
         else pending.coverage.full_chip_synchronized)
        or (not pending.needs_device_coverage
            and _resolved_scope(pending.access) is MemoryAccessScope.BLOCK
            and pending.coverage.block_synchronized))]


def _pending_access(access, device_ranges):
    ranges = device_ranges.get((access.storage, access.physical_id), ())
    needs_device = any(start < access.offset + access.nbytes and access.offset < end
                       for start, end in ranges)
    return _PendingAccess(access, needs_device_coverage=needs_device)


def _device_visible_ranges(calls):
    """Byte ranges that any access in this function can reach across chips."""
    ranges = {}
    for _, accesses in calls:
        for access in accesses:
            if _requires_device(access):
                ranges.setdefault((access.storage, access.physical_id), []).append(
                    (access.offset, access.offset + access.nbytes))
    result = {}
    for key, spans in ranges.items():
        merged = []
        for start, end in sorted(spans):
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
            else:
                merged.append((start, end))
        result[key] = tuple(merged)
    return result


def _repeated_graph_functions(module: IRModule) -> frozenset[str]:
    """Name every graph function that runs more than once per launch.

    A ``control.for`` body is repeated, and so is anything it calls, because
    the body invokes that callee on every trip.  Only these functions have a
    wrap-around hazard between their own trailing and leading accesses.
    """

    callees: dict[str, tuple[str, ...]] = {}
    for function in module.functions:
        values = []
        for node in function_nodes(module, function):
            if node.op not in {"builtin.call", "tir.call", "control.for"}:
                continue
            callee = str(node.attrs.get("callee", ""))
            if callee in module.function_map:
                values.append(callee)
        callees[function.name] = tuple(dict.fromkeys(values))

    result = {
        function.name for function in module.functions if is_region(function)
    }
    for function in module.functions:
        for node in function_nodes(module, function):
            if node.op != "control.for":
                continue
            callee = str(node.attrs.get("callee", ""))
            if callee in module.function_map:
                result.add(callee)
    pending = list(result)
    while pending:
        for callee in callees.get(pending.pop(), ()):
            if callee not in result:
                result.add(callee)
                pending.append(callee)
    return frozenset(result)


__all__ = ["plan_memory_synchronization"]
