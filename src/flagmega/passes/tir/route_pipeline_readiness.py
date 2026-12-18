# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Route proved source publication through a readonly producer prefix.

This pass changes only the location of one existing producer-side wait. It
does not relax transfer-source declarations, publication barriers or drains.
"""

from collections import Counter
from dataclasses import replace

from flagmega.errors import IRVerificationError
from flagmega.ir.tir import (
    Barrier, KernelInvoke, PipelineDrain, PipelineHandoff, PipelineReadiness,
    PipelineStage, PrimFunctionCall, ProducerConsumerRegion, Sequential,
    execution_calls_of, iter_tir_children,
)
from flagmega.ir.bufferization import BufferPlan


def _region(function):
    fields = function.body.fields
    if len(fields) != 1 or not isinstance(fields[0], ProducerConsumerRegion):
        raise IRVerificationError("Imported readiness requires one explicit pipeline region.")
    result = fields[0]
    allowed = (Barrier, PipelineDrain, PipelineHandoff, PipelineStage)
    if any(not isinstance(x, allowed) for x in result.produce_body.fields):
        raise IRVerificationError("Imported readiness requires straight-line producer control flow.")
    return result


def _readonly_buffers(module, plan):
    """Close readonly storage through aliases and every actual/formal edge."""
    result = {b.id for b in plan.buffers
              if plan.memory_space_map[b.mem_span.buffer.memory_space].kind == "readonly_device"}
    actuals = {}
    for function in module.execution_functions:
        for call in execution_calls_of(function):
            if call.callee in module.execution_function_map:
                for edge in call.arguments:
                    actuals.setdefault(edge.formal, []).append(edge.actual)
    changed = True
    while changed:
        old = len(result)
        for formal, bound in actuals.items():
            if bound and all(value in result for value in bound):
                result.add(formal)
        for buffer in plan.buffers:
            if buffer.alias_of in result:
                result.add(buffer.id)
        changed = len(result) != old
    return frozenset(result)


def _target(module, call, readonly):
    plan = BufferPlan.from_data(module.metadata["buffer_plan"])
    for edge in call.arguments:
        actual = plan.buffer_map[edge.actual]
        if actual.offset_bindings:
            raise IRVerificationError("Imported readiness requires static caller argument addresses.")
        if not actual.shape and actual.id not in readonly:
            source = module.node_map.get(actual.source_node or actual.id)
            if source is None or source.op not in {"builtin.scalar_const", "tir.scalar_const"}:
                raise IRVerificationError(
                    "Imported readiness cannot move a mutable scalar argument evaluation before publication.")
    callee = module.execution_function_map.get(call.callee)
    if callee is None:
        raise IRVerificationError("Imported readiness cannot target a leaf kernel.")
    region = _region(callee)
    prefix = []
    first_mutable = None
    for statement in region.produce_body.fields:
        if isinstance(statement, PipelineHandoff) and statement.wrap_around:
            raise IRVerificationError("Imported readiness does not support repeated handoffs.")
        if not isinstance(statement, PipelineStage):
            continue
        leaf = statement.operation
        if not isinstance(leaf, KernelInvoke) or statement.source_readiness is not None:
            raise IRVerificationError("Imported readiness requires direct, non-nested leaf transfer stages.")
        if not leaf.transfer_sources:
            raise IRVerificationError("A producer prefix must declare its complete transfer-source set.")
        if all(value in readonly for value in leaf.transfer_sources):
            prefix.append(leaf)
            continue
        first_mutable = leaf
        break
    if not prefix or first_mutable is None:
        raise IRVerificationError("Imported readiness requires a readonly prefix followed by a mutable transfer.")
    # Declared immutable sources must remain unwritten throughout the callee.
    sources = {source for leaf in prefix for source in leaf.transfer_sources}
    if any(readonly.intersection(leaf.writes) for leaf in execution_calls_of(callee)):
        raise IRVerificationError("A readonly producer prefix aliases a callee write.")
    return first_mutable.call_id, tuple(value for value in callee.parameters if value in readonly)


def _publication(module, plan, function, region, stage, handoff):
    from .bufferize.synchronization import transfer_source_dependencies
    from .transfer_pipeline_regions import _publication_barrier_indices

    order = tuple(x.operation if isinstance(x, PipelineStage) else x
                  for x in region.consume_body.fields)
    commits = [i for i, value in enumerate(order)
               if isinstance(value, PipelineHandoff) and value.handoff_id == handoff]
    if len(commits) != 1 or order[commits[0]].wrap_around:
        raise IRVerificationError("Imported readiness requires exactly one local one-shot commit.")
    commit = commits[0]
    calls = execution_calls_of(function)
    indices = {x.call_id: i for i, x in enumerate(order)
               if isinstance(x, (PrimFunctionCall, KernelInvoke))}
    if stage.operation.call_id not in indices or commit >= indices[stage.operation.call_id]:
        raise IRVerificationError("Imported readiness commit must precede its consumer invocation.")
    requirements = transfer_source_dependencies(module, plan, function.name, calls)[stage.operation.call_id]
    if not requirements:
        raise IRVerificationError("Imported readiness has no mutable source publication dependency.")
    stages = {x.operation.call_id for x in region.consume_body.fields if isinstance(x, PipelineStage)}
    for predecessor, requirement in requirements:
        before = indices[predecessor]
        if before >= commit:
            raise IRVerificationError("Imported readiness commits before a required source write.")
        if predecessor in stages and requirement[0] == "block":
            continue
        if _publication_barrier_indices(order, before + 1, commit, requirement) is None:
            raise IRVerificationError("Imported readiness lacks its required source publication barrier.")


def _arena_tail(callee, call):
    """Return the last consumer stage's physical ranges in the caller arena."""
    region = _region(callee)
    stages = [item for item in region.consume_body.fields if isinstance(item, PipelineStage)]
    if not stages or any(not isinstance(item.operation, KernelInvoke) for item in stages):
        return ()
    formal = stages[-1].operation
    tail_index = region.consume_body.fields.index(stages[-1])
    if any(getattr(item, "shared_workspace_buffers", ()) or isinstance(item, (Sequential, PrimFunctionCall))
           for item in region.consume_body.fields[tail_index + 1:]):
        return ()
    names = {f"{call.call_id}.{buffer.name}" for buffer in formal.shared_workspace_buffers}
    buffers = tuple(buffer for buffer in call.shared_workspace_buffers if buffer.name in names)
    return buffers if len(buffers) == len(names) else ()


def _arena_predecessor(region, handoff):
    order = region.consume_body.fields
    commits = [i for i, item in enumerate(order)
               if isinstance(item, PipelineHandoff) and item.handoff_id == handoff]
    if len(commits) == 1 and commits[0] > 0 and not order[commits[0]].wrap_around:
        predecessor = order[commits[0] - 1]
        if isinstance(predecessor, PipelineStage):
            return predecessor
    return None


def _arena_disjoint(module, previous, incoming, target):
    callee = module.execution_function_map.get(previous.operation.callee)
    next_callee = module.execution_function_map.get(incoming.operation.callee)
    if callee is None or next_callee is None:
        return False
    tail = _arena_tail(callee, previous.operation)
    prefix_names = set()
    for item in _region(next_callee).produce_body.fields:
        if isinstance(item, PipelineStage):
            if item.operation.call_id == target:
                break
            prefix_names.update(f"{incoming.operation.call_id}.{buffer.name}"
                                for buffer in item.operation.shared_workspace_buffers)
    prefix = [buffer for buffer in incoming.operation.shared_workspace_buffers if buffer.name in prefix_names]
    return bool(tail and prefix and len(prefix) == len(prefix_names)) and all(
        a.mem_span.absolute_end.fixed_value <= b.mem_span.absolute_start.fixed_value
        or b.mem_span.absolute_end.fixed_value <= a.mem_span.absolute_start.fixed_value
        for a in tail for b in prefix
    )


def _arena_consumer_path(region, previous, incoming):
    order = region.consume_body.fields
    start, stop = order.index(previous), order.index(incoming)
    return start < stop and all(
        isinstance(item, (Barrier, PipelineHandoff)) for item in order[start + 1:stop]
    )


def _arena_fence(callee):
    return PipelineHandoff(f"{callee.name}_shared_exit")


def _verify_arena_readiness(module, region, stage, binding):
    predecessor = _arena_predecessor(region, binding.handoff_id)
    if (predecessor is None or not _arena_consumer_path(region, predecessor, stage)
            or not _arena_disjoint(module, predecessor, stage, binding.before_call_id)):
        raise IRVerificationError("Imported arena readiness overlaps a live predecessor workspace.")
    callee = module.execution_function_map[predecessor.operation.callee]
    exit_region = _region(callee)
    fence = _arena_fence(callee)
    consumer = exit_region.consume_body.fields
    stages = [i for i, item in enumerate(consumer) if isinstance(item, PipelineStage)]
    tail_index = stages[-1]
    if tail_index == 0 or consumer[tail_index - 1] != fence or exit_region.produce_body.fields[-1] != fence:
        raise IRVerificationError("Imported arena readiness lacks the predecessor's tail fence.")
    parent_producer = region.produce_body.fields
    if not any(left == predecessor and right == stage for left, right in zip(parent_producer, parent_producer[1:])):
        raise IRVerificationError("Imported arena readiness requires adjacent caller producer stages.")


def verify_pipeline_readiness(module):
    contracts = []
    for function in module.execution_functions:
        def visit(node):
            if isinstance(node, PipelineStage) and node.source_readiness is not None:
                contracts.append((function, node))
                return
            for child in iter_tir_children(node):
                visit(child)
        visit(function.body)
    if not contracts:
        return
    plan = BufferPlan.from_data(module.metadata["buffer_plan"])
    readonly = _readonly_buffers(module, plan)
    from .transfer_pipeline_regions import _repeated_execution_functions
    repeated = _repeated_execution_functions(module)
    checked = set()
    for function, stage in contracts:
        if function.name in repeated or stage.operation.callee in repeated:
            raise IRVerificationError("Imported readiness requires non-repeated invocation lifetimes.")
        region = _region(function)
        binding = stage.source_readiness
        target, parameters = _target(module, stage.operation, readonly)
        if (binding.before_call_id, binding.readonly_parameters) != (target, parameters):
            raise IRVerificationError("Imported readiness target or readonly formal closure differs from its proof.")
        occurrences = [x for x in (*region.produce_body.fields, *region.consume_body.fields)
                       if isinstance(x, PipelineStage) and x.stage_id == stage.stage_id]
        if len(occurrences) != 2 or any(x != stage for x in occurrences):
            raise IRVerificationError("Both call roles must carry the same imported readiness contract.")
        key = (function.name, stage.stage_id)
        if key not in checked:
            if binding.arena_reuse:
                _verify_arena_readiness(module, region, stage, binding)
            else:
                _publication(module, plan, function, region, stage, binding.handoff_id)
            checked.add(key)


def route_pipeline_source_readiness(module, *, callees=()):
    """Opt in selected callees after ordinary Bufferize/transfer lowering.

    An empty selection is a strict identity. Unsupported selected edges fail
    explicitly; calls without an incoming source handoff remain unchanged.
    """
    if not callees:
        return module
    selected = frozenset(callees)
    missing = selected - module.execution_function_map.keys()
    if missing:
        raise IRVerificationError(f"Unknown readiness callees: {sorted(missing)}")
    plan = BufferPlan.from_data(module.metadata["buffer_plan"])
    readonly = _readonly_buffers(module, plan)
    functions = []
    count = 0
    for function in module.execution_functions:
        if not (len(function.body.fields) == 1
                and isinstance(function.body.fields[0], ProducerConsumerRegion)):
            functions.append(function)
            continue
        region = function.body.fields[0]
        producer = list(region.produce_body.fields)
        replacements, removed = {}, set()
        for index, stage in enumerate(producer):
            if not isinstance(stage, PipelineStage) or stage.operation.callee not in selected:
                continue
            if stage.source_readiness is not None:
                continue
            if index == 0 or not isinstance(producer[index - 1], PipelineHandoff):
                continue
            handoff = producer[index - 1]
            if handoff.wrap_around:
                raise IRVerificationError("Cannot route a wrap-around publication as one-shot readiness.")
            target, parameters = _target(module, stage.operation, readonly)
            _publication(module, plan, function, region, stage, handoff.handoff_id)
            binding = PipelineReadiness(handoff.handoff_id, target, parameters)
            replacements[stage.stage_id] = replace(stage, source_readiness=binding)
            removed.add(index - 1)
            count += 1
        if replacements:
            def rewrite(values):
                return Sequential(tuple(replacements.get(x.stage_id, x)
                                        if isinstance(x, PipelineStage) else x for x in values))
            region = ProducerConsumerRegion(
                rewrite([x for i, x in enumerate(producer) if i not in removed]),
                rewrite(region.consume_body.fields))
            function = replace(function, body=Sequential((region,)))
        functions.append(function)
    if not count:
        verify_pipeline_readiness(module)
        return module
    result = replace(module, execution_functions=tuple(functions))
    verify_pipeline_readiness(result)
    return result


def route_pipeline_arena_readiness(module, function_names, *, repeated):
    """Start a readonly producer prefix while a predecessor's disjoint tail retires."""
    if module.entry not in function_names or repeated or module.entry not in module.execution_function_map:
        return module
    function = module.execution_function_map[module.entry]
    try:
        region = _region(function)
    except IRVerificationError:
        return module
    plan = BufferPlan.from_data(module.metadata["buffer_plan"])
    readonly = _readonly_buffers(module, plan)
    producer = list(region.produce_body.fields)
    candidates = []
    for index in range(2, len(producer)):
        previous, handoff, incoming = producer[index - 2:index + 1]
        if not (isinstance(previous, PipelineStage) and isinstance(handoff, PipelineHandoff)
                and isinstance(incoming, PipelineStage) and incoming.source_readiness is None
                and _arena_predecessor(region, handoff.handoff_id) == previous
                and _arena_consumer_path(region, previous, incoming)):
            continue
        try:
            target, parameters = _target(module, incoming.operation, readonly)
            if not parameters or not _arena_disjoint(module, previous, incoming, target):
                continue
        except IRVerificationError:
            continue
        candidates.append((index, previous, handoff, incoming, target, parameters))
    available = Counter(call.callee for function in module.execution_functions for call in execution_calls_of(function))
    selected = Counter(incoming.operation.callee for _, _, _, incoming, _, _ in candidates)
    replacements = {}
    removed = set()
    fenced = set()
    for index, previous, handoff, incoming, target, parameters in candidates:
        if available[incoming.operation.callee] != selected[incoming.operation.callee]:
            continue
        replacements[incoming.stage_id] = replace(
            incoming, source_readiness=PipelineReadiness(handoff.handoff_id, target, parameters, arena_reuse=True))
        removed.add(index - 1)
        fenced.add(previous.operation.callee)
    if not replacements:
        return module

    def rewrite(items):
        return Sequential(tuple(replacements.get(item.stage_id, item)
                                if isinstance(item, PipelineStage) else item for item in items))

    functions = []
    for current in module.execution_functions:
        if current.name == function.name:
            new_region = ProducerConsumerRegion(
                rewrite([item for index, item in enumerate(producer) if index not in removed]),
                rewrite(region.consume_body.fields),
            )
        elif current.name in fenced:
            existing = _region(current)
            consumer = list(existing.consume_body.fields)
            tail = max(index for index, item in enumerate(consumer) if isinstance(item, PipelineStage))
            fence = _arena_fence(current)
            consumer.insert(tail, fence)
            new_region = ProducerConsumerRegion(
                Sequential((*existing.produce_body.fields, fence)),
                Sequential(tuple(consumer)),
            )
        else:
            functions.append(current)
            continue
        functions.append(replace(current, body=Sequential((new_region,))))
    result = replace(module, execution_functions=tuple(functions))
    verify_pipeline_readiness(result)
    return result


__all__ = ["route_pipeline_source_readiness", "verify_pipeline_readiness"]
