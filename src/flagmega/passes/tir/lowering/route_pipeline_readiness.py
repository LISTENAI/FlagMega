# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Route proved source publication through a readonly producer prefix.

This pass changes only the location of one existing producer-side wait. It
does not relax transfer-source declarations, publication barriers or drains.
"""

from collections import Counter
from dataclasses import replace

from flagmega.errors import IRVerificationError
from flagmega.ir.bufferization import BufferPlan
from flagmega.ir.tir import (
    PipelineHandoff,
    PipelineReadiness,
    PipelineStage,
    ProducerConsumerRegion,
    Sequential,
    execution_calls_of,
)
from flagmega.ir.tir.pipeline.pipeline_readiness import (
    _arena_consumer_path,
    _arena_disjoint,
    _arena_fence,
    _arena_predecessor,
    _publication,
    _readonly_buffers,
    _region,
    _target,
    verify_pipeline_readiness,
)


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
            def rewrite(values, replacements=replacements):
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
