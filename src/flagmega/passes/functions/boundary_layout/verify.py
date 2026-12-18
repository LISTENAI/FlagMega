# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Validate boundary layout candidates and classify legal reshards."""

from __future__ import annotations

from dataclasses import (
    dataclass,
    replace,
)

from flagmega.errors import IRVerificationError
from flagmega.ir import (
    DistributedType,
    Function,
    IRModule,
    IRType,
    Node,
    SBPPartial,
    TensorType,
    TupleType,
)
from flagmega.ir.core.graph_walk import function_nodes
from flagmega.passes.distributed.materialize.realization import (
    DistributedReshardRealization,
    DistributedReshardRealizationContext,
    DistributedReshardSourceKind,
    DistributedReshardUsageKind,
)

_DISTRIBUTED_ADAPTERS = frozenset({
    "distributed.boxing",
    "distributed.sharded_view",
})


@dataclass(frozen=True)
class _InputLayout:
    index: int
    parameter_id: str
    source_type: IRType
    target_type: DistributedType
    adapter_ids: frozenset[str]


@dataclass(frozen=True)
class _OutputLayout:
    index: int
    source_id: str
    logical_type: IRType
    abi_type: IRType
    internal_adapter_id: str | None = None
    source_transform: bool = False
    restore_at_caller: bool = True
    abi_id: str | None = None


@dataclass(frozen=True)
class _FunctionLayout:
    function: Function
    inputs: dict[int, _InputLayout]
    outputs: dict[int, _OutputLayout]
    candidate_id: str = "internal"
    is_identity: bool = False


def _filter_inapplicable_layout(
    module: IRModule,
    layout: _FunctionLayout,
    calls: tuple[Node, ...],
    users: dict[str, tuple[Node, ...]],
    realization_policy,
    constants: frozenset[str],
) -> _FunctionLayout:
    owned = {node.id for node in function_nodes(module, layout.function)}
    inputs = {}
    for index, item in layout.inputs.items():
        raw_users = tuple(
            user
            for user in users.get(item.parameter_id, ())
            if user.id in owned and user.op not in _DISTRIBUTED_ADAPTERS
        )
        needs_restore = (
            bool(raw_users)
            or item.parameter_id in layout.function.outputs
            or any(
                output.source_id == item.parameter_id
                for output in layout.outputs.values()
            )
        )
        if needs_restore and (
            not _can_produce_boxing_target(item.source_type)
            or _classify_types(
                item.target_type,
                item.source_type,
                DistributedReshardSourceKind.FUNCTION_PARAMETER,
                DistributedReshardUsageKind.INTERNAL,
                realization_policy,
            ) is DistributedReshardRealization.UNSUPPORTED
        ):
            continue
        for user in users.get(item.parameter_id, ()):
            if (
                user.id not in owned
                or user.op not in _DISTRIBUTED_ADAPTERS
                or user.id in item.adapter_ids
            ):
                continue
            if _classify_types(
                item.target_type,
                user.type,
                DistributedReshardSourceKind.FUNCTION_PARAMETER,
                DistributedReshardUsageKind.INTERNAL,
                realization_policy,
            ) is DistributedReshardRealization.UNSUPPORTED:
                break
        else:
            for call in calls:
                argument = module.node_map[call.inputs[index]]
                if argument.type == item.target_type:
                    continue
                if (
                    argument.op in _DISTRIBUTED_ADAPTERS
                    and len(argument.inputs) == 1
                    and module.node_map[argument.inputs[0]].type == item.target_type
                ):
                    continue
                if _classify(
                    argument,
                    item.target_type,
                    constants,
                    realization_policy,
                    DistributedReshardUsageKind.FUNCTION_BOUNDARY,
                ) is DistributedReshardRealization.UNSUPPORTED:
                    break
            else:
                inputs[index] = item

    outputs = {}
    for index, output in layout.outputs.items():
        if output.source_transform:
            source = module.node_map[output.source_id]
            if _classify(
                source,
                output.abi_type,
                constants,
                realization_policy,
                DistributedReshardUsageKind.INTERNAL,
            ) is DistributedReshardRealization.UNSUPPORTED:
                continue
        if output.restore_at_caller and (
            not _can_produce_boxing_target(output.logical_type)
            or _classify_types(
                output.abi_type,
                output.logical_type,
                DistributedReshardSourceKind.INTERNAL,
                DistributedReshardUsageKind.INTERNAL,
                realization_policy,
            ) is DistributedReshardRealization.UNSUPPORTED
        ):
            continue
        outputs[index] = output
    return replace(layout, inputs=inputs, outputs=outputs)


def _needs_logical_projection(
    projection: Node,
    output: _OutputLayout,
    users: dict[str, tuple[Node, ...]],
    substitutions: dict[str, str],
    layouts: dict[str, _FunctionLayout],
    function_output_roots: set[str],
) -> bool:
    if not output.restore_at_caller:
        return False
    if projection.id in function_output_roots:
        return True
    for user in users.get(projection.id, ()):
        if user.id in substitutions:
            continue
        if user.op == "builtin.call":
            layout = layouts.get(str(user.attrs["callee"]))
            if layout is not None:
                positions = tuple(
                    index
                    for index, input_id in enumerate(user.inputs)
                    if input_id == projection.id
                )
                if positions and all(
                    index in layout.inputs
                    and layout.inputs[index].target_type == output.abi_type
                    for index in positions
                ):
                    continue
        return True
    return False


def _all_value_consumers_match(
    value_id: str,
    target_type: IRType,
    users: dict[str, tuple[Node, ...]],
    function_output_roots: set[str],
) -> bool:
    if value_id in function_output_roots:
        return False
    consumers = users.get(value_id, ())
    return bool(consumers) and all(
        consumer.op in _DISTRIBUTED_ADAPTERS
        and len(consumer.inputs) == 1
        and consumer.type == target_type
        for consumer in consumers
    )


def _is_materializing_collective(source_type: IRType, target_type: IRType) -> bool:
    return (
        isinstance(source_type, DistributedType)
        and _has_partial(source_type)
        and _can_produce_boxing_target(target_type)
    )


def _has_partial(value: DistributedType) -> bool:
    return value.partial is not None or any(
        isinstance(policy, SBPPartial) for policy in value.axis_policies)


def _can_produce_boxing_target(value: IRType) -> bool:
    if isinstance(value, TensorType):
        return True
    if isinstance(value, DistributedType):
        return not _has_partial(value)
    if isinstance(value, TupleType):
        return all(_can_produce_boxing_target(field) for field in value.fields)
    return False


def _classify(
    node: Node,
    target_type: IRType,
    constants: frozenset[str],
    realization_policy,
    usage_kind: DistributedReshardUsageKind,
) -> DistributedReshardRealization:
    return _classify_types(
        node.type,
        target_type,
        _source_kind(node, constants),
        usage_kind,
        realization_policy,
    )


def _classify_types(
    source_type: IRType,
    target_type: IRType,
    source_kind: DistributedReshardSourceKind,
    usage_kind: DistributedReshardUsageKind,
    realization_policy,
) -> DistributedReshardRealization:
    if source_type == target_type:
        # This value is only used while planning.  Materialization sites avoid
        # constructing identity adapters, so BOXING is an inert supported tag.
        return DistributedReshardRealization.BOXING
    return realization_policy.classify(DistributedReshardRealizationContext(
        source_type,
        target_type,
        source_kind,
        usage_kind,
    ))


def _source_kind(
    node: Node,
    constants: frozenset[str],
) -> DistributedReshardSourceKind:
    if node.id in constants:
        return DistributedReshardSourceKind.CONSTANT
    if node.op == "builtin.var":
        return DistributedReshardSourceKind.FUNCTION_PARAMETER
    return DistributedReshardSourceKind.INTERNAL


def _realization_op(realization: DistributedReshardRealization) -> str:
    if realization is DistributedReshardRealization.SHARDED_VIEW:
        return "distributed.sharded_view"
    if realization is DistributedReshardRealization.BOXING:
        return "distributed.boxing"
    raise IRVerificationError(
        f"Unsupported distributed reshard realization {realization.value!r}.")


def _calls_by_callee(module: IRModule) -> dict[str, tuple[Node, ...]]:
    live = {
        node.id
        for function in module.functions
        for node in function_nodes(module, function)
    }
    result: dict[str, list[Node]] = {}
    for node in module.nodes:
        if node.id in live and node.op == "builtin.call":
            result.setdefault(str(node.attrs["callee"]), []).append(node)
    return {name: tuple(values) for name, values in result.items()}


def _user_map(module: IRModule) -> dict[str, tuple[Node, ...]]:
    result: dict[str, list[Node]] = {node.id: [] for node in module.nodes}
    for node in module.nodes:
        for input_id in dict.fromkeys(node.inputs):
            result[input_id].append(node)
    return {node_id: tuple(values) for node_id, values in result.items()}
