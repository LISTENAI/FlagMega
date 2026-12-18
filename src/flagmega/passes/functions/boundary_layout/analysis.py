# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Discover distributed boundary layouts and select variants by cost."""

from __future__ import annotations

import os
from collections.abc import Mapping

from flagmega.errors import IRVerificationError
from flagmega.ir import (
    DistributedType,
    Function,
    IRModule,
    Node,
)
from flagmega.ir.core.graph_walk import function_nodes
from flagmega.passes.distributed.materialize.realization import (
    DistributedReshardRealization,
    DistributedReshardSourceKind,
    DistributedReshardUsageKind,
)
from flagmega.passes.functions.boundary_layout.verify import (
    _DISTRIBUTED_ADAPTERS as _DISTRIBUTED_ADAPTERS,
)
from flagmega.passes.functions.boundary_layout.verify import (
    _all_value_consumers_match as _all_value_consumers_match,
)
from flagmega.passes.functions.boundary_layout.verify import (
    _calls_by_callee as _calls_by_callee,
)
from flagmega.passes.functions.boundary_layout.verify import (
    _can_produce_boxing_target as _can_produce_boxing_target,
)
from flagmega.passes.functions.boundary_layout.verify import (
    _classify_types as _classify_types,
)
from flagmega.passes.functions.boundary_layout.verify import (
    _filter_inapplicable_layout as _filter_inapplicable_layout,
)
from flagmega.passes.functions.boundary_layout.verify import (
    _FunctionLayout as _FunctionLayout,
)
from flagmega.passes.functions.boundary_layout.verify import (
    _InputLayout as _InputLayout,
)
from flagmega.passes.functions.boundary_layout.verify import (
    _is_materializing_collective as _is_materializing_collective,
)
from flagmega.passes.functions.boundary_layout.verify import (
    _OutputLayout as _OutputLayout,
)
from flagmega.passes.functions.boundary_layout.verify import (
    _source_kind as _source_kind,
)
from flagmega.passes.functions.boundary_layout.verify import (
    _user_map as _user_map,
)

_IDENTITY_VARIANT_PENALTY = 1000


_LOCAL_TRANSFORM_COST_SCALE = 10


def _collect_candidate_layouts(
    module: IRModule,
    realization_policy,
    constants: frozenset[str],
    *,
    users: dict[str, tuple[Node, ...]] | None = None,
    calls: dict[str, tuple[Node, ...]] | None = None,
    enable_caller_output_demand: bool = True,
) -> dict[str, tuple[_FunctionLayout, ...]]:
    users = _user_map(module) if users is None else users
    calls = _calls_by_callee(module) if calls is None else calls
    result = {}
    for function in module.functions:
        function_calls = calls.get(function.name, ())
        if function.name == module.entry or not function_calls:
            continue
        internal = _discover_internal_layout(module, function, users)
        internal = _filter_inapplicable_layout(
            module,
            internal,
            function_calls,
            users,
            realization_policy,
            constants,
        )
        identity = _FunctionLayout(
            function, {}, {}, candidate_id="identity", is_identity=True)
        variants = [identity]
        if internal.inputs or internal.outputs:
            variants.append(internal)
        if enable_caller_output_demand:
            for call in function_calls:
                demanded = _discover_caller_output_demand(
                    module,
                    function,
                    call,
                    users,
                    realization_policy,
                    constants,
                )
                if not demanded:
                    continue
                outputs = dict(internal.outputs)
                for index, output in demanded.items():
                    outputs.setdefault(index, output)
                variant = _FunctionLayout(
                    function,
                    dict(internal.inputs),
                    outputs,
                    candidate_id=f"caller:{call.id}",
                )
                variant = _filter_inapplicable_layout(
                    module,
                    variant,
                    function_calls,
                    users,
                    realization_policy,
                    constants,
                )
                if variant.inputs or variant.outputs:
                    variants.append(variant)
        distinct = []
        keys = set()
        for variant in sorted(
            variants,
            key=lambda value: (not value.is_identity, value.candidate_id),
        ):
            key = _layout_key(variant)
            if key in keys:
                continue
            keys.add(key)
            distinct.append(variant)
        if len(distinct) > 1:
            result[function.name] = tuple(distinct)
    return result


def _discover_internal_layout(
    module: IRModule,
    function: Function,
    users: dict[str, tuple[Node, ...]],
) -> _FunctionLayout:
    owned = {node.id for node in function_nodes(module, function)}
    inputs = {}
    parameter_adapter_ids = set()
    for index, parameter_id in enumerate(function.parameters):
        parameter = module.node_map[parameter_id]
        # The post-distribution extension selects one canonical reshard for an
        # already distributed parameter.  Do not chase a remaining alternate
        # reshard on the next fixed-point iteration: nncase naturally gets
        # this property by excluding DistributedType parameters after its
        # first specialization.
        if parameter.metadata.get("boundary_layout") == "distributed":
            continue
        candidates = tuple(
            node
            for node in users.get(parameter_id, ())
            if (
                node.id in owned
                and node.op in _DISTRIBUTED_ADAPTERS
                and len(node.inputs) == 1
                and isinstance(node.type, DistributedType)
                and node.metadata.get("boundary_layout") not in {
                    "raw_parameter_restore",
                    "distributed_output_abi",
                }
            )
        )
        parameter_adapter_ids.update(node.id for node in candidates)
        if not candidates:
            continue
        groups: dict[DistributedType, list[Node]] = {}
        for candidate in candidates:
            groups.setdefault(candidate.type, []).append(candidate)
        target_type, selected = sorted(
            groups.items(),
            key=lambda item: (-len(item[1]), repr(item[0])),
        )[0]
        if target_type == parameter.type:
            continue
        inputs[index] = _InputLayout(
            index,
            parameter_id,
            parameter.type,
            target_type,
            frozenset(node.id for node in selected),
        )

    outputs = {}
    for index, output_id in enumerate(function.outputs):
        output = module.node_map[output_id]
        if (
            output.id in parameter_adapter_ids
            or output.op not in _DISTRIBUTED_ADAPTERS
            or len(output.inputs) != 1
            or output.metadata.get("boundary_layout") == "distributed_output_abi"
            or users.get(output.id)
        ):
            continue
        source = module.node_map[output.inputs[0]]
        outputs[index] = _OutputLayout(
            index,
            source.id,
            output.type,
            source.type,
            internal_adapter_id=output.id,
        )
    return _FunctionLayout(function, inputs, outputs)


def _discover_caller_output_demand(
    module: IRModule,
    function: Function,
    call: Node,
    users: dict[str, tuple[Node, ...]],
    realization_policy,
    constants: frozenset[str],
) -> dict[int, _OutputLayout]:
    values = {}
    if len(function.outputs) == 1:
        values[0] = call.id
    else:
        for user in users.get(call.id, ()):
            if user.op != "builtin.get_item" or len(user.inputs) != 1:
                continue
            index = int(user.attrs["index"])
            if 0 <= index < len(function.outputs):
                values[index] = user.id

    function_output_roots = {
        output for item in module.functions for output in item.outputs
    }
    outputs = {}
    for index, value_id in values.items():
        value = module.node_map[value_id]
        demands = tuple(
            user
            for user in users.get(value_id, ())
            if user.op in _DISTRIBUTED_ADAPTERS and len(user.inputs) == 1
        )
        if not demands:
            continue
        source = module.node_map[function.outputs[index]]
        for demand in demands:
            if _classify_types(
                source.type,
                demand.type,
                _source_kind(source, constants),
                DistributedReshardUsageKind.INTERNAL,
                realization_policy,
            ) is DistributedReshardRealization.UNSUPPORTED:
                continue
            can_restore = (
                _can_produce_boxing_target(value.type)
                and _classify_types(
                    demand.type,
                    value.type,
                    DistributedReshardSourceKind.INTERNAL,
                    DistributedReshardUsageKind.INTERNAL,
                    realization_policy,
                ) is not DistributedReshardRealization.UNSUPPORTED
            )
            materializing = _is_materializing_collective(
                value.type, demand.type)
            all_match = _all_value_consumers_match(
                value_id,
                demand.type,
                users,
                function_output_roots,
            )
            if not can_restore and not (materializing and all_match):
                continue
            outputs[index] = _OutputLayout(
                index,
                source.id,
                value.type,
                demand.type,
                source_transform=True,
                restore_at_caller=can_restore,
            )
            break
    return outputs


def _select_layouts(
    module: IRModule,
    candidates: dict[str, tuple[_FunctionLayout, ...]],
    users: dict[str, tuple[Node, ...]],
    calls: dict[str, tuple[Node, ...]],
) -> dict[str, _FunctionLayout]:
    if not candidates:
        return {}
    try:
        from ortools.sat.python import cp_model
    except ImportError as error:  # pragma: no cover - packaging failure.
        raise RuntimeError(
            "Distributed function-boundary planning requires OR-Tools CP-SAT; "
            "install ortools==9.10.4067."
        ) from error

    model = cp_model.CpModel()
    variables = {}
    for function_name, variants in candidates.items():
        choice_vars = []
        for index, _ in enumerate(variants):
            variable = model.NewBoolVar(
                f"distributed_function_layout__"
                f"{_sanitize_name(function_name)}__{index}")
            variables[(function_name, index)] = variable
            choice_vars.append(variable)
        model.AddExactlyOne(choice_vars)

    overrides = module.metadata.get(
        "distributed_function_boundary_layout_choices", {})
    if not isinstance(overrides, Mapping):
        raise IRVerificationError(
            "metadata.distributed_function_boundary_layout_choices must be "
            "a mapping from function name to candidate id.",
            stage=module.stage,
        )
    for function_name, candidate_id in overrides.items():
        variants = candidates.get(str(function_name))
        if variants is None:
            raise IRVerificationError(
                "Distributed function-boundary override references function "
                f"{function_name!r} with no candidates.",
                stage=module.stage,
            )
        matching = [
            index
            for index, variant in enumerate(variants)
            if variant.candidate_id == str(candidate_id)
        ]
        if not matching:
            valid = tuple(variant.candidate_id for variant in variants)
            raise IRVerificationError(
                f"Unknown distributed function-boundary candidate "
                f"{candidate_id!r} for @{function_name}; expected one of "
                f"{valid!r}.",
                stage=module.stage,
            )
        model.Add(variables[(str(function_name), matching[0])] == 1)

    model.Minimize(sum(
        _estimate_variant_cost(
            module,
            variant,
            users,
            calls[function_name],
        ) * variables[(function_name, index)]
        for function_name, variants in candidates.items()
        for index, variant in enumerate(variants)
    ))
    validation = model.Validate()
    if validation:
        raise IRVerificationError(
            f"Distributed function-boundary CP-SAT model is invalid: "
            f"{validation}",
            stage=module.stage,
        )
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = _positive_env_float(
        "FLAGMEGA_LAYOUT_SOLVE_MAX_TIME", 10.0)
    solver.parameters.num_search_workers = _positive_env_int(
        "FLAGMEGA_LAYOUT_SOLVE_WORKERS", max((os.cpu_count() or 2) // 2, 1))
    status = solver.Solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise IRVerificationError(
            "Distributed function-boundary CP-SAT solve failed: "
            f"{solver.StatusName(status)}.",
            stage=module.stage,
        )
    selected = {}
    for function_name, variants in candidates.items():
        variant = next(
            variant
            for index, variant in enumerate(variants)
            if solver.BooleanValue(variables[(function_name, index)])
        )
        if not variant.is_identity:
            selected[function_name] = variant
    return selected


def _estimate_variant_cost(
    module: IRModule,
    layout: _FunctionLayout,
    users: dict[str, tuple[Node, ...]],
    calls: tuple[Node, ...],
) -> int:
    owned = {node.id for node in function_nodes(module, layout.function)}
    transform_count = sum(
        node.id in owned and node.op in _DISTRIBUTED_ADAPTERS
        for node in module.nodes
    )
    call_count = max(len(calls), 1)
    if layout.is_identity:
        return (
            _IDENTITY_VARIANT_PENALTY
            + transform_count * _LOCAL_TRANSFORM_COST_SCALE
        ) * call_count

    removed = sum(len(item.adapter_ids) for item in layout.inputs.values())
    removed += sum(
        output.internal_adapter_id is not None
        for output in layout.outputs.values()
    )
    added = 0
    for item in layout.inputs.values():
        raw_users = any(
            user.id in owned and user.op not in _DISTRIBUTED_ADAPTERS
            for user in users.get(item.parameter_id, ())
        )
        added += (
            raw_users
            or item.parameter_id in layout.function.outputs
            or any(
                output.source_id == item.parameter_id
                for output in layout.outputs.values()
            )
        )
    added += sum(output.source_transform for output in layout.outputs.values())
    local_cost = (
        transform_count - removed + added
    ) * _LOCAL_TRANSFORM_COST_SCALE
    adapter_cost = len(layout.inputs) + sum(
        output.restore_at_caller for output in layout.outputs.values())
    satisfied_demands = 0
    for call in calls:
        values = {0: call.id}
        if len(layout.function.outputs) != 1:
            values = {
                int(user.attrs["index"]): user.id
                for user in users.get(call.id, ())
                if user.op == "builtin.get_item"
            }
        for index, output in layout.outputs.items():
            value_id = values.get(index)
            if value_id is None:
                continue
            satisfied_demands += sum(
                user.op in _DISTRIBUTED_ADAPTERS
                and user.type == output.abi_type
                for user in users.get(value_id, ())
            )
    return (
        (local_cost + adapter_cost) * call_count
        - satisfied_demands * _LOCAL_TRANSFORM_COST_SCALE
    )


def _layout_key(layout: _FunctionLayout):
    if layout.is_identity:
        return ("identity",)
    return (
        tuple(
            (index, item.source_type, item.target_type)
            for index, item in sorted(layout.inputs.items())
        ),
        tuple(
            (
                index,
                item.logical_type,
                item.abi_type,
                item.internal_adapter_id is not None,
                item.source_transform,
                item.restore_at_caller,
            )
            for index, item in sorted(layout.outputs.items())
        ),
    )


def _positive_env_float(name: str, default: float) -> float:
    try:
        value = float(os.getenv(name, str(default)))
    except ValueError:
        return default
    return value if value > 0 else default


def _positive_env_int(name: str, default: int) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except ValueError:
        return default
    return value if value > 0 else default


def _sanitize_name(value: str) -> str:
    return "".join(character if character.isalnum() else "_" for character in value)
