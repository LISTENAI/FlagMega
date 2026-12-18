# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Rewrite function boundaries and callers to the selected layout."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

from flagmega.errors import IRVerificationError
from flagmega.ir import (
    PURE,
    DistributedType,
    IRModule,
    IRType,
    Node,
    TensorLayout,
    TupleType,
    VectorType,
    is_local_shard_subview,
    sharded_view_error,
    verify_module,
)
from flagmega.ir.core.graph_walk import function_nodes
from flagmega.ir.schemas.entry_abi import redirect_entry_abi
from flagmega.passes.core.constants import ConstnessAnalysis
from flagmega.passes.distributed.materialize.realization import (
    DistributedReshardRealization,
    DistributedReshardSourceKind,
    DistributedReshardUsageKind,
)
from flagmega.passes.functions.boundary_layout.analysis import (
    _collect_candidate_layouts as _collect_candidate_layouts,
)
from flagmega.passes.functions.boundary_layout.analysis import (
    _sanitize_name as _sanitize_name,
)
from flagmega.passes.functions.boundary_layout.analysis import (
    _select_layouts as _select_layouts,
)
from flagmega.passes.functions.boundary_layout.iteration import selected_call_results
from flagmega.passes.functions.boundary_layout.verify import (
    _DISTRIBUTED_ADAPTERS as _DISTRIBUTED_ADAPTERS,
)
from flagmega.passes.functions.boundary_layout.verify import (
    _calls_by_callee as _calls_by_callee,
)
from flagmega.passes.functions.boundary_layout.verify import (
    _classify_types as _classify_types,
)
from flagmega.passes.functions.boundary_layout.verify import (
    _FunctionLayout as _FunctionLayout,
)
from flagmega.passes.functions.boundary_layout.verify import (
    _InputLayout as _InputLayout,
)
from flagmega.passes.functions.boundary_layout.verify import (
    _needs_logical_projection as _needs_logical_projection,
)
from flagmega.passes.functions.boundary_layout.verify import (
    _OutputLayout as _OutputLayout,
)
from flagmega.passes.functions.boundary_layout.verify import (
    _realization_op as _realization_op,
)
from flagmega.passes.functions.boundary_layout.verify import (
    _source_kind as _source_kind,
)
from flagmega.passes.functions.boundary_layout.verify import (
    _user_map as _user_map,
)

_MAX_PLANNING_ITERATIONS = 8


def propagate_post_auto_distributed_function_boundary_layouts(
    module: IRModule,
    realization_policy,
) -> IRModule:
    """Select and propagate distributed ABIs to a fixed point."""

    current = verify_module(module)
    for iteration in range(_MAX_PLANNING_ITERATIONS):
        rewritten = _propagate_one_iteration(
            current,
            realization_policy,
            enable_caller_output_demand=iteration == 0,
        )
        if rewritten is current:
            return current
        current = rewritten

    constants = ConstnessAnalysis.analyze(current).constants
    remaining = _collect_candidate_layouts(
        current,
        realization_policy,
        constants,
        enable_caller_output_demand=False,
    )
    if remaining:
        details = ", ".join(
            f"{name}: {[candidate.candidate_id for candidate in candidates]}"
            for name, candidates in sorted(remaining.items())
        )
        raise IRVerificationError(
            "Post-AutoDistribution function-boundary planning did not "
            f"converge within {_MAX_PLANNING_ITERATIONS} iterations; "
            f"remaining variants: {details}.",
            stage=current.stage,
        )
    return current


def _propagate_one_iteration(
    module: IRModule,
    realization_policy,
    *,
    enable_caller_output_demand: bool,
) -> IRModule:
    module = verify_module(module)
    constants = ConstnessAnalysis.analyze(module).constants
    users = _user_map(module)
    calls = _calls_by_callee(module)
    candidates = _collect_candidate_layouts(
        module,
        realization_policy,
        constants,
        users=users,
        calls=calls,
        enable_caller_output_demand=enable_caller_output_demand,
    )
    layouts = _select_layouts(module, candidates, users, calls)
    if not layouts:
        return module

    occupied = {node.id for node in module.nodes}
    node_map = module.node_map

    # Allocate callee-local ABI producers only for selected caller-demand
    # variants.  Internal variants reuse the source of the stripped adapter.
    for function_name, layout in tuple(layouts.items()):
        outputs = {}
        for index, output in layout.outputs.items():
            if output.source_transform:
                abi_id = _fresh_id(
                    f"{output.source_id}.distributed_boundary_abi", occupied)
                occupied.add(abi_id)
                output = replace(output, abi_id=abi_id)
            else:
                output = replace(output, abi_id=output.source_id)
            outputs[index] = output
        layouts[function_name] = replace(layout, outputs=outputs)

    function_output_roots = {
        output for function in module.functions for output in function.outputs
    }

    # A selected output ABI needs a raw typed value at every call.  Single
    # outputs use a renamed call; tuple outputs use a renamed GetItem.  When a
    # tuple call itself has a logical consumer, preserve its old type with an
    # explicit per-field wrapper exactly like nncase's WrapOutputs.
    raw_projection_ids, projection_layouts, tuple_raw_call_ids = _plan_call_result_views(
        module, layouts, occupied, function_output_roots, users, node_map
    )

    (
        removed_substitutions,
        removed_owners,
        parameter_layouts,
        raw_parameter_restores,
        raw_parameter_use_nodes,
        narrowed_raw_views,
    ) = _plan_parameter_layouts(
        layouts,
        raw_projection_ids,
        projection_layouts,
        users,
        module,
        occupied,
        realization_policy,
        node_map,
        function_output_roots,
    )

    source_helpers = _plan_source_helpers(layouts, node_map, raw_parameter_restores, constants, realization_policy)

    nodes = _rewrite_distributed_boundary_nodes(
        source_helpers,
        removed_substitutions,
        removed_owners,
        module,
        narrowed_raw_views,
        parameter_layouts,
        raw_parameter_restores,
        layouts,
        raw_projection_ids,
        projection_layouts,
        node_map,
        occupied,
        constants,
        realization_policy,
        tuple_raw_call_ids,
        users,
        function_output_roots,
        raw_parameter_use_nodes,
    )

    functions, entry_output_redirects = _rewrite_function_signatures(
        module, layouts, raw_parameter_restores, removed_substitutions
    )

    points = tuple(
        replace(point, owner=_resolve(point.owner, removed_owners))
        if point.owner in removed_owners else point
        for point in module.selection_points
    )
    choices = dict(module.metadata.get(
        "distributed_function_boundary_layout_choices", {}))
    for function_name in layouts:
        choices.pop(function_name, None)
    decisions = list(module.metadata.get(
        "distributed_function_boundary_layout_decisions", ()))
    decisions.extend(
        {
            "function": function_name,
            "candidate": layout.candidate_id,
            "solver": "ortools-cp-sat",
        }
        for function_name, layout in sorted(layouts.items())
    )
    metadata = dict(module.metadata)
    if choices:
        metadata["distributed_function_boundary_layout_choices"] = choices
    else:
        metadata.pop("distributed_function_boundary_layout_choices", None)
    metadata["distributed_function_boundary_layout_decisions"] = tuple(decisions)
    entry = next(function for function in functions if function.name == module.entry)
    metadata = dict(redirect_entry_abi(
        metadata,
        entry_output_redirects,
        known_values={*(str(value) for value in entry.parameters), *(str(value) for value in entry.outputs)},
        stage=module.stage,
    ))

    return verify_module(replace(
        module,
        nodes=tuple(nodes),
        functions=tuple(functions),
        selection_points=points,
        metadata=metadata,
    ))


def _rewrite_distributed_boundary_nodes(
    source_helpers,
    removed_substitutions,
    removed_owners,
    module,
    narrowed_raw_views,
    parameter_layouts,
    raw_parameter_restores,
    layouts,
    raw_projection_ids,
    projection_layouts,
    node_map,
    occupied,
    constants,
    realization_policy,
    tuple_raw_call_ids,
    users,
    function_output_roots,
    raw_parameter_use_nodes,
):
    nodes: list[Node] = []

    def append_projection_source_helpers(original, raw, output):
        for helper in source_helpers.get(original.id, ()):
            if helper.type == output.abi_type:
                # A nested call's selected ABI is already the outer result's
                # requested distribution. Retain that actual producer rather
                # than referencing an adapter omitted by the projection path.
                removed_substitutions[helper.id] = raw.id
                removed_owners[helper.id] = raw.id
            else:
                nodes.append(helper)

    def projection_needs_source_view(original, output):
        return any(helper.type != output.abi_type for helper in source_helpers.get(original.id, ()))

    for original in module.nodes:
        if original.id in removed_substitutions:
            continue
        original = narrowed_raw_views.get(original.id, original)

        if original.id in parameter_layouts:
            item = parameter_layouts[original.id]
            nodes.append(replace(
                original,
                type=item.target_type,
                metadata={
                    **dict(original.metadata),
                    "boundary_layout": "distributed",
                    "introduced_by": (
                        "PropagatePostAutoDistributedFunctionBoundaryLayouts"
                    ),
                },
            ))
            if original.id in raw_parameter_restores:
                nodes.append(raw_parameter_restores[original.id])
            nodes.extend(source_helpers.get(original.id, ()))
            continue

        if original.op == "builtin.call" and str(original.attrs["callee"]) in layouts:
            _rewrite_call_boundary(
                layouts,
                original,
                raw_projection_ids,
                projection_layouts,
                node_map,
                removed_substitutions,
                occupied,
                constants,
                realization_policy,
                nodes,
                module,
                tuple_raw_call_ids,
                removed_owners,
                source_helpers,
                users,
                function_output_roots,
                projection_needs_source_view,
                append_projection_source_helpers,
            )
            continue

        if original.id in raw_projection_ids:
            output = projection_layouts[original.id]
            projection_inputs = tuple(
                tuple_raw_call_ids.get(value, _resolve(value, removed_substitutions))
                for value in original.inputs
            )
            raw = replace(
                original,
                id=raw_projection_ids[original.id],
                inputs=projection_inputs,
                type=output.abi_type,
                metadata={
                    **dict(original.metadata),
                    "introduced_by": (
                        "PropagatePostAutoDistributedFunctionBoundaryLayouts"
                    ),
                    "boundary_layout": "distributed_abi",
                },
            )
            nodes.append(raw)
            if _needs_logical_projection(
                original,
                output,
                users,
                removed_substitutions,
                layouts,
                function_output_roots,
            ) or projection_needs_source_view(original, output):
                nodes.append(_make_compatibility_view(
                    original,
                    raw.id,
                    output,
                    realization_policy,
                ))
            else:
                removed_substitutions[original.id] = raw.id
                removed_owners[original.id] = raw.id
            append_projection_source_helpers(original, raw, output)
            continue

        # A non-selected distributed use of a promoted parameter reshards
        # directly from the new ABI.  It is not a raw logical use and must not
        # take a detour through the compatibility restore.
        if (
            original.op in _DISTRIBUTED_ADAPTERS
            and len(original.inputs) == 1
            and original.inputs[0] in parameter_layouts
        ):
            parameter_layout = parameter_layouts[original.inputs[0]]
            realization = _classify_types(
                parameter_layout.target_type,
                original.type,
                DistributedReshardSourceKind.FUNCTION_PARAMETER,
                DistributedReshardUsageKind.INTERNAL,
                realization_policy,
            )
            if realization is DistributedReshardRealization.UNSUPPORTED:
                raise IRVerificationError(
                    f"Cannot realize promoted distributed parameter "
                    f"{parameter_layout.target_type!r} -> {original.type!r}.",
                    stage=module.stage,
                    node_id=original.id,
                )
            nodes.append(replace(
                original,
                op=_realization_op(realization),
                inputs=(parameter_layout.parameter_id,),
                attrs={"new_type": original.type},
                metadata={
                    **dict(original.metadata),
                    "introduced_by": (
                        "PropagatePostAutoDistributedFunctionBoundaryLayouts"
                    ),
                    "boundary_layout": "direct_distributed_reshard",
                },
            ))
            nodes.extend(source_helpers.get(original.id, ()))
            continue

        rewritten = replace(
            original,
            inputs=tuple(
                raw_parameter_restores[value].id
                if (
                    value in raw_parameter_restores
                    and original.id in raw_parameter_use_nodes[value]
                )
                else _resolve(value, removed_substitutions)
                for value in original.inputs
            ),
        )
        nodes.append(rewritten)
        nodes.extend(source_helpers.get(original.id, ()))
    return nodes


def _plan_call_result_views(module, layouts, occupied, function_output_roots, users, node_map):
    raw_projection_ids: dict[str, str] = {}
    projection_layouts: dict[str, _OutputLayout] = {}
    tuple_raw_call_ids: dict[str, str] = {}
    for node, _, output in selected_call_results(module.nodes, node_map, layouts):
        if output is None and node.id not in function_output_roots and all(
            user.op == "builtin.get_item" for user in users.get(node.id, ())
        ):
            continue
        raw_id = _fresh_id(f"{node.id}.distributed_boundary_abi", occupied)
        occupied.add(raw_id)
        if output is None:
            tuple_raw_call_ids[node.id] = raw_id
        else:
            raw_projection_ids[node.id] = raw_id
            projection_layouts[node.id] = output
    return raw_projection_ids, projection_layouts, tuple_raw_call_ids


def _plan_parameter_layouts(
    layouts,
    raw_projection_ids,
    projection_layouts,
    users,
    module,
    occupied,
    realization_policy,
    node_map,
    function_output_roots,
):
    removed_substitutions: dict[str, str] = {}
    removed_owners: dict[str, str] = {}
    parameter_layouts: dict[str, _InputLayout] = {}
    for layout in layouts.values():
        for item in layout.inputs.values():
            parameter_layouts[item.parameter_id] = item
            for adapter_id in item.adapter_ids:
                removed_substitutions[adapter_id] = item.parameter_id
                removed_owners[adapter_id] = item.parameter_id
        for output in layout.outputs.values():
            if output.internal_adapter_id is not None:
                removed_substitutions[output.internal_adapter_id] = output.source_id
                removed_owners[output.internal_adapter_id] = output.source_id

    # A caller transform that asks for the selected ABI consumes the raw call
    # directly.  Other consumers retain a compatibility reshard.
    for projection_id, raw_id in raw_projection_ids.items():
        output = projection_layouts[projection_id]
        for consumer in users.get(projection_id, ()):
            if (
                consumer.op in _DISTRIBUTED_ADAPTERS
                and len(consumer.inputs) == 1
                and consumer.type == output.abi_type
            ):
                removed_substitutions[consumer.id] = raw_id
                removed_owners[consumer.id] = raw_id

    raw_parameter_restores: dict[str, Node] = {}
    raw_parameter_use_nodes: dict[str, frozenset[str]] = {}
    narrowed_raw_views: dict[str, Node] = {}
    for function_name, layout in layouts.items():
        owned = {node.id for node in function_nodes(module, layout.function)}
        for item in layout.inputs.values():
            raw_users = frozenset(
                user.id
                for user in users.get(item.parameter_id, ())
                if user.id in owned and user.op not in _DISTRIBUTED_ADAPTERS
            )
            output_needs_logical_source = (
                item.parameter_id in layout.function.outputs
                or any(
                    output.source_id == item.parameter_id
                    for output in layout.outputs.values()
                )
            )
            if not raw_users and not output_needs_logical_source:
                continue
            restore_id = _fresh_id(
                f"{item.parameter_id}.distributed_boundary_restore", occupied)
            occupied.add(restore_id)
            raw_parameter_restores[item.parameter_id] = _make_adapter_node(
                restore_id,
                item.parameter_id,
                item.target_type,
                item.source_type,
                DistributedReshardSourceKind.FUNCTION_PARAMETER,
                DistributedReshardUsageKind.INTERNAL,
                realization_policy,
                metadata={
                    "introduced_by": (
                        "PropagatePostAutoDistributedFunctionBoundaryLayouts"
                    ),
                    "boundary_layout": "raw_parameter_restore",
                    "callee": function_name,
                    "parameter_index": item.index,
                },
            )
            if not output_needs_logical_source:
                narrowed = _narrow_snapshot_owner_demand(
                    raw_parameter_restores[item.parameter_id],
                    item.target_type,
                    raw_users,
                    node_map,
                    users,
                    owned,
                    function_output_roots,
                )
                if narrowed is not None:
                    restore, cast, view = narrowed
                    raw_parameter_restores[item.parameter_id] = restore
                    narrowed_raw_views[cast.id] = cast
                    removed_substitutions[view.id] = cast.id
                    removed_owners[view.id] = cast.id
            raw_parameter_use_nodes[item.parameter_id] = raw_users
    return (
        removed_substitutions,
        removed_owners,
        parameter_layouts,
        raw_parameter_restores,
        raw_parameter_use_nodes,
        narrowed_raw_views,
    )


def _plan_source_helpers(layouts, node_map, raw_parameter_restores, constants, realization_policy):
    source_helpers: dict[str, list[Node]] = {}
    for function_name, layout in layouts.items():
        for output in layout.outputs.values():
            if not output.source_transform:
                continue
            assert output.abi_id is not None
            source = node_map[output.source_id]
            helper_input = (
                raw_parameter_restores[output.source_id].id
                if output.source_id in raw_parameter_restores
                else output.source_id
            )
            source_helpers.setdefault(output.source_id, []).append(
                _make_adapter_node(
                    output.abi_id,
                    helper_input,
                    output.logical_type,
                    output.abi_type,
                    _source_kind(source, constants),
                    DistributedReshardUsageKind.INTERNAL,
                    realization_policy,
                    metadata={
                        "introduced_by": (
                            "PropagatePostAutoDistributedFunctionBoundaryLayouts"
                        ),
                        "boundary_layout": "distributed_output_abi",
                        "callee": function_name,
                        "output_index": output.index,
                    },
                )
            )
    return source_helpers


def _rewrite_call_boundary(
    layouts,
    original,
    raw_projection_ids,
    projection_layouts,
    node_map,
    removed_substitutions,
    occupied,
    constants,
    realization_policy,
    nodes,
    module,
    tuple_raw_call_ids,
    removed_owners,
    source_helpers,
    users,
    function_output_roots,
    projection_needs_source_view,
    append_projection_source_helpers,
):
    layout = layouts[str(original.attrs["callee"])]
    arguments = list(original.inputs)
    helpers: list[Node] = []
    for index, item in layout.inputs.items():
        argument_id = arguments[index]
        projected_raw = raw_projection_ids.get(argument_id)
        if (
            projected_raw is not None
            and projection_layouts[argument_id].abi_type == item.target_type
        ):
            arguments[index] = projected_raw
            continue
        argument = node_map[argument_id]
        if argument.type == item.target_type:
            arguments[index] = _resolve(
                argument_id, removed_substitutions)
            continue
        if (
            argument.op in _DISTRIBUTED_ADAPTERS
            and len(argument.inputs) == 1
            and node_map[argument.inputs[0]].type == item.target_type
        ):
            arguments[index] = _resolve(
                argument.inputs[0], removed_substitutions)
            continue
        resolved_id = _resolve(argument_id, removed_substitutions)
        resolved = node_map.get(resolved_id, argument)
        helper_id = _fresh_id(
            f"{original.id}.arg{index}.distributed_boundary_reshard",
            occupied,
        )
        occupied.add(helper_id)
        helpers.append(_make_adapter_node(
            helper_id,
            resolved_id,
            resolved.type,
            item.target_type,
            _source_kind(resolved, constants),
            DistributedReshardUsageKind.FUNCTION_BOUNDARY,
            realization_policy,
            metadata={
                "introduced_by": (
                    "PropagatePostAutoDistributedFunctionBoundaryLayouts"
                ),
                "callee": layout.function.name,
                "parameter_index": index,
            },
        ))
        arguments[index] = helper_id
    nodes.extend(helpers)
    rewritten_call = replace(
        original,
        inputs=tuple(arguments),
        type=_result_type_after_layout(module, layout),
        metadata={
            **dict(original.metadata),
            "introduced_by": (
                "PropagatePostAutoDistributedFunctionBoundaryLayouts"
            ),
        },
    )
    if original.id in tuple_raw_call_ids:
        raw_call = replace(
            rewritten_call,
            id=tuple_raw_call_ids[original.id],
            metadata={
                **dict(rewritten_call.metadata),
                "boundary_layout": "distributed_abi",
            },
        )
        nodes.append(raw_call)
        wrapper_fields = []
        assert isinstance(original.type, TupleType)
        assert isinstance(raw_call.type, TupleType)
        for field_index, (raw_type, logical_type) in enumerate(zip(
            raw_call.type.fields, original.type.fields, strict=True
        )):
            field_id = _fresh_id(
                f"{original.id}.distributed_boundary_field{field_index}",
                occupied,
            )
            occupied.add(field_id)
            nodes.append(Node(
                field_id,
                "builtin.get_item",
                (raw_call.id,),
                raw_type,
                PURE,
                {"index": field_index},
                {
                    "introduced_by": (
                        "PropagatePostAutoDistributedFunctionBoundaryLayouts"
                    ),
                    "boundary_layout": "distributed_abi",
                },
            ))
            output_layout = layout.outputs.get(field_index)
            if output_layout is None or raw_type == logical_type:
                wrapper_fields.append(field_id)
                continue
            if not output_layout.restore_at_caller:
                raise IRVerificationError(
                    f"Irreversible output {field_index} of call "
                    f"{original.id!r} has a direct tuple consumer.",
                    stage=module.stage,
                    node_id=original.id,
                )
            logical_id = _fresh_id(
                f"{field_id}.logical", occupied)
            occupied.add(logical_id)
            nodes.append(_make_adapter_node(
                logical_id,
                field_id,
                raw_type,
                logical_type,
                DistributedReshardSourceKind.INTERNAL,
                DistributedReshardUsageKind.INTERNAL,
                realization_policy,
                metadata={
                    "introduced_by": (
                        "PropagatePostAutoDistributedFunctionBoundaryLayouts"
                    ),
                    "boundary_layout": "logical_view",
                },
            ))
            wrapper_fields.append(logical_id)
        nodes.append(Node(
            original.id,
            "builtin.tuple",
            tuple(wrapper_fields),
            original.type,
            PURE,
            {},
            {
                **dict(original.metadata),
                "introduced_by": (
                    "PropagatePostAutoDistributedFunctionBoundaryLayouts"
                ),
                "boundary_layout": "logical_tuple_view",
            },
        ))
        removed_owners[original.id] = raw_call.id
        nodes.extend(source_helpers.get(original.id, ()))
        return
    if original.id not in raw_projection_ids:
        nodes.append(rewritten_call)
        nodes.extend(source_helpers.get(original.id, ()))
        return
    output = projection_layouts[original.id]
    raw = replace(
        rewritten_call,
        id=raw_projection_ids[original.id],
        type=output.abi_type,
        metadata={
            **dict(rewritten_call.metadata),
            "boundary_layout": "distributed_abi",
        },
    )
    nodes.append(raw)
    if _needs_logical_projection(
        original,
        output,
        users,
        removed_substitutions,
        layouts,
        function_output_roots,
    ) or projection_needs_source_view(original, output):
        nodes.append(_make_compatibility_view(
            original,
            raw.id,
            output,
            realization_policy,
        ))
    else:
        removed_substitutions[original.id] = raw.id
        removed_owners[original.id] = raw.id
    append_projection_source_helpers(original, raw, output)


def _rewrite_function_signatures(module, layouts, raw_parameter_restores, removed_substitutions):
    functions = []
    # A published entry ABI names entry node ids; boundary relayout can rename
    # them, so record the entry redirect and apply it to the contract below.
    entry_output_redirects: dict[str, str] = {}
    for function in module.functions:
        layout = layouts.get(function.name)
        outputs = []
        for index, output_id in enumerate(function.outputs):
            if layout is not None and index in layout.outputs:
                output_layout = layout.outputs[index]
                replacement = output_layout.abi_id
                assert replacement is not None
                if replacement in raw_parameter_restores:
                    replacement = raw_parameter_restores[replacement].id
            elif output_id in raw_parameter_restores:
                replacement = raw_parameter_restores[output_id].id
            else:
                replacement = output_id
            resolved = _resolve(replacement, removed_substitutions)
            if function.name == module.entry and resolved != output_id:
                entry_output_redirects[output_id] = resolved
            outputs.append(resolved)
        attrs = dict(function.attrs)
        if layout is not None:
            attrs["post_auto_distributed_boundary_layout"] = {
                "inputs": tuple(sorted(layout.inputs)),
                "outputs": tuple(sorted(layout.outputs)),
            }
        functions.append(replace(
            function,
            outputs=tuple(outputs),
            attrs=attrs,
        ))
    return functions, entry_output_redirects


def _narrow_snapshot_owner_demand(
    restore: Node,
    source_type: DistributedType,
    raw_users: frozenset[str],
    node_map: Mapping[str, Node],
    users: Mapping[str, tuple[Node, ...]],
    owned: set[str],
    function_outputs: set[str],
) -> tuple[Node, Node, Node] | None:
    """Retain a private snapshot, restricted to a unique byte-view demand.

    A bitcast followed by a narrowing view does not consume every broadcast
    replica. Move its ownership demand before the copy without changing the
    element representation or replacing that copy with a source alias.
    """
    if restore.op != "distributed.boxing" or len(raw_users) != 1:
        return None
    cast = node_map[next(iter(raw_users))]
    if (cast.op != "tensors.bitcast" or cast.effect != PURE
            or len(cast.inputs) != 1 or cast.id in function_outputs):
        return None
    consumers = users.get(cast.id, ())
    if len(consumers) != 1:
        return None
    view = consumers[0]
    if (view.op != "distributed.sharded_view" or view.effect != PURE
            or view.id not in owned or view.id in function_outputs
            or any(user.id not in owned for user in users.get(view.id, ()))):
        return None
    types = (source_type, restore.type, cast.type, view.type)
    if (not all(isinstance(value, DistributedType) for value in types)
            or any(value.partial is not None or value.exclusive is not None for value in types)
            or any(value.placement != source_type.placement for value in types)
            or any(value.tensor.layout != TensorLayout() for value in types)):
        return None
    before, after = restore.type.tensor, cast.type.tensor
    if (not isinstance(before.dtype, VectorType) or not isinstance(after.dtype, VectorType)
            or before.dtype.elem_type != after.dtype.elem_type
            or before.dtype.itemsize != after.dtype.itemsize or before.shape != after.shape
            or cast.type.tensor != view.type.tensor
            or cast.type.axis_policies != restore.type.axis_policies):
        return None
    target = replace(restore.type, axis_policies=view.type.axis_policies)
    if (target == restore.type or target == source_type
            or sharded_view_error(restore.type, target) is not None
            or sharded_view_error(source_type, target) is not None
            or not is_local_shard_subview(restore.type, target)
            or not is_local_shard_subview(source_type, target)):
        return None
    # An identity Boxing may be removed downstream; its snapshot lifetime has
    # not been proved here, so retain the original restore for that case.
    # Deliberately retain Boxing: the ordinary realization policy can select
    # ShardedView for this owner subset, which would discard snapshot lifetime.
    narrowed_restore = replace(
        restore,
        type=target,
        attrs={"new_type": target},
        metadata={**dict(restore.metadata), "owner_demand": view.id},
    )
    narrowed_cast = replace(cast, type=view.type)
    return narrowed_restore, narrowed_cast, view


def _make_compatibility_view(
    original: Node,
    raw_id: str,
    output: _OutputLayout,
    realization_policy,
) -> Node:
    if not output.restore_at_caller:
        raise IRVerificationError(
            f"Irreversible output {original.id!r} unexpectedly requires a "
            "caller compatibility view.",
            node_id=original.id,
        )
    return _make_adapter_node(
        original.id,
        raw_id,
        output.abi_type,
        output.logical_type,
        DistributedReshardSourceKind.INTERNAL,
        DistributedReshardUsageKind.INTERNAL,
        realization_policy,
        metadata={
            **dict(original.metadata),
            "introduced_by": (
                "PropagatePostAutoDistributedFunctionBoundaryLayouts"
            ),
            "boundary_layout": "logical_view",
        },
    )


def _make_adapter_node(
    node_id: str,
    input_id: str,
    source_type: IRType,
    target_type: IRType,
    source_kind: DistributedReshardSourceKind,
    usage_kind: DistributedReshardUsageKind,
    realization_policy,
    *,
    metadata: Mapping[str, object],
) -> Node:
    realization = _classify_types(
        source_type,
        target_type,
        source_kind,
        usage_kind,
        realization_policy,
    )
    if realization is DistributedReshardRealization.UNSUPPORTED:
        raise IRVerificationError(
            f"Cannot realize distributed boundary {source_type!r} -> "
            f"{target_type!r} for {usage_kind.value}.",
            node_id=node_id,
        )
    return Node(
        node_id,
        _realization_op(realization),
        (input_id,),
        target_type,
        PURE,
        {"new_type": target_type},
        dict(metadata),
    )


def _result_type_after_layout(module: IRModule, layout: _FunctionLayout) -> IRType:
    fields = tuple(
        layout.outputs[index].abi_type
        if index in layout.outputs else module.node_map[output].type
        for index, output in enumerate(layout.function.outputs)
    )
    return fields[0] if len(fields) == 1 else TupleType(fields)


def _resolve(value: str | None, substitutions: dict[str, str]) -> str | None:
    while value in substitutions:
        replacement = substitutions[value]
        if replacement == value:
            break
        value = replacement
    return value


def _fresh_id(stem: str, occupied: set[str]) -> str:
    if stem not in occupied:
        return stem
    index = 1
    while f"{stem}.{index}" in occupied:
        index += 1
    return f"{stem}.{index}"
