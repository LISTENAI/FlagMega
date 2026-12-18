# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Bounded, shared activation ABIs for repeated function calls."""

from collections import defaultdict
from dataclasses import replace
from itertools import product
from math import prod

from flagmega.ir import SBP, ContiguousSplit, DistributedType, ParameterKind, RefType, SBPSplit, TensorType, TupleType
from flagmega.ir.core.region import is_region
from flagmega.passes.distributed.search.candidate_identity import distributed_candidate_id
from flagmega.passes.distributed.search.candidates import DistributedCandidate
from flagmega.passes.functions import function_nodes

MAX_CALL_ABI_COMBINATIONS = 64


def eligible_sharded_callees(module, placement):
    if placement.size <= 1:
        return {}
    calls = defaultdict(list)
    for node in module.nodes:
        if node.op == "builtin.call":
            calls[str(node.attrs["callee"])].append(node)
    loop_calls = {
        node.id
        for function in module.functions if is_region(function)
        for node in function_nodes(module, function) if node.op == "builtin.call"
    }
    multi_chip = any(level in {"c", "d"} and extent > 1
                     for level, extent in zip(placement.hierarchy_levels, placement.hierarchy, strict=True))
    return {
        function.name: tuple(sites)
        for function in module.functions
        if function.name != module.entry and not is_region(function)
        and (sites := calls.get(function.name))
        and (len(sites) >= 2 or sites[0].id in loop_calls
             or (function.attrs.get("reusable") is True and multi_chip))
    }


def _constant_argument(module, node_id, constant_ids):
    node = module.node_map[node_id]
    if node_id in constant_ids or node.op in {"builtin.weight", "builtin.const_asset"}:
        return True
    if node.op == "builtin.get_item" and module.node_map[node.inputs[0]].op == "control.bank_get":
        return True
    return node.op == "control.bank_get"


def _chip_splits(tensor, placement, split_provider):
    for axis, (level, owners) in enumerate(zip(placement.hierarchy_levels, placement.hierarchy, strict=True)):
        if level not in {"c", "d"} or owners <= 1:
            continue
        for tensor_axis, extent in enumerate(tensor.shape):
            if extent.is_fixed and extent.fixed_value >= owners and extent.fixed_value % owners == 0:
                policies = [SBP.broadcast()] * tensor.rank
                policies[tensor_axis] = SBP.split_contiguous((axis,), extent.fixed_value // owners)
                yield DistributedType(tensor, tuple(policies), placement)


def _layouts(default, types):
    return tuple(dict.fromkeys((default, *(value for value in types
                               if isinstance(value, DistributedType) and value.partial is None
                               and value.placement == default.placement and value.tensor == default.tensor))))


def _carry_pairs(module, function, calls):
    call_ids = {node.id for node in calls}
    parameter_count = len(function.parameters)
    output_count = len(function.outputs)
    for call in calls:
        for parameter, argument in enumerate(call.inputs):
            node = module.node_map[argument]
            if output_count > 1 and node.op == "builtin.get_item" and node.inputs[0] in call_ids:
                output = int(node.attrs["index"])
                if not 0 <= output < output_count:
                    continue
            elif node.id in call_ids and output_count == 1:
                output = 0
            else:
                continue
            parameter_type = module.node_map[function.parameters[parameter]].type
            output_type = module.node_map[function.outputs[output]].type
            if (isinstance(parameter_type, TensorType) and isinstance(output_type, TensorType)
                    and parameter_type.shape == output_type.shape and parameter_type.dtype == output_type.dtype):
                yield parameter, parameter_count + output


def _priority_layout(value):
    if not isinstance(value, DistributedType):
        return False
    splits = [(index, policy) for index, policy in enumerate(value.axis_policies)
              if isinstance(policy, SBPSplit)]
    if len(splits) != 1 or value.exclusive is not None:
        return False
    axis, policy = splits[0]
    levels = tuple(value.placement.hierarchy_levels[i] for i in policy.hierarchy_axes)
    return ((len(levels) == 1 and levels[0] in {"c", "d"}
             and isinstance(policy.stages[0].distribution, ContiguousSplit))
            or (all(level == "b" for level in levels) and axis == value.tensor.rank - 1))


def _bounded_layouts(choices, carry_pairs):
    groups = [(index,) for index in range(len(choices))]
    if prod(map(len, choices)) > MAX_CALL_ABI_COMBINATIONS:
        for parameter, output in carry_pairs:
            if len(choices[parameter]) < 2 or len(choices[output]) < 2:
                continue
            common = tuple(value for value in choices[parameter] if value in choices[output])
            if not common:
                continue
            choices[parameter] = common
            choices[output] = common
            first = next(group for group in groups if parameter in group)
            second = next(group for group in groups if output in group)
            if first != second:
                groups[groups.index(first)] = (*first, *second)
                groups.remove(second)
    values = [tuple(value for value in choices[group[0]] if all(value in choices[index] for index in group[1:]))
              for group in groups]
    if prod(map(len, values)) > MAX_CALL_ABI_COMBINATIONS:
        values = [(options[0], *(value for value in options[1:] if _priority_layout(value))) for options in values]
    while prod(map(len, values)) > MAX_CALL_ABI_COMBINATIONS:
        largest = max(range(len(values)), key=lambda index: (len(values[index]), index))
        values[largest] = values[largest][:-1]
    for selected in product(*values):
        signature = [None] * len(choices)
        for group, value in zip(groups, selected, strict=True):
            for index in group:
                signature[index] = value
        yield tuple(signature)


def call_boundary_candidates(module, function, calls, buckets, placement, constant_ids,
                             parameter_kinds, split_provider, demands):
    from flagmega.passes.distributed.search.search import _broadcast_bank_ref, _interface_type

    choices = []
    param_choices = {}
    for index, parameter in enumerate(function.parameters):
        original = module.node_map[parameter].type
        if parameter_kinds[index] == ParameterKind.ATTRIBUTE:
            choices.append((original,))
        elif isinstance(original, RefType):
            choices.append((_broadcast_bank_ref(original, placement),))
        else:
            default = _interface_type(original, placement)
            if isinstance(original, TensorType) and not all(
                    _constant_argument(module, call.inputs[index], constant_ids) for call in calls):
                inputs = (candidate.return_type for call in calls
                          for candidate in buckets[call.inputs[index]].candidates)
                choices.append(_layouts(default, (*inputs, *demands[parameter],
                                                   *_chip_splits(original, placement, split_provider))))
            else:
                choices.append((default,))
        param_choices[parameter] = choices[index]
    for output in function.outputs:
        original = module.node_map[output].type
        default = _interface_type(original, placement)
        if isinstance(original, TensorType):
            choices.append(_layouts(default, (
                *(candidate.return_type for candidate in buckets[output].candidates),
                *param_choices.get(output, ()),
                *_chip_splits(original, placement, split_provider),
            )))
        else:
            choices.append((default,))
    count = len(function.parameters)
    pairs = _carry_pairs(module, function, calls)
    signatures = []
    for types in _bounded_layouts(choices, pairs):
        outputs = types[count:]
        return_type = outputs[0] if len(outputs) == 1 else TupleType(outputs)
        signatures.append((types[:count], return_type))
    return tuple(signatures)


def add_call_boundary_candidates(module, buckets, placement, constant_ids, function_parameter_kinds, split_provider):
    managed = eligible_sharded_callees(module, placement)
    if not managed:
        return buckets
    by_id = {bucket.node_id: bucket for bucket in buckets}
    parameters = {parameter for name in managed for parameter in module.function_map[name].parameters}
    demands = defaultdict(dict)
    for node in module.nodes:
        for index, source in enumerate(node.inputs):
            if source in parameters:
                for candidate in by_id[node.id].candidates:
                    demands[source][candidate.input_types[index]] = None
    for name, calls in managed.items():
        function = module.function_map[name]
        signatures = call_boundary_candidates(
            module, function, calls, by_id, placement, constant_ids, function_parameter_kinds[name],
            split_provider, demands,
        )
        for call in calls:
            candidates = [replace(by_id[call.id].candidates[0], input_types=signatures[0][0],
                                  return_type=signatures[0][1])]
            for inputs, output in signatures[1:]:
                candidates.append(DistributedCandidate(
                    distributed_candidate_id(call.id, "function-call-abi", output, inputs),
                    output, inputs, 0, "function-call-abi-sharded",
                    objective_model="flagmega.structural-distribution/v1",
                ))
            by_id[call.id] = replace(by_id[call.id], candidates=tuple(candidates))
        for index, parameter in enumerate(function.parameters):
            candidates = []
            for value in dict.fromkeys(inputs[index] for inputs, _ in signatures):
                originator = by_id[parameter].candidates[0]
                candidates.append(originator if originator.return_type == value else DistributedCandidate(
                    distributed_candidate_id(parameter, "function-bound-argument", value, ()),
                    value, (), 0, "function-bound-argument",
                    objective_model="flagmega.structural-distribution/v1",
                ))
            by_id[parameter] = replace(by_id[parameter], candidates=tuple(candidates))
    return [by_id[bucket.node_id] for bucket in buckets]


def call_output_type(module, call_id, candidate, index):
    call = module.node_map[call_id]
    if len(module.function_map[str(call.attrs["callee"])].outputs) == 1:
        return candidate.return_type
    return candidate.return_type.fields[index]


def call_output_boundary_id(call_id):
    return f"@call_output:{call_id}"


def call_output_edges(module, managed):
    for name, calls in managed.items():
        for index, output in enumerate(module.function_map[name].outputs):
            yield output, calls[0].id, index


def call_binding_relations(module, buckets, managed):
    for name, calls in managed.items():
        representative = calls[0].id
        candidates = buckets[representative].candidates
        for call in calls[1:]:
            yield representative, call.id, tuple((index, index) for index in range(len(candidates)))
        for index, parameter in enumerate(module.function_map[name].parameters):
            yield parameter, representative, tuple(
                (source, abi) for abi, candidate in enumerate(candidates)
                for source, value in enumerate(buckets[parameter].candidates)
                if value.return_type == candidate.input_types[index]
            )


def call_output_relations(module, buckets, managed, site_map):
    for output, representative, index in call_output_edges(module, managed):
        boundary = call_output_boundary_id(representative)
        yield output, representative, tuple(
            (source, abi) for abi, candidate in enumerate(buckets[representative].candidates)
            for source, value in enumerate(buckets[output].candidates)
            if value.return_type == call_output_type(module, representative, candidate, index)
            or (output, source, boundary, abi, index) in site_map
        )


def add_call_solver_constraints(model, candidate_model, graph, domains, variables, site_map):
    managed = graph.sharded_callees
    relations = (
        *call_binding_relations(graph.module, graph.bucket_map, managed),
        *call_output_relations(graph.module, graph.bucket_map, managed, site_map),
    )
    for producer, consumer, pairs in relations:
        support = defaultdict(list)
        for source, target in pairs:
            if source in domains[producer]:
                support[target].append(variables[producer, source])
        for target in domains[consumer]:
            if len(support[target]) == len(domains[producer]):
                continue
            condition = variables[consumer, target] <= sum(support[target])
            model.Add(condition)
            candidate_model.Add(condition)
