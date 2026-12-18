# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Attach split-plane Q8_1 preparation to compatible decode producers."""

from collections import defaultdict
from dataclasses import replace

from flagmega.ir import DistributedType, TupleType
from flagmega.ir.types.distributed_inference import all_broadcast, tensor_of
from flagmega.rules.neutral.helpers.utility import make_node


def _kernel(node, op):
    return node.op == "tir.kernel" and node.attrs["semantic_op"] == op


def _complete_row(value):
    if isinstance(value, DistributedType) and (
        not all_broadcast(value) or any(extent != 1 for extent in value.placement.hierarchy)
    ):
        return False
    return tensor_of(value).shape[0].value == 1


def _pack_result(node, result_type):
    attrs = node.attrs
    key = "parameters" if "parameters" in attrs else "semantic_parameters"
    params = {**attrs[key], "q8_1_epilogue": True}
    if "distribution" in params:
        params["distribution"] = {**params["distribution"], "output_type": result_type}
    return replace(node, type=result_type, attrs={**attrs, key: params})


def _params(node):
    return node.attrs.get("parameters", node.attrs.get("semantic_parameters", {}))


def _collapse_result(source, packed_type, by_id):
    params = _params(source)
    if (not _kernel(source, "nn.hc_pre_collapse")
            or params.get("elements_per_program") != 256 or "task_mapping" not in params):
        return None
    fused_id = f"{source.id}.q8_epilogue"
    if fused_id in by_id:
        return None
    fused = _pack_result(replace(source, id=fused_id), TupleType((source.type, packed_type)))
    float_item = make_node("builtin.get_item", source.id, (fused,), {"index": 0}, source.metadata)
    return fused, float_item


def _call_field(source, by_id, functions):
    if source.op == "builtin.get_item":
        call = by_id[source.inputs[0]]
        if call.op == "tir.call" and (callee := functions.get(call.attrs["callee"])) is not None:
            return call, callee, source.attrs["index"]
    return None


def fuse_q8_epilogues(nodes, functions, entry):
    by_id = {node.id: node for node in nodes}
    nested = {fn.name: fn for fn in functions if fn.name != entry and "region_kind" not in fn.attrs}
    callers = defaultdict(list)
    users = defaultdict(list)
    for node in nodes:
        if node.op == "tir.call" and node.attrs["callee"] in nested:
            callers[node.attrs["callee"]].append(node)
        for operand in node.inputs:
            users[operand].append(node)
    for function in functions:
        for output in function.outputs:
            users[output].append(None)

    replacements, packed_outputs = {}, defaultdict(dict)
    for prep in nodes:
        if not _kernel(prep, "math.q6_k_q8_1_prepare") or prep.id in replacements:
            continue
        source = by_id[prep.inputs[0]]
        if not _complete_row(source.type):
            continue
        prepares = tuple(user for user in users[source.id]
                         if user is not None and _kernel(user, "math.q6_k_q8_1_prepare"))
        if any(user.type != prep.type for user in prepares):
            continue
        crossing = _call_field(source, by_id, nested)
        collapse = source if crossing is None else by_id[crossing[1].outputs[crossing[2]]]
        fused_collapse = _collapse_result(collapse, prep.type, by_id)
        if fused_collapse is not None:
            _rewrite_prepared_collapse(
                crossing, collapse, source, prep, callers, users, packed_outputs, replacements, by_id,
                fused_collapse, prepares,
            )
        elif source.op == "builtin.get_item" and source.attrs["index"] == 0:
            producer = by_id[source.inputs[0]]
            if (not _kernel(producer, "nn.gdn_recurrent_core")
                    or _params(producer).get("variant") != "whole_head_sm90_phased_v5"
                    or producer.attrs["semantic_attrs"]["value_head_dim"] != 128
                    or len(prepares) != len(users[source.id])
                    or any(user is None or (user.id != source.id and (
                        user.op != "builtin.get_item" or user.attrs["index"] != 1
                    )) for user in users[producer.id])):
                continue
            fused = _pack_result(producer, TupleType((prep.type, producer.type.fields[1])))
            replacements[producer.id] = (fused,)
            replacements[source.id] = ()
            for item in prepares:
                replacements[item.id] = (
                    make_node("builtin.get_item", item.id, (fused,), {"index": 0}, item.metadata),
                )
    for name, exports in packed_outputs.items():
        fields = tuple(item for item, _ in exports.values())
        for call in callers[name]:
            replacements[call.id] = (replace(call, type=TupleType((*call.type.fields, *(v.type for v in fields)))),)
        nested[name] = replace(nested[name], outputs=(*nested[name].outputs, *(v.id for v in fields)))
    return (
        tuple(new for node in nodes for new in replacements.get(node.id, (node,))),
        tuple(nested.get(fn.name, fn) for fn in functions),
    )


def _export_packed_collapse(
    crossing, collapse, source, prep, callers, users, packed_outputs, replacements, by_id, fused_collapse,
):
    call, callee, field = crossing
    if (collapse.type != source.type or any(
        not isinstance(caller.type, TupleType) or any(
            user is None or user.op != "builtin.get_item" for user in users[caller.id]
        ) for caller in callers[callee.name]
    )):
        return
    exports = packed_outputs[callee.name]
    if field not in exports:
        packed_id = f"{collapse.id}.q8_output"
        if packed_id in by_id:
            return
        fused, float_item = replacements.get(collapse.id, fused_collapse)[:2]
        if fused.type.fields[1] != prep.type:
            return
        packed = make_node("builtin.get_item", packed_id, (fused,), {"index": 1}, {})
        exports[field] = packed, len(callee.outputs) + len(exports)
        replacements[collapse.id] = (fused, float_item, packed)
    packed, index = exports[field]
    if packed.type != prep.type:
        return
    fields = (*call.type.fields, *(item.type for item, _ in exports.values()))
    result = replace(call, type=TupleType(fields))
    return result, index


def _rewrite_prepared_collapse(
    crossing, collapse, source, prep, callers, users, packed_outputs, replacements, by_id, fused_collapse, prepares,
):
    if crossing is None:
        fused = replacements.setdefault(collapse.id, fused_collapse)[0]
        if fused.type.fields[1] != prep.type:
            return
        result, index = fused, 1
    else:
        exported = _export_packed_collapse(
            crossing, collapse, source, prep, callers, users, packed_outputs, replacements, by_id,
            fused_collapse,
        )
        if exported is None:
            return
        result, index = exported
    for item in prepares:
        replacements[item.id] = (
            make_node("builtin.get_item", item.id, (result,), {"index": index}, item.metadata),
        )
