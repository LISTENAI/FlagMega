# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Fuse a private split-K projection, rotary pair, and ordered cache append."""

from dataclasses import replace

from flagmega.dialects.ftt.ops.packed_qkv_cache_front import PackedQKVCacheFront
from flagmega.dialects.ftt.rules.fuse_gather_reduce_norm_apply import _users
from flagmega.dialects.ftt.rules.fuse_gather_reduce_qkv_rope_with_cache import _trace
from flagmega.errors import IRSchemaError
from flagmega.ir import PURE, Node, TupleType
from flagmega.ir.types.distributed_inference import tensor_of
from flagmega.pattern_match import F, wildcard
from flagmega.rules.core import RewriteEffectPolicy, RewriteResult, RewriteRule

_LAYOUT = ("seq", "head", "dim")
_ROPE = "ftt.vectorized_rope"


def fuse_packed_qkv_cache_front_rule():
    layer = wildcard("layer")
    key = F.nn.is_update_paged_attention_kv_cache(
        F.ftt.is_vectorized_rope(wildcard("key"), call_name="key_rope"),
        wildcard("state"), layer, wildcard("no_advance"),
        cache_kind="key", call_name="key_update",
    ).with_user_count(1)
    return RewriteRule(
        "FusePackedQKVCacheFront",
        F.nn.is_update_paged_attention_kv_cache(
            wildcard("value"), key, layer, wildcard("advance"), cache_kind="value", call_name="value_update",
        ),
        _rewrite,
        effect_policy=RewriteEffectPolicy.ALLOW,
    )


def _trace_field(value, index, module, removed):
    projection = _trace(value, module, removed)
    if projection.op != "builtin.get_item" or projection.attrs["index"] != index:
        return None
    removed.add(projection.id)
    return module.node_map[projection.inputs[0]]


def _constant(module, identifier):
    node = module.node_map[identifier]
    return node.attrs["value"] if node.op in {"builtin.scalar_const", "tir.scalar_const"} else None


def _publishes_current_slot(module, identifier):
    """Recognize a one-token cache publication that leaves seq_lens intact."""
    nodes = module.node_map
    node = nodes[identifier]
    arguments = {}
    if node.op == "builtin.get_item":
        producer = nodes[node.inputs[0]]
        if producer.op == "builtin.call":
            callee = module.function_map[producer.attrs["callee"]]
            arguments = dict(zip(callee.parameters, producer.inputs, strict=True))
            node = nodes[callee.outputs[node.attrs["index"]]]
    if node.op == "builtin.get_item" and node.attrs["index"] == 1:
        front = nodes[node.inputs[0]]
        if front.op == PackedQKVCacheFront.op_name:
            return _constant(module, arguments.get(front.inputs[5], front.inputs[5])) is False
    if node.op != "nn.update_paged_attention_kv_cache":
        return False
    slots, _, _, advance = node.inputs
    return (tensor_of(nodes[slots].type).shape[0].fixed_value == 1
            and tuple(node.attrs["layout"]) == _LAYOUT
            and _constant(module, arguments.get(advance, advance)) is False)


def _can_reuse_slot_mapping(module, root, state):
    if _publishes_current_slot(module, state):
        return True
    for function in module.functions:
        if function.name == module.entry or root.id not in function.outputs or state not in function.parameters:
            continue
        layer, advance = root.inputs[2:]
        if layer not in function.parameters or advance not in function.parameters:
            continue
        state_index, layer_index, advance_index = map(function.parameters.index, (state, layer, advance))
        callers = [node for node in module.nodes
                   if node.op == "builtin.call" and node.attrs["callee"] == function.name]
        if not callers:
            continue
        for caller in callers:
            if _constant(module, caller.inputs[advance_index]) is False:
                continue
            layer_id = _constant(module, caller.inputs[layer_index])
            if layer_id == 0:
                continue
            if not isinstance(layer_id, int) or not _publishes_current_slot(module, caller.inputs[state_index]):
                break
        else:
            return True
    return False


def _rewrite(match, module):
    root, key_update, key_rope = (match[name] for name in ("value_update", "key_update", "key_rope"))
    no_advance = match["no_advance"]
    if (tuple(root.attrs["layout"]) != _LAYOUT or tuple(key_update.attrs["layout"]) != _LAYOUT
            or no_advance.op not in {"builtin.scalar_const", "tir.scalar_const"}
            or no_advance.attrs["value"] is not False):
        return root
    removed = {key_update.id, key_rope.id}
    combine = _trace_field(match["key"], 1, module, removed)
    if (combine is None or combine.op not in {"ftt.packed_qkv_parallel_linear_combine", "distributed.boxing"}
            or _trace_field(match["value"], 2, module, removed) != combine):
        return root
    removed.add(combine.id)
    users = _users(module)
    for query in module.nodes:
        if query.op != _ROPE or query.inputs[1:] != key_rope.inputs[1:] or query.attrs != key_rope.attrs:
            continue
        query_input = module.node_map[query.inputs[0]]
        query_region = set()
        if _trace_field(query_input, 0, module, query_region) == combine:
            break
    else:
        return root
    removed.update(query_region)
    if any(set(users[value]) - removed - {root.id, query.id} for value in removed):
        return root
    positions = {node.id: pos for pos, node in enumerate(module.nodes)}
    anchor = positions[root.id]
    if any(not node.effect.is_pure for node in module.nodes[positions[key_update.id] + 1:anchor]):
        return root
    if any(positions.get(user, len(positions)) <= anchor for user in users[query.id]):
        return root
    inputs = tuple(module.node_map[value] for value in (
        combine.inputs[0], *key_rope.inputs[1:], key_update.inputs[1], root.inputs[2], root.inputs[3],
    ))
    if any(positions[value.id] >= anchor for value in inputs):
        return root
    attrs = {
        "materialized_qkv_type": combine.type,
        "logical_qkv_type": TupleType((query_input.type, match["key"].type, match["value"].type)),
        "rotary_dim": key_rope.attrs.get("rotary_dim"),
        "reuse_slot_mapping": _can_reuse_slot_mapping(module, root, key_update.inputs[1]),
    }
    try:
        prepared = PackedQKVCacheFront.prepare(inputs, attrs)
    except (IRSchemaError, TypeError, ValueError):
        return root
    if prepared.result_type != TupleType((query.type, root.type)):
        return root
    identifier = root.id + ".packed_qkv_cache_front"
    while identifier in module.node_map:
        identifier += "_"
    front = Node(identifier, PackedQKVCacheFront.op_name, tuple(value.id for value in inputs),
                 prepared.result_type, prepared.effect, prepared.attrs, root.metadata)
    state = replace(root, op="builtin.get_item", inputs=(identifier,), effect=PURE, attrs={"index": 1})
    rotated = replace(query, op="builtin.get_item", inputs=(identifier,), attrs={"index": 0})
    if positions[query.id] < anchor:
        removed.add(query.id)
        return RewriteResult(state, (front, rotated), removed_ids=tuple(sorted(removed)))
    return RewriteResult(state, (front,), extra_replacements=(rotated,), removed_ids=tuple(sorted(removed)))
