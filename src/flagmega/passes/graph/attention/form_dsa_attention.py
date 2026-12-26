# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Fuse decoder query normalization and attention gating through private edges."""

from collections import Counter
from dataclasses import replace

from flagmega.ir import DType, IRModule, logical_type, verify_module
from flagmega.ir.ops.nn.attention.rms_norm_rope import scalar_tensor
from flagmega.ir.ops.nn.norm.norm_common import scalar_dtype
from flagmega.ir.ops.tensors.slice import Slice
from flagmega.ir.schemas.states.paged_attention import paged_attention_state_config_from_type
from flagmega.ir.types.dim_expr import is_bounded_rows
from flagmega.rules.neutral.helpers.utility import make_node

_ATTENTION = "nn.dsa_paged_attention"
_GATED = "nn.dsa_paged_attention_gated"


def _rms_chain(source, nodes, uses):
    if uses[source.id] != 1:
        return None
    if source.op == "nn.rms_norm":
        return source.inputs, source.attrs, {source.id}
    if (source.op != "nn.norm_apply" or source.attrs["use_mean"] or source.attrs["axis"] != -1
            or source.attrs.get("round_before_scale") or source.attrs.get("input_dtype")):
        return None
    value, stats_id, scale, bias = source.inputs
    stats = nodes[stats_id]
    if (stats.op != "nn.norm_stats" or stats.inputs != (value,) or stats.attrs["use_mean"]
            or stats.attrs["axis"] != -1 or uses[stats_id] != 1
            or stats.attrs.get("reduction_order", "unspecified") != "unspecified"
            or stats.attrs.get("compute_profile", "default") != "default"):
        return None
    return (value, scale, bias), {"epsilon": source.attrs["epsilon"]}, {source.id, stats_id}


def _head_window(value, nodes, uses, *, private_uses=1):
    """Trace an isolated last-feature slice or a slice/reshape of an interleaved projection."""
    if uses[value.id] != private_uses:
        return value, None, set()
    sliced = nodes[value.inputs[0]] if value.op == "tensors.reshape" else value
    if sliced.op != "tensors.slice" or (sliced.id != value.id and uses[sliced.id] != 1):
        return value, None, set()
    parent = nodes[sliced.inputs[0]]
    shape = logical_type(parent.type).shape
    out = logical_type(value.type).shape
    if (len(shape) not in (3, 4) or len(out) != 3 or not is_bounded_rows(out[0])
            or not all(dim.is_fixed for dim in (*shape[1:], *out[1:]))
            or shape[:2] != out[:2] or getattr(logical_type(parent.type).dtype, "lanes", ())):
        return value, None, set()
    ranges = Slice.ranges(logical_type(parent.type), sliced.attrs)
    if len(ranges) != 1:
        return value, None, set()
    axis, window = ranges[0]
    if window.step != 1:
        return value, None, set()
    if len(shape) == 3 and axis == 2 and len(window) == out[-1].fixed_value:
        stride = 1
    elif len(shape) == 4 and axis == 2 and len(window) * shape[-1].fixed_value == out[-1].fixed_value:
        stride = shape[-1].fixed_value
    else:
        return value, None, set()
    return parent, (window.start * stride, len(window) * stride), {sliced.id, value.id}


def _query_fusion(query, nodes, uses, *, extended, batched):
    packed = query.op == "tensors.pack" and query.attrs.get("axis") == -1 and uses[query.id] == 1
    rotary_output = nodes[query.inputs[0]] if packed else query
    cast = (extended and rotary_output.op == "tensors.cast" and uses[rotary_output.id] == 1
            and scalar_tensor(rotary_output.type).dtype in (DType.BFLOAT16, DType.FLOAT16))
    rope = nodes[rotary_output.inputs[0]] if cast else rotary_output
    if rope.op != "nn.rope" or uses[rope.id] != 1:
        return None
    chain = _rms_chain(nodes[rope.inputs[0]], nodes, uses)
    if chain is None:
        return None
    (value, weight, *bias), attrs, removed = chain
    source = nodes[value]
    logical = scalar_tensor(source.type)
    if (logical.dtype != DType.FLOAT32 or logical.rank != 3
            or not is_bounded_rows(logical.shape[0], max_rows=None if batched else 1)
            or not batched and not logical.shape[0].is_fixed
            or not all(dim.is_fixed for dim in logical.shape[1:])):
        return None
    extent = logical.shape[-1]
    if any(scalar_tensor(nodes[arg].type).shape != (extent,) for arg in (weight, *bias)):
        return None
    private_uses = sum(nodes[item].inputs.count(value) for item in removed)
    source, window, dead_view = (_head_window(source, nodes, uses, private_uses=private_uses)
                                 if extended else (source, None, set()))
    fused = make_node("nn.rms_norm_rope", query.id,
                      [source, nodes[weight], *(nodes[arg] for arg in rope.inputs[1:]),
                       *(nodes[arg] for arg in bias)],
                      {**attrs, "rotary_dim": rope.attrs.get("rotary_dim"),
                       "output_lanes": getattr(logical_type(query.type).dtype, "lanes", ()),
                       "output_dtype": scalar_tensor(query.type).dtype.value if extended else None,
                       "rope_input_dtype": scalar_tensor(rope.type).dtype.value if cast else None,
                       "value_window": window},
                      query.metadata)
    if fused.type != query.type:
        return None
    return fused, removed | dead_view | ({rope.id, rotary_output.id} - {query.id})


def _decode_attention(node, nodes):
    if node.op != _ATTENTION or tuple(node.attrs["layout"]) != ("seq", "head", "dim"):
        return False
    query = scalar_tensor(nodes[node.inputs[0]].type)
    # Whole-head decode binds one query row. Batched QSA uses its own
    # prefix-top-k attention schedule with a different cache contract.
    return query.shape[0].value == 1 and query.dtype == DType.FLOAT32


def _cache_slots(update, nodes, uses):
    slots = nodes[update.inputs[0]]
    pack = slots.op == "tensors.pack" and slots.attrs.get("axis") == -1
    if uses[slots.id] != 1 or tuple(update.attrs["layout"]) != ("seq", "head", "dim"):
        return None
    cast = nodes[slots.inputs[0]] if pack else slots
    cache_dtype = paged_attention_state_config_from_type(nodes[update.inputs[1]].type).cache_dtype
    if (cast.op != "tensors.cast" or uses[cast.id] != 1
            or cache_dtype not in (DType.BFLOAT16, DType.FLOAT16)
            or scalar_tensor(cast.type).dtype != cache_dtype):
        return None
    value = nodes[cast.inputs[0]]
    if scalar_tensor(value.type).dtype != DType.FLOAT32:
        return None
    return value, {slots.id, cast.id}


def form_dsa_attention_blocks(module: IRModule, *, extended=False, batched_query=False) -> IRModule:
    nodes = dict(module.node_map)
    order = {node.id: index for index, node in enumerate(module.nodes)}
    uses = Counter(value for node in module.nodes for value in node.inputs)
    uses.update(value for function in module.functions for value in (*function.parameters, *function.outputs))
    removed, rewritten = set(), set()

    _find_dsa_scaled_score_users(module, nodes, extended, batched_query, uses, rewritten, removed)

    for output in module.nodes:
        if (output.op != "math.mul"
                and (output.op != "math.vectorized_binary" or output.attrs.get("binary_op") != "mul")):
            continue
        for a, b in (output.inputs, output.inputs[::-1]):
            candidate, sigmoid = nodes[a], nodes[b]
            if (sigmoid.op != "math.sigmoid" and
                    (sigmoid.op != "math.vectorized_unary" or sigmoid.attrs.get("unary_op") != "sigmoid")):
                continue
            unpack = candidate.op == "tensors.unpack" and candidate.attrs.get("axis") == -1
            attention = nodes[candidate.inputs[0]] if unpack else candidate
            if (uses[sigmoid.id] != 1 or uses[candidate.id] != 1 or uses[attention.id] != 1
                    or not _decode_attention(attention, nodes)):
                continue
            # The fused op reads the cache at the multiplication's position.
            # Keep the original read when crossing any observable effect.
            intervening = module.nodes[order[attention.id] + 1:order[output.id]]
            if any(not other.effect.is_pure for other in intervening):
                continue
            gate = nodes[sigmoid.inputs[0]]
            if gate.type != output.type or scalar_tensor(gate.type).shape != scalar_tensor(attention.type).shape:
                continue
            if scalar_dtype(logical_type(gate.type).dtype) != DType.FLOAT32:
                continue
            attrs = dict(attention.attrs)
            if extended:
                if (attrs.get("probability_rounding", "normalized") != "normalized"
                        or attrs.get("index_traversal", "slots") != "slots"):
                    continue
                gate, window, dead = _head_window(gate, nodes, uses)
                attrs["gate_window"] = window
                attrs["prefix_topk"] = nodes[attention.inputs[1]].op == "nn.qsa_indexer"
                removed.update(dead)
            nodes[output.id] = make_node(_GATED, output.id,
                                         [*(nodes[arg] for arg in attention.inputs), gate],
                                         attrs, output.metadata)
            rewritten.add(output.id)
            removed.update((attention.id, candidate.id, sigmoid.id))
            break

    _extend_dsa_attention_matches(extended, module, nodes, removed, rewritten, uses)

    if not rewritten:
        return module
    invalid = {point.id for point in module.selection_points if point.owner in removed | rewritten}
    return verify_module(replace(
        module, nodes=tuple(nodes[node.id] for node in module.nodes if node.id not in removed),
        selection_points=tuple(point for point in module.selection_points if point.id not in invalid),
        selections=tuple(value for value in module.selections if value.point_id not in invalid),
    ))


def _find_dsa_scaled_score_users(module, nodes, extended, batched_query, uses, rewritten, removed):
    for consumer in module.nodes:
        standard = _decode_attention(consumer, nodes)
        batched = batched_query and consumer.op in (_ATTENTION, _GATED)
        indexer = extended and consumer.op == "nn.qsa_indexer"
        update = extended and consumer.op == "nn.update_paged_attention_kv_cache"
        if not (standard or batched or indexer or update):
            continue
        query = nodes[consumer.inputs[0]]
        fusion = _query_fusion(query, nodes, uses, extended=extended, batched=batched)
        if fusion is not None:
            fused, dead = fusion
            nodes[fused.id] = fused
            rewritten.add(fused.id)
            removed.update(dead)
        elif update and (absorbed := _cache_slots(consumer, nodes, uses)) is not None:
            value, dead = absorbed
            nodes[consumer.id] = replace(consumer, inputs=(value.id, *consumer.inputs[1:]))
            rewritten.add(consumer.id)
            removed.update(dead)


def _extend_dsa_attention_matches(extended, module, nodes, removed, rewritten, uses):
    if extended:
        for attention in module.nodes:
            if (_decode_attention(attention, nodes) and attention.id not in removed
                    and nodes[attention.inputs[1]].op == "nn.qsa_indexer"):
                nodes[attention.id] = replace(attention, attrs={**attention.attrs, "prefix_topk": True})
                rewritten.add(attention.id)
        for indexer in module.nodes:
            if indexer.op != "nn.qsa_indexer":
                continue
            consumers = [node for node in nodes.values()
                         if node.id not in removed and indexer.id in node.inputs]
            if (uses[indexer.id] == len(consumers)
                    and consumers and all(node.op in (_ATTENTION, _GATED)
                    and node.inputs[1] == indexer.id
                    and node.attrs.get("probability_rounding", "normalized") == "normalized"
                    and node.attrs.get("index_traversal", "slots") == "slots" for node in consumers)):
                nodes[indexer.id] = replace(indexer, attrs={**indexer.attrs, "selection_order": "index"})
                rewritten.add(indexer.id)
