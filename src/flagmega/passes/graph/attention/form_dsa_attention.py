# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Fuse decoder query normalization and attention gating through private edges."""

from collections import Counter
from dataclasses import replace

from flagmega.ir import DType, IRModule, logical_type, verify_module
from flagmega.ir.ops.nn.norm._norm import scalar_dtype
from flagmega.ir.ops.nn.attention.rms_norm_rope import scalar_tensor
from flagmega.rules.neutral._utility import make_node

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


def _query_fusion(attention, nodes, uses):
    query = nodes[attention.inputs[0]]
    packed = query.op == "tensors.pack" and query.attrs.get("axis") == -1 and uses[query.id] == 1
    rope = nodes[query.inputs[0]] if packed else query
    if rope.op != "nn.rope" or uses[rope.id] != 1:
        return None
    chain = _rms_chain(nodes[rope.inputs[0]], nodes, uses)
    if chain is None:
        return None
    (value, weight, *bias), attrs, removed = chain
    source = nodes[value]
    if scalar_tensor(source.type).dtype != DType.FLOAT32:
        return None
    extent = scalar_tensor(source.type).shape[-1]
    if any(scalar_tensor(nodes[arg].type).shape != (extent,) for arg in (weight, *bias)):
        return None
    fused = make_node("nn.rms_norm_rope", query.id,
                      [nodes[value], nodes[weight], *(nodes[arg] for arg in rope.inputs[1:]),
                       *(nodes[arg] for arg in bias)],
                      {**attrs, "rotary_dim": rope.attrs.get("rotary_dim"),
                       "output_lanes": getattr(logical_type(query.type).dtype, "lanes", ())},
                      query.metadata)
    if fused.type != query.type:
        return None
    return fused, removed | ({rope.id} if packed else set())


def _decode_attention(node, nodes):
    if node.op != _ATTENTION or tuple(node.attrs["layout"]) != ("seq", "head", "dim"):
        return False
    query = scalar_tensor(nodes[node.inputs[0]].type)
    return query.shape[0].value == 1 and query.dtype == DType.FLOAT32


def form_dsa_attention_blocks(module: IRModule) -> IRModule:
    nodes = dict(module.node_map)
    order = {node.id: index for index, node in enumerate(module.nodes)}
    uses = Counter(value for node in module.nodes for value in node.inputs)
    uses.update(value for function in module.functions for value in (*function.parameters, *function.outputs))
    removed, rewritten = set(), set()

    for attention in module.nodes:
        if not _decode_attention(attention, nodes):
            continue
        fusion = _query_fusion(attention, nodes, uses)
        if fusion is not None:
            fused, dead = fusion
            nodes[fused.id] = fused
            rewritten.add(fused.id)
            removed.update(dead)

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
            nodes[output.id] = make_node(_GATED, output.id,
                                         [*(nodes[arg] for arg in attention.inputs), gate],
                                         attention.attrs, output.metadata)
            rewritten.add(output.id)
            removed.update((attention.id, candidate.id, sigmoid.id))
            break

    if not rewritten:
        return module
    invalid = {point.id for point in module.selection_points if point.owner in removed | rewritten}
    return verify_module(replace(
        module, nodes=tuple(nodes[node.id] for node in module.nodes if node.id not in removed),
        selection_points=tuple(point for point in module.selection_points if point.id not in invalid),
        selections=tuple(value for value in module.selections if value.point_id not in invalid),
    ))
