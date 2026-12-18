# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Form the Hopper BF16 decode front end before distribution and packing."""

from collections import Counter
from dataclasses import replace

from flagmega.errors import IRSchemaError
from flagmega.rules import DataflowRewriter, RewriteResult, RewriteRule
from flagmega.rules.neutral.helpers.utility import make_node

_LAYOUT = ("seq", "head", "dim")


def _project(source, module):
    nodes = module.node_map
    norm, *weights = (nodes[name] for name in source.inputs[:4])
    if (source.attrs.get("reduction_order", "relaxed") != "relaxed"
            or source.attrs.get("native_compute_profile", "f32") != "f32"
            or any(nodes[name].op != "builtin.none" for name in source.inputs[4:])
            or any(weight.op != "tensors.permute" or tuple(weight.attrs["axes"]) != (1, 0) for weight in weights)
            or norm.attrs.get("compute_profile", "default") != "default"):
        return None
    if norm.op == "nn.rms_norm" and norm.attrs["weight_bias"] == 0:
        hidden, scale = (nodes[name] for name in norm.inputs)
        rounded = True
    elif norm.op == "nn.norm_apply" and norm.attrs["axis"] == -1 and not norm.attrs["use_mean"]:
        hidden, stats, scale, bias = (nodes[name] for name in norm.inputs)
        if (stats.op != "nn.norm_stats" or stats.inputs != (hidden.id,) or stats.attrs["axis"] != -1
                or stats.attrs["use_mean"] or stats.attrs.get("compute_profile", "default") != "default"
                or bias.op != "builtin.splat_const" or bias.attrs["value"] != 0):
            return None
        rounded = norm.attrs["round_before_scale"]
    else:
        return None
    if hidden.type != norm.type:
        return None
    try:
        fused = make_node("nn.rms_qkv_proj", source.id,
                          (hidden, scale, *(nodes[weight.inputs[0]] for weight in weights)),
                          {"epsilon": norm.attrs["epsilon"], "round_before_scale": rounded}, source.metadata)
    except IRSchemaError:
        return None
    return RewriteResult(fused) if fused.type == source.type else None


def _update_for(node, kind, layer):
    return (node.op == "nn.update_paged_attention_kv_cache" and node.attrs["layout"] == _LAYOUT
            and node.attrs["cache_kind"] == kind and node.inputs[2] == layer)


def _projection_chain(node, index, nodes, users):
    chain = []
    while node.op == "tensors.reshape" and users[node.id] == 1:
        chain.append(node)
        node = nodes[node.inputs[0]]
    if node.op != "builtin.get_item" or node.attrs["index"] != index or users[node.id] != 1:
        return None, ()
    return nodes[node.inputs[0]], (*chain, node)


def _fuse_projection(module, inputs, k_update, users, positions):
    query, key, value, cos, sin, state, layer, advance = inputs
    chains = [_projection_chain(node, i, module.node_map, users)
              for i, node in enumerate((query, key, value))]
    proj = chains[0][0]
    if (proj is None or proj.op != "nn.rms_qkv_proj" or len(proj.inputs) != 5 or users[proj.id] != 3
            or any(parent != proj for parent, _ in chains[1:])):
        return None
    start = positions[proj.id]
    if (any(positions[node.id] >= start for node in (cos, sin, state, layer))
            or any(not node.effect.is_pure for node in module.nodes[start + 1:positions[k_update.id]])):
        return None
    try:
        projection = make_node("nn.rms_qkv_proj", proj.id,
                               (*(module.node_map[name] for name in proj.inputs), cos, sin, state, layer),
                               proj.attrs, proj.metadata)
    except IRSchemaError:
        return None
    q_rot = make_node("builtin.get_item", proj.id + ".query", (projection,), {"index": 0}, {})
    state_after_kv = make_node("builtin.get_item", proj.id + ".state", (projection,), {"index": 1}, {})
    if q_rot.type != query.type:
        return None
    none = make_node("builtin.none", proj.id + ".none", (), {}, {})
    projections = (projection, q_rot, state_after_kv, none)
    dead = tuple(node for _, chain in chains for node in chain)
    return projections, (q_rot, none, none, none, none, state_after_kv, layer, advance), dead


def form_sm90_pdl_frontend(module):
    project = RewriteRule("FormRmsQkvProj", lambda node, _: node.op == "nn.qkv_parallel_linear",
                          _project, root_ops=("nn.qkv_parallel_linear",))
    module = DataflowRewriter((project,)).rewrite(module)
    nodes = module.node_map
    users = Counter(value for node in module.nodes for value in node.inputs)
    users.update(value for function in module.functions for value in function.outputs)
    positions = {node.id: index for index, node in enumerate(module.nodes)}
    replacements, removed = {}, set()
    for unpack in module.nodes:
        if unpack.op != "tensors.unpack" or unpack.attrs["axes"] != (2,):
            continue
        attention = nodes[unpack.inputs[0]]
        if (attention.op != "nn.paged_attention" or attention.attrs["layout"] != _LAYOUT
                or attention.attrs.get("compute_profile", "default") != "default"):
            continue
        q_pack, v_update, layer = (nodes[name] for name in attention.inputs)
        if not _update_for(v_update, "value", layer.id):
            continue
        v_pack, k_update, _, advance = (nodes[name] for name in v_update.inputs)
        if not _update_for(k_update, "key", layer.id):
            continue
        k_pack, state, _, no_advance = (nodes[name] for name in k_update.inputs)
        if no_advance.op != "builtin.scalar_const" or no_advance.attrs["value"] is not False:
            continue
        packs = (q_pack, k_pack, v_pack)
        if any(pack.op != "tensors.pack" or pack.attrs["lanes"] != (8,) or pack.attrs["axes"] != (2,)
               for pack in packs):
            continue
        query_rope, key_rope, value = (nodes[pack.inputs[0]] for pack in packs)
        if (query_rope.op != "nn.rope" or key_rope.op != "nn.rope"
                or query_rope.inputs[1:] != key_rope.inputs[1:]):
            continue
        query, cos, sin = (nodes[name] for name in query_rope.inputs)
        key = nodes[key_rope.inputs[0]]
        rotary = cos.type.shape[-1].value
        if (query_rope.attrs.get("rotary_dim", rotary) != rotary
                or key_rope.attrs.get("rotary_dim", rotary) != rotary):
            continue
        dead = (attention, k_update, *packs, query_rope, key_rope)
        if any(users[node.id] != 1 for node in dead):
            continue
        if any(not node.effect.is_pure for node in module.nodes[positions[k_update.id] + 1:positions[unpack.id]]
               if node.id not in {v_update.id, attention.id}):
            continue
        inputs = (query, key, value, cos, sin, state, layer, advance)
        if any(positions[node.id] >= positions[v_update.id] for node in inputs):
            continue
        projection = _fuse_projection(module, inputs, k_update, users, positions)
        if projection is not None:
            projection_nodes, inputs, projection_dead = projection
            if projection_nodes[0].id in replacements:
                continue
        try:
            fused = make_node("nn.rope_kv_cache_gqa_decode", unpack.id + ".gqa", inputs,
                              {"scale": attention.attrs["scale"]}, unpack.metadata)
        except IRSchemaError:
            continue
        if fused.type.fields != (unpack.type, v_update.type):
            continue
        if projection is not None:
            replacements[projection_nodes[0].id] = projection_nodes
            removed.update(node.id for node in projection_dead)
        replacements[v_update.id] = (
            fused, make_node("builtin.get_item", v_update.id, (fused,), {"index": 1}, v_update.metadata),
        )
        replacements[unpack.id] = (
            make_node("builtin.get_item", unpack.id, (fused,), {"index": 0}, unpack.metadata),
        )
        removed.update(node.id for node in dead)
    return replace(module, nodes=tuple(new for node in module.nodes if node.id not in removed
                                       for new in replacements.get(node.id, (node,))))
