# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Form the checked SM120 decode attention region before vectorization."""

from collections import Counter
from dataclasses import replace

from flagmega.errors import IRSchemaError
from flagmega.ir.schemas.states.paged_attention import paged_attention_state_config_from_type
from flagmega.ir.types.distributed_inference import tensor_of
from flagmega.rules.neutral.helpers.utility import make_node

_LAYOUT = ("seq", "head", "dim")


def fuse_sm120_gqa_decode(module):
    nodes = module.node_map
    users = Counter(source for node in module.nodes for source in node.inputs)
    users.update(value for function in module.functions for value in (*function.parameters, *function.outputs))
    positions = {node.id: i for i, node in enumerate(module.nodes)}
    replacements, removed = {}, set()

    _match_sm120_gqa_producers(module, nodes, positions, users, replacements, removed)

    if not replacements:
        return module
    return replace(module, nodes=tuple(new for node in module.nodes if node.id not in removed
                                       for new in replacements.get(node.id, (node,))))


def _match_sm120_gqa_producers(module, nodes, positions, users, replacements, removed):
    for gated in module.nodes:
        if gated.op != "math.mul":
            continue
        unpack, sigmoid = (nodes[x] for x in gated.inputs)
        if (unpack.op, sigmoid.op) != ("tensors.unpack", "math.sigmoid"):
            continue
        attn = nodes[unpack.inputs[0]]
        if attn.op != "nn.paged_attention" or attn.attrs["layout"] != _LAYOUT:
            continue
        rounding = attn.attrs.get("probability_rounding", "normalized")
        if rounding not in {"normalized", "none"}:
            continue
        q_pack, v_update, layer = (nodes[x] for x in attn.inputs)
        if not _cache_update(v_update, "value", layer):
            continue
        v_pack, k_update, _, advance = (nodes[x] for x in v_update.inputs)
        if not _cache_update(k_update, "key", layer):
            continue
        k_pack, state, _, no_advance = (nodes[x] for x in k_update.inputs)
        if no_advance.op != "builtin.scalar_const" or no_advance.attrs["value"] is not False:
            continue
        packs = (q_pack, k_pack, v_pack)
        if any(node.op != "tensors.pack" or node.attrs["lanes"] != (8,) for node in packs):
            continue
        if any(not node.effect.is_pure for node in module.nodes[positions[k_update.id] + 1:positions[gated.id]]
               if node.id not in {v_update.id, attn.id}):
            continue
        q_rope, k_rope, value = (nodes[pack.inputs[0]] for pack in packs)
        q_norm, k_norm = (_rms_rope_inputs(node, nodes) for node in (q_rope, k_rope))
        if q_norm is None or k_norm is None or q_rope.inputs[1:] != k_rope.inputs[1:]:
            continue
        query, q_weight = q_norm
        key, k_weight = k_norm
        cosine, sine = (nodes[x] for x in q_rope.inputs[1:])
        gate = nodes[sigmoid.inputs[0]]
        dead = (unpack, sigmoid, attn, k_update, *packs, q_rope, k_rope,
                nodes[q_rope.inputs[0]], nodes[k_rope.inputs[0]])
        if any(users[node.id] != 1 for node in dead):
            continue
        match = _verify_sm120_gqa_geometry(state, query, cosine, rounding, q_rope, k_rope, attn)
        if match is None:
            continue
        default_scale = match
        try:
            fused = make_node("nn.gqa_decode_attn", gated.id + ".gqa",
                              (query, gate, key, value, q_weight, k_weight, cosine, sine, state, layer, advance),
                              {"scale": None if attn.attrs["scale"] == default_scale else attn.attrs["scale"]},
                              gated.metadata)
        except IRSchemaError:
            continue
        if fused.type.fields[0] != gated.type:
            continue
        # This replaces the existing cache epoch. Keep the state SSA name and
        # insert the launch where both writes' inputs are already available.
        replacements[v_update.id] = (
            fused, make_node("builtin.get_item", v_update.id, (fused,), {"index": 1}, v_update.metadata))
        replacements[gated.id] = (make_node("builtin.get_item", gated.id, (fused,), {"index": 0}, gated.metadata),)
        removed.update(node.id for node in dead)
        for rope in (q_rope, k_rope):
            norm = nodes[rope.inputs[0]]
            stats = nodes[norm.inputs[1]]
            if users[stats.id] == 1:
                removed.add(stats.id)


def _verify_sm120_gqa_geometry(state, query, cosine, rounding, q_rope, k_rope, attn):
    config = paged_attention_state_config_from_type(state.type)
    shape = tensor_of(query.type).shape
    if len(shape) != 3 or not all(dim.is_fixed for dim in shape):
        return
    _, query_heads, head_dim = (dim.fixed_value for dim in shape)
    rotary_shape = tensor_of(cosine.type).shape
    if len(rotary_shape) != 3 or not rotary_shape[-1].is_fixed:
        return
    rotary_dim = rotary_shape[-1].fixed_value
    # The fused kernels accumulate with FP32 probabilities. Preserve the
    # BF16 rounding contract outside the legacy opted-in geometry.
    geometry = (query_heads, config.num_kv_heads, head_dim, rotary_dim, config.block_size)
    if rounding != "none" and geometry != (24, 4, 256, 64, 256):
        return
    default_scale = head_dim ** -0.5 if head_dim else 0.0
    if (config.lanes != 8 or config.block_size % 16
            or q_rope.attrs["rotary_dim"] != k_rope.attrs["rotary_dim"]
            or q_rope.attrs["rotary_dim"] != rotary_dim
            or abs(attn.attrs["scale"] - default_scale) >= 1e-6
            or attn.attrs["hidden_size"] != query_heads * head_dim):
        return
    return default_scale


def _cache_update(node, kind, layer):
    return (node.op == "nn.update_paged_attention_kv_cache" and node.attrs["layout"] == _LAYOUT
            and node.attrs["cache_kind"] == kind and node.inputs[2] == layer.id)


def _rms_rope_inputs(node, nodes):
    if node.op != "nn.rope" or not isinstance(node.attrs.get("rotary_dim"), int):
        return None
    norm = nodes[node.inputs[0]]
    if norm.op != "nn.norm_apply" or norm.attrs != {
        "axis": -1, "epsilon": 9.999999974752427e-07, "use_mean": False,
        "round_before_scale": False, "output_dtype": "bfloat16",
    }:
        return None
    value, stats, weight, bias = (nodes[x] for x in norm.inputs)
    if (stats.op != "nn.norm_stats" or stats.inputs != (value.id,) or stats.attrs.get("axis") != -1
            or stats.attrs.get("use_mean") is not False
            or bias.op != "builtin.splat_const" or bias.attrs["value"] != 0.0):
        return None
    return value, weight
