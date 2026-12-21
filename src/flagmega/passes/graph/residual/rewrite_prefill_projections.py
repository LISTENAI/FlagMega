# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Narrow symbolic prefill Q6_K attention projections to BF16 intermediates."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace

from flagmega.ir import DimVar, DType, TensorType, verify_module
from flagmega.ir.fusion.op_fusion import has_ops
from flagmega.rules.neutral.helpers.utility import make_node

_VIEW_OPS = frozenset({"tensors.slice", "tensors.reshape", "tensors.pack"})


def _is_symbolic_q6_k_f32(node, returns):
    if (node.id in returns or node.op != "math.block_scaled_matmul"
            or node.attrs.get("weight_encoding") != "Q6_K"
            or node.attrs.get("paired_swiglu") or has_ops(node.attrs)
            or not isinstance(node.type, TensorType)
            or node.type.dtype != DType.FLOAT32 or node.type.rank != 2):
        return False
    tokens = node.type.shape[0]
    return isinstance(tokens, DimVar) and tokens.maximum is not None and tokens.maximum > 1


def _match_gdn_qkvz(qkvz, nodes, uses, returns):
    slices = uses[qkvz.id]
    if len(slices) != 2 or any(s.op != "tensors.slice" or s.id in returns for s in slices):
        return None
    conv = rec = qkv_slice = z_slice = None
    for s in slices:
        s_uses = uses[s.id]
        if len(s_uses) != 1:
            return None
        consumer = s_uses[0]
        if consumer.op == "nn.gdn_convolution" and consumer.inputs[0] == s.id and conv is None:
            conv, qkv_slice = consumer, s
        elif consumer.op == "nn.gdn_recurrent_core" and consumer.inputs[2] == s.id and rec is None:
            rec, z_slice = consumer, s
        else:
            return None
    if conv is None or rec is None or conv.id in returns or rec.id in returns:
        return None
    conv_items = [u for u in uses[conv.id] if u.op == "builtin.get_item" and u.attrs.get("index") == 0]
    if len(conv_items) != 1 or conv_items[0].id in returns or uses[conv_items[0].id] != [rec]:
        return None
    if rec.inputs[1] != conv_items[0].id:
        return None
    rec_items = [u for u in uses[rec.id] if u.op == "builtin.get_item" and u.attrs.get("index") == 0]
    if len(rec_items) != 1 or rec_items[0].id in returns or len(uses[rec_items[0].id]) != 1:
        return None
    out_proj = uses[rec_items[0].id][0]
    if (out_proj.op != "math.block_scaled_matmul" or out_proj.attrs.get("weight_encoding") != "Q6_K"
            or out_proj.inputs[0] != rec_items[0].id or has_ops(out_proj.attrs)):
        return None
    return {
        "qkvz": qkvz, "qkv_slice": qkv_slice, "z_slice": z_slice,
        "conv": conv, "convolved": conv_items[0], "rec": rec, "rec_out": rec_items[0],
        "out_proj": out_proj,
    }


def _match_qsa_qkv(qkv_proj, uses, returns):
    roots = uses[qkv_proj.id]
    if not roots or any(u.op != "tensors.slice" for u in roots):
        return None
    views = []
    seen = set()
    stack = list(roots)
    gated = None
    while stack:
        cur = stack.pop()
        if cur.id in seen:
            continue
        seen.add(cur.id)
        if cur.id in returns or cur.op not in _VIEW_OPS:
            return None
        views.append(cur)
        for user in uses[cur.id]:
            if user.op in _VIEW_OPS:
                stack.append(user)
            elif user.op in ("nn.rms_norm_rope", "nn.update_paged_attention_kv_cache") and user.inputs[0] == cur.id:
                continue
            elif user.op == "nn.dsa_paged_attention_gated" and user.inputs[4] == cur.id:
                if gated is not None and gated.id != user.id:
                    return None
                gated = user
            else:
                return None
    if gated is None or gated.id in returns:
        return None
    g_uses = uses[gated.id]
    if len(g_uses) != 1 or g_uses[0].op != "tensors.reshape" or g_uses[0].id in returns:
        return None
    g_flat = g_uses[0]
    if len(uses[g_flat.id]) != 1:
        return None
    o_proj = uses[g_flat.id][0]
    if (o_proj.op != "math.block_scaled_matmul" or o_proj.attrs.get("weight_encoding") != "Q6_K"
            or o_proj.inputs[0] != g_flat.id or has_ops(o_proj.attrs)):
        return None
    return {"qkv_proj": qkv_proj, "views": {v.id for v in views}, "gated": gated, "g_flat": g_flat, "o_proj": o_proj}


def narrow_prefill_attention_projections(module):
    """Narrow GDN qkvz and QSA qkv_index intermediates to BF16 in symbolic prefill."""
    nodes = module.node_map
    uses = defaultdict(list)
    for node in module.nodes:
        for operand in set(node.inputs):
            uses[operand].append(node)
    returns = {value for fn in module.functions for value in fn.outputs}

    bf16_proj_ids = set()
    f32_out_proj_ids = set()
    retype_ids = set()

    for node in module.nodes:
        if not _is_symbolic_q6_k_f32(node, returns):
            continue
        gdn = _match_gdn_qkvz(node, nodes, uses, returns)
        if gdn is not None:
            bf16_proj_ids.add(gdn["qkvz"].id)
            f32_out_proj_ids.add(gdn["out_proj"].id)
            retype_ids.update((
                gdn["qkv_slice"].id, gdn["z_slice"].id, gdn["conv"].id,
                gdn["convolved"].id, gdn["rec"].id, gdn["rec_out"].id,
            ))
            continue
        qsa = _match_qsa_qkv(node, uses, returns)
        if qsa is not None:
            bf16_proj_ids.add(qsa["qkv_proj"].id)
            f32_out_proj_ids.add(qsa["o_proj"].id)
            retype_ids.update(qsa["views"])
            retype_ids.update((qsa["gated"].id, qsa["g_flat"].id))

    if not bf16_proj_ids:
        return module

    rebuilt = {}
    new_nodes = []
    for node in module.nodes:
        inputs = tuple(rebuilt.get(value, nodes[value]) for value in node.inputs)
        if node.id in bf16_proj_ids:
            updated = make_node(
                node.op, node.id, inputs,
                {**node.attrs, "output_data_type": "bfloat16"}, node.metadata,
            )
        elif node.id in f32_out_proj_ids:
            updated = make_node(
                node.op, node.id, inputs,
                {**node.attrs, "output_data_type": "float32"}, node.metadata,
            )
        elif node.id in retype_ids:
            updated = make_node(node.op, node.id, inputs, node.attrs, node.metadata)
        else:
            updated = node
        rebuilt[node.id] = updated
        new_nodes.append(updated)
    return verify_module(replace(module, nodes=tuple(new_nodes)))
