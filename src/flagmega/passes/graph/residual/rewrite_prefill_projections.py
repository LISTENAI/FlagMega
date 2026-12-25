# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Narrow symbolic prefill Q6_K attention projections to BF16 intermediates."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace

from flagmega.ir import DimVar, DType, TensorType, TupleType, verify_module
from flagmega.ir.fusion.op_fusion import has_ops
from flagmega.ir.schemas.states.gdn import is_ragged_gdn_type
from flagmega.ir.schemas.states.speculative_verify import is_transactional_verify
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
    query_norms = set()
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
                if user.op == "nn.rms_norm_rope":
                    query_norms.add(user.id)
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
    query_norm = gated.inputs[0]
    return {"qkv_proj": qkv_proj, "views": {v.id for v in views}, "gated": gated, "g_flat": g_flat,
            "o_proj": o_proj, "query_norm": query_norm if query_norm in query_norms
            and query_norm not in returns and uses[query_norm] == [gated] else None}


def narrow_prefill_attention_projections(module, *, narrow_query_norm=False):
    """Narrow GDN qkvz and QSA qkv_index intermediates to BF16 in symbolic prefill."""
    if is_transactional_verify(module.metadata):
        return module
    nodes = module.node_map
    uses = defaultdict(list)
    for node in module.nodes:
        for operand in set(node.inputs):
            uses[operand].append(node)
    returns = {value for fn in module.functions for value in fn.outputs}

    bf16_proj_ids = set()
    f32_out_proj_ids = set()
    retype_ids = set()
    query_norm_ids = set()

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
            if narrow_query_norm and qsa["query_norm"]:
                query_norm_ids.add(qsa["query_norm"])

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
        elif node.id in query_norm_ids:
            updated = make_node(node.op, node.id, inputs, {**node.attrs, "output_dtype": "bfloat16"}, node.metadata)
        elif node.id in f32_out_proj_ids:
            updated = make_node(
                node.op, node.id, inputs,
                {**node.attrs, "output_data_type": "float32"}, node.metadata,
            )
        elif (node.id in retype_ids and node.op == "nn.gdn_recurrent_core"
              and node.attrs.get("preprojected_gates") and not is_ragged_gdn_type(inputs[0].type)):
            # The recurrent core consumes the projected gates directly.
            # Use a gate as the shape witness so the original activation can die.
            projected_beta = inputs[4]
            updated = make_node(node.op, node.id, (*inputs[:3], projected_beta, *inputs[4:]), node.attrs, node.metadata)
        elif node.id in retype_ids:
            updated = make_node(node.op, node.id, inputs, node.attrs, node.metadata)
        else:
            updated = node
        rebuilt[node.id] = updated
        new_nodes.append(updated)
    return verify_module(replace(module, nodes=tuple(new_nodes)))


def narrow_prefill_mixed(module):
    """Use one BF16 HC mixed value across prefill projections and reusable calls."""
    if is_transactional_verify(module.metadata):
        return module
    nodes = module.node_map
    calls = defaultdict(list)
    types = {node.id: node.type for node in module.nodes}
    collapses = {}
    outputs = set(module.function_map[module.entry].outputs)
    exposed = outputs | {
        nodes[value].inputs[0] for value in outputs
        if nodes[value].op in {"builtin.get_item", "tensors.get_item"} and nodes[value].attrs["index"] == 0
    }
    for node in module.nodes:
        if node.op == "builtin.call":
            calls[node.attrs["callee"]].append(node)
        if node.op != "nn.hc8_up_collapse" or node.id in exposed:
            continue
        value_type = node.type.fields[0] if isinstance(node.type, TupleType) else node.type
        rows = value_type.shape[0]
        if rows.is_fixed or rows.maximum is None or rows.maximum < 256 or value_type.dtype != DType.FLOAT32:
            continue
        attrs = {**node.attrs, "output_dtype": "bfloat16"}
        collapses[node.id] = make_node(node.op, node.id, tuple(nodes[i] for i in node.inputs), attrs, node.metadata)
        types[node.id] = collapses[node.id].type
    if not collapses:
        return module

    _propagate_mixed_types(module, calls, types)
    return _retype_mixed_consumers(module, collapses, types)


def _mixed_delta_storage_parameters(module):
    """Preserve FP32 inputs that can donate storage to a standalone MLP delta."""
    nodes = module.node_map
    parameters = set()
    for function in module.functions:
        if len(function.outputs) != 1:
            continue
        output = nodes[function.outputs[0]]
        if output.op != "nn.gated_residual_inject" or nodes[output.inputs[0]].op != "builtin.none":
            continue
        parameters.update(param for param in function.parameters if nodes[param].type == output.type)
    return parameters


def _propagate_mixed_types(module, calls, types):
    nodes = module.node_map
    storage_donors = _mixed_delta_storage_parameters(module)
    # Cross a reusable parameter only if every caller supplies the same type.
    # Iterate to closure because a changed result may feed another local call.
    changed = True
    while changed:
        changed = False
        for function in module.functions:
            callers = calls[function.name]
            if not callers:
                continue
            for i, param in enumerate(function.parameters):
                if param in storage_donors:
                    continue
                incoming = types[callers[0].inputs[i]]
                if incoming != types[param] and all(types[call.inputs[i]] == incoming for call in callers):
                    types[param] = incoming
                    changed = True
            outputs = tuple(types[value] for value in function.outputs)
            returned = outputs[0] if len(outputs) == 1 else TupleType(outputs)
            for call in callers:
                if types[call.id] != returned:
                    types[call.id] = returned
                    changed = True
        for node in module.nodes:
            if node.op not in {"builtin.get_item", "tensors.get_item", "tensors.reshape"}:
                continue
            source = node.inputs[0]
            if types[source] == nodes[source].type:
                continue
            source = replace(nodes[source], type=types[source])
            inferred = make_node(node.op, node.id, (source,), node.attrs, node.metadata)
            if inferred.type != types[node.id]:
                types[node.id] = inferred.type
                changed = True


def _retype_mixed_consumers(module, collapses, types):
    nodes = module.node_map
    accepts_mixed = {
        "nn.fp32_router_logits": 0,
        "nn.routed_experts_nvfp4_grouped": 6,
        "math.block_scaled_matmul": 0,
    }
    updated = {}
    casts = {}
    occupied = set(nodes)
    result = []

    def restore(value, expected):
        key = (value.id, expected)
        if key not in casts:
            name = f"{value.id}.mixed_fp32"
            while name in occupied:
                name += "_"
            occupied.add(name)
            casts[key] = make_node("tensors.cast", name, (value,), {"dtype": expected.dtype.value}, {})
            result.append(casts[key])
        return casts[key]

    for node in module.nodes:
        args = [updated[value] for value in node.inputs]
        expected = [nodes[value].type for value in node.inputs]
        attrs = node.attrs
        if node.op == "builtin.call":
            expected = [types[param] for param in module.function_map[node.attrs["callee"]].parameters]
        elif node.id in collapses:
            attrs = collapses[node.id].attrs
        elif node.op in {"builtin.get_item", "tensors.get_item", "tensors.reshape", "tensors.cast"}:
            expected = [arg.type for arg in args]
        elif node.op in accepts_mixed and not (
            node.op == "math.block_scaled_matmul"
            and (node.attrs.get("int8_plane_screen") or has_ops(node.attrs)
                 or node.attrs.get("paired_swiglu") and node.attrs.get("weight_encoding") != "Q6_K")
        ):
            i = accepts_mixed[node.op]
            # The importer requests FP32 accumulation through a cast. The
            # projection already accumulates in FP32 with BF16 operands.
            original = nodes[node.inputs[i]]
            if original.op == "tensors.cast":
                source = updated[original.inputs[0]]
                if source.type != nodes[source.id].type and source.type.dtype == DType.BFLOAT16:
                    args[i] = source
            if args[i].type.dtype == DType.BFLOAT16 and args[i].type != expected[i]:
                expected[i] = args[i].type
                if node.op == "math.block_scaled_matmul":
                    attrs = {**attrs, "output_data_type": node.type.dtype.value}
        args = tuple(
            arg if arg.type == dtype else restore(arg, dtype) for arg, dtype in zip(args, expected, strict=True)
        )
        if attrs != node.attrs:
            node = make_node(node.op, node.id, args, attrs, node.metadata)
        else:
            node = replace(node, inputs=tuple(arg.id for arg in args), type=types[node.id])
        updated[node.id] = node
        result.append(node)

    return verify_module(replace(module, nodes=tuple(result)))
