# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Fuse the one-to-six-token GDN state update with its sole Q8_1 preparation."""

from collections import defaultdict
from dataclasses import replace

from flagmega.errors import IRSchemaError
from flagmega.ir.ops.core import get_definition
from flagmega.ir.types.distributed_inference import tensor_of

CONV_ATTRS = get_definition("nn.gdn_fused_q8").convolution_attributes
RECURRENT_ATTRS = get_definition("nn.gdn_fused_q8").recurrent_attributes
GDN_ROWS = get_definition("nn.gdn_fused_q8").supported_rows
GdnFusedQ8 = get_definition("nn.gdn_fused_q8")
geometry_from_types = get_definition("nn.gdn_fused_q8").geometry_from_types
native_geometry_supported = get_definition("nn.gdn_fused_q8").native_geometry_supported
from flagmega.rules.neutral.helpers.utility import make_node


def _item(node, index):
    return node.op == "builtin.get_item" and node.attrs.get("index") == index


def fuse_sm120_gdn_q8(module):
    nodes = module.node_map
    users = defaultdict(list)
    for node in module.nodes:
        for source in node.inputs:
            users[source].append(node)
    for function in module.functions:
        for value in (*function.parameters, *function.outputs):
            users[value].append(None)
    positions = {node.id: i for i, node in enumerate(module.nodes)}
    replacements, removed = {}, set()
    defaults = GdnFusedQ8.normalize_attrs({})

    _match_gdn_q8_producers(module, nodes, users, positions, defaults, replacements, removed)

    if not replacements:
        return module
    return replace(module, nodes=tuple(replacements.get(node.id, node)
                                       for node in module.nodes if node.id not in removed))


def _match_gdn_q8_producers(module, nodes, users, positions, defaults, replacements, removed):
    for q8 in module.nodes:
        if q8.op != "math.q8_1_prepare" or q8.attrs["source_dtype"] != "bfloat16":
            continue
        gated = nodes[q8.inputs[0]]
        if not _item(gated, 0) or users[gated.id] != [q8]:
            continue
        recurrent = nodes[gated.inputs[0]]
        if (recurrent.op != "nn.gdn_recurrent_core" or not _compatible_recurrent(recurrent.attrs)
                or recurrent.attrs.get("round_normalized_qk", False)):
            continue
        other = [user for user in users[recurrent.id] if user != gated]
        if other and (len(other) != 1 or other[0] is None or not _item(other[0], 1)):
            continue
        rec_state_in, convolved, *operands = (nodes[source] for source in recurrent.inputs)
        if not _item(convolved, 0) or users[convolved.id] != [recurrent]:
            continue
        conv = nodes[convolved.inputs[0]]
        if conv.op != "nn.gdn_convolution":
            continue
        qkv, state, weight, *state_out = (nodes[source] for source in conv.inputs)
        shape = tensor_of(qkv.type).shape
        if not shape[0].is_fixed or shape[0].fixed_value not in GDN_ROWS:
            continue
        dead = {conv.id, convolved.id, recurrent.id, gated.id}
        if state_out:
            if operands[-1:] != state_out or rec_state_in != state or users[conv.id] != [convolved]:
                continue
            operands = operands[:-1]
        else:
            if (len(operands) != 7 or not _item(rec_state_in, 1) or rec_state_in.inputs != convolved.inputs
                    or users[rec_state_in.id] != [recurrent] or len(users[conv.id]) != 2):
                continue
            dead.add(rec_state_in.id)
        if any(not node.effect.is_pure for node in module.nodes[positions[conv.id] + 1:positions[q8.id]]
               if node.id not in dead):
            continue
        attrs = {name: conv.attrs.get(name, defaults[name]) for name in CONV_ATTRS}
        attrs.update((name, recurrent.attrs.get(name, "grouped" if name == "value_head_order" else defaults[name]))
                     for name in RECURRENT_ATTRS)
        try:
            geometry = geometry_from_types(state.type, qkv.type, operands[0].type, operands[1].type)
            if (not native_geometry_supported(geometry) or q8.attrs["logical_k"] != geometry.value_width
                    or conv.attrs["conv_kernel_size"] != geometry.conv_kernel_size
                    or any(recurrent.attrs.get(name) != value for name, value in (
                        ("num_key_heads", geometry.num_key_heads), ("num_value_heads", geometry.num_value_heads),
                        ("key_head_dim", geometry.key_dim), ("value_head_dim", geometry.value_dim),
                    ))):
                continue
            fused = make_node("nn.gdn_fused_q8", recurrent.id + ".fused_q8",
                              (state, qkv, weight, *operands, *state_out), attrs, recurrent.metadata)
        except IRSchemaError:
            continue
        if fused.type.fields[0] != q8.type:
            continue
        replacements[recurrent.id] = fused
        replacements[q8.id] = make_node("builtin.get_item", q8.id, (fused,), {"index": 0}, q8.metadata)
        if other:
            rec_state, = other
            replacements[rec_state.id] = make_node("builtin.get_item", rec_state.id, (fused,),
                                                   {"index": 1}, rec_state.metadata)
        removed.update(dead - {recurrent.id})


def _compatible_recurrent(attrs):
    required = {"b_weight_encoding": "IQ4_XS", "a_weight_encoding": "IQ4_XS"}
    defaults = {"phase_plan": None, "packed_projection_q8_1": False,
                "gate_math_mode": "accurate", "norm_math_mode": "fast"}
    return (all(attrs.get(key) == value for key, value in required.items())
            and all(attrs.get(key, value) == value for key, value in defaults.items()))
