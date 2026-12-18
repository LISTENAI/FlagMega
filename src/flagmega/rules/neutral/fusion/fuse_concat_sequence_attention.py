# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Fold token-major prefix concatenations into sequence attention's ABI."""

from collections import Counter

from flagmega.ir import get_definition
from flagmega.rules import RewriteResult, RewriteRule


def fuse_concat_sequence_attention_rule():
    def rewrite(node, module):
        if node.op != "nn.sequence_attention" or node.attrs.get("causal", False) or len(node.inputs) != 3:
            return node
        key_cat = module.node_map[node.inputs[1]]
        value_cat = module.node_map[node.inputs[2]]
        if (key_cat.op != "tensors.concat" or value_cat.op != "tensors.concat"
                or key_cat.attrs.get("axis") != 0 or value_cat.attrs.get("axis") != 0
                or len(key_cat.inputs) != 2 or len(value_cat.inputs) != 2):
            return node
        users = Counter(value for item in module.nodes for value in item.inputs)
        users.update(value for function in module.functions for value in function.outputs)
        if users[key_cat.id] != 1 or users[value_cat.id] != 1:
            return node
        pk, ik = (module.node_map[item] for item in key_cat.inputs)
        pv, iv = (module.node_map[item] for item in value_cat.inputs)
        if pk.type != pv.type or ik.type != iv.type:
            return node
        definition = get_definition(node.op)
        try:
            prepared = definition.prepare((module.node_map[node.inputs[0]], ik, iv, pk, pv), node.attrs)
        except Exception:
            return node
        replacement = node.__class__(node.id, node.op,
                                     (node.inputs[0], ik.id, iv.id, pk.id, pv.id),
                                     prepared.result_type, prepared.effect, prepared.attrs,
                                     {**node.metadata, "formed_by": "FuseConcatSequenceAttention"})
        return RewriteResult(replacement, removed_ids=(key_cat.id, value_cat.id))

    return RewriteRule("FuseConcatSequenceAttention", lambda node, _: node.op == "nn.sequence_attention", rewrite)


__all__ = ["fuse_concat_sequence_attention_rule"]
