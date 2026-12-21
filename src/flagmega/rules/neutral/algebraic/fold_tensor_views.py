# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Fold tensor views made redundant by shape specialization."""

from dataclasses import replace

from flagmega.ir import logical_type
from flagmega.ir.ops.tensors.slice import Slice
from flagmega.rules import RewriteRedirect, RewriteRule


def fold_tensor_views_rule():
    operators = {"tensors.broadcast_to", "tensors.reshape", "tensors.slice"}
    # Keep value annotations such as readonly group and packed weight layout.
    removable_metadata = {"source_location", "defer_constant_materialization"}

    def matches(node, _module):
        return node.effect.is_pure

    def rewrite(node, module):
        source = module.node_map[node.inputs[0]]
        result = logical_type(node.type)
        if (node.type == source.type and node.metadata.keys() <= removable_metadata
                and (node.op != "tensors.slice" or all(
                    indices == range(result.shape[axis].fixed_value)
                    for axis, indices in Slice.ranges(result, node.attrs)
                ))):
            return RewriteRedirect(source.id)
        if (node.op == "tensors.broadcast_to" and source.op == "builtin.splat_const"
                and source.effect.is_pure and logical_type(source.type).dtype == result.dtype
                and all(dim.is_fixed for dim in result.shape) and getattr(node.type, "partial", None) is None):
            metadata = dict(node.metadata)
            metadata.pop("defer_constant_materialization", None)
            return replace(node, op=source.op, inputs=(), attrs=source.attrs, metadata=metadata)
        return node

    return RewriteRule("FoldTensorViews", matches, rewrite, root_ops=operators)
