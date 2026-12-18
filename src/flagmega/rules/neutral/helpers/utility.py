# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Small construction helpers for handwritten neutral rules."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from flagmega.ir.core.builder import make_node as _make_node
from flagmega.ir.core.model import IRModule, Node


def make_node(
    op: str,
    node_id: str,
    inputs: Sequence[Node],
    attrs: Mapping[str, object],
    metadata: Mapping[str, object],
) -> Node:
    """Preserve the positional calling convention for existing rules."""
    return _make_node(node_id, op, inputs, attrs=attrs, metadata=metadata)


def decomposition_metadata(source: Node, rule: str) -> dict[str, object]:
    return {
        **dict(source.metadata),
        "decomposed_from": source.id,
        "decomposition_rule": rule,
    }


__all__ = ["decomposition_metadata", "make_node"]


_SPLAT_PRESERVING_VIEWS = frozenset({
    "builtin.identity",
    "distributed.sharded_view",
    "tensors.bitcast",
    "tensors.pack",
    "tensors.reshape",
    "tensors.unpack",
})


def _users(module: IRModule) -> dict[str, tuple[str, ...]]:
    result: dict[str, list[str]] = {node.id: [] for node in module.nodes}
    for node in module.nodes:
        for input_id in node.inputs:
            result.setdefault(input_id, []).append(node.id)
    for function in module.functions:
        for output in function.outputs:
            result.setdefault(output, []).append(f"@{function.name}:return")
    return {key: tuple(value) for key, value in result.items()}


def _is_zero_splat(node: Node, module: IRModule) -> bool:
    observed: set[str] = set()
    while (node.op in _SPLAT_PRESERVING_VIEWS and len(node.inputs) == 1 and node.id not in observed):
        observed.add(node.id)
        node = module.node_map[node.inputs[0]]
    if node.op == "builtin.splat_const":
        return float(node.attrs["value"]) == 0.0
    if node.op != "builtin.const_asset":
        return False
    recipe = next(
        (value for value in module.constant_recipes if value.id == str(node.attrs["recipe"])),
        None,
    )
    if recipe is None:
        return False
    recipe_nodes = recipe.node_map
    source = recipe_nodes.get(str(node.attrs["output"]))
    observed.clear()
    while (source is not None and source.op in _SPLAT_PRESERVING_VIEWS and len(source.inputs) == 1
           and source.id not in observed):
        observed.add(source.id)
        source = recipe_nodes.get(source.inputs[0])
    return (source is not None and source.op == "builtin.splat_const" and float(source.attrs["value"]) == 0.0)
