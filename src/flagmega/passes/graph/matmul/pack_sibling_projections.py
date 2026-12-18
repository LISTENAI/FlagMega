# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Pack readonly sibling decode projections before vectorization."""

from collections import defaultdict
from dataclasses import replace

from flagmega.ir import DType, IRModule, TensorLayout, TensorType, verify_module
from flagmega.ir.core.graph_walk import function_nodes
from flagmega.ir.schemas.execution_mesh import node_execution_mesh
from flagmega.passes.functions.lift_constant_expressions import _constant_values
from flagmega.rules.neutral.helpers.utility import make_node

_VIEWS = frozenset({
    "builtin.tuple", "builtin.get_item", "tensors.reshape", "tensors.bitcast",
    "tensors.pack", "tensors.unpack", "tensors.slice", "tensors.slice_to_shape",
})
_DENSE = TensorLayout()
_ALIGNMENT_BYTES = 256


def _shape(node):
    value = node.type
    if (isinstance(value, TensorType) and value.layout == _DENSE
            and all(dim.is_fixed for dim in value.shape)):
        return tuple(dim.fixed_value for dim in value.shape)
    return ()


def _projection_key(node, nodes, constants, escapes):
    if (node.op not in {"math.matmul", "math.block_scaled_matmul"}
            or node.id in escapes or not node.effect.is_pure or node_execution_mesh(node) is not None
            or node.attrs.get("pre_ops") or node.attrs.get("post_ops")):
        return None
    source, weight, *scales = (nodes[value] for value in node.inputs)
    shape, source_shape, weight_shape = _shape(node), _shape(source), _shape(weight)
    if (len(shape) != 2 or shape[0] != 1 or len(source_shape) != 2 or source_shape[0] != 1
            or len(weight_shape) != 2 or weight_shape[0] != shape[1] or shape[1] <= 0
            or any(value not in constants for value in node.inputs[1:])
            or node.type.dtype not in {DType.BFLOAT16, DType.FLOAT32}
            or shape[1] * node.type.dtype.itemsize % _ALIGNMENT_BYTES):
        return None
    if node.op == "math.matmul":
        if (weight.type.dtype != DType.BFLOAT16 or not node.attrs["transpose_b"]
                or node.attrs["transpose_a"] or node.attrs.get("reduction_order", "relaxed") != "relaxed"):
            return None
    elif (node.attrs.get("weight_encoding") != "Q4_0" or node.attrs.get("output_lanes")
          or node.attrs["weight_block_n"] != 1
          or not _shape(scales[0]) or _shape(scales[0])[0] != shape[1]):
        return None
    return (source.id, node.op, node.type.dtype, tuple(sorted(node.attrs.items())),
            tuple((value.type.dtype, _shape(value)[1:]) for value in (weight, *scales)))


def _escaped_views(module):
    escapes = {value for function in module.functions for value in function.outputs}
    escapes.update(point.owner for point in module.selection_points)
    for node in reversed(module.nodes):
        if node.id in escapes and node.op in _VIEWS:
            escapes.update(node.inputs)
    return escapes


def pack_sibling_projections(module: IRModule) -> IRModule:
    """Combine the dense and native-quantized groups of a mixed projection fan-out."""
    constants = _constant_values(module)
    escapes = _escaped_views(module)
    nodes = module.node_map
    groups = defaultdict(list)
    seen = set()
    _get_projection_function_owners(module, seen, nodes, constants, escapes, groups)
    families = defaultdict(set)
    for (owner, key), group in groups.items():
        if len(group) >= 2:
            families[owner, key[0]].add(key[1])
    eligible = {scope for scope, operations in families.items() if len(operations) == 2}
    if not eligible:
        return module

    occupied = set(nodes)

    def claim(base):
        while base in occupied:
            base += "_"
        occupied.add(base)
        return base

    replacements = {}
    added = {}
    for (owner, key), group in groups.items():
        if len(group) < 2 or (owner, key[0]) not in eligible:
            continue
        first = group[0]
        prefix = claim(f"{first.id}.siblings")
        operands = [nodes[first.inputs[0]]]
        for slot, argument_ids in enumerate(zip(*(node.inputs[1:] for node in group), strict=True)):
            concat = make_node("tensors.concat", claim(f"{prefix}.operand{slot}"),
                               tuple(nodes[value] for value in argument_ids), {"axis": 0}, {})
            added[concat.id] = concat
            operands.append(concat)
        packed = make_node(first.op, prefix, operands, first.attrs, first.metadata)
        added[packed.id] = packed

        start = 0
        for node in group:
            stop = start + _shape(node)[1]
            replacements[node.id] = make_node(
                "tensors.slice", node.id, (packed,), {"axes": (1,), "starts": (start,), "ends": (stop,)},
                node.metadata,
            )
            start = stop

    # A later sibling's readonly operands may appear after the first
    # projection. Move only the dependencies of the new readonly concat.
    emitted = set()
    result = []

    def emit(node):
        if node.id in emitted:
            return
        for value in node.inputs:
            if value not in emitted:
                emit(added[value] if value in added else nodes[value])
        emitted.add(node.id)
        result.append(node)

    for node in module.nodes:
        emit(replacements.get(node.id, node))
    return verify_module(replace(module, nodes=tuple(result)))


def _get_projection_function_owners(module, seen, nodes, constants, escapes, groups):
    for function in module.functions:
        for node in function_nodes(module, function):
            if node.id in seen:
                continue
            seen.add(node.id)
            key = _projection_key(node, nodes, constants, escapes)
            if key is not None:
                groups[function.name, key].append(node)
