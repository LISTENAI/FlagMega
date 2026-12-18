# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Fuse static BF16 tensor blocks while preserving their rounding boundaries."""

from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import replace
from heapq import heapify, heappop, heappush

from flagmega.ir import DType, TensorLayout, TensorType, verify_module
from flagmega.ir.fusion.op_fusion import has_ops
from flagmega.ir.ops.tensors.slice import Slice
from flagmega.ir.schemas.execution_mesh import effective_execution_mesh
from flagmega.rules.neutral.helpers.utility import make_node


def _matches(node, op):
    return node.op == op and node.effect.is_pure and not has_ops(node.attrs)


def _shape(node):
    value = node.type
    if (isinstance(value, TensorType) and value.dtype == DType.BFLOAT16 and value.layout == TensorLayout()
            and all(dim.is_fixed and dim.fixed_value > 0 for dim in value.shape)):
        return tuple(dim.fixed_value for dim in value.shape)
    return ()


def _commuted(node, nodes):
    lhs, rhs = (nodes[value] for value in node.inputs)
    return ((lhs, rhs), (rhs, lhs))


def _broadcast_row(node, shape, nodes):
    if _matches(node, "tensors.broadcast_to") and _shape(node) == shape:
        source = nodes[node.inputs[0]]
        if _shape(source) in ((shape[-1],), (1, shape[-1])):
            return source
    return None


def _scaled_norm(node, nodes, uses):
    shape = _shape(node)
    if not _matches(node, "math.mul") or len(shape) < 2:
        return None
    for norm, broadcast in _commuted(node, nodes):
        if (not _matches(norm, "nn.row_normalize") or len(norm.inputs) != 1
                or norm.attrs["mode"] != "layer" or norm.attrs.get("apply_silu") or uses[norm.id] != 1):
            continue
        scale = _broadcast_row(broadcast, shape, nodes)
        if scale is not None:
            # A unity offset is commonly materialized before broadcasting an
            # adaptive normalization scale. Round it to BF16 inside the kernel.
            if _matches(scale, "math.add"):
                for value, offset in _commuted(scale, nodes):
                    if _matches(offset, "builtin.splat_const") and offset.attrs["value"] == 1:
                        return norm, value, 1., (norm, broadcast, scale, offset)
            return norm, scale, 0., (norm, broadcast)
    return None


def _gated_add(node, nodes, uses):
    shape = _shape(node)
    if not _matches(node, "math.add") or len(shape) != 2:
        return None
    for residual, product in _commuted(node, nodes):
        if not _matches(product, "math.mul") or uses[product.id] != 1:
            continue
        for update, broadcast in _commuted(product, nodes):
            gate = _broadcast_row(broadcast, shape, nodes)
            if gate is not None:
                return (residual, update, gate), (product, broadcast)
    return None


def _swiglu(node, nodes, uses):
    shape = _shape(node)
    if not _matches(node, "math.mul") or len(shape) != 2:
        return None
    rows, width = shape
    for activated, up in _commuted(node, nodes):
        if (not _matches(activated, "math.silu") or uses[activated.id] != 1
                or activated.attrs.get("math_mode", "fast") != "fast"):
            continue
        gate = nodes[activated.inputs[0]]
        # Exact complementary slices can be replaced with strided loads from
        # their common source. Otherwise preserve the two tensor operands.
        if (_matches(gate, "tensors.slice") and _matches(up, "tensors.slice")
                and gate.inputs == up.inputs and uses[gate.id] == uses[up.id] == 1):
            source = nodes[gate.inputs[0]]
            if (_shape(source) == (rows, 2 * width)
                    and Slice.ranges(source.type, gate.attrs) == ((1, range(width)),)
                    and Slice.ranges(source.type, up.attrs) == ((1, range(width, 2 * width)),)):
                return (source,), (activated, gate, up)
        return (gate, up), (activated,)
    return None


def _normalized_rotary(node, nodes, uses):
    if not _matches(node, "nn.rotary_pairs") or len(_shape(node)) != 3:
        return None
    norm = nodes[node.inputs[0]]
    if (_matches(norm, "nn.row_normalize") and len(norm.inputs) == 2
            and norm.attrs["mode"] == "rms" and not norm.attrs.get("apply_silu") and uses[norm.id] == 1):
        return norm
    return None


def _depends_on(inputs, outputs, nodes):
    pending = [value.id for value in inputs]
    seen = set()
    while pending:
        value = pending.pop()
        if value in outputs:
            return True
        if value not in seen:
            seen.add(value)
            pending.extend(nodes[value].inputs)
    return False


def _ordered_live_nodes(ordered, possibly_dead, exports):
    """Stable Kahn order, followed by DCE of the matched pure intermediates."""
    users = defaultdict(list)
    remaining = Counter()
    for index, node in enumerate(ordered):
        remaining[index] = len(node.inputs)
        for value in node.inputs:
            users[value].append(index)
    ready = [index for index, count in remaining.items() if count == 0]
    heapify(ready)
    sorted_nodes = []
    while ready:
        index = heappop(ready)
        node = ordered[index]
        sorted_nodes.append(node)
        for user in users[node.id]:
            remaining[user] -= 1
            if remaining[user] == 0:
                heappush(ready, user)
    if len(sorted_nodes) != len(ordered):
        raise ValueError("Static tensor fusion introduced an IR cycle.")

    uses = Counter(exports)
    uses.update(value for node in sorted_nodes for value in node.inputs)
    live = []
    for node in reversed(sorted_nodes):
        if node.id in possibly_dead and not uses[node.id] and node.effect.is_pure:
            uses.subtract(node.inputs)
        else:
            live.append(node)
    return tuple(reversed(live))


def fuse_static_tensor_blocks(module):
    """Form static row, rotary, and gated blocks from pure high-level calls."""
    if module.dialect != "high_level":
        return module
    exports = [value for function in module.functions for value in (*function.parameters, *function.outputs)]
    selection_owners = {point.owner for point in module.selection_points}
    uses = Counter([*exports, *selection_owners])
    uses.update(value for node in module.nodes for value in node.inputs)
    nodes = dict(module.node_map)
    positions = {node.id: index for index, node in enumerate(module.nodes)}
    effects = [index for index, node in enumerate(module.nodes) if not node.effect.is_pure]
    inserted = {}
    possibly_dead = set()

    def form(family, output, inputs, dead, attrs=None):
        if output.id in selection_owners:
            return
        fused = make_node("nn." + family, output.id, inputs, attrs or {}, output.metadata)
        if fused.type == output.type:
            nodes[output.id] = fused
            possibly_dead.update(node.id for node in dead)

    form_pair = _static_tensor_pair_builder(selection_owners, nodes, positions, effects, inserted, possibly_dead)

    for original in module.nodes:
        node = nodes[original.id]
        if _matches(node, "math.silu") and node.attrs.get("math_mode", "fast") == "fast":
            projection = nodes[node.inputs[0]]
            if (_matches(projection, "nn.dense_projection") and not projection.attrs.get("apply_silu")
                    and uses[projection.id] == 1 and _shape(projection)
                    and effective_execution_mesh(module, projection) == effective_execution_mesh(module, node)):
                form("dense_projection", node, tuple(nodes[value] for value in projection.inputs),
                     (projection,), {**projection.attrs, "apply_silu": True})
        swiglu = _swiglu(node, nodes, uses)
        if swiglu is not None:
            form("strided_swiglu", node, *swiglu)
        scaled = _scaled_norm(node, nodes, uses)
        if scaled is not None:
            norm, scale, offset, dead_norm = scaled
            residual = nodes[norm.inputs[0]]
            gated = _gated_add(residual, nodes, uses) if uses[residual.id] >= 2 else None
            attrs = {"epsilon": norm.attrs["epsilon"], "scale_offset": offset}
            if gated is not None:
                args, dead = gated
                form_pair("gated_residual_norm_scale", residual, node, (*args, scale), (*dead, *dead_norm), attrs)
            if nodes[node.id] is node:
                form("row_norm_scale", node, (residual, scale), dead_norm, attrs)

    _fuse_static_unary_pairs(module, nodes, uses, form, form_pair)

    if not possibly_dead:
        return module
    ordered = []
    for node in module.nodes:
        if node.id in inserted:
            ordered.append(inserted[node.id])
        ordered.append(nodes[node.id])
    return verify_module(
        replace(module, nodes=_ordered_live_nodes(ordered, possibly_dead, [*exports, *selection_owners]))
    )


def _static_tensor_pair_builder(selection_owners, nodes, positions, effects, inserted, possibly_dead):
    def form_pair(family, first, second, inputs, dead, attrs):
        replaced = {first.id, second.id}
        if (len(replaced) != 2 or replaced & selection_owners
                or first.metadata.get("execution_mesh") != second.metadata.get("execution_mesh")
                or _depends_on(inputs, replaced, nodes)):
            return
        anchor = min((first.id, second.id), key=positions.__getitem__)
        # Moving a producer past an effect is unnecessary for these patterns.
        next_effect = bisect_left(effects, positions[anchor])
        if next_effect < len(effects) and effects[next_effect] < max(positions[node.id] for node in inputs):
            return

        fused_id = anchor + "_fused"
        while fused_id in nodes:
            fused_id += "_"
        fused = make_node("nn." + family, fused_id, inputs, attrs, nodes[anchor].metadata)
        if fused.type.fields != (first.type, second.type):
            return
        nodes[fused_id] = fused
        inserted[anchor] = fused
        for index, output in enumerate((first, second)):
            nodes[output.id] = make_node("builtin.get_item", output.id, (fused,), {"index": index}, output.metadata)
        possibly_dead.update(node.id for node in dead)
    return form_pair


def _fuse_static_unary_pairs(module, nodes, uses, form, form_pair):
    for original in module.nodes:
        node = nodes[original.id]
        gated = _gated_add(node, nodes, uses)
        if gated is not None:
            form("gated_residual_add", node, *gated)
        if not _matches(node, "nn.sequence_attention") or len(node.inputs) < 3:
            continue
        query, key = (nodes[value] for value in node.inputs[:2])
        if _matches(key, "tensors.concat") and len(key.inputs) == 2 and key.attrs["axis"] in (0, -3):
            key = nodes[key.inputs[1]]
        q_norm = _normalized_rotary(query, nodes, uses)
        k_norm = _normalized_rotary(key, nodes, uses)
        if (q_norm is None or k_norm is None or q_norm.attrs != k_norm.attrs
                or query.attrs != key.attrs or query.inputs[1] != key.inputs[1]):
            continue
        q, wq = (nodes[value] for value in q_norm.inputs)
        k, wk = (nodes[value] for value in k_norm.inputs)
        attrs = {name: q_norm.attrs[name] for name in ("epsilon", "round_before_weight", "weight_offset")}
        form_pair("qk_rms_norm_rope", query, key, (q, k, wq, wk, nodes[query.inputs[1]]), (q_norm, k_norm),
                  {**attrs, **query.attrs})
