# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Form grouped stream pre-mixing from its FP32 dataflow."""

from collections import defaultdict
from dataclasses import replace
from math import prod

from flagmega.ir import DType, TensorType, TupleType, verify_module
from flagmega.ir.ops.tensors.slice import Slice
from flagmega.rules.neutral._utility import make_node


def _shape(node):
    if isinstance(node.type, TensorType) and all(dim.is_fixed for dim in node.type.shape):
        return tuple(dim.fixed_value for dim in node.type.shape)
    return ()


def _f32(node):
    return isinstance(node.type, TensorType) and node.type.dtype == DType.FLOAT32


def _constant(node):
    if node.op in {"builtin.scalar_const", "builtin.splat_const"}:
        return node.attrs.get("value")
    return None


def _with_constant(node, nodes, op):
    if node.op == op:
        lhs, rhs = (nodes[value] for value in node.inputs)
        for source, coefficient in ((lhs, rhs), (rhs, lhs)):
            value = _constant(coefficient)
            if type(value) in (float, int):
                return source, value
    return None


def _without_f32_cast(node, nodes):
    if node.op == "tensors.cast" and _f32(node):
        source = nodes[node.inputs[0]]
        if _f32(source):
            return source
    return node


def _slice_range(node, nodes):
    if node.op != "tensors.slice":
        return None
    source = nodes[node.inputs[0]]
    if len(_shape(source)) != 2:
        return None
    ranges = Slice.ranges(source.type, node.attrs)
    if len(ranges) == 1 and ranges[0][0] == 1 and ranges[0][1].step == 1:
        return ranges[0][1]
    return None


def _normalization(flat, grouped, nodes):
    if flat.op != "tensors.reshape" or not _f32(flat):
        return None
    product = _without_f32_cast(nodes[flat.inputs[0]], nodes)
    if product.id != grouped.id or product.op != "math.mul":
        return None
    norm, affine = (nodes[value] for value in product.inputs)
    if affine.op == "nn.norm_apply":
        norm, affine = affine, norm
    if norm.op != "nn.norm_apply" or not _f32(norm):
        return None
    view, stats, scale, bias = (nodes[value] for value in norm.inputs)
    if (view.op != "tensors.reshape" or not _f32(view) or len(_shape(view)) != 3
            or stats.op != "nn.norm_stats" or stats.inputs != (view.id,)
            or any(op.attrs["axis"] not in (-1, 2) or op.attrs["use_mean"] for op in (norm, stats))
            or norm.attrs.get("input_dtype", "float32") != "float32"
            or norm.attrs.get("round_before_scale", False)
            or norm.attrs.get("compute_profile", "default") != "default"
            or any(key not in ("axis", "use_mean") for key in stats.attrs)
            or _constant(scale) != 1.0 or _constant(bias) != 0.0):
        return None
    tokens, count, width = _shape(view)
    streams = nodes[view.inputs[0]]
    if not _f32(streams) or _shape(streams) != (tokens, count * width) or _shape(flat) != _shape(streams):
        return None
    bias_pair = _with_constant(affine, nodes, "math.add")
    weight, bias = bias_pair if bias_pair else (affine, 0.0)
    if weight.op == "tensors.cast" and _f32(weight):
        weight = nodes[weight.inputs[0]]
    if _shape(weight) != _shape(view):
        return None
    if weight.op == "tensors.reshape":
        weight = nodes[weight.inputs[0]]
    if (not _shape(weight) or prod(_shape(weight)) != tokens * count * width
            or weight.type.dtype not in (DType.FLOAT32, DType.BFLOAT16)):
        return None
    return streams, weight, count, norm.attrs["epsilon"], bias


def _match_collapse(anchor, nodes):
    if not _f32(anchor):
        return None
    scaled = _with_constant(_without_f32_cast(anchor, nodes), nodes, "math.mul")
    if not scaled:
        return None
    reduction, stream_scale = scaled
    if (reduction.op != "math.reduce_sum" or reduction.attrs["axes"] not in ((1,), (-2,))
            or reduction.attrs["keep_dims"]):
        return None
    product = _without_f32_cast(nodes[reduction.inputs[0]], nodes)
    if product.op != "math.mul" or not _f32(product):
        return None
    norm, gate = (nodes[value] for value in product.inputs)
    for norm, gate in ((norm, gate), (gate, norm)):
        if gate.op != "tensors.reshape":
            continue
        sigmoid = nodes[gate.inputs[0]]
        if sigmoid.op != "math.sigmoid":
            continue
        up = nodes[sigmoid.inputs[0]]
        if up.op != "math.block_scaled_matmul" or not _f32(up):
            continue
        silu = nodes[up.inputs[0]]
        if silu.op != "math.silu" or not _f32(silu):
            continue
        scaled_down = _with_constant(nodes[silu.inputs[0]], nodes, "math.mul")
        if not scaled_down:
            continue
        start, down_scale = scaled_down
        down = nodes[start.inputs[0]] if start.op == "tensors.slice" else start
        if down.op != "math.block_scaled_matmul" or not _f32(down):
            continue
        if len(_shape(down)) != 2 or len(_shape(silu)) != 2:
            continue
        up_rank, rank = _shape(silu)[1], _shape(down)[1]
        if start is not down and _slice_range(start, nodes) != range(up_rank):
            continue
        flat = nodes[down.inputs[0]]
        normalization = _normalization(flat, _without_f32_cast(norm, nodes), nodes)
        if normalization is None or _shape(flat) != _shape(up) or _shape(norm) != _shape(gate):
            continue
        return flat, down, silu, up, up_rank, rank, down_scale, stream_scale, normalization
    return None


def _injection_outputs(down, up_rank, rank, nodes, uses, returns):
    """Check every consumer of each trailing slice before replacing its output."""
    outputs = []
    for tail in uses[down.id]:
        if _slice_range(tail, nodes) != range(up_rank, rank):
            continue
        if tail.id in returns or not uses[tail.id]:
            return ()
        for scaled in uses[tail.id]:
            if (_with_constant(scaled, nodes, "math.mul") != (tail, 0.25)
                    or scaled.id in returns or not uses[scaled.id]):
                return ()
            for sigmoid in uses[scaled.id]:
                if sigmoid.op != "math.sigmoid" or sigmoid.id in returns or not uses[sigmoid.id]:
                    return ()
                for output in uses[sigmoid.id]:
                    if _with_constant(output, nodes, "math.mul") != (sigmoid, 2.0):
                        return ()
                    outputs.append(output)
    return outputs


def form_hc_pre(module):
    if module.stage not in {
        "decomposed", "dense_routing_formed", "iq4_q8_prepared", "hyper_inject_formed",
        "dsa_attention_formed", "interleaved_projection_formed", "dense_linear_formed",
        "routed_expert_banks_fused",
    }:
        return module
    nodes = module.node_map
    uses = defaultdict(list)
    positions = {node.id: i for i, node in enumerate(module.nodes)}
    for node in module.nodes:
        for operand in set(node.inputs):
            uses[operand].append(node)
    parameters = {value for fn in module.functions for value in fn.parameters}
    returns = {value for fn in module.functions for value in fn.outputs}
    replacements, insert_after, updated_from = {}, defaultdict(list), {}
    possibly_dead = set()
    claimed = set(nodes)

    def fresh(base):
        name = base
        index = 1
        while name in claimed:
            name = f"{base}.{index}"
            index += 1
        claimed.add(name)
        return name

    def item(value, index, name, metadata):
        return make_node("builtin.get_item", name, (value,), {"index": index}, metadata)

    for anchor in reversed(module.nodes):
        if anchor.id in replacements:
            continue
        match = _match_collapse(anchor, nodes)
        if match is None:
            continue
        flat, down, silu, up, up_rank, rank, down_scale, stream_scale, normalization = match
        if flat.id in replacements or silu.id in replacements:
            continue
        streams, weight, count, epsilon, bias = normalization
        residual = streams.op == "math.add" and all(nodes[i].type == streams.type for i in streams.inputs)
        attrs = {"hc_count": count, "epsilon": epsilon, "weight_bias": bias}
        if residual:
            operands = tuple(nodes[value] for value in streams.inputs)
            norm = make_node("nn.hc_pre_norm", fresh(flat.id + ".norm"), (*operands, weight), attrs, flat.metadata)
            updated = item(norm, 0, fresh(streams.id + ".updated"), streams.metadata)
            actual_flat = item(norm, 1, flat.id, flat.metadata)
            updated_from[streams.id] = (positions[flat.id], updated.id)
            replacements[flat.id] = (norm, updated, actual_flat)
        else:
            none = make_node("builtin.none", fresh(flat.id + ".none"), (), {}, {})
            actual_flat = make_node("nn.hc_pre_norm", flat.id, (streams, none, weight), attrs, flat.metadata)
            replacements[flat.id] = (none, actual_flat)

        gate_id = fresh(silu.id + ".gate") if rank > up_rank else silu.id
        gate = make_node("nn.hc_pre_down_gate", gate_id, (down,), {
            "up_rank": up_rank, "down_scale": down_scale,
        }, silu.metadata)
        insert_after[down.id].append(gate)
        replacements[silu.id] = ()
        if isinstance(gate.type, TupleType):
            insert_after[down.id].append(item(gate, 0, silu.id, silu.metadata))
            for output in _injection_outputs(down, up_rank, rank, nodes, uses, returns):
                insert_after[down.id].append(item(gate, 1, output.id, output.metadata))
                replacements[output.id] = ()
        replacements[anchor.id] = (make_node("nn.hc_pre_collapse", anchor.id, (actual_flat, up), {
            "hc_count": count, "stream_scale": stream_scale,
        }, anchor.metadata),)

    if not replacements:
        return module
    pending = [value for name in replacements for value in nodes[name].inputs]
    while pending:
        value = pending.pop()
        if value not in possibly_dead and nodes[value].effect.is_pure:
            possibly_dead.add(value)
            pending.extend(nodes[value].inputs)

    rewritten = []
    for i, node in enumerate(module.nodes):
        for current in (*replacements.get(node.id, (node,)), *insert_after[node.id]):
            inputs = tuple(updated_from[value][1] if value in updated_from and updated_from[value][0] < i
                           else value for value in current.inputs)
            rewritten.append(current if current.inputs == inputs else replace(current, inputs=inputs))
    functions = tuple(replace(fn, outputs=tuple(updated_from[value][1] if value in updated_from else value
                                                for value in fn.outputs)) for fn in module.functions)
    live = parameters | {value for fn in functions for value in fn.outputs}
    new_ids = set(replacements) | {n.id for ns in insert_after.values() for n in ns}
    result = []
    for node in reversed(rewritten):
        if node.id in live or node.id in new_ids or node.id not in possibly_dead:
            result.append(node)
            live.update(node.inputs)
    return verify_module(replace(module, nodes=tuple(reversed(result)), functions=functions))
