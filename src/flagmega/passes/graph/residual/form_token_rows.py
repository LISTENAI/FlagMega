# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Join the small per-token steps between a prefill chunk's projections, so each row is read once."""

from collections import defaultdict
from dataclasses import replace

from flagmega.ir import DType, TensorType, logical_type, verify_module
from flagmega.ir.core.graph_walk import function_nodes
from flagmega.ir.fusion.op_fusion import has_ops
from flagmega.ir.ops.nn.residual.token_rows import GATE_DOT_TOKENS
from flagmega.rules.neutral.helpers.utility import make_node

_MIN_TOKENS = 16


def _shape(value):
    value = value if isinstance(value, TensorType) else logical_type(value.type)
    if not isinstance(value, TensorType) or not all(dim.is_fixed for dim in value.shape):
        return ()
    return tuple(dim.fixed_value for dim in value.shape)


def _fp16_projection(node):
    return node.op == "math.block_scaled_matmul" and node.attrs.get("activation_quantization") == "fp16_operands"


def _is_private(node, op, uses, returns):
    return node.op == op and len(uses[node.id]) == 1 and node.id not in returns and not has_ops(node.attrs)


def _match_interleaved_half(node, index, nodes, uses):
    """The projection whose interleaved heads ``node`` takes half ``index`` of, and the nodes between."""
    if node.op != "tensors.reshape" or nodes[node.inputs[0]].op != "tensors.slice":
        return None
    part = nodes[node.inputs[0]]
    split, attrs = nodes[part.inputs[0]], part.attrs
    expected_slice = ((2,), (index,), (index + 1,))
    if (split.op != "tensors.reshape" or not _fp16_projection(nodes[split.inputs[0]]) or len(_shape(split)) != 4
            or _shape(split)[2] != 2 or _shape(split)[0] < _MIN_TOKENS
            or (tuple(attrs["axes"]), tuple(attrs["starts"]), tuple(attrs["ends"])) != expected_slice
            or len(uses[part.id]) != 1):
        return None
    tokens, heads, _, width = _shape(split)
    return (nodes[split.inputs[0]], part, split) if _shape(node) == (tokens, heads, width) else None


def _match_query_rows(pack, nodes, uses, returns):
    if pack.op != "tensors.pack" or pack.attrs["axis"] not in (-1, 2) or len(pack.attrs["lanes"]) != 1:
        return None
    rope = nodes[pack.inputs[0]]
    if (
        not _is_private(rope, "nn.rope", uses, returns)
        or not _is_private(nodes[rope.inputs[0]], "nn.norm_apply", uses, returns)
    ):
        return None
    apply = nodes[rope.inputs[0]]
    value, stats, scale, bias = (nodes[name] for name in apply.inputs)
    found = _match_interleaved_half(value, 0, nodes, uses)
    if found is None:
        return None
    tokens, heads, width = _shape(value)
    cosine, sine = nodes[rope.inputs[1]], nodes[rope.inputs[2]]
    if (not _is_private(stats, "nn.norm_stats", uses, returns) or stats.attrs["use_mean"]
            or stats.attrs.get("axis") not in (-1, 2) or apply.attrs.get("axis") not in (-1, 2)
            or apply.attrs.get("use_mean")
            or apply.attrs.get("input_dtype", "float32") != "float32"
            or apply.attrs.get("math_mode", "fast") != "fast"
            or apply.attrs.get("compute_profile", "default") != "default"
            or nodes[stats.inputs[0]] is not value
            or uses[value.id] != {apply.id, stats.id} or apply.attrs.get("round_before_scale")
            or apply.attrs["output_dtype"] != "float32" or bias.op != "builtin.splat_const"
            or bias.attrs["value"] != 0.0
            or rope.attrs["rotary_dim"] != 64 or heads % 8 != 0 or width != 256
            or _shape(scale) != (width,) or _shape(cosine) != (tokens, 1, 64) or _shape(sine) != (tokens, 1, 64)
            or any(logical_type(n.type).dtype != DType.FLOAT32 for n in (found[0], scale, cosine, sine))):
        return None
    return make_node("nn.query_norm_rope_rows", pack.id, (found[0], scale, cosine, sine), {
        "heads": heads, "lanes": pack.attrs["lanes"][0], "epsilon": apply.attrs["epsilon"],
        "rotary_dim": rope.attrs["rotary_dim"]}, pack.metadata)


def _match_gated_rows(cast, nodes, uses, returns):
    if (cast.op != "tensors.cast" or logical_type(cast.type).dtype != DType.FLOAT16 or has_ops(cast.attrs)
            or not all(_fp16_projection(nodes[name]) for name in uses[cast.id])):
        return None
    flat = nodes[cast.inputs[0]]
    if (
        not _is_private(flat, "tensors.reshape", uses, returns)
        or not _is_private(nodes[flat.inputs[0]], "math.mul", uses, returns)
    ):
        return None
    attention, gate = (nodes[name] for name in nodes[flat.inputs[0]].inputs)
    if (
        not _is_private(attention, "tensors.unpack", uses, returns)
        or not _is_private(gate, "math.sigmoid", uses, returns)
    ):
        return None
    found = _match_interleaved_half(nodes[gate.inputs[0]], 1, nodes, uses)
    if found is None or len(uses[gate.inputs[0]]) != 1 or nodes[attention.inputs[0]].op != "nn.dsa_paged_attention":
        return None
    _, heads, width = _shape(nodes[gate.inputs[0]])
    if heads % 8 != 0 or width != 256:
        return None
    return make_node("nn.gated_attention_rows", cast.id, (nodes[attention.inputs[0]], found[0]), {}, cast.metadata)


def _match_gate_dot_rows(gate, nodes, uses, returns):
    if (
        gate.op != "math.sigmoid"
        or not _is_private(nodes[gate.inputs[0]], "math.reduce_sum", uses, returns)
        or has_ops(gate.attrs)
    ):
        return None
    total = nodes[gate.inputs[0]]
    if (tuple(total.attrs["axes"]) not in ((-1,), (1,)) or not total.attrs["keep_dims"]
            or not _is_private(nodes[total.inputs[0]], "math.mul", uses, returns)):
        return None
    value, spread = (nodes[name] for name in nodes[total.inputs[0]].inputs)
    if not _is_private(spread, "tensors.broadcast_to", uses, returns) or len(spread.inputs) != 1:
        return None
    has_fp16_reader = any(
        _fp16_projection(nodes[reader])
        for name in uses[value.id] if nodes[name].op == "tensors.cast"
        for reader in uses[name]
    )
    weight = nodes[spread.inputs[0]]
    v_shape = _shape(value)
    if (len(v_shape) != 2
            or v_shape[0] < _MIN_TOKENS or v_shape[0] % GATE_DOT_TOKENS or v_shape[1] % 32
            or logical_type(value.type).dtype != DType.FLOAT32
            or logical_type(weight.type).dtype != DType.FLOAT32
            or _shape(weight) not in ((1, v_shape[1]), (v_shape[1],))
            or not has_fp16_reader):
        return None
    return make_node("nn.gate_dot_rows", gate.id, (value, weight), {}, gate.metadata)


def form_token_rows(module):
    nodes = module.node_map
    uses = defaultdict(set)
    for node in module.nodes:
        for value in node.inputs:
            uses[value].add(node.id)
    returns = {value for function in module.functions for value in function.outputs}
    fused = {}
    for node in module.nodes:
        for matcher in (_match_query_rows, _match_gated_rows, _match_gate_dot_rows):
            replacement = matcher(node, nodes, uses, returns)
            if replacement is not None:
                fused[node.id] = replacement
    if not fused:
        return module
    result = replace(module, nodes=tuple(fused.get(node.id, node) for node in module.nodes))
    live = {node.id for function in result.functions for node in function_nodes(result, function)}
    return verify_module(replace(result, nodes=tuple(node for node in result.nodes if node.id in live)))
