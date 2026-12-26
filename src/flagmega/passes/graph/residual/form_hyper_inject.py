# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Fuse gated hyper-connection projections and stream updates."""

from collections import Counter, defaultdict
from dataclasses import replace

from flagmega.ir import DimConst, DType, TensorType, tensor_type, verify_module
from flagmega.ir.ops.tensors.slice import Slice
from flagmega.ir.types.dim_expr import is_bounded_rows
from flagmega.rules.neutral.helpers.utility import make_node

_GATE_CONSTANTS = {"builtin.const_asset", "builtin.scalar_const", "builtin.splat_const"}
_GATE_PRODUCERS = _GATE_CONSTANTS | {
    "distributed.sharded_view",
    "math.mul", "math.sigmoid",
    "math.vectorized_binary", "math.vectorized_unary", "tensors.broadcast_to",
    "tensors.bitcast", "tensors.pack", "tensors.reshape", "tensors.slice", "tensors.unpack",
}


def hoist_gated_projection_gates(module):
    projections = [node for node in module.nodes if node.op == "nn.gated_block_scaled_matmul"
                   and node.metadata.get("formed_by") == "FormHyperInject"]
    if not projections:
        return module
    by_id = module.node_map
    positions = {node.id: index for index, node in enumerate(module.nodes)}
    uses = Counter(value for fn in module.functions for value in (*fn.parameters, *fn.outputs))
    for node in module.nodes:
        uses.update(node.inputs)

    moved = set()
    insert_after = defaultdict(list)
    constant_anchors = {}
    for projection in projections:
        gate = projection.inputs[-1]
        chain, external, shared_constants = set(), set(), set()
        pending = [gate]
        while pending:
            node = by_id[pending.pop()]
            if uses[node.id] == 1 and node.effect.is_pure and node.op in _GATE_PRODUCERS:
                chain.add(node.id)
                pending.extend(node.inputs)
            elif node.op in _GATE_CONSTANTS:
                shared_constants.add(node.id)
            else:
                external.add(node.id)
        if not chain or not external:
            continue
        # Private producers stay in the projection's function. Its parameters,
        # results, and shared producers are boundaries for this move.
        anchor = max(external, key=positions.__getitem__)
        # E-graph extraction may share the constant scales across functions.
        # Their definitions have no inputs and can precede every moved use.
        for constant in shared_constants:
            if positions[anchor] < positions[constant_anchors.get(constant, constant)]:
                constant_anchors[constant] = anchor
        insert_after[anchor].extend(by_id[node_id] for node_id in sorted(chain, key=positions.__getitem__))
        moved.update(chain)

    insert_before = defaultdict(list)
    for constant in sorted(constant_anchors, key=positions.__getitem__):
        insert_before[constant_anchors[constant]].append(by_id[constant])
    moved.update(constant_anchors)
    scheduled = tuple(value for node in module.nodes if node.id not in moved
                      for value in (*insert_before.get(node.id, ()), node, *insert_after.get(node.id, ())))
    return verify_module(replace(module, nodes=scheduled))


def _plain(node, op):
    return node.op == op and node.effect.is_pure and not (node.attrs.get("pre_ops") or node.attrs.get("post_ops"))


def match_gated_segments(concat, nodes, uses):
    gates = len(concat.inputs)
    if not _plain(concat, "tensors.concat") or gates < 2 or concat.attrs["axis"] not in (-1, 1):
        return None
    value = gate = None
    chain = set()
    for index, segment in enumerate(concat.inputs):
        mul = nodes[segment]
        if not _plain(mul, "math.mul"):
            return None
        for value_id, broadcast_id in (mul.inputs, mul.inputs[::-1]):
            broadcast = nodes[broadcast_id]
            if not _plain(broadcast, "tensors.broadcast_to"):
                continue
            sliced = nodes[broadcast.inputs[0]]
            if not _plain(sliced, "tensors.slice"):
                continue
            gate_node = nodes[sliced.inputs[0]]
            value_node = nodes[value_id]
            if (not isinstance(value_node.type, TensorType) or value_node.type.dtype != DType.FLOAT32
                    or value_node.type.rank != 2 or not is_bounded_rows(value_node.type.shape[0])
                    or value_node.type != broadcast.type
                    or not isinstance(gate_node.type, TensorType) or gate_node.type.dtype != DType.FLOAT32
                    or gate_node.type.shape != (value_node.type.shape[0], DimConst(gates))
                    or Slice.ranges(gate_node.type, sliced.attrs) != ((1, range(index, index + 1)),)
                    or any(uses[node.id] != 1 for node in (mul, broadcast, sliced))):
                continue
            break
        else:
            return None
        if value is not None and (value.id != value_id or gate.id != gate_node.id):
            return None
        value, gate = value_node, gate_node
        chain.update((mul.id, broadcast.id, sliced.id))
    return value, gate, chain


def _iq4_projection(node):
    attrs = node.attrs
    return (node.op == "math.block_scaled_matmul" and attrs.get("weight_encoding") == "IQ4_XS"
            and attrs.get("weight_block_n") == 1 and attrs.get("weight_block_k") == 256
            and attrs.get("activation_quantization") == "ggml_q8_1_fp32"
            and not attrs.get("output_lanes") and attrs.get("output_data_type") in (None, "float32")
            and not attrs.get("weight_dequant_dtype"))


def form_hyper_inject(module):
    if module.stage not in {
        "decomposed", "dense_routing_formed", "iq4_q8_prepared",
        "dense_linear_formed", "routed_expert_banks_fused",
    }:
        return module
    nodes = module.node_map
    users = defaultdict(list)
    uses = Counter(output for fn in module.functions for output in (*fn.parameters, *fn.outputs))
    for node in module.nodes:
        uses.update(node.inputs)
        for source in node.inputs:
            users[source].append(node)
    replacements, removed, aliases = {}, set(), {}
    _match_hyper_inject_concats(module, removed, nodes, uses, replacements, aliases, users)

    for view in module.nodes:
        if view.op != "tensors.reshape" or view.id in removed:
            continue
        concat = nodes[view.inputs[0]]
        gates = len(concat.inputs)
        if (concat.op != "tensors.concat" or uses[concat.id] != 1 or gates < 2
                or len(set(concat.inputs)) != 1 or concat.attrs["axis"] not in (-1, 1)):
            continue
        value = nodes[concat.inputs[0]]
        if not isinstance(value.type, TensorType) or value.type.rank != 2:
            continue
        tokens, width = value.type.shape
        if not is_bounded_rows(tokens) or not width.is_fixed:
            continue
        tokens, width = tokens.value if tokens.is_fixed else tokens, width.fixed_value
        if view.type.shape != tensor_type(value.type.dtype, (tokens, gates, width)).shape:
            continue
        expanded = make_node("tensors.reshape", concat.id, (value,), {"shape": (tokens, 1, width)}, concat.metadata)
        broadcast = make_node("tensors.broadcast_to", view.id, (expanded,),
                              {"shape": (tokens, gates, width)}, view.metadata)
        removed.add(concat.id)
        replacements[view.id] = (expanded, broadcast)

    if not replacements:
        return module
    rewritten = []
    for node in module.nodes:
        if node.id in removed:
            continue
        for replacement in replacements.get(node.id, (node,)):
            inputs = tuple(aliases.get(i, i) for i in replacement.inputs)
            rewritten.append(replacement if inputs == replacement.inputs else replace(replacement, inputs=inputs))
    functions = tuple(replace(fn, outputs=tuple(aliases.get(i, i) for i in fn.outputs)) for fn in module.functions)
    formed = verify_module(replace(module, nodes=tuple(rewritten), functions=functions))
    return hoist_gated_projection_gates(formed)


def _match_hyper_inject_concats(module, removed, nodes, uses, replacements, aliases, users):
    for concat in module.nodes:
        if concat.id in removed:
            continue
        matched = match_gated_segments(concat, nodes, uses)
        if matched is None:
            continue
        value, gate, chain = matched
        metadata = {"formed_by": "FormHyperInject"}
        rows = value.type.shape[0]
        if (len(concat.inputs) == 4 and rows.is_fixed and is_bounded_rows(rows, max_rows=1)
                and _iq4_projection(value) and uses[value.id] == len(concat.inputs)):
            projection = make_node(
                "nn.gated_block_scaled_matmul", value.id, tuple(nodes[i] for i in value.inputs) + (gate,),
                value.attrs, {**value.metadata, **metadata},
            )
            # The concat position follows the gate and all projection operands.
            # A gate that depends on the projection would add another use.
            replacements[concat.id] = (projection,)
            aliases[concat.id] = value.id
            removed.update((*chain, value.id))
        elif uses[concat.id] == 1 and users[concat.id] and users[concat.id][0].op == "math.add":
            add = users[concat.id][0]
            streams = next((nodes[i] for i in add.inputs if i != concat.id), None)
            if streams is None or streams.type != concat.type:
                continue
            replacements[add.id] = (make_node(
                "nn.hyper_inject", add.id, (streams, value, gate), {}, {**add.metadata, **metadata},
            ),)
            removed.update((*chain, concat.id))
