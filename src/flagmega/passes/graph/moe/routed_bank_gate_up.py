# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Replace complete sets of unrolled IQ4_XS gate and up projections."""

from collections import defaultdict
from dataclasses import replace

from flagmega.ir import DType, IRModule, Node, TensorType
from flagmega.ir.ops.nn.moe.routed_bank_gate_up import RoutedBankGateUp
from flagmega.ir.ops.tensors.slice import Slice
from flagmega.passes.functions.graph import function_nodes
from flagmega.rules.rewriter import DataflowRewriter


def _unary(node, op, nodes):
    return nodes[node.inputs[0]] if node.op == op and len(node.inputs) == 1 else None


def _projection(node, nodes):
    if (node.op != "math.block_scaled_matmul" or len(node.inputs) != 3
            or node.attrs.get("weight_encoding") != "IQ4_XS"
            or node.attrs.get("activation_quantization") != "ggml_q8_1_fp32"
            or node.attrs.get("output_data_type") != "float32"
            or any(node.attrs.get(key) for key in ("pre_ops", "post_ops", "output_lanes", "weight_dequant_dtype"))):
        return None
    value, matrix, _ = map(nodes.__getitem__, node.inputs)
    selection = _unary(matrix, "tensors.reshape", nodes)
    if (selection is None or selection.op != "nn.embedding" or len(selection.inputs) != 2
            or selection.attrs.get("padding_idx") is not None or selection.attrs.get("weight_encoding")):
        return None
    index, flat = map(nodes.__getitem__, selection.inputs)
    bank = _unary(flat, "tensors.reshape", nodes)
    if (bank is None or not isinstance(bank.type, TensorType) or bank.type.rank != 3 or not all(d.is_fixed for d in bank.type.shape)
            or matrix.type.shape != bank.type.shape[1:]):
        return None
    return value, index, bank


def _route(node, nodes):
    gate = _unary(nodes[node.inputs[0]], "math.silu", nodes)
    if gate is None or gate.id == node.inputs[1]:
        return None
    left, right = _projection(gate, nodes), _projection(nodes[node.inputs[1]], nodes)
    if left is None or right is None or left[:2] != right[:2]:
        return None
    value, index, gate_bank = left
    up_bank = right[2]
    if (not isinstance(value.type, TensorType) or value.type.dtype != DType.FLOAT32
            or not value.type.shape[0].is_fixed or value.type.shape[0].fixed_value != 1 or gate_bank.type != up_bank.type
            or gate_bank.type.shape[1].fixed_value % 8):
        return None
    part = _unary(index, "tensors.reshape", nodes)
    if part is None or part.op != "tensors.slice":
        return None
    ids = nodes[part.inputs[0]]
    if (not isinstance(ids.type, TensorType) or ids.type.rank != 2
            or ids.type.dtype not in {DType.INT32, DType.INT64}
            or not all(dim.is_fixed for dim in ids.type.shape) or ids.type.shape[0].fixed_value != 1):
        return None
    ranges = Slice.ranges(ids.type, part.attrs)
    if len(ranges) != 1 or ranges[0][0] != 1 or len(ranges[0][1]) != 1 or ranges[0][1].step != 1:
        return None
    return (value.id, ids.id, gate_bank.id, up_bank.id), ranges[0][1][0]


def _call(definition, id, operands, attrs, metadata):
    call = definition.prepare(operands, attrs)
    return Node(id, definition.op_name, tuple(node.id for node in call.inputs),
                call.result_type, effect=call.effect, attrs=call.attrs, metadata=metadata)


def fuse_routed_bank_gate_up(module: IRModule) -> IRModule:
    """Fuse only complete route groups with the same activation, IDs and banks."""
    nodes = module.node_map
    insertions = {}
    replacements = {}
    for function in module.functions:
        groups = defaultdict(list)
        for node in function_nodes(module, function):
            if node.op == "math.mul" and (match := _route(node, nodes)) is not None:
                operands, route = match
                groups[operands].append((node, route))
        for operand_ids, group in groups.items():
            if any(node.id in replacements for node, _ in group):
                continue
            operands = tuple(nodes[value] for value in operand_ids)
            count = operands[1].type.shape[1].fixed_value
            if count > operands[2].type.shape[0].fixed_value or sorted(route for _, route in group) != list(range(count)):
                continue
            first = group[0][0]
            fused = _call(RoutedBankGateUp, f"{first.id}.routed_bank_gate_up", operands, {},
                          {"execution_mesh": "*", "kernel_program_kind": "ordinary"})
            insertions[first.id] = fused
            for node, route in group:
                replacement = _call(Slice, node.id, (fused,), {"starts": (route,), "ends": (route + 1,)},
                                    node.metadata)
                replacements[node.id] = replacement
    if not replacements:
        return module
    updated = []
    for node in module.nodes:
        if node.id in insertions:
            updated.append(insertions[node.id])
        updated.append(replacements.get(node.id, node))
    return DataflowRewriter(()).rewrite(replace(module, nodes=tuple(updated)))
