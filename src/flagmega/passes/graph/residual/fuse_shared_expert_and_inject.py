# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Recognize native SwiGLU projections and the shared residual stream update."""

from collections import Counter
from dataclasses import replace
from math import isfinite

from flagmega.errors import IRSchemaError
from flagmega.ir import DType, TensorType, verify_module
from flagmega.ir.ops.nn.quantized.swiglu_block_scaled_matmul import PROJECTION_MODES, SwigluBlockScaledMatMul
from flagmega.ir.ops.nn.residual.gated_residual_inject import GatedResidualInject
from flagmega.ir.ops.tensors.slice import Slice
from flagmega.ir.schemas.execution_mesh import ExecutionMesh
from flagmega.passes.graph.residual.form_hyper_inject import match_gated_segments
from flagmega.rules.neutral.helpers.utility import make_node
from flagmega.rules.rewriter import DataflowRewriter


def _plain(node, op):
    return node.op == op and node.effect.is_pure and not (node.attrs.get("pre_ops") or node.attrs.get("post_ops"))


def _operands(node, op, nodes):
    if _plain(node, op):
        return tuple(_without_fp32_cast(nodes[value], nodes) for value in node.inputs)
    return ()


def _without_fp32_cast(node, nodes):
    while (_plain(node, "tensors.cast") and isinstance(node.type, TensorType)
           and node.type.dtype == DType.FLOAT32 and nodes[node.inputs[0]].type == node.type):
        node = nodes[node.inputs[0]]
    return node


def _commuted(node, op, nodes):
    operands = _operands(node, op, nodes)
    return (operands, operands[::-1]) if operands else ()


def _replacement(op, node, inputs, attrs, mesh):
    if node.metadata.get("execution_mesh") is not None or node.metadata.get("kernel_program_kind") is not None:
        return None
    try:
        replacement = make_node(op, node.id, tuple(inputs), attrs, {
            **node.metadata, "execution_mesh": mesh.to_data(), "kernel_program_kind": "ordinary",
        })
    except IRSchemaError:
        return None
    return replacement if replacement.type == node.type else None


def _quantized_projection(node, nodes, encoding, readonly):
    attrs = node.attrs
    block, modes = PROJECTION_MODES[encoding]
    if (_plain(node, "math.block_scaled_matmul") and attrs.get("weight_encoding") == encoding
            and (attrs.get("weight_block_n"), attrs.get("weight_block_k")) == (1, block)
            and attrs.get("activation_quantization", "dynamic_fp8") in modes
            and attrs.get("output_data_type", "float32") == "float32"
            and not (attrs.get("weight_dequant_dtype") or attrs.get("output_lanes"))
            and (readonly is None or readonly(node.inputs[1]))):
        return _operands(node, node.op, nodes)
    return ()


def _swiglu(node, nodes, encoding, readonly):
    for activated, up in _commuted(node, "math.mul", nodes):
        gate = _operands(activated, "math.silu", nodes)
        explicit = False
        if gate:
            if activated.attrs.get("math_mode", "fast") != "fast":
                continue
            gate, = gate
        else:
            gate = next((value for value, sigmoid in _commuted(activated, "math.mul", nodes)
                         if _operands(sigmoid, "math.sigmoid", nodes) == (value,)), None)
            if gate is None:
                continue
            explicit = True
        lhs = _quantized_projection(gate, nodes, encoding, readonly)
        rhs = _quantized_projection(up, nodes, encoding, readonly)
        mode = gate.attrs.get("activation_quantization", "dynamic_fp8")
        if (lhs and rhs and lhs[0].id == rhs[0].id and gate.type == up.type == node.type
                and mode == up.attrs.get("activation_quantization", "dynamic_fp8")):
            return _replacement(SwigluBlockScaledMatMul.op_name, node, (*lhs, *rhs[1:]), {
                "explicit_sigmoid": explicit, "weight_encoding": encoding,
                "weight_block_k": PROJECTION_MODES[encoding][0], "activation_quantization": mode,
            }, ExecutionMesh.dynamic())
    return None


def _unary_input(node, op, nodes):
    operands = _operands(node, op, nodes)
    return operands[0] if operands else None


def _scalar_logit(node, nodes):
    broadcast = _unary_input(node, "tensors.broadcast_to", nodes)
    sigmoid = _unary_input(broadcast, "math.sigmoid", nodes) if broadcast is not None else None
    if sigmoid is None or not isinstance(sigmoid.type, TensorType) or not all(
            d.is_fixed and d.fixed_value == 1 for d in sigmoid.type.shape):
        return None
    logit = _unary_input(sigmoid, "tensors.reshape", nodes) or sigmoid
    router = _operands(logit, "nn.fp32_router_logits", nodes)
    if router and router[0].type.dtype == DType.FLOAT32:
        return router, "sum"
    matmul = _operands(logit, "math.matmul", nodes)
    if matmul and (not logit.attrs["transpose_a"] and logit.attrs["transpose_b"]
                   and logit.attrs.get("reduction_order", "relaxed") == "relaxed"):
        return matmul, "matmul"
    product = _unary_input(logit, "math.reduce_sum", nodes)
    if (product is None or not isinstance(product.type, TensorType) or product.type.rank != 2
            or logit.attrs["axes"] not in ((1,), (-1,)) or logit.attrs.get("output_lanes")):
        return None
    operands = _operands(product, "math.mul", nodes)
    if not operands:
        return None
    # The importer can broadcast an already complete activation row.
    inputs = tuple(source if (source := _unary_input(value, "tensors.broadcast_to", nodes)) is not None
                   and source.type == value.type else value for value in operands)
    return inputs, "sum"


def _scale_operand(node, nodes):
    for value, scalar in _commuted(node, "math.mul", nodes):
        if _plain(scalar, "builtin.splat_const") and type(scalar.attrs["value"]) in (int, float):
            factor = float(scalar.attrs["value"])
            if isfinite(factor):
                return value, factor
    return None


def _injection_gate(gate, nodes):
    post = _scale_operand(gate, nodes)
    if post is not None:
        sigmoid = _unary_input(post[0], "math.sigmoid", nodes)
        pre = _scale_operand(sigmoid, nodes) if sigmoid is not None else None
        if pre is not None:
            selection, pre_scale = pre
            raw = _unary_input(selection, "tensors.slice", nodes)
            if raw is not None and isinstance(raw.type, TensorType):
                ranges = Slice.ranges(raw.type, selection.attrs)
                if len(ranges) == 1 and ranges[0][0] == 1 and ranges[0][1].step == 1:
                    return raw, {"inject_offset": ranges[0][1].start, "apply_inject_scale": True,
                                 "inject_pre_scale": pre_scale, "inject_post_scale": post[1]}
    return gate, {}


def _inject_operands(node, nodes, uses):
    operands = _operands(node, "nn.hyper_inject", nodes)
    if operands:
        return operands
    for streams, concat in _commuted(node, "math.add", nodes):
        if streams.type == concat.type and len(concat.inputs) == 4:
            matched = match_gated_segments(concat, nodes, uses)
            if matched is not None:
                merged, injection, _ = matched
                return streams, merged, injection
    return ()


def _epilogue(node, nodes, uses, encoding, readonly, fuse_routes):
    operands = _inject_operands(node, nodes, uses)
    if not operands:
        return None
    streams, merged, injection = operands
    for routed, shared in _commuted(merged, "math.add", nodes):
        for down, scale in _commuted(shared, "math.mul", nodes):
            if not _plain(down, "math.block_scaled_matmul"):
                continue
            logit = _scalar_logit(scale, nodes)
            if logit is None:
                continue
            (activation, weight), reduction = logit
            if reduction == "sum":
                projection = _without_fp32_cast(nodes[down.inputs[0]], nodes)
                if projection.op == SwigluBlockScaledMatMul.op_name and projection.inputs[0] == weight.id:
                    activation, weight = weight, activation
            gate, attrs = _injection_gate(injection, nodes)
            extra = ()
            if encoding == "Q4_0":
                projection = _quantized_projection(down, nodes, encoding, readonly)
                if not projection or projection[0].op != SwigluBlockScaledMatMul.op_name:
                    continue
                attrs["down_activation_quantization"] = down.attrs.get("activation_quantization", "dynamic_fp8")
                down, *extra = projection
            parts = _operands(routed, "nn.routed_experts_combine", nodes) if fuse_routes and not extra else ()
            routed_inputs = (parts[0], gate, parts[1]) if parts else (routed, gate)
            return _replacement(GatedResidualInject.op_name, node,
                                (streams, activation, weight, down, *routed_inputs, *extra),
                                {**attrs, "gate_reduction": reduction}, ExecutionMesh.fixed((1,)))
    return None


def fuse_shared_expert_and_inject(module, *, encoding="IQ4_XS", readonly=None):
    uses = Counter(value for node in module.nodes for value in node.inputs)
    nodes = dict(module.node_map)
    changed = False
    fuse_routes = bool(module.metadata.get("sm120_decode_tuning"))
    for node in module.nodes:
        replacement = (_swiglu(node, nodes, encoding, readonly) if node.op == "math.mul"
                       else _epilogue(node, nodes, uses, encoding, readonly, fuse_routes))
        if replacement is not None:
            nodes[node.id] = replacement
            changed = True
    if not changed:
        return module
    fused = replace(module, nodes=tuple(nodes[node.id] for node in module.nodes))
    return verify_module(DataflowRewriter(()).rewrite(fused))
