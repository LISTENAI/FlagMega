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
from flagmega.ir.schemas.states.speculative_verify import MAX_SMALL_T, is_transactional_verify
from flagmega.ir.types.dim_expr import DimConst, dim_upper_bound, is_bounded_rows
from flagmega.ir.types.distributed_inference import tensor_of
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


def _scalar_logit(node, nodes, tokens, *, keep_precomputed_gate):
    broadcast = _unary_input(node, "tensors.broadcast_to", nodes) or node
    sigmoid = _unary_input(broadcast, "math.sigmoid", nodes)
    if (sigmoid is None or not isinstance(sigmoid.type, TensorType)
            or sigmoid.type.shape != (tokens, DimConst(1)) or sigmoid.type.dtype != DType.FLOAT32):
        return None
    precomputed = ((sigmoid,), "precomputed")
    upper = dim_upper_bound(tokens)
    if keep_precomputed_gate or upper is None or upper > 1:
        return precomputed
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
        return precomputed
    operands = _operands(product, "math.mul", nodes)
    if not operands:
        return precomputed
    # The importer can broadcast an already complete activation row.
    inputs = tuple(source if (source := _unary_input(value, "tensors.broadcast_to", nodes)) is not None
                   and source.type == value.type else value for value in operands)
    return inputs, "sum"


def _scale_operand(node, nodes):
    for value, scalar in _commuted(node, "math.mul", nodes):
        scalar = _unary_input(scalar, "tensors.broadcast_to", nodes) or scalar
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
        if streams.type == concat.type:
            matched = match_gated_segments(concat, nodes, uses)
            if matched is not None:
                merged, injection, _ = matched
                return streams, merged, injection
    return ()


def _epilogue(node, nodes, uses, encoding, readonly, fuse_routes, no_weight, keep_precomputed_gate, *, delta=False):
    operands = _inject_operands(node, nodes, uses)
    if delta:
        streams, merged, injection = no_weight, node, no_weight
    elif operands:
        streams, merged, injection = operands
    else:
        return None
    tokens = merged.type.shape[0]
    if not is_bounded_rows(tokens):
        return None
    single = tokens.is_fixed and tokens.fixed_value == 1
    mesh = ExecutionMesh.fixed((1,)) if single else ExecutionMesh.dynamic()
    for routed, shared in _commuted(merged, "math.add", nodes):
        for down, scale in _commuted(shared, "math.mul", nodes):
            if not _plain(down, "math.block_scaled_matmul"):
                continue
            logit = _scalar_logit(scale, nodes, tokens,
                                  keep_precomputed_gate=keep_precomputed_gate or not single or delta)
            if logit is None:
                continue
            gate_inputs, reduction = logit
            if reduction == "precomputed":
                activation, = gate_inputs
                weight = no_weight
            else:
                activation, weight = gate_inputs
            if reduction == "sum":
                projection = _without_fp32_cast(nodes[down.inputs[0]], nodes)
                if projection.op == SwigluBlockScaledMatMul.op_name and projection.inputs[0] == weight.id:
                    activation, weight = weight, activation
            gate, attrs = _injection_gate(injection, nodes)
            extra = ()
            if encoding == "Q4_0" and not delta:
                if reduction == "precomputed":
                    continue
                projection = _quantized_projection(down, nodes, encoding, readonly)
                if not projection or projection[0].op != SwigluBlockScaledMatMul.op_name:
                    continue
                attrs["down_activation_quantization"] = down.attrs.get("activation_quantization", "dynamic_fp8")
                down, *extra = projection
            combine = (fuse_routes or not single or reduction == "precomputed") and not extra
            parts = _operands(routed, "nn.routed_experts_combine", nodes) if combine else ()
            routed_inputs = (parts[0], gate, parts[1]) if parts else (routed, gate)
            return _replacement(GatedResidualInject.op_name, node,
                                (streams, activation, weight, down, *routed_inputs, *extra),
                                {**attrs, "gate_reduction": reduction,
                                 "round_output_bf16": node.attrs.get("round_output_bf16", False)}, mesh)
    return None


def _absorb_grouped_combine(epilogue, nodes, uses, *, verify):
    if epilogue.attrs["gate_reduction"] != "precomputed" or len(epilogue.inputs) != 6:
        return epilogue
    streams, logit, weight, shared, routed, gate = (nodes[value] for value in epilogue.inputs)
    if routed.op != "nn.routed_experts_nvfp4_grouped" or uses[routed.id] != 1:
        return epilogue
    tokens = shared.type.shape[0]
    if verify:
        offsets, ids, hidden = (nodes[routed.inputs[i]].type.shape for i in (3, 4, 6))
        if (not is_bounded_rows(tokens, max_rows=MAX_SMALL_T)
                or (ids[1].fixed_value, offsets[1].fixed_value, hidden[1].fixed_value,
                    routed.attrs["intermediate_dim"]) != (8, 256, 2048, 512)):
            return epilogue
    elif tokens.is_fixed:
        return epilogue
    attrs = {"preweighted_parts": True} if verify else {}
    parts = make_node(routed.op, routed.id, tuple(nodes[value] for value in routed.inputs),
                      {**routed.attrs, "return_parts": True, **attrs}, routed.metadata)
    scores = () if verify else (nodes[routed.inputs[5]],)
    fused = make_node(epilogue.op, epilogue.id, (streams, logit, weight, shared, parts, gate, *scores),
                      {**epilogue.attrs, **attrs}, epilogue.metadata)
    nodes[routed.id] = parts
    return fused


def fuse_shared_expert_and_inject(module, *, encoding="IQ4_XS", readonly=None, keep_precomputed_gate=False,
                                  grouped_parts=False):
    uses = Counter(value for node in module.nodes for value in node.inputs)
    uses.update(value for fn in module.functions for value in fn.outputs)
    nodes = dict(module.node_map)
    name = "shared_inject_no_gate_weight"
    while name in nodes:
        name += "_"
    no_weight = make_node("builtin.none", name, (), {}, {})
    changed = uses_none = False
    fuse_routes = bool(module.metadata.get("sm120_decode_tuning"))
    reusable_outputs = {value for fn in module.functions if fn.attrs.get("reusable") for value in fn.outputs}
    for node in module.nodes:
        delta = node.id in reusable_outputs and _plain(node, "math.add")
        replacement = (_swiglu(node, nodes, encoding, readonly) if node.op == "math.mul"
                       else _epilogue(node, nodes, uses, encoding, readonly, fuse_routes, no_weight,
                                      keep_precomputed_gate, delta=delta))
        if replacement is not None:
            nodes[node.id] = replacement
            changed = True
            uses_none |= name in replacement.inputs
    verify = grouped_parts and is_transactional_verify(module.metadata)
    if not changed and not verify:
        return module
    fused = module
    if changed:
        fused = replace(module, nodes=(
            *((no_weight,) if uses_none else ()), *(nodes[node.id] for node in module.nodes),
        ))
        fused = DataflowRewriter(()).rewrite(fused)
    if grouped_parts:
        nodes = dict(fused.node_map)
        uses = Counter(value for node in fused.nodes for value in node.inputs)
        uses.update(value for fn in fused.functions for value in fn.outputs)
        for node in fused.nodes:
            if node.op == GatedResidualInject.op_name:
                nodes[node.id] = _absorb_grouped_combine(node, nodes, uses, verify=verify)
        fused = replace(fused, nodes=tuple(nodes.values()))
    return verify_module(fused)


def schedule_routed_experts_before_shared(module):
    """Keep the shared expert's output outside grouped routing scratch lifetimes."""
    nodes = module.node_map
    positions = {node.id: position for position, node in enumerate(module.nodes)}
    insertions = {}
    moved = set()
    def semantic_op(node):
        return node.metadata.get("lowered_from", node.op)

    for node in module.nodes:
        op = semantic_op(node)
        if op == GatedResidualInject.op_name:
            routed = GatedResidualInject.routed_out.read(node.inputs)
            shared = GatedResidualInject.shared_down.read(node.inputs)
        elif op == "nn.hc_pre_norm" and len(node.inputs) in (6, 7):
            shared, routed = node.inputs[1], node.inputs[5]
        else:
            continue
        if semantic_op(nodes[routed]) not in ("nn.routed_experts_nvfp4_grouped", "nn.routed_experts_combine"):
            continue
        # Start with the shared projection's activation producer when it is
        # another projection, so neither dense intermediate overlaps routing.
        first = nodes[shared].inputs[0] if nodes[shared].inputs else shared
        if semantic_op(nodes[first]) == "math.block_scaled_matmul":
            shared = first
        if positions[routed] < positions[shared]:
            continue
        start, end = positions[shared], positions[routed]
        if any(not value.effect.is_pure for value in module.nodes[start:end + 1]):
            continue
        pending = [routed]
        branch = set()
        while pending:
            value = pending.pop()
            if value in branch or positions[value] < start:
                continue
            branch.add(value)
            pending.extend(nodes[value].inputs)
        if shared in branch or moved & branch:
            continue
        moved.update(branch)
        insertions[shared] = tuple(nodes[value] for value in sorted(branch, key=positions.__getitem__))
    if not moved:
        return module
    return verify_module(replace(module, nodes=tuple(
        item for node in module.nodes if node.id not in moved for item in (*insertions.get(node.id, ()), node)
    )))


def narrow_shared_expert_output(module):
    nodes = module.node_map
    uses = Counter(value for node in module.nodes for value in node.inputs)
    uses.update(value for function in module.functions for value in function.outputs)
    projections = set()
    for node in module.nodes:
        if node.op != GatedResidualInject.op_name or node.attrs.get("gate_reduction") != "precomputed":
            continue
        shared = nodes[GatedResidualInject.shared_down.read(node.inputs)]
        if (shared.op == "math.block_scaled_matmul" and uses[shared.id] == 1
                and tensor_of(shared.type).dtype == DType.FLOAT32):
            projections.add(shared.id)
    if not projections:
        return module
    return verify_module(replace(module, nodes=tuple(
        make_node(node.op, node.id, tuple(nodes[value] for value in node.inputs),
                  {**node.attrs, "output_data_type": "bfloat16"}, node.metadata)
        if node.id in projections else node for node in module.nodes
    )))
