# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Form staged routing from stable softmax/top-k and optional renormalization."""

from collections import defaultdict
from dataclasses import replace

from flagmega.errors import IRSchemaError
from flagmega.ir import DType, IRModule, Node, TensorType, get_definition, verify_module
from flagmega.ir.core.graph_walk import function_nodes
from flagmega.ir.types.axis import normalize_axis
from flagmega.ir.types.dim_expr import dim_upper_bound
from flagmega.rules.rewriter import DataflowRewriter


def _call(op, node_id, inputs=(), *, metadata=None, **attrs):
    prepared = get_definition(op).prepare(inputs, attrs)
    return Node(node_id, op, tuple(value.id for value in prepared.inputs), prepared.result_type,
                attrs=prepared.attrs, effect=prepared.effect, metadata=metadata or {})


def _fp32_shape(node):
    value = node.type
    if (isinstance(value, TensorType) and value.dtype == DType.FLOAT32
            and all(dim.is_fixed for dim in value.shape)):
        return tuple(dim.fixed_value for dim in value.shape)
    return ()


def _source_metadata(node):
    location = node.metadata.get("source_location")
    return {"source_location": location} if location is not None else {}


def _recover_rows_projection(logits, softmax, nodes, private_to):
    """A multi-token step's router: T rows of the decode projection, one matmul."""
    shape = _fp32_shape(logits)
    if (logits.op != "math.reduce_sum" or len(shape) != 2 or shape[0] < 2 or shape[1] <= 1
            or logits.attrs["axes"] not in ((-1,), (2,)) or logits.attrs["keep_dims"]
            or not private_to(logits, softmax)):
        return logits
    tokens, experts = shape
    product = nodes[logits.inputs[0]]
    if product.op != "math.mul" or not private_to(product, logits):
        return logits
    lhs, rhs = (nodes[value] for value in product.inputs)
    for repeated, spread in ((lhs, rhs), (rhs, lhs)):
        if (repeated.op != "tensors.broadcast_to" or spread.op != "tensors.broadcast_to"
                or not private_to(repeated, product) or not private_to(spread, product)):
            continue
        view, weight = nodes[repeated.inputs[0]], nodes[spread.inputs[0]]
        if view.op != "tensors.reshape" or weight.op == "tensors.cast" or not private_to(view, repeated):
            continue
        activation = nodes[view.inputs[0]]
        act_shape = _fp32_shape(activation)
        if len(act_shape) != 2 or act_shape[0] != tokens:
            continue
        width = act_shape[1]
        if (_fp32_shape(view) == (tokens, 1, width) and _fp32_shape(weight) == (experts, width)
                and _fp32_shape(repeated) == _fp32_shape(spread) == (tokens, experts, width)):
            return _call("math.matmul", logits.id, (activation, weight),
                         metadata=_source_metadata(logits), transpose_b=True, output_data_type="float32")
    return logits


def _recover_projection(logits, softmax, nodes, private_to):
    if logits.op == "math.reduce_sum":
        return _recover_rows_projection(logits, softmax, nodes, private_to)
    shape = _fp32_shape(logits)
    if (logits.op != "tensors.reshape" or len(shape) != 2 or shape[0] != 1 or shape[1] <= 1
            or not private_to(logits, softmax)):
        return logits
    experts = shape[1]
    reduction = nodes[logits.inputs[0]]
    if (reduction.op != "math.reduce_sum" or reduction.attrs["axes"] not in ((-1,), (1,))
            or reduction.attrs["keep_dims"] or _fp32_shape(reduction) != (experts,)
            or not private_to(reduction, logits)):
        return logits
    product = nodes[reduction.inputs[0]]
    if product.op != "math.mul" or not private_to(product, reduction):
        return logits
    lhs, rhs = (nodes[value] for value in product.inputs)
    for repeated, weight in ((lhs, rhs), (rhs, lhs)):
        if (repeated.op != "tensors.broadcast_to" or not private_to(repeated, product)
                or weight.op == "tensors.cast"):
            continue
        activation = nodes[repeated.inputs[0]]
        act_shape = _fp32_shape(activation)
        if len(act_shape) == 2 and act_shape[0] == 1:
            weight_shape = (experts, act_shape[1])
            if _fp32_shape(weight) == _fp32_shape(repeated) == weight_shape:
                return _call("math.matmul", logits.id, (activation, weight),
                             metadata=_source_metadata(logits), transpose_b=True, output_data_type="float32")
    return logits


def _renormalized(scores, users, nodes, protected, private_to):
    if scores.id in protected or len(users[scores.id]) != 2:
        return None
    operations = {node.op: node for node in users[scores.id]}
    total, quotient = operations.get("math.reduce_sum"), operations.get("math.div")
    if (total is None or quotient is None or quotient.inputs[0] != scores.id
            or total.attrs["axes"] not in ((-1,), (scores.type.rank - 1,))
            or not total.attrs["keep_dims"]):
        return None
    broadcast = nodes[quotient.inputs[1]]
    if (broadcast.op == "tensors.broadcast_to" and broadcast.inputs == (total.id,)
            and broadcast.type == scores.type and private_to(total, broadcast)
            and private_to(broadcast, quotient)):
        return quotient
    return None


def _prefill_router_projection(logits, nodes):
    attrs = logits.attrs
    if (logits.op != "math.matmul" or logits.type.rank != 2 or dim_upper_bound(logits.type.shape[0]) == 1
            or attrs.get("transpose_a") or not attrs.get("transpose_b") or attrs.get("round_product")
            or attrs.get("pre_ops") or attrs.get("post_ops") or attrs.get("reduction_order", "relaxed") != "relaxed"):
        return logits
    activation, weight = (nodes[value] for value in logits.inputs)
    if weight.op == "tensors.cast" and weight.attrs["dtype"] == "float32" and not weight.attrs.get("post_ops"):
        weight = nodes[weight.inputs[0]]
    try:
        projection = _call("nn.fp32_router_logits", logits.id, (activation, weight), metadata=logits.metadata)
    except IRSchemaError:
        return logits
    return projection if projection.type == logits.type else logits


def form_dense_routing(module: IRModule, *, prefill_router=False) -> IRModule:
    nodes = module.node_map
    protected = {value for fn in module.functions for value in (*fn.parameters, *fn.outputs)}
    users = defaultdict(list)
    for node in module.nodes:
        for operand in set(node.inputs):
            users[operand].append(node)

    def private_to(value, consumer):
        return value.effect.is_pure and value.id not in protected and users[value.id] == [consumer]

    replacements = {}
    prefixes = {}
    for function in module.functions:
        for softmax in function_nodes(module, function):
            value_type = softmax.type
            if (softmax.op != "nn.softmax" or softmax.id in replacements or not softmax.effect.is_pure
                    or not isinstance(value_type, TensorType) or value_type.dtype != DType.FLOAT32
                    or not value_type.rank or not value_type.shape[-1].is_fixed
                    or value_type.shape[-1].fixed_value < 2
                    or normalize_axis(softmax.attrs["axis"], value_type.rank) != value_type.rank - 1
                    or len(users[softmax.id]) != 1):
                continue
            top, = users[softmax.id]
            if (top.op != "tensors.top_k" or not top.effect.is_pure or top.id in protected
                    or top.id in replacements or not private_to(softmax, top)
                    or normalize_axis(top.attrs["axis"], value_type.rank) != value_type.rank - 1
                    or top.attrs["largest"] is not True or top.attrs["sorted"] is not True
                    or top.attrs["index_dtype"] not in {"int32", "int64"} or not top.attrs["k"]):
                continue
            items = users[top.id]
            if not items or any(item.op != "builtin.get_item" or item.attrs["index"] not in (0, 1)
                                for item in items):
                continue
            scores = [item for item in items if item.attrs["index"] == 0]
            normalized = (_renormalized(scores[0], users, nodes, protected, private_to)
                          if len(scores) == 1 else None)
            original = nodes[softmax.inputs[0]]
            logits = _recover_projection(original, softmax, nodes, private_to)
            if prefill_router:
                logits = _prefill_router_projection(logits, nodes)
            if logits is not original:
                replacements[logits.id] = logits
            none_id = f"{top.id}_routing_bias"
            while none_id in nodes:
                none_id += "_"
            bias = _call("builtin.none", none_id)
            prefixes[top.id] = bias
            staged = _call("nn.staged_routing", top.id, (logits, bias),
                           metadata=_source_metadata(top) or _source_metadata(softmax),
                           k=top.attrs["k"], axis=-1, index_dtype=top.attrs["index_dtype"],
                           scoring="softmax", normalize=normalized is not None, scaling=1.0)
            replacements[top.id] = staged
            if normalized is not None:
                replacements[normalized.id] = _call(
                    "builtin.get_item", normalized.id, (staged, 0),
                    metadata=_source_metadata(normalized))

    if not replacements:
        return module
    rewritten = tuple(value for node in module.nodes
                      for value in ((prefixes[node.id], replacements[node.id]) if node.id in prefixes
                                    else (replacements.get(node.id, node),)))
    return verify_module(DataflowRewriter(()).rewrite(replace(module, nodes=rewritten)))
