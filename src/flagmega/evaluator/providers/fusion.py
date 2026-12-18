# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference evaluation of ordinary SSA fusion bodies and fused operations."""

from dataclasses import replace

from flagmega.evaluator.core.context import EvaluationContext
from flagmega.ir.core.model import Node, TupleType
from flagmega.ir.fusion.op_fusion import result_fields, semantic_inputs, split_ops
from flagmega.ir.ops.core import get_definition


def evaluate_fusion(fusion, value, context, input_type=None):
    nodes = fusion.specialize(input_type or fusion.input_type)
    module = replace(fusion.as_module(), nodes=nodes)
    local_context = EvaluationContext(module, torch=context.torch, inputs={}, weights=context.weights,
                                      constant_assets={})
    local_context.dimension_bindings.update(context.dimension_bindings)
    values = {fusion.parameter.id: value}
    for node in nodes[1:]:
        arguments = tuple(values[key] for key in node.inputs)
        with local_context.call_scope(node, arguments, values.__getitem__):
            values[node.id] = get_definition(node.op).evaluate(node, arguments, local_context)
    return values[fusion.output]


def evaluate_fused_op(cls, node, arguments, context):
    inputs = tuple(
        Node(value, "builtin.var", (), context.types[value], attrs={"name": value}) for value in node.inputs)
    operands = semantic_inputs(cls, inputs, node.attrs)
    values = list(arguments)
    for parameter in cls.input_parameters:
        body = node.attrs.get("pre_ops", {}).get(parameter.name)
        if body is not None:
            values[parameter.input_index] = body.evaluate(parameter.read(arguments), context,
                                                          parameter.read(inputs).type)
    bare = replace(node, attrs=split_ops(node.attrs), type=cls.infer_type(operands, split_ops(node.attrs)))
    # A local evaluator context exposes the semantic operand/result types,
    # not the different storage types at the enclosing call boundary.
    local = EvaluationContext(replace(context.module,
                                      nodes=(*operands, bare)), torch=context.torch, inputs=context.inputs,
                              weights=context.weights, constant_assets=context.constant_assets)
    local.dimension_bindings.update(context.dimension_bindings)
    with local.call_scope(bare, tuple(values), context.evaluate):
        result = cls.evaluate(bare, tuple(values), local)
    post = node.attrs.get("post_ops", ())
    fields = result if isinstance(bare.type, TupleType) else (result, )
    if post:
        fields = tuple(
            body.evaluate(value, context, value_type) if body is not None else value
            for body, value, value_type in zip(post, fields, result_fields(bare.type), strict=True))
    return fields if isinstance(bare.type, TupleType) else fields[0]
