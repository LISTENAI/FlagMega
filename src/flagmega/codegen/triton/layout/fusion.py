# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Common register-expression emitter and explicit kernel fusion contracts."""

from flagmega.errors import CodegenError
from flagmega.ir import Node, NoneType
from flagmega.ir import type_from_data as type_from_data
from flagmega.ir.fusion.contracts import _EXPRESSIONS as _EXPRESSIONS
from flagmega.ir.fusion.contracts import (
    FUSION_FAMILIES,
    _can_fuse_producer_widening,
    can_fuse,
    decode_fusion_attrs,
    scalar_type,
)
from flagmega.ir.fusion.contracts import POINTWISE_OPS as POINTWISE_OPS
from flagmega.ir.fusion.contracts import _coordinate_geometry as _coordinate_geometry
from flagmega.ir.fusion.contracts import _coordinate_preserving_casts as _coordinate_preserving_casts
from flagmega.ir.fusion.contracts import _packed_accumulator_cast as _packed_accumulator_cast
from flagmega.ir.fusion.contracts import _producer_widening_cast as _producer_widening_cast
from flagmega.ir.fusion.contracts import require_fusion as require_fusion
from flagmega.ir.fusion.contracts import vector_axes as vector_axes
from flagmega.ir.fusion.op_fusion import has_ops, semantic_inputs, split_ops
from flagmega.ir.ops.core import get_definition


def fusion_rules():
    from flagmega.rules.neutral.algebraic.commute_cast_view import commute_cast_view_rules
    from flagmega.rules.neutral.algebraic.commute_post_ops_view import post_ops_through_view_rules
    from flagmega.rules.neutral.algebraic.fuse_pre_post_ops import pre_post_ops_rules
    producers = ("nn.embedding", 'ftt.packed_matmul')
    return (*commute_cast_view_rules(), *pre_post_ops_rules(FUSION_FAMILIES, can_fuse),
            *post_ops_through_view_rules(("distributed.boxing", "distributed.force_boxing"), can_fuse),
            *pre_post_ops_rules(producers, _can_fuse_producer_widening),
            *post_ops_through_view_rules(producers, _can_fuse_producer_widening))


def triton_type(value_type):
    from flagmega.codegen.triton.renderers.common import _triton_dtype
    return _triton_dtype(scalar_type(value_type).value)


def expression(node, arguments):
    op = node.op
    if op == "math.vectorized_binary":
        op = f"math.{node.attrs['binary_op']}"
    elif op == "math.vectorized_unary":
        op = f"math.{node.attrs['unary_op']}"
    dtype = triton_type(node.type)
    if op in {"tensors.cast", "ftt.vectorized_cast"}:
        return f"({arguments[0]}).to({dtype})"
    if op in {"builtin.splat_const", "builtin.scalar_const"}:
        return f"tl.full((), {node.attrs['value']!r}, {dtype})"
    value = f"({arguments[0]}).to(tl.float32)"
    if op in {"math.add", "math.mul"}:
        operator = "+" if op == "math.add" else "*"
        result = f"({arguments[0]} {operator} {arguments[1]})"
    elif op == "math.div":
        result = f"tl.div_rn({value}, ({arguments[1]}).to(tl.float32))"
    elif op == "math.sigmoid":
        result = f"tl.sigmoid({value})"
    elif op == "math.silu":
        result = (f"({value} / (1.0 + libdevice.exp(-{value})))"
                  if node.attrs.get("math_mode") == "accurate" else f"({value} * tl.sigmoid({value}))")
    else:
        raise CodegenError(f"No Fusion emitter for {node.op}.")
    return f"({result}).to({dtype})"


def emit_body(body, source, prefix):
    if body is None:
        return (), source
    values = {body.parameter.id: source}
    lines = []
    for index, node in enumerate(body.nodes[1:]):
        name = f"{prefix}_{index}"
        lines.append(f"{name} = {expression(node, tuple(values[value] for value in node.inputs))}")
        values[node.id] = name
    return tuple(lines), values[body.output]


def raw_semantics(raw):
    from flagmega.codegen.triton.renderers.common import _buffer, _parameter
    from flagmega.codegen.triton.renderers.tensor.tensor_transform import _tensor_type
    attrs = decode_fusion_attrs(raw["semantic_attrs"])
    definition = get_definition(raw["semantic_op"])
    inputs = []
    for index, parameter in enumerate(definition.input_parameters):
        binding = _parameter(raw, "inputs", parameter.name)
        if not binding.get("buffers") and parameter.check_type(NoneType()):
            inputs.append(Node(f"arg{index}", "builtin.none", (), NoneType()))
        else:
            inputs.append(Node(f"arg{index}", "builtin.var", (),
                               _tensor_type(_buffer(raw, "inputs", parameter.name)["abi"])))
    inputs = tuple(inputs)
    operands = semantic_inputs(definition, inputs, attrs)
    result_type = definition.infer_call_type(operands, split_ops(attrs))
    return attrs, Node("base", definition.op_name, tuple(value.id for value in operands), result_type,
                       attrs=split_ops(attrs)), inputs


def producer_post_program(raw, value):
    if not has_ops(raw.get("semantic_attrs", {})):
        return {"fusion_post_lines": (), "fusion_post_value": ""}
    attrs, base, _ = raw_semantics(raw)
    # The producer's declared result dtype is a real materialization boundary
    # even when its register accumulator is wider than its external storage.
    lines, result = emit_body(attrs["post_ops"][0], f"({value}).to({triton_type(base.type)})", "_fm_producer_post")
    return {"fusion_post_lines": lines, "fusion_post_value": result}


def elementwise_program(raw):
    attrs, base, _ = raw_semantics(raw)
    definition = get_definition(base.op)
    lines = []
    values = []
    for index, parameter in enumerate(definition.input_parameters):
        code, value = emit_body(
            attrs.get("pre_ops", {}).get(parameter.name), "lhs_value" if index == 0 else "rhs_value",
            f"pre_{parameter.name}")
        lines.extend(code)
        values.append(value)
    lines.append(f"base_result = {expression(base, tuple(values))}")
    code, value = emit_body(next(iter(attrs.get("post_ops", ())), None), "base_result", "post_result")
    return (*lines, *code), value


def softmax_program(raw):
    attrs, base, _ = raw_semantics(raw)
    pre_lines, pre_value = emit_body(attrs.get("pre_ops", {}).get("value"), "_fm_loaded", "pre_value")
    post_lines, post_value = emit_body(next(iter(attrs.get("post_ops", ())), None),
                                       f"_fm_probabilities.to({triton_type(base.type)})", "post_result")
    return {
        "fusion_pre_lines": pre_lines, "fusion_pre_value": pre_value, "fusion_post_lines": post_lines,
        "fusion_post_value": post_value
    }
