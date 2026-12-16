# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""IR definition for a fused router projection and staged TopK."""

from dataclasses import replace

from flagmega.errors import IRSchemaError
from flagmega.ir.model import Node, NoneType
from flagmega.ir.ops.core import NodeRef, OpDefinition, PythonCall, attribute_parameter, input_parameter, op_definition
from flagmega.ir.ops.math.matmul import MatMul
from flagmega.ir.ops.nn.moe.fp32_router_logits import Fp32RouterLogits
from flagmega.ir.ops.nn.moe.staged_routing import StagedRouting
from flagmega.ir.type_pattern import is_tensor


@op_definition("nn.router_staged_topk", display_name="NN.RouterStagedTopK")
class RouterStagedTopK(OpDefinition):
    """Project a complete FP32 router row and select its stable softmax TopK."""

    value = input_parameter(is_tensor())
    weight = input_parameter(is_tensor())
    routing = attribute_parameter()
    supports_broadcast_lifting = False

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        routing = StagedRouting.normalize_attrs(attrs["routing"])
        if (routing["scoring"] != "softmax" or routing["arithmetic"] != "standard"
                or routing["k"] > 8 or routing["axis"] not in (-1, 1)):
            raise IRSchemaError("Fused router requires standard last-axis softmax and at most eight selections.")
        return {"routing": StagedRouting.ir_attrs(routing)}

    @classmethod
    def infer_type(cls, inputs, attrs):
        logits = Fp32RouterLogits.infer_type(inputs, {})
        return StagedRouting.infer_type((
            Node("logits", "builtin.var", (), logits), Node("bias", "builtin.none", (), NoneType()),
        ), attrs["routing"])

    @classmethod
    def evaluate(cls, node, arguments, context):
        logits = MatMul.evaluate(replace(node, attrs={"transpose_a": False, "transpose_b": True}), arguments, context)
        return StagedRouting.evaluate(replace(node, attrs=node.attrs["routing"]), (logits, None), context)

    @classmethod
    def python_call(cls, node):
        return PythonCall("self.call", (node.op, tuple(NodeRef(value) for value in node.inputs), node.type), {
            "id": node.id, "attrs": node.attrs, "metadata": node.metadata,
        })
