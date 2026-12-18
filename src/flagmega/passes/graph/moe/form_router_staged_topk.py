# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Fuse a private FP32 decode router projection with its staged selection."""

from collections import Counter
from dataclasses import replace

from flagmega.errors import IRSchemaError
from flagmega.ir import verify_module
from flagmega.ir.core.model import logical_type
from flagmega.ir.ops.math.matmul import MatMul
from flagmega.ir.ops.nn.moe.fp32_router_logits import Fp32RouterLogits
from flagmega.ir.ops.nn.moe.router_staged_topk import RouterStagedTopK
from flagmega.ir.ops.nn.moe.staged_routing import StagedRouting
from flagmega.ir.schemas.execution_mesh import ExecutionMeshKind, effective_execution_mesh
from flagmega.rules.neutral.helpers.utility import make_node


def form_router_staged_topk(module, supported_shapes):
    """Replace private standard-softmax consumers after distribution is fixed."""
    nodes = module.node_map
    uses = Counter(value for node in module.nodes for value in node.inputs)
    uses.update(value for function in module.functions for value in (*function.parameters, *function.outputs))
    replacements = {}
    removed = set()
    for node in module.nodes:
        if node.op != StagedRouting.op_name or not node.effect.is_pure:
            continue
        mesh = effective_execution_mesh(module, node)
        if mesh is None or mesh.kind is not ExecutionMeshKind.DYNAMIC:
            continue
        logits, bias = (nodes[value] for value in node.inputs)
        if (logits.op != MatMul.op_name or not logits.effect.is_pure or uses[logits.id] != 1
                or bias.op != "builtin.none"
                or logits.attrs.get("transpose_a") or not logits.attrs.get("transpose_b")
                or logits.attrs.get("round_product") or logits.attrs.get("pre_ops") or logits.attrs.get("post_ops")
                or logits.attrs.get("reduction_order", "relaxed") != "relaxed"
                or node.attrs["scoring"] != "softmax" or node.attrs.get("arithmetic", "standard") != "standard"
                or node.attrs["k"] > 8 or node.attrs.get("pre_ops") or node.attrs.get("post_ops")):
            continue
        value, weight = (nodes[key] for key in logits.inputs)
        try:
            result_type = Fp32RouterLogits.infer_type((value, weight), {})
        except IRSchemaError:
            continue
        weight_shape = tuple(dim.fixed_value for dim in logical_type(weight.type).shape)
        if weight_shape not in supported_shapes or logical_type(result_type) != logical_type(logits.type):
            continue
        try:
            fused = make_node(RouterStagedTopK.op_name, node.id, (value, weight),
                              {"routing": node.attrs}, node.metadata)
        except IRSchemaError:
            # Other placements keep their original projection and routing.
            continue
        if fused.type == node.type:
            replacements[node.id] = fused
            removed.add(logits.id)
    if not replacements:
        return module

    points = tuple(point for point in module.selection_points if point.owner not in removed)
    point_ids = {point.id for point in points}
    return verify_module(replace(
        module, nodes=tuple(replacements.get(node.id, node) for node in module.nodes if node.id not in removed),
        selection_points=points, selections=tuple(value for value in module.selections if value.point_id in point_ids),
    ))
