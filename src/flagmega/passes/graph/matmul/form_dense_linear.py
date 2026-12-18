# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Form single-token dense projections with separately rounded products."""

from collections import Counter, defaultdict
from dataclasses import replace

from flagmega.ir import DType, IRModule, TensorType, verify_module
from flagmega.rules.neutral.helpers.utility import make_node

_FLOATS = {DType.FLOAT16, DType.BFLOAT16, DType.FLOAT32}


def _routes(node_id, users):
    for use in users[node_id]:
        if use.op == "nn.staged_routing":
            return True
        if use.op == "nn.softmax" and any(next_use.op in {"tensors.top_k", "nn.staged_routing"}
                                          for next_use in users[use.id]):
            return True
        if use.op == "tensors.cast" and _routes(use.id, users):
            return True
    return False


def _shape(node, rank):
    value = node.type
    if (isinstance(value, TensorType) and value.rank == rank and value.dtype in _FLOATS
            and all(dim.is_fixed for dim in value.shape)):
        return tuple(dim.fixed_value for dim in value.shape)
    return ()


def form_dense_linear(module: IRModule) -> IRModule:
    nodes = module.node_map
    users = defaultdict(list)
    uses = Counter(value for fn in module.functions for value in (*fn.parameters, *fn.outputs))
    for node in module.nodes:
        uses.update(node.inputs)
        for operand in node.inputs:
            users[operand].append(node)

    replacements, removed = {}, set()
    for view in module.nodes:
        if view.op != "tensors.reshape" or view.metadata.get("execution_mesh") is not None:
            continue
        out_shape = _shape(view, 2)
        if not out_shape or out_shape[0] != 1 or out_shape[1] < 16 or out_shape[1] % 4:
            continue
        reduction = nodes[view.inputs[0]]
        if (reduction.op != "math.reduce_sum" or tuple(reduction.attrs["axes"]) not in ((1,), (-1,))
                or reduction.attrs["keep_dims"] or reduction.type.dtype != view.type.dtype):
            continue
        product = nodes[reduction.inputs[0]]
        if product.op != "math.mul" or product.type.dtype != view.type.dtype or _routes(view.id, users):
            continue

        for broadcast_id, weight_id in (product.inputs, product.inputs[::-1]):
            broadcast = nodes[broadcast_id]
            if broadcast.op != "tensors.broadcast_to":
                continue
            x, weight = nodes[broadcast.inputs[0]], nodes[weight_id]
            dims = _shape(weight, 2)
            if (not dims or dims[0] != out_shape[1] or not dims[1] or dims[1] % 4
                    or _shape(x, 2) != (1, dims[1]) or _shape(broadcast, 2) != dims
                    or x.type.dtype != weight.type.dtype or x.type.dtype != view.type.dtype
                    or any(uses[n.id] != 1 or n.metadata.get("execution_mesh") is not None
                           for n in (broadcast, product, reduction))):
                continue
            cast_id = None
            if weight.op == "tensors.cast" and weight.type.dtype == DType.FLOAT32:
                original = nodes[weight.inputs[0]]
                if _shape(original, 2) == dims and original.type.dtype in {DType.FLOAT16, DType.BFLOAT16}:
                    if uses[weight.id] == 1:
                        cast_id = weight.id
                    weight = original
            replacement = make_node("math.matmul", view.id, (x, weight),
                                    {"transpose_b": True, "round_product": True},
                                    {**view.metadata, "formed_by": "FormDenseLinear"})
            if replacement.type != view.type:
                continue
            if cast_id is not None:
                removed.add(cast_id)
            replacements[view.id] = replacement
            removed.update((broadcast.id, product.id, reduction.id))
            break

    if not replacements:
        return module
    return verify_module(replace(module, nodes=tuple(replacements.get(node.id, node) for node in module.nodes
                                                    if node.id not in removed)))
