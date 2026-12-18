# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Pack static frame convolution weights and fuse BF16 epilogues."""

from collections import Counter
from dataclasses import replace

from flagmega.ir import verify_module
from flagmega.ir.fusion.op_fusion import has_ops
from flagmega.ir.schemas.execution_mesh import effective_execution_mesh
from flagmega.passes.core.constants import ConstnessAnalysis
from flagmega.rules.neutral.helpers.utility import make_node


def prepare_image_primitives(module):
    if module.metadata.get("kernel_program_partition"):
        return module
    constants = ConstnessAnalysis.analyze(module)
    uses = Counter(operand for node in module.nodes for operand in node.inputs)
    uses.update(operand for fn in module.functions for operand in (*fn.parameters, *fn.outputs))
    protected = {point.owner for point in module.selection_points}
    nodes = {}
    packed = {}
    removed = set()
    occupied = set(module.node_map)

    def insert(op, weight, suffix, attrs):
        name = f"{weight.id}.{suffix}"
        while name in occupied:
            name += "_"
        occupied.add(name)
        node = make_node(op, name, (weight,), attrs, weight.metadata)
        nodes[name] = node
        return node

    def pack(weight):
        shape = tuple(d.fixed_value for d in weight.type.shape)
        if len(shape) == 5:
            n, c, kt, kh, kw = shape
            weight = insert("tensors.slice", weight, "frame", {"starts": (kt - 1,), "ends": (kt,), "axes": (2,)})
            weight = insert("tensors.reshape", weight, "oihw", {"shape": (n, c, kh, kw)})
        return insert("tensors.permute", weight, "hwio", {"axes": (2, 3, 1, 0)})

    for node in module.nodes:
        inputs = tuple(nodes[value] for value in node.inputs)
        if node.op == "nn.causal_conv_frame" and node.attrs.get("weight_layout", "oihw") == "oihw":
            source, weight, *epilogue = inputs
            if constants.is_constant(weight):
                if weight.id not in packed:
                    packed[weight.id] = pack(weight)
                node = make_node(node.op, node.id, (source, packed[weight.id], *epilogue),
                                 {**node.attrs, "weight_layout": "hwio"}, node.metadata)
        elif (node.op == "math.silu" and node.attrs.get("math_mode", "fast") == "fast"
              and not has_ops(node.attrs)):
            norm, = inputs
            if (
                norm.op == "nn.row_normalize"
                and norm.attrs["mode"] == "l2_scaled"
                and (not norm.attrs.get("apply_silu"))
            ) and (_can_fuse(module, norm, node, uses, protected)):
                node = make_node(
                    norm.op,
                    node.id,
                    tuple(nodes[value] for value in norm.inputs),
                    {**norm.attrs, "apply_silu": True},
                    node.metadata,
                )
                removed.add(norm.id)
        elif node.op == "math.add" and len(inputs) == 2 and not has_ops(node.attrs):
            for conv, residual in (inputs, inputs[::-1]):
                if (conv.op == "nn.causal_conv_frame" and len(conv.inputs) == 3
                        and conv.type == residual.type == node.type
                        and _can_fuse(module, conv, node, uses, protected)):
                    # The add is topologically after both operands, and the sole
                    # use check excludes any path from the conv to the residual.
                    node = make_node(conv.op, node.id, (*[nodes[value] for value in conv.inputs], residual),
                                     conv.attrs, node.metadata)
                    removed.add(conv.id)
                    break
        nodes[node.id] = node

    if not (packed or removed):
        return module
    return verify_module(replace(module, nodes=tuple(node for key, node in nodes.items() if key not in removed)))


def _can_fuse(module, producer, consumer, uses, protected):
    return (uses[producer.id] == 1 and producer.id not in protected and consumer.id not in protected
            and effective_execution_mesh(module, producer) == effective_execution_mesh(module, consumer))
