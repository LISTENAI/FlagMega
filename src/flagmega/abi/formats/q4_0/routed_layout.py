# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Planar Q4 expert bank layout and call bindings."""

from flagmega.ir import SBP, DistributedType, DType, TensorType, logical_type
from flagmega.ir.formats.quantized import BLOCK_BYTES

Q4_BLOCK_BYTES = BLOCK_BYTES["Q4_0"]
F16_CODE_BLOCK_BYTES = 2 * (Q4_BLOCK_BYTES - 2) + 2


ROUTED_Q4_WEIGHT_ARGUMENTS = {
    "nn.routed_bank_gate_up": ("gate_weight", "up_weight"),
    "nn.routed_bank_down": ("down_weight",),
}


def routed_planar_tile_n(parameters, rows, width):
    """Use the tiled layout when the row tiles and activation hoist fit."""
    tile_n = parameters.get("planar_q4_0_tile_n")
    return tile_n if tile_n and rows % tile_n == 0 and width <= 8192 else None


def _has_packable_type(node):
    if isinstance(node.type, DistributedType) and (
        node.type.partial is not None
        or any(policy != SBP.broadcast() for policy in node.type.axis_policies)
    ):
        return False
    value = logical_type(node.type)
    block_bytes = F16_CODE_BLOCK_BYTES if node.metadata.get("planar_q4_0_fp16_codes") else Q4_BLOCK_BYTES
    return (isinstance(value, TensorType) and value.rank == 3 and value.dtype == DType.UINT8
            and all(dim.is_fixed for dim in value.shape) and value.shape[-1].fixed_value % block_bytes == 0)


def planar_routed_q4_bindings(module, consumer, index, *, parameters=None):
    """Find the call operands to pack, or return None for runtime weights."""
    value = module.node_map[consumer.inputs[index]]
    if not _has_packable_type(value):
        return None
    if value.op == "builtin.const_asset":
        return ((consumer.id, index),)
    if value.op != "builtin.var":
        return None

    # Outlined layers share a compiled kernel and need the same layout at
    # every invocation. A parameter used by another operation cannot change
    # layouts without also changing that operation's calling convention.
    owners = [function for function in module.functions if value.id in function.parameters]
    if len(owners) != 1 or owners[0].name == module.entry:
        return None
    owner, = owners
    uses = [(node.id, ordinal) for node in module.nodes for ordinal, operand in enumerate(node.inputs)
            if operand == value.id]
    if uses != [(consumer.id, index)] or any(value.id in function.outputs for function in module.functions):
        return None
    ordinal = owner.parameters.index(value.id)
    calls = [node for node in module.nodes if node.attrs.get("callee") == owner.name]
    if not calls or any(node.op not in {"builtin.call", "tir.call"} for node in calls):
        return None
    bindings = []
    for call in calls:
        leaves = planar_routed_q4_bindings(module, call, ordinal, parameters=parameters)
        if leaves is None:
            return None
        bindings.extend(leaves)
    if parameters is not None:
        parameters.add(value.id)
    return tuple(bindings)
