# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Readonly planar Q4 weight layout queries."""

from collections import defaultdict

from flagmega.ir import SBP, DistributedType, DType, TensorLayout, TensorType, get_definition, logical_type
from flagmega.ir.formats.quantized import BLOCK_BYTES

_FP16_CODES = "tiled_transposed_f16_codes"
_TILED = {"tiled_transposed", _FP16_CODES}
_FP16_CODE_BLOCK_BYTES = 2 * (BLOCK_BYTES["Q4_0"] - 2) + 2


def _parameter_arguments(module):
    callers = defaultdict(list)
    region_names = set()
    for node in module.nodes:
        if node.op in {"builtin.call", "tir.call"} and node.attrs["callee"] in module.function_map:
            callers[node.attrs["callee"]].append(node)
        elif node.op == "control.for":
            region_names.add(node.attrs["callee"])
    return {
        parameter: (function.name, index, tuple(callers[function.name]))
        for function in module.functions
        if function.name != module.entry and function.name not in region_names and callers[function.name]
        for index, parameter in enumerate(function.parameters)
    }


def _is_readonly_weight(module, weight_id, parameters, visiting=frozenset()):
    if weight_id in visiting:
        return False
    node = module.node_map[weight_id]
    definition = get_definition(node.op)
    if definition.constant_source:
        return True
    visiting = visiting | {weight_id}
    if weight_id in parameters:
        _, index, callers = parameters[weight_id]
        return all(_is_readonly_weight(module, caller.inputs[index], parameters, visiting) for caller in callers)
    # A derived value can be repacked where it is defined only if its whole
    # recipe is constant in that scope. Direct parameter bindings are handled above.
    return (
        node.op == "distributed.sharded_view"
        or (node.inputs and node.effect.is_pure and definition.const_evaluable and definition.deterministic)
    ) and all(_is_readonly_weight(module, value, {}, visiting) for value in node.inputs)


def is_planar_q4_weight_candidate(module, weight_id):
    """A projection needs a dense, unsharded or replicated packed RHS."""
    value = module.node_map[weight_id].type
    if isinstance(value, DistributedType) and any(policy != SBP.broadcast() for policy in value.axis_policies):
        return False
    return planar_q4_0_weight_layout(module, weight_id, "matrix") == "matrix"


def planar_q4_0_weight_layout(module, weight_id, preferred_layout="row", tile_n=None, *, parameters=None):
    """Return the storage layout available to a constant-weight candidate."""
    node = module.node_map[weight_id]
    tensor = logical_type(node.type)
    existing = node.metadata.get("planar_q4_0_layout")
    block_bytes = _FP16_CODE_BLOCK_BYTES if existing == _FP16_CODES else BLOCK_BYTES["Q4_0"]
    if (preferred_layout not in {"row", "matrix", *_TILED}
            or not isinstance(tensor, TensorType) or tensor.dtype != DType.UINT8 or tensor.rank != 2
            or tensor.layout != TensorLayout()
            or any(not dim.is_fixed or dim.fixed_value <= 0 for dim in tensor.shape)
            or tensor.shape[1].fixed_value % block_bytes):
        return None
    layout = preferred_layout
    if layout in _TILED:
        if type(tile_n) is not int or tile_n <= 0:
            return None
        if tensor.shape[0].fixed_value % tile_n:
            layout = "row"
    if isinstance(node.type, DistributedType):
        row_policy, byte_policy = node.type.axis_policies
        if byte_policy != SBP.broadcast() or node.type.partial is not None:
            return None
        if row_policy != SBP.broadcast():
            layout = "row"
    if parameters is None:
        parameters = _parameter_arguments(module) if node.op == "builtin.var" else {}
    return layout if _is_readonly_weight(module, weight_id, parameters) else None


def _storage_layout(layout):
    # Both kernel ABIs use the same byte order within each output tile.
    return "tiled_transposed" if layout == "tiled_k_major" else layout
