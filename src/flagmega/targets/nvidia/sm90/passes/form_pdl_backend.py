# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Form the ordinary single-owner SM90 backend projection patterns."""

from collections import Counter, defaultdict
from dataclasses import replace

from flagmega.ir import DType, ExecutionMesh, IRModule, TensorType, verify_module
from flagmega.ir.schemas.execution_mesh import with_execution_mesh
from flagmega.ir.serde.print_symbols import function_node_scopes
from flagmega.rules.neutral.helpers.utility import make_node


def _shape(node, dtype=DType.BFLOAT16):
    value = node.type
    if isinstance(value, TensorType) and value.dtype == dtype and all(
        dim.is_fixed and dim.fixed_value > 0 for dim in value.shape
    ):
        return tuple(dim.fixed_value for dim in value.shape)
    return ()


def _decode_projection(value, weight):
    matrix = _shape(weight)
    return (len(matrix) == 2 and all(extent % 8 == 0 for extent in matrix)
            and _shape(value) == (1, matrix[1]))


def _row_matmul(node):
    return (node.op == "math.matmul" and node.attrs.get("transpose_b") is True
            and not node.attrs.get("transpose_a") and not node.attrs.get("round_product")
            and node.attrs.get("weight_scale") is None and node.attrs.get("compute_profile", "default") == "default"
            and node.attrs.get("reduction_order", "relaxed") == "relaxed"
            and len(node.inputs) == 2)


def _rms_inputs(node, nodes):
    attrs = node.attrs
    if attrs.get("compute_profile", "default") != "default":
        return None
    if node.op == "nn.rms_norm":
        value, weight = (nodes[operand] for operand in node.inputs)
        weight_bias = attrs["weight_bias"]
    elif (node.op == "nn.norm_apply" and attrs["axis"] == -1 and not attrs["use_mean"]
          and attrs["round_before_scale"]):
        value, stats, weight, bias = (nodes[operand] for operand in node.inputs)
        if (stats.op != "nn.norm_stats" or stats.inputs != (value.id,) or stats.attrs["axis"] != -1
                or stats.attrs["use_mean"] or stats.attrs.get("compute_profile", "default") != "default"
                or bias.op != "builtin.splat_const" or bias.attrs["value"] != 0):
            return None
        # The scale operand already includes any offset emitted by decomposition.
        weight_bias = 0.0
    else:
        return None
    shape = _shape(value)
    if len(shape) != 2 or node.type != value.type or _shape(weight) != shape[1:]:
        return None
    return (value, weight), {"epsilon": attrs["epsilon"], "weight_bias": weight_bias}


def _fused(op, node, inputs, attrs, *, node_id=None):
    metadata = {**node.metadata, "formed_by": "FormSm90PdlBackend", "kernel_program_kind": "ordinary"}
    return with_execution_mesh(make_node(op, node_id or node.id, inputs, attrs, metadata),
                               ExecutionMesh.fixed((1,)))


def _immutable_inputs(module):
    """Find weights and external parameters safe to read before dependency wait."""
    immutable = {node.id for node in module.nodes if node.op in {"builtin.weight", "builtin.const"}}
    functions = {function.name: function for function in module.functions}
    callers = defaultdict(list)
    for node in module.nodes:
        if node.op == "builtin.call":
            callers[node.attrs["callee"]].append(node.inputs)
    immutable.update(functions[module.entry].parameters)
    remaining = [(function, callers[name]) for name, function in functions.items()
                 if name != module.entry and callers[name]]
    while True:
        proven = {parameter for function, calls in remaining
                  for parameter, *actuals in zip(function.parameters, *calls, strict=True)
                  if all(actual in immutable for actual in actuals)}
        if proven <= immutable:
            return immutable
        immutable.update(proven)


def _producer(node, nodes):
    # Views and tuple extraction can expose two values from one kernel.
    while node.op in {"builtin.get_item", "tensors.reshape", "tensors.unpack", "tensors.pack"}:
        source = nodes[node.inputs[0]]
        if node.op == "builtin.get_item" and source.op == "builtin.tuple":
            source = nodes[source.inputs[node.attrs["index"]]]
        node = source
    return node


def _can_prefetch_residual(value, residual, parameters, nodes):
    producer = _producer(value, nodes)
    if producer.id == _producer(residual, nodes).id:
        return False
    if residual.id in parameters:
        return True
    pending = list(producer.inputs)
    visited = set(parameters)
    while pending:
        operand = pending.pop()
        if operand == residual.id:
            return True
        if operand not in visited:
            visited.add(operand)
            pending.extend(nodes[operand].inputs)
    return False


def form_sm90_pdl_backend(module: IRModule, *, force: bool = False) -> IRModule:
    if not force and module.metadata.get("sm90_pdl_ordinary_decode") is not True:
        return module
    nodes = module.node_map
    immutable = _immutable_inputs(module)
    scopes = function_node_scopes(module)
    parameters = {node.id: frozenset(function.parameters)
                  for function in module.functions for node in scopes[function.name]}
    uses = Counter(value for function in module.functions for value in (*function.parameters, *function.outputs))
    for node in module.nodes:
        uses.update(node.inputs)

    def removable(*items):
        return all(uses[item.id] == 1 and item.metadata.get("execution_mesh") is None for item in items)

    replacements, removed = {}, set()
    reserved = set(nodes)
    for node in module.nodes:
        if node.metadata.get("execution_mesh") is not None:
            continue
        if node.op == "math.add":
            lhs, rhs = (nodes[operand] for operand in node.inputs)
            for projection, residual in ((lhs, rhs), (rhs, lhs)):
                if not _row_matmul(projection) or not removable(projection):
                    continue
                value, weight = (nodes[operand] for operand in projection.inputs)
                if (weight.id in immutable and _decode_projection(value, weight)
                        and _shape(residual) == _shape(projection) == _shape(node)):
                    prefetch = _can_prefetch_residual(value, residual, parameters.get(node.id, ()), nodes)
                    replacements[node.id] = (_fused(
                        "nn.matmul_residual", node, (value, weight, residual), {"prefetch_residual": prefetch},
                    ),)
                    removed.add(projection.id)
                    break
        elif node.op == "nn.dense_matmul_glu" and node.attrs.get("reduction_order", "relaxed") == "relaxed":
            normalized, gate, up = (nodes[operand] for operand in node.inputs)
            match = _rms_inputs(normalized, nodes)
            if not match or not removable(normalized):
                continue
            rms, attrs = match
            if ({rms[1].id, gate.id, up.id} <= immutable
                    and _decode_projection(rms[0], gate) and _shape(gate) == _shape(up)):
                attrs.update({key: node.attrs[key] for key in ("round_activation", "gate_clamp_max", "up_clamp")
                              if key in node.attrs})
                replacements[node.id] = (_fused("nn.rms_dense_matmul_glu", node, (*rms, gate, up), attrs),)
                removed.add(normalized.id)
        elif node.op == "nn.greedy_sample":
            _match_sm90_lm_head_argmax(nodes, node, replacements, module, removable, immutable, reserved, removed)
            continue
    if not replacements:
        return module
    return verify_module(replace(module, nodes=tuple(
        value for node in module.nodes if node.id not in removed for value in replacements.get(node.id, (node,))
    )))


def _match_sm90_lm_head_argmax(nodes, node, replacements, module, removable, immutable, reserved, removed):
    logits = nodes[node.inputs[0]]
    if logits.id in replacements or not _shape(logits, DType.FLOAT32):
        return
    projection = logits
    if logits.op == "tensors.cast":
        projection = nodes[logits.inputs[0]]
        if (module.metadata.get("floating_point_contract") == "strict"
                or logits.attrs.get("rounding_contract") == "preserve"
                or projection.attrs.get("output_data_type") is not None
                or not removable(projection) or not _shape(projection)):
            return
    if not _row_matmul(projection):
        return
    normalized, weight = (nodes[operand] for operand in projection.inputs)
    match = _rms_inputs(normalized, nodes)
    if not match or not removable(normalized):
        return
    rms, attrs = match
    if not {rms[1].id, weight.id} <= immutable or not _decode_projection(rms[0], weight):
        return
    fused_id = f"{projection.id}_argmax"
    while fused_id in reserved:
        fused_id += "_"
    reserved.add(fused_id)
    fused = _fused("nn.rms_lm_head_argmax", projection, (*rms, weight), attrs, node_id=fused_id)
    replacements[logits.id] = (
        fused, make_node("builtin.get_item", logits.id, (fused,), {"index": 0}, logits.metadata),
    )
    replacements[node.id] = (make_node("builtin.get_item", node.id, (fused,), {"index": 1}, node.metadata),)
    removed.add(normalized.id)
    if projection is not logits:
        removed.add(projection.id)


__all__ = ["form_sm90_pdl_backend"]
