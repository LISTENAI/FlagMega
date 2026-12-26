# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Form grouped PLE operations and fold short-convolution residuals."""

from collections import defaultdict
from dataclasses import replace

from flagmega.ir import DimVar, DType, IRModule, TensorType, verify_module
from flagmega.ir.fusion.op_fusion import has_ops
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, node_execution_mesh
from flagmega.ir.types.distributed_inference import all_broadcast
from flagmega.rules.neutral.helpers.utility import make_node


def _shape(node):
    if not isinstance(node.type, TensorType) or node.type.dtype != DType.FLOAT32:
        return ()
    shape = node.type.shape
    if all(dim.is_fixed for dim in shape):
        return tuple(dim.fixed_value for dim in shape)
    if (isinstance(shape[0], DimVar) and shape[0].minimum is not None and shape[0].minimum >= 2
            and shape[0].maximum is not None and all(dim.is_fixed for dim in shape[1:])):
        return (shape[0], *(dim.fixed_value for dim in shape[1:]))
    return ()


def _uncast(node, nodes):
    while node.op == "tensors.cast" and node.type == nodes[node.inputs[0]].type and _shape(node):
        node = nodes[node.inputs[0]]
    return node


def _constant(node):
    if node.op in {"builtin.scalar_const", "builtin.splat_const"}:
        return node.attrs["value"]
    return None


def _grouped_norm(node, nodes):
    product = _uncast(node, nodes)
    if product.op != "math.mul" or len(_shape(product)) != 3:
        return None
    norm, affine = (nodes[name] for name in product.inputs)
    if affine.op == "nn.norm_apply":
        norm, affine = affine, norm
    if norm.op != "nn.norm_apply":
        return None
    value, stats, scale, bias = (nodes[name] for name in norm.inputs)
    shape = _shape(value)
    if (shape and isinstance(shape[0], DimVar) and affine.op == "tensors.broadcast_to"
            and not has_ops(affine.attrs)):
        affine = nodes[affine.inputs[0]]
    if (len(shape) != 3 or shape != _shape(product)
            or _shape(affine) not in {(1, *shape[1:]), shape}
            or stats.op != "nn.norm_stats" or stats.inputs != (value.id,)
            or stats.attrs.keys() != {"axis", "use_mean"}
            or any(op.attrs["axis"] not in (-1, 2) or op.attrs["use_mean"] for op in (norm, stats))
            or norm.attrs.get("input_dtype", "float32") != "float32"
            or norm.attrs.get("output_dtype", "float32") != "float32"
            or norm.attrs.get("compute_profile", "default") != "default"
            or norm.attrs.get("math_mode", "fast") != "fast"
            or _constant(scale) != 1.0 or _constant(bias) != 0.0):
        return None
    return value, affine, norm.attrs["epsilon"]


def _grouped_gate(node, nodes):
    if node.op != "nn.ple_gate" or len(_shape(node)) != 2:
        return None
    score = nodes[node.inputs[0]]
    if score.op != "math.mul":
        return None
    left, right = (nodes[name] for name in score.inputs)

    def coefficient(value):
        if (isinstance(_shape(node)[0], DimVar) and value.op == "tensors.broadcast_to"
                and not has_ops(value.attrs)):
            value = nodes[value.inputs[0]]
        return _constant(value)

    if coefficient(left) is not None:
        left, right = right, left
    dot_scale = coefficient(right)
    dot = _uncast(left, nodes)
    if (dot_scale is None or dot.op != "math.reduce_sum"
            or dot.attrs["axes"] not in ((-1,), (2,)) or dot.attrs["keep_dims"]):
        return None
    product = _uncast(nodes[dot.inputs[0]], nodes)
    if product.op != "math.mul":
        return None
    key = _grouped_norm(nodes[product.inputs[0]], nodes)
    query = _grouped_norm(nodes[product.inputs[1]], nodes)
    if key is None or query is None or _shape(key[0]) != _shape(query[0]):
        return None
    return make_node("nn.ple_grouped_gate", node.id, (key[0], query[0], key[1], query[1]), {
        "key_epsilon": key[2], "query_epsilon": query[2], "dot_scale": dot_scale,
    }, node.metadata)


def _broadcast_source(node, nodes, shape, view_shape, source_shape):
    if node.op == "tensors.broadcast_to" and _shape(node) == shape:
        view = nodes[node.inputs[0]]
        if view.op == "tensors.reshape" and _shape(view) == view_shape:
            source = nodes[view.inputs[0]]
            if _shape(source) == source_shape:
                return source
    return None


def _gated_norm(node, nodes):
    if node.op != "tensors.reshape" or len(_shape(node)) != 2:
        return None
    norm = _grouped_norm(nodes[node.inputs[0]], nodes)
    if norm is None:
        return None
    view, scale, epsilon = norm
    if view.op != "tensors.reshape":
        return None
    batch, groups, width = shape = _shape(view)
    raw = nodes[view.inputs[0]]
    if raw.op != "tensors.reshape" or _shape(raw) != _shape(node) or _shape(raw) != (batch, groups * width):
        return None
    product = nodes[raw.inputs[0]]
    if product.op != "math.mul" or _shape(product) != shape:
        return None
    left, right = (nodes[name] for name in product.inputs)
    for gate_view, value_view in ((left, right), (right, left)):
        gate = _broadcast_source(gate_view, nodes, shape, (batch, groups, 1), (batch, groups))
        if gate is None:
            continue
        value = _broadcast_source(value_view, nodes, shape, (batch, 1, width), (batch, width))
        if value is None and value_view.op == "tensors.reshape" and _shape(value_view) == shape:
            concat = nodes[value_view.inputs[0]]
            if (concat.op == "tensors.concat" and concat.attrs["axis"] in (-1, 1)
                    and len(concat.inputs) == groups and len(set(concat.inputs)) == 1):
                candidate = nodes[concat.inputs[0]]
                if _shape(candidate) == (batch, width):
                    value = candidate
        if value is not None:
            return raw, gate, value, scale, epsilon
    return None


def _fold_residual_epilogues(module):
    nodes = module.node_map
    positions = {node.id: index for index, node in enumerate(module.nodes)}
    users = defaultdict(list)
    for node in module.nodes:
        for name in node.inputs:
            users[name].append(node)
    outputs = {name for fn in module.functions for name in fn.outputs}
    projections = {"builtin.get_item", "tensors.get_item"}
    replacements = {}
    removed = set()

    for conv in module.nodes:
        if conv.op != "nn.ple_short_conv" or conv.id in outputs:
            continue
        if any(user.op not in projections for user in users[conv.id]):
            continue
        result_projections = [user for user in users[conv.id] if user.attrs["index"] == 0]
        if len(result_projections) != 1:
            continue
        result, = result_projections
        result_type = result.type
        if not isinstance(result_type, TensorType) and not all_broadcast(result_type):
            continue

        current = result
        residuals = []
        chain = []
        while current.id not in outputs and len(users[current.id]) == 1:
            addition, = users[current.id]
            if addition.op != "math.add":
                break
            lhs, rhs = addition.inputs
            other = rhs if lhs == current.id else lhs
            if nodes[other].type != result_type or positions[other] >= positions[conv.id]:
                break
            residuals.append(other)
            chain.append(addition.id)
            current = addition

        if residuals:
            replacements[conv.id] = replace(conv, inputs=(*conv.inputs, *residuals))
            replacements[result.id] = replace(result, id=current.id, metadata=current.metadata)
            removed.update(chain)

    if not replacements:
        return module
    return verify_module(replace(module, nodes=tuple(
        replacements.get(node.id, node) for node in module.nodes if node.id not in removed
    )))


def _fuse_gated_convolution(module):
    nodes = module.node_map
    use_counts = defaultdict(int)
    for node in module.nodes:
        for value in node.inputs:
            use_counts[value] += 1
    for function in module.functions:
        for value in function.outputs:
            use_counts[value] += 1

    replaced = {}
    dead = set()
    for conv in module.nodes:
        if conv.op != "nn.ple_short_conv" or len(conv.inputs) != 5:
            continue
        normalized, history, weight, gated, residual = conv.inputs
        norm, raw = nodes[normalized], nodes[gated]
        if (norm.op != "builtin.get_item" or raw.op != "builtin.get_item"
                or norm.attrs["index"] != 1 or raw.attrs["index"] != 0 or norm.inputs != raw.inputs):
            continue
        producer = nodes[norm.inputs[0]]
        shape = _shape(norm)
        if (producer.op != "nn.ple_gated_norm" or not shape or not isinstance(shape[0], DimVar)
                or use_counts[normalized] != 1 or use_counts[gated] != 1 or use_counts[producer.id] != 2):
            continue
        gate, value, scale = producer.inputs
        replaced[conv.id] = make_node(
            "nn.ple_gated_short_conv", conv.id, tuple(nodes[arg] for arg in
                (value, history, weight, gate, scale, residual)),
            {**conv.attrs, **producer.attrs}, conv.metadata,
        )
        dead.update((normalized, gated, producer.id))
    if not replaced:
        return module
    return verify_module(replace(module, nodes=tuple(
        replaced.get(node.id, node) for node in module.nodes if node.id not in dead
    )))


def _matchable_ple_nodes(module, prefill):
    return (node for node in module.nodes if prefill or not any(isinstance(dim, DimVar) for dim in _shape(node)))


def form_parallel_ple(module, *, prefill=False):
    """Replace exact PLE subgraphs while retaining the input compiler stage."""
    nodes = module.node_map
    positions = {node.id: index for index, node in enumerate(module.nodes)}
    users = defaultdict(set)
    for node in module.nodes:
        for name in node.inputs:
            users[name].add(node.id)
    parameters = {name for fn in module.functions for name in fn.parameters}
    outputs = {name for fn in module.functions for name in fn.outputs}
    replacements = {}
    dead_candidates = set()
    occupied = set(nodes)

    def ancestors(ids, *, retained):
        pending = list(ids)
        seen = parameters | set(retained)
        result = set()
        while pending:
            name = pending.pop()
            if name not in seen and nodes[name].effect.is_pure:
                seen.add(name)
                result.add(name)
                pending.extend(nodes[name].inputs)
        return result

    for node in _matchable_ple_nodes(module, prefill):
        if gate := _grouped_gate(node, nodes):
            replacements[node.id] = (gate,)
            dead_candidates.update(ancestors(node.inputs, retained=gate.inputs))
            continue
        match = _gated_norm(node, nodes)
        if match is None:
            continue
        raw, gate, value, scale, epsilon = match
        if raw.id in replacements:
            continue
        # The affine scale can be defined after the raw gate product. Only move
        # the raw output past users that disappear with this normalization.
        internal = ancestors(node.inputs, retained=(gate.id, value.id, scale.id))
        pending = [name for name in users[raw.id] if positions[name] < positions[node.id]]
        visited = {node.id}
        while pending:
            name = pending.pop()
            if name in visited:
                continue
            if name not in internal or name in outputs:
                break
            visited.add(name)
            pending.extend(users[name])
        else:
            name = None
        if name is not None:
            continue
        ident = f"{node.id}.ple_gated_norm"
        while ident in occupied:
            ident += "_"
        occupied.add(ident)
        fused = make_node("nn.ple_gated_norm", ident, (gate, value, scale), {"epsilon": epsilon}, node.metadata)
        replacements[raw.id] = ()
        replacements[node.id] = (
            fused,
            make_node("builtin.get_item", raw.id, (fused,), {"index": 0}, raw.metadata),
            make_node("builtin.get_item", node.id, (fused,), {"index": 1}, node.metadata),
        )
        dead_candidates.update(internal)

    if not replacements:
        return _fold_residual_epilogues(module)
    rewritten = (new for node in module.nodes for new in replacements.get(node.id, (node,)))
    live = parameters | outputs
    result = []
    for node in reversed(tuple(rewritten)):
        if node.id in live or node.id not in dead_candidates or node.id in replacements:
            result.append(node)
            live.update(node.inputs)
    formed = verify_module(replace(module, nodes=tuple(reversed(result))))
    folded = _fold_residual_epilogues(formed)
    return _fuse_gated_convolution(folded) if prefill else folded


def mark_parallel_ple_domains(module: IRModule) -> IRModule:
    short_convs = {node.id for node in module.nodes if node.op in {"nn.ple_short_conv", "nn.ple_gated_short_conv"}}
    residuals = {node.id for node in module.nodes if node.op == "builtin.get_item"
                 and node.attrs["index"] == 0 and node.inputs[0] in short_convs}
    warps = {"nn.ple_grouped_gate": 8, "nn.ple_gated_norm": 8, "nn.ple_short_conv": 4,
             "nn.ple_gated_short_conv": 8}
    updated = []
    for node in module.nodes:
        add = (node.op == "math.add" or (node.op == "math.vectorized_binary" and
                                        node.attrs.get("binary_op") == "add"))
        residual = add and node.effect.is_pure and any(name in residuals for name in node.inputs)
        if residual:
            residuals.add(node.id)
        if (node.op in warps or residual) and node_execution_mesh(node) is None:
            metadata = {**node.metadata, "execution_mesh": ExecutionMesh.dynamic().to_data(),
                        "kernel_program_kind": "ordinary"}
            if node.op in warps:
                metadata.setdefault("kernel_num_warps", warps[node.op])
            node = replace(node, metadata=metadata)
        updated.append(node)
    return replace(module, nodes=tuple(updated))
