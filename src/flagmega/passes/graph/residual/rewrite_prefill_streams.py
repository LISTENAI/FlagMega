# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Use BF16 storage at opt-in prefill HC stream boundaries."""

from collections import Counter
from dataclasses import replace

from flagmega.ir import DType, NoneType, TensorType, TupleType, verify_module
from flagmega.ir.core.graph_walk import callee_first_functions, function_nodes
from flagmega.rules.neutral.helpers.utility import make_node


def _stream_argument_views(nodes, value):
    while nodes[value].op == "tensors.reshape":
        yield value
        value = nodes[value].inputs[0]
    yield value


def _stream_arguments(module, stream_parameters):
    for node in module.nodes:
        if node.op == "builtin.call":
            callee = module.function_map[node.attrs["callee"]]
            yield from ((value, parameter) for value, parameter in zip(node.inputs, callee.parameters, strict=True)
                        if parameter in stream_parameters)


def _ple_stream_views(nodes):
    views = set()
    for node in nodes.values():
        if node.op == "nn.ple_short_conv":
            inputs = node.inputs[3:]
        else:
            continue
        for value in inputs:
            while value not in views:
                views.add(value)
                producer = nodes[value]
                if producer.op not in {"tensors.reshape", "tensors.broadcast_to"}:
                    break
                value = producer.inputs[0]
    return views


def _bf16_broadcast_parameters(module, original, ple_views):
    # A BF16 broadcast into a reusable callee needs no FP32 storage,
    # even when the callee reaches its first norm through an adapter.
    parameters = set()
    for node in module.nodes:
        if node.op != "builtin.call":
            continue
        for value, parameter in zip(node.inputs, module.function_map[node.attrs["callee"]].parameters, strict=True):
            source = original[list(_stream_argument_views(original, value))[-1]]
            if (source.op == "tensors.broadcast_to" and isinstance(source.type, TensorType)
                    and source.type.dtype == DType.FLOAT32 and original[source.inputs[0]].type.dtype == DType.BFLOAT16
                    and parameter not in ple_views):
                parameters.add(parameter)
    return parameters


def narrow_prefill_streams(module):
    original = module.node_map
    functions = module.function_map
    ple_views = _ple_stream_views(original)
    stream_parameters = {
        node.inputs[0] for node in module.nodes
        if node.op == "nn.hc_pre_norm" and isinstance(original[node.inputs[0]].type, TensorType)
        and original[node.inputs[0]].type.dtype == DType.FLOAT32
    } - set(functions[module.entry].parameters) - ple_views
    stream_parameters.update(_bf16_broadcast_parameters(module, original, ple_views))
    outputs = {value for function in module.functions for value in function.outputs}
    ple_outputs = {
        node.id for node in module.nodes
        if node.op in {"builtin.get_item", "tensors.get_item"} and node.attrs["index"] == 0
        and original[node.inputs[0]].op == "nn.ple_short_conv"
    }
    stream_parameters -= {
        parameter for value, parameter in _stream_arguments(module, stream_parameters)
        if any(view in ple_outputs for view in _stream_argument_views(original, value))
    }
    stream_views = {
        view for value, _ in _stream_arguments(module, stream_parameters)
        for view in _stream_argument_views(original, value)
    } - ple_views
    occupied = set(original)
    rewritten = dict(original)
    result = []
    emitted = set()

    def convert(node, dtype, casts):
        if node.type.dtype == dtype:
            return node
        key = (node.id, dtype)
        if key not in casts:
            name = f"{node.id}.stream_{dtype.value}"
            while name in occupied:
                name += "_"
            occupied.add(name)
            casts[key] = make_node("tensors.cast", name, (node,), {"dtype": dtype}, {})
            result.append(casts[key])
        return casts[key]

    for function in callee_first_functions(module):
        casts = {}
        for node in function_nodes(module, function):
            if node.id in emitted:
                continue
            emitted.add(node.id)
            inputs = tuple(rewritten[value] for value in node.inputs)
            if node.id in stream_parameters and node.id in function.parameters:
                node = replace(node, type=replace(node.type, dtype=DType.BFLOAT16))
            elif node.op == "builtin.call":
                callee = functions[node.attrs["callee"]]
                inputs = tuple(convert(arg, rewritten[param].type.dtype, casts) if arg.type != rewritten[param].type
                               else arg for arg, param in zip(inputs, callee.parameters, strict=True))
                outputs = tuple(rewritten[value].type for value in callee.outputs)
                node = replace(node, inputs=tuple(arg.id for arg in inputs),
                               type=outputs[0] if len(outputs) == 1 else TupleType(outputs))
            elif (node.op == "tensors.broadcast_to" and node.id in stream_views and node.id not in outputs
                  and inputs[0].type.dtype == DType.BFLOAT16 and node.type.dtype == DType.FLOAT32):
                node = make_node(node.op, node.id, inputs, {**node.attrs, "output_dtype": DType.BFLOAT16.value},
                                 node.metadata)
            elif (node.op == "nn.ple_grouped_gate"
                  or ((node.op == "tensors.reshape" and node.id not in outputs or node.op == "builtin.get_item")
                      and inputs[0].type != original[node.inputs[0]].type)):
                node = make_node(node.op, node.id, inputs, node.attrs, node.metadata)
            elif node.op == "nn.ple_gated_short_conv":
                node = make_node(node.op, node.id, inputs, {**node.attrs, "output_dtype": "bfloat16"}, node.metadata)
            elif node.id not in ple_views and (
                node.op == "nn.hyper_inject"
                or (node.op == "nn.hc_pre_norm" and (len(inputs) == 4 or isinstance(inputs[1].type, NoneType)))
            ):
                base, *operands = inputs
                node = make_node(node.op, node.id, (convert(base, DType.BFLOAT16, casts), *operands),
                                 node.attrs, node.metadata)
            else:
                # Operations outside the stream chain retain their original arithmetic.
                node = replace(node, inputs=tuple(
                    arg.id if arg.type == original[value].type else convert(arg, original[value].type.dtype, casts).id
                    for value, arg in zip(node.inputs, inputs, strict=True)
                ))
            rewritten[node.id] = node
            result.append(node)
    return verify_module(replace(module, nodes=tuple(result)))


def bound_prefill_taps(module, window):
    """Resize captured HC8 rows through local function results and the tap concatenation."""
    original = module.node_map
    entry = module.function_map[module.entry]
    taps_index = -1 if module.metadata.get("prefill_taps_only") else -2
    taps = original[entry.outputs[taps_index]]
    if taps.op != "tensors.concat" or taps.attrs["axis"] != 1:
        return module
    captures = {
        node.id for node in module.nodes if node.op == "nn.hc8_up_collapse" and node.attrs.get("capture_tap")
    }
    for value in taps.inputs:
        field = original[value]
        if field.op not in {"builtin.get_item", "tensors.get_item"}:
            return module
        call = original[field.inputs[0]]
        if call.op != "builtin.call":
            return module
        callee = module.function_map[call.attrs["callee"]]
        output = original[callee.outputs[field.attrs["index"]]]
        if output.op not in {"builtin.get_item", "tensors.get_item"} or output.attrs["index"] != 1:
            return module
        producer = original[output.inputs[0]]
        if producer.id not in captures:
            return module

    rewritten = {}
    for function in callee_first_functions(module):
        for node in function_nodes(module, function):
            if node.id in rewritten:
                continue
            inputs = tuple(rewritten[value] for value in node.inputs)
            if node.id in captures:
                node = make_node(node.op, node.id, inputs, {**node.attrs, "tap_window": window}, node.metadata)
            elif node.op == "builtin.call":
                callee = module.function_map[node.attrs["callee"]]
                results = tuple(rewritten[value].type for value in callee.outputs)
                node = replace(node, type=results[0] if len(results) == 1 else TupleType(results))
            elif any(arg.type != original[arg.id].type for arg in inputs):
                if node.op not in {"builtin.get_item", "tensors.get_item", "tensors.concat"}:
                    return module
                node = make_node(node.op, node.id, inputs, node.attrs, node.metadata)
            rewritten[node.id] = node
    return verify_module(replace(
        module, nodes=tuple(rewritten.get(node.id, node) for node in module.nodes),
        metadata={**module.metadata, "prefill_tap_window": window},
    ))


def stripe_prefill_ple_keys(module):
    """Project independent PLE groups in order to bound the FP32 key live set."""
    original = module.node_map
    uses = Counter(value for node in module.nodes for value in node.inputs)
    uses.update(value for function in module.functions for value in function.outputs)
    occupied = set(original)
    inserts = {}
    dead = set()

    def temporary(op, name, inputs, attrs):
        while name in occupied:
            name += "_"
        occupied.add(name)
        return make_node(op, name, inputs, attrs, {})

    for node in module.nodes:
        if node.op != "nn.ple_grouped_gate":
            continue
        key, query, key_scale, query_scale = (original[value] for value in node.inputs)
        if key.op != "tensors.reshape" or uses[key.id] != 1:
            continue
        projection = original[key.inputs[0]]
        if projection.op != "nn.fp32_router_logits" or uses[projection.id] != 1:
            continue
        rows, groups, width = key.type.shape
        if rows.is_fixed or rows.maximum < 8192 or groups.fixed_value < 2 or width.fixed_value % 128:
            continue
        activation, weights = (original[value] for value in projection.inputs)
        stripe = []
        scores = []
        for group in range(groups.fixed_value):
            prefix = f"{node.id}.group_{group}"
            begin = group * width.fixed_value
            sliced_weight = temporary(
                "tensors.slice", f"{prefix}.weight", (weights,),
                {"starts": (begin,), "ends": (begin + width.fixed_value,), "axes": (0,)},
            )
            projected = temporary(
                projection.op, f"{prefix}.projection", (activation, sliced_weight), projection.attrs,
            )
            key_view = temporary(
                "tensors.reshape", f"{prefix}.key", (projected,), {"shape": (rows, 1, width)},
            )
            gate_inputs = tuple(
                temporary(
                    "tensors.slice", f"{prefix}.{name}", (value,),
                    {"starts": (group,), "ends": (group + 1,), "axes": (1,)},
                )
                for name, value in (("query", query), ("key_scale", key_scale), ("query_scale", query_scale))
            )
            score = temporary(node.op, f"{prefix}.score", (key_view, *gate_inputs), node.attrs)
            stripe.extend((sliced_weight, projected, key_view, *gate_inputs, score))
            scores.append(score)
        inserts[node.id] = (*stripe, make_node("tensors.concat", node.id, tuple(scores), {"axis": 1}, node.metadata))
        dead.update((key.id, projection.id))
    if not dead:
        return module
    return verify_module(replace(module, nodes=tuple(
        item for node in module.nodes if node.id not in dead for item in inserts.get(node.id, (node,))
    )))


def fuse_prefill_expert_norm(module, *, combine_in_norm=False):
    """Bring the preceding routed MLP into the reusable decoder's residual norm."""
    original = module.node_map
    uses = Counter(value for node in module.nodes for value in node.inputs)
    uses.update(value for function in module.functions for value in function.outputs)
    callers = {}
    for node in module.nodes:
        if node.op == "builtin.call":
            callers.setdefault(node.attrs["callee"], []).append(node)

    inserts = {}
    replacements = {}
    dead = set()
    functions = []
    for function in module.functions:
        body = function_nodes(module, function)
        norms = [
            node for node in body if node.op == "nn.hc_pre_norm"
            and len(node.inputs) == 4 and node.inputs[1] in function.parameters
            and original[node.inputs[0]].type.dtype == DType.BFLOAT16
        ]
        decoder_calls = callers.get(function.name, ())
        if len(norms) != 1 or not decoder_calls:
            functions.append(function)
            continue
        norm, = norms
        delta = norm.inputs[1]
        delta_index = function.parameters.index(delta)
        previous = tuple(original[call.inputs[delta_index]] for call in decoder_calls)
        if uses[delta] != 1 or any(call.op != "builtin.call" or uses[call.id] != 1 for call in previous):
            functions.append(function)
            continue
        producer_names = {call.attrs["callee"] for call in previous}
        if len(producer_names) != 1:
            functions.append(function)
            continue
        producer = module.function_map[next(iter(producer_names))]
        if len(producer.outputs) != 1 or not producer.attrs.get("reusable"):
            functions.append(function)
            continue
        epilogue = original[producer.outputs[0]]
        if (epilogue.op != "nn.gated_residual_inject" or epilogue.attrs.get("gate_reduction") != "precomputed"
                or len(epilogue.inputs) != 7 or original[epilogue.inputs[0]].op != "builtin.none"
                or original[epilogue.inputs[3]].type.dtype not in (DType.FLOAT32, DType.BFLOAT16)
                or original[epilogue.inputs[4]].op != "nn.routed_experts_nvfp4_grouped"):
            functions.append(function)
            continue

        # Put both sides in one call frame so the planner can release route parts
        # immediately after the fused norm, before the attention allocations.
        producer_body = function_nodes(module, producer)
        prefix = function.name + ".prev_mlp."
        cloned = {}
        for node in producer_body:
            if node.id == epilogue.id:
                continue
            cloned[node.id] = replace(
                node, id=prefix + node.id, inputs=tuple(cloned[value].id for value in node.inputs),
                metadata={**node.metadata, **({"function_parameter": function.name}
                          if node.id in producer.parameters else {})},
            )
        streams, _, weight, gate = (original[value] for value in norm.inputs)
        logit, shared, parts, scores = (cloned[epilogue.inputs[i]] for i in (1, 3, 4, 6))
        if combine_in_norm:
            injection = (parts, scores)
            inserts[norm.id] = tuple(cloned.values())
        else:
            routed = make_node("nn.routed_experts_combine", prefix + "combine", (parts, scores), {}, {})
            injection = (routed,)
            inserts[norm.id] = (*cloned.values(), routed)
        replacements[norm.id] = make_node(
            norm.op, norm.id, (streams, shared, weight, gate, logit, *injection), norm.attrs, norm.metadata,
        )
        functions.append(replace(function, parameters=(
            *function.parameters[:delta_index], *function.parameters[delta_index + 1:],
            *(cloned[value].id for value in producer.parameters),
        )))
        for call, mlp in zip(decoder_calls, previous, strict=True):
            replacements[call.id] = replace(call, inputs=(
                *call.inputs[:delta_index], *call.inputs[delta_index + 1:], *mlp.inputs,
            ))
            dead.add(mlp.id)
        dead.add(delta)

    if not replacements:
        return module
    return verify_module(replace(
        module, functions=tuple(functions),
        nodes=tuple(
            item for node in module.nodes if node.id not in dead
            for item in (*inserts.get(node.id, ()), replacements.get(node.id, node))
        ),
        metadata={**module.metadata, "sm120_prefill_expert_norm_fused": True},
    ))
