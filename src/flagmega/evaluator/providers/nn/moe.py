# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference evaluation for moe operators."""

from __future__ import annotations

from dataclasses import replace

from flagmega.evaluator.providers.tensor_helpers import scaled_projection
from flagmega.ir.core.model import Node
from flagmega.ir.formats.block_scaled import (
    Q8_1_RNE_HP,
    block_scaled_linear,
    ggml_q8_1_dequantize,
    ggml_q8_1_hp_dequantize,
)
from flagmega.ir.formats.quantized import block_elements, native_linear
from flagmega.ir.ops.math.matmul import MatMul
from flagmega.ir.ops.nn.moe.sparse_experts_combine import evaluate_combine
from flagmega.ir.ops.nn.moe.sparse_experts_common import element_type, pack_result, unpack_value, validate_expert_ids
from flagmega.ir.ops.nn.moe.sparse_experts_down import evaluate_down
from flagmega.ir.ops.nn.moe.sparse_experts_gate_up import evaluate_gate_up
from flagmega.ir.ops.nn.moe.staged_routing import StagedRouting
from flagmega.ir.types.distributed_inference import tensor_of


def evaluate_partitioned_sparse_experts_down(cls, node, arguments, context):
    values = {parameter.name: parameter.read(arguments) for parameter in cls.input_parameters}
    activation = unpack_value(values["activations"], context.types[node.inputs[0]])
    ids, weights = values["router_expert_ids"], values["down_weight"]
    validate_expert_ids(ids, weights.shape[0])
    p, t, r, h = weights.shape[1], activation.shape[0], activation.shape[1], weights.shape[2]
    result = activation.new_empty((p, t, r, h), dtype=context.torch.float32)
    dtype = context.torch_dtype(element_type(tensor_of(context.types[node.inputs[0]]).dtype))
    for partition in range(p):
        for token in range(t):
            for route in range(r):
                expert = int(ids[token, route])
                projected = scaled_projection(activation[token, route, partition], weights[expert, partition],
                    values["down_input_scale"][expert], values["down_proj_scale"][expert, partition],
                    block_n=node.attrs["weight_block_n"], block_k=node.attrs["weight_block_k"],
                    activation_quantization=node.attrs.get("activation_quantization", "dynamic_fp8"))
                if node.attrs["round_projection"]:
                    projected = projected.to(dtype).float()
                result[partition, token, route] = projected
    return pack_result(result, node.type, context)


def evaluate_routed_bank_down(cls, node, arguments, context):
    value, ids, bank, scores = arguments
    torch = context.torch
    encoding = node.attrs["weight_encoding"]
    block = block_elements(encoding)
    mode = node.attrs["activation_quantization"]
    scale = value.new_ones((bank.shape[1], value.shape[1] // block))
    result = []
    for activations, route_ids, route_scores in zip(
        value.reshape(*ids.shape, -1), ids, scores, strict=True,
    ):
        total = None
        for activation, expert, score in zip(activations, route_ids, route_scores, strict=True):
            down = block_scaled_linear(
                activation.unsqueeze(0), bank[int(expert)], scale, block_n=1, block_k=block,
                output_dtype=torch.float32, weight_encoding=encoding, activation_quantization=mode,
            )
            weighted = down * score
            total = weighted if total is None else total + weighted
        result.append(total)
    return torch.cat(result, dim=0)


def evaluate_routed_bank_gate_up(cls, node, arguments, context):
    value, ids, gate, up = arguments
    torch = context.torch
    mode = node.attrs["activation_quantization"]
    if mode in ("ggml_q8_1_fp32", "ggml_q8_1"):
        value = ggml_q8_1_dequantize(value, fp32=mode == "ggml_q8_1_fp32")
    elif mode == Q8_1_RNE_HP:
        value = ggml_q8_1_hp_dequantize(value)
    encoding = node.attrs["weight_encoding"]
    rows = gate.shape[1]
    def project(activation, weight):
        if mode != "ggml_q8_1_ds4":
            return native_linear(activation, weight, encoding)
        block = block_elements(encoding)
        scale = activation.new_ones((weight.shape[0], activation.shape[1] // block))
        return block_scaled_linear(activation, weight, scale, block_n=1, block_k=block,
                                   weight_encoding=encoding, activation_quantization=mode)

    output = []
    for activation, route_ids in zip(value.split(1), ids, strict=True):
        chosen = route_ids.long()
        gate_values, up_values = (
            project(activation, bank.index_select(0, chosen).flatten(0, 1)).reshape(-1, rows)
            for bank in (gate, up)
        )
        output.append(torch.nn.functional.silu(gate_values) * up_values)
    return torch.cat(output, dim=0)


def evaluate_router_staged_top_k(cls, node, arguments, context):
    logits = MatMul.evaluate(replace(node, attrs={"transpose_a": False, "transpose_b": True}), arguments, context)
    return StagedRouting.evaluate(replace(node, attrs=node.attrs["routing"]), (logits, None), context)


def evaluate_sparse_experts(cls, node, arguments, context):
    values = {parameter.name: parameter.read(arguments) for parameter in cls.input_parameters}
    operands = tuple(Node(name, "builtin.var", (), context.types[name]) for name in node.inputs)
    dispatch, gate, down, combine = cls.stage_calls(operands, node.attrs, name=node.id)
    values["dispatched"] = (
        values["q"].unsqueeze(1).expand(-1, values["router_expert_ids"].shape[1], *values["q"].shape[1:])
    )
    values["activations"] = evaluate_gate_up(values, dispatch.type, gate.type, gate.attrs,
                                             context)
    projected = evaluate_down(values, gate.type, down.type, down.attrs, context)
    from flagmega.ir.ops.nn.moe.sparse_experts_combine import evaluate_combine
    return evaluate_combine(projected, values["router_expert_weights"], down.type, combine.type, combine.attrs, context)


def evaluate_sparse_experts_combine(cls, node, arguments, context):
    return evaluate_combine(arguments[0], arguments[1], context.types[node.inputs[0]], node.type, node.attrs, context)


def evaluate_sparse_experts_dispatch(cls, node, arguments, context):
    value, ids = arguments
    return value.unsqueeze(1).expand(value.shape[0], ids.shape[1], *value.shape[1:]).contiguous()


def evaluate_sparse_experts_down(cls, node, arguments, context):
    values = {parameter.name: parameter.read(arguments) for parameter in cls.input_parameters}
    return evaluate_down(values, context.types[cls.activations.read(node.inputs)], node.type, node.attrs, context)


def evaluate_sparse_experts_gate_up(cls, node, arguments, context):
    values = {parameter.name: parameter.read(arguments) for parameter in cls.input_parameters}
    return evaluate_gate_up(values, context.types[cls.dispatched.read(node.inputs)], node.type, node.attrs, context)


def evaluate_staged_routing(cls, node, arguments, context):
    logits = cls.value.read(arguments)
    bias = cls.bias.read(arguments)
    axis, k = int(node.attrs["axis"]), int(node.attrs["k"])
    scores = logits.float()
    if node.attrs["scoring"] == "softmax":
        if node.attrs.get("arithmetic") == "exp_grouped_reciprocal":
            scores = context.torch.exp(scores - scores.amax(dim=axis, keepdim=True))
            padded = context.torch.nn.functional.pad(scores, (0, max(0, 8 - scores.shape[-1])))
            groups = padded.reshape(*padded.shape[:-1], padded.shape[-1] // 8, 8)
            total = context.torch.zeros_like(groups[..., 0])
            for column in range(8):
                total = total + groups[..., column]
            lanes = context.torch.arange(total.shape[-1], device=total.device)
            mask = total.shape[-1] // 2
            while mask:
                total = total + total.index_select(-1, lanes ^ mask)
                mask //= 2
            scores = scores * (1. / total[..., :1])
        else:
            scores = context.torch.softmax(scores, dim=axis)
    elif node.attrs.get("arithmetic", "standard") == "tanh_scaled_reciprocal":
        scores = context.torch.tanh(scores * 0.5) * 0.5 + 0.5
    else:
        scores = context.torch.sigmoid(scores)
    choice = scores if bias is None else scores + bias.float()
    order = context.torch.argsort(choice, dim=axis, descending=True, stable=True).narrow(axis, 0, k)
    selected = scores.gather(axis, order)
    weights = selected
    if node.attrs.get("arithmetic") == "exp_grouped_reciprocal":
        total = context.torch.zeros_like(selected[..., :1])
        for index in range(k):
            total = total + selected[..., index:index + 1]
        scale = float(node.attrs["scaling"])
        if node.attrs["normalize"]:
            scale = context.torch.full_like(total, scale) / context.torch.where(total > 0., total, 1.)
        return weights * scale, order.to(getattr(context.torch, node.attrs["index_dtype"]))
    if node.attrs.get("arithmetic", "standard") == "tanh_scaled_reciprocal":
        # Descending butterfly over a zero-padded power-of-two tile.
        # CPU tanh is diagnostic; the CUDA contract uses libdevice tanhf.
        total = context.torch.nn.functional.pad(selected, (0, (1 << (k - 1).bit_length()) - k))
        while total.shape[-1] > 1:
            half = total.shape[-1] // 2
            total = total[..., :half] + total[..., half:]
        scale = float(node.attrs["scaling"])
        if node.attrs["normalize"]:
            scale = context.torch.full_like(total, scale) / (total + 1e-20)
        return weights * scale, order.to(getattr(context.torch, node.attrs["index_dtype"]))
    if node.attrs["normalize"]:
        weights = weights / weights.sum(dim=axis, keepdim=True)
    weights = weights * float(node.attrs["scaling"])
    return weights, order.to(getattr(context.torch, node.attrs["index_dtype"]))


def evaluate_routed_experts(cls, node, arguments, context):
    from flagmega.evaluator.math_ref.quantized.routed_experts import evaluate
    return evaluate(node, arguments, context)


def evaluate_native_routed_experts(cls, node, arguments, context):
    from flagmega.ir.formats.block_scaled import block_scaled_linear

    torch = context.torch
    attrs = node.attrs
    value = cls.value.read(arguments)
    logits = value.float() @ cls.router_weight.read(arguments).float().T
    shared = cls.shared.read(arguments).float()
    shared_gate_w = cls.shared_gate_weight.read(arguments)
    shared_gate = None if shared_gate_w is None else torch.sigmoid(value.float() @ shared_gate_w.float())
    router_bias_w = cls.router_bias.read(arguments)
    stacks = {name: getattr(cls, name + "_weight").read(arguments) for name in ("gate", "up", "down")}
    hidden, inter, top_k = value.shape[1], attrs["intermediate_size"], attrs["top_k"]
    quant = (
        {}
        if attrs["activation_quantization"] is None
        else {"activation_quantization": attrs["activation_quantization"]}
    )
    scoring = attrs.get("scoring", "softmax")
    scaling = float(attrs.get("scaling", 1.0))

    def project(x, name, expert, n, k):
        scale = torch.ones(((n + 127) // 128, (k + 127) // 128), dtype=torch.float32)
        return block_scaled_linear(
            x[None, :],
            stacks[name][expert],
            scale,
            block_n=128,
            block_k=128,
            output_dtype=torch.float32,
            weight_encoding=attrs[name + "_encoding"],
            **quant,
        )[0]

    result = torch.zeros((value.shape[0], hidden), dtype=torch.float32)
    probabilities = torch.sigmoid(logits) if scoring == "sigmoid" else logits.softmax(dim=-1)
    selection = probabilities + router_bias_w.float() if router_bias_w is not None else probabilities
    for t in range(value.shape[0]):
        _, ids = selection[t].topk(top_k)
        weights = probabilities[t, ids]
        if attrs["normalize"]:
            denom = weights.sum().clamp(min=6.103515625e-5) if scoring == "sigmoid" else weights.sum()
            weights = weights / denom
        if scaling != 1.0:
            weights = weights * scaling
        x = value[t]
        for weight, expert in zip(weights.tolist(), ids.tolist(), strict=True):
            gate = project(x, "gate", expert, inter, hidden)
            up = project(x, "up", expert, inter, hidden)
            activation = gate * torch.sigmoid(gate) * up
            result[t] += weight * project(activation, "down", expert, hidden, inter)
        result[t] += shared[t] if shared_gate is None else (shared_gate[t] * shared[t])
    return result


HANDLERS = {
    "nn.partitioned_sparse_experts_down": evaluate_partitioned_sparse_experts_down,
    "nn.routed_experts": evaluate_native_routed_experts,
    "nn.routed_bank_down": evaluate_routed_bank_down,
    "nn.routed_bank_gate_up": evaluate_routed_bank_gate_up,
    "nn.router_staged_topk": evaluate_router_staged_top_k,
    "nn.sparse_experts": evaluate_sparse_experts,
    "nn.sparse_experts_combine": evaluate_sparse_experts_combine,
    "nn.sparse_experts_dispatch": evaluate_sparse_experts_dispatch,
    "nn.sparse_experts_down": evaluate_sparse_experts_down,
    "nn.sparse_experts_gate_up": evaluate_sparse_experts_gate_up,
    "nn.staged_routing": evaluate_staged_routing,
    **dict.fromkeys(
    ("nn.routed_experts_hidden_q8", "nn.routed_experts_gather", "nn.routed_experts_gate_up",
     "nn.routed_experts_swiglu_q8", "nn.routed_experts_down", "nn.routed_experts_combine"),
    evaluate_routed_experts,
    ),
}
