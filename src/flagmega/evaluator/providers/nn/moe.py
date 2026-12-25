# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference evaluation for moe operators."""

from __future__ import annotations

from dataclasses import replace

from flagmega.errors import EvaluationError
from flagmega.evaluator.providers.tensor_helpers import scaled_projection
from flagmega.ir.core.model import Node
from flagmega.ir.formats.block_scaled import (
    FP16_OPERANDS,
    Q8_1_RNE_HP,
    block_scaled_linear,
    ggml_q8_1_dequantize,
    ggml_q8_1_hp_dequantize,
)
from flagmega.ir.formats.quantized import block_elements, native_linear
from flagmega.ir.ops.math.matmul import MatMul
from flagmega.ir.ops.nn.moe.group_routes import group_layout, ungroup
from flagmega.ir.ops.nn.moe.quantized_moe_decode import packed_expert_layout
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


def evaluate_group_routes(cls, node, arguments, context):
    from flagmega.errors import EvaluationError

    torch = context.torch
    ids = arguments[0].reshape(-1).long()
    experts, rows = node.attrs["experts"], node.attrs["rows"]
    if ids.numel() > 0 and (int(ids.min().item()) < 0 or int(ids.max().item()) >= experts):
        raise EvaluationError(f"GroupRoutes expert IDs must be within [0, {experts}).")
    counts = torch.bincount(ids, minlength=experts)
    first = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
    tiles = [expert << 16 | part for expert, count in enumerate(counts.tolist()) for part in range(-(-count // rows))]
    table = counts.new_zeros(group_layout(ids.numel(), experts, rows)[3])
    table[:len(tiles)] = counts.new_tensor(tiles)
    return torch.cat((first, counts.new_tensor([len(tiles)]), table, torch.argsort(ids, stable=True))).int()[None]


def evaluate_routed_bank_down(cls, node, arguments, context):
    value, ids, bank, scores = arguments
    torch = context.torch
    grouped = node.attrs.get("group_rows")
    chosen = ungroup(ids, bank.shape[0], grouped) if grouped else ids.reshape(-1).long()
    selected = bank.index_select(0, chosen)
    encoding = node.attrs["weight_encoding"]
    block = block_elements(encoding)
    mode = node.attrs["activation_quantization"]
    scale = value.new_ones((bank.shape[1], value.shape[1] // block))
    tokens = int(node.attrs.get("tokens", ids.shape[0]))
    per = value.shape[0] // tokens
    rows = []
    routed = []
    route_scores = scores.reshape(-1)
    for token in range(tokens):
        result = None
        span = slice(token * per, (token + 1) * per)
        for activation, weight, score in zip(value[span].split(1), selected[span], route_scores[span], strict=True):
            down = block_scaled_linear(
                activation, weight, scale, block_n=1, block_k=block, output_dtype=torch.float32,
                weight_encoding=encoding, activation_quantization=mode,
            )
            weighted = down * score
            routed.append(weighted)
            result = weighted if result is None else result + weighted
        rows.append(result)
    if node.attrs.get("per_route"):
        out = torch.cat(routed)
        return out.half() if node.attrs.get("output_dtype") == "float16" else out
    return rows[0] if tokens == 1 else torch.cat(rows)


def evaluate_routed_bank_gate_up(cls, node, arguments, context):
    value, ids, gate, up = arguments
    torch = context.torch
    mode = node.attrs["activation_quantization"]
    if mode in ("ggml_q8_1_fp32", "ggml_q8_1"):
        value = ggml_q8_1_dequantize(value, fp32=mode == "ggml_q8_1_fp32")
    elif mode == Q8_1_RNE_HP:
        value = ggml_q8_1_hp_dequantize(value)
    encoding = node.attrs["weight_encoding"]
    grouped = node.attrs.get("group_rows")
    chosen = ungroup(ids, gate.shape[0], grouped) if grouped else ids.reshape(-1).long()
    rows = gate.shape[1]
    tokens = value.shape[0]
    per = chosen.numel() // tokens
    results = []
    for token in range(tokens):
        picked = chosen[token * per:(token + 1) * per]
        if mode in ("ggml_q8_1_ds4", FP16_OPERANDS):
            activation = value[token:token + 1]
            block = block_elements(encoding)
            projected = []
            for bank in (gate, up):
                weight = bank.index_select(0, picked).flatten(0, 1)
                scale = activation.new_ones((weight.shape[0], activation.shape[1] // block))
                projected.append(block_scaled_linear(
                    activation, weight, scale, block_n=1, block_k=block,
                    weight_encoding=encoding, activation_quantization=mode,
                ).reshape(-1, rows))
            gates, ups = projected
        else:
            gates, ups = (native_linear(value[token:token + 1], bank.index_select(0, picked).flatten(0, 1),
                                        encoding).reshape(-1, rows) for bank in (gate, up))
        results.append(torch.nn.functional.silu(gates) * ups)
    return torch.cat(results)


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


def _grouped_q4(values, input_type, output_type, attrs, context, *, gate_up):
    """Decode a selected Q4_0 expert only once per prefill chunk.

    Preserve the scalar evaluator's projection/activation rounding points.
    Group indices are scheduling metadata. All projections stay on device.
    """
    torch = context.torch
    ids = values["router_expert_ids"]
    key = "dispatched" if gate_up else "activations"
    x = unpack_value(values[key], input_type).flatten(0, 1)
    weight = values["gate_weight" if gate_up else "down_weight"]
    validate_expert_ids(ids, weight.shape[0])
    output = x.new_empty((ids.numel(), weight.shape[1]), dtype=torch.float32)
    dtype = context.torch_dtype(element_type(tensor_of(output_type if gate_up else input_type).dtype))

    def project(part, expert, rows):
        return scaled_projection(
            rows, values[part + "_weight"][expert], values[part + "_input_scale"][expert],
            values[part + "_proj_scale"][expert], activation_quantization="none", weight_encoding="Q4_0",
        )

    if weight.shape[0] == 1:
        groups = [(0, None)]
    else:
        ordered, indices = torch.sort(ids.flatten())
        experts, counts = torch.unique_consecutive(ordered, return_counts=True)
        groups = zip(experts.tolist(), indices.split(counts.tolist()), strict=True)
    for expert, indices in groups:
        rows = x if indices is None else x.index_select(0, indices)
        if gate_up:
            gate = project("gate", expert, rows)
            up = project("up", expert, rows)
            if attrs["round_projections"]:
                gate, up = gate.to(dtype).float(), up.to(dtype).float()
            if attrs["gate_clamp_max"] is not None:
                gate = gate.clamp(max=attrs["gate_clamp_max"])
            if attrs["up_clamp"] is not None:
                up = up.clamp(min=-attrs["up_clamp"], max=attrs["up_clamp"])
            active = torch.nn.functional.silu(gate)
            if attrs["round_activation"]:
                active = active.to(dtype).float()
            result = active * up
        else:
            result = project("down", expert, rows)
            if attrs["round_projection"]:
                result = result.to(dtype).float()
        if indices is None:
            output = result
        else:
            output.index_copy_(0, indices, result)
    return pack_result(output.reshape(*ids.shape, weight.shape[1]), output_type, context)


def evaluate_sparse_experts_down(cls, node, arguments, context):
    values = {parameter.name: parameter.read(arguments) for parameter in cls.input_parameters}
    if node.attrs.get("weight_encoding") == "Q4_0" and values["router_expert_ids"].shape[0] > 1:
        return _grouped_q4(values, context.types[cls.activations.read(node.inputs)], node.type,
                           node.attrs, context, gate_up=False)
    return evaluate_down(values, context.types[cls.activations.read(node.inputs)], node.type, node.attrs, context)


def evaluate_sparse_experts_gate_up(cls, node, arguments, context):
    values = {parameter.name: parameter.read(arguments) for parameter in cls.input_parameters}
    if node.attrs.get("weight_encoding") == "Q4_0" and values["router_expert_ids"].shape[0] > 1:
        return _grouped_q4(values, context.types[cls.dispatched.read(node.inputs)], node.type,
                           node.attrs, context, gate_up=True)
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


def _decode_bank(weight, encoding, torch):
    from flagmega.ir.formats.quantized import decode_native_rows
    experts, rows, row_bytes = (int(size) for size in weight.shape)
    flat = weight.reshape(experts * rows, row_bytes)
    decoded = decode_native_rows(flat, encoding)
    return decoded.reshape(experts, rows, decoded.shape[1])


def quantized_moe_decode(*, value, router_weight, gate_weight, up_weight, down_weight, attrs, torch=None):
    torch = torch or _torch()
    top_k = int(attrs["top_k"])
    wide = value.float()
    logits = torch.matmul(wide, router_weight.float().transpose(0, 1))
    probabilities = torch.softmax(logits, dim=-1)
    scores, ids = torch.topk(probabilities, top_k, dim=-1)
    scores = scores / scores.sum(dim=-1, keepdim=True)
    gate_bank = _decode_bank(gate_weight, attrs["gate_weight_encoding"], torch)
    up_bank = _decode_bank(up_weight, attrs["up_weight_encoding"], torch)
    down_bank = _decode_bank(down_weight, attrs["down_weight_encoding"], torch)
    # each token row routes independently (decode: one row, prefill: N rows)
    output = torch.zeros((wide.shape[0], down_bank.shape[1]), dtype=torch.float32)
    for row in range(wide.shape[0]):
        token = wide[row:row + 1]
        for slot in range(top_k):
            expert = int(ids[row, slot])
            gate = torch.matmul(token, gate_bank[expert].transpose(0, 1))
            up = torch.matmul(token, up_bank[expert].transpose(0, 1))
            activated = torch.nn.functional.silu(gate) * up
            projection = torch.matmul(activated, down_bank[expert].transpose(0, 1))
            output[row:row + 1] = output[row:row + 1] + float(scores[row, slot]) * projection
    return output.to(value.dtype)


def quantized_moe_shared_decode(*, value, router_weight, gate_weight, up_weight, down_weight, shared_gate_weight,
                                shared_up_weight, shared_down_weight, shared_gate_row, attrs, context=None):
    """Reference: the unfused graph's op chain, boundary for boundary."""
    from flagmega.ir.formats.quantized import native_linear
    from flagmega.ir.ops.math.matmul import matmul_value
    torch = context.torch if context is not None else _torch()
    routed = quantized_moe_decode(value=value, router_weight=router_weight, gate_weight=gate_weight,
                                  up_weight=up_weight, down_weight=down_weight, attrs=attrs, torch=torch)
    # nn.matmul_glu (native): FP32 projections, one BF16 boundary after SiLU*up.
    gate = native_linear(value, shared_gate_weight, attrs["shared_gate_weight_encoding"], output_dtype=torch.float32)
    up = native_linear(value, shared_up_weight, attrs["shared_up_weight_encoding"], output_dtype=torch.float32)
    activated = (torch.nn.functional.silu(gate) * up).to(value.dtype)
    # math.matmul (BF16 out) -> math.sigmoid -> broadcast -> math.mul.
    if context is not None:
        signal = matmul_value(value, shared_gate_row.transpose(-2, -1), None, context)
    else:
        signal = (value @ shared_gate_row.transpose(-2, -1)).to(value.dtype)
    sigmoid = signal.float().sigmoid().to(value.dtype)
    gated = activated * sigmoid
    shared = native_linear(gated, shared_down_weight, attrs["shared_down_weight_encoding"])
    return routed + shared


def unpack_expert_bank(bank, hidden, intermediate, gate_encoding, down_encoding):
    """Inverse of the packed layout: the three GGUF banks as [E, rows, row_bytes] views."""
    gate_row, down_row, down_offset, expert_bytes = packed_expert_layout(hidden, intermediate, gate_encoding,
                                                                         down_encoding)
    experts = int(bank.shape[0])
    gate_up = bank[:, :down_offset].reshape(experts, intermediate, 2, gate_row)
    down = bank[:, down_offset:expert_bytes].reshape(experts, hidden, down_row)
    return gate_up[:, :, 0, :], gate_up[:, :, 1, :], down


def _torch():
    try:
        import torch
    except ImportError as error:
        raise EvaluationError("QuantizedMoeDecode evaluation requires PyTorch.") from error
    return torch


def evaluate_quantized_moe_decode(cls, node, arguments, context):
    return quantized_moe_decode(
        value=cls.value.read(arguments),
        router_weight=cls.router_weight.read(arguments),
        gate_weight=cls.gate_weight.read(arguments),
        up_weight=cls.up_weight.read(arguments),
        down_weight=cls.down_weight.read(arguments),
        attrs=node.attrs,
        torch=context.torch,
    )


def evaluate_quantized_moe_shared_decode(cls, node, arguments, context):
    return quantized_moe_shared_decode(
        value=cls.value.read(arguments),
        router_weight=cls.router_weight.read(arguments),
        gate_weight=cls.gate_weight.read(arguments),
        up_weight=cls.up_weight.read(arguments),
        down_weight=cls.down_weight.read(arguments),
        shared_gate_weight=cls.shared_gate_weight.read(arguments),
        shared_up_weight=cls.shared_up_weight.read(arguments),
        shared_down_weight=cls.shared_down_weight.read(arguments),
        shared_gate_row=cls.shared_gate_row.read(arguments),
        attrs=node.attrs,
        context=context,
    )


def evaluate_quantized_moe_packed_shared_decode(cls, node, arguments, context):
    value = cls.value.read(arguments)
    gate, up, down = unpack_expert_bank(cls.expert_bank.read(arguments), int(value.shape[1]),
                                        int(node.attrs["intermediate_size"]),
                                        node.attrs["gate_weight_encoding"], node.attrs["down_weight_encoding"])
    return quantized_moe_shared_decode(
        value=value,
        router_weight=cls.router_weight.read(arguments),
        gate_weight=gate,
        up_weight=up,
        down_weight=down,
        shared_gate_weight=cls.shared_gate_weight.read(arguments),
        shared_up_weight=cls.shared_up_weight.read(arguments),
        shared_down_weight=cls.shared_down_weight.read(arguments),
        shared_gate_row=cls.shared_gate_row.read(arguments),
        attrs=node.attrs,
        context=context,
    )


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
    "nn.group_routes": evaluate_group_routes,
    "nn.partitioned_sparse_experts_down": evaluate_partitioned_sparse_experts_down,
    "nn.quantized_moe_decode": evaluate_quantized_moe_decode,
    "nn.quantized_moe_packed_shared_decode": evaluate_quantized_moe_packed_shared_decode,
    "nn.quantized_moe_shared_decode": evaluate_quantized_moe_shared_decode,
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
