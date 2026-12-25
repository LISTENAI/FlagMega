# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference evaluation for recurrent operators."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import replace
from math import prod
from types import SimpleNamespace

from flagmega.abi.states.gdn import GatedDeltaNetState, GatedDeltaNetUpdates, advance_recurrent_state
from flagmega.abi.states.ple import PleState
from flagmega.errors import EvaluationError
from flagmega.evaluator.providers.tensor_helpers import reference_torch
from flagmega.ir.core.model import tensor_type
from flagmega.ir.ops.nn.recurrent.delta_rule_block_update import delta_rule_block_update, state_field_layout
from flagmega.ir.ops.nn.recurrent.delta_rule_chunk_transfer import _initial_state, chunk_fixup, chunk_transfer
from flagmega.ir.ops.nn.recurrent.delta_rule_coefficients import delta_rule_coefficients
from flagmega.ir.ops.nn.recurrent.gated_delta_net import gated_delta_net
from flagmega.ir.ops.nn.recurrent.kda_gated_recurrent_core import KdaGatedRecurrentCore
from flagmega.ir.ops.nn.recurrent.kda_input_projection import _NO_LANES
from flagmega.ir.ops.tensors.pack import pack_physical
from flagmega.ir.ops.tensors.unpack import unpack_physical
from flagmega.ir.types.distributed_inference import tensor_of


def evaluate_delta_rule_block_update(cls, node, arguments, context):
    query, key, value, coefficients, log_prefix, state = (parameter.read(arguments)
                                                          for parameter in cls.input_parameters)
    state_type = context.types[cls.state.read(node.inputs)]
    field_type = dict(state_type.fields)[node.attrs["state_field"]]
    spec = state_field_layout(field_type, node.attrs, tensor_of(context.types[cls.value.read(node.inputs)]),
                              tensor_of(context.types[cls.key.read(node.inputs)]))
    field = node.attrs["state_field"]
    try:
        storage = state[field] if isinstance(state, Mapping) else getattr(state, field)
    except (KeyError, AttributeError) as error:
        raise EvaluationError(f"DeltaRuleBlockUpdate state has no field {field!r}.") from error
    unpacked = unpack_physical(storage, len(spec.axes), spec.lanes, spec.vector_axes) if spec.lanes else storage
    order = tuple(spec.axes.index(axis) for axis in spec.canonical_axes)
    initial = unpacked.permute(order).reshape(value.shape[1], value.shape[2], key.shape[2])
    output, final = delta_rule_block_update(query, key, value, coefficients, log_prefix, initial,
                                            scale=node.attrs["scale"], torch=context.torch)
    canonical_axes = spec.canonical_axes
    final = final.reshape((1,) * (len(canonical_axes) - 3) + final.shape)
    final = final.permute(tuple(canonical_axes.index(axis) for axis in spec.axes)).contiguous()
    packed = pack_physical(final, len(spec.axes), spec.lanes, spec.vector_axes) if spec.lanes else final
    storage.copy_(packed)
    return output, state


def evaluate_delta_rule_chunk_transfer(cls, node, arguments, context):
    return chunk_transfer(*arguments, chunk_size=node.attrs["chunk_size"],
                          matrix_kind=node.attrs["matrix_kind"], torch=context.torch)


def evaluate_delta_rule_chunk_fixup(cls, node, arguments, context):
    m, n, state = arguments
    logical = tensor_of(context.types[node.inputs[1]])
    tensor = tensor_type("bfloat16", (1, logical.shape[1], 128))
    initial, _, _ = _initial_state(state, context.types[node.inputs[2]], node.attrs, tensor, tensor)
    return chunk_fixup(m, n, initial, torch=context.torch)


def evaluate_delta_rule_chunked_block_update(cls, node, arguments, context):
    q, k, v, c, p, state, fixed = arguments
    value_type, key_type = (tensor_of(context.types[node.inputs[i]]) for i in (2, 1))
    initial, storage, spec = _initial_state(state, context.types[node.inputs[5]], node.attrs, value_type, key_type)
    outputs = []
    size = node.attrs["chunk_size"]
    for chunk, begin in enumerate(range(0, len(q), size)):
        end = min(begin + size, len(q))
        output, final = delta_rule_block_update(q[begin:end], k[begin:end], v[begin:end],
                                                c[begin // 64:(end + 63) // 64], p[begin // 64:(end + 63) // 64],
                                                initial if chunk == 0 else fixed[chunk - 1],
                                                scale=node.attrs["scale"], torch=context.torch)
        outputs.append(output)
    axes = spec.canonical_axes
    final = final.reshape((1,) * (len(axes) - 3) + final.shape)
    final = final.permute(tuple(axes.index(a) for a in spec.axes)).contiguous()
    storage.copy_(pack_physical(final, len(spec.axes), spec.lanes, spec.vector_axes) if spec.lanes else final)
    return context.torch.cat(outputs), state


def evaluate_delta_rule_coefficients(cls, node, arguments, context):
    return delta_rule_coefficients(cls.key.read(arguments), cls.beta.read(arguments), node.attrs["block_size"],
                                   torch=context.torch)


def evaluate_gated_delta_net(cls, node, arguments, context):
    return gated_delta_net(
        hidden=cls.value.read(arguments),
        state=cls.state.read(arguments),
        qkv_weight=cls.qkv_weight.read(arguments),
        qkv_scale=cls.qkv_scale.read(arguments),
        z_weight=cls.z_weight.read(arguments),
        z_scale=cls.z_scale.read(arguments),
        b_weight=cls.b_weight.read(arguments),
        a_weight=cls.a_weight.read(arguments),
        conv_weight=cls.conv_weight.read(arguments),
        a_log=cls.a_log.read(arguments),
        dt_bias=cls.dt_bias.read(arguments),
        norm_weight=cls.norm_weight.read(arguments),
        output_weight=cls.output_weight.read(arguments),
        output_scale=cls.output_scale.read(arguments),
        attrs=node.attrs,
        torch=context.torch,
    )


def evaluate_kda_convolution(cls, node, arguments, context):
    torch = context.torch
    # [3, heads, head_dim]: the published part order is q, k, v.
    current = torch.stack([parameter.read(arguments).float().squeeze(0)
                           for parameter in (cls.query, cls.key, cls.value)])
    state = cls.conv_state.read(arguments).float()                 # [3, heads, head_dim, kernel-1]
    weight = cls.conv_weight.read(arguments).float()               # [3, heads, head_dim, kernel]
    kernel = int(node.attrs["kernel_size"])
    convolved = torch.nn.functional.silu(
        (state * weight[..., : kernel - 1]).sum(dim=-1) + weight[..., kernel - 1] * current
    ).to(torch.bfloat16)
    shifted = torch.cat([state[..., 1:], current.unsqueeze(-1)], dim=-1).to(torch.bfloat16)
    return (*(convolved[part].unsqueeze(0) for part in range(3)), shifted)


def evaluate_kda_recurrent_core(cls, node, arguments, context):
    q = cls.query.read(arguments).float()
    k = cls.key.read(arguments).float()
    v = cls.value.read(arguments).float()
    decay = cls.decay.read(arguments).float()
    beta = cls.beta.read(arguments).float()
    state = cls.state.read(arguments).float()
    epsilon = float(node.attrs["epsilon"])
    if node.attrs["l2norm_in_kernel"]:
        q = q / context.torch.sqrt(q.pow(2).sum(-1, keepdim=True) + epsilon)
        k = k / context.torch.sqrt(k.pow(2).sum(-1, keepdim=True) + epsilon)
    q = q * float(node.attrs.get("query_scale", 1.0))
    state = state * decay.exp().unsqueeze(-1)
    correction = (state * k.unsqueeze(-1)).sum(-2)
    value = v - correction
    value = value * beta.unsqueeze(-1)
    state = state + k.unsqueeze(-1) * value.unsqueeze(-2)
    out = (state * q.unsqueeze(-1)).sum(-2)
    lanes = tuple(node.attrs.get("output_lanes", ()))
    out = out.to(context.torch.bfloat16)
    return out.reshape(1, out.shape[1], out.shape[2] // prod(lanes), *lanes), state


def evaluate_kda_gated_recurrent_core(cls, node, arguments, context):
    if node.attrs.get("arithmetic", "recurrent") == "chunk_bf16":
        return cls._evaluate_chunk(node, arguments, context)
    q = cls.query.read(arguments).float()
    k = cls.key.read(arguments).float()
    v = cls.value.read(arguments).float()
    state = cls.state.read(arguments).float()
    epsilon = float(node.attrs["epsilon"])
    # naive_kda_lowerbound_gate: the raw projection widens first, then the
    # bias add, the exp(A_log) product and the sigmoid all stay FP32.
    gate = cls.gate.read(arguments).float() + cls.gate_bias.read(arguments).float()
    decay = float(node.attrs["lower_bound"]) * context.torch.sigmoid(
        cls._decay_rate_value(node, arguments) * gate)
    beta = context.torch.sigmoid(cls.beta_logits.read(arguments).float())
    if node.attrs["l2norm_in_kernel"]:
        q = q / context.torch.sqrt(q.pow(2).sum(-1, keepdim=True) + epsilon)
        k = k / context.torch.sqrt(k.pow(2).sum(-1, keepdim=True) + epsilon)
    q = q * float(node.attrs.get("query_scale", 1.0))
    state = state * decay.exp().unsqueeze(-1)
    correction = (state * k.unsqueeze(-1)).sum(-2)
    value = (v - correction) * beta.unsqueeze(-1)
    state = state + k.unsqueeze(-1) * value.unsqueeze(-2)
    out = (state * q.unsqueeze(-1)).sum(-2)
    lanes = tuple(node.attrs.get("output_lanes", ()))
    out = out.to(context.torch.bfloat16)
    return out.reshape(1, out.shape[1], out.shape[2] // prod(lanes), *lanes), state


def evaluate_kda_gated_step(cls, node, arguments, context):
    prefill = bool(cls.prefill.read(arguments).item())
    static = replace(node, attrs={**node.attrs, "arithmetic": "chunk_bf16" if prefill else "recurrent"})
    return KdaGatedRecurrentCore.evaluate(static, arguments[:8], context)


def evaluate_kda_input_projection(cls, node, arguments, context):
    value = cls.value.read(arguments).reshape(1, -1).float()
    results = []
    for weight, field, lanes in zip(
        arguments[1:], node.type.fields, node.attrs.get("output_lanes", _NO_LANES), strict=True
    ):
        # The evaluator's FP32 projection keeps the sole BF16 boundary at
        # the result. Packed types reshape that already rounded result.
        result = (value @ weight.reshape(-1, value.shape[-1]).float().T).bfloat16()
        shape = tuple(dim.fixed_value for dim in tensor_of(field).shape)
        results.append(result.reshape(*shape, *lanes))
    return tuple(results)


def evaluate_ple_gate(cls, node, arguments, context):
    value = arguments[0]
    wide = value.float()
    root = wide.sign() * wide.abs().clamp_min(1e-6).sqrt()
    return root.to(value.dtype).sigmoid()


def evaluate_ple_short_conv(cls, node, arguments, context):
    torch = context.torch
    value, history, weight, *residuals = arguments
    window = torch.cat((history, value), dim=0)
    dilation = node.attrs["dilation"]
    if value.shape[0] == 1 and weight.ndim == 3:
        tapped = window[::dilation].float().T
        weighted = (tapped * weight[:, 0].float()).sum(dim=-1)[None].to(value.dtype)
    else:
        tap_weights = weight if weight.ndim == 2 else weight[:, 0].T
        taps = tap_weights.shape[0]
        weighted = torch.zeros_like(value, dtype=torch.float32)
        for tap, coeff in enumerate(tap_weights):
            start = history.shape[0] - (taps - 1 - tap) * dilation
            weighted = torch.addcmul(weighted, window[start:start + value.shape[0]].float(), coeff.float())
        weighted = weighted.to(value.dtype)
    activated = torch.nn.functional.silu(weighted)
    for residual in residuals:
        activated = residual + activated
    return activated, window[-history.shape[0]:].contiguous()


def evaluate_ple_grouped_gate(cls, node, arguments, context):
    key, query, key_scale, query_scale = arguments
    query = query.float()
    key = key * (key.square().mean(dim=-1, keepdim=True) + node.attrs["key_epsilon"]).rsqrt()
    query = query * (query.square().mean(dim=-1, keepdim=True) + node.attrs["query_epsilon"]).rsqrt()
    dot = ((key * key_scale) * (query * query_scale)).sum(dim=-1) * node.attrs["dot_scale"]
    return (dot.sign() * dot.abs().clamp_min(1e-6).sqrt()).sigmoid()


def evaluate_ple_gated_norm(cls, node, arguments, context):
    gate, value, conv_scale = arguments
    gated = gate.unsqueeze(-1) * value.unsqueeze(1)
    norm = gated * (gated.square().mean(dim=-1, keepdim=True) + node.attrs["epsilon"]).rsqrt()
    return gated.flatten(1), (norm * conv_scale).flatten(1)


def evaluate_ple_gated_short_conv(cls, node, arguments, context):
    value, history, weight, gate, scale, residual = arguments
    gated, normalized = evaluate_ple_gated_norm(cls, node, (gate, value, scale), context)
    result, updated = evaluate_ple_short_conv(
        cls, node, (normalized, history, weight, gated, residual.float()), context,
    )
    if node.attrs.get("output_dtype") == "bfloat16":
        result = result.bfloat16()
    return result, updated


def evaluate_delta_rule_gates(cls, node, arguments, context):
    torch = context.torch
    a, b, a_log, bias = (parameter.read(arguments).float() for parameter in cls.input_parameters)
    exp = (lambda value: torch.exp2(value * 1.4426950408889634)) if a.is_cuda else torch.exp
    x = a + bias
    softplus = torch.where(x > 0, x + torch.log(1. + exp(-x)), torch.log(1. + exp(x)))
    softplus = torch.where(x <= node.attrs["softplus_threshold"], softplus, x)
    g = -exp(a_log) * softplus
    alpha = exp(g) if node.attrs["alpha_exp_mode"] == "fast" else g.exp()
    if a.is_cuda and torch.version.hip is None:
        from flagmega.evaluator.math_ref.fp_emulation.activation import fast_sigmoid
        beta = fast_sigmoid(b)
    else:
        beta = b.sigmoid()
    return alpha, beta


def evaluate_delta_rule_log_prefix(cls, node, arguments, context):
    return delta_rule_log_prefix(cls.alpha.read(arguments), block_size=node.attrs["block_size"],
                                 scan_group_size=node.attrs["scan_group_size"], epsilon=node.attrs["epsilon"],
                                 log2_mode=node.attrs["log2_mode"],
                                 torch=context.torch)


def delta_rule_log_prefix(alpha, *, block_size=64, scan_group_size=32, epsilon=1e-10,
                          log2_mode="fast", torch):
    from flagmega.evaluator.math_ref.fp_emulation.log import log2
    tokens, heads = alpha.shape
    blocks = (tokens + block_size - 1) // block_size
    values = alpha.new_ones((blocks * block_size, heads))
    values[:tokens] = alpha
    # Padding has log decay zero, including when epsilon is large enough to
    # change log2(1 + epsilon); it is not an extra recurrence step.
    valid = torch.arange(blocks * block_size, device=alpha.device) < tokens
    values = torch.where(valid[:, None], log2(values + epsilon, mode=log2_mode, torch=torch), 0)
    values = values.reshape(blocks, block_size, heads).transpose(1, 2)
    groups = values.reshape(blocks, heads, block_size // scan_group_size, scan_group_size)
    distance = 1
    while distance < scan_group_size:
        groups = torch.cat((groups[..., :distance], groups[..., distance:] + groups[..., :-distance]), dim=-1)
        distance *= 2
    groups = groups.clone()
    for group in range(1, block_size // scan_group_size):
        groups[..., group, :] += groups[..., group - 1, -1:]
    return groups.reshape(blocks, heads, block_size).contiguous()


def evaluate_gdn_convolution(cls, node, arguments, context):
    outputs = cls.state_out.read(arguments)
    return gated_delta_net_convolution(
        qkv=cls.qkv.read(arguments),
        state=cls.state.read(arguments),
        conv_weight=cls.conv_weight.read(arguments),
        conv_kernel_size=int(node.attrs["conv_kernel_size"]),
        round_products=bool(node.attrs.get("round_products", True)),
        round_before_activation=bool(node.attrs.get("round_before_activation", True)),
        accumulation_order=str(node.attrs.get("accumulation_order", "current_first")),
        torch=context.torch,
        state_out=None if node.attrs.get("token_states") else (outputs[0] if outputs else None),
        token_states=outputs if node.attrs.get("token_states") else (),
    )


def gated_delta_net_convolution(
    *,
    qkv,
    state,
    conv_weight,
    conv_kernel_size: int,
    round_products: bool = True,
    round_before_activation: bool = True,
    accumulation_order: str = "current_first",
    torch=None,
    state_out=None,
    token_states=(),
):
    torch = torch or reference_torch("Gated delta net evaluation requires PyTorch.")
    if not isinstance(state, GatedDeltaNetState):
        raise EvaluationError(
            f"GatedDeltaNet state must be GatedDeltaNetState, got {type(state).__name__}."
        )
    if state.config.is_ragged:
        target = state if state_out is None else state_out
        outputs = [
            gated_delta_net_convolution(
                qkv=qkv[begin:end], state=state.slot_view(slot), conv_weight=conv_weight,
                conv_kernel_size=conv_kernel_size, round_products=round_products,
                round_before_activation=round_before_activation, accumulation_order=accumulation_order,
                torch=torch, state_out=target.slot_view(slot),
            )[0]
            for slot, (begin, end) in state.sequence_ranges(qkv.shape[0])
        ]
        return torch.cat(outputs), target
    conv_dim = int(qkv.shape[-1])
    if state.config.conv_dim != conv_dim or state.config.conv_kernel_size != conv_kernel_size:
        raise EvaluationError(
            "Packed GatedDeltaNet convolution state configuration does not match the operation."
        )
    conv_state = state.convolution_layer(0)
    weight = conv_weight.reshape(conv_dim, conv_kernel_size).to(dtype=qkv.dtype)
    outputs = []
    for token in range(qkv.shape[0]):
        current = qkv[token].reshape(conv_dim, 1)
        history = torch.cat((conv_state, current), dim=1)
        conv_state = history[:, 1:]
        order = range(conv_kernel_size)
        if accumulation_order == "current_first":
            order = (conv_kernel_size - 1, *range(conv_kernel_size - 1))
        value = torch.zeros(conv_dim, device=qkv.device, dtype=torch.float32)
        for index in order:
            if round_products:
                value = value + (history[:, index] * weight[:, index]).float()
            else:
                value = torch.addcmul(value, history[:, index].float(), weight[:, index].float())
        if round_before_activation:
            value = value.to(qkv.dtype).float()
        if value.is_cuda and torch.version.hip is None:
            from flagmega.evaluator.math_ref.fp_emulation.activation import fast_silu
            activated = fast_silu(value)
        else:
            activated = torch.nn.functional.silu(value)
        outputs.append(activated.to(dtype=qkv.dtype))
        if token < len(token_states):
            token_states[token].update_convolution_layer(conv_state, 0)
    state_out = state if state_out is None else state_out
    state_out.update_convolution_layer(conv_state, 0)
    return torch.stack(outputs), state_out


def evaluate_gdn_recurrent_core(cls, node, arguments, context):
    outputs = cls.state_out.read(arguments)
    return gated_delta_net_recurrent_core(
        state=cls.state.read(arguments),
        qkv=cls.qkv.read(arguments),
        z=cls.z.read(arguments),
        projection_input=cls.projection_input.read(arguments),
        b_weight=cls.b_weight.read(arguments),
        a_weight=cls.a_weight.read(arguments),
        a_log=cls.a_log.read(arguments),
        dt_bias=cls.dt_bias.read(arguments),
        norm_weight=cls.norm_weight.read(arguments),
        attrs=node.attrs,
        torch=context.torch,
        state_out=None if node.attrs.get("deferred_updates") else (outputs[0] if outputs else None),
        updates=outputs[0] if node.attrs.get("deferred_updates") else None,
    )


def evaluate_gdn_state_slice(cls, node, arguments, context):
    state = cls.state.read(arguments)
    if not isinstance(state, (GatedDeltaNetState, GatedDeltaNetUpdates)):
        raise EvaluationError("GatedDeltaNetStateSlice requires GatedDeltaNetState or GatedDeltaNetUpdates backing.")
    layer_id = int(cls.layer_id.read(arguments).item())
    return state.__flagmega_ref_slice__(layer_id)


def evaluate_gdn_fused_q8(cls, node, arguments, context):
    from flagmega.evaluator.math_ref.quantized.iq4_xs_q8_1 import evaluate_prepare
    from flagmega.ir.formats.iq4_xs_q8_1 import NUMERICAL_PROFILE

    state, qkv, weight, z, x, wb, wa, a_log, dt, gamma, *outputs = arguments
    state_out = outputs[0] if outputs else None
    value_heads = a_log.numel()
    value_dim = gamma.numel()
    key_dim = state.config.key_head_dim
    value_width = value_heads * value_dim
    key_heads = (qkv.shape[-1] - value_width) // (2 * key_dim)
    qkv, _ = gated_delta_net_convolution(
        qkv=qkv,
        state=state,
        conv_weight=weight,
        conv_kernel_size=weight.shape[-1],
        torch=context.torch,
        state_out=state_out,
        **{name: node.attrs[name] for name in cls.convolution_attributes},
    )
    attrs = {name: node.attrs[name] for name in cls.recurrent_attributes}
    attrs.update(num_key_heads=key_heads, num_value_heads=value_heads, key_head_dim=key_dim, value_head_dim=value_dim,
                 a_weight_encoding="IQ4_XS", b_weight_encoding="IQ4_XS")
    output, state = gated_delta_net_recurrent_core(
        state=state, qkv=qkv, z=z, projection_input=x, b_weight=wb, a_weight=wa,
        a_log=a_log, dt_bias=dt, norm_weight=gamma, attrs=attrs, torch=context.torch, state_out=state_out,
    )
    q8 = SimpleNamespace(attrs={"logical_k": value_width, "padded_k": value_width, "group_count": value_width // 32,
                                "numerical_profile": NUMERICAL_PROFILE})
    return evaluate_prepare(q8, output, context), state


def gated_delta_net_recurrent_core(
    *,
    state,
    qkv,
    z,
    projection_input,
    b_weight,
    a_weight,
    a_log,
    dt_bias,
    norm_weight,
    attrs,
    torch=None,
    state_out=None,
    updates=None,
):
    torch = torch or reference_torch("Gated delta net evaluation requires PyTorch.")
    if not isinstance(state, GatedDeltaNetState):
        raise EvaluationError(f"GatedDeltaNet state must be GatedDeltaNetState, got {type(state).__name__}.")
    if state.config.is_ragged:
        target = state if state_out is None else state_out
        preprojected = attrs.get("preprojected_gates", False)
        outputs = [
            gated_delta_net_recurrent_core(
                state=state.slot_view(slot), qkv=qkv[begin:end], z=z[begin:end],
                projection_input=projection_input[begin:end],
                b_weight=b_weight[begin:end] if preprojected else b_weight,
                a_weight=a_weight[begin:end] if preprojected else a_weight, a_log=a_log, dt_bias=dt_bias,
                norm_weight=norm_weight, attrs=attrs, torch=torch, state_out=target.slot_view(slot),
            )[0]
            for slot, (begin, end) in state.sequence_ranges(qkv.shape[0])
        ]
        return torch.cat(outputs), target
    num_key_heads = int(attrs["num_key_heads"])
    num_value_heads = int(attrs["num_value_heads"])
    key_head_dim = int(attrs["key_head_dim"])
    value_head_dim = int(attrs["value_head_dim"])
    epsilon = float(attrs["epsilon"])
    key_dim = num_key_heads * key_head_dim
    value_dim = num_value_heads * value_head_dim
    conv_dim = (2 * key_dim) + value_dim
    repeats = num_value_heads // num_key_heads
    if int(qkv.shape[-1]) != conv_dim or int(z.shape[-1]) != value_dim:
        raise EvaluationError("GatedDeltaNet recurrent QKV/Z dimensions do not match attributes.")
    recurrent_state = state.recurrent_layer(0).float()
    stored = []
    if updates is not None:
        for update in updates.pending(0, key_head_dim):
            recurrent_state = advance_recurrent_state(recurrent_state, *update)
        state.update_recurrent_layer(recurrent_state, 0)
    from flagmega.ir.formats.block_scaled import ggml_q8_1_dequantize, quantize_native_activation
    from flagmega.ir.formats.quantized import native_linear
    def project(weight, encoding):
        if encoding is not None:
            if attrs.get("packed_projection_q8_1", False):
                return native_linear(ggml_q8_1_dequantize(projection_input), weight, encoding,
                                     output_dtype=torch.float32)
            operand = quantize_native_activation(projection_input, attrs.get("projection_activation_quantization"))
            return native_linear(operand, weight, encoding, output_dtype=projection_input.dtype)
        return torch.matmul(projection_input, weight.to(projection_input.dtype).transpose(0, 1))
    if attrs.get("preprojected_gates"):
        b_projection, a_projection = b_weight, a_weight
    else:
        b_projection = project(b_weight, attrs.get("b_weight_encoding"))
        a_projection = project(a_weight, attrs.get("a_weight_encoding"))
    outputs = []
    for token in range(qkv.shape[0]):
        current = qkv[token]
        query = current[:key_dim].reshape(num_key_heads, key_head_dim)
        key = current[key_dim:2 * key_dim].reshape(num_key_heads, key_head_dim)
        value = current[2 * key_dim:].reshape(num_value_heads, value_head_dim)
        if attrs.get("value_head_order", "grouped") == "tiled":
            query = query.repeat(repeats, 1).float()
            key = key.repeat(repeats, 1).float()
        else:
            query = query.repeat_interleave(repeats, dim=0).float()
            key = key.repeat_interleave(repeats, dim=0).float()
        norm_epsilon = float(attrs.get("qk_norm_epsilon", 1e-12))
        if attrs.get("qk_norm_mode", "clamp") == "add":
            query = query / torch.sqrt(query.square().sum(dim=-1, keepdim=True) + norm_epsilon)
            key = key / torch.sqrt(key.square().sum(dim=-1, keepdim=True) + norm_epsilon)
        else:
            query = query / torch.clamp(torch.linalg.vector_norm(query, dim=-1, keepdim=True), min=norm_epsilon)
            key = key / torch.clamp(torch.linalg.vector_norm(key, dim=-1, keepdim=True), min=norm_epsilon)
        if attrs.get("round_normalized_qk", False):
            query, key = query.to(qkv.dtype).float(), key.to(qkv.dtype).float()
        beta = torch.sigmoid(b_projection[token].float())
        if attrs.get("round_beta", True):
            beta = beta.to(b_projection.dtype).float()
        gate_input = a_projection[token].float() + dt_bias.float()
        if attrs.get("gate_math_mode", "accurate") == "fast":
            softplus = torch.where(gate_input > 20., gate_input, torch.log(1. + torch.exp(gate_input)))
        else:
            softplus = torch.nn.functional.softplus(gate_input)
        decay_log = -torch.exp(a_log.float()) * softplus
        update = (key, value.float(), beta, torch.exp(decay_log).reshape(num_value_heads))
        recurrent_state = advance_recurrent_state(recurrent_state, *update)
        stored.append(update)
        scaled_query = query * (1.0 / math.sqrt(key_head_dim))
        core = (recurrent_state * scaled_query.unsqueeze(-1)).sum(dim=1)
        if attrs.get("round_core", False):
            core = core.to(z.dtype).float()
        inverse_rms = torch.rsqrt(core.pow(2).mean(dim=-1, keepdim=True) + epsilon)
        normalized = core * inverse_rms * norm_weight.float()
        gate_input = z[token].float().reshape(num_value_heads, value_head_dim)
        gate = (torch.sigmoid(gate_input) if attrs.get("output_gate", "silu") == "sigmoid"
                else torch.nn.functional.silu(gate_input))
        outputs.append((normalized * gate).reshape(1, value_dim).to(dtype=z.dtype))
    if updates is not None:
        updates.store(0, stored)
        return torch.cat(outputs, dim=0), state
    state_out = state if state_out is None else state_out
    state_out.update_recurrent_layer(recurrent_state, 0)
    return torch.cat(outputs, dim=0), state_out


def evaluate_ple_convolution(cls, node, arguments, context):
    return ple_convolution(
        normalized=cls.normalized.read(arguments),
        state=cls.state.read(arguments),
        conv_weight=cls.conv_weight.read(arguments),
        conv_kernel_size=int(node.attrs["conv_kernel_size"]),
        dilation=int(node.attrs.get("dilation", 1)),
        torch=context.torch,
    )


def ple_convolution(
    *,
    normalized,
    state,
    conv_weight,
    conv_kernel_size: int,
    dilation: int = 1,
    torch=None,
):
    torch = torch or reference_torch("PLE convolution evaluation requires PyTorch.")
    if not isinstance(state, PleState):
        raise EvaluationError(f"PLE state must be PleState, got {type(state).__name__}.")
    channels = int(normalized.shape[-1])
    if state.config.channels != channels or state.config.history != (conv_kernel_size - 1) * dilation:
        raise EvaluationError("PLE convolution state configuration does not match the operation.")
    history_state = state.history_layer(0)
    weight = conv_weight.reshape(channels, conv_kernel_size).float()
    outputs = []
    for token in range(normalized.shape[0]):
        current = normalized[token].float()
        window = torch.cat((history_state, current[None, :]), dim=0)
        history_state = window[1:]
        value = torch.zeros(channels, device=normalized.device, dtype=torch.float32)
        for k in range(conv_kernel_size):
            row = window[-1 - (conv_kernel_size - 1 - k) * dilation]
            value = torch.addcmul(value, row, weight[:, k])
        activated = torch.nn.functional.silu(value)
        outputs.append(activated.to(dtype=normalized.dtype))
    state.update_history_layer(history_state, 0)
    return torch.stack(outputs), state


def evaluate_ple_state_slice(cls, node, arguments, context):
    state = cls.state.read(arguments)
    if not isinstance(state, PleState):
        raise EvaluationError("PleStateSlice requires PleState backing.")
    layer_id = int(cls.layer_id.read(arguments).item())
    state._validate_layer(layer_id)
    return PleState(state.history[layer_id:layer_id + 1],
                    replace(state.config, num_layers=1))


HANDLERS = {
    "nn.delta_rule_block_update": evaluate_delta_rule_block_update,
    "nn.delta_rule_chunk_transfer": evaluate_delta_rule_chunk_transfer,
    "nn.delta_rule_chunk_fixup": evaluate_delta_rule_chunk_fixup,
    "nn.delta_rule_chunked_block_update": evaluate_delta_rule_chunked_block_update,
    "nn.delta_rule_coefficients": evaluate_delta_rule_coefficients,
    "nn.gated_delta_net": evaluate_gated_delta_net,
    "nn.kda_convolution": evaluate_kda_convolution,
    "nn.kda_recurrent_core": evaluate_kda_recurrent_core,
    "nn.kda_gated_recurrent_core": evaluate_kda_gated_recurrent_core,
    "nn.kda_gated_step": evaluate_kda_gated_step,
    "nn.kda_input_projection": evaluate_kda_input_projection,
    "nn.ple_gate": evaluate_ple_gate,
    "nn.ple_short_conv": evaluate_ple_short_conv,
    "nn.ple_grouped_gate": evaluate_ple_grouped_gate,
    "nn.ple_gated_norm": evaluate_ple_gated_norm,
    "nn.ple_convolution": evaluate_ple_convolution,
    "nn.ple_state_slice": evaluate_ple_state_slice,
    "nn.ple_gated_short_conv": evaluate_ple_gated_short_conv,
    "nn.delta_rule_gates": evaluate_delta_rule_gates,
    "nn.delta_rule_log_prefix": evaluate_delta_rule_log_prefix,
    "nn.gdn_convolution": evaluate_gdn_convolution,
    "nn.gdn_fused_q8": evaluate_gdn_fused_q8,
    "nn.gdn_recurrent_core": evaluate_gdn_recurrent_core,
    "nn.gdn_state_slice": evaluate_gdn_state_slice,
}
