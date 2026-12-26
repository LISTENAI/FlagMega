# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference evaluation for residual operators."""

from __future__ import annotations

from dataclasses import replace
from math import prod

from flagmega.ir.core.model import logical_type
from flagmega.ir.formats.quantized import decode_native_rows
from flagmega.ir.ops.math.block_scaled_matmul import BlockScaledMatMul
from flagmega.ir.ops.math.matmul import matmul_value
from flagmega.ir.ops.nn.moe.routed_experts import ROUTED_ACC_SCALE, ordered_combine
from flagmega.ir.ops.nn.norm.norm_common import repack_default_vector, unpack_default_vector
from flagmega.ir.ops.nn.residual.gated_residual_inject import _down_attrs
from flagmega.ir.ops.nn.residual.hc_pre import (
    _HC_COUNT,
    _HC_DOWN_TILE,
    _HC_PACKED,
    _HC_RANK,
    _HC_UP_TILE,
    _HC_WIDTH,
    HcPreDownGate,
    HcPreNorm,
    _decode_planar,
    _numpy_bf16,
    _numpy_f32,
)
from flagmega.ir.types import DType, VectorType
from flagmega.ir.types.distributed_inference import tensor_of


def evaluate_gated_residual_inject(cls, node, arguments, context):
    streams, activation, weight, shared, routed, injection, *extra = arguments
    if mode := node.attrs.get("down_activation_quantization"):
        projection = replace(node, attrs=_down_attrs(mode))
        shared = BlockScaledMatMul.evaluate(projection, (shared, *extra), context)
    elif node.attrs.get("preweighted_parts"):
        routed = ordered_combine(routed)
    elif extra:
        routed = ordered_combine(routed, extra[0],
                                 zero_start=tensor_of(context.types[node.inputs[4]]).dtype == DType.BFLOAT16)
    if node.attrs["gate_reduction"] == "precomputed":
        if tensor_of(context.types[node.inputs[4]]).dtype == DType.INT32:
            routed = routed.float() * (1.0 / ROUTED_ACC_SCALE)
        logit = activation
    elif node.attrs["gate_reduction"] == "matmul":
        logit = matmul_value(activation, weight.float().transpose(-2, -1), None, context)
    else:
        logit = (activation * weight.float()).sum(dim=-1, keepdim=True)
    merged = routed + shared * logit.sigmoid()
    if streams is None:
        return merged
    count = streams.shape[1] // shared.shape[1]
    start = node.attrs["inject_offset"]
    gate = injection[:, start:start + count]
    if node.attrs["apply_inject_scale"]:
        gate = (gate * node.attrs["inject_pre_scale"]).sigmoid() * node.attrs["inject_post_scale"]
    result = streams + (merged[:, None, :] * gate[:, :, None]).reshape(streams.shape)
    return result.bfloat16().float() if node.attrs.get("round_output_bf16") else result


def evaluate_hc_pre_norm(cls, node, arguments, context):
    streams, residual, weight, *injection = arguments
    attrs = node.attrs
    dtype = streams.dtype
    streams = streams.float()
    if len(injection) >= 3:
        _, logit, routed, *route_scores = injection
        if route_scores:
            routed = ordered_combine(routed.float(), route_scores[0], zero_start=routed.dtype == context.torch.bfloat16)
        elif routed.dtype == context.torch.int32:
            routed = routed.float() * (1.0 / ROUTED_ACC_SCALE)
        residual = logit.sigmoid() * residual + routed
    if injection:
        updated = (streams.reshape(streams.shape[0], attrs["hc_count"], -1)
                   + injection[0][:, :, None] * residual[:, None, :]).reshape(streams.shape)
    else:
        updated = streams if residual is None else streams + residual.float()
    if residual is not None:
        updated = (updated.bfloat16() if attrs.get("round_output_bf16") else updated).to(dtype)
    groups = updated.float().reshape(updated.shape[0], attrs["hc_count"], -1)
    variance = groups.square().sum(dim=-1, keepdim=True) / groups.shape[-1]
    inverse = (variance + attrs["epsilon"]).rsqrt()
    if attrs.get("emit_inv_rms"):
        output = inverse.squeeze(-1)
        return output if residual is None else (updated, output)
    normalized = groups * inverse
    normalized = normalized.flatten(1)
    flat = normalized * (weight.float().reshape(-1, normalized.shape[-1]) + attrs["weight_bias"])
    output = flat.to(context.torch_dtype(attrs["output_dtype"]))
    return output if residual is None else (updated, output)


def evaluate_hc_pre_down_gate(cls, node, arguments, context):
    down, = arguments
    attrs = node.attrs
    up_rank = attrs["up_rank"]
    up = context.torch.nn.functional.silu(down[:, :up_rank] * attrs["down_scale"])
    if down.shape[1] == up_rank:
        return up
    return up, (down[:, up_rank:] * attrs["inject_in_scale"]).sigmoid() * attrs["inject_out_scale"]


def evaluate_hc_pre_collapse(cls, node, arguments, context):
    norm, up = arguments
    shape = (norm.shape[0], node.attrs["hc_count"], -1)
    return (norm * up.sigmoid()).reshape(shape).sum(dim=1) * node.attrs["stream_scale"]


def evaluate_hc_norm_down_gate(cls, node, arguments, context):
    streams, residual, weight, down_weight = arguments
    attrs = node.attrs
    norm = HcPreNorm.evaluate(replace(node, attrs={
        "hc_count": _HC_COUNT, "output_dtype": "float32",
        "weight_bias": attrs["weight_bias"], "epsilon": attrs["epsilon"],
    }), (streams, residual, weight), context)
    updated, normalized = (None, norm) if residual is None else norm
    layout = attrs["weight_layout"]
    if layout == "legacy":
        matrix = _decode_planar(down_weight, context, _HC_PACKED)
    else:
        head = _decode_planar(down_weight[:_HC_RANK], context, _HC_PACKED, _HC_DOWN_TILE, layout)
        if down_weight.shape[0] > _HC_RANK:
            gates = _decode_planar(down_weight[_HC_RANK:], context, _HC_PACKED, _HC_COUNT, layout)
            head = context.torch.cat((head, gates))
        matrix = head
    down = normalized @ matrix.T
    gate = HcPreDownGate.evaluate(replace(node, attrs={
        "up_rank": _HC_RANK, "down_scale": attrs["down_scale"],
        "inject_in_scale": 0.25, "inject_out_scale": 2.0,
    }), (down,), context)
    fields = (normalized, *(gate if isinstance(gate, tuple) else (gate,)))
    return fields if updated is None else (*fields, updated)


def evaluate_hc_up_collapse(cls, node, arguments, context):
    norm, head, weight = arguments
    layout = node.attrs["weight_layout"]
    if layout == "legacy":
        half = _HC_WIDTH // 2
        matrices = []
        for packed, cols in zip(weight.split(_HC_COUNT * half), (64, 32), strict=True):
            dense = _decode_planar(packed, context, _HC_RANK, tile=_HC_COUNT * cols)
            matrices.append(dense.reshape(half // cols, _HC_COUNT, cols, _HC_RANK)
                            .permute(1, 0, 2, 3).reshape(_HC_COUNT, half, _HC_RANK))
        matrix = context.torch.cat(matrices, dim=1)
    else:
        cols = _HC_UP_TILE
        dense = _decode_planar(weight, context, _HC_RANK, tile=_HC_COUNT * cols, layout=layout)
        matrix = dense.reshape(_HC_WIDTH // cols, _HC_COUNT, cols, _HC_RANK).permute(1, 0, 2, 3)
    projected = head @ matrix.reshape(_HC_PACKED, _HC_RANK).T
    return (norm * projected.sigmoid()).reshape(1, _HC_COUNT, _HC_WIDTH).sum(1) * node.attrs["stream_scale"]


def evaluate_hyper_inject(cls, node, arguments, context):
    streams, value, injection = arguments
    tokens, gates = injection.shape
    contribution = value.reshape(tokens, 1, -1) * injection.reshape(tokens, gates, 1)
    if not hasattr(context, "torch"):
        np = context.numpy
        result = _numpy_f32(streams, np) + contribution.reshape(streams.shape)
        if streams.dtype == np.uint16:
            return _numpy_bf16(result, np)
        if node.attrs.get("round_output_bf16"):
            return _numpy_f32(_numpy_bf16(result, np), np)
        return result
    result = streams.float() + contribution.reshape(streams.shape)
    if node.attrs.get("round_output_bf16"):
        result = result.bfloat16()
    return result.to(streams.dtype)


def evaluate_mhc_post(cls, node, arguments, context):
    value = cls.value.read(arguments).float()
    residual = cls.residual.read(arguments)
    if isinstance(tensor_of(context.types[cls.value.read(node.inputs)]).dtype, VectorType):
        value = value.reshape(value.shape[0], residual.shape[-1])
    residual_dtype = residual.dtype
    if node.attrs.get("residual_input_dtype") is not None:
        residual = residual.to(getattr(context.torch, node.attrs["residual_input_dtype"]))
    post = cls.post.read(arguments).float()
    comb = cls.comb.read(arguments).float()
    # out[t, j, h] = sum_i comb[t, i, j] * residual[t, i, h] + post[t, j] * value[t, h]
    if node.attrs.get("accumulation_mode", "residual_then_value") == "value_fma_first":
        if residual.shape[-2]:
            initial = comb[:, 0, :, None] * residual[:, 0, None, :].float()
            output = context.torch.addcmul(initial, post.unsqueeze(-1), value.unsqueeze(-2))
        else:
            output = post.unsqueeze(-1) * value.unsqueeze(-2)
        for source in range(1, residual.shape[-2]):
            output = context.torch.addcmul(output, comb[:, source, :, None],
                                           residual[:, source, None, :].float())
    else:
        mixed = context.torch.einsum("tij,tih->tjh", comb, residual.float())
        output = mixed + post.unsqueeze(-1) * value.unsqueeze(-2)
    dtype = (getattr(context.torch, node.attrs["output_dtype"])
             if node.attrs.get("output_dtype") is not None else residual_dtype)
    return output.to(dtype)


def evaluate_mhc_pre(cls, node, arguments, context):
    torch = context.torch
    streams = cls.streams.read(arguments)
    projection = cls.projection.read(arguments).float()
    base = cls.base.read(arguments).float()
    scale = cls.scale.read(arguments).float()
    attrs = node.attrs
    epsilon = float(attrs["epsilon"])
    sinkhorn_epsilon = float(attrs["sinkhorn_epsilon"])
    hc = streams.shape[-2]
    flat = streams.reshape(streams.shape[0], -1).float()
    # RMS normalization over the flattened streams, without a mean term.
    if attrs.get("projection_reduction", "parallel") == "stream_fma_128":
        from flagmega.ir.ops.nn.residual.mhc_ordered_projection import ordered_stream_projection
        products, squares = ordered_stream_projection(streams, projection, attrs["projection_splits"], torch)
        mixes = products * torch.rsqrt(squares[:, None] / flat.shape[-1] + epsilon)
    elif attrs.get("projection_reduction") == "contiguous_tf32":
        from flagmega.ir.ops.nn.residual.mhc_contiguous_projection import contiguous_tf32_projection
        products, squares = contiguous_tf32_projection(streams, projection, attrs["projection_splits"], torch)
        mixes = products * torch.rsqrt(squares[:, None] / flat.shape[-1] + epsilon)
    else:
        mixes = (flat @ projection.t()) * torch.rsqrt(
            flat.square().mean(-1, keepdim=True) + epsilon)
    # The floor on pre_mix is vLLM's ``hc_eps``, which this op carries as
    # sinkhorn_epsilon -- not the RMS epsilon above. GLM-5.3 sets them to
    # 1e-6 and 1e-5, so confusing the two biases every stream coefficient.
    pre = torch.sigmoid(mixes[:, :hc] * scale[0] + base[:hc]) + sinkhorn_epsilon
    post = torch.sigmoid(mixes[:, hc:2 * hc] * scale[1] + base[hc:2 * hc]) \
        * float(attrs["post_multiplier"])
    comb = mixes[:, 2 * hc:].reshape(-1, hc, hc) * scale[2] + base[2 * hc:].reshape(1, hc, hc)
    comb = torch.softmax(comb, dim=-1) + sinkhorn_epsilon
    comb = comb / (comb.sum(dim=-2, keepdim=True) + sinkhorn_epsilon)
    for _ in range(int(attrs["sinkhorn_iterations"]) - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + sinkhorn_epsilon)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + sinkhorn_epsilon)
    collapsed_dtype = (getattr(torch, attrs["collapsed_dtype"])
                       if attrs.get("collapsed_dtype") is not None else streams.dtype)
    plane = (streams.to(getattr(torch, attrs["collapse_input_dtype"]))
             if attrs.get("collapse_input_dtype") is not None else streams).float()
    if attrs.get("collapse_reduction", "sum") == "sequential_fma":
        collapsed = torch.zeros_like(plane[:, 0])
        for source in range(hc):
            collapsed = torch.addcmul(collapsed, pre[:, source, None], plane[:, source])
    else:
        collapsed = (pre.unsqueeze(-1) * plane).sum(dim=1)
    collapsed = collapsed.to(collapsed_dtype)
    lanes = tuple(attrs.get("output_lanes", ()))
    collapsed = collapsed.reshape(streams.shape[0], streams.shape[-1] // prod(lanes), *lanes)
    return post, comb, collapsed


def _hc8_project(value, codes, scales, context):
    torch = context.torch
    blocks = codes.view(torch.int8).to(torch.float32).reshape(codes.shape[0], -1, 32)
    weight = (blocks * scales.to(torch.float32).unsqueeze(-1)).reshape(codes.shape)
    return matmul_value(value.to(torch.float32), weight.transpose(0, 1), None, context)


def evaluate_hc8_up_collapse(cls, node, arguments, context):
    del cls
    torch = context.torch
    norm_x, head, up_weight, up_scale, *reconstruction = arguments
    up = _hc8_project(head, up_weight, up_scale, context)
    hc = int(node.attrs["hc_count"])
    if reconstruction:
        inverse, weight = reconstruction
        flat = (norm_x.float().reshape(norm_x.shape[0], hc, -1) * inverse[:, :, None]).flatten(1)
        norm_x = (flat * (weight.float().reshape(-1, flat.shape[1]) + node.attrs.get("weight_bias", 0.0))).bfloat16()
    collapsed = (norm_x.to(torch.float32) * torch.sigmoid(up)).reshape(norm_x.shape[0], hc, -1).sum(dim=1)
    mixed = collapsed * float(node.attrs["stream_scale"])
    if node.attrs.get("output_dtype") == "bfloat16":
        mixed = mixed.bfloat16()
    if node.attrs.get("capture_tap"):
        return mixed, mixed[-node.attrs.get("tap_window", len(mixed)):].to(torch.bfloat16)
    return mixed


def evaluate_hc8_pre_mix(cls, node, arguments, context):
    torch = context.torch
    streams, residual, injection, affine, down_weight, down_scale, up_weight, up_scale = arguments
    updated = (streams if residual is None else
               evaluate_hyper_inject(cls, node, (streams, residual, injection), context))
    attrs = node.attrs
    grouped = updated.reshape(8, _HC_COUNT, _HC_WIDTH)
    inverse = (grouped.square().mean(dim=-1, keepdim=True) + attrs["epsilon"]).rsqrt()
    norm = (grouped * inverse).flatten(1) * (affine.float().reshape(-1) + attrs["weight_bias"])
    down = _hc8_project(norm, down_weight, down_scale, context) * 0.25
    head = torch.nn.functional.silu(down[:, :_HC_RANK])
    up = _hc8_project(head, up_weight, up_scale, context)
    mixed = (norm * up.sigmoid()).reshape_as(grouped).sum(dim=1) * attrs["stream_scale"]
    outputs = [mixed]
    if attrs["capture_tap"]:
        outputs.append(mixed.bfloat16())
    if down.shape[1] > _HC_RANK:
        outputs.append(2.0 * down[:, _HC_RANK:].sigmoid())
    if residual is not None:
        outputs.append(updated)
    return tuple(outputs)


def evaluate_hc_gate_scale(cls, node, arguments, context):
    inject = cls.inject.read(arguments)
    value = cls.value.read(arguments)
    multiplier = float(node.attrs.get("gate_multiplier", 2.0))
    sigmoid = context.torch.sigmoid(inject.float()).to(inject.dtype)
    gate = (sigmoid.float() * multiplier).to(inject.dtype)
    output = gate.float().unsqueeze(-1) * value.float().unsqueeze(-2)
    return output.to(value.dtype)


def evaluate_hc_up_collapse_rows(cls, node, arguments, context):
    streams, inverse, affine, head, weight = arguments
    norm = ((streams.reshape(streams.shape[0], _HC_COUNT, -1) * inverse.unsqueeze(-1)).reshape_as(streams)
            * (affine.float().reshape(1, -1) + node.attrs["weight_bias"]))
    matrix = decode_native_rows(weight, node.attrs["weight_encoding"]).half().float()
    gated = norm * (head.half().float() @ matrix.T).sigmoid()
    return gated.reshape(norm.shape[0], _HC_COUNT, -1).sum(1) * node.attrs["stream_scale"]


def evaluate_hc_inject_norm_rows(cls, node, arguments, context):
    streams, value, injection, affine = arguments
    groups = streams.reshape(streams.shape[0], _HC_COUNT, -1)
    if value is not None:
        groups = groups + value.unsqueeze(1) * injection.unsqueeze(-1)
    inverse = (groups.square().sum(-1) / groups.shape[-1] + node.attrs["epsilon"]).rsqrt()
    norm = ((groups * inverse.unsqueeze(-1)).reshape_as(streams)
            * (affine.float().reshape(1, -1) + node.attrs["weight_bias"]))
    return (*(() if value is None else (groups.reshape_as(streams),)), norm.half(), inverse)


def evaluate_hc_inject_routed_rows(cls, node, arguments, context):
    streams, rows, shared, gate, injection = arguments
    routes = rows.float().reshape(streams.shape[0], -1, rows.shape[1])
    value = routes[:, 0]
    for route in range(1, routes.shape[1]):
        value = value + routes[:, route]
    value = value + shared * gate
    return (
        streams.reshape(streams.shape[0], _HC_COUNT, -1) + value.unsqueeze(1) * injection.unsqueeze(-1)
    ).reshape_as(streams)


def evaluate_query_norm_rope_rows(cls, node, arguments, context):
    projection, scale, cosine, sine = arguments
    heads, rotary = node.attrs["heads"], node.attrs["rotary_dim"]
    value = projection.reshape(projection.shape[0], heads, 2, -1)[:, :, 0]
    value = value * (value.square().mean(-1, keepdim=True) + node.attrs["epsilon"]).rsqrt() * scale
    turned, rest = value[..., :rotary], value[..., rotary:]
    low, high = turned.chunk(2, dim=-1)
    turned = turned * cosine + context.torch.cat((-high, low), dim=-1) * sine
    return repack_default_vector(context.torch.cat((turned, rest), dim=-1), logical_type(node.type))


def evaluate_gated_attention_rows(cls, node, arguments, context):
    attention, projection = arguments
    attention = unpack_default_vector(attention, logical_type(context.module.node_map[node.inputs[0]].type))
    gate = projection.reshape(attention.shape[0], attention.shape[1], 2, -1)[:, :, 1]
    return (attention * gate.sigmoid()).flatten(1).half()


def evaluate_gate_dot_rows(cls, node, arguments, context):
    value, weight = arguments
    return (value * weight.reshape(1, -1)).sum(-1, keepdim=True).sigmoid()


HANDLERS = {
    "nn.gated_residual_inject": evaluate_gated_residual_inject,
    "nn.hc_pre_norm": evaluate_hc_pre_norm,
    "nn.hc_pre_down_gate": evaluate_hc_pre_down_gate,
    "nn.hc_pre_collapse": evaluate_hc_pre_collapse,
    "nn.hc8_up_collapse": evaluate_hc8_up_collapse,
    "nn.hc_gate_scale": evaluate_hc_gate_scale,
    "nn.hc8_pre_mix": evaluate_hc8_pre_mix,
    "nn.hc_norm_down_gate": evaluate_hc_norm_down_gate,
    "nn.hc_up_collapse": evaluate_hc_up_collapse,
    "nn.hc_up_collapse_rows": evaluate_hc_up_collapse_rows,
    "nn.hc_inject_norm_rows": evaluate_hc_inject_norm_rows,
    "nn.hc_inject_routed_rows": evaluate_hc_inject_routed_rows,
    "nn.query_norm_rope_rows": evaluate_query_norm_rope_rows,
    "nn.gated_attention_rows": evaluate_gated_attention_rows,
    "nn.gate_dot_rows": evaluate_gate_dot_rows,
    "nn.hyper_inject": evaluate_hyper_inject,
    "nn.mhc_post": evaluate_mhc_post,
    "nn.mhc_pre": evaluate_mhc_pre,
}
