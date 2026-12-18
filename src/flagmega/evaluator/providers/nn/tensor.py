# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference evaluation for tensor operators."""

from __future__ import annotations

from math import sqrt

from flagmega.evaluator.providers.tensor_helpers import dequantize_e2m1
from flagmega.ir.ops.nn.tensor.image_primitives import (
    RotaryPairs,
    _gated_residual,
    _layer_or_rms,
    _partitioned_amax,
    _scale_value,
)


def evaluate_block_scaled_fp4_mat_mul(cls, node, arguments, context):
    x, packed, block_scale, tensor_scale = arguments
    weight = dequantize_e2m1(packed, block_scale, tensor_scale,
                            swizzled=node.attrs["swizzled"], dtype=x.dtype)
    return context.torch.nn.functional.linear(x, weight)


def evaluate_row_normalize(cls, node, arguments, context):
    value, *weight = arguments
    x = value.float()
    epsilon = node.attrs["epsilon"]
    mode = node.attrs["mode"]
    if mode == "l2_scaled":
        x = (x / x.norm(dim=-1, keepdim=True).clamp_min(epsilon)).to(value.dtype)
        x = x * sqrt(x.shape[-1])
    else:
        x = _layer_or_rms(x, mode, epsilon)
        if node.attrs["round_before_weight"]:
            x = x.to(value.dtype)
    if weight:
        scale = weight[0]
        if node.attrs["weight_offset"]:
            scale = scale.float() + node.attrs["weight_offset"]
        x = x * scale
    x = x.to(value.dtype)
    if node.attrs.get("apply_silu", False):
        x = x.float()
        x = x * x.sigmoid()
    return x.to(value.dtype)


def evaluate_pointwise_activation(cls, node, arguments, context):
    value, = arguments
    if node.attrs["mode"] == "tanh":
        return value.tanh()
    if node.attrs["mode"] == "clamp_unit":
        return value.clamp(-1, 1)
    return context.torch.nn.functional.gelu(value, approximate="tanh")


def evaluate_rotary_pairs(cls, node, arguments, context):
    x, table = arguments
    torch = context.torch
    if node.attrs["interleaved"]:
        a, b = x[..., ::2], x[..., 1::2]
    else:
        a, b = x.chunk(2, dim=-1)
    cos, sin = (table[:, None, axis] for axis in range(2))
    if node.attrs["round_products"]:
        cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    real = a * cos - b * sin
    imag = b * cos + a * sin
    result = (torch.stack((real, imag), dim=-1).flatten(-2) if node.attrs["interleaved"]
              else torch.cat((real, imag), dim=-1))
    return result.to(x.dtype)


def evaluate_sequence_attention(cls, node, arguments, context):
    q, k, v, *prefix = arguments
    if prefix:
        pk, pv = prefix
        k = context.torch.cat((pk, k), dim=0)
        v = context.torch.cat((pv, v), dim=0)
    q, k, v = (x.transpose(0, 1).unsqueeze(0) for x in (q, k, v))
    grouped = q.shape[1] // k.shape[1]
    if grouped > 1:
        k, v = (x.repeat_interleave(grouped, dim=1) for x in (k, v))
    out = context.torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=node.attrs["causal"])
    return out.squeeze(0).transpose(0, 1).contiguous()


def evaluate_timestep_features(cls, node, arguments, context):
    from math import log

    torch = context.torch
    sigma, = arguments
    half = node.attrs["width"] // 2
    scale = node.attrs["timestep_scale"]
    # Preserve the upstream BF16 timestep round trip.
    t = ((sigma * scale).bfloat16() / scale).float() * scale
    freq = torch.exp(torch.arange(half, dtype=torch.float32, device=sigma.device)
                     * (-log(node.attrs["max_period"]) / half))
    angles = t[:, None] * freq
    return torch.cat((angles.cos(), angles.sin()), -1).bfloat16()


def evaluate_causal_conv_frame(cls, node, arguments, context):
    x, w, bias, *residual = arguments
    if node.attrs.get("weight_layout", "oihw") == "hwio":
        w = w.permute(3, 2, 0, 1)
    elif w.ndim == 5:
        # T=1 with a zero causal past uses only the last temporal tap.
        w = w[:, :, -1]
    value = context.torch.nn.functional.conv2d(
        x.permute(2, 0, 1)[None], w, bias, padding=(w.shape[-2] // 2, w.shape[-1] // 2))
    value = value[0].permute(1, 2, 0).contiguous()
    if residual:
        value = (value.float() + residual[0].float()).to(x.dtype)
    return value


def evaluate_spatial_upsample(cls, node, arguments, context):
    x, = arguments
    f, t, out = (node.attrs[k] for k in ("factor", "temporal_factor", "channels"))
    if out is None:
        return x.repeat_interleave(f, 0).repeat_interleave(f, 1)
    h, w, c = x.shape
    x = x.repeat_interleave(out * t * f * f // c, -1).reshape(h, w, out, t, f, f)
    return x[:, :, :, -1].permute(0, 3, 1, 4, 2).reshape(h * f, w * f, out)


def evaluate_dense_projection(cls, node, arguments, context):
    functional = context.torch.nn.functional
    projected = functional.linear(*arguments)
    if node.attrs.get("apply_silu"):
        return functional.silu(projected.bfloat16())
    return projected


def evaluate_channels_first_image(cls, node, arguments, context):
    return arguments[0].permute(2, 0, 1).unsqueeze(0).contiguous()


def evaluate_row_norm_scale(cls, node, arguments, context):
    value, scale = arguments
    norm = _layer_or_rms(value.float(), node.attrs["mode"], node.attrs["epsilon"])
    if node.attrs["round_before_scale"]:
        norm = norm.to(value.dtype).float()
    scaled = (norm * _scale_value(scale, node.attrs["scale_offset"])).to(value.dtype)
    if partials := node.attrs.get("amax_partials", 0):
        return scaled, _partitioned_amax(scaled.float().abs().amax(dim=-1), partials, context.torch)
    return scaled


def evaluate_qkrms_norm_ro_pe(cls, node, arguments, context):
    query, key, q_weight, k_weight, table = arguments
    outputs = []
    for value, weight in ((query, q_weight), (key, k_weight)):
        norm = _layer_or_rms(value.float(), "rms", node.attrs["epsilon"])
        if node.attrs["round_before_weight"]:
            norm = norm.to(value.dtype).float()
        normalized = (norm * (weight.float() + node.attrs["weight_offset"])).to(value.dtype)
        outputs.append(RotaryPairs.evaluate(node, (normalized, table), context))
    return tuple(outputs)


def evaluate_gated_residual_norm_scale(cls, node, arguments, context):
    residual_in, update, gate, scale = arguments
    residual = _gated_residual(residual_in, update, gate)
    norm = _layer_or_rms(residual.float(), "layer", node.attrs["epsilon"]).to(residual.dtype)
    scaled = (norm.float() * _scale_value(scale, node.attrs["scale_offset"])).to(residual.dtype)
    if partials := node.attrs.get("amax_partials", 0):
        return residual, scaled, _partitioned_amax(scaled.float().abs().amax(dim=-1), partials, context.torch)
    return residual, scaled


def evaluate_strided_swi_glu(cls, node, arguments, context):
    source, *up = arguments
    gate, value = (source, up[0]) if up else source.chunk(2, dim=-1)
    activation = context.torch.nn.functional.silu(gate.float()).to(gate.dtype)
    out = (activation.float() * value.float()).to(value.dtype)
    if partials := node.attrs.get("amax_partials", 0):
        width = out.shape[1]
        tile = min(1024, 1 << (width - 1).bit_length())
        padded = context.torch.nn.functional.pad(out.float().abs(), (0, -width % tile))
        return out, _partitioned_amax(padded.reshape(-1, tile).amax(dim=-1), partials, context.torch)
    return out


def evaluate_gated_residual_add(cls, node, arguments, context):
    return _gated_residual(*arguments)


HANDLERS = {
    "nn.block_scaled_fp4_matmul": evaluate_block_scaled_fp4_mat_mul,
    "nn.row_normalize": evaluate_row_normalize,
    "nn.pointwise_activation": evaluate_pointwise_activation,
    "nn.rotary_pairs": evaluate_rotary_pairs,
    "nn.sequence_attention": evaluate_sequence_attention,
    "nn.timestep_features": evaluate_timestep_features,
    "nn.causal_conv_frame": evaluate_causal_conv_frame,
    "nn.spatial_upsample": evaluate_spatial_upsample,
    "nn.dense_projection": evaluate_dense_projection,
    "nn.channels_first_image": evaluate_channels_first_image,
    "nn.row_norm_scale": evaluate_row_norm_scale,
    "nn.qk_rms_norm_rope": evaluate_qkrms_norm_ro_pe,
    "nn.gated_residual_norm_scale": evaluate_gated_residual_norm_scale,
    "nn.strided_swiglu": evaluate_strided_swi_glu,
    "nn.gated_residual_add": evaluate_gated_residual_add,
}
