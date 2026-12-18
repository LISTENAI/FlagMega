# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference evaluation for norm operators."""

from __future__ import annotations

import math

from flagmega.evaluator.providers.tensor_helpers import norm_stats_value
from flagmega.ir.ops.compute_profile import require_host_reference
from flagmega.ir.ops.nn.norm.norm_common import (
    gate_activation_value,
    norm_apply_value,
    norm_apply_wide,
    repack_default_vector,
    unpack_default_vector,
)
from flagmega.ir.ops.nn.norm.rms_norm import rms_norm
from flagmega.ir.ops.tensors.pack import pack_physical
from flagmega.ir.ops.tensors.unpack import unpack_physical
from flagmega.ir.types import VectorType
from flagmega.ir.types.axis import normalize_axis
from flagmega.ir.types.distributed_inference import tensor_of


def evaluate_bind_norm_stats(cls, node, arguments, context):
    del node, context
    return cls.stats.read(arguments)


def evaluate_gated_norm_apply(cls, node, arguments, context):
    value = cls.value.read(arguments)
    normalized = norm_apply_wide(
        value,
        cls.stats.read(arguments),
        cls.scale.read(arguments),
        cls.bias.read(arguments),
        axis=int(node.attrs["axis"]),
        epsilon=float(node.attrs["epsilon"]),
        use_mean=bool(node.attrs["use_mean"]),
        round_before_scale=bool(node.attrs.get("round_before_scale", False)),
    )
    gated = normalized * gate_activation_value(
        cls.gate.read(arguments), str(node.attrs.get("activation", "sigmoid")))
    return gated.to(dtype=context.torch_dtype(tensor_of(node.type).dtype))


def evaluate_layer_norm(cls, node, arguments, context):
    del context
    value = cls.value.read(arguments)
    stats = norm_stats_value(
        value,
        axis=int(node.attrs["axis"]),
        use_mean=bool(node.attrs["use_mean"]),
    )
    return norm_apply_value(
        value,
        stats,
        cls.scale.read(arguments),
        cls.bias.read(arguments),
        axis=int(node.attrs["axis"]),
        epsilon=float(node.attrs["epsilon"]),
        use_mean=bool(node.attrs["use_mean"]),
        round_before_scale=bool(node.attrs.get("round_before_scale", False)),
    )


def evaluate_norm_apply(cls, node, arguments, context):
    require_host_reference(node)
    input_type = tensor_of(context.types[cls.value.read(node.inputs)])
    scale_type = tensor_of(context.types[cls.scale.read(node.inputs)])
    bias_type = tensor_of(context.types[cls.bias.read(node.inputs)])
    value = unpack_default_vector(cls.value.read(arguments), input_type)
    if node.attrs.get("input_dtype") is not None:
        value = value.to(dtype=context.torch_dtype(node.attrs["input_dtype"]))
    scale = unpack_default_vector(cls.scale.read(arguments), scale_type)
    bias = unpack_default_vector(cls.bias.read(arguments), bias_type)
    output = norm_apply_value(
        value,
        cls.stats.read(arguments),
        scale,
        bias,
        axis=int(node.attrs["axis"]),
        epsilon=float(node.attrs["epsilon"]),
        use_mean=bool(node.attrs["use_mean"]),
        round_before_scale=bool(node.attrs.get("round_before_scale", False)),
    )
    output_type = tensor_of(node.type)
    dtype = output_type.dtype.elem_type if isinstance(output_type.dtype, VectorType) else output_type.dtype
    # norm_apply_value has already rounded to the input scalar dtype.
    # A final conversion must not remove that earlier semantic boundary.
    output = output.to(dtype=context.torch_dtype(dtype))
    return repack_default_vector(output, output_type)


def evaluate_rms_norm(cls, node, arguments, context):
    require_host_reference(node)
    return rms_norm(
        cls.value.read(arguments),
        cls.weight.read(arguments),
        epsilon=float(cls.epsilon.read(arguments, node.attrs)),
        weight_bias=float(cls.weight_bias.read(arguments, node.attrs)),
    )


def evaluate_vectorized_rms_norm(cls, node, arguments, context):
    value = cls.value.read(arguments)
    weight = cls.weight.read(arguments)
    value_type = tensor_of(context.types[cls.value.read(node.inputs)])
    weight_type = tensor_of(context.types[cls.weight.read(node.inputs)])
    assert isinstance(value_type.dtype, VectorType)
    assert isinstance(weight_type.dtype, VectorType)
    value_axes = tuple(node.attrs["value_axes"])
    weight_axes = tuple(node.attrs["weight_axes"])
    scalar_value = unpack_physical(value, value_type.rank, value_type.dtype.lanes, value_axes)
    scalar_weight = unpack_physical(weight, weight_type.rank, weight_type.dtype.lanes, weight_axes)
    extent = int(node.attrs["logical_extent"])
    normalized = rms_norm(
        scalar_value[..., :extent],
        scalar_weight[:extent],
        epsilon=float(node.attrs["epsilon"]),
        weight_bias=float(node.attrs["weight_bias"]),
    )
    padded = scalar_value.new_zeros(scalar_value.shape)
    padded[..., :extent] = normalized
    return pack_physical(padded, value_type.rank, value_type.dtype.lanes, value_axes)


def evaluate_norm_stats(cls, node, arguments, context):
    from flagmega.ir.ops.compute_profile import require_host_reference
    require_host_reference(node)
    value_type = tensor_of(context.types[cls.value.read(node.inputs)])
    value = unpack_default_vector(cls.value.read(arguments), value_type)
    group = node.attrs.get("reduction_group_size", 1)
    if group > 1 or node.attrs.get("reduction_order", "unspecified") != "unspecified":
        torch = context.torch
        axis = normalize_axis(int(node.attrs["axis"]), value.ndim)
        outer = value.shape[:axis]
        if node.attrs.get("reduction_order") == "tile_fma":
            from flagmega.evaluator.math_ref.fp_emulation.norm import tiled_squares
            square, total = tiled_squares(value.float(), axis=axis, group=group,
                                           block=node.attrs["reduction_block_size"], torch=torch,
                                           traversal=node.attrs.get("reduction_block_traversal", "forward"))
            grouped = None
        elif node.attrs.get("reduction_order") == "group_fma":
            from flagmega.evaluator.math_ref.fp_emulation.norm import grouped_squares
            square, total = grouped_squares(value.float(), axis=axis, group=group,
                                            seed=node.attrs.get("reduction_group_seed_index", 0), torch=torch)
        else:
            grouped = value.float().reshape(*outer, -1, group)
            square = torch.zeros_like(grouped[..., 0])
            total = torch.zeros_like(square)
            for column in range(group):
                square = square + grouped[..., column].square()
                if node.attrs["use_mean"]:
                    total = total + grouped[..., column]
        count = square.shape[-1]
        tile = 1 << (count - 1).bit_length()
        square = torch.nn.functional.pad(square, (0, tile - count))
        total = torch.nn.functional.pad(total, (0, tile - count))
        tree_group = node.attrs.get("reduction_tree_group_size")
        if tree_group is not None:
            square = square.reshape(*outer, -1, tree_group)
            total = total.reshape(*outer, -1, tree_group)
            local_lanes = torch.arange(tree_group, device=value.device)
            local_mask = tree_group // 2
            while local_mask:
                square = square + square.index_select(-1, local_lanes ^ local_mask)
                total = total + total.index_select(-1, local_lanes ^ local_mask)
                local_mask //= 2
            square, total = square[..., 0], total[..., 0]
            tile //= tree_group
        lanes = torch.arange(tile, device=value.device)
        mask = tile // 2
        while mask:
            square = square + square.index_select(-1, lanes ^ mask)
            total = total + total.index_select(-1, lanes ^ mask)
            mask //= 2
        shape = (1, *outer, *((1,) * (value.ndim - axis)))
        square = square[..., :1].reshape(shape)
        return torch.cat((total[..., :1].reshape(shape), square), dim=0) if node.attrs["use_mean"] else square
    return norm_stats_value(
        value,
        axis=int(node.attrs["axis"]),
        use_mean=bool(node.attrs["use_mean"]),
    )


def evaluate_l2_normalization(cls, node, arguments, context):
    torch = context.torch
    value = cls.value.read(arguments)
    wide = value.float()
    group = node.attrs.get("reduction_group_size", 1)
    if group == 1:
        square_sum = wide.square().sum(dim=node.attrs["axes"], keepdim=True)
    else:
        axes = tuple(normalize_axis(axis, value.ndim) for axis in node.attrs["axes"])
        outer = tuple(axis for axis in range(value.ndim) if axis not in axes)
        order = (*outer, *axes)
        outer_shape = tuple(value.shape[axis] for axis in outer)
        capacity = math.prod(value.shape[axis] for axis in axes)
        grouped = wide.permute(order).reshape(*outer_shape, capacity // group, group)
        total = torch.zeros_like(grouped[..., 0])
        for column in range(group):
            total = total + grouped[..., column].square()
        count = total.shape[-1]
        tile = 1 << (count - 1).bit_length()
        total = torch.nn.functional.pad(total, (0, tile - count))
        lanes = torch.arange(tile, device=total.device)
        mask = tile // 2
        while mask:
            total = total + total.index_select(-1, lanes ^ mask)
            mask //= 2
        square_sum = total[..., :1].reshape(*outer_shape, *((1,) * len(axes)))
        square_sum = square_sum.permute(tuple(order.index(axis) for axis in range(value.ndim)))
    epsilon = node.attrs["epsilon"]
    stabilized = square_sum + epsilon if node.attrs["epsilon_mode"] == "add" else square_sum.clamp_min(epsilon)
    if value.is_cuda and node.attrs.get("math_mode", "fast") == "fast":
        from flagmega.evaluator.math_ref.fp_emulation.l2 import normalize
        return normalize(wide, stabilized,
                         reciprocal=node.attrs["division_mode"] == "reciprocal_multiply").to(value.dtype)
    denominator = torch.sqrt(stabilized)
    result = (wide * (1. / denominator) if node.attrs["division_mode"] == "reciprocal_multiply"
              else wide / denominator)
    return result.to(value.dtype)


def evaluate_add_rms_norm_q8_prepare(cls, node, arguments, context):
    from flagmega.evaluator.math_ref.quantized.iq4_xs_q8_1 import evaluate_prepare

    source, addend, scale = arguments
    residual = (source + addend).to(addend.dtype)
    stats = residual.reshape(-1, node.attrs["logical_k"]).float().square().sum(dim=1)
    norm = normalized_bf16(residual, stats, scale, node.attrs["epsilon"])
    return residual, evaluate_prepare(node, norm, context)


def evaluate_dual_rms_norm_q8_prepare(cls, node, arguments, context):
    import torch

    from flagmega.evaluator.math_ref.quantized.iq4_xs_q8_1 import evaluate_prepare

    left, left_scale, right, right_scale = arguments
    epsilon = node.attrs["epsilon"]
    width = node.attrs["logical_k"] // 2

    def normalize(value, scale):
        stats = value.reshape(-1, width).float().square().sum(dim=1)
        return normalized_bf16(value, stats, scale, epsilon)

    return evaluate_prepare(node, torch.cat((normalize(left, left_scale), normalize(right, right_scale)), dim=1),
                            context)


def evaluate_norm_apply_q8_prepare(cls, node, arguments, context):
    from flagmega.evaluator.math_ref.quantized.iq4_xs_q8_1 import evaluate_prepare

    value, stats, scale = arguments
    norm = normalized_bf16(value, stats, scale, node.attrs["epsilon"])
    packed = evaluate_prepare(node, norm, context)
    return (norm.reshape_as(value), packed) if node.attrs["dual_output"] else packed


def normalized_bf16(value, stats, scale, epsilon, width=None):
    width = scale.numel() if width is None else width
    wide = value.reshape(-1, width).float()
    inv_rms = (stats.reshape(-1, 1) / width).clamp_min(0.0).add(epsilon).rsqrt()
    return (wide * inv_rms * scale.reshape(width).float() + 0.0).to(value.dtype)


HANDLERS = {
    "nn.bind_norm_stats": evaluate_bind_norm_stats,
    "nn.gated_norm_apply": evaluate_gated_norm_apply,
    "nn.layer_norm": evaluate_layer_norm,
    "nn.norm_apply": evaluate_norm_apply,
    "nn.rms_norm": evaluate_rms_norm,
    "nn.vectorized_rms_norm": evaluate_vectorized_rms_norm,
    "nn.add_rms_norm_q8_prepare": evaluate_add_rms_norm_q8_prepare,
    "nn.dual_rms_norm_q8_prepare": evaluate_dual_rms_norm_q8_prepare,
    "nn.l2_normalization": evaluate_l2_normalization,
    "nn.norm_apply_q8_prepare": evaluate_norm_apply_q8_prepare,
    "nn.norm_stats": evaluate_norm_stats,
}
