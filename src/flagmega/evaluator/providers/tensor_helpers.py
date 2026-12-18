# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Tensor helpers used by the built-in reference evaluators."""

from __future__ import annotations

from flagmega.errors import EvaluationError
from flagmega.ir.formats.quantized import decode_native_rows
from flagmega.ir.ops.nn.norm.norm_common import normalize_axis


def reference_torch(error_message=None):
    try:
        import torch
    except ImportError as error:
        if error_message is None:
            raise
        raise EvaluationError(error_message) from error
    return torch


def ue8m0_quantize(grouped):
    """Quantize BF16 values carried in FP32 along the last axis.

    Retain the scale's broadcast dimension. The scale floor is applied after
    dividing the group's absolute maximum by 448. NaNs do not contribute to the maximum and clamp to -448 in the
    normalized values, matching fmin(fmax(value, -448), 448).
    """
    import torch

    value = grouped.float()
    maximum = torch.where(torch.isnan(value), 0., value.abs()).amax(-1, keepdim=True)
    raw = (maximum / maximum.new_tensor(448.)).clamp_min(1e-10)
    # Positive normal FP32 bit patterns are ordered. Clearing the fraction
    # after adding its mask implements ceil(log2) without logarithm error at
    # exact powers of two. The scale floor excludes subnormal exponents.
    scale = ((raw.contiguous().view(torch.int32) + 0x7fffff) & 0x7f800000).view(torch.float32)
    normalized = torch.nan_to_num(value / scale, nan=-448., posinf=448., neginf=-448.).clamp(-448., 448.)
    return normalized.to(torch.float8_e4m3fn), scale


def dequantize_e2m1(packed, block_scale, tensor_scale, *, swizzled, dtype):
    """Decode high-nibble-first E2M1 with Comfy Kitchen's output-dtype rounding."""
    import torch

    rows, byte_k = packed.shape
    groups = byte_k // 8
    codes = torch.stack((packed >> 4, packed & 15), dim=-1).long()
    lut = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.,
                        -0., -.5, -1., -1.5, -2., -3., -4., -6.],
                       dtype=dtype, device=packed.device)
    scale = block_scale.to(dtype)
    if swizzled:
        padded_n, padded_g = scale.shape
        scale = (scale.reshape(padded_n // 128, padded_g // 4, 32, 4, 4)
                 .transpose(2, 3).reshape(padded_n // 128, padded_g // 4, 128, 4)
                 .transpose(1, 2).reshape(padded_n, padded_g))[:rows, :groups]
    scale = tensor_scale.to(dtype) * scale
    return (lut[codes].reshape(rows, groups, 16) * scale.unsqueeze(-1)).reshape(rows, byte_k * 2)


def norm_stats_value(value, *, axis: int, use_mean: bool):
    normalized = normalize_axis(axis, value.ndim)
    reduction_axes = tuple(range(normalized, value.ndim))
    source = value.float()
    sum_sq = source.square().sum(dim=reduction_axes, keepdim=True)
    if not use_mean:
        return sum_sq.unsqueeze(0)
    import torch

    total = source.sum(dim=reduction_axes, keepdim=True)
    return torch.cat((total.unsqueeze(0), sum_sq.unsqueeze(0)), dim=0)


def scaled_projection(value, weight, input_scale, projection_scale, *, block_n=128, block_k=128,
                      activation_quantization="dynamic_fp8", reduction_order="relaxed", weight_encoding=None):
    if weight_encoding is not None:
        decoded = decode_native_rows(weight, weight_encoding, logical_k=value.shape[-1])
        return (((value.float() / input_scale) @ decoded.T) * input_scale) * projection_scale
    if reduction_order == "mma_k16":
        import torch
        if input_scale.numel() != 1 or not bool(input_scale == 1):
            raise EvaluationError("Ordered BF16 expert projections require unit input scales.")
        if value.device.type == "cuda":
            projection = torch.mm(value.unsqueeze(0), weight.T, out_dtype=torch.float32).squeeze(0)
        else:
            projection = value.float() @ weight.float().T
        return projection * projection_scale
    # Rank-2 scales are the historical nncase per-expert contract. Rank-3
    # scales are native FP8 inverse scales laid out as [expert, N-block, K-block].
    if projection_scale.ndim == 2:
        from flagmega.ir.formats.block_scaled import block_scaled_linear
        result = block_scaled_linear(value.unsqueeze(0), weight, projection_scale,
                                     block_n=block_n, block_k=block_k,
                                     # Projection rounding belongs to the stage's
                                     # explicit flag, after its input scale.
                                     output_dtype=projection_scale.dtype,
                                     activation_quantization=activation_quantization).squeeze(0)
        return result * input_scale
    return ((value.float() / input_scale) @ weight.float().T) * input_scale * projection_scale
