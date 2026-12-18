# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference conversions between floating-point values and packed NVFP4 operands."""


def quantize_activation(value, amax, *, store_multiplier=False):
    import torch

    rows, width = value.shape
    group = value.float().reshape(rows, width // 16, 16)
    vector_max = group.abs().amax(-1)
    if store_multiplier:
        global_scale = amax.reshape(1).clamp_min(1e-12).reciprocal() * 2688.0
        scales = (global_scale * (vector_max * (1 / 6))).clamp_max(448).to(torch.float8_e4m3fn)
        decoded_scales = scales.float()
        inv = torch.where(decoded_scales != 0, global_scale * decoded_scales.reciprocal(), 0)
    else:
        # Tensor division preserves round-to-nearest on CUDA.
        global_scale = (amax.reshape(1) / amax.new_full((), 2688.0)).clamp_min(1e-12)
        scales = (vector_max / (6.0 * global_scale)).clamp_max(448).to(torch.float8_e4m3fn)
        denom = scales.float() * global_scale
        inv = torch.where(denom > 0, denom.reciprocal(), 0)
    normalized = group * inv.unsqueeze(-1)
    absolute = normalized.abs()
    codes = torch.zeros_like(group, dtype=torch.uint8)
    for index, boundary in enumerate((.25, .75, 1.25, 1.75, 2.5, 3.5, 5.)):
        # At a midpoint select the code with an even low bit.
        crosses = absolute >= boundary if index % 2 else absolute > boundary
        codes += crosses.to(torch.uint8)
    codes |= normalized.signbit().to(torch.uint8) << 3
    pairs = codes.reshape(rows, width // 2, 2)
    return pairs[..., 0] | (pairs[..., 1] << 4), scales.view(torch.uint8), global_scale



def decode_operands(packed, scale_bits):
    import torch

    lut = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.,
                        -0., -.5, -1., -1.5, -2., -3., -4., -6.], device=packed.device)
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).long()
    scale = scale_bits.contiguous().view(torch.float8_e4m3fn).float()
    return (lut[codes].reshape(*scale.shape, 16) * scale.unsqueeze(-1)).reshape(packed.shape[0], -1)
