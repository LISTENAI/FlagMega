# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
# Triton JIT parameters and constexpr names follow the generated launch ABI.
"""Operand arithmetic for packed GGML matrix-vector products."""

import triton
import triton.language as tl


def __getattr__(name):
    if name in {"q8_1_quantize", "q8_1_dequantize", "q8_1_dequantize_1d_128", "store_q8_1_group"}:
        from flagmega.runtime.backends.triton.kernels.portable import ggml_dequant_gpu as ggml_quantization_gpu

        return getattr(ggml_quantization_gpu, name)
    raise AttributeError(name)


@triton.jit
def iq4_value(code):
    low = tl.where(code < 2, tl.where(code < 1, -127.0, -104.0), tl.where(code < 3, -83.0, -65.0))
    mid_low = tl.where(code < 6, tl.where(code < 5, -49.0, -35.0), tl.where(code < 7, -22.0, -10.0))
    mid_high = tl.where(code < 10, tl.where(code < 9, 1.0, 13.0), tl.where(code < 11, 25.0, 38.0))
    high = tl.where(code < 14, tl.where(code < 13, 53.0, 69.0), tl.where(code < 15, 89.0, 113.0))
    return tl.where(code < 8, tl.where(code < 4, low, mid_low), tl.where(code < 12, mid_high, high))


@triton.jit
def ascend_q8_1_quantize(value, width: tl.constexpr, FP32: tl.constexpr):
    lanes = tl.reshape(value, (width // 32, 32))
    maximum = tl.max(tl.abs(lanes), 1)
    if FP32:
        inverse = 127.0 / tl.where(maximum > 0.0, maximum, 1.0)
        scale = tl.where(maximum > 0.0, 1.0 / inverse, 0.0)
        normalized = lanes * inverse[:, None]
    else:
        scale = maximum * (1.0 / 127.0)
        normalized = lanes / tl.where(scale > 0.0, scale, 1.0)[:, None]
        scale = scale.to(tl.float16).to(tl.float32)
    magnitude = tl.abs(normalized)
    integer = tl.floor(magnitude)
    rounded = integer + (magnitude - integer >= 0.5).to(tl.float32)
    return tl.where(normalized < 0.0, -rounded, rounded), scale


@triton.jit
def ascend_q8_1_dequantize(value, width: tl.constexpr, FP32: tl.constexpr = False):
    codes, scale = ascend_q8_1_quantize(value, width, FP32)
    return tl.reshape(codes * scale[:, None], (width,))


@triton.jit
def load_small_block_weights(weight, row_offset, feature, mask, Q4: tl.constexpr):
    block_bytes: tl.constexpr = 18 if Q4 else 34
    block = row_offset + (feature // 32) * block_bytes
    lane = feature % 32
    scale = tl.load(weight.to(tl.pointer_type(tl.float16)) + block // 2, mask=mask, other=0.0)
    if Q4:
        packed = tl.load(weight + block + 2 + lane % 16, mask=mask, other=0).to(tl.int32)
        code = tl.where(lane < 16, packed & 15, (packed >> 4) & 15) - 8
    else:
        code = tl.load(weight.to(tl.pointer_type(tl.int8)) + block + 2 + lane, mask=mask, other=0)
    return scale.to(tl.float32) * code.to(tl.float32)


@triton.jit
def load_small_block_codes(weight, row_offsets, blocks, row_mask, block_mask, Q4: tl.constexpr):
    block_bytes: tl.constexpr = 18 if Q4 else 34
    code_width: tl.constexpr = 16 if Q4 else 32
    block_offsets = row_offsets[:, None] + blocks[None, :] * block_bytes
    active = row_mask[:, None] & block_mask[None, :]
    # Both native block strides keep the little-endian FP16 header aligned.
    scale_offsets = row_offsets[:, None] // 2 + blocks[None, :] * (block_bytes // 2)
    scale = tl.load(weight.to(tl.pointer_type(tl.float16)) + scale_offsets,
                    mask=active, other=0.0).to(tl.float32)
    code_ptr = weight if Q4 else weight.to(tl.pointer_type(tl.int8))
    codes = tl.load(
        code_ptr + block_offsets[:, :, None] + 2 + tl.arange(0, code_width)[None, None, :],
        mask=active[:, :, None], other=0,
    ).to(tl.int32)
    return scale, codes


@triton.jit
def decode_small_block_tile(weight, row_offsets, blocks, row_mask, block_mask, Q4: tl.constexpr):
    scale, codes = load_small_block_codes(weight, row_offsets, blocks, row_mask, block_mask, Q4)
    if Q4:
        lo = (codes & 15) - 8
        hi = ((codes >> 4) & 15) - 8
        halves = tl.permute(tl.join(lo, hi), (0, 1, 3, 2))
        codes = tl.reshape(halves, (row_offsets.shape[0], blocks.shape[0], 32))
    return tl.reshape(
        scale[:, :, None] * codes.to(tl.float32), (row_offsets.shape[0], blocks.shape[0] * 32),
    )


@triton.jit
def decode_small_block_k_tile(weight, row_offsets, start, row_mask,
                              K: tl.constexpr, TILE_K: tl.constexpr, Q4: tl.constexpr):
    if TILE_K < 32:
        block_bytes: tl.constexpr = 18 if Q4 else 34
        offsets = row_offsets + start // 32 * block_bytes
        active = row_mask & (start < K)
        low = tl.load(weight + offsets, mask=active, other=0).to(tl.int32)
        high = tl.load(weight.to(tl.pointer_type(tl.int8)) + offsets + 1, mask=active, other=0).to(tl.int32)
        scale = (low | (high << 8)).to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32)
        lanes = start % 32 + tl.arange(0, TILE_K)
        if Q4:
            packed = tl.load(weight + offsets[:, None] + 2 + lanes[None, :] % 16,
                             mask=active[:, None], other=0).to(tl.int32)
            codes = tl.where(lanes[None, :] < 16, packed & 15, (packed >> 4) & 15) - 8
        else:
            codes = tl.load(weight.to(tl.pointer_type(tl.int8)) + offsets[:, None] + 2 + lanes[None, :],
                            mask=active[:, None], other=0)
        value = scale[:, None] * codes.to(tl.float32)
    else:
        blocks = start // 32 + tl.arange(0, TILE_K // 32)
        value = decode_small_block_tile(weight, row_offsets, blocks, row_mask, blocks < K // 32, Q4)
    return value


@triton.jit
def small_block_dot(source, weight, row_offsets, row_mask, K: tl.constexpr, N: tl.constexpr, Q4: tl.constexpr):
    BLK: tl.constexpr = 8
    width: tl.constexpr = 16 if Q4 else 32
    lanes = tl.arange(0, width)
    acc = tl.zeros((N, BLK), tl.float32)
    for start in tl.range(0, K // 32, BLK):
        blocks = start + tl.arange(0, BLK)
        block_mask = blocks < K // 32
        scale, codes = load_small_block_codes(weight, row_offsets, blocks, row_mask, block_mask, Q4)
        feature = blocks[:, None] * 32 + lanes[None, :]
        value = tl.load(source + feature, mask=block_mask[:, None], other=0.0).to(tl.float32)
        if Q4:
            value_hi = tl.load(source + feature + 16, mask=block_mask[:, None], other=0.0).to(tl.float32)
            lo = ((codes & 15) - 8).to(tl.float32)
            hi = (((codes >> 4) & 15) - 8).to(tl.float32)
            products = lo * value[None, :, :] + hi * value_hi[None, :, :]
        else:
            products = codes.to(tl.float32) * value[None, :, :]
        acc += scale * tl.sum(products, axis=2)
    return tl.sum(acc, axis=1)
