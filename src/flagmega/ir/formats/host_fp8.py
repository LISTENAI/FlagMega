# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Decode E4M3FN lookup rows into the host staging output ABI."""

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=1)
def _e4m3fn_values():
    codes = np.arange(256, dtype=np.int32)
    exponent = (codes >> 3) & 15
    mantissa = codes & 7
    significand = np.where(exponent == 0, mantissa / 8, 1 + mantissa / 8)
    values = np.ldexp(significand, np.maximum(exponent, 1) - 7)
    values[127] = values[255] = np.nan
    return np.where(codes & 128, -values, values).astype(np.float32)


def fp8_values(scale_bytes):
    """All 256 E4M3FN byte values multiplied by the tensor's FP32 scale."""
    scale, = np.frombuffer(scale_bytes, dtype="<f4", count=1)
    return _e4m3fn_values() * scale


def dequantize_row(payload, scale_bytes, dtype):
    """Scale one row in FP32, then round once if the output ABI is BF16."""
    scale, = np.frombuffer(scale_bytes, dtype="<f4", count=1)
    values = _e4m3fn_values()[np.frombuffer(payload, dtype=np.uint8)] * scale
    return staging_row_bytes(values, dtype)


def dequantize_fp8_rows(codes, scales, dtype):
    """Scale a batch of packed FP8 rows in FP32 and round to the staging ABI."""
    return staging_row_bytes(_e4m3fn_values()[codes] * scales, dtype)


def staging_row_bytes(values, dtype):
    if dtype == "float32":
        return values.astype("<f4", copy=False).tobytes()
    bits = values.view(np.uint32)
    rounded = ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16)
    return np.where(np.isnan(values), 0x7fc0, rounded).astype("<u2").tobytes()


_Q8_0_BLOCK = np.dtype([("scale", "<f2"), ("codes", "i1", (32,))])
_IQ4_NL_BLOCK = np.dtype([("scale", "<f2"), ("qs", "u1", (16,))])
_IQ4_NL_VALUES = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float32,
)


def dequantize_q8_0_row(payload, dtype):
    blocks = np.frombuffer(payload, dtype=_Q8_0_BLOCK)
    values = blocks["codes"].astype(np.float32) * blocks["scale"].astype(np.float32)[:, None]
    return staging_row_bytes(values, dtype)


def dequantize_q8_0_rows(payload, rows, dtype):
    """Decode complete, equally sized rows in their input order."""
    return staging_row_bytes(q8_0_float_rows(payload, rows), dtype)


def q8_0_float_rows(payload, rows):
    blocks = np.frombuffer(payload, dtype=_Q8_0_BLOCK).reshape(rows, -1)
    values = blocks["codes"].astype(np.float32)
    values *= blocks["scale"].astype(np.float32)[..., None]
    return values


def iq4_nl_float_rows(payload, rows):
    """Decode complete, equally sized IQ4_NL rows into FP32."""
    blocks = np.frombuffer(payload, dtype=_IQ4_NL_BLOCK).reshape(rows, -1)
    qs = blocks["qs"]
    values = np.concatenate((_IQ4_NL_VALUES[qs & 0x0F], _IQ4_NL_VALUES[qs >> 4]), axis=-1)
    values *= blocks["scale"].astype(np.float32)[..., None]
    return values


def dequantize_iq4_nl_rows(payload, rows, dtype):
    """Decode complete, equally sized IQ4_NL rows into the host staging ABI."""
    return staging_row_bytes(iq4_nl_float_rows(payload, rows), dtype)
