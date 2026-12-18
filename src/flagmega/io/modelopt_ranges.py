# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Validate byte ranges for ModelOpt NVFP4 checkpoint tensors."""

from math import prod

from flagmega.errors import ImporterError


def tensor_range(checkpoint, key, dtype, shape):
    info = checkpoint.raw_tensor_meta(key)
    if info.dtype_name != dtype or info.shape != shape:
        raise ImporterError(f"Qwen4 ModelOpt tensor {key!r} requires {dtype}{shape}; "
                            f"got {info.dtype_name}{info.shape}.")
    span = checkpoint.tensor_byte_range(key)
    itemsize = {"float32": 4, "bfloat16": 2, "uint8": 1, "float8_e4m3fn": 1}[dtype]
    if span is None or span.nbytes != prod(shape) * itemsize:
        raise ImporterError(f"Unavailable Qwen4 ModelOpt byte range for {key!r}.")
    return span


def scalar_range(checkpoint, key, *, rows=None):
    shape = checkpoint.tensor_info(key).shape
    shared = shape in ((), (1,), (1, 1))
    if not shared and (rows is None or shape not in ((rows,), (rows, 1))):
        raise ImporterError(f"Qwen4 ModelOpt scale {key!r} requires a scalar or the declared row scale shape.")
    return tensor_range(checkpoint, key, "float32", shape), not shared


def expert_ranges(checkpoint, prefix, layer, expert, geometry, keys):
    stem = f"{prefix}layers.{layer}.mlp.experts.{expert}."
    result = []
    for part, (rows, width) in zip(("gate", "up", "down"), geometry, strict=True):
        projection = stem + part + "_proj."
        result.append((
            tensor_range(checkpoint, projection + "weight", "uint8", (rows, width // 2)),
            tensor_range(checkpoint, projection + "weight_scale", "float8_e4m3fn", (rows, width // 16)),
            scalar_range(checkpoint, projection + "weight_scale_2")[0],
        ))
        if projection + "input_scale" in keys:
            scalar_range(checkpoint, projection + "input_scale")
    return tuple(result)
