# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Comfy safetensors metadata for block-scaled E2M1 checkpoint weights."""

import json
from dataclasses import dataclass

from flagmega.errors import ImporterError
from flagmega.ir import DType


@dataclass(frozen=True)
class NVFP4Layout:
    block_scale: str
    tensor_scale: str
    swizzled: bool


def nvfp4_layout(checkpoint, key):
    marker = key.removesuffix("weight") + "comfy_quant"
    if marker not in checkpoint.keys:
        return None
    marker_info = checkpoint.tensor_info(marker)
    if marker_info.dtype != DType.UINT8 or len(marker_info.shape) != 1 or not 0 < marker_info.shape[0] <= 4096:
        raise ImporterError(f"Invalid quantization metadata tensor {marker!r}.")
    byte_range = checkpoint.tensor_byte_range(marker)
    with byte_range.path.open("rb") as stream:
        stream.seek(byte_range.offset)
        raw = stream.read(byte_range.nbytes)
    try:
        metadata = json.loads(raw)
    except (ValueError, UnicodeError) as error:
        raise ImporterError(f"Invalid quantization metadata in {marker!r}.") from error
    if not isinstance(metadata, dict):
        raise ImporterError(f"Expected a quantization metadata object in {marker!r}.")
    if metadata.get("format") != "nvfp4":
        return None

    packed = checkpoint.tensor_info(key)
    block = checkpoint.tensor_info(key + "_scale")
    scale = checkpoint.tensor_info(key + "_scale_2")
    if packed.dtype != DType.UINT8 or len(packed.shape) != 2 or packed.shape[1] % 8 or not all(packed.shape):
        raise ImporterError(f"Invalid packed NVFP4 matrix {key!r}.")
    n, byte_k = packed.shape
    groups = byte_k // 8
    padded = ((n + 127) // 128 * 128, (groups + 3) // 4 * 4)
    if block.dtype != DType.FLOAT8_E4M3FN or scale.dtype != DType.FLOAT32 or scale.shape != ():
        raise ImporterError(f"Invalid NVFP4 scale dtype or tensor-scale shape for {key!r}.")
    layout = metadata.get("scale_layout")
    if layout not in (None, "swizzled", "row_major"):
        raise ImporterError(f"Unsupported NVFP4 scale layout {layout!r} for {key!r}.")
    # Native Comfy scales can have the same apparent shape as linear scales.
    # In that case the format marker denotes the native swizzled representation.
    swizzled = layout == "swizzled" or layout is None and block.shape == padded
    if block.shape != (padded if swizzled else (n, groups)):
        raise ImporterError(f"Invalid NVFP4 block-scale shape for {key!r}: {block.shape}.")
    return NVFP4Layout(block.key, scale.key, swizzled)
