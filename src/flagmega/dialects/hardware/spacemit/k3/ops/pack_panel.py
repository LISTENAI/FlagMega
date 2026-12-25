# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Offline SpacemiT K3 weight panel packing operator for standard rdata-index/v4."""

from __future__ import annotations

import math
import os
import struct
from collections.abc import Mapping, Sequence

from flagmega.errors import EvaluationError, IRSchemaError
from flagmega.ir.core.model import DistributedType, DType, IRType, Node, TensorType, tensor_type
from flagmega.ir.ops.core import OpDefinition, attribute_parameter, input_parameter, op_definition
from flagmega.ir.types.distributed_inference import tensor_of
from flagmega.ir.types.type_pattern import is_tensor

Q4_PANEL_N = 32
Q8_PANEL_N = 32
Q4_BLOCK_BYTES = 144
Q4_PANEL_BYTES = Q4_PANEL_N * 148
Q8_BLOCK_BYTES = 34
Q8_PANEL_BYTES = Q8_PANEL_N * 34
Q8_HC_DOWN_COLS = 8 * Q8_PANEL_N
Q8_HC_DOWN_BLOCKS = 256
Q8_HC_DOWN_PANEL_BYTES = 9 * Q8_HC_DOWN_BLOCKS * Q8_PANEL_BYTES
PANEL_ALIGNMENT = 64
BF16_IME2_BUNDLE_MAGIC = 0x4B334932  # 'K3I2'
BF16_IME2_BUNDLE_HEADER_BYTES = 64

PANEL_KINDS = frozenset({
    "q4_panel_v2",
    "q8_panel_v2",
    "q8_panel_v2_tail",
    "bf16_ime2",
    "bf16_ime2_dual_q8",
    "bf16_outer",
    "bf16_panel_v2",
    "f32_panel",
    "dense_q8",
    "dense_q8_tail",
    "gdn_conv",
})


def _align64(value: int) -> int:
    return (value + PANEL_ALIGNMENT - 1) & ~(PANEL_ALIGNMENT - 1)


def q8_hc_down_tail_bytes(cols: int, blocks: int) -> int:
    if blocks == Q8_HC_DOWN_BLOCKS and Q8_HC_DOWN_COLS < cols < Q8_HC_DOWN_COLS + Q8_PANEL_N:
        return (cols - Q8_HC_DOWN_COLS) * blocks * Q8_BLOCK_BYTES
    return 0


def bf16_ime2_tile_width(k: int, n: int) -> int:
    if k == 2048 and n == 128:
        return 16
    if (k == 8192 and n == 260) or (k == 256 and n == 8192) or (k == 2048 and n == 512):
        return 32
    return 0


def bf16_outer_width(k: int, n: int) -> int:
    if k == 256 and n >= 1024 and n % 1024 == 0:
        return 128
    if k >= 2048 and k % 1024 == 0 and 256 < n < 288:
        return 32
    return 0


def router_shape(k: int, n: int) -> bool:
    return k == 2048 and n == 256


def dense_q8_panel_enabled(encoding: str, rows: int, width: int) -> bool:
    if width <= 0 or width % 32 != 0:
        return False
    if encoding == "F32":
        return os.environ.get("FLAGMEGA_K3_Q8_ROUTER_PANEL") == "1" and router_shape(width, rows)
    if encoding == "BF16":
        if os.environ.get("FLAGMEGA_K3_Q8_BF16_PANELS") != "1":
            return False
        return (width == 8192 and rows in (256, 260)) or (width == 256 and rows == 8192) or (
            width == 2048 and rows in (512, 128)
        )
    return False


def select_q8_panel_kind(rows: int, stride: int) -> str:
    blocks = stride // Q8_BLOCK_BYTES
    return "q8_panel_v2_tail" if q8_hc_down_tail_bytes(rows, blocks) else "q8_panel_v2"


def select_bf16_panel_kind(rows: int, width: int) -> str:
    ime2_eligible = bf16_ime2_tile_width(width, rows) != 0
    if dense_q8_panel_enabled("BF16", rows, width):
        if ime2_eligible:
            return "bf16_ime2_dual_q8"
        blocks = width // 32
        return "dense_q8_tail" if q8_hc_down_tail_bytes(rows, blocks) else "dense_q8"
    if ime2_eligible:
        return "bf16_ime2"
    if bf16_outer_width(width, rows):
        return "bf16_outer"
    return "bf16_panel_v2"


def select_f32_panel_kind(rows: int, width: int) -> str | None:
    if not router_shape(width, rows):
        return None
    if dense_q8_panel_enabled("F32", rows, width):
        return "dense_q8"
    return "f32_panel"


def bf16_ime2_bundle_layout(rows: int, width: int, *, with_q8: bool) -> dict[str, int]:
    canonical_off = BF16_IME2_BUNDLE_HEADER_BYTES
    canonical_nbytes = rows * width * 2
    ime2_off = _align64(canonical_off + canonical_nbytes)
    ime2_nbytes = rows * width * 2
    if with_q8:
        q8_off = _align64(ime2_off + ime2_nbytes)
        blocks = width // 32
        tiles = (rows + Q8_PANEL_N - 1) // Q8_PANEL_N
        q8_nbytes = tiles * blocks * Q8_PANEL_BYTES + q8_hc_down_tail_bytes(rows, blocks)
        total_nbytes = _align64(q8_off + q8_nbytes)
    else:
        q8_off = 0
        q8_nbytes = 0
        total_nbytes = _align64(ime2_off + ime2_nbytes)
    return {
        "canonical_off": canonical_off,
        "canonical_nbytes": canonical_nbytes,
        "ime2_off": ime2_off,
        "ime2_nbytes": ime2_nbytes,
        "q8_off": q8_off,
        "q8_nbytes": q8_nbytes,
        "total_nbytes": total_nbytes,
    }


def _q4_panel_nbytes(shape: tuple[int, ...], dtype: DType) -> int:
    if dtype != DType.UINT8 or len(shape) not in (2, 3) or shape[-1] <= 0 or shape[-1] % Q4_BLOCK_BYTES:
        raise IRSchemaError("q4_panel_v2 requires a rank-2 or rank-3 UINT8 tensor with stride % 144 == 0.")
    experts = shape[0] if len(shape) == 3 else 1
    rows, stride = shape[-2], shape[-1]
    tiles = (rows + Q4_PANEL_N - 1) // Q4_PANEL_N
    return experts * tiles * (stride // Q4_BLOCK_BYTES) * Q4_PANEL_BYTES


def _q8_panel_nbytes(shape: tuple[int, ...], dtype: DType, with_tail: bool) -> int:
    if dtype != DType.UINT8 or len(shape) != 2 or shape[1] <= 0 or shape[1] % Q8_BLOCK_BYTES:
        raise IRSchemaError("q8_panel_v2 requires a rank-2 UINT8 tensor with stride % 34 == 0.")
    rows, stride = shape
    blocks = stride // Q8_BLOCK_BYTES
    tail = q8_hc_down_tail_bytes(rows, blocks)
    if with_tail and tail == 0:
        raise IRSchemaError(f"q8_panel_v2_tail requires an HC-down tail shape, got {shape}.")
    tiles = (rows + Q8_PANEL_N - 1) // Q8_PANEL_N
    return tiles * blocks * Q8_PANEL_BYTES + (tail if with_tail else 0)


def _dense_q8_panel_nbytes(shape: tuple[int, ...], dtype: DType, with_tail: bool) -> int:
    if dtype not in (DType.BFLOAT16, DType.FLOAT32) or len(shape) != 2 or shape[1] <= 0 or shape[1] % 32:
        raise IRSchemaError("dense_q8 requires a rank-2 BF16/F32 tensor with width % 32 == 0.")
    rows, width = shape
    blocks = width // 32
    tail = q8_hc_down_tail_bytes(rows, blocks)
    if with_tail and tail == 0:
        raise IRSchemaError(f"dense_q8_tail requires an HC-down tail shape, got {shape}.")
    tiles = (rows + Q8_PANEL_N - 1) // Q8_PANEL_N
    return tiles * blocks * Q8_PANEL_BYTES + (tail if with_tail else 0)


def packed_panel_nbytes(shape: tuple[int, ...], dtype: DType, panel_kind: str) -> int:
    if panel_kind == "q4_panel_v2":
        return _q4_panel_nbytes(shape, dtype)
    if panel_kind in ("q8_panel_v2", "q8_panel_v2_tail"):
        return _q8_panel_nbytes(shape, dtype, with_tail=panel_kind == "q8_panel_v2_tail")
    if panel_kind in ("bf16_ime2", "bf16_ime2_dual_q8"):
        if dtype != DType.BFLOAT16 or len(shape) != 2 or bf16_ime2_tile_width(shape[1], shape[0]) == 0:
            raise IRSchemaError(f"{panel_kind} requires an IME2-eligible rank-2 BFLOAT16 tensor, got {shape}.")
        if panel_kind == "bf16_ime2_dual_q8" and shape[1] % 32 != 0:
            raise IRSchemaError(f"{panel_kind} requires width divisible by 32.")
        return bf16_ime2_bundle_layout(shape[0], shape[1], with_q8=panel_kind == "bf16_ime2_dual_q8")["total_nbytes"]
    if panel_kind in ("bf16_outer", "bf16_panel_v2"):
        if dtype != DType.BFLOAT16 or len(shape) != 2:
            raise IRSchemaError(f"{panel_kind} requires a rank-2 BFLOAT16 tensor.")
        if panel_kind == "bf16_outer" and bf16_outer_width(shape[1], shape[0]) == 0:
            raise IRSchemaError(f"bf16_outer requires an outer-eligible BF16 shape, got {shape}.")
        return shape[0] * shape[1] * 2
    if panel_kind == "f32_panel":
        if dtype != DType.FLOAT32 or len(shape) != 2 or not router_shape(shape[1], shape[0]):
            raise IRSchemaError(f"f32_panel requires a router rank-2 FLOAT32 tensor, got {shape}.")
        return shape[0] * shape[1] * 8 + 4
    if panel_kind in ("dense_q8", "dense_q8_tail"):
        return _dense_q8_panel_nbytes(shape, dtype, with_tail=panel_kind == "dense_q8_tail")
    if panel_kind == "gdn_conv":
        if dtype != DType.FLOAT32 or shape[0] <= 0 or shape[0] % 8 or not (
            (len(shape) == 2 and shape[1] == 4) or (len(shape) == 3 and shape[1] == 1 and shape[2] == 4)
        ):
            raise IRSchemaError(
                f"gdn_conv requires FLOAT32 shape (C, 4) or (C, 1, 4) with C % 8 == 0, got {shape}."
            )
        return shape[0] * 4 * 4
    raise IRSchemaError(f"Unsupported SpacemiT K3 panel_kind {panel_kind!r}.")


def _ime2_input_scale(peak: float) -> float:
    if not math.isfinite(peak):
        return 0.0
    if peak == 0.0:
        return 1.0
    exp = max(-113, min(100, 14 - math.floor(math.log2(peak))))
    return math.ldexp(1.0, exp)


def _bf16_u16_to_f32(u16):
    import numpy as np

    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def pack_q4_v2(raw: bytes, experts: int, rows: int, blocks: int):
    import numpy as np

    stride = blocks * Q4_BLOCK_BYTES
    tiles = (rows + Q4_PANEL_N - 1) // Q4_PANEL_N
    src = np.frombuffer(raw, dtype=np.uint8).reshape(experts, rows, blocks, Q4_BLOCK_BYTES)
    padded_rows = tiles * Q4_PANEL_N
    if padded_rows != rows:
        padded = np.zeros((experts, padded_rows, blocks, Q4_BLOCK_BYTES), dtype=np.uint8)
        padded[:, :rows, :, :] = src
    else:
        padded = src
    # [E, T, N=32, B, 144] -> [E, T, B, N=32, 144]
    x = padded.reshape(experts, tiles, Q4_PANEL_N, blocks, Q4_BLOCK_BYTES).transpose(0, 1, 3, 2, 4)
    out = np.zeros((experts, tiles, blocks, Q4_PANEL_BYTES), dtype=np.uint8)

    out[..., 0:64] = x[..., 0:2].reshape(experts, tiles, blocks, 64)
    out[..., 64:128] = x[..., 2:4].reshape(experts, tiles, blocks, 64)

    s = x[..., 4:16]
    scales = np.empty((experts, tiles, blocks, 8, Q4_PANEL_N), dtype=np.uint8)
    mins = np.empty((experts, tiles, blocks, 8, Q4_PANEL_N), dtype=np.uint8)
    for g in range(4):
        scales[..., g, :] = s[..., g] & 63
        mins[..., g, :] = s[..., g + 4] & 63
    for g in range(4, 8):
        scales[..., g, :] = (s[..., g + 4] & 15) | ((s[..., g - 4] >> 6) << 4)
        mins[..., g, :] = (s[..., g + 4] >> 4) | ((s[..., g] >> 6) << 4)
    out[..., 128:384] = scales.reshape(experts, tiles, blocks, 256)
    out[..., 384:640] = mins.reshape(experts, tiles, blocks, 256)

    qs_src = x[..., 16:144].reshape(experts, tiles, blocks, Q4_PANEL_N, 4, 16, 2)
    qs_out = np.empty((experts, tiles, blocks, 8, Q4_PANEL_N, 16), dtype=np.uint8)
    for half in range(4):
        pair = qs_src[..., half, :, :]
        lo = (pair[..., 0] & 15) | ((pair[..., 1] & 15) << 4)
        hi = ((pair[..., 0] >> 4) & 15) | (((pair[..., 1] >> 4) & 15) << 4)
        qs_out[..., 2 * half, :, :] = lo
        qs_out[..., 2 * half + 1, :, :] = hi
    out[..., 640:Q4_PANEL_BYTES] = qs_out.reshape(experts, tiles, blocks, Q4_PANEL_BYTES - 640)
    assert stride == blocks * Q4_BLOCK_BYTES
    return np.ascontiguousarray(out).reshape(-1)


def pack_q8_v2(raw: bytes, rows: int, blocks: int):
    import numpy as np

    stride = blocks * Q8_BLOCK_BYTES
    tiles = (rows + Q8_PANEL_N - 1) // Q8_PANEL_N
    src = np.frombuffer(raw, dtype=np.uint8).reshape(rows, blocks, Q8_BLOCK_BYTES)
    padded_rows = tiles * Q8_PANEL_N
    if padded_rows != rows:
        padded = np.zeros((padded_rows, blocks, Q8_BLOCK_BYTES), dtype=np.uint8)
        padded[:rows, :, :] = src
    else:
        padded = src
    x = padded.reshape(tiles, Q8_PANEL_N, blocks, Q8_BLOCK_BYTES).transpose(0, 2, 1, 3)
    out = np.zeros((tiles, blocks, Q8_PANEL_BYTES), dtype=np.uint8)
    out[..., 0:64] = x[..., 0:2].reshape(tiles, blocks, 64)
    qs_lo = x[..., 2:18].reshape(tiles, blocks, 4, 8, 16)
    qs_hi = x[..., 18:34].reshape(tiles, blocks, 4, 8, 16)
    qs = np.stack((qs_lo, qs_hi), axis=3)
    out[..., 64:Q8_PANEL_BYTES] = qs.reshape(tiles, blocks, 1024)
    panel_bytes = np.ascontiguousarray(out).reshape(-1)
    tail_bytes = q8_hc_down_tail_bytes(rows, blocks)
    if tail_bytes:
        raw_tail = np.frombuffer(raw, dtype=np.uint8).reshape(rows, stride)[Q8_HC_DOWN_COLS:].reshape(-1)
        return np.ascontiguousarray(np.concatenate((panel_bytes, raw_tail))), True
    return panel_bytes, False


def _bf16_ime2_weight_scale(u16, k: int, n: int) -> float:
    import numpy as np

    lanes = bf16_ime2_tile_width(k, n)
    if lanes == 0:
        return 0.0
    full_cols = (n // lanes) * lanes
    if full_cols < n:
        tail = _bf16_u16_to_f32(u16[full_cols * k : n * k])
        if not bool(np.all(np.abs(tail) <= 65504.0)):
            return 0.0
    maximum = int(np.max(u16 & np.uint16(0x7FFF))) if u16.size else 0
    hi = float(np.uint32(maximum << 16).view(np.float32))
    scale = _ime2_input_scale(hi)
    return scale if (scale > 0.0 and hi * scale <= 65504.0) else 0.0


def pack_bf16_ime2(u16, k: int, n: int):
    import numpy as np

    lanes = bf16_ime2_tile_width(k, n)
    scale = _bf16_ime2_weight_scale(u16, k, n)
    if lanes == 0 or scale == 0.0:
        return None
    src = u16.reshape(n, k)
    full_cols = (n // lanes) * lanes
    out = np.empty(n * k, dtype=np.float16)
    if full_cols:
        full = _bf16_u16_to_f32(src[:full_cols]) * np.float32(scale)
        packed = full.reshape(full_cols // lanes, lanes, k // 8, 8).transpose(0, 2, 1, 3).astype(np.float16)
        out[: full_cols * k] = packed.reshape(-1)
    if full_cols < n:
        tail = _bf16_u16_to_f32(src[full_cols:]).astype(np.float16)
        out[full_cols * k :] = tail.reshape(-1)
    return np.ascontiguousarray(out).view(np.uint8), float(np.float32(1.0) / np.float32(scale))


def pack_bf16_panel_v2(u16, k: int, n: int):
    import numpy as np

    outer = bf16_outer_width(k, n)
    tile_w = outer if outer else 16
    src = u16.reshape(n, k)
    out = np.empty(n * k, dtype=np.uint16)
    for col in range(0, n, tile_w):
        lanes = min(tile_w, n - col)
        tile = src[col : col + lanes]
        if outer == 32 and col >= (n // 32) * 32:
            out[col * k : (col + lanes) * k] = tile.reshape(-1)
        else:
            out[col * k : (col + lanes) * k] = tile.T.reshape(-1)
    return np.ascontiguousarray(out).view(np.uint8), bool(outer)


def pack_f32_panel(f32, k: int, n: int):
    import numpy as np

    src = f32.reshape(n, k)
    if not np.all(np.isfinite(src)):
        raise EvaluationError("Nonfinite router F32 weight cannot be packed into F32Panel.")
    hi_peak = float(np.max(np.abs(src))) if src.size else 0.0
    scale = _ime2_input_scale(hi_peak)
    if not (scale > 0.0 and hi_peak * scale <= 65504.0):
        raise EvaluationError("Router F32 weight scale overflowed FP16 IME2 range.")
    out_scale = float(np.float32(1.0) / np.float32(scale))

    dense = src.reshape(n // 32, 32, k).transpose(0, 2, 1).astype(np.float32, copy=False)
    dense_bytes = np.ascontiguousarray(dense).view(np.uint8).reshape(-1)

    scaled = src.astype(np.float32, copy=False) * np.float32(scale)
    hi_f16 = np.where(np.abs(scaled) < np.float32(2.0**-14), np.float16(0.0), scaled.astype(np.float16))
    lo_f16 = ((scaled - hi_f16.astype(np.float32)) * np.float32(2048.0)).astype(np.float16)

    hi_packed = hi_f16.reshape(n // 32, 32, k // 8, 8).transpose(0, 2, 1, 3)
    lo_packed = lo_f16.reshape(n // 32, 32, k // 8, 8).transpose(0, 2, 1, 3)
    hi_bytes = np.ascontiguousarray(hi_packed).view(np.uint8).reshape(-1)
    lo_bytes = np.ascontiguousarray(lo_packed).view(np.uint8).reshape(-1)
    scale_bytes = np.frombuffer(struct.pack("<f", out_scale), dtype=np.uint8)
    return np.ascontiguousarray(np.concatenate((dense_bytes, hi_bytes, lo_bytes, scale_bytes)))


def pack_dense_q8(values, encoding: str, rows: int, width: int):
    import numpy as np

    blocks = width // 32
    f32 = _bf16_u16_to_f32(values).reshape(rows, blocks, 32) if encoding == "BF16" else values.reshape(rows, blocks, 32)
    if not bool(np.all(np.isfinite(f32))):
        return None
    peak = np.max(np.abs(f32), axis=2)
    scale = peak / np.float32(127.0)
    if bool(np.any(scale > np.float32(65504.0))):
        return None
    scale16 = scale.astype(np.float16)
    rounded_scale = scale16.astype(np.float32)
    safe_scale = np.where(rounded_scale != 0.0, rounded_scale, np.float32(1.0))
    magnitude = np.where(
        rounded_scale[..., None] != 0.0,
        np.minimum(np.float32(127.0), np.abs(f32) / safe_scale[..., None]),
        np.float32(0.0),
    )
    whole = np.floor(magnitude).astype(np.int32)
    frac = magnitude - whole.astype(np.float32)
    rounded = whole + ((frac > np.float32(0.5)) | ((frac == np.float32(0.5)) & ((whole & 1) != 0))).astype(np.int32)
    qs = np.where(f32 < np.float32(0.0), -rounded, rounded).astype(np.int8)

    tiles = (rows + Q8_PANEL_N - 1) // Q8_PANEL_N
    padded_rows = tiles * Q8_PANEL_N
    scale_u8 = scale16.view(np.uint8)
    qs_u8 = qs.view(np.uint8)
    if padded_rows != rows:
        p_scale = np.zeros((padded_rows, blocks, 2), dtype=np.uint8)
        p_qs = np.zeros((padded_rows, blocks, 32), dtype=np.uint8)
        p_scale[:rows] = scale_u8.reshape(rows, blocks, 2)
        p_qs[:rows] = qs_u8
    else:
        p_scale = scale_u8.reshape(rows, blocks, 2)
        p_qs = qs_u8
    out = np.zeros((tiles, blocks, Q8_PANEL_BYTES), dtype=np.uint8)
    out[..., 0:64] = p_scale.reshape(tiles, Q8_PANEL_N, blocks, 2).transpose(0, 2, 1, 3).reshape(tiles, blocks, 64)
    q_t = p_qs.reshape(tiles, 4, 8, blocks, 2, 16).transpose(0, 3, 1, 4, 2, 5)
    out[..., 64:Q8_PANEL_BYTES] = q_t.reshape(tiles, blocks, 1024)
    panel_bytes = np.ascontiguousarray(out).reshape(-1)
    tail_bytes = q8_hc_down_tail_bytes(rows, blocks)
    if tail_bytes:
        tail_scale = scale_u8.reshape(rows, blocks, 2)[Q8_HC_DOWN_COLS:]
        tail_qs = qs_u8[Q8_HC_DOWN_COLS:]
        tail_raw = np.concatenate((tail_scale, tail_qs), axis=2).reshape(-1)
        return np.ascontiguousarray(np.concatenate((panel_bytes, tail_raw))), True
    return panel_bytes, False


def pack_bf16_ime2_bundle(u16, k: int, n: int, *, with_q8: bool):
    import numpy as np

    layout = bf16_ime2_bundle_layout(n, k, with_q8=with_q8)
    out = np.zeros(layout["total_nbytes"], dtype=np.uint8)

    canonical_bytes = np.ascontiguousarray(u16).view(np.uint8).reshape(-1)
    out[layout["canonical_off"] : layout["canonical_off"] + layout["canonical_nbytes"]] = canonical_bytes

    ime2 = pack_bf16_ime2(u16, k, n)
    if ime2 is not None:
        ime2_bytes, output_scale = ime2
        out[layout["ime2_off"] : layout["ime2_off"] + layout["ime2_nbytes"]] = ime2_bytes
    else:
        output_scale = 0.0

    flags = 0
    q8_off = 0
    if with_q8:
        q8_result = pack_dense_q8(u16, "BF16", n, k)
        if q8_result is not None:
            q8_bytes, has_tail = q8_result
            q8_off = layout["q8_off"]
            out[q8_off : q8_off + layout["q8_nbytes"]] = q8_bytes
            flags |= 1 | (2 if has_tail else 0)

    header = struct.pack(
        "<IIQQQfii5I",
        BF16_IME2_BUNDLE_MAGIC,
        flags,
        layout["canonical_off"],
        layout["ime2_off"],
        q8_off,
        float(output_scale),
        k,
        n,
        0, 0, 0, 0, 0,
    )
    out[:BF16_IME2_BUNDLE_HEADER_BYTES] = np.frombuffer(header, dtype=np.uint8)
    return out


def pack_gdn_conv(f32, shape: tuple[int, ...]):
    import numpy as np

    channels = shape[0]
    src = f32.reshape(channels // 8, 8, 4).transpose(0, 2, 1)
    return np.ascontiguousarray(src.astype(np.float32, copy=False)).reshape(shape)


@op_definition(
    "spacemit_k3.pack_panel",
    namespace="spacemit_k3",
    functional_name="pack_panel",
    display_name="SpacemitK3.PackPanel",
)
class PackPanel(OpDefinition):
    """Repack a constant weight tensor into a SpacemiT K3 hardware panel layout."""

    const_evaluable = True
    numpy_materializable = True
    supports_broadcast_lifting = False
    weight = input_parameter(is_tensor())
    panel_kind = attribute_parameter()

    @classmethod
    def normalize_attrs(cls, attributes: Mapping[str, object]) -> dict[str, object]:
        attrs = super().normalize_attrs(attributes)
        kind = attrs["panel_kind"]
        if not isinstance(kind, str) or kind not in PANEL_KINDS:
            raise IRSchemaError(f"PackPanel panel_kind must be one of {sorted(PANEL_KINDS)}, got {kind!r}.")
        return {"panel_kind": kind}

    @classmethod
    def infer_type(cls, inputs: Sequence[Node], attrs: Mapping[str, object]) -> IRType:
        source_type = cls.weight.type_of(inputs)
        tensor = tensor_of(source_type)
        if any(not dim.is_fixed or dim.fixed_value <= 0 for dim in tensor.shape):
            raise IRSchemaError("PackPanel requires a fixed, nonempty tensor weight.")
        shape = tuple(dim.fixed_value for dim in tensor.shape)
        kind = str(attrs["panel_kind"])
        nbytes = packed_panel_nbytes(shape, tensor.dtype, kind)
        result: TensorType = (
            tensor_type(DType.FLOAT32, shape)
            if kind == "gdn_conv"
            else tensor_type(DType.UINT8, (nbytes,))
        )
        if isinstance(source_type, DistributedType):
            policies = source_type.axis_policies if kind == "gdn_conv" else (source_type.axis_policies[0],)
            return DistributedType(result, policies, source_type.placement)
        return result

    @classmethod
    def materialize_numpy(cls, node: Node, arguments: Sequence[object], context) -> object:
        arr = cls.weight.read(arguments)
        kind = str(node.attrs["panel_kind"])
        shape = tuple(int(d) for d in arr.shape)
        if kind == "q4_panel_v2":
            experts = shape[0] if len(shape) == 3 else 1
            rows, stride = shape[-2], shape[-1]
            return pack_q4_v2(arr.reshape(-1), experts, rows, stride // Q4_BLOCK_BYTES)
        if kind in ("q8_panel_v2", "q8_panel_v2_tail"):
            rows, stride = shape
            packed, _ = pack_q8_v2(arr.reshape(-1), rows, stride // Q8_BLOCK_BYTES)
            return packed
        if kind in ("bf16_ime2", "bf16_ime2_dual_q8"):
            rows, width = shape
            return pack_bf16_ime2_bundle(arr.reshape(-1), width, rows, with_q8=kind == "bf16_ime2_dual_q8")
        if kind in ("bf16_outer", "bf16_panel_v2"):
            rows, width = shape
            packed, _ = pack_bf16_panel_v2(arr.reshape(-1), width, rows)
            return packed
        if kind == "f32_panel":
            rows, width = shape
            return pack_f32_panel(arr.reshape(-1), width, rows)
        if kind in ("dense_q8", "dense_q8_tail"):
            rows, width = shape
            encoding = "BF16" if arr.dtype == context.numpy.uint16 else "F32"
            result = pack_dense_q8(arr.reshape(-1), encoding, rows, width)
            if result is None:
                raise EvaluationError(f"Nonfinite weight cannot be packed with {kind!r}.")
            return result[0]
        if kind == "gdn_conv":
            return pack_gdn_conv(arr, shape)
        raise EvaluationError(f"Unsupported PackPanel kind {kind!r}.")
